"""Stage and audit the development screen before opening judge acceptance."""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from pathlib import Path

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.rlaif import totto_facts as facts
from tools.student_rl14b.contracts import digest, file_sha

DATA_DIR = "data-v2"
GATES = {
    "availability": 0.98,
    "balanced_accuracy": 0.90,
    "swap_rejection": 0.95,
    "repeatability": 0.90,
    "student_accuracy_low": 0.20,
    "student_accuracy_high": 0.70,
    "mixed_group_rate": 1 / 3,
    "max_format_failure_rate": 0.15,
    "min_real_per_class": 12,
}


def bundle(root, split):
    data = root / DATA_DIR
    pin = file_sha(data / "manifest.json")
    student = {row["case_id"]: row for row in facts.load_bundle(data, pin, split=split)}
    probes = facts.load_bundle(data, pin, split=split, view="judge")
    return pin, student, probes


def capture_rows(path, public, input_path):
    manifest = evidence._read(path / "manifest.json")
    if manifest["input_sha256"] != file_sha(input_path):
        raise ValueError(f"Input binding mismatch in {path}")
    return [evidence._read(path / f"{i:04d}.json") for i in range(len(public))]


def freeze(root):
    pin, _, _ = bundle(root, "screen")
    evidence._confirm(
        root / "screen-protocol.json",
        {
            "data_sha256": pin,
            "gates": GATES,
            "source_sha256": file_sha(Path(__file__)),
            "band_rule": "largest rate of mixed real rewards, lower band breaks ties",
        },
    )


def prepare(root, split, with_student):
    pin, student, probes = bundle(root, split)
    if split == "acceptance":
        report = evidence._read(root / "screen-report.json")
        if report["chosen_band"] is None or report["data_sha256"] != pin:
            raise ValueError("Development screen did not select a configuration")
    else:
        freeze(root)
    requests = []
    for row in probes:
        case_id = row["case_id"]
        requests.append(
            {
                "observation_id": row["observation_id"],
                "prompt": student[case_id]["prompt"],
                "candidate": row["candidate"],
            }
        )
    # Repeat one fixed probe per source to measure consistency without cache reuse.
    first_by_case = {}
    for row in probes:
        first_by_case.setdefault(row["case_id"], row["observation_id"])
    original = {row["observation_id"]: row for row in requests}
    for observation in first_by_case.values():
        requests.append(
            {
                **original[observation],
                "observation_id": digest(["repeat", observation]),
                "seed": 8028,
            }
        )
    if with_student:
        rows = capture_rows(
            root / f"student-{split}", student, root / DATA_DIR / f"student-{split}.json"
        )
        if [row["case_id"] for row in rows] != list(student):
            raise ValueError("Student output delivery order changed")
        for row in rows:
            for i, draw in enumerate(row["draws"]):
                requests.append(
                    {
                        "observation_id": digest(["student", row["case_id"], i]),
                        "prompt": student[row["case_id"]]["prompt"],
                        "candidate": draw["candidate"],
                    }
                )
    requests.sort(key=lambda row: row["observation_id"])
    evidence._confirm(root / f"{split}-judge-input.json", requests)


def score_stats(pairs):
    by_truth = {
        value: [result for truth, result in pairs if truth == value] for value in ("pass", "fail")
    }
    rates = {
        value: sum(x == value for x in observed) / len(observed) if observed else None
        for value, observed in by_truth.items()
    }
    return {
        "counts": {key: len(values) for key, values in by_truth.items()},
        "rates": rates,
        "balanced_accuracy": statistics.mean(rates.values())
        if None not in rates.values()
        else None,
    }


def score(root, split):
    pin, public, probes = bundle(root, split)
    protocol = evidence._read(root / "screen-protocol.json")
    if protocol["data_sha256"] != pin or protocol["source_sha256"] != file_sha(Path(__file__)):
        raise ValueError("Qualification protocol changed")
    requests_path = root / f"{split}-judge-input.json"
    requests = evidence._read(requests_path)
    rows = capture_rows(root / f"judge-{split}", requests, requests_path)
    if [row["observation_id"] for row in rows] != [item["observation_id"] for item in requests]:
        raise ValueError("Judge receipts differ from frozen request order")
    results = {row["observation_id"]: row["verdict"] for row in rows}
    private = facts.load_bundle(root / DATA_DIR, pin, split=split, view="private")
    pairs = defaultdict(list)
    band_probes = defaultdict(list)
    for item in private["probes"]:
        result = results[item["observation_id"]]
        truth = "pass" if item["score"]["exact"] else "fail"
        pairs[item["family"]].append((truth, result))
        band_probes[public[item["case_id"]]["band"]].append((truth, result))
    first_by_case = {}
    for item in probes:
        first_by_case.setdefault(item["case_id"], item["observation_id"])
    repeatable = sum(
        results[key] is not None and results[key] == results[digest(["repeat", key])]
        for key in first_by_case.values()
    ) / len(first_by_case)
    available = sum(row["verdict"] is not None for row in rows) / len(rows)
    probe_stats = score_stats([pair for group in pairs.values() for pair in group])
    swap_rejection = score_stats(pairs["swap"])["rates"]["fail"]
    profile_pass = (
        available >= GATES["availability"]
        and probe_stats["balanced_accuracy"] >= GATES["balanced_accuracy"]
        and swap_rejection >= GATES["swap_rejection"]
        and repeatable >= GATES["repeatability"]
    )
    times = [row["seconds"] for row in rows]
    report = {
        "data_sha256": pin,
        "judge_input_sha256": file_sha(requests_path),
        "judge_manifest_sha256": file_sha(root / f"judge-{split}" / "manifest.json"),
        "probes": probe_stats,
        "by_family": {key: score_stats(rows) for key, rows in pairs.items()},
        "by_band": {str(band): score_stats(rows) for band, rows in band_probes.items()},
        "judge_profile_passed": profile_pass,
        "availability": available,
        "repeatability": repeatable,
        "median_seconds": statistics.median(times),
        "p95_seconds": statistics.quantiles(times, n=20, method="inclusive")[-1],
    }
    if split == "screen":
        captures = capture_rows(
            root / "student-screen", public, root / DATA_DIR / "student-screen.json"
        )
        cases = {row["case_id"]: row for row in private["cases"]}
        grouped = defaultdict(list)
        for row in captures:
            expected = cases[row["case_id"]]["facts"]
            group = []
            for i, draw in enumerate(row["draws"]):
                parsed = facts.score_answer(draw["candidate"], expected)
                usable = parsed.format_valid and not draw["truncated"]
                exact = parsed.exact and usable
                observed = results[digest(["student", row["case_id"], i])]
                group.append((usable, exact, observed))
            grouped[row["band"]].append(group)
        criteria = {}
        for band, groups in grouped.items():
            draws = [draw for group in groups for draw in group]
            factual_accuracy = sum(exact for _, exact, _ in draws) / len(draws)
            format_failure = sum(not parsed for parsed, _, _ in draws) / len(draws)
            # A failed format is unsuitable as evidence of a factual contrast.
            clean_mixed = sum(
                any(exact and observed == "pass" for _, exact, observed in group)
                and any(
                    parsed and not exact and observed == "fail" for parsed, exact, observed in group
                )
                for group in groups
            ) / len(groups)
            real = score_stats(
                [
                    ("pass" if exact else "fail", observed)
                    for parsed, exact, observed in draws
                    if parsed
                ]
            )
            passed = (
                all(n >= GATES["min_real_per_class"] for n in real["counts"].values())
                and real["balanced_accuracy"] >= GATES["balanced_accuracy"]
                and GATES["student_accuracy_low"]
                <= factual_accuracy
                <= GATES["student_accuracy_high"]
                and format_failure <= GATES["max_format_failure_rate"]
                and clean_mixed >= GATES["mixed_group_rate"]
            )
            criteria[band] = dict(
                prompts=len(groups),
                draws=len(draws),
                factual_accuracy=factual_accuracy,
                format_failure_rate=format_failure,
                clean_mixed_group_rate=clean_mixed,
                judge_on_parsed_student=real,
                passed=passed,
            )
        eligible = [band for band, row in criteria.items() if row["passed"]]
        report["chosen_band"] = (
            min(eligible, key=lambda band: (-criteria[band]["clean_mixed_group_rate"], band))
            if profile_pass and eligible
            else None
        )
        report["student_bands"] = {str(band): row for band, row in criteria.items()}
    evidence._confirm(root / f"{split}-report.json", report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "prepare", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=("screen", "acceptance"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.action == "freeze":
        if args.split != "screen":
            raise ValueError("Freeze the development protocol before acceptance")
        freeze(root)
    elif args.action == "prepare":
        prepare(root, args.split, args.split == "screen")
    else:
        score(root, args.split)


if __name__ == "__main__":
    main()
