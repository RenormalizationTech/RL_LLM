"""Freeze, stage, and score the reference-free ToTTo correction pilot."""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.rlaif import totto_correction_data as data
from tools.rlaif import totto_qualification as qualification
from tools.rlaif.totto_screen import capture_rows, score_stats
from tools.student_rl14b.contracts import digest, file_sha

VERSION = "totto-correction-screen-v1"
DATA_DIR = "data-v2"
DRAWS = 4
GATES = {
    "availability": 0.98,
    "repeatability": 0.95,
    "probe_balanced_accuracy": 0.90,
    "probe_family_correctness": 0.95,
    "student_balanced_accuracy": 0.90,
    "student_factual_miss_rejection": 0.95,
    "min_real_per_factual_class": 12,
    "min_student_exact": 0.20,
    "max_student_exact": 0.70,
    "max_student_other_rate": 0.15,
    "min_mixed_fraction": 1 / 3,
}


def freeze(root: Path) -> dict[str, Any]:
    manifest_path = root / DATA_DIR / "manifest.json"
    manifest_pin = file_sha(manifest_path)
    manifest = evidence._read(manifest_path, manifest_pin)
    scorer_pin = file_sha(Path(data.__file__))
    if manifest["module_sha256"] != scorer_pin or manifest["metadata"]["variant"] != data.VERSION:
        raise ValueError("Correction bundle does not match the current scorer")
    protocol = {
        "version": VERSION,
        "data_sha256": manifest_pin,
        "screen_source_sha256": file_sha(Path(__file__)),
        "scorer_source_sha256": scorer_pin,
        "capture_source_sha256": file_sha(Path(qualification.__file__)),
        "profile": qualification.judge_profile("gemma", "correction"),
        "draws_per_prompt": DRAWS,
        "band_selection": "highest mixed factual fraction, then lower band",
        "gates": GATES,
    }
    evidence._confirm(root / "screen-protocol.json", protocol)
    return protocol


def load_view(root: Path, pin: str, name: str) -> Any:
    directory = root / DATA_DIR
    manifest = evidence._read(directory / "manifest.json", pin)
    return evidence._read(directory / name, manifest["files"][name])


def student_rows(root: Path, public: list[dict[str, Any]]) -> list[dict[str, Any]]:
    capture = root / "student-screen"
    manifest = evidence._read(capture / "manifest.json")
    if (
        manifest["draws"] != DRAWS
        or manifest["cap"] != qualification.STUDENT_CAP
        or manifest["source_sha256"] != file_sha(Path(qualification.__file__))
    ):
        raise ValueError("Student capture does not match the frozen protocol")
    rows = capture_rows(capture, public, root / DATA_DIR / "student-screen.json")
    if any(
        (row["case_id"], row["band"]) != (case["case_id"], case["band"])
        or len(row["draws"]) != DRAWS
        for row, case in zip(rows, public, strict=True)
    ):
        raise ValueError("Student capture does not match the frozen cases")
    return rows


def _observation(category: str, case_id: str, sample: int = 0) -> str:
    return digest([VERSION, category, case_id, sample])


def _case_map(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    table = {row["case_id"]: row for row in items}
    if not table or len(table) != len(items):
        raise ValueError("Expected unique, nonempty case IDs")
    return table


def _public(root: Path, split: str, pin: str) -> tuple[list, dict, list]:
    student = load_view(root, pin, f"student-{split}.json")
    probe = load_view(root, pin, f"public-{split}.json")
    case_map = _case_map(student)
    if len({row["observation_id"] for row in probe}) != len(probe) or {
        row["case_id"] for row in probe
    } != set(case_map):
        raise ValueError("Invalid judge probe coverage")
    return student, case_map, probe


def _probe_repeats(probes: list[dict[str, Any]]) -> dict[str, str]:
    options: dict[str, list[str]] = defaultdict(list)
    for probe in probes:
        options[probe["case_id"]].append(probe["observation_id"])
    repeated = {}
    for case_id, ids in options.items():
        chosen = sorted(ids)[int(_observation("repeat-choice", case_id)[:8], 16) % len(ids)]
        repeated[chosen] = _observation("repeat", chosen)
    return repeated


def prepare(root: Path, split: str) -> None:
    protocol = freeze(root)
    pin = protocol["data_sha256"]
    if split == "acceptance":
        screen = evidence._read(root / "screen-report.json")
        if screen["data_sha256"] != pin or screen["judge_profile_passed"] is not True:
            raise ValueError("Approval on development probes is required before acceptance")
    public, cases, probes = _public(root, split, pin)
    originals = {
        row["observation_id"]: {
            "observation_id": row["observation_id"],
            "candidate": row["candidate"],
            "prompt": cases[row["case_id"]]["prompt"],
        }
        for row in probes
    }
    requests = list(originals.values())
    for before, after in _probe_repeats(probes).items():
        requests.append({**originals[before], "observation_id": after, "seed": 8028})
    if split == "screen":
        for row in student_rows(root, public):
            case_id = row["case_id"]
            for i, draw in enumerate(row["draws"]):
                requests.append(
                    {
                        "observation_id": _observation("student", case_id, i),
                        "candidate": draw["candidate"],
                        "prompt": cases[case_id]["prompt"],
                    }
                )
    requests.sort(key=lambda row: row["observation_id"])
    evidence._confirm(root / f"{split}-judge-input.json", requests)


def _student_report(
    draws: list[dict[str, Any]], cases: dict[str, dict[str, Any]], verdicts: dict[str, str | None]
) -> dict[str, Any]:
    by_band: dict[int, list] = defaultdict(list)
    for row in draws:
        case_id = row["case_id"]
        group = []
        for i, draw in enumerate(row["draws"]):
            outcome = data.score_answer(
                draw["candidate"], cases[case_id], truncated=draw["truncated"]
            )
            if outcome not in data.OUTCOMES:
                raise ValueError(f"Unknown correction outcome: {outcome}")
            observed = verdicts[_observation("student", case_id, i)]
            group.append((outcome, observed))
        by_band[row["band"]].append(group)

    reports = {}
    for band, groups in sorted(by_band.items()):
        flat = [draw for group in groups for draw in group]
        exact = sum(outcome == "exact" for outcome, _ in flat)
        misses = sum(outcome == "factual_miss" for outcome, _ in flat)
        other = len(flat) - exact - misses
        factual_judge = score_stats(
            [
                ("pass" if outcome == "exact" else "fail", observed)
                for outcome, observed in flat
                if outcome != "format_or_collateral"
            ]
        )
        mixed_truth = sum(
            {outcome for outcome, _ in group} >= {"exact", "factual_miss"} for group in groups
        )
        mixed = sum(set(group) >= {("exact", "pass"), ("factual_miss", "fail")} for group in groups)
        passed = (
            min(exact, misses) >= GATES["min_real_per_factual_class"]
            and factual_judge["balanced_accuracy"] >= GATES["student_balanced_accuracy"]
            and factual_judge["rates"]["fail"] >= GATES["student_factual_miss_rejection"]
            and GATES["min_student_exact"] <= exact / len(flat) <= GATES["max_student_exact"]
            and other / len(flat) <= GATES["max_student_other_rate"]
            and mixed / len(groups) >= GATES["min_mixed_fraction"]
        )
        reports[str(band)] = {
            "prompts": len(groups),
            "draws": len(flat),
            "exact": exact,
            "factual_miss": misses,
            "format_or_collateral": other,
            "mixed_factual_prompts": mixed,
            "mixed_factual_prompts_offline": mixed_truth,
            "mixed_fraction": mixed / len(groups),
            "judge_on_factual_student": factual_judge,
            "judge_false_acceptance_other": sum(
                outcome == "format_or_collateral" and observed == "pass"
                for outcome, observed in flat
            ),
            "passed": passed,
        }
    return reports


def score(root: Path, split: str) -> dict[str, Any]:
    protocol = freeze(root)
    pin = protocol["data_sha256"]
    public, _, probes = _public(root, split, pin)
    requests_path = root / f"{split}-judge-input.json"
    requests = evidence._read(requests_path)
    capture = root / f"judge-{split}"
    manifest_path = capture / "manifest.json"
    manifest = evidence._read(manifest_path)
    if (
        manifest["profile"] != protocol["profile"]
        or manifest["source_sha256"] != protocol["capture_source_sha256"]
    ):
        raise ValueError("Judge profile or capture source changed")
    rows = capture_rows(capture, requests, requests_path)
    if [row["observation_id"] for row in rows] != [row["observation_id"] for row in requests]:
        raise ValueError("Judge receipts do not match the frozen requests")
    verdicts = {row["observation_id"]: row["verdict"] for row in rows}
    private = load_view(root, pin, f"private/{split}.json")
    cases = _case_map(private["cases"])
    if cases.keys() != _case_map(public).keys():
        raise ValueError("Public and private case IDs differ")
    gold = {row["observation_id"]: row for row in private["probes"]}
    if len(gold) != len(probes) or gold.keys() != {row["observation_id"] for row in probes}:
        raise ValueError("Public and private probe IDs differ")
    families: dict[str, list] = defaultdict(list)
    for probe in probes:
        obs = probe["observation_id"]
        label = gold[obs]
        outcome = data.score_answer(probe["candidate"], cases[probe["case_id"]])
        truth = "pass" if outcome == "exact" else "fail"
        if label["case_id"] != probe["case_id"] or label["verdict"] != truth:
            raise ValueError(f"Private probe disagrees with scorer: {obs}")
        families[label["family"]].append((truth, verdicts[obs]))
    probe_pairs = [pair for pairs in families.values() for pair in pairs]
    probe_stat = score_stats(probe_pairs)
    repeats = _probe_repeats(probes)
    availability = sum(row["verdict"] is not None for row in rows) / len(rows)
    repeatability = sum(
        verdicts[before] is not None and verdicts[before] == verdicts[after]
        for before, after in repeats.items()
    ) / len(repeats)
    family_rates = {
        name: sum(t == p for t, p in pairs) / len(pairs) for name, pairs in families.items()
    }
    judge_pass = (
        availability >= GATES["availability"]
        and repeatability >= GATES["repeatability"]
        and probe_stat["balanced_accuracy"] is not None
        and probe_stat["balanced_accuracy"] >= GATES["probe_balanced_accuracy"]
        and all(rate >= GATES["probe_family_correctness"] for rate in family_rates.values())
    )
    timings = [row["seconds"] for row in rows]
    report = {
        "version": VERSION,
        "data_sha256": pin,
        "protocol_sha256": file_sha(root / "screen-protocol.json"),
        "judge_input_sha256": file_sha(requests_path),
        "judge_manifest_sha256": file_sha(manifest_path),
        "judge_profile_passed": judge_pass,
        "probes": probe_stat,
        "family_rate": family_rates,
        "by_family": {key: score_stats(pairs) for key, pairs in families.items()},
        "availability": availability,
        "repeatability": repeatability,
        "median_seconds": statistics.median(timings),
        "p95_seconds": statistics.quantiles(timings, n=20, method="inclusive")[-1],
    }
    if split == "screen":
        bands = _student_report(student_rows(root, public), cases, verdicts)
        eligible = [band for band, values in bands.items() if values["passed"]]
        report["student_bands"] = bands
        report["chosen_band"] = (
            int(min(eligible, key=lambda band: (-bands[band]["mixed_fraction"], int(band))))
            if judge_pass and eligible
            else None
        )
    evidence._confirm(root / f"{split}-report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "prepare", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("split", choices=("screen", "acceptance"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    print(
        {
            "freeze": lambda: freeze(root),
            "prepare": lambda: prepare(root, args.split),
            "score": lambda: score(root, args.split),
        }[args.action](),
        flush=True,
    )


if __name__ == "__main__":
    main()
