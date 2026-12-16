"""Build controlled correction preferences from public inputs and binary model judgments."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.rlaif import totto_correction_data as data
from tools.rlaif import totto_correction_screen as correction
from tools.rlaif.totto_screen import capture_rows
from tools.student_rl14b.contracts import digest, file_sha

VERSION = "totto-correction-dpo-pairs-v1"
DATA_PIN = "f58744c5503b34f5d114a18e2b9299c137a7e6de75566c9a78d9dcc3172726bb"
GATES = {"availability": 0.98, "pair_yield": 0.80, "accuracy": 0.95, "min_train_pairs": 96}
TRAIN_PER_BAND = 64
PROMPT_PREFIX = data.PROMPT + "\n\nSource JSON\n"


def alternatives(prompt: str) -> list[str]:
    if not prompt.startswith(PROMPT_PREFIX):
        raise ValueError("Expected the public correction prompt")
    source = json.loads(prompt.removeprefix(PROMPT_PREFIX))
    if set(source) != {"draft", "table"} or set(source["table"]) != {"columns", "rows"}:
        raise ValueError("Candidate generation accepts only the public draft and table")
    draft = source["draft"]
    [span] = list(data._EXPR.finditer(draft))
    wrong = data._atom(span[0])
    if wrong is None:
        raise ValueError("Expected a supported draft value")
    candidates = set()
    for row in source["table"]["rows"]:
        for value in row:
            replacement = data._atom(value)
            if replacement is None or not data._plausible(wrong, replacement):
                continue
            candidate = data._substitute(draft, *span.span(), value)
            if data._span_ok(candidate, span.start(), value):
                candidates.add(candidate)
    return sorted(candidates)


def protocol(root: Path, parent: Path) -> dict[str, Any]:
    base = correction.freeze(parent)
    accepted = evidence._read(parent / "acceptance-report.json")
    if (
        base["data_sha256"] != DATA_PIN
        or accepted["data_sha256"] != DATA_PIN
        or accepted["judge_profile_passed"] is not True
        or accepted["protocol_sha256"] != file_sha(parent / "screen-protocol.json")
    ):
        raise ValueError("Expected the accepted compact correction data and judge profile")
    frozen = {
        "version": VERSION,
        "gates": GATES,
        "train_cases_per_band": TRAIN_PER_BAND,
        "data_sha256": DATA_PIN,
        "candidate_source_sha256": file_sha(Path(__file__)),
        "judge_profile": base["profile"],
        "judge_source_sha256": base["capture_source_sha256"],
        "acceptance_sha256": file_sha(parent / "acceptance-report.json"),
        "design": "One pair per case with exactly one judge pass, nearest-length judge fail",
    }
    evidence._confirm(root / "pair-protocol.json", frozen)
    return frozen


def prepare(root: Path, parent: Path, split: str) -> dict[str, int]:
    protocol(root, parent)
    if split == "train" and evidence._read(root / "screen-pair-audit.json")["passed"] is not True:
        raise ValueError("Pair construction must pass the development audit before training")
    public = correction.load_view(parent, DATA_PIN, f"student-{split}.json")
    if split == "train":
        rows = []
        for band in data.BANDS:
            group = [row for row in public if row["band"] == band]
            group.sort(key=lambda row: digest([VERSION, "subset", row["case_id"]]))
            if len(group) < TRAIN_PER_BAND:
                raise ValueError(f"Insufficient training cases in band {band}")
            rows.extend(group[:TRAIN_PER_BAND])
        public = rows
    observations = []
    by_case = []
    for row in public:
        choices = []
        for candidate in alternatives(row["prompt"]):
            observation_id = digest([VERSION, split, row["case_id"], candidate])
            observations.append(
                {
                    "observation_id": observation_id,
                    "prompt": row["prompt"],
                    "candidate": candidate,
                }
            )
            choices.append(observation_id)
        by_case.append({"case_id": row["case_id"], "band": row["band"], "observations": choices})
    observations.sort(key=lambda row: row["observation_id"])
    evidence._confirm(root / f"{split}-pair-inventory.json", by_case)
    evidence._confirm(root / f"{split}-judge-input.json", observations)
    return {"cases": len(public), "observations": len(observations)}


def _labeled_pairs(
    inventory: list, requests: dict, verdicts: dict
) -> tuple[list[dict[str, str]], dict[str, int]]:
    eligible = []
    outcomes = Counter()
    for case in inventory:
        candidates: dict[str | None, list] = defaultdict(list)
        for obs in case["observations"]:
            candidates[verdicts[obs]].append(requests[obs])
        if candidates[None]:
            outcomes["unavailable"] += 1
            continue
        if len(candidates["pass"]) != 1 or not candidates["fail"]:
            outcomes["zero_or_multiple_passes_or_no_reject"] += 1
            continue
        [chosen] = candidates["pass"]
        rejected = min(
            candidates["fail"],
            key=lambda row: (
                abs(len(row["candidate"]) - len(chosen["candidate"])),
                digest([VERSION, "reject", case["case_id"], row["observation_id"]]),
            ),
        )
        eligible.append(
            {
                "case_id": case["case_id"],
                "prompt": chosen["prompt"],
                "chosen": chosen["candidate"],
                "rejected": rejected["candidate"],
            }
        )
        outcomes["pairs"] += 1
    return eligible, dict(outcomes)


def audit(root: Path, parent: Path, split: str) -> dict[str, Any]:
    frozen = protocol(root, parent)
    prepare(root, parent, split)
    input_path = root / f"{split}-judge-input.json"
    input_rows = evidence._read(input_path)
    capture = root / f"judge-{split}"
    manifest = evidence._read(capture / "manifest.json")
    if (
        manifest["profile"] != frozen["judge_profile"]
        or manifest["source_sha256"] != frozen["judge_source_sha256"]
    ):
        raise ValueError("Unqualified judge capture")
    receipts = capture_rows(capture, input_rows, input_path)
    if [row["observation_id"] for row in receipts] != [row["observation_id"] for row in input_rows]:
        raise ValueError("Judge receipts do not match the frozen public candidate requests")
    requests = {row["observation_id"]: row for row in input_rows}
    verdicts = {receipt["observation_id"]: receipt["verdict"] for receipt in receipts}
    inventory = evidence._read(root / f"{split}-pair-inventory.json")
    pairs, outcomes = _labeled_pairs(inventory, requests, verdicts)

    # Read private examples only after constructing all pairs. The scorer audits the entire split.
    private = correction.load_view(parent, DATA_PIN, f"private/{split}.json")
    cases = {item["case_id"]: item for item in private["cases"]}
    stats = Counter()
    for case in inventory:
        reference = cases[case["case_id"]]
        truth = {
            obs: data.score_answer(requests[obs]["candidate"], reference)
            for obs in case["observations"]
        }
        stats["correct_candidate_in_pool"] += "exact" in truth.values()
        for obs, outcome in truth.items():
            if outcome == "exact":
                stats["true_positive"] += 1
                stats["accepted_true_positive"] += verdicts[obs] == "pass"
            else:
                stats["true_negative"] += 1
                stats["rejected_true_negative"] += verdicts[obs] == "fail"
    correct_pairs = sum(
        data.score_answer(row["chosen"], cases[row["case_id"]]) == "exact"
        and data.score_answer(row["rejected"], cases[row["case_id"]]) == "factual_miss"
        for row in pairs
    )
    availability = sum(verdict is not None for verdict in verdicts.values()) / len(input_rows)
    yield_rate = len(pairs) / len(inventory)
    recall = stats["accepted_true_positive"] / max(1, stats["true_positive"])
    specificity = stats["rejected_true_negative"] / max(1, stats["true_negative"])
    pair_accuracy = correct_pairs / max(1, len(pairs))
    passed = (
        availability >= GATES["availability"]
        and yield_rate >= GATES["pair_yield"]
        and min(recall, specificity, pair_accuracy) >= GATES["accuracy"]
        and (split != "train" or len(pairs) >= GATES["min_train_pairs"])
    )
    report = {
        "split": split,
        "cases": len(inventory),
        "judge_calls": len(input_rows),
        "outcomes": outcomes,
        "independent_scorer": dict(stats),
        "correct_pairs": correct_pairs,
        "judge_pairs": len(pairs),
        "availability": availability,
        "yield": yield_rate,
        "recall": recall,
        "specificity": specificity,
        "pair_accuracy": pair_accuracy,
        "passed": passed,
        "judge_manifest_sha256": file_sha(capture / "manifest.json"),
    }
    if passed and split == "train":
        path = root / "train-pairs.json"
        evidence._confirm(path, pairs)
        report["released_pairs_sha256"] = file_sha(path)
    evidence._confirm(root / f"{split}-pair-audit.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "audit"))
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("split", choices=("screen", "train"))
    args = parser.parse_args()
    command = prepare if args.action == "prepare" else audit
    print(
        command(args.root.resolve(strict=True), args.parent.resolve(strict=True), args.split),
        flush=True,
    )


if __name__ == "__main__":
    main()
