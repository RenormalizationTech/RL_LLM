"""Audit a finished linear-system campaign using the sealed substitution oracle."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.rlaif import linear_rlaif as linear
from tools.student_rl14b.contracts import file_sha


def _bootstrap(deltas: list[float]) -> dict:
    items = np.asarray(deltas)
    rng = np.random.default_rng(563662)
    draws = rng.integers(0, len(items), size=(5_000, len(items)))
    endpoints = np.quantile(items[draws].mean(axis=1), [0.025, 0.975])
    return {"estimate": float(items.mean()), "interval_95": list(map(float, endpoints))}


def audit_training(root: Path, work: Path) -> dict:
    cases = {row["case_id"]: row for row in linear.data(root, "key-train.json")}
    counts: Counter = Counter()
    for folder in sorted(work.glob("attempt-*")):
        if not (folder / "receipt.json").exists() or not (folder / "rewards.json").exists():
            continue
        receipt = evidence._read(folder / "receipt.json")
        counts[f"attempt_{receipt['status']}"] += 1
        batch = evidence._read(folder / "originals.json")
        report = evidence._read(folder / "rewards.json")
        if report["originals_sha256"] != file_sha(folder / "originals.json"):
            raise ValueError("Training audit tried to read unmatched rewards")
        slots = {row["slot_id"]: row for row in batch["slots"]}
        for row in report["results"]:
            model = row["result"].get("verdict")
            if model not in ("pass", "fail"):
                continue
            draw = slots[row["slot_id"]]
            flags = linear.rows_satisfied(cases[draw["problem_id"]], draw["candidate"])
            if flags is None or draw["truncated"]:
                continue
            counts["audited_judgments"] += 1
            counts["disagreed"] += int((model == "pass") != all(flags))
            counts["wrong_vectors"] += int(not all(flags))
            counts["falsely_accepted"] += int(model == "pass" and not all(flags))
    report = dict(counts)
    observed = counts["audited_judgments"]
    negatives = counts["wrong_vectors"]
    report["disagreement_rate"] = counts["disagreed"] / observed if observed else None
    report["false_accept_rate"] = counts["falsely_accepted"] / negatives if negatives else None
    evidence._confirm(work / "offline-reward-audit.json", report)
    return report


def compare(root: Path, work: Path) -> dict:
    keys = {q["case_id"]: q for q in linear.data(root, "key-holdout.json")}
    public_file = work / "evaluation-input.json"
    public = evidence._read(public_file)
    per_arm = {}
    results = {}
    settings = None
    for out in sorted(work.glob("eval-*")):
        if not out.is_dir():
            continue
        stamp = evidence._read(out / "receipt.json")
        manifest = evidence._read(out / "manifest.json", stamp["manifest_sha256"])
        if manifest["input_sha256"] != file_sha(public_file) or stamp["cases"] != len(public):
            raise ValueError(f"Wrong evaluation data in {out}")
        same = {
            k: manifest[k]
            for k in ("initial_adapter_sha256", "eval_seed", "draws", "sampler", "prompt_template")
        }
        same["prefill_vector"] = manifest.get("prefill_vector", False)
        if settings is not None and settings != same:
            raise ValueError("Evaluation settings must agree across arms")
        settings = same
        counts: Counter = Counter()
        rates = []
        seeds = []
        for i, item in enumerate(public):
            filename = f"{i:04d}.json"
            gathered = evidence._read(out / filename, stamp["files_sha256"][filename])
            case = keys[item["case_id"]]
            if gathered["case_id"] != case["case_id"]:
                raise ValueError("Evaluation receipts are out of order")
            exact = 0
            seeds.append(tuple(draw["seed"] for draw in gathered["draws"]))
            for draw in gathered["draws"]:
                flags = linear.rows_satisfied(case, draw["candidate"])
                complete = flags is not None and not draw["truncated"]
                exact += int(complete and all(flags))
                counts["draws"] += 1
                counts["parseable"] += int(complete)
                counts["truncated"] += int(draw["truncated"])
            rates.append(exact / len(gathered["draws"]))
            counts["exact"] += exact
        name = out.name.removeprefix("eval-")
        per_arm[name] = rates, seeds
        results[name] = {
            **counts,
            "accuracy_given_parse": counts["exact"] / counts["parseable"]
            if counts["parseable"]
            else None,
            "manifest_sha256": file_sha(out / "manifest.json"),
        }
    base, seeds = per_arm["base"]
    for rates, other in per_arm.values():
        if other != seeds or len(rates) != len(base):
            raise ValueError("Unmatched held-out samples")
    comparisons = {
        arm: _bootstrap([a - b for a, b in zip(rates, base, strict=True)])
        for arm, (rates, _) in per_arm.items()
        if arm != "base"
    }
    matched = {}
    for arm, (rates, _) in per_arm.items():
        suffix = arm.removeprefix("rlaif-")
        control = f"format-{suffix}"
        if arm.startswith("rlaif-") and control in per_arm:
            matched[arm] = _bootstrap(
                [a - b for a, b in zip(rates, per_arm[control][0], strict=True)]
            )
    shuffled = {}
    paired_dpo = []
    for arm, (rates, _) in per_arm.items():
        control = f"shuffled-{arm.removeprefix('dpo-')}"
        if arm.startswith("dpo-") and control in per_arm:
            paired_dpo.append((rates, per_arm[control][0]))
            shuffled[arm] = _bootstrap(
                [a - b for a, b in zip(rates, per_arm[control][0], strict=True)]
            )
    report = {
        "cases": len(public),
        "arms": results,
        "against_base": comparisons,
        "against_format": matched,
        "against_shuffled": shuffled,
    }
    if paired_dpo:
        mean_dpo = np.asarray([arm for arm, _ in paired_dpo]).mean(axis=0)
        mean_control = np.asarray([control for _, control in paired_dpo]).mean(axis=0)
        pooled = {
            "against_base": _bootstrap((mean_dpo - np.asarray(base)).tolist()),
            "against_shuffled": _bootstrap((mean_dpo - mean_control).tolist()),
        }
        report["pooled_dpo"] = pooled
        report["dpo_heldout_learning_signal"] = (
            len(paired_dpo) >= 2
            and all(item["interval_95"][0] > 0 for item in pooled.values())
            and all(np.mean(arm) > np.mean(base) for arm, _ in paired_dpo)
        )
    evidence._confirm(work / "evaluation-report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit-training", "compare"))
    parser.add_argument("root", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    operation = audit_training if args.action == "audit-training" else compare
    print(operation(args.root.resolve(strict=True), args.work.resolve(strict=True)), flush=True)


if __name__ == "__main__":
    main()
