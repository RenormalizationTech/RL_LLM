"""Score held-out rollouts against exact references after the GPU experiment."""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path
from typing import Any

from tools.rlaif.answer_key_campaign import (
    EVAL_COUNT,
    TRAIN_COUNT,
    digest_file,
    load_public,
    observation,
    read,
    write,
)
from tools.rlaif.answer_key_rewards import MODEL_NAMES
from tools.rlaif.canonical_tasks import final_answer
from tools.student_rl14b import runtime
from tools.student_rl14b.contracts import digest


def teacher_metrics(root: Path, phase: str) -> dict[str, Any]:
    tasks = load_public(root, "train")[: 6 if phase == "smoke" else TRAIN_COUNT]
    reference = read(root / "offline-audit" / "train-reference.json")
    metrics = {}
    for index, name in enumerate(MODEL_NAMES):
        counts = {"scheduled": len(tasks), "received": 0, "parseable": 0, "exact_correct": 0}
        for pos, task in enumerate(tasks):
            stage = "smoke" if pos < 6 else "expansion"
            content, receipt = observation(root / f"{stage}-teacher-{index}", index, task)
            if receipt is not None:
                counts["received"] += 1
            answer = final_answer(content) if content is not None else None
            if answer is not None:
                counts["parseable"] += 1
                counts["exact_correct"] += int(answer == Fraction(reference[task.case_id]))
        metrics[name] = counts
    return {
        "individual": metrics,
        "agreement": read(root / "offline-audit" / f"{phase}-audit.json"),
    }


def heldout_metrics(
    root: Path, folder: Path, manifest_sha: str, adapter_sha: str
) -> dict[str, Any]:
    tasks = load_public(root, "holdout")
    reference = read(root / "offline-audit" / "holdout-reference.json")
    manifest_path = folder / "manifest.json"
    manifest = read(manifest_path)
    if (
        len(tasks) != EVAL_COUNT
        or {task.case_id for task in tasks} != set(reference)
        or {p.stem for p in folder.glob("*.json") if p != manifest_path} != set(reference)
        or set(manifest["receipts"]) != set(reference)
        or manifest["adapter_sha256"] != adapter_sha
        or digest_file(manifest_path) != manifest_sha
    ):
        raise ValueError("Holdout manifest differs from the evaluated checkpoint or prompt set")
    totals = {"scheduled": 0, "parseable": 0, "truncated": 0, "exact_correct": 0}
    per_problem = {}
    receipts = {}
    pairs = {}
    for task in tasks:
        receipt = folder / f"{task.case_id}.json"
        batch = read(receipt)
        if (
            batch["case_id"] != task.case_id
            or batch["adapter_sha256"] != adapter_sha
            or digest_file(receipt) != manifest["receipts"][task.case_id]
            or [row["draw"] for row in batch["rows"]] != [0, 1]
        ):
            raise ValueError("Expected two original samples for each holdout task")
        exact = 0
        for row in batch["rows"]:
            truncated = row["truncated"]
            answer = None if truncated else final_answer(row["text"])
            correct = int(answer == Fraction(reference[task.case_id]))
            totals["scheduled"] += 1
            totals["truncated"] += int(truncated)
            totals["parseable"] += int(answer is not None)
            totals["exact_correct"] += correct
            exact += correct
        per_problem[task.case_id] = exact
        receipts[receipt.name] = manifest["receipts"][task.case_id]
        pairs[task.case_id] = [batch["prompt_ids"], batch["seed"]]
    return {
        **totals,
        "exact_by_problem": per_problem,
        "receipt_sha256": receipts,
        "prompt_and_seed_sha256": digest(pairs),
        "adapter_sha256": adapter_sha,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--outcome", required=True)
    args = parser.parse_args()
    root = args.root
    vault = root / "offline-audit"
    teachers = {
        phase: teacher_metrics(root, phase)
        for phase in ("smoke", "expansion")
        if (vault / f"{phase}-audit.json").is_file()
    }
    stages = [
        read(path)
        for stage in ("smoke", "expansion", "evaluate-smoke")
        if (path := root / f"student-{stage}" / "report.json").is_file()
    ]
    baseline = final_metrics = None
    if stages:
        smoke = stages[0]
        if smoke["stage"] != "smoke" or smoke["heldout_initial_manifest_sha256"] is None:
            raise ValueError("Student run does not have a completed baseline capture")
        baseline = heldout_metrics(
            root,
            root / "student-smoke/heldout-initial",
            smoke["heldout_initial_manifest_sha256"],
            runtime.INITIAL,
        )
        latest = stages[-1]
        if latest["heldout_final_manifest_sha256"] is not None:
            checkpoint = read(Path(latest["last_verified_checkpoint"]) / "manifest.json")
            final_metrics = heldout_metrics(
                root,
                root / f"student-{latest['stage']}/heldout-final",
                latest["heldout_final_manifest_sha256"],
                checkpoint["adapter_sha256"],
            )
            if final_metrics["prompt_and_seed_sha256"] != baseline["prompt_and_seed_sha256"]:
                raise ValueError("Initial and final holdout prompt IDs and seeds must match")
    write(
        args.output,
        {
            "outcome": args.outcome,
            "artifact_root": str(root),
            "protocol_sha256": digest_file(root / "protocol.json"),
            "reference_cross_check": read(vault / "reference-cross-check.json"),
            "problem_disjointness": read(vault / "problem-disjointness.json"),
            "teachers": teachers,
            "completed_updates": max((stage["completed_updates"] for stage in stages), default=0),
            "student_stages": stages,
            "heldout": {"initial": baseline, "final": final_metrics},
        },
    )


if __name__ == "__main__":
    main()
