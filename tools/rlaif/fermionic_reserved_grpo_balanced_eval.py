"""Evaluate the final balanced GRPO checkpoint on the original frozen paired panel."""

import argparse
import tempfile
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from tools.rlaif import fermionic_reserved_grpo_extended_eval as panel
from tools.rlaif.answer_key_campaign import REPO, PublicTask, digest_file, read
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_adapter_run import _locked, _match_or_write, paired_statistics
from tools.rlaif.fermionic_reserved_grpo_eval import masked_policy_check
from tools.rlaif.fermionic_student_smoke import load_model
from tools.rlaif.fermionic_warmstart_reasoning import sample
from tools.rlaif.fermionic_warmstart_screen import SOURCE
from tools.student_rl14b.runtime import INITIAL
from tools.student_rl14b.state import adapter_hash
from tools.student_rl14b_eval.adapter import copy_frozen_adapter

VERSION = "fermionic-reserved-grpo-balanced-eval-v1"
MIN_UPDATES = 12
FROZEN = REPO / "artifacts/rlaif-fermionic-reserved-grpo-18h-v1/evaluation/plan.json"


def protocol() -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any]]:
    tasks, frozen = panel.inputs()
    panel.require(read(FROZEN) == frozen, "Frozen evaluation protocol changed")
    return (
        tasks,
        frozen,
        {
            "version": VERSION,
            "frozen_panel_sha256": digest_file(FROZEN),
            "evaluation_source_sha256": digest_file(Path(__file__)),
            "minimum_optimizer_updates": MIN_UPDATES,
            "selection": "last verified checkpoint only",
            "policy": "complete both arms and both cohorts before opening references",
        },
    )


def prepare(root: Path) -> None:
    _, frozen, provenance = protocol()
    out = root / panel.EVAL
    with _locked(out):
        _match_or_write(out / "plan.json", frozen)
        _match_or_write(out / "protocol.json", provenance)


def prepared(root: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    tasks, frozen, provenance = protocol()
    out = root / panel.EVAL
    panel.require(
        read(out / "plan.json") == frozen and read(out / "protocol.json") == provenance,
        "Expected the precommitted balanced evaluation protocol",
    )
    return tasks, frozen


def selection(root: Path) -> tuple[Path, dict[str, Any]]:
    from tools.rlaif.fermionic_reserved_grpo_balanced import selected_checkpoint

    training = root / "training"
    checkpoint, descriptor = selected_checkpoint(training)
    updates = descriptor["updates"]
    panel.require(
        type(updates) is int and MIN_UPDATES <= updates <= 22, "Insufficient verified updates"
    )
    weights = checkpoint / "adapter.safetensors"
    return weights, {
        **descriptor,
        "final_training_sha256": digest_file(training / "final.json"),
        "adapter_file_sha256": digest_file(weights),
    }


def pinned(root: Path) -> tuple[Path, dict[str, Any]]:
    weights, selection_record = selection(root)
    panel.require(
        read(root / panel.EVAL / "adapter-selection.json") == selection_record,
        "The selected final checkpoint changed",
    )
    return weights, selection_record


def arm_plan(root: Path, cohort: str, arm: str, policy: str) -> dict[str, str]:
    return {
        **panel.arm_plan(root, cohort, arm, policy),
        "balanced_evaluation_sha256": digest_file(root / panel.EVAL / "protocol.json"),
    }


def verify_arm(
    folder: Path, binding: dict[str, str], slots: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    manifest = read(folder / "manifest.json")
    policy = binding["policy_sha256"]
    panel.require(
        read(folder / "plan.json") == binding
        and manifest["policy_sha256"] == policy
        and manifest["plan_sha256"] == digest_file(folder / "plan.json")
        and set(manifest["receipts"]) == {f"{i:02d}.json" for i in range(panel.CASES)},
        "Require a complete comparison arm for the frozen cohort",
    )
    rows = []
    for i, slot in enumerate(slots):
        path = folder / f"{i:02d}.json"
        panel.require(
            digest_file(path) == manifest["receipts"][path.name], "Captured draws changed"
        )
        row = read(path)
        masked_policy_check(row, slot, policy)
        rows.append(row)
    return rows


def capture(root: Path, cohort: str, arm: str) -> None:
    tasks, frozen = prepared(root)
    out = root / panel.EVAL
    weights, checkpoint = pinned(root)
    policy = INITIAL if arm == "baseline" else str(checkpoint["adapter_sha256"])
    binding = arm_plan(root, cohort, arm, policy)
    cohort_root = out / cohort
    cohort_root.mkdir(mode=0o700, exist_ok=True)
    folder = cohort_root / arm
    slots = frozen["schedule"][cohort]
    with _locked(out / ".gpu1"), _locked(folder):
        _match_or_write(folder / "plan.json", binding)
        if (folder / "manifest.json").exists():
            verify_arm(folder, binding, slots)
            return
        launch = Path(tempfile.mkdtemp(dir=folder, prefix="launch-"))
        torch, model, tokenizer = load_model(launch / "runtime")
        if arm == "adapter":
            copy_frozen_adapter(model, weights, policy)
        model.requires_grad_(False)
        panel.require(adapter_hash(model) == policy, "Loaded a different comparison policy")
        receipts = {}
        for i, (task, slot) in enumerate(zip(tasks[cohort], slots, strict=True)):
            receipt = folder / f"{i:02d}.json"
            if not receipt.exists():
                begin = time.monotonic()
                prompt, draws = sample(
                    torch,
                    model,
                    tokenizer,
                    PublicTask(task["case_id"], task["prompt"]),
                    slot["index"],
                )
                row = {
                    **slot,
                    "policy_sha256": policy,
                    "prompt_ids": prompt,
                    "draws": draws,
                    "seconds": time.monotonic() - begin,
                }
                masked_policy_check(row, slot, policy)
                _match_or_write(receipt, row)
            masked_policy_check(read(receipt), slot, policy)
            receipts[receipt.name] = digest_file(receipt)
            print(f"{cohort} {arm}: {i + 1}/{panel.CASES}", flush=True)
        panel.require(adapter_hash(model) == policy, "Inference changed the comparison policy")
        _match_or_write(
            folder / "manifest.json",
            {
                "plan_sha256": digest_file(folder / "plan.json"),
                "policy_sha256": policy,
                "receipts": receipts,
            },
        )


def reduce_case(
    left: dict[str, Any],
    right: dict[str, Any],
    truth: Fraction,
    diagnostics: dict[str, Counter[str]],
) -> tuple[int, int, int, int]:
    panel.require(left["prompt_ids"] == right["prompt_ids"], "Unmatched evaluation prompts")
    counts = []
    for arm, row in zip(panel.ARMS, (left, right), strict=True):
        draws = row["draws"]
        values = [None if d["capped"] else final_answer(d["text"]) for d in draws]
        counts.append((values.count(truth), sum(v is not None for v in values)))
        diagnostics[arm]["capped"] += sum(d["capped"] for d in draws)
        diagnostics[arm]["tokens"] += sum(len(d["token_ids"]) for d in draws)
        diagnostics[arm]["mixed_cases"] += truth in values and any(
            v is not None and v != truth for v in values
        )
    (base_correct, base_parsed), (adapter_correct, adapter_parsed) = counts
    return base_correct, base_parsed, adapter_correct, adapter_parsed


def score(root: Path) -> dict[str, Any]:
    tasks, frozen = prepared(root)
    out = root / panel.EVAL
    _, checkpoint = pinned(root)
    policies = {"baseline": INITIAL, "adapter": checkpoint["adapter_sha256"]}
    captures: dict[str, dict[str, list[dict[str, Any]]]] = {}
    manifests: dict[str, dict[str, str]] = {}
    for cohort in panel.COHORTS:
        captures[cohort] = {}
        manifests[cohort] = {}
        for arm in panel.ARMS:
            folder = out / cohort / arm
            captures[cohort][arm] = verify_arm(
                folder, arm_plan(root, cohort, arm, policies[arm]), frozen["schedule"][cohort]
            )
            manifests[cohort][arm] = digest_file(folder / "manifest.json")
    references = (
        SOURCE / "holdout/reference.json",
        panel.FRESH / "reference.json",
    )
    pooled = []
    summaries = {}
    case_deltas = []
    for i, (cohort, reference) in enumerate(zip(panel.COHORTS, references, strict=True)):
        panel.require(digest_file(reference) == frozen["references"][cohort], "Reference changed")
        keys = read(reference)
        diagnostics: dict[str, Counter[str]] = {arm: Counter() for arm in panel.ARMS}
        statistics = []
        for task, left, right in zip(
            tasks[cohort], captures[cohort]["baseline"], captures[cohort]["adapter"], strict=True
        ):
            truth = Fraction(keys[task["case_id"]])
            values = reduce_case(left, right, truth, diagnostics)
            statistics.append(values)
            case_deltas.append(
                {
                    "case_id": task["case_id"],
                    "cohort": cohort,
                    "target": task["stratum"],
                    "exact_delta": values[2] - values[0],
                }
            )
        pooled.extend(statistics)
        summaries[cohort] = {
            "statistics": paired_statistics(
                statistics, panel.STATISTICS_SEED + 1 + i, panel.DRAWS, version=panel.VERSION
            ),
            "rollout_diagnostics": {arm: dict(value) for arm, value in diagnostics.items()},
        }
    report = {
        "case_count": len(pooled),
        "draws_per_case": panel.DRAWS,
        "complete_cohorts": list(panel.COHORTS),
        "checkpoint": checkpoint,
        "plan_sha256": digest_file(out / "plan.json"),
        "protocol_sha256": digest_file(out / "protocol.json"),
        "manifests": manifests,
        "pooled": paired_statistics(
            pooled, panel.STATISTICS_SEED, panel.DRAWS, version=panel.VERSION
        ),
        "cohorts": summaries,
        "case_deltas": case_deltas,
    }
    _match_or_write(out / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "select", "capture", "score"):
        action = subcommands.add_parser(name)
        action.add_argument("root", type=Path)
        if name == "capture":
            action.add_argument("--cohort", choices=panel.COHORTS, required=True)
            action.add_argument("--arm", choices=panel.ARMS, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.action == "prepare":
        prepare(root)
    elif args.action == "select":
        prepared(root)
        with _locked(root / panel.EVAL):
            _, row = selection(root)
            _match_or_write(root / panel.EVAL / "adapter-selection.json", row)
            print(row, flush=True)
    elif args.action == "capture":
        capture(root, args.cohort, args.arm)
    else:
        with _locked(root / panel.EVAL):
            print(score(root)["pooled"], flush=True)


if __name__ == "__main__":
    main()
