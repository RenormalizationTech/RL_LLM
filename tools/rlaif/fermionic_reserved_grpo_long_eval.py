"""Frozen 48-problem paired evaluation with the same 8,192-token decoder as GRPO."""

import argparse
import tempfile
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from tools.rlaif import fermionic_reserved_grpo_extended_eval as panel
from tools.rlaif import fermionic_reserved_long_sampler as decoding
from tools.rlaif.answer_key_campaign import REPO, PublicTask, digest_file, read
from tools.rlaif.fermionic_adapter_run import _locked, _match_or_write, paired_statistics
from tools.rlaif.fermionic_reserved_grpo_balanced_eval import reduce_case
from tools.rlaif.fermionic_student_smoke import load_model
from tools.rlaif.fermionic_warmstart_screen import SOURCE
from tools.student_rl14b.runtime import INITIAL
from tools.student_rl14b.state import adapter_hash
from tools.student_rl14b_eval.adapter import copy_frozen_adapter

VERSION = "fermionic-reserved-grpo-long-eval-v1"
MIN_UPDATES, EVAL_INDEX = 12, 25_000
FROZEN = REPO / "artifacts/rlaif-fermionic-reserved-grpo-18h-v1/evaluation/plan.json"


def protocol() -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    tasks, frozen = panel.inputs()
    panel.require(read(FROZEN) == frozen, "Original frozen panel changed")
    schedule: dict[str, list[dict[str, int | str]]] = {}
    for offset, (cohort, rows) in enumerate(tasks.items()):
        schedule[cohort] = []
        for i, case in enumerate(rows):
            index = EVAL_INDEX + offset * panel.CASES + i
            schedule[cohort].append(
                {"case_id": case["case_id"], "index": index, **decoding.stage_seeds(index)}
            )
    return tasks, {
        "version": VERSION,
        "original_panel_sha256": digest_file(FROZEN),
        "sources_sha256": {
            str(path.relative_to(REPO)): digest_file(path)
            for path in (
                Path(__file__).resolve(),
                Path(decoding.__file__).resolve(),
                REPO / "tools/rlaif/fermionic_reserved_grpo_balanced_eval.py",
            )
        },
        "minimum_optimizer_updates": MIN_UPDATES,
        "generated_cap": decoding.CAP,
        "first_thinking_stage": decoding.FIRST_PREFIX,
        "forced_close_boundary": decoding.THINK_PREFIX,
        "reserve": decoding.RESERVE,
        "draws": decoding.DRAWS,
        "schedule": schedule,
        "references": frozen["references"],
        "checkpoint_selection": "last verified commit only",
        "reference_access": "verify both arms and all cases before opening references",
    }


def prepared(root: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    tasks, plan = protocol()
    panel.require(read(root / panel.EVAL / "plan.json") == plan, "Frozen long evaluation changed")
    return tasks, plan


def selection(root: Path, *, pinned: bool) -> tuple[Path, dict[str, Any]]:
    from tools.rlaif.fermionic_reserved_grpo_long import selected_checkpoint

    training = root / "training"
    directory, descriptor = selected_checkpoint(training)
    updates = descriptor["updates"]
    panel.require(
        type(updates) is int and MIN_UPDATES <= updates <= 20, "Need at least 12 committed updates"
    )
    weights = directory / "adapter.safetensors"
    record = {
        **descriptor,
        "adapter_file_sha256": digest_file(weights),
        "final_training_sha256": digest_file(training / "final.json"),
    }
    record_path = root / panel.EVAL / "adapter-selection.json"
    if pinned:
        panel.require(read(record_path) == record, "Evaluation checkpoint selection changed")
    else:
        _match_or_write(record_path, record)
    return weights, record


def binding(root: Path, cohort: str, arm: str, policy: str) -> dict[str, str]:
    return {
        "plan_sha256": digest_file(root / panel.EVAL / "plan.json"),
        "cohort": cohort,
        "arm": arm,
        "policy_sha256": policy,
    }


def valid_row(row: dict[str, Any], slot: dict[str, Any], policy: str) -> None:
    panel.require(
        all(row[field] == value for field, value in slot.items())
        and row["policy_sha256"] == policy
        and row["prompt_ids"]
        and len(row["draws"]) == decoding.DRAWS,
        "Evaluation sample does not match the frozen policy or RNG schedule",
    )
    for draw in row["draws"]:
        decoding.validate_draw(draw)


def verify_arm(
    root: Path, spec: dict[str, str], slots: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    out = root / panel.EVAL / spec["cohort"] / spec["arm"]
    manifest = read(out / "manifest.json")
    panel.require(
        read(out / "plan.json") == spec
        and manifest["plan_sha256"] == digest_file(out / "plan.json")
        and set(manifest["receipts"]) == {f"{i:02d}.json" for i in range(panel.CASES)},
        "Expected the complete frozen comparison arm",
    )
    rows = []
    for i, slot in enumerate(slots):
        path = out / f"{i:02d}.json"
        panel.require(digest_file(path) == manifest["receipts"][path.name], "Captured draw changed")
        row = read(path)
        valid_row(row, slot, spec["policy_sha256"])
        rows.append(row)
    return rows


def capture(root: Path, cohort: str, arm: str) -> None:
    tasks, plan = prepared(root)
    weights, checkpoint = selection(root, pinned=True)
    policy = str(checkpoint["adapter_sha256"]) if arm == "adapter" else INITIAL
    spec = binding(root, cohort, arm, policy)
    slots = plan["schedule"][cohort]
    eval_root = root / panel.EVAL
    folder = eval_root / cohort / arm
    folder.parent.mkdir(mode=0o700, exist_ok=True)
    with _locked(eval_root / ".gpu1"), _locked(folder):
        _match_or_write(folder / "plan.json", spec)
        if (folder / "manifest.json").is_file():
            verify_arm(root, spec, slots)
            return
        launch = Path(tempfile.mkdtemp(dir=folder, prefix="launch-"))
        torch, model, tokenizer = load_model(launch / "runtime")
        if arm == "adapter":
            copy_frozen_adapter(model, weights, policy)
        model.requires_grad_(False)
        panel.require(adapter_hash(model) == policy, "Loaded the wrong policy")
        hashes = {}
        for i, (task, slot) in enumerate(zip(tasks[cohort], slots, strict=True)):
            path = folder / f"{i:02d}.json"
            if not path.is_file():
                start = time.monotonic()
                prompt, draws = decoding.sample(
                    torch,
                    model,
                    tokenizer,
                    PublicTask(task["case_id"], task["prompt"]),
                    slot["index"],
                )
                row = {
                    **slot,
                    "prompt_ids": prompt,
                    "draws": draws,
                    "policy_sha256": policy,
                    "seconds": time.monotonic() - start,
                }
                valid_row(row, slot, policy)
                _match_or_write(path, row)
            valid_row(read(path), slot, policy)
            hashes[path.name] = digest_file(path)
            print(f"{cohort} {arm}: {i + 1}/{panel.CASES}", flush=True)
        panel.require(adapter_hash(model) == policy, "Inference changed the policy")
        _match_or_write(
            folder / "manifest.json",
            {"plan_sha256": digest_file(folder / "plan.json"), "receipts": hashes},
        )


def score(root: Path) -> dict[str, Any]:
    tasks, plan = prepared(root)
    _, checkpoint = selection(root, pinned=True)
    policies = {"baseline": INITIAL, "adapter": str(checkpoint["adapter_sha256"])}
    captures = {
        cohort: {
            arm: verify_arm(
                root, binding(root, cohort, arm, policies[arm]), plan["schedule"][cohort]
            )
            for arm in panel.ARMS
        }
        for cohort in panel.COHORTS
    }
    references = (SOURCE / "holdout/reference.json", panel.FRESH / "reference.json")
    pooled = []
    cohorts = {}
    deltas = []
    out = root / panel.EVAL
    for i, (cohort, path) in enumerate(zip(panel.COHORTS, references, strict=True)):
        panel.require(digest_file(path) == plan["references"][cohort], "Reference changed")
        keys = read(path)
        diag: dict[str, Counter[str]] = {arm: Counter() for arm in panel.ARMS}
        scores = []
        for task, left, right in zip(
            tasks[cohort], captures[cohort]["baseline"], captures[cohort]["adapter"], strict=True
        ):
            case = task["case_id"]
            parts = reduce_case(left, right, Fraction(keys[case]), diag)
            scores.append(parts)
            deltas.append(
                {
                    "case_id": case,
                    "cohort": cohort,
                    "target": task["stratum"],
                    "exact_delta": parts[2] - parts[0],
                }
            )
        pooled.extend(scores)
        cohorts[cohort] = {
            "statistics": paired_statistics(
                scores, panel.STATISTICS_SEED + 1 + i, decoding.DRAWS, version=VERSION
            ),
            "rollout_diagnostics": {arm: dict(counts) for arm, counts in diag.items()},
            "manifests": {
                arm: digest_file(out / cohort / arm / "manifest.json") for arm in panel.ARMS
            },
        }
    report = {
        "plan_sha256": digest_file(out / "plan.json"),
        "checkpoint": checkpoint,
        "case_count": len(pooled),
        "draws_per_case": decoding.DRAWS,
        "pooled": paired_statistics(pooled, panel.STATISTICS_SEED, decoding.DRAWS, version=VERSION),
        "cohorts": cohorts,
        "case_deltas": deltas,
    }
    _match_or_write(out / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "select", "capture", "score"):
        command = subcommands.add_parser(name)
        command.add_argument("root", type=Path)
        if name == "capture":
            command.add_argument("--cohort", choices=panel.COHORTS, required=True)
            command.add_argument("--arm", choices=panel.ARMS, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    out = root / panel.EVAL
    if args.action == "capture":
        capture(root, args.cohort, args.arm)
        return
    with _locked(out):
        if args.action == "prepare":
            _, plan = protocol()
            _match_or_write(out / "plan.json", plan)
        elif args.action == "select":
            prepared(root)
            print(selection(root, pinned=False)[1], flush=True)
        else:
            print(score(root)["pooled"], flush=True)


if __name__ == "__main__":
    main()
