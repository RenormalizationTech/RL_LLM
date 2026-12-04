"""Two-stratum paired evaluation for the bounded 18-GPU-hour reserved-thinking run."""

from __future__ import annotations

import argparse
import tempfile
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from tools.rlaif import fermionic_reserved_grpo_eval as pilot_eval
from tools.rlaif import fermionic_warmstart_reasoning as pilot
from tools.rlaif.answer_key_campaign import REPO, PublicTask, digest_file, read
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_adapter_run import _locked, _match_or_write, paired_statistics
from tools.rlaif.fermionic_student_smoke import load_model
from tools.rlaif.fermionic_warmstart_screen import SEED as PILOT_SEED
from tools.rlaif.fermionic_warmstart_screen import SOURCE, SOURCE_SHA
from tools.student_rl14b.contracts import digest
from tools.student_rl14b.runtime import INITIAL
from tools.student_rl14b.state import adapter_hash
from tools.student_rl14b_eval.adapter import copy_frozen_adapter

VERSION = "fermionic-reserved-grpo-extended-eval-v1"
COHORTS = ("archived_holdout", "new_operators")
ARMS = ("baseline", "adapter")
CASES, DRAWS = 24, 4
SEED = 745813609
STATISTICS_SEED = 931560713
EVAL = "evaluation"
FRESH = REPO / "artifacts/rlaif-fermionic-reserved-extended-new-eval-v1"
PILOT = REPO / "artifacts/rlaif-fermionic-reserved-grpo-eval-v1"
MIN_CASE_SECONDS = 360


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def inputs() -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    source_protocol = SOURCE / "protocol.json"
    require(digest_file(source_protocol) == SOURCE_SHA, "Original dataset protocol changed")
    original = read(source_protocol)
    old_public = SOURCE / "holdout/public.json"
    training = SOURCE / "training/public.json"
    require(
        digest_file(old_public) == original["holdout_public_sha256"]
        and digest_file(training) == original["training_public_sha256"],
        "Original holdout or training prompts changed",
    )
    excluded = {row["case_id"] for row in read(PILOT / "plan.json")["schedule"]}
    panel = read(FRESH / "manifest.json")
    fresh_path = FRESH / "public.json"
    require(
        len(excluded) == CASES
        and digest_file(fresh_path) == panel["files_sha256"]["public.json"]
        and panel["verification"]["matrix_verified_cases"] == CASES
        and panel["verification"]["matching_historical_operator_target_groups"] == 0
        and panel["verification"]["matching_original_48_holdout_pair_families"] == 0,
        "Expected the exact audited new-operator panel and unused original pilot complement",
    )
    old = []
    for row in read(old_public):
        if row["case_id"] in excluded:
            continue
        match = pilot_eval.TARGET.search(row["prompt"])
        if match is None:
            raise ValueError("Expected a quadratic target in the archived holdout")
        target = "diagonal" if match[1] == match[2] else "off_diagonal"
        old.append({**row, "stratum": target})
    cohorts = dict(zip(COHORTS, (old, read(fresh_path)), strict=True))
    ids = {row["case_id"] for rows in cohorts.values() for row in rows}
    require(
        all(len(rows) == CASES for rows in cohorts.values())
        and len(ids) == 2 * CASES
        and not ids.intersection(excluded)
        and not ids.intersection(row["case_id"] for row in read(training)),
        "Expected 48 distinct cases outside training and earlier reserved pilot evaluation",
    )
    schedule: dict[str, list[dict[str, str | int]]] = {}
    for k, (cohort, rows) in enumerate(cohorts.items()):
        rows.sort(key=lambda row: digest([VERSION, "order", row["case_id"]]))
        schedule[cohort] = []
        for i, row in enumerate(rows):
            seed = SEED + CASES * k + i
            index = seed - PILOT_SEED
            schedule[cohort].append(
                {
                    "case_id": row["case_id"],
                    "seed": seed,
                    "index": index,
                    "tail_seed": pilot.TAIL_SEED + index,
                }
            )
    return cohorts, {
        "version": VERSION,
        "scope": "paired within-family inference, with two fixed cohorts",
        "source_protocol_sha256": SOURCE_SHA,
        "pilot_plan_sha256": digest_file(PILOT / "plan.json"),
        "new_panel_manifest_sha256": digest_file(FRESH / "manifest.json"),
        "public": dict(
            zip(COHORTS, (digest_file(old_public), digest_file(fresh_path)), strict=True)
        ),
        "references": dict(
            zip(
                COHORTS,
                (original["holdout_reference_sha256"], panel["files_sha256"]["reference.json"]),
                strict=True,
            )
        ),
        "sources": {
            str(path.relative_to(REPO)): digest_file(path)
            for path in (
                Path(__file__).resolve(),
                REPO / "tools/rlaif/fermionic_reserved_grpo_eval.py",
                REPO / "tools/rlaif/fermionic_warmstart_reasoning.py",
                REPO / "tools/rlaif/fermionic_method_thinking.py",
                REPO / "tools/sft_p1_reserved_policy.py",
            )
        },
        "schedule": schedule,
        "draws_per_case": DRAWS,
        "generated_cap": pilot.CAP,
        "reserved_answer_tokens": pilot.TAIL,
        "statistics_seed": STATISTICS_SEED,
        "baseline": INITIAL,
    }


def prepared(root: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    rows, plan = inputs()
    require(read(root / EVAL / "plan.json") == plan, "Frozen evaluation changed")
    return rows, plan


def selected(root: Path) -> dict[str, Any]:
    from tools.rlaif.fermionic_reserved_grpo_extended import selected_checkpoint

    training = root / "training"
    path, checkpoint = selected_checkpoint(training)
    updates = checkpoint["updates"]
    require(type(updates) is int and 1 <= updates <= 24, "Expected a verified final checkpoint")
    return {
        **checkpoint,
        "final_training_sha256": digest_file(training / "final.json"),
        "adapter_file_sha256": digest_file(path / "adapter.safetensors"),
    }


def arm_policy(root: Path, arm: str) -> tuple[str, Path | None]:
    if arm == "baseline":
        return INITIAL, None
    pin = read(root / EVAL / "adapter-selection.json")
    require(pin == selected(root), "Final training selection changed")
    return str(pin["adapter_sha256"]), root / "training" / pin[
        "relative_path"
    ] / "adapter.safetensors"


def arm_plan(root: Path, cohort: str, arm: str, policy: str) -> dict[str, str]:
    return {
        "frozen_evaluation_sha256": digest_file(root / EVAL / "plan.json"),
        "cohort": cohort,
        "arm": arm,
        "policy_sha256": policy,
    }


def capture(root: Path, cohort: str, arm: str, deadline: int) -> None:
    rows, plan = prepared(root)
    policy, path = arm_policy(root, arm)
    directory = root / EVAL / cohort
    directory.mkdir(mode=0o700, exist_ok=True)
    target = directory / arm
    with _locked(root / EVAL / ".gpu1"), _locked(target):
        _match_or_write(target / "plan.json", arm_plan(root, cohort, arm, policy))
        if (target / "manifest.json").exists():
            verify_arm(root, cohort, arm, plan)
            return
        require(time.time() + MIN_CASE_SECONDS < deadline, "No remaining case admission time")
        launch = Path(tempfile.mkdtemp(dir=target, prefix="launch-"))
        torch, model, tokenizer = load_model(launch / "runtime")
        if path is not None:
            copy_frozen_adapter(model, path, policy)
        model.requires_grad_(False)
        require(adapter_hash(model) == policy, "Wrong evaluation policy")
        receipts = {}
        for i, (task, slot) in enumerate(zip(rows[cohort], plan["schedule"][cohort], strict=True)):
            receipt = target / f"{i:02d}.json"
            if not receipt.exists():
                require(time.time() + MIN_CASE_SECONDS < deadline, "Evaluation case cutoff reached")
                begin = time.monotonic()
                prompt, draws = pilot.sample(
                    torch,
                    model,
                    tokenizer,
                    PublicTask(task["case_id"], task["prompt"]),
                    slot["index"],
                )
                record = {
                    **slot,
                    "policy_sha256": policy,
                    "prompt_ids": prompt,
                    "draws": draws,
                    "seconds": time.monotonic() - begin,
                }
                pilot_eval.masked_policy_check(record, slot, policy)
                _match_or_write(receipt, record)
            pilot_eval.masked_policy_check(read(receipt), slot, policy)
            receipts[receipt.name] = digest_file(receipt)
            print(f"{cohort} {arm}: {i + 1}/{CASES}", flush=True)
        require(adapter_hash(model) == policy, "Evaluation changed the policy")
        _match_or_write(
            target / "manifest.json",
            {
                "plan_sha256": digest_file(target / "plan.json"),
                "policy_sha256": policy,
                "receipts": receipts,
            },
        )


def verify_arm(root: Path, cohort: str, arm: str, plan: dict[str, Any]) -> list[dict[str, Any]]:
    folder = root / EVAL / cohort / arm
    manifest = read(folder / "manifest.json")
    policy, _ = arm_policy(root, arm)
    require(
        read(folder / "plan.json") == arm_plan(root, cohort, arm, policy)
        and manifest["policy_sha256"] == policy
        and manifest["plan_sha256"] == digest_file(folder / "plan.json")
        and set(manifest["receipts"]) == {f"{i:02d}.json" for i in range(CASES)},
        "Require the complete frozen evaluation cohort",
    )
    rows = []
    for i, slot in enumerate(plan["schedule"][cohort]):
        path = folder / f"{i:02d}.json"
        require(digest_file(path) == manifest["receipts"][path.name], "Captured draw changed")
        row = read(path)
        pilot_eval.masked_policy_check(row, slot, policy)
        rows.append(row)
    return rows


def score(root: Path, *, allow_archived_only: bool = False) -> dict[str, Any]:
    tasks, plan = prepared(root)
    out = root / EVAL
    complete = [
        cohort
        for cohort in COHORTS
        if all((out / cohort / arm / "manifest.json").is_file() for arm in ARMS)
    ]
    require(
        complete == list(COHORTS) or (allow_archived_only and complete == [COHORTS[0]]),
        "Expected both cohorts, or the prespecified complete archived-only fallback",
    )
    captures = {
        cohort: {arm: verify_arm(root, cohort, arm, plan) for arm in ARMS} for cohort in complete
    }
    references = dict(
        zip(COHORTS, (SOURCE / "holdout/reference.json", FRESH / "reference.json"), strict=True)
    )
    pooled = []
    summaries = {}
    case_deltas = []
    for cohort in complete:
        path = references[cohort]
        require(digest_file(path) == plan["references"][cohort], "Held-out reference changed")
        keys = read(path)
        counts: dict[str, Counter[str]] = {arm: Counter() for arm in ARMS}
        statistics = []
        for task, a, b in zip(
            tasks[cohort], captures[cohort]["baseline"], captures[cohort]["adapter"], strict=True
        ):
            require(a["prompt_ids"] == b["prompt_ids"], "Unmatched holdout prompts")
            truth = Fraction(keys[task["case_id"]])
            paired: list[int] = []
            for arm, row in zip(ARMS, (a, b), strict=True):
                draw = row["draws"]
                values = [None if d["capped"] else final_answer(d["text"]) for d in draw]
                paired.extend((values.count(truth), sum(v is not None for v in values)))
                counts[arm]["capped"] += sum(d["capped"] for d in draw)
                counts[arm]["tokens"] += sum(len(d["token_ids"]) for d in draw)
                counts[arm]["mixed_cases"] += truth in values and any(
                    value is not None and value != truth for value in values
                )
            bc, bp, ac, ap = paired
            statistics.append((bc, bp, ac, ap))
            case_deltas.append(
                {
                    "case_id": task["case_id"],
                    "cohort": cohort,
                    "target": task["stratum"],
                    "exact_delta": ac - bc,
                }
            )
        pooled.extend(statistics)
        summaries[cohort] = {
            "statistics": paired_statistics(
                statistics, STATISTICS_SEED + 1 + COHORTS.index(cohort), DRAWS, version=VERSION
            ),
            "rollout_diagnostics": {arm: dict(value) for arm, value in counts.items()},
        }
    result = {
        "plan_sha256": digest_file(out / "plan.json"),
        "case_count": len(pooled),
        "draws_per_case": DRAWS,
        "complete_cohorts": complete,
        "checkpoint": read(out / "adapter-selection.json"),
        "manifests": {
            cohort: {arm: digest_file(out / cohort / arm / "manifest.json") for arm in ARMS}
            for cohort in complete
        },
        "pooled": paired_statistics(pooled, STATISTICS_SEED, DRAWS, version=VERSION),
        "cohorts": summaries,
        "case_deltas": case_deltas,
    }
    _match_or_write(out / "report.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "select", "capture", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--cohort", choices=COHORTS)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--deadline-epoch", type=int)
    parser.add_argument("--allow-archived-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / EVAL
    if args.action == "prepare":
        root.mkdir(mode=0o700, exist_ok=True)
        out.mkdir(mode=0o700, exist_ok=True)
        _, plan = inputs()
        _match_or_write(out / "plan.json", plan)
        print("Froze the two independent 24-problem evaluation cohorts.")
    elif args.action == "select":
        prepared(root)
        print(pin := selected(root))
        _match_or_write(out / "adapter-selection.json", pin)
    elif args.action == "capture":
        if args.cohort is None or args.arm is None or args.deadline_epoch is None:
            parser.error("capture requires --cohort, --arm, and --deadline-epoch")
        capture(root, args.cohort, args.arm, args.deadline_epoch)
    else:
        print(score(root, allow_archived_only=args.allow_archived_only)["pooled"])


if __name__ == "__main__":
    main()
