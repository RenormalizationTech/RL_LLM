"""Recheck cap rates on the stopped batch cases and a matched training-pool sample."""

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from tools.rlaif.answer_key_campaign import digest_file, read
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_adapter_run import _locked, _match_or_write, _rational
from tools.rlaif.fermionic_reserved_grpo import (
    _gate,
    _inputs,
    _require,
    _rollout,
)
from tools.rlaif.fermionic_reserved_grpo_eval import TARGET, masked_policy_check
from tools.rlaif.fermionic_reserved_tail_diagnostic import inputs as original_inputs
from tools.rlaif.fermionic_warmstart_reasoning import TAIL_SEED
from tools.rlaif.fermionic_warmstart_screen import SEED as PILOT_SEED
from tools.student_rl14b.contracts import digest
from tools.student_rl14b.runtime import INITIAL

VERSION = "fermionic-reserved-cap-resample-v1"
INDEX_BASE = 640381991
REPEATED = "repeated_problems"
FRESH = "other_training_problems"


def target(prompt: str) -> str:
    match = TARGET.search(prompt)
    if match is None:
        raise ValueError("Missing quadratic target")
    return "diagonal" if match[1] == match[2] else "off_diagonal"


def protocol(root: Path) -> dict[str, Any]:
    release, tasks, _ = _inputs()
    originals, old = original_inputs(root)
    seen = {row["case_id"] for row in originals}
    pilot = root.parent / "rlaif-fermionic-reserved-grpo-v1"
    pilot_files = sorted(pilot.glob("attempt-*/group-*.json"))
    _require(len(pilot_files) == 16, "Expected the four archived pilot batches")
    seen.update(read(path)["case_id"] for path in pilot_files)
    quotas = Counter(target(row["task"].prompt) for row in originals)
    eligible = sorted(tasks.keys() - seen, key=lambda case: digest([VERSION, "pool", case]))
    available = {
        stratum: [case for case in eligible if target(tasks[case].prompt) == stratum][:n]
        for stratum, n in quotas.items()
    }
    _require(
        all(len(available[stratum]) == n for stratum, n in quotas.items()),
        "Could not match target-type quotas from other training problems",
    )
    slots: list[dict[str, Any]] = []
    for row in originals:
        stratum = target(row["task"].prompt)
        pair = (row["case_id"], available[stratum].pop(0))
        for cohort, case in zip((REPEATED, FRESH), pair, strict=True):
            index = INDEX_BASE + len(slots)
            slots.append(
                {
                    "case_id": case,
                    "cohort": cohort,
                    "target_type": stratum,
                    "index": index,
                    "prefix_seed": PILOT_SEED + index,
                    "tail_seed": TAIL_SEED + index,
                }
            )
    return {
        "version": VERSION,
        "source_sha256": digest_file(Path(__file__)),
        "training_release": release,
        "stopped_run": old,
        "earlier_pilot_groups": {str(p.relative_to(pilot)): digest_file(p) for p in pilot_files},
        "policy": INITIAL,
        "draws_per_problem": 4,
        "schedule": slots,
    }


def capture(output: Path, plan: dict[str, Any]) -> None:
    from tools.rlaif.fermionic_student_smoke import load_model
    from tools.student_rl14b.state import adapter_hash

    _, tasks, _ = _inputs()
    torch, model, tokenizer = load_model(output / "runtime")
    model.requires_grad_(False)
    _require(adapter_hash(model) == INITIAL, "Expected the initial model")
    for i, slot in enumerate(plan["schedule"]):
        path = output / f"group-{i:02d}.json"
        _rollout(path, slot, tasks[slot["case_id"]], INITIAL, torch, model, tokenizer)
        print(f"{i + 1}/16 training cases captured", flush=True)
    _require(adapter_hash(model) == INITIAL, "Diagnostic changed the initial policy")


def summarize(row: dict[str, Any], key: Any) -> dict[str, Any]:
    truth = _rational(key)
    draws = row["draws"]
    values = [None if draw["capped"] else final_answer(draw["text"]) for draw in draws]
    return {
        "case_id": row["case_id"],
        "capped": sum(draw["capped"] for draw in draws),
        "parsed": sum(v is not None for v in values),
        "correct": values.count(truth),
        "mixed": truth in values and any(v is not None and v != truth for v in values),
        "natural_prefix_ends": sum(draw["prefix_state"] == "completed" for draw in draws),
        "forced_closes": sum(draw["forced_close"] for draw in draws),
    }


def score(root: Path, output: Path, plan: dict[str, Any]) -> dict[str, Any]:
    _, _, keys = _inputs()
    originals, _ = original_inputs(root)
    rows = {
        "original_seeds": [summarize(row, keys[row["case_id"]]["key"]) for row in originals],
        REPEATED: [],
        FRESH: [],
    }
    evidence = {}
    for i, slot in enumerate(plan["schedule"]):
        path = output / f"group-{i:02d}.json"
        row = read(path)
        _require(all(row[k] == v for k, v in slot.items()), "Capture differs from the schedule")
        masked_policy_check(
            {**row, "seed": row["prefix_seed"]}, {**slot, "seed": slot["prefix_seed"]}, INITIAL
        )
        rows[slot["cohort"]].append(summarize(row, keys[row["case_id"]]["key"]))
        evidence[path.name] = digest_file(path)
    metrics = ("capped", "parsed", "correct", "mixed", "natural_prefix_ends", "forced_closes")
    totals = {
        cohort: {metric: sum(row[metric] for row in batch) for metric in metrics}
        for cohort, batch in rows.items()
    }
    gates: dict[str, list[dict[str, Any]]] = {}
    for cohort, batch in rows.items():
        gates[cohort] = []
        for i in (0, 4):
            chunk = batch[i : i + 4]
            gates[cohort].append(
                _gate(
                    sum(row["capped"] for row in chunk),
                    sum(row["parsed"] for row in chunk),
                    sum(row["mixed"] for row in chunk),
                )
            )
    report = {
        "problems_per_cohort": 8,
        "draws_per_cohort": 32,
        "totals": totals,
        "scheduled_batch_gates": gates,
        "case_outcomes": rows,
        "plan_sha256": digest_file(output / "plan.json"),
        "evidence_sha256": evidence,
    }
    _match_or_write(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "capture", "score"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    output = root / "cap-resample"
    with _locked(output):
        plan = protocol(root)
        if args.action == "prepare":
            _match_or_write(output / "plan.json", plan)
            return
        _require(read(output / "plan.json") == plan, "Frozen diagnostic schedule changed")
        if args.action == "capture":
            capture(output, plan)
        else:
            print(score(root, output, plan)["totals"], flush=True)


if __name__ == "__main__":
    main()
