"""Extend cached base-policy reasoning on eight matched training-pool problems."""

import argparse
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from tools.rlaif.answer_key_campaign import REPO, digest_file, read
from tools.rlaif.answer_key_student import unpad
from tools.rlaif.fermionic_adapter_run import _locked, _match_or_write
from tools.rlaif.fermionic_reserved_cap_resample import FRESH, REPEATED, summarize
from tools.rlaif.fermionic_reserved_grpo import CAP, RESERVE, _inputs, _require, _visible
from tools.rlaif.fermionic_reserved_grpo_eval import masked_policy_check
from tools.student_rl14b.contracts import digest
from tools.student_rl14b.runtime import INITIAL
from tools.student_rlvr_reserved.trajectories import MARKERS

VERSION = "fermionic-reserved-reasoning-diagnostic-v1"
SOURCE = REPO / "artifacts/rlaif-fermionic-reserved-grpo-18h-v1/cap-resample"
OLD_PREFIX = CAP - RESERVE
LONG_CAP = 8192
LONG_PREFIX = LONG_CAP - RESERVE
SEED_BASE = 1750620218


def inputs() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    public = read(SOURCE / "plan.json")
    outcomes = read(SOURCE / "report.json")
    _require(
        public["policy"] == INITIAL
        and outcomes["plan_sha256"] == digest_file(SOURCE / "plan.json"),
        "Cached comparison must match the original base policy and plan",
    )
    slots = public["schedule"]
    pairs = [(i, i + 1) for i in range(0, len(slots), 2)]
    for left, right in pairs:
        _require(
            slots[left]["cohort"] == REPEATED
            and slots[right]["cohort"] == FRESH
            and slots[left]["target_type"] == slots[right]["target_type"],
            "Expected interleaved target-matched training cases",
        )
    ordered = sorted(pairs, key=lambda pair: digest([VERSION, "rank", slots[pair[0]]["case_id"]]))
    chosen = [pair for pair in ordered if slots[pair[0]]["target_type"] == "diagonal"][:3]
    chosen += [pair for pair in ordered if slots[pair[0]]["target_type"] == "off_diagonal"][:1]
    _require(len(chosen) == 4, "Expected three diagonal pairs and one off-diagonal pair")
    rows = []
    schedule = []
    for i, index in enumerate(j for pair in chosen for j in pair):
        slot = slots[index]
        path = SOURCE / f"group-{index:02d}.json"
        sha = digest_file(path)
        _require(outcomes["evidence_sha256"][path.name] == sha, "Cached draw changed")
        row = read(path)
        masked_policy_check(
            {**row, "seed": row["prefix_seed"]}, {**slot, "seed": slot["prefix_seed"]}, INITIAL
        )
        rows.append(row)
        schedule.append(
            {
                "case_id": slot["case_id"],
                "cohort": slot["cohort"],
                "source_sha256": sha,
                "extension_seed": SEED_BASE + i,
                "tail_seed": slot["tail_seed"],
            }
        )
    return rows, {
        "version": VERSION,
        "source_sha256": digest_file(Path(__file__)),
        "comparison_plan_sha256": digest_file(SOURCE / "plan.json"),
        "comparison_report_sha256": digest_file(SOURCE / "report.json"),
        "scope": "inference on cached training-pool prefixes only",
        "policy": INITIAL,
        "old_prefix_tokens": OLD_PREFIX,
        "extended_cap": LONG_CAP,
        "reserve_tokens": RESERVE,
        "schedule": schedule,
    }


def extend(
    torch: Any, model: Any, tokenizer: Any, row: dict[str, Any], slot: dict[str, Any]
) -> list[dict[str, Any]]:
    from tools.sft_p1_reserved_policy import branch, generate

    prompt = row["prompt_ids"]
    prior = row["draws"]
    pending = [i for i, d in enumerate(prior) if d["prefix_state"] != "completed"]
    sequences = [draw["token_ids"][:OLD_PREFIX] for draw in prior]
    states = [draw["prefix_state"] for draw in prior]
    if pending:
        extension = generate(  # type: ignore[no-untyped-call]
            torch,
            model,
            [prompt + sequences[i] for i in pending],
            limit=LONG_PREFIX - OLD_PREFIX,
            seed=slot["extension_seed"],
        )
        for i, tokens in zip(pending, extension, strict=True):
            sequence, capped = unpad(tokens)
            _require(
                not capped or len(sequence) == LONG_PREFIX - OLD_PREFIX, "Too few extension tokens"
            )
            sequences[i].extend(sequence)
            states[i] = branch(sequences[i], MARKERS.open_id, MARKERS.close[0])  # type: ignore[no-untyped-call]

    for force in (False, True):
        active = [
            i
            for i in pending
            if states[i] != "completed" and (states[i] == "thinking_open") == force
        ]
        if not active:
            continue
        close = list(MARKERS.close) if force else []
        tail = generate(  # type: ignore[no-untyped-call]
            torch,
            model,
            [prompt + sequences[i] + close for i in active],
            limit=RESERVE - len(close),
            seed=slot["tail_seed"],
        )
        for i, tokens in zip(active, tail, strict=True):
            _require(len(sequences[i]) == LONG_PREFIX, "Unexpected reservation boundary")
            sequences[i].extend(close + tokens)
    draws = []
    for i, (sequence, state) in enumerate(zip(sequences, states, strict=True)):
        ids, capped = unpad(sequence)
        _require(
            list(ids[:OLD_PREFIX]) == prior[i]["token_ids"][:OLD_PREFIX]
            and len(ids) <= LONG_CAP
            and (not capped or len(ids) == LONG_CAP),
            "Extended rollout changed the prefix or exceeded its cap",
        )
        draws.append(
            {
                "token_ids": list(ids),
                "capped": capped,
                "text": _visible(tokenizer, ids, capped),
                "prefix_state": state,
                "forced_close": state == "thinking_open",
            }
        )
    return draws


def capture(output: Path, rows: list[dict[str, Any]], plan: dict[str, Any]) -> None:
    from tools.rlaif.fermionic_student_smoke import load_model
    from tools.student_rl14b.state import adapter_hash

    launch = Path(tempfile.mkdtemp(dir=output, prefix="launch-"))
    torch, model, tokenizer = load_model(launch / "runtime")
    model.eval()
    model.requires_grad_(False)
    model.gradient_checkpointing_disable()
    _require(adapter_hash(model) == INITIAL, "Expected the cached base policy")
    for i, (row, slot) in enumerate(zip(rows, plan["schedule"], strict=True)):
        path = output / f"group-{i:02d}.json"
        if not path.is_file():
            start = time.monotonic()
            draws = extend(torch, model, tokenizer, row, slot)
            _match_or_write(path, {**slot, "draws": draws, "seconds": time.monotonic() - start})
        print(f"Extended reasoning: {i + 1}/{len(rows)} matched cases", flush=True)
    _require(adapter_hash(model) == INITIAL, "Inference changed the starting model")


def score(output: Path, rows: list[dict[str, Any]], plan: dict[str, Any]) -> dict[str, Any]:
    _, _, keys = _inputs()
    totals: dict[str, dict[str, Counter[str]]] = {
        cohort: {arm: Counter() for arm in ("original", "extended")} for cohort in (REPEATED, FRESH)
    }
    rescues: dict[str, Counter[str]] = {cohort: Counter() for cohort in totals}
    records = []
    hashes = {}
    for i, (row, slot) in enumerate(zip(rows, plan["schedule"], strict=True)):
        path = output / f"group-{i:02d}.json"
        receipt = read(path)
        _require(
            all(receipt[key] == value for key, value in slot.items()), "Capture changed the pairing"
        )
        key = keys[slot["case_id"]]["key"]
        cohort = slot["cohort"]
        originals = summarize(row, key)
        extended = summarize(receipt, key)
        for arm, counts in (("original", originals), ("extended", extended)):
            totals[cohort][arm].update(
                {name: value for name, value in counts.items() if name != "case_id"}
            )
        rescued = [b for a, b in zip(row["draws"], receipt["draws"], strict=True) if a["capped"]]
        rescued_counts = summarize({"case_id": slot["case_id"], "draws": rescued}, key)
        rescues[cohort].update(
            {
                "prior_caps": len(rescued),
                "uncapped": len(rescued) - rescued_counts["capped"],
                "correct": rescued_counts["correct"],
            }
        )
        records.append(
            {
                "case_id": slot["case_id"],
                "cohort": cohort,
                "original": originals,
                "extended": extended,
            }
        )
        hashes[path.name] = digest_file(path)
    report = {
        "scope": plan["scope"],
        "draws_per_arm": len(rows) * 4,
        "cohorts": totals,
        "rescues_among_original_caps": rescues,
        "per_case": records,
        "plan_sha256": digest_file(output / "plan.json"),
        "evidence_sha256": hashes,
    }
    _match_or_write(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "capture", "score"))
    parser.add_argument("root", type=Path)
    options = parser.parse_args()
    output = options.root.resolve(strict=True) / "reasoning-diagnostic"
    with _locked(output):
        rows, plan = inputs()
        if options.action == "prepare":
            _match_or_write(output / "plan.json", plan)
            return
        _require(read(output / "plan.json") == plan, "Frozen reasoning diagnostic changed")
        if options.action == "capture":
            capture(output, rows, plan)
        else:
            print(score(output, rows, plan)["cohorts"], flush=True)


if __name__ == "__main__":
    main()
