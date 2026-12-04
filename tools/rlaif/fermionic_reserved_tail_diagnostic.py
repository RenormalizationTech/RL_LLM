"""Compare answer tails from the stopped extended run's cached base-model prefixes."""

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from tools.rlaif.answer_key_campaign import PublicTask, digest_file, read
from tools.rlaif.answer_key_student import unpad
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_adapter_run import _locked, _match_or_write, _rational
from tools.rlaif.fermionic_reserved_grpo import CAP, RESERVE, _inputs, _require
from tools.student_rl14b.runtime import INITIAL
from tools.student_rlvr_reserved.trajectories import MARKERS

PREFIX = CAP - RESERVE
LONG_RESERVE = 512
ARMS = ("original", "longer_tail", "final_prefill")


def inputs(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    training = root / "training"
    final = read(training / "final.json")
    _require(
        final["reason"] == "consecutive_cap_stop"
        and final["optimizer_updates"] == 0
        and final["attempts_completed"] == 2,
        "Require the stopped two-batch run on the initial policy",
    )
    _, tasks, keys = _inputs()
    plan = read(training / "plan.json")
    rows = []
    receipts = {}
    for attempt in range(2):
        folder = training / f"attempt-{attempt + 1:03d}"
        result = read(folder / "result.json")
        _require(result["status"] == "skipped", "Expected a skipped training attempt")
        for i, slot in enumerate(plan["schedule"][attempt]):
            path = folder / f"group-{i}.json"
            row = read(path)
            case = slot["case_id"]
            sha = digest_file(path)
            _require(
                sha == result["evidence_sha256"][path.name]
                and row["policy_sha256"] == INITIAL
                and row["case_id"] == case
                and row["tail_seed"] == slot["tail_seed"]
                and case in tasks
                and len(row["draws"]) == 4
                and all(
                    d["prefix_state"] == "thinking_open"
                    and d["forced_close"]
                    and tuple(d["token_ids"][PREFIX : PREFIX + len(MARKERS.close)]) == MARKERS.close
                    for d in row["draws"]
                ),
                "Cached prefix does not match the frozen base-policy group",
            )
            receipts[str(path.relative_to(root))] = sha
            rows.append({**row, "task": tasks[case], "key": _rational(keys[case]["key"])})
    _require(len({r["case_id"] for r in rows}) == 8, "Expected eight distinct training cases")
    return rows, {
        "version": "fermionic-reserved-tail-diagnostic-v1",
        "scope": "descriptive inference on archived training prefixes",
        "script_sha256": digest_file(Path(__file__)),
        "training_final_sha256": digest_file(training / "final.json"),
        "training_plan_sha256": digest_file(training / "plan.json"),
        "groups": receipts,
        "policy_sha256": INITIAL,
        "prefix_tokens": PREFIX,
        "original_reserve": RESERVE,
        "longer_reserve": LONG_RESERVE,
        "prefill": "<final>",
        "arms": list(ARMS),
    }


def capture(root: Path, output: Path) -> None:
    from tools.rlaif.fermionic_student_smoke import load_model
    from tools.sft_p1_reserved_policy import generate
    from tools.student_rl14b.state import adapter_hash

    rows, plan = inputs(root)
    _require(read(output / "plan.json") == plan, "Diagnostic plan changed")
    torch, model, tokenizer = load_model(output / "runtime")
    model.eval()
    model.requires_grad_(False)
    model.gradient_checkpointing_disable()
    _require(adapter_hash(model) == INITIAL, "Expected the same initial base policy")
    prefill = tokenizer.encode(plan["prefill"], add_special_tokens=False)
    for i, row in enumerate(rows):
        task: PublicTask = row["task"]
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": task.prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        _require(prompt == row["prompt_ids"], "Cached prompt tokens changed")
        cutoff = PREFIX + len(MARKERS.close)
        prefixes = [prompt + d["token_ids"][:cutoff] for d in row["draws"]]
        extended = generate(  # type: ignore[no-untyped-call]
            torch, model, prefixes, limit=LONG_RESERVE - len(MARKERS.close), seed=row["tail_seed"]
        )
        scaffolded = generate(  # type: ignore[no-untyped-call]
            torch,
            model,
            [p + prefill for p in prefixes],
            limit=RESERVE - len(MARKERS.close) - len(prefill),
            seed=row["tail_seed"],
        )
        result = []
        for old, long, short in zip(row["draws"], extended, scaffolded, strict=True):
            original_tail = old["token_ids"][cutoff:]
            matches = long[: len(original_tail)] == original_tail
            arms = {}
            for arm, tokens, injected in (
                ("longer_tail", long, []),
                ("final_prefill", short, prefill),
            ):
                ids, capped = unpad(tokens)
                text = tokenizer.decode(
                    [*injected, *(ids if capped else ids[:-1])],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                arms[arm] = {"text": text, "token_ids": list(ids), "capped": capped}
            result.append({"longer_tail_matches_original": matches, **arms})
        _match_or_write(output / f"group-{i}.json", {"case_id": task.case_id, "draws": result})
        print(f"Compared archived answer tails for {i + 1}/{len(rows)} training cases", flush=True)
    _require(adapter_hash(model) == INITIAL, "Diagnostic changed the base policy")


def score(root: Path, output: Path) -> dict[str, Any]:
    rows, plan = inputs(root)
    _require(read(output / "plan.json") == plan, "Diagnostic plan changed")
    totals = {
        arm: Counter(dict.fromkeys(("capped", "parsed", "correct", "mixed_cases"), 0))
        for arm in ARMS
    }
    rescues = {
        arm: Counter(dict.fromkeys(("uncapped", "parsed", "correct"), 0)) for arm in ARMS[1:]
    }
    matches = 0
    by_case = []
    for i, row in enumerate(rows):
        result = read(output / f"group-{i}.json")
        _require(result["case_id"] == row["case_id"], "Unexpected diagnostic result")
        group = []
        for old, new in zip(row["draws"], result["draws"], strict=True):
            matches += new["longer_tail_matches_original"]
            values = {}
            for arm in ARMS:
                draw = old if arm == "original" else new[arm]
                value = None if draw["capped"] else final_answer(draw["text"])
                values[arm] = value
                totals[arm]["capped"] += draw["capped"]
                totals[arm]["parsed"] += value is not None
                totals[arm]["correct"] += value == row["key"]
                if old["capped"] and arm in rescues:
                    rescues[arm]["uncapped"] += not draw["capped"]
                    rescues[arm]["parsed"] += value is not None
                    rescues[arm]["correct"] += value == row["key"]
            group.append(values)
        case: dict[str, str | int] = {"case_id": row["case_id"]}
        for arm in ARMS:
            answers = [v[arm] for v in group]
            totals[arm]["mixed_cases"] += row["key"] in answers and any(
                v is not None and v != row["key"] for v in answers
            )
            case[f"{arm}_correct"] = answers.count(row["key"])
        by_case.append(case)
    report = {
        "cases": len(rows),
        "draws_per_arm": len(rows) * 4,
        "longer_tail_matches_original": matches,
        "totals": totals,
        "rescues_among_original_caps": rescues,
        "by_case": by_case,
        "plan_sha256": digest_file(output / "plan.json"),
        "evidence_sha256": {p.name: digest_file(p) for p in sorted(output.glob("group-*.json"))},
    }
    _match_or_write(output / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "capture", "score"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    output = root / "tail-diagnostic"
    with _locked(output):
        if args.action == "prepare":
            _, plan = inputs(root)
            _match_or_write(output / "plan.json", plan)
        elif args.action == "capture":
            capture(root, output)
        else:
            print(score(root, output)["totals"], flush=True)


if __name__ == "__main__":
    main()
