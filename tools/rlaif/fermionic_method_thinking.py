"""Inference-only reserved thinking on the frozen fermionic confirmation panel."""

from __future__ import annotations

import argparse
import os
import statistics
import tempfile
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from cmt_rl.judge_contracts import decode_json, sha256
from tools.rlaif import fermionic_warmstart_reasoning as pilot
from tools.rlaif.answer_key_campaign import GPU, REPO, PublicTask, digest_file
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_adapter_run import _is_sha, _locked, _match_or_write
from tools.rlaif.fermionic_warmstart_screen import DRAWS as PILOT_DRAWS
from tools.rlaif.fermionic_warmstart_screen import SEED as PILOT_SEED
from tools.student_rl14b.runtime import INITIAL

FRESH = REPO / "artifacts/rlaif-fermionic-method-confirmation-v1"
OUTPUT = "reserved-thinking"
VERSION = "fermionic-method-reserved-thinking-v1"
CASES, DRAWS = 32, 4
CAP, RESERVE = 4096, 256
DIRECT_SEED = 486593701
EOS = (151645, 151643)
OPEN, CLOSE = 151667, (151668, 271)
PRIMARY_GATE = {"exact": 0.15, "exact_gain": 0.10, "mixed": 0.30, "parsed": 0.85}
GATE = {"exact": 0.15, "exact_gain": 0.10, "mixed": 0.30, "noncapped_unparsed": 0.10}
ARMS = ("original", "thinking")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _json(path: Path, expected: str | None = None) -> Any:
    _require(path.resolve() == path, f"Use nonsymlink evidence at {path}")
    raw = path.read_bytes()
    _require(expected is None or sha256(raw) == expected, f"Hash mismatch for {path}")
    return decode_json(raw)


def _schedule(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    review = _json(root / "fresh-reviewed.json")
    window = _json(root / "window.json")
    _require(
        review.get("ready") is True
        and review.get("cases") == review.get("independent_fock_matrix_checks") == CASES
        and review.get("original_holdout_input_pair_family_overlap") == 0
        and all(
            _is_sha(review.get(k)) for k in ("manifest_sha256", "public_sha256", "reference_sha256")
        ),
        "Require the independently reviewed two-summand confirmation panel",
    )
    public = _json(FRESH / "public.json", review["public_sha256"])
    manifest = _json(FRESH / "manifest.json", review["manifest_sha256"])
    _require(
        manifest["count"] == CASES
        and manifest["files_sha256"]
        == {"public.json": review["public_sha256"], "reference.json": review["reference_sha256"]}
        and manifest["task"]
        == {
            "modes": 3,
            "summands": 2,
            "word_length": 4,
            "target_order": 2,
            "nonzero_targets": True,
            "both_summands_contribute_to_target": True,
        }
        and len(public) == len({row["case_id"] for row in public}) == CASES
        and Counter(row["stratum"] for row in public) == {"diagonal": 16, "off_diagonal": 16},
        "Confirmation manifest or public case inventory changed",
    )
    _require(
        window.get("gpu") == GPU
        and window.get("rank") == 8
        and window.get("alpha") == 16
        and window.get("gate") == PRIMARY_GATE
        and type(window.get("deadline_epoch")) is int
        and (pilot.CAP, pilot.TAIL, PILOT_DRAWS) == (CAP, RESERVE, DRAWS),
        "Window, native base, or old reserved-thinking sampler changed",
    )

    primary_path = root / "confirmation/plan.json"
    primary = _json(primary_path)
    screen_path = REPO / "tools/rlaif/fermionic_method_screen.py"
    direct = [[row["case_id"], DIRECT_SEED + i, None] for i, row in enumerate(public)]
    _require(
        primary["stage"] == "confirmation"
        and primary["scope"] == "fresh confirmation"
        and primary["source_sha256"] == digest_file(screen_path)
        and primary["base"] == {"public_sha256": review["public_sha256"], "base_policy": INITIAL}
        and primary["reference_sha256"] == review["reference_sha256"]
        and primary["row_schedule"] == direct
        and primary["draws"] == DRAWS
        and primary["cap"] == CAP
        and primary["gate"] == PRIMARY_GATE,
        "Primary confirmation must freeze exactly the same base-direct arm and public panel",
    )
    schedule = []
    for row, (_, seed, _) in zip(public, direct, strict=True):
        index = seed - PILOT_SEED
        tail = pilot.TAIL_SEED + index
        _require(0 <= seed < 2**63 and 0 <= tail < 2**63, "Invalid aligned prefix/tail seeds")
        schedule.append(
            {"case_id": row["case_id"], "index": index, "seed": seed, "tail_seed": tail}
        )
    sources = (
        "tools/rlaif/fermionic_method_thinking.py",
        "tools/rlaif/fermionic_warmstart_reasoning.py",
        "tools/rlaif/fermionic_warmstart_screen.py",
        "tools/rlaif/fermionic_student_smoke.py",
        "tools/rlaif/answer_key_student.py",
        "tools/rlaif/canonical_tasks.py",
        "tools/sft_p1_reserved_policy.py",
        "tools/sft_p1_thinking_budget.py",
    )
    return public, {
        "version": VERSION,
        "mode": "original public prompt with native thinking enabled",
        "scope": "inference only",
        "primary_plan_sha256": digest_file(primary_path),
        "panel_manifest_sha256": review["manifest_sha256"],
        "review_sha256": digest_file(root / "fresh-reviewed.json"),
        "public_sha256": review["public_sha256"],
        "reference_sha256": review["reference_sha256"],
        "window_sha256": digest_file(root / "window.json"),
        "deadline_epoch": window["deadline_epoch"],
        "policy_sha256": INITIAL,
        "gpu": GPU,
        "draws": DRAWS,
        "generated_cap": CAP,
        "answer_reserved_tokens": RESERVE,
        "inference_gate": GATE,
        "schedule": schedule,
        "source_sha256": {name: digest_file(REPO / name) for name in sources},
    }


def preflight(root: Path) -> dict[str, Any]:
    root = root.resolve(strict=True)
    _, plan = _schedule(root)
    out = root / OUTPUT
    with _locked(out):
        path = out / "plan.json"
        if not path.exists():
            _require(
                not (root / "confirmation/report.json").exists()
                and not (root / "run-result.json").exists()
                and not list(out.glob("[0-9][0-9].json"))
                and not (out / "manifest.json").exists(),
                "Freeze the contingency before fresh confirmation outcomes are scored",
            )
        _match_or_write(path, plan)
    return plan


def _prepared(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows, plan = _schedule(root)
    _require(_json(root / OUTPUT / "plan.json") == plan, "Frozen contingency plan changed")
    return rows, plan


def _admission(root: Path, plan: dict[str, Any]) -> dict[str, str]:
    end_path = root / "run-result.json"
    primary_path = root / "confirmation/report.json"
    _require(
        end_path.is_file(), "Wait for the primary gate and optional triage-three job to finish"
    )
    end = _json(end_path)
    primary = _json(primary_path)
    checks = primary["checks"]
    _require(
        end.get("status") == "confirmation_gate_failed"
        and end.get("updates") == 0
        and end["window_sha256"] == plan["window_sha256"]
        and type(end["three_summand_diagnostic_complete"]) is bool
        and primary["stage"] == "confirmation"
        and primary["cases"] == CASES
        and primary["draws_per_case"] == DRAWS
        and primary["plan_sha256"] == plan["primary_plan_sha256"]
        and primary["qualified_for_training"] is False
        and set(checks) == set(PRIMARY_GATE)
        and all(type(passed) is bool for passed in checks.values())
        and not all(checks.values())
        and end["checks"] == checks,
        "Require a terminal failed primary confirmation with zero updates",
    )
    result = {
        "window_result_sha256": digest_file(end_path),
        "primary_report_sha256": digest_file(primary_path),
    }
    if end["three_summand_diagnostic_complete"]:
        triage = root / "triage-three/report.json"
        receipt = _json(triage)
        _require(
            receipt["stage"] == "triage-three"
            and receipt["plan_sha256"] == digest_file(root / "triage-three/plan.json"),
            "Optional triage-three result is missing or changed",
        )
        result["triage_three_report_sha256"] = digest_file(triage)
    for arm in ("original", "occupation"):
        manifest = root / "confirmation" / arm / "manifest.json"
        _require(
            digest_file(manifest) == primary["manifests"][arm], f"Primary {arm} manifest changed"
        )
    result["original_manifest_sha256"] = primary["manifests"]["original"]
    return result


def _tokens(ids: Any, *, cap: int) -> bool:
    return (
        isinstance(ids, list)
        and 1 <= len(ids) <= cap
        and all(type(i) is int and 0 <= i < 151936 for i in ids)
    )


def _check_row(row: dict[str, Any], slot: dict[str, Any], *, thinking: bool) -> None:
    _require(
        row["case_id"] == slot["case_id"]
        and row["seed"] == slot["seed"]
        and row["policy_sha256"] == INITIAL
        and _tokens(row["prompt_ids"], cap=CAP)
        and len(row["draws"]) == DRAWS
        and (
            not thinking
            or (row["tail_seed"] == slot["tail_seed"] and row["index"] == slot["index"])
        ),
        "Capture changed policy, case order, or RNG schedule",
    )
    for draw in row["draws"]:
        ids = draw["token_ids" if thinking else "ids"]
        capped = draw["capped"]
        _require(
            _tokens(ids, cap=CAP)
            and type(capped) is bool
            and type(draw["text"]) is str
            and not any(token in EOS for token in ids[:-1])
            and (len(ids) == CAP and ids[-1] not in EOS if capped else ids[-1] in EOS),
            "Unbounded, malformed, or incorrectly capped draw",
        )
        if thinking:
            prefix = ids[: CAP - RESERVE]
            last_marker = next(
                (token for token in reversed(prefix) if token in (OPEN, CLOSE[0])), None
            )
            state = (
                "completed"
                if prefix[-1] in EOS
                else {
                    OPEN: "thinking_open",
                    CLOSE[0]: "thinking_closed",
                    None: "thinking_unmarked",
                }[last_marker]
            )
            forced = state == "thinking_open"
            _require(
                draw["prefix_state"] == state
                and draw["forced_close"] is forced
                and (state == "completed" or len(ids) > CAP - RESERVE)
                and (not forced or tuple(ids[CAP - RESERVE : CAP - RESERVE + len(CLOSE)]) == CLOSE),
                "Reserved prefix state or injected close changed",
            )


def _read_arm(
    folder: Path, plan: dict[str, Any], expected: str | None, *, thinking: bool
) -> tuple[str, list[dict[str, Any]]]:
    path = folder / "manifest.json"
    manifest = _json(path, expected)
    names = [f"{i:02d}.json" for i in range(CASES)]
    _require(
        manifest["policy_sha256"] == INITIAL
        and set(manifest["receipts"])
        == set(names)
        == {row.name for row in folder.glob("[0-9][0-9].json")},
        "Both arms require complete 32-case capture inventories",
    )
    rows = []
    for name, slot in zip(names, plan["schedule"], strict=True):
        row = _json(folder / name, manifest["receipts"][name])
        _check_row(row, slot, thinking=thinking)
        rows.append(row)
    return digest_file(path), rows


def capture(root: Path) -> dict[str, Any]:
    from tools.rlaif.fermionic_student_smoke import load_model
    from tools.student_rl14b.state import adapter_hash

    root = root.resolve(strict=True)
    tasks, plan = _prepared(root)
    out = root / OUTPUT
    with _locked(out):
        admission = _admission(root, plan)
        _read_arm(
            root / "confirmation/original",
            plan,
            admission["original_manifest_sha256"],
            thinking=False,
        )
        _match_or_write(out / "admission.json", admission)
        path = out / "manifest.json"
        binding = {
            "plan_sha256": digest_file(out / "plan.json"),
            "admission_sha256": digest_file(out / "admission.json"),
        }
        if path.exists():
            _read_arm(out, plan, None, thinking=True)
            finished = cast(dict[str, Any], _json(path))
            _require(
                all(finished[k] == v for k, v in binding.items()),
                "Completed capture binding changed",
            )
            return finished

        _require(
            os.environ.get("CUDA_VISIBLE_DEVICES") == GPU,
            "Expose only the pinned project GPU1 for capture",
        )
        _require(time.time() < plan["deadline_epoch"], "The authorized inference window expired")
        launch = Path(tempfile.mkdtemp(dir=out, prefix="launch-"))
        torch, model, tokenizer = load_model(launch / "runtime")
        model.requires_grad_(False)
        _require(
            adapter_hash(model) == INITIAL,
            "Thinking and original captures must share the pinned a56 base",
        )
        files = {}
        for i, (task, slot) in enumerate(zip(tasks, plan["schedule"], strict=True)):
            receipt = out / f"{i:02d}.json"
            if receipt.exists():
                _check_row(_json(receipt), slot, thinking=True)
            else:
                _require(
                    time.time() < plan["deadline_epoch"], "The authorized inference window expired"
                )
                started = time.monotonic()
                prompt_ids, draws = pilot.sample(
                    torch,
                    model,
                    tokenizer,
                    PublicTask(task["case_id"], task["prompt"]),
                    slot["index"],
                )
                row = {
                    **slot,
                    "policy_sha256": INITIAL,
                    "prompt_ids": prompt_ids,
                    "draws": draws,
                    "seconds": time.monotonic() - started,
                }
                _check_row(row, slot, thinking=True)
                _match_or_write(receipt, row)
            files[receipt.name] = digest_file(receipt)
            print(f"Reserved thinking {i + 1}/{CASES}", flush=True)
        _require(adapter_hash(model) == INITIAL, "Reserved-thinking inference changed the adapter")
        result = {**binding, "policy_sha256": INITIAL, "receipts": files}
        _match_or_write(path, result)
        return result


def _metrics(rows: list[dict[str, Any]], keys: list[Fraction], *, thinking: bool) -> dict[str, Any]:
    lengths: list[int] = []
    exact = parsed = mixed = capped = 0
    for row, key in zip(rows, keys, strict=True):
        values = [None if draw["capped"] else final_answer(draw["text"]) for draw in row["draws"]]
        exact += values.count(key)
        parsed += sum(value is not None for value in values)
        mixed += key in values and any(value is not None and value != key for value in values)
        capped += sum(draw["capped"] for draw in row["draws"])
        lengths.extend(len(draw["token_ids" if thinking else "ids"]) for draw in row["draws"])
    count = len(lengths)
    noncapped = count - capped
    return {
        "draws": count,
        "exact": exact,
        "correctly_mixed_groups": mixed,
        "parsed": parsed,
        "capped": capped,
        "noncapped": noncapped,
        "noncapped_unparsed": noncapped - parsed,
        "exact_rate": exact / count,
        "correctly_mixed_group_rate": mixed / len(rows),
        "format_rate_among_noncapped": parsed / noncapped if noncapped else None,
        "noncapped_unparsed_rate": (noncapped - parsed) / noncapped if noncapped else None,
        "cap_rate": capped / count,
        "generated_tokens": sum(lengths),
        "mean_generated_tokens": statistics.mean(lengths),
        "median_generated_tokens": statistics.median(lengths),
    }


def score(root: Path) -> dict[str, Any]:
    root = root.resolve(strict=True)
    tasks, plan = _prepared(root)
    out = root / OUTPUT
    with _locked(out):
        admission = _admission(root, plan)
        _require(_json(out / "admission.json") == admission, "Contingency admission changed")
        original_sha, original = _read_arm(
            root / "confirmation/original",
            plan,
            admission["original_manifest_sha256"],
            thinking=False,
        )
        thinking_sha, thinking = _read_arm(out, plan, None, thinking=True)
        manifest = _json(out / "manifest.json", thinking_sha)
        _require(
            manifest["plan_sha256"] == digest_file(out / "plan.json")
            and manifest["admission_sha256"] == digest_file(out / "admission.json"),
            "Thinking capture binding changed",
        )
        # This is the first read of reference bytes in any contingency stage.
        refs = _json(FRESH / "reference.json", plan["reference_sha256"])
        _require(
            set(refs) == {task["case_id"] for task in tasks}, "Exact reference inventory changed"
        )
        keys = [Fraction(refs[task["case_id"]]) for task in tasks]
        _require(all(keys), "Require nonzero scalar targets")
        old, new = _metrics(original, keys, thinking=False), _metrics(thinking, keys, thinking=True)
        gain = Fraction(new["exact"] - old["exact"], CASES * DRAWS)
        measures = {
            "exact": Fraction(new["exact"], CASES * DRAWS),
            "exact_gain": gain,
            "mixed": Fraction(new["correctly_mixed_groups"], CASES),
        }
        checks = {name: value >= Fraction(str(GATE[name])) for name, value in measures.items()}
        checks["noncapped_unparsed"] = bool(
            new["noncapped"]
            and Fraction(new["noncapped_unparsed"], new["noncapped"])
            <= Fraction(str(GATE["noncapped_unparsed"]))
        )
        result = {
            "version": VERSION,
            "scope": "inference only",
            "cases": CASES,
            "draws_per_case": DRAWS,
            "plan_sha256": manifest["plan_sha256"],
            "reference_sha256": plan["reference_sha256"],
            "manifests": dict(zip(ARMS, (original_sha, thinking_sha), strict=True)),
            "arms": dict(zip(ARMS, (old, new), strict=True)),
            "exact_gain": float(gain),
            "inference_gate": GATE,
            "checks": checks,
            "qualified_for_optional_trace_collection": all(checks.values()),
        }
        _match_or_write(out / "report.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "capture", "score"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "preflight":
        plan = preflight(args.root)
        print(
            {
                "cases": len(plan["schedule"]),
                "inference_gate": plan["inference_gate"],
                "output": str(args.root / OUTPUT),
            },
            flush=True,
        )
    elif args.action == "capture":
        print({"completed": len(capture(args.root)["receipts"])}, flush=True)
    else:
        print(score(args.root), flush=True)


if __name__ == "__main__":
    main()
