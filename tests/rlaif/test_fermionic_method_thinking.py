"""CPU checks for the reserved-thinking contingency and reference boundary."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cmt_rl.judge_contracts import sha256
from tools.rlaif import fermionic_method_thinking as run
from tools.rlaif import fermionic_student_smoke, fermionic_warmstart_reasoning
from tools.rlaif.answer_key_campaign import GPU, PublicTask, digest_file
from tools.rlaif.fermionic_adapter_run import _match_or_write
from tools.rlaif.fermionic_warmstart_screen import SEED as PILOT_SEED
from tools.student_rl14b.runtime import INITIAL


def test_shifted_pilot_seed_and_exact_reserved_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    import tools.sft_p1_reserved_policy as sampler

    calls = []
    prompt = [90]
    generated = [run.OPEN] + [91] * (run.CAP - run.RESERVE - 1)
    direct_seed = run.DIRECT_SEED
    index = direct_seed - PILOT_SEED

    def generate_stub(torch: Any, model: Any, prefixes: Any, *, limit: int, seed: int) -> Any:
        calls.append((prefixes, limit, seed))
        if len(calls) == 1:
            return [generated] * 4
        return [[92] * limit] * 4

    tok = SimpleNamespace(
        apply_chat_template=lambda *a, **kw: prompt,
        encode=lambda text, **kw: {
            "<think>": [run.OPEN],
            "</think>": [run.CLOSE[0]],
            "</think>\n\n": list(run.CLOSE),
        }[text],
        eos_token_id=run.EOS[0],
        pad_token_id=run.EOS[1],
        decode=lambda ids, **kw: "<final>1</final>",
    )
    model = SimpleNamespace(eval=lambda: None, gradient_checkpointing_disable=lambda: None)
    monkeypatch.setattr(sampler, "generate", generate_stub)
    row_ids, draws = fermionic_warmstart_reasoning.sample(
        None, model, tok, PublicTask("case", "unchanged"), index
    )
    assert calls == [
        ([prompt] * 4, 3840, direct_seed),
        (
            [prompt + generated + list(run.CLOSE)] * 4,
            254,
            fermionic_warmstart_reasoning.TAIL_SEED + index,
        ),
    ]
    assert row_ids == prompt and all(
        len(row["token_ids"]) == 4096 and row["forced_close"] and row["capped"] for row in draws
    )
    slot = {"case_id": "case", "seed": direct_seed, "tail_seed": calls[1][2], "index": index}
    run._check_row(
        {**slot, "policy_sha256": INITIAL, "prompt_ids": prompt, "draws": draws},
        slot,
        thinking=True,
    )


def test_contingency_admission_resume_and_reference_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    from tools.student_rl14b import state

    fresh = tmp_path / "data"
    fresh.mkdir()
    root = tmp_path / "window"
    root.mkdir()
    primary = root / "confirmation"
    primary.mkdir()
    for arm in ("original", "occupation"):
        (primary / arm).mkdir()
    tasks = [
        {"case_id": str(i), "stratum": "diagonal", "prompt": f"task {i}"} for i in range(run.CASES)
    ]
    slots = [
        {
            "case_id": task["case_id"],
            "seed": run.DIRECT_SEED + i,
            "index": run.DIRECT_SEED + i - PILOT_SEED,
            "tail_seed": fermionic_warmstart_reasoning.TAIL_SEED + run.DIRECT_SEED + i - PILOT_SEED,
        }
        for i, task in enumerate(tasks)
    ]
    ref = fresh / "reference.json"
    _match_or_write(ref, {task["case_id"]: "1" for task in tasks})
    plan = {
        "schedule": slots,
        "window_sha256": sha256(b"window"),
        "primary_plan_sha256": sha256(b"plan"),
        "reference_sha256": digest_file(ref),
        "deadline_epoch": 4_000_000_000,
    }
    monkeypatch.setattr(run, "FRESH", fresh)
    monkeypatch.setattr(run, "_schedule", lambda r: (tasks, plan))
    original_read = run._json
    reads = []

    def checked(path: Path, expected: str | None = None) -> Any:
        if path == ref:
            reads.append(path)
            assert (root / run.OUTPUT / "manifest.json").is_file()
        return original_read(path, expected)

    monkeypatch.setattr(run, "_json", checked)
    assert run.preflight(root) == plan
    with pytest.raises(ValueError, match="triage-three job to finish"):
        run.capture(root)
    assert not reads

    receipts = {}
    for i, slot in enumerate(slots):
        path = primary / "original" / f"{i:02d}.json"
        _match_or_write(
            path,
            {
                **slot,
                "policy_sha256": INITIAL,
                "prompt_ids": [90],
                "draws": [{"ids": [82, run.EOS[0]], "capped": False, "text": "<final>2</final>"}]
                * 4,
            },
        )
        receipts[path.name] = digest_file(path)
    _match_or_write(
        primary / "original/manifest.json", {"policy_sha256": INITIAL, "receipts": receipts}
    )
    _match_or_write(primary / "occupation/manifest.json", {})
    checks = {gate: False for gate in run.PRIMARY_GATE}
    _match_or_write(
        primary / "report.json",
        {
            "stage": "confirmation",
            "cases": 32,
            "draws_per_case": 4,
            "qualified_for_training": False,
            "plan_sha256": plan["primary_plan_sha256"],
            "checks": checks,
            "manifests": {
                arm: digest_file(primary / arm / "manifest.json")
                for arm in ("original", "occupation")
            },
        },
    )
    _match_or_write(
        root / "run-result.json",
        {
            "status": "confirmation_gate_failed",
            "updates": 0,
            "window_sha256": plan["window_sha256"],
            "checks": checks,
            "three_summand_diagnostic_complete": False,
        },
    )
    model = SimpleNamespace(requires_grad_=lambda value: None)
    monkeypatch.setattr(fermionic_student_smoke, "load_model", lambda path: (None, model, None))
    monkeypatch.setattr(state, "adapter_hash", lambda net: INITIAL)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    sampled: list[tuple[str, str, int]] = []
    interrupt = True

    def fake_sample(torch: Any, net: Any, tok: Any, task: PublicTask, index: int) -> Any:
        if interrupt and len(sampled) == 2:
            raise RuntimeError("fixture stopped before next receipt")
        sampled.append((task.case_id, task.prompt, index))
        natural = [
            {
                "token_ids": [82, run.EOS[0]],
                "capped": False,
                "text": f"<final>{x}</final>",
                "prefix_state": "completed",
                "forced_close": False,
            }
            for x in (1, 2, 3)
        ]
        return [90], [
            *natural,
            {
                "token_ids": [82] * run.CAP,
                "capped": True,
                "text": "<final>1</final>",
                "prefix_state": "thinking_unmarked",
                "forced_close": False,
            },
        ]

    monkeypatch.setattr(fermionic_warmstart_reasoning, "sample", fake_sample)
    with pytest.raises(RuntimeError, match="stopped before"):
        run.capture(root)
    with pytest.raises(FileNotFoundError):
        run.score(root)
    assert not reads
    interrupt = False
    done = run.capture(root)
    assert len(done["receipts"]) == 32 and not reads
    assert sampled == [
        (task["case_id"], task["prompt"], slot["index"])
        for task, slot in zip(tasks, slots, strict=True)
    ]
    assert run.capture(root) == done and not reads
    result = run.score(root)
    assert reads == [ref]
    thinking = result["arms"]["thinking"]
    assert thinking["exact"] == thinking["capped"] == thinking["correctly_mixed_groups"] == 32
    assert thinking["format_rate_among_noncapped"] == 1.0 and thinking["cap_rate"] == 0.25
    assert thinking["mean_generated_tokens"] == (4096 + 6) / 4
    assert (
        result["exact_gain"] == 0.25 and result["qualified_for_optional_trace_collection"] is True
    )
