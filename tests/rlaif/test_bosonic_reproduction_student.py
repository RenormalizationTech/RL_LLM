"""CPU checks with the archived public schedule and a tiny native AdamW model."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("torch")

from cmt_verifier.operators import operator_final
from tools.rlaif import bosonic_reproduction as campaign
from tools.rlaif import bosonic_reproduction_student as run
from tools.student_feasibility import runtime_14b_r3 as native
from tools.student_rl14b import state, update
from tools.student_rl14b.contracts import Position, digest, file_sha
from tools.student_rlvr_holdout import evaluation as reserved
from tools.student_rlvr_rank import protocol as rank_protocol
from tools.student_rlvr_rank import training
from tools.student_rollout_screen import pairing

EMPTY = operator_final(())


def _release(root: Path, *, mismatch: int = 0) -> str:
    spec, packets, _ = campaign.source_packets()
    ids = list(packets)
    protocol = {
        "version": campaign.VERSION,
        "original_rlvr_protocol_sha256": campaign.SOURCE_SHA,
        "original_train_packets_sha256": spec["packets_sha256"]["train"],
        "reserved_holdout_packets_sha256": spec["packets_sha256"]["holdout"],
        "pilot_ids": ids[:16],
        "remaining_ids": ids[16:],
    }
    path = root / "protocol.json"
    run._save(path, protocol)
    protocol_sha = file_sha(path)
    audits = {}
    merged = {}
    for phase in ("pilot", "remaining"):
        directory = root / phase
        directory.mkdir()
        admitted = {
            case: {
                "answer": EMPTY,
                "teacher_receipts": {role: digest([role, case]) for role in ("gemma", "qwen")},
            }
            for case in protocol[f"{phase}_ids"]
        }
        run._save(directory / "teacher-keys.json", admitted)
        audit = directory / "audit.json"
        run._save(
            audit,
            {
                "phase": phase,
                "version": campaign.VERSION,
                "protocol_sha256": protocol_sha,
                "complete": True,
                "passed": True,
                "size": len(admitted),
                "key_file_sha256": file_sha(directory / "teacher-keys.json"),
                "rows": {
                    case: {"decision": "agreed_correct", "receipts": row["teacher_receipts"]}
                    for case, row in admitted.items()
                },
            },
        )
        audits[phase] = file_sha(audit)
        merged.update(admitted)
    keys = root / "teacher-keys.json"
    parity = root / "reward-parity.json"
    run._save(keys, merged)
    run._save(
        parity, {"keys": 96, "checked": 1920, "mismatches": mismatch, "passed": mismatch == 0}
    )
    release = root / "release.json"
    run._save(
        release,
        {
            "version": campaign.VERSION,
            "protocol_sha256": protocol_sha,
            "source_protocol_sha256": campaign.SOURCE_SHA,
            "phase_audit_sha256": audits,
            "teacher_keys_sha256": file_sha(keys),
            "reward_parity_sha256": file_sha(parity),
            "key_count": 96,
            "archived_draw_count": 1920,
            "passed": True,
        },
    )
    return file_sha(release)


def test_preflight_checks_release_and_does_not_read_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = _release(tmp_path)
    original = Path.read_bytes

    def read(path: Path) -> bytes:
        assert path.name != "holdout-public.json"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    plan = run.preflight(tmp_path, pin)
    assert plan["scheduled_updates"] == 120 and plan["rank"] == 8
    assert plan["release_sha256"] == pin
    with pytest.raises(ValueError, match="requested pin"):
        run.preflight(tmp_path, digest("wrong"))
    (tmp_path / "teacher-keys.json").write_text("{}")
    with pytest.raises(ValueError, match="Evidence changed at .*teacher-keys.json"):
        run.preflight(tmp_path, pin)


def test_parity_failure_stops_before_model_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = _release(tmp_path, mismatch=1)
    monkeypatch.setattr(
        run, "_load_model", lambda *args, **kwargs: pytest.fail("model load before parity")
    )
    with pytest.raises(ValueError, match="reward parity"):
        run.train(tmp_path, pin, smoke=True)
    assert not (tmp_path / run.TRAIN_DIR).exists()


def test_smoke_keeps_constant_groups_and_never_replays_a_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    pin = _release(tmp_path)
    loads: list[Path] = []
    observed: list[tuple[tuple[int, ...], int, int]] = []
    decode_options: list[tuple[list[int], dict[str, bool]]] = []

    def model() -> Any:
        result = torch.nn.Module()
        result.register_parameter("lora_cpu_fixture", torch.nn.Parameter(torch.zeros(2)))
        result.config = SimpleNamespace(use_cache=True)
        result.gradient_checkpointing_enable = lambda **kw: None
        result.gradient_checkpointing_disable = lambda: None
        return result

    def decode(ids: list[int], **kwargs: bool) -> str:
        decode_options.append((ids, kwargs))
        return "</think>\n" + EMPTY

    def load(path: Path, spec: Any, *, trainable: bool) -> Any:
        loads.append(path)
        net = model()
        return torch, net, SimpleNamespace(decode=decode), state.adapter_hash(net)

    def draw(context: tuple[int, ...], cap: int, seed: int) -> tuple[int, ...]:
        observed.append((context, cap, seed))
        return (85, 151645)

    def owner(net: Any, deadline: Any, bindings: Any, checkpoint: Any) -> Any:
        def backward(slot: Any, advantage: Any) -> tuple[float, float]:
            assert advantage.item() == 0
            (net.lora_cpu_fixture * 0).sum().backward()
            return 0.0, 0.0

        return SimpleNamespace(
            model=net,
            deadline=deadline,
            optimizer=update.optimizer(net),
            position=Position("rlvr"),
            backend=SimpleNamespace(backward=backward),
        )

    original = campaign.source_packets
    spec, public, schedule = original()

    def source_packets() -> Any:
        fresh, packets, selection = original()
        return {**fresh, "initial_adapter_sha256": state.adapter_hash(model())}, packets, selection

    monkeypatch.setattr(campaign, "source_packets", source_packets)
    monkeypatch.setattr(run, "_load_model", load)
    monkeypatch.setattr(native, "checkpoint", lambda *args: None)
    monkeypatch.setattr(pairing, "hf_draw", lambda *args: draw)
    monkeypatch.setattr(training, "owner_for", owner)

    result = run.train(tmp_path, pin, smoke=True)
    out = tmp_path / run.TRAIN_DIR
    assert result["optimizer_updates"] == 1
    assert len(loads) == 1
    first = out / "update-000"
    summary = run._read(first / "objective.json")
    assert summary["first_update_reload_verified"] is True
    assert summary["native"]["constant_groups"] == 4
    assert summary["rewards"] == [4.0] * 4
    expected = []
    for gpu in (0, 1):
        for eid, _, seed, _ in training.keys(schedule["train"][0], gpu):  # type: ignore[no-untyped-call]
            expected.append((tuple(public[eid]["prompt_ids"]), spec["cap"] - spec["reserve"], seed))
    assert observed == expected
    assert all(
        ids == [85]
        and opts == {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}
        for ids, opts in decode_options
    )
    assert run._read(first / "commit.json")["before"] == state.adapter_hash(model())
    assert (first / "state/manifest.json").is_file()
    with pytest.raises(ValueError, match="fixed final step 120"):
        run._final(out, run._history(out, run._read(out / "plan.json")))

    after_step = state.save

    def interrupted(path: Path, net: Any, opt: Any, pos: Position, bindings: Any) -> Any:
        assert pos.next_update == 2
        assert (path.parent / "step-claim.json").is_file()
        assert len(opt.state) == 1 and next(iter(opt.state.values()))["step"].item() == 2
        raise RuntimeError("fixture interrupted after the second AdamW step")

    monkeypatch.setattr(state, "save", interrupted)
    with pytest.raises(RuntimeError, match="interrupted after"):
        run.train(tmp_path, pin, resume=True)
    monkeypatch.setattr(state, "save", after_step)
    assert len(loads) == 2 and len(observed) == 32
    with pytest.raises(ValueError, match="Uncommitted optimizer claim at update 2"):
        run.train(tmp_path, pin, resume=True)
    assert len(loads) == 2 and len(observed) == 32


def test_archived_baseline_and_reserved_tail_seed_pair() -> None:
    spec, _, selection = campaign.source_packets()
    groups = selection["holdout"]
    packets = rank_protocol.packets_for(campaign.SOURCE, spec, groups, "holdout")  # type: ignore[no-untyped-call]
    baseline = run._baseline(spec, groups, packets)
    expected = list(run._holdout_slots(groups))
    assert baseline.keys() == {(case, i) for case, i, *_ in expected}
    assert len(expected) == 256
    _, _, first, tail = expected[0]
    prefix = (151667,) + (80,) * 3839
    close = (151668, 271)
    calls = []

    def draw(context: tuple[int, ...], cap: int, seed: int) -> tuple[int, ...]:
        calls.append((context, cap, seed))
        return prefix if seed == first else (81, 151645)

    prompt = (42,)
    item = reserved.generate(prompt, first, tail, 4096, draw)
    assert calls == [(prompt, 3840, first), (prompt + prefix + close, 254, tail)]
    assert reserved.checked(item, prompt, 4096, spec["settings"]) == (
        prefix + close + (81, 151645),
        True,
    )


def test_capture_uses_matched_seeds_and_reuses_partial_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tools.student_rl14b_eval import adapter

    pin = _release(tmp_path)
    spec, _, selection = campaign.source_packets()
    groups = selection["holdout"]
    packets = rank_protocol.packets_for(  # type: ignore[no-untyped-call]
        campaign.SOURCE, spec, groups, "holdout"
    )
    last = run.Commit(tmp_path / "update-119/state", pin, pin, digest("final r8"), pin, 120)
    plan = {"adapter_sha256": last.adapter_sha256}
    calls: list[tuple[tuple[int, ...], int]] = []
    copied: list[Path] = []
    interrupt = True
    model = SimpleNamespace(eval=lambda: None, gradient_checkpointing_disable=lambda: None)
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "</think>\n" + EMPTY)

    def draw(prompt: tuple[int, ...], cap: int, seed: int) -> tuple[int, ...]:
        if interrupt and len(calls) == 8:
            raise RuntimeError("interrupted before ninth capture")
        calls.append((prompt, seed))
        return 85, 151645

    def frozen_adapter(model: Any, path: Path, identity: str) -> None:
        assert identity == last.adapter_sha256
        copied.append(path)

    monkeypatch.setattr(
        run, "_holdout_inputs", lambda _release: (spec, groups, packets, plan, last)
    )
    monkeypatch.setattr(run, "_load_model", lambda *a, **kw: (None, model, tokenizer, None))
    monkeypatch.setattr(native, "checkpoint", lambda *a: None)
    monkeypatch.setattr(pairing, "hf_draw", lambda *a: draw)
    monkeypatch.setattr(adapter, "copy_frozen_adapter", frozen_adapter)
    monkeypatch.setattr(state, "adapter_hash", lambda _model: last.adapter_sha256)

    with pytest.raises(RuntimeError, match="before ninth capture"):
        run.capture(tmp_path, pin)
    interrupt = False
    captured = run.capture(tmp_path, pin, resume=True)
    assert captured["optimizer_steps"] == captured["backwards"] == 0
    assert calls == [
        (tuple(packets[case]["prompt_ids"]), seed)
        for case, _, seed, _ in run._holdout_slots(groups)
    ]
    assert copied == [last.path / "adapter.safetensors"] * 2
    pair = run.paired_sequences(tmp_path, pin)
    assert pair["eval-a56"].keys() == pair["eval-r8"].keys()
    assert len(pair["eval-r8"]) == 256
    assert set(pair["eval-r8"].values()) == {((85, 151645), False)}
