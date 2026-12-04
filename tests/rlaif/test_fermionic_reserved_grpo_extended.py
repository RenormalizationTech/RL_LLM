"""CPU checks for the extended schedule, caps, deadline, and native checkpoint state."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tools.rlaif import fermionic_reserved_grpo as pilot
from tools.rlaif import fermionic_reserved_grpo_extended as run
from tools.rlaif import fermionic_student_smoke, fermionic_warmstart_reasoning
from tools.rlaif.answer_key_campaign import GPU, PublicTask
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr_reserved.trajectories import MARKERS, ReservedSlot
from tools.student_rollout_screen import pairing


def test_preflight_freezes_full_epoch_and_distinct_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, tasks, _ = pilot._inputs()
    old = Path(pilot.__file__ or "")
    old_sha = file_sha(old)
    original = Path.read_bytes

    def read(path: Path) -> bytes:
        assert "holdout" not in path.parts
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    root = tmp_path / "extended"
    plan = run.preflight(root, 1_900_000_000)
    assert run.preflight(root, 1_900_000_000) == plan
    with pytest.raises(ValueError, match="Frozen evidence changed"):
        run.preflight(root, 1_900_000_001)
    assert plan["max_updates"] == 24 and plan["max_attempts"] == 28
    schedule = plan["schedule"]
    rows = [group for attempt in schedule for group in attempt]
    assert len(rows) == 112
    assert {row["case_id"] for row in rows[:86]} == set(tasks)
    assert [row["epoch"] for row in schedule[21]] == [1, 1, 2, 2]
    assert len({row["case_id"] for row in rows[86:]}) == 26
    assert all(len({row["case_id"] for row in group}) == 4 for group in schedule)
    seeds = {row[key] for row in rows for key in ("prefix_seed", "tail_seed")}
    release, tasks, _ = pilot._inputs()
    previous = {
        row[key]
        for attempt in pilot._plan(release, tasks)["schedule"]
        for row in attempt
        for key in ("prefix_seed", "tail_seed")
    }
    assert len(seeds) == 224 and not seeds & previous
    assert old_sha == file_sha(old)


@pytest.mark.parametrize(
    "scenario", ["update_cap", "consecutive_cap_stop", "deadline", "schedule_exhausted"]
)
def test_extended_smoke_bounds_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    torch = pytest.importorskip("torch")
    from tools.rlaif import answer_key_student
    from tools.student_rl14b import smoke, state
    from tools.student_rlvr_reserved import optimizer

    def new_model() -> Any:
        model = torch.nn.Module()
        model.register_parameter("lora_weight", torch.nn.Parameter(torch.zeros(2)))
        return model

    initial = state.adapter_hash(new_model())
    monkeypatch.setattr(run, "INITIAL", initial)
    monkeypatch.setattr(pilot, "INITIAL", initial)
    deadline = 2000
    now = 1000
    monkeypatch.setattr(run, "_now", lambda: now)
    _, _, keys = pilot._inputs()
    root = tmp_path / "extended"
    plan = run.preflight(root, deadline)
    groups = {
        row["index"]: (i, j)
        for i, batch in enumerate(plan["schedule"])
        for j, row in enumerate(batch)
    }
    loaded: list[Path] = []
    sampled: list[tuple[int, int]] = []
    decoded: dict[int, str] = {}
    fail_third_attempt = scenario == "consecutive_cap_stop"
    backwards = 0

    def sample(torch_: Any, model: Any, tok: Any, task: PublicTask, index: int) -> Any:
        attempt, group = groups[index]
        if (attempt, group) == (2, 0) and fail_third_attempt:
            raise RuntimeError("interrupted after one high-cap attempt")
        sampled.append((attempt, group))
        key = Fraction(keys[task.case_id]["key"])
        draws = []
        for i in range(4):
            token = 100 + len(decoded)
            text = "unparsed" if scenario == "schedule_exhausted" else f"<final>{key + i}</final>"
            decoded[token] = text
            capped = scenario == "consecutive_cap_stop" and attempt in (1, 2) and i < 3
            ids = [*([90] * (pairing.CAP - 1)), token] if capped else [token, pairing.EOS[0]]
            draws.append(
                {
                    "token_ids": ids,
                    "capped": capped,
                    "text": text,
                    "prefix_state": "thinking_unmarked" if capped else "completed",
                    "forced_close": False,
                }
            )
        return [89], draws

    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *a, **kw: [89],
        encode=lambda text, **kw: {
            "<think>": [MARKERS.open_id],
            "</think>": [MARKERS.close[0]],
            "</think>\n\n": list(MARKERS.close),
        }[text],
        eos_token_id=pairing.EOS[0],
        pad_token_id=pairing.EOS[1],
        decode=lambda ids, **kwargs: decoded[ids[-1]],
    )

    def load(path: Path) -> Any:
        loaded.append(path)
        return torch, new_model(), tokenizer

    def backend(model: Any) -> Any:
        def backward(slot: ReservedSlot, advantage: Any) -> tuple[float, float]:
            nonlocal backwards, now
            slot.training_ids()
            backwards += 1
            (model.lora_weight * (advantage * (slot.sample + 1))).sum().backward()
            if scenario == "deadline" and backwards == 32:
                now = deadline
            return 0.0, 0.0

        return SimpleNamespace(backward=backward)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setattr(fermionic_student_smoke, "load_model", load)
    monkeypatch.setattr(fermionic_warmstart_reasoning, "sample", sample)
    monkeypatch.setattr(optimizer, "ReservedBackend", backend)
    monkeypatch.setattr(
        pilot, "_probe", lambda torch, model, ids: state.adapter_hash(model).encode()
    )
    monkeypatch.setattr(smoke, "base_evidence", lambda model: {"cpu": 1})
    monkeypatch.setattr(smoke, "check_base", lambda before, after: {"equal": before == after})
    monkeypatch.setattr(answer_key_student, "post_update_kl", lambda *a: 0.02)

    started = run.train(root, smoke=True)
    if scenario == "schedule_exhausted":
        assert started["reason"] == scenario and started["attempts_completed"] == 28
        assert started["checkpoint"] is None and backwards == 0
        assert len(sampled) == 112 and len(loaded) == 1
        return
    assert started["optimizer_updates"] == 1 and started["checkpoint"]["updates"] == 1
    assert backwards == 16 and len(sampled) == 4
    if scenario == "consecutive_cap_stop":
        with pytest.raises(RuntimeError, match="after one high-cap"):
            run.train(root, resume=True)
        fail_third_attempt = False
    final = run.train(root, resume=True)
    assert final["reason"] == scenario and run.finalize(root) == final
    path, descriptor = run.selected_checkpoint(root)
    assert descriptor == final["checkpoint"] and (path / "adapter.safetensors").is_file()
    if scenario == "update_cap":
        assert descriptor["updates"] == 24 and len(sampled) == 96
    elif scenario == "consecutive_cap_stop":
        assert descriptor["updates"] == 1 and backwards == 16
        assert final["consecutive_high_cap_attempts"] == 2 and final["attempts_completed"] == 3
        assert len(sampled) == 12 and not (root / "attempt-004").exists()
    else:
        second = root / "attempt-002"
        assert descriptor["updates"] == 1 and final["uncommitted_claim"] is True
        assert not (second / "checkpoint").exists()
        actions = pilot._read(second / "actions.json")
        assert actions[-1]["kind"] == "clip_after_mean"
        assert pilot._read(root / "deadline-stop.json")["stage"] == "immediately_before_optimizer"
    assert run.train(root, resume=True) == final
