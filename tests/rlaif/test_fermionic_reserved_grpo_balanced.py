"""CPU checks for balanced scheduling, stop windows, and native checkpoint lineage."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tools.rlaif import fermionic_reserved_grpo as pilot
from tools.rlaif import fermionic_reserved_grpo_balanced as run
from tools.rlaif import fermionic_reserved_grpo_extended as extended
from tools.rlaif import fermionic_student_smoke, fermionic_warmstart_reasoning
from tools.rlaif.answer_key_campaign import GPU, PublicTask
from tools.student_rlvr_reserved.trajectories import MARKERS, ReservedSlot
from tools.student_rollout_screen import pairing


def test_frozen_schedule_and_full_window_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = Path.read_bytes

    def guarded(path: Path) -> bytes:
        assert "holdout" not in path.parts and path.name != "reference.json"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded)
    root = tmp_path / "training"
    plan = run.preflight(root, 1_900_000_000)
    assert run.preflight(root, 1_900_000_000) == plan
    with pytest.raises(ValueError, match="Frozen evidence changed"):
        run.preflight(root, 1_900_000_001)
    assert plan["max_attempts"] == plan["max_updates"] == 22
    exposed = set(plan["stopped_run"]["case_ids"])
    schedule = plan["schedule"]
    flat = [x for batch in schedule for x in batch]
    assert len(exposed) == 8 and len({row["case_id"] for row in flat[:86]}) == 86
    assert [
        i for i, batch in enumerate(schedule, 1) if any(row["case_id"] in exposed for row in batch)
    ] == [2, 5, 8, 11, 14, 17, 20, 22]
    assert all(sum(row["case_id"] in exposed for row in batch) <= 1 for batch in schedule)
    assert [row["epoch"] for row in schedule[-1]] == [1, 1, 2, 2]
    assert len({row["case_id"] for row in schedule[-1]}) == 4
    assert {row["prefix_seed"] for row in flat} == set(range(1502012345, 1502012433))
    assert not run._rolling([(13, True)] * 3)["caps"]["stop"]
    assert run._rolling([(13, True)] * 3 + [(0, False)])["caps"]["stop"]
    assert not run._rolling([(10, True)] * 2 + [(9, True)] * 2)["caps"]["stop"]
    assert not run._rolling([(0, True)] * 5 + [(0, False)])["skips"]["stop"]
    assert run._rolling([(0, True)] * 5 + [(0, False)] * 2)["skips"]["stop"]


@pytest.mark.parametrize(
    "scenario,attempts,updates",
    [("rolling_cap_stop", 4, 1), ("rolling_skip_stop", 7, 2), ("update_cap", 22, 22)],
)
def test_native_smoke_resumes_and_stops_on_verified_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str, attempts: int, updates: int
) -> None:
    torch = pytest.importorskip("torch")
    from tools.rlaif import answer_key_student
    from tools.student_rl14b import smoke, state
    from tools.student_rlvr_reserved import optimizer

    def new_model() -> Any:
        model = torch.nn.Module()
        model.register_parameter("lora_weight", torch.nn.Parameter(torch.zeros(2)))
        return model

    monkeypatch.setattr(run, "INITIAL", state.adapter_hash(new_model()))
    monkeypatch.setattr(extended, "_now", lambda: 1000)
    _, _, keys = pilot._inputs()
    root = tmp_path / "training"
    plan = run.preflight(root, 2000)
    groups = {
        row["index"]: (i, j)
        for i, batch in enumerate(plan["schedule"])
        for j, row in enumerate(batch)
    }
    loaded: list[Path] = []
    sampled: list[tuple[int, int]] = []
    decoded: dict[int, str] = {}
    backwards = 0
    interrupt = scenario == "rolling_skip_stop"

    def sample(torch_: Any, model: Any, tok: Any, task: PublicTask, index: int) -> Any:
        attempt, group = groups[index]
        if interrupt and (attempt, group) == (4, 0):
            raise RuntimeError("interrupted after persisted skips")
        sampled.append((attempt, group))
        key = Fraction(keys[task.case_id]["key"])
        rows = []
        for i in range(4):
            token = 100 + len(decoded)
            skip = scenario == "rolling_skip_stop" and attempt in range(1, 6)
            decoded[token] = "unparsed" if skip else f"<final>{key + i}</final>"
            cap = scenario == "rolling_cap_stop" and attempt in (1, 2, 3) and (group < 3 or i == 0)
            ids = [*([90] * (pairing.CAP - 1)), token] if cap else [token, pairing.EOS[0]]
            rows.append(
                {
                    "token_ids": ids,
                    "capped": cap,
                    "text": decoded[token],
                    "prefix_state": "thinking_unmarked" if cap else "completed",
                    "forced_close": False,
                }
            )
        return [89], rows

    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *a, **kw: [89],
        encode=lambda text, **kw: {
            "<think>": [MARKERS.open_id],
            "</think>": [MARKERS.close[0]],
            "</think>\n\n": list(MARKERS.close),
        }[text],
        eos_token_id=pairing.EOS[0],
        pad_token_id=pairing.EOS[1],
        decode=lambda ids, **kw: decoded[ids[-1]],
    )

    def load(path: Path) -> Any:
        loaded.append(path)
        return torch, new_model(), tokenizer

    def backend(model: Any) -> Any:
        def backward(slot: ReservedSlot, advantage: Any) -> tuple[float, float]:
            nonlocal backwards
            slot.training_ids()
            backwards += 1
            (model.lora_weight * (advantage * (slot.sample + 1))).sum().backward()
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

    first = run.train(root, smoke=True)
    assert first["optimizer_updates"] == 1 and backwards == 16 and len(sampled) == 4
    if interrupt:
        with pytest.raises(RuntimeError, match="persisted skips"):
            run.train(root, resume=True)
        interrupt = False
    final = run.train(root, resume=True)
    assert (final["reason"], final["attempts_completed"], final["optimizer_updates"]) == (
        scenario,
        attempts,
        updates,
    )
    assert backwards == 16 * updates and len(sampled) == 4 * attempts
    assert len(loaded) == (3 if scenario == "rolling_skip_stop" else 2)
    assert not (root / f"attempt-{attempts + 1:03d}").exists()
    path, descriptor = run.selected_checkpoint(root)
    assert descriptor == final["checkpoint"] and (path / "adapter.safetensors").is_file()
    assert run.finalize(root) == final
    assert run.train(root, resume=True) == final
