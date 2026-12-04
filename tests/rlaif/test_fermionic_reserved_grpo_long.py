"""CPU checks for long-context group admission, masking, and checkpoint lineage."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("torch")

from tools.rlaif import fermionic_reserved_grpo as pilot
from tools.rlaif import fermionic_reserved_grpo_extended as extended
from tools.rlaif import fermionic_reserved_grpo_long as run
from tools.rlaif import fermionic_reserved_long_sampler, fermionic_student_smoke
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
    assert (plan["max_attempts"], plan["max_updates"]) == (28, 20)
    flat = [row for batch in plan["schedule"] for row in batch]
    exposed = set(plan["stopped_run"]["case_ids"])
    assert len({row["case_id"] for row in flat[:86]}) == 86
    assert [row["epoch"] for row in plan["schedule"][21]] == [1, 1, 2, 2]
    assert [
        i for i, b in enumerate(plan["schedule"][:22], 1) if any(r["case_id"] in exposed for r in b)
    ] == list(range(2, 21, 3)) + [22]
    assert [r["index"] for r in flat] == list(range(5000, 5112))
    assert not run._rolling([(9, True)] * 3)["caps"]["stop"]
    assert run._rolling([(9, True)] * 3 + [(0, False)])["caps"]["stop"]


@pytest.mark.parametrize(
    "scenario,attempts,updates",
    [("rolling_cap_stop", 4, 1), ("rolling_skip_stop", 7, 2), ("update_cap", 20, 20)],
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
            qualified = 2 + attempt % 3 if scenario == "update_cap" else 2
            decoded[token] = (
                "unparsed" if skip else f"<final>{key + (i if group < qualified else 0)}</final>"
            )
            cap = (
                scenario == "rolling_cap_stop"
                and attempt in (1, 2, 3)
                and (group < 2 or (group == 2 and i == 0))
            )
            ids = [*([90] * (8191)), token] if cap else [token, pairing.EOS[0]]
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
    monkeypatch.setattr(fermionic_reserved_long_sampler, "sample", sample)
    monkeypatch.setattr(optimizer, "ReservedBackend", backend)
    monkeypatch.setattr(
        pilot, "_probe", lambda torch, model, ids: state.adapter_hash(model).encode()
    )
    monkeypatch.setattr(smoke, "base_evidence", lambda model: {"cpu": 1})
    monkeypatch.setattr(smoke, "check_base", lambda before, after: {"equal": before == after})
    monkeypatch.setattr(answer_key_student, "post_update_kl", lambda *a: 0.02)

    first = run.train(root, smoke=True)
    assert first["optimizer_updates"] == 1 and backwards == 8 and len(sampled) == 4
    assert first["telemetry"]["attempt_elapsed_seconds"] >= 0
    assert first["telemetry"]["cuda_peak_allocated_bytes"] is None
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
    expected_backwards = (
        sum(4 * (2 + i % 3) for i in range(updates)) if scenario == "update_cap" else 8 * updates
    )
    assert backwards == expected_backwards and len(sampled) == 4 * attempts
    if scenario == "update_cap":
        reports = [
            pilot._read(root / f"attempt-{i:03d}/result.json")["objective"] for i in (1, 2, 3)
        ]
        assert [r["complete_g4_vectors"] for r in reports] == [2, 3, 4]
        assert [r["outer_gradient_scale"] for r in reports] == [0.5, 1 / 3, 0.25]
        assert [r["preclip_norm"] for r in reports] == pytest.approx(
            [reports[0]["preclip_norm"]] * 3
        )
    assert len(loaded) == (3 if scenario == "rolling_skip_stop" else 2)
    assert not (root / f"attempt-{attempts + 1:03d}").exists()
    path, descriptor = run.selected_checkpoint(root)
    assert descriptor == final["checkpoint"] and (path / "adapter.safetensors").is_file()
    assert run.finalize(root) == final
    assert run.train(root, resume=True) == final


def test_8192_forced_token_mask() -> None:
    ids = (MARKERS.open_id,) + (90,) * 7935 + MARKERS.close + (91,) * 254
    slot = run.LongSlot("id", "c", pilot.FAMILY, 0, "c", "id", (89,), ids, True, 1, 2, True, 3)
    retained, mask = slot.training_ids()
    assert retained == ids and len(mask) == 8192
    assert [i for i, flag in enumerate(mask) if not flag] == [7936, 7937]
