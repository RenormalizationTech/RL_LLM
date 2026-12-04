"""CPU checks for reserved masks, audited preflight, and native step recovery."""

from __future__ import annotations

from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from tools.rlaif import fermionic_reserved_grpo as run
from tools.rlaif import fermionic_student_smoke, fermionic_warmstart_reasoning
from tools.rlaif.answer_key_campaign import GPU, PublicTask
from tools.student_rlvr_reserved.trajectories import MARKERS, ReservedSlot
from tools.student_rollout_screen import pairing


def test_preflight_audits_all_keys_and_freezes_distinct_train_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = Path.read_bytes

    def checked(path: Path) -> bytes:
        assert "holdout" not in path.parts
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", checked)
    plan = run.preflight(tmp_path / "pilot")
    assert run.preflight(tmp_path / "pilot") == plan
    assert plan["key_release"]["count"] == 86
    assert plan["max_attempts"] == 12 and plan["max_updates"] == 4
    groups = [group for batch in plan["schedule"] for group in batch]
    assert len({row["case_id"] for row in groups}) == 48
    assert len({row[k] for row in groups for k in ("prefix_seed", "tail_seed")}) == 96
    assert run._gate(6, 9, 1)["passed"]
    assert not run._gate(8, 7, 1)["passed"]
    assert not run._gate(9, 7, 1)["passed"]
    assert not run._gate(0, 16, 0)["passed"]


def _forced_ids(answer_token: int) -> list[int]:
    return [
        MARKERS.open_id,
        *([90] * (pairing.SPLIT - 1)),
        *MARKERS.close,
        *([90] * (pairing.RESERVE - len(MARKERS.close) - 1)),
        answer_token,
    ]


def test_post_update_kl_uses_the_native_reserved_loss_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from tools.rlaif import answer_key_student as student
    from tools.student_feasibility import gpu_kernel_14b as kernel

    ids = tuple(_forced_ids(99))
    slot = ReservedSlot(
        "id", "case", run.FAMILY, 0, "case", "request", (89,), ids, True, 17, 29, True
    )
    training_ids, mask = slot.training_ids()
    assert training_ids == ids
    assert [index for index, active in enumerate(mask) if not active] == [3840, 3841]
    measured = []

    def logps(head: Any, hidden: Any, targets: Any, included: Any) -> int:
        assert targets.tolist() == [list(ids)]
        measured.append(included.tolist())
        return 1

    monkeypatch.setattr(kernel, "aligned_hidden", lambda model, inputs, attention, prompt: inputs)
    monkeypatch.setattr(kernel, "completion_logps", logps)
    monkeypatch.setattr(kernel, "consistency", lambda *args: {"kl_mean": 0.03})
    cpu = SimpleNamespace(
        no_grad=torch.no_grad,
        ones_like=torch.ones_like,
        bool=torch.bool,
        tensor=lambda rows, device, dtype=None: torch.tensor(rows, dtype=dtype),
    )
    net = SimpleNamespace(
        eval=lambda: None, get_output_embeddings=lambda: None, disable_adapter=nullcontext
    )
    assert student.post_update_kl(cpu, net, cast(Any, SimpleNamespace(slots=[slot]))) == 0.03
    assert measured == [[list(mask)], [list(mask)]]


@pytest.mark.parametrize("reject_kl", [False, True])
def test_smoke_then_resume_or_seal_after_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reject_kl: bool
) -> None:
    torch = pytest.importorskip("torch")
    from tools.rlaif import answer_key_student
    from tools.student_rl14b import smoke, state
    from tools.student_rlvr_reserved import optimizer

    def create_model() -> Any:
        model = torch.nn.Module()
        model.register_parameter("lora_param", torch.nn.Parameter(torch.zeros(2)))
        return model

    initial = state.adapter_hash(create_model())
    monkeypatch.setattr(run, "INITIAL", initial)
    _, _, keys = run._inputs()
    plan = run.preflight(tmp_path / "pilot")
    root = tmp_path / "pilot"
    failed_indices = {group["index"] for group in plan["schedule"][0]}
    loads = []
    backwards = []
    decoded: dict[int, str] = {}

    def sample(torch_: Any, model: Any, tokenizer: Any, task: PublicTask, index: int) -> Any:
        key = Fraction(keys[task.case_id]["key"])
        texts = [
            f"<final>{key}</final>",
            f"<final>{key + 1}</final>",
            f"<final>{key + 2}</final>",
            f"<final>{key}</final>",
        ]
        if index in failed_indices:
            texts = ["unparsed"] * 4
        result = []
        for i, text in enumerate(texts):
            token = 100 + len(decoded)
            decoded[token] = text
            capped = i == 3
            result.append(
                {
                    "token_ids": _forced_ids(token) if capped else [token, pairing.EOS[0]],
                    "capped": capped,
                    "text": text,
                    "prefix_state": "thinking_open" if capped else "completed",
                    "forced_close": capped,
                }
            )
        return [89], result

    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *args, **kw: [89],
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
        loads.append(path)
        return torch, create_model(), tokenizer

    def backend(model: Any) -> Any:
        def backward(slot: ReservedSlot, advantage: Any) -> tuple[float, float]:
            _, active = slot.training_ids()
            assert active.count(False) == (2 if slot.truncated else 0)
            backwards.append(slot)
            (model.lora_param * (advantage * (slot.sample + 1))).sum().backward()
            return 0.0, 0.0

        return SimpleNamespace(backward=backward)

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", GPU)
    monkeypatch.setattr(fermionic_student_smoke, "load_model", load)
    monkeypatch.setattr(fermionic_warmstart_reasoning, "sample", sample)
    monkeypatch.setattr(optimizer, "ReservedBackend", backend)
    monkeypatch.setattr(
        run, "_probe", lambda torch, model, prompt: state.adapter_hash(model).encode()
    )
    monkeypatch.setattr(smoke, "base_evidence", lambda model: {"stable": 1})
    monkeypatch.setattr(smoke, "check_base", lambda base, current: {"equal": base == current})
    monkeypatch.setattr(answer_key_student, "post_update_kl", lambda *args: 0.02)

    with pytest.raises(ValueError, match="successful smoke"):
        run.train(root, resume=True)
    assert not loads
    first = run.train(root, smoke=True)
    assert (
        first["optimizer_updates"] == 1
        and first["checkpoint"]["relative_path"] == "attempt-002/checkpoint"
    )
    assert len(backwards) == 16 and len(loads) == 1
    assert not (root / "attempt-001/step-claim.json").exists()
    receipt = run._read(root / "attempt-002/rewards.json")
    assert all(group["values"] == [1.0, 0.0, 0.0, 0.0] for group in receipt["groups"])
    assert run._read(root / "attempt-002/result.json")["reload_verified"]
    assert run.train(root, smoke=True) == first and len(loads) == 1
    if reject_kl:
        monkeypatch.setattr(answer_key_student, "post_update_kl", lambda *args: 0.11)
        with pytest.raises(ArithmeticError, match="masked KL"):
            run.train(root, resume=True)
        with pytest.raises(ValueError, match="Uncommitted optimizer claim"):
            run.train(root, resume=True)
        final = run.finalize(root)
        assert final["uncommitted_claim"] and final["optimizer_updates"] == 1
        assert len(backwards) == 32
    else:
        final = run.train(root, resume=True)
        assert final["reason"] == "update_cap" and final["optimizer_updates"] == 4
        assert len(backwards) == 64
    path, info = run.selected_checkpoint(root)
    assert info == final["checkpoint"] and (path / "adapter.safetensors").is_file()
    assert run.train(root, resume=True) == final and len(loads) == 2
