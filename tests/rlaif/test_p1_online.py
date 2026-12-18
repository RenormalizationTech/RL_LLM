# ruff: noqa: E402
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from peft import LoraConfig, get_peft_model
from transformers import GenerationConfig, Qwen3Config, Qwen3ForCausalLM

from tools.rlaif import p1_online
from tools.rlaif import p1_online_rollout as rollouts
from tools.rlaif.p1_online_eval import paired_statistics
from tools.rlaif.p1_online_train import (
    OnlineTrainer,
    group_advantages,
    objective,
    policy_warpers,
    selected,
)
from tools.student_rl14b import state
from tools.student_rl14b.contracts import Position
from tools.student_rollout_screen import pairing

SETTINGS = {
    "temperature": 0.6,
    "top_k": 20,
    "top_p": 0.95,
    "eos_token_id": [2, 0],
    "pad_token_id": 0,
    "do_sample": True,
    "use_cache": True,
}


@pytest.fixture
def base():
    torch.manual_seed(74)
    return Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=32,
            hidden_size=24,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=6,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()


def test_behavior_matches_native_scores_and_padding(base):
    prompts = [(1, 5), (1, 7, 9, 5), (1, 4, 5)]
    # Search for a seed that finishes one row early while another continues.
    actual = None
    for seed in range(30):
        actual = rollouts.sample_batch(base, prompts, SETTINGS, 12, seed)
        if len({len(row.ids) for row in actual}) > 1:
            break
    assert actual and len({len(row.ids) for row in actual}) > 1
    config = GenerationConfig.from_dict(
        dict(SETTINGS, max_new_tokens=12, output_scores=True, return_dict_in_generate=True)
    )
    inputs = torch.tensor([[0, 0, 1, 5], [1, 7, 9, 5], [0, 1, 4, 5]])
    torch.manual_seed(seed)
    native = base.generate(input_ids=inputs, attention_mask=inputs.ne(0), generation_config=config)
    for i, sampled in enumerate(actual):
        assert sampled.ids == tuple(native.sequences[i, 4 : 4 + len(sampled.ids)].tolist())
        expected = [
            float(scores[i].softmax(-1)[tok].log())
            for scores, tok in zip(native.scores[: len(sampled.ids)], sampled.ids, strict=True)
        ]
        assert sampled.logps == pytest.approx(expected, abs=1e-7)
        assert sampled.same_logits_ratio_error < 0.001


def test_reserved_batch_masks_only_injected_close(monkeypatch):
    marker = pairing.Markers(151667, (151668, 271))
    eos = pairing.EOS[0]
    prefix = rollouts.Sample((marker.open_id, 42), (-0.2, -0.3), 0.0)
    short = rollouts.Sample((77, eos), (-0.4, -0.5), 0.0)
    tail = rollouts.Sample((eos,), (-0.6,), 0.0)
    calls = []

    def sample(_model, prompts, _settings, cap, seed):
        calls.append((prompts, cap, seed))
        return [prefix, short] if len(prompts) == 2 else [tail]

    monkeypatch.setattr(rollouts, "sample_batch", sample)
    engine = SimpleNamespace(
        MARKERS=marker,
        G=2,
        B=2,
        prompt_ids=lambda _, prompt: (int(prompt),),
        seed=lambda _, attempt, phase, i: (attempt, phase, i),
    )
    scoped_pairing = SimpleNamespace(
        markers=lambda _: marker,
        checked=pairing.checked,
        EOS=pairing.EOS,
        open_at_split=pairing.open_at_split,
    )
    fixed = SimpleNamespace(
        pairing=scoped_pairing,
        SPLIT=2,
        RESERVE=3,
        native_scope=lambda: SimpleNamespace(completion_ids=pairing.native.completion_ids),
    )
    rows = rollouts.capture_batch(
        SimpleNamespace(eval=lambda: None),
        SimpleNamespace(decode=lambda *_args, **_kw: "text"),
        fixed,
        engine,
        {},
        5,
        ["case"],
        {"case": ("99", "")},
        {"eos_token_id": list(pairing.EOS), "pad_token_id": 151643, "max_new_tokens": 5},
    )
    assert rows[0].ids == (151667, 42, 151668, 271, eos)
    assert rows[0].behavior == (-0.2, -0.3, None, None, -0.6)
    assert rows[1].ids == (77, eos)
    assert rows[1].behavior == (-0.4, -0.5)
    assert calls == [
        ([(99,), (99,)], 2, (5, "prefix_batch", 0)),
        ([(99, 151667, 42, 151668, 271)], 1, (5, "tail", 0)),
    ]


def test_objective_filters_support_and_has_finite_gradients():
    head = torch.nn.Linear(4, 32, bias=False).requires_grad_(False)
    hidden = torch.ones(3, 4, requires_grad=True)
    warpers = policy_warpers(SETTINGS)
    with torch.no_grad():
        scores = head(hidden)
        processed = warpers(None, scores)
        targets = torch.stack((processed[0].argmax(), processed[1].argmin(), processed[2].argmax()))
    lp, supported, raw = selected(head, hidden, targets, warpers)
    assert supported.tolist() == [True, False, True]
    assert lp[supported].detach().tolist() == pytest.approx(
        processed.log_softmax(-1)[supported, targets[supported]].tolist()
    )
    old = lp.detach() + torch.tensor([0.4, 0.0, -0.4])
    loss, ratio, kl, clipped = objective(
        lp, supported, old, raw, raw.detach(), torch.tensor([-1.0, -1.0, 1.0])
    )
    assert ratio.tolist() == pytest.approx([torch.exp(torch.tensor(-0.4)).item(), 0, 1.4918247])
    assert clipped.tolist() == [True, True, True]
    assert kl.tolist() == [0, 0, 0]
    loss.sum().backward()
    assert torch.isfinite(hidden.grad).all()
    assert not hidden.grad.any()


def test_group_advantage_keeps_zero_reward_draws_and_uniform_groups():
    advantages = group_advantages(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]))
    assert advantages[0].tolist() == pytest.approx([1.4997, -0.4999, -0.4999, -0.4999])
    assert advantages[1].count_nonzero() == 0


@pytest.mark.parametrize("arm", ["ppo", "grpo"])
def test_native_tiny_update_and_exact_checkpoint_reload(base, tmp_path: Path, arm):
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    model.eval()
    initial = state.adapter_hash(model)
    outputs = rollouts.sample_batch(model, [(1, 5)] * 16, SETTINGS, 5, 102)
    batch = [
        rollouts.Rollout(
            str(i // 4), i % 4, (1, 5), sample, (), rollouts.Sample((), (), 0), False, ""
        )
        for i, sample in enumerate(outputs)
    ]
    trainer = OnlineTrainer(model, SETTINGS, arm, {"lr": 1e-4, "foreach": False})
    before = state.tensor_hash(trainer.critic.state_dict()) if arm == "ppo" else None
    optimizer_before = state.optimizer_hash(trainer.opt)
    rejected = trainer.step(
        batch, [0, 1, 1, 0] * 4, past_reward=0.5, replay_gate=lambda _: ["test-replay"]
    )
    assert rejected["replay_failures"] == ["test-replay"]
    assert not rejected["stepped"]
    assert state.adapter_hash(model) == initial
    assert state.optimizer_hash(trainer.opt) == optimizer_before
    if trainer.critic is not None:
        assert state.tensor_hash(trainer.critic.state_dict()) == before
    metrics = trainer.step(batch, [0, 1, 1, 0] * 4, past_reward=0.5)
    assert metrics["pre"]["support_loss_fraction"] == 0
    assert metrics["pre"]["supported_logp_error_max"] < 1e-4
    assert metrics["post"]["clip_fraction"] < 0.2
    assert metrics["actor_grad_norm"] > 0
    assert initial != state.adapter_hash(model)
    if arm == "ppo":
        assert metrics["critic_grad_norm"] > 0
        assert metrics["value_post_fit_mse"] < metrics["value"]["mse"]
        assert state.tensor_hash(trainer.critic.state_dict()) != before
    else:
        assert metrics["value"] is None
    path = tmp_path / "checkpoint"
    record = p1_online.checkpoint_receipt(path, trainer, Position(arm, 1), {"test": "tiny"})
    with torch.no_grad():
        trainer.actor[0].zero_()
        if trainer.critic is not None:
            trainer.critic.weight.zero_()
    assert p1_online.restore(path, trainer, record) == Position(arm, 1)
    assert state.adapter_hash(model) == record["adapter_sha256"]
    assert state.optimizer_hash(trainer.opt) == record["optimizer_sha256"]
    if trainer.critic is not None:
        assert trainer.critic.weight.count_nonzero() > 0
        with (path / "critic.safetensors").open("ab") as stream:
            stream.write(b"changed")
        with pytest.raises(ValueError, match="Critic checkpoint"):
            p1_online.restore(path, trainer, record)


def test_bootstrap_preserves_problem_pairing():
    case_ids = ["a", "b", "c"]
    schedule = [(case, i) for case in case_ids for i in range(2)]
    rows = {
        name: [
            {"case_id": case, "sample": draw, "exact": exact, "exact_e2": exact}
            for (case, draw), exact in zip(schedule, scores, strict=True)
        ]
        for name, scores in {"base": [0] * 6, "ppo": [1, 0] * 3, "grpo": [0] * 6}.items()
    }
    stats = paired_statistics(rows, case_ids, 2, 1000, 100)
    assert stats["exact"]["ppo_minus_grpo"] == {"points": 50.0, "ci95_points": [50.0, 50.0]}
    rows["grpo"].reverse()
    with pytest.raises(ValueError, match="pairing"):
        paired_statistics(rows, case_ids, 2, 1000, 100)


def test_continuation_proposal_preserves_frozen_scientific_settings(monkeypatch):
    from tools.rlaif import p1_continue

    parent = {
        "deadline": 1797440400,
        "optimizer": {"lr": 0.0001},
        "gates": {"clip_fraction_exclusive": 0.20},
        "schedule": {"smoke": ["same-smoke"], "matched": ["same-matched"]},
        "evaluation": {"seed": 12},
    }

    def read_parent(path, pin):
        assert path == p1_continue.PARENT
        assert pin == p1_continue.PARENT_PIN
        return parent

    monkeypatch.setattr(p1_continue.online, "read_plan", read_parent)
    continuation = p1_continue.proposal()
    assert continuation.pop("deadline") == 1797472800
    assert continuation.pop("continuation")["parent_sha256"] == p1_continue.PARENT_PIN
    assert continuation == {key: value for key, value in parent.items() if key != "deadline"}


def test_continuation_rejects_tampered_behavior_masks():
    from tools.rlaif import p1_continue

    row = {
        "case": "key",
        "draw": 0,
        "prefix": {"ids": [42], "logps": [-0.2], "same_logits_ratio_error": 1e-7},
        "inserted": [151668, 271],
        "tail": {"ids": [151645], "logps": [-0.3], "same_logits_ratio_error": 1e-7},
        "behavior_logps": [-0.2, None, None, -0.3],
    }
    plan = {"gates": p1_online.GATES}
    assert p1_continue.verify_rollout(row, "key", 0, plan) == (4, 2)
    row["behavior_logps"][1] = -0.1
    with pytest.raises(ValueError, match="mask"):
        p1_continue.verify_rollout(row, "key", 0, plan)
