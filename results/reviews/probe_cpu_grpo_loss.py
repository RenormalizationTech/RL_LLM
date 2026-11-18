"""Independent clipping/variable-length GRPO loss and gradient checks on CPU toys."""

# ruff: noqa: E402
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, set_seed
from trl import GRPOConfig, GRPOTrainer


def selected_logps(model, batch, temperature):
    ids = torch.cat((batch["prompt_ids"], batch["completion_ids"]), dim=1)
    mask = torch.cat((batch["prompt_mask"], batch["completion_mask"]), dim=1)
    count = batch["completion_ids"].shape[1]
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    logps = (logits[:, :-1, :][:, -count:, :] / temperature).log_softmax(-1)
    return logps.gather(-1, batch["completion_ids"].unsqueeze(-1)).squeeze(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    root = parser.parse_args().output
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    set_seed(20261125)
    backend = Tokenizer(WordLevel(vocab={f"t{i}": i for i in range(32)}, unk_token="t2"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="t0", eos_token="t1", unk_token="t2"
    )
    tokenizer.padding_side = "left"
    tokenizer.model_input_names = ["input_ids", "attention_mask"]
    model = get_peft_model(
        Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=64,
                pad_token_id=0,
                eos_token_id=1,
                attention_dropout=0.0,
                tie_word_embeddings=True,
            )
        ),
        LoraConfig(
            r=2,
            lora_alpha=4,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    with torch.no_grad():
        for name, value in model.named_parameters():
            if "lora_B" in name:
                value.fill_(0.2)
    args = GRPOConfig(
        output_dir=str(root / "trainer"),
        use_cpu=True,
        bf16=False,
        fp16=False,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        steps_per_generation=1,
        num_iterations=1,
        num_generations=2,
        max_completion_length=4,
        max_prompt_length=8,
        max_steps=1,
        beta=0.04,
        loss_type="grpo",
        scale_rewards="group",
        epsilon=0.2,
        importance_sampling_level="token",
        temperature=1.0,
        use_vllm=False,
        report_to=[],
        disable_tqdm=True,
        save_strategy="no",
        gradient_checkpointing=False,
    )

    def unused_reward(**kwargs):
        raise AssertionError("No generation or reward callback permitted in this loss-only probe")

    trainer = GRPOTrainer(
        model=model,
        args=args,
        reward_funcs=unused_reward,
        train_dataset=Dataset.from_dict({"prompt": ["t3", "t4"]}),
        processing_class=tokenizer,
    )
    # Transformers normally supplies this immediately before training_step.
    # This standalone loss-only fixture supports exactly one accumulation step.
    assert trainer.args.gradient_accumulation_steps == 1
    trainer.current_gradient_accumulation_steps = 1
    batch = {
        "prompt_ids": torch.tensor([[0, 3, 4], [0, 3, 4], [5, 6, 7], [5, 6, 7]]),
        "prompt_mask": torch.tensor([[0, 1, 1], [0, 1, 1], [1, 1, 1], [1, 1, 1]]),
        "completion_ids": torch.tensor(
            [[8, 9, 1, 0], [10, 1, 0, 0], [11, 12, 13, 1], [1, 0, 0, 0]]
        ),
        "completion_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]]),
    }
    mask = batch["completion_mask"]
    with torch.no_grad(), model.disable_adapter():
        reference = selected_logps(model, batch, trainer.temperature)
    batch["ref_per_token_logps"] = reference
    parameters = [value for value in model.parameters() if value.requires_grad]
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    ratios = torch.tensor(
        [[1.4, 0.6, 1, 1.1], [0.6, 1.4, 1, 1.1], [0.6, 1.4, 1.1, 0.9], [1.4, 0.6, 0.9, 1.1]]
    )
    rewards = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    advantages = (
        (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True) + 1e-4)
    ).flatten()
    results = []
    for name, beta, adv in [
        ("clipping_variable_lengths", 0.0, advantages),
        ("clipping_variable_lengths_nonzero_KL", 0.04, advantages),
        ("constant_advantages_variable_lengths", 0.0, torch.zeros(4)),
    ]:
        trainer.beta = beta
        model.train()
        chosen = selected_logps(model, batch, trainer.temperature)
        old = chosen.detach() - ratios.log()
        inputs = dict(batch, old_per_token_logps=old, advantages=adv)
        actual = trainer.compute_loss(model, inputs)
        # Independent full-vocabulary forward; no trainer probability/loss helper.
        logps = selected_logps(model, batch, trainer.temperature)
        ratio = (logps - old).exp()
        first = ratio * adv[:, None]
        second = ratio.clamp(0.8, 1.2) * adv[:, None]
        delta = reference - logps
        kl = delta.exp() - delta - 1
        per_token = -torch.minimum(first, second) + beta * kl
        expected = ((per_token * mask).sum(1) / mask.sum(1)).mean()
        actual_grad = torch.autograd.grad(actual, parameters, retain_graph=True)
        expected_grad = torch.autograd.grad(expected, parameters)
        assert torch.allclose(actual, expected, atol=1e-7, rtol=1e-5), (actual, expected)
        errors = []
        for observed, wanted in zip(actual_grad, expected_grad, strict=True):
            assert torch.isfinite(observed).all() and torch.isfinite(wanted).all()
            assert torch.allclose(observed, wanted, atol=2e-6, rtol=2e-4)
            errors.append((observed - wanted).abs().max().item())
        clipped = ((second < first) & mask.bool()).sum().item()
        if name.startswith("clipping"):
            assert 0 < clipped < mask.sum().item()
        if beta:
            assert kl[mask.bool()].mean().item() > 1e-8
        if name.startswith("constant"):
            assert actual.item() == 0 and all(not grad.count_nonzero() for grad in actual_grad)
        results.append(
            {
                "name": name,
                "beta": beta,
                "actual_loss": actual.item(),
                "independent_loss": expected.item(),
                "active_tokens": mask.sum().item(),
                "clipped_active_tokens": clipped,
                "maximum_adapter_gradient_error": max(errors),
                "independent_KL_mean": kl[mask.bool()].mean().item(),
            }
        )
    assert all(
        torch.equal(before[name], value.detach()) for name, value in model.named_parameters()
    )
    assert not torch.cuda.is_initialized()
    record = {
        "status": "passed",
        "scope": "CPU-only tiny random LoRA model; synthetic old-policy ratios",
        "loss_type": "grpo",
        "completion_lengths": mask.sum(1).tolist(),
        "cases": results,
        "optimizer_updates": 0,
        "parameters_unchanged": True,
        "cuda_context_initialized": False,
        "project_data_used": False,
        "network_calls": 0,
        "versions": {
            name: metadata.version(name)
            for name in ("torch", "transformers", "peft", "accelerate", "trl", "datasets")
        },
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "limitations": (
            "Not GPU/policy feasibility, sampled-rollout replay, checkpoint recovery "
            "or full T9 acceptance"
        ),
    }
    (root / "report.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
