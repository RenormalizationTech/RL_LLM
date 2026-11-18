"""Offline toy compatibility probe; does not establish T7/T9 acceptance."""

# ruff: noqa: E402
import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path

for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[key] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM, set_seed
from trl import GRPOConfig, GRPOTrainer

torch.set_num_threads(1)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
root = parser.parse_args().output
root.mkdir(parents=True, exist_ok=False)


class RewardUnavailable(RuntimeError):
    pass


class CapturingTrainer(GRPOTrainer):
    def _generate_and_score_completions(self, inputs):
        outputs = super()._generate_and_score_completions(inputs)
        self.probe_batch = {
            key: value.detach().clone()
            for key, value in outputs.items()
            if isinstance(value, torch.Tensor)
        }
        self.probe_advantages = outputs["advantages"].detach().cpu().tolist()
        self.probe_reference_logps = outputs["ref_per_token_logps"].detach().cpu().tolist()
        return outputs

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        assert not return_outputs
        actual = super().compute_loss(model, inputs, **kwargs)
        ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], dim=1)
        mask = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1)
        length = inputs["completion_ids"].shape[1]
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        logps = (logits[:, :-1, :][:, -length:, :] / self.temperature).log_softmax(-1)
        selected = logps.gather(-1, inputs["completion_ids"].unsqueeze(-1)).squeeze(-1)
        old = inputs.get("old_per_token_logps", selected.detach())
        ratio = (selected - old).exp()
        advantage = inputs["advantages"].unsqueeze(-1)
        clipped = ratio.clamp(1 - 0.2, 1 + 0.2)
        delta = inputs["ref_per_token_logps"] - selected
        kl = delta.exp() - delta - 1
        token_loss = -torch.minimum(ratio * advantage, clipped * advantage) + 0.04 * kl
        completion_mask = inputs["completion_mask"]
        independent = (
            (token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1)
        ).mean()
        parameters = [value for value in model.parameters() if value.requires_grad]
        actual_grad = torch.autograd.grad(actual, parameters, retain_graph=True)
        expected_grad = torch.autograd.grad(independent, parameters)
        assert torch.allclose(actual, independent, atol=1e-7, rtol=1e-5)
        errors = []
        for observed, expected in zip(actual_grad, expected_grad, strict=True):
            assert torch.allclose(observed, expected, atol=2e-6, rtol=2e-4)
            errors.append((observed - expected).abs().max().item())
        self.probe_loss_check = {
            "actual_loss": actual.detach().item(),
            "independent_loss": independent.detach().item(),
            "maximum_adapter_gradient_error": max(errors),
            "independent_kl_mean": kl.detach().mean().item(),
        }
        return actual


def run_case(mode):
    set_seed(42)
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "alpha": 3, "beta": 4}
    vocab.update({f"t{i}": i for i in range(5, 32)})
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )
    tokenizer.padding_side = "left"
    tokenizer.model_input_names = ["input_ids", "attention_mask"]
    model = Qwen3ForCausalLM(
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
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=2,
            lora_alpha=4,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    if mode == "varied_kl":
        # A separate synthetic fixture makes the KL term nonzero before an update.
        with torch.no_grad():
            for name, value in model.named_parameters():
                if "lora_B" in name:
                    value.fill_(0.2)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    assert trainable and all("lora_" in name for name in trainable)
    calls = []

    def rewards(prompts, completions, **kwargs):
        assert len(prompts) == len(completions) == 4
        assert prompts[0] == prompts[1] and prompts[2] == prompts[3]
        assert prompts[0] != prompts[2]
        calls.append({"prompts": prompts, "completions": completions})
        if mode == "unavailable":
            raise RewardUnavailable("Deliberate mock infrastructure failure")
        return [0.0, 1.0, 0.0, 1.0] if mode.startswith("varied") else [1.0] * 4

    args = GRPOConfig(
        output_dir=str(root / mode),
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
        learning_rate=1e-3,
        weight_decay=0.0,
        beta=0.04,
        loss_type="grpo",
        scale_rewards="group",
        epsilon=0.2,
        use_vllm=False,
        report_to=[],
        disable_tqdm=True,
        save_strategy="no",
        logging_steps=1,
        gradient_checkpointing=False,
        seed=42,
        data_seed=42,
        generation_kwargs={"min_new_tokens": 2},
    )
    trainer = CapturingTrainer(
        model=model,
        args=args,
        reward_funcs=rewards,
        train_dataset=Dataset.from_dict({"prompt": ["alpha", "beta"]}),
        processing_class=tokenizer,
    )
    failure = None
    try:
        trainer.train()
    except RewardUnavailable as error:
        failure = type(error).__name__
    changed = [
        name
        for name, value in model.named_parameters()
        if not torch.equal(before[name], value.detach())
    ]
    assert set(changed) <= trainable, changed
    assert len(calls) == 1
    result = {
        "mode": mode,
        "reward_calls": len(calls),
        "global_step": trainer.state.global_step,
        "changed_parameters": changed,
        "trainable_parameters": sorted(trainable),
        "failure": failure,
        "logs": trainer.state.log_history,
    }
    if mode == "unavailable":
        assert failure == "RewardUnavailable" and trainer.state.global_step == 0
        assert not changed
    else:
        expected = 0.5 / (math.sqrt(0.5) + 1e-4)
        target = [-expected, expected] * 2 if mode.startswith("varied") else [0.0] * 4
        assert torch.allclose(torch.tensor(trainer.probe_advantages), torch.tensor(target))
        assert trainer.state.global_step == 1 and failure is None
        assert all(math.isfinite(float(log.get("loss", 0))) for log in trainer.state.log_history)
        assert bool(changed) == (mode.startswith("varied"))
        assert all(math.isfinite(x) for row in trainer.probe_reference_logps for x in row)
        result["loss_gradient_check"] = trainer.probe_loss_check
        if mode == "varied_kl":
            assert trainer.probe_loss_check["independent_kl_mean"] > 1e-8
        result["advantages"] = trainer.probe_advantages
        result["expected_advantages"] = target
        result["finite_reference_logps"] = True
        batch = trainer.probe_batch
        full_ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1)
        full_mask = torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1)
        length = batch["completion_ids"].shape[1]
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            logits = model(input_ids=full_ids, attention_mask=full_mask).logits
            logps = (logits[:, :-1, :][:, -length:, :] / trainer.temperature).log_softmax(-1)
            independent_reference = logps.gather(-1, batch["completion_ids"].unsqueeze(-1)).squeeze(
                -1
            )
        assert torch.allclose(independent_reference, batch["ref_per_token_logps"], atol=1e-6)
        result["reference_matches_frozen_base_after_update"] = True
    return result


report = {
    "scope": "CPU-only randomly initialized tiny Qwen3 and LoRA compatibility probe",
    "acceptance": "preliminary only; not T7 model feasibility or T9 trainer recovery acceptance",
    "network_calls": 0,
    "project_data_used": False,
    "gpu_used": False,
    "versions": {
        name: metadata.version(name)
        for name in ("torch", "transformers", "peft", "accelerate", "trl", "datasets")
    },
    "cases": [run_case(mode) for mode in ("varied", "varied_kl", "constant", "unavailable")],
    "limitations": [
        "No durable pending-batch journal or checkpoint publication tested",
        "No GPU/bfloat16/memory or cached 4B model feasibility tested",
        "Only toy token-level GRPO loss/gradients tested; "
        "no clipping, variable-length or post-optimizer recovery coverage",
    ],
}
source = Path(__file__)
report["probe_source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
(root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print("CPU compatibility probe passed all four cases")
