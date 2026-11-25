"""Run one offline, synthetic Qwen3/LoRA SFT update and check local adapter reload.

From the repository root:
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  .venv-train/bin/python -m tools.sft_cpu_preflight
"""

import json
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from cmt_rl.sft_tokens import IGNORE_LABEL, SftTokens

SEED = 20261122
PAD = 0
EOS = 1
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
FIXTURE = (
    SftTokens((5, 8, 11, 13, EOS), (IGNORE_LABEL, IGNORE_LABEL, 11, 13, EOS)),
    SftTokens((6, 9, 14, EOS), (IGNORE_LABEL, IGNORE_LABEL, 14, EOS)),
)


def _batch() -> dict[str, torch.Tensor]:
    width = max(len(example.input_ids) for example in FIXTURE)
    ids, attention, labels = [], [], []
    for example in FIXTURE:
        length = len(example.input_ids)
        padding = width - length
        ids.append([*example.input_ids, *([PAD] * padding)])
        attention.append([1] * length + [0] * padding)
        labels.append([*example.labels, *([IGNORE_LABEL] * padding)])
    return {
        key: torch.tensor(rows, dtype=torch.long, device="cpu")
        for key, rows in (("input_ids", ids), ("attention_mask", attention), ("labels", labels))
    }


def run_preflight() -> dict[str, object]:
    torch.random.default_generator.manual_seed(SEED)
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        pad_token_id=PAD,
        eos_token_id=EOS,
        use_cache=False,
    )
    config._attn_implementation = "eager"
    with torch.device("cpu"):
        base = Qwen3ForCausalLM(config).float()
        reload_base = deepcopy(base)
        model = get_peft_model(
            base,
            LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.0,
                bias="none",
                target_modules=list(TARGET_MODULES),
                task_type="CAUSAL_LM",
            ),
        )
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    expected = {
        f"base_model.model.model.layers.0.self_attn.{module}.lora_{side}.default.weight"
        for module in TARGET_MODULES
        for side in ("A", "B")
    }
    if trainable.keys() != expected:
        raise AssertionError("Trainable parameters differ from the rank-8 attention adapter")
    frozen = {name: param for name, param in model.named_parameters() if not param.requires_grad}
    frozen_before = {name: param.detach().clone() for name, param in frozen.items()}
    adapter_before = {name: param.detach().clone() for name, param in trainable.items()}

    batch = _batch()
    inputs = {key: value for key, value in batch.items() if key != "labels"}
    model.train()
    optimizer = torch.optim.AdamW(trainable.values(), lr=0.01, weight_decay=0.0)
    output = model(**batch)
    if not torch.isfinite(output.loss).item():
        raise AssertionError("Non-finite supervised loss")
    # The logits at positions 1, 2, 3 and 1, 2 predict the visible suffixes and EOS.
    supervised_logits = torch.cat((output.logits[0, 1:4], output.logits[1, 1:3]))
    supervised_targets = torch.tensor([11, 13, EOS, 14, EOS], device="cpu")
    torch.testing.assert_close(output.loss, F.cross_entropy(supervised_logits, supervised_targets))
    output.loss.backward()
    for name, param in trainable.items():
        grad = param.grad
        if grad is None or not torch.isfinite(grad).all().item():
            raise AssertionError(f"Missing or non-finite gradient for {name}")
        if ".lora_B." in name and not torch.count_nonzero(grad).item():
            raise AssertionError(f"Zero first-step gradient for {name}")
    optimizer.step()

    for name, param in frozen.items():
        if (
            param.requires_grad
            or param.grad is not None
            or not torch.equal(param, frozen_before[name])
        ):
            raise AssertionError(f"Frozen parameter changed or received a gradient: {name}")
    changed_adapters = []
    for name, param in trainable.items():
        if not torch.isfinite(param).all().item():
            raise AssertionError(f"Non-finite adapter parameter after optimizer step: {name}")
        if not torch.equal(param, adapter_before[name]):
            changed_adapters.append(name)
    if set(changed_adapters) != {name for name in expected if ".lora_B." in name}:
        raise AssertionError("Unexpected adapter updates on the first zero-B initialization step")

    model.eval()
    with TemporaryDirectory(prefix="sft-cpu-preflight-") as directory, torch.inference_mode():
        adapter_path = Path(directory) / "adapter"
        expected_logits = model(**inputs).logits
        with model.disable_adapter():
            frozen_logits = model(**inputs).logits
        torch.testing.assert_close(
            frozen_logits, reload_base.eval()(**inputs).logits, rtol=0, atol=0
        )
        if torch.equal(expected_logits, frozen_logits):
            raise AssertionError("Updated adapter has no effect on the fixture logits")
        model.save_pretrained(adapter_path, safe_serialization=True, save_embedding_layers=False)
        reloaded = PeftModel.from_pretrained(
            reload_base, adapter_path, local_files_only=True
        ).eval()
        expected_state = get_peft_model_state_dict(model, save_embedding_layers=False)
        reloaded_state = get_peft_model_state_dict(reloaded, save_embedding_layers=False)
        torch.testing.assert_close(reloaded_state, expected_state, rtol=0, atol=0)
        torch.testing.assert_close(reloaded(**inputs).logits, expected_logits, rtol=0, atol=0)

    return {
        "status": "passed",
        "device": "cpu",
        "seed": SEED,
        "versions": {
            name: version(name) for name in ("torch", "transformers", "peft", "safetensors")
        },
        "updates": 1,
        "examples": len(FIXTURE),
        "supervised_tokens": supervised_targets.numel(),
        "loss": output.loss.item(),
        "rank": 8,
        "lora_alpha": 16,
        "target_modules": TARGET_MODULES,
        "trainable_parameters": sum(param.numel() for param in trainable.values()),
        "changed_adapter_tensors": len(changed_adapters),
        "unchanged_frozen_tensors": len(frozen),
        "reload": "exact_adapter_tensors_and_logits",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(run_preflight(), indent=2, sort_keys=True))
