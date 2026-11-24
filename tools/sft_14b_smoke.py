"""Offline, one-pass Qwen3-14B SFT smoke and separate adapter reload check.

Use .venv-train from the repository root. Set CUDA_VISIBLE_DEVICES to one
selected GPU for train and reload. The validate command needs no training stack.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
MAX_EXAMPLES = 16
MAX_TOKENS = 4096
MAX_MANIFEST_BYTES = 2 * 1024**2
VOCAB_SIZE = 151936
EOS = 151645
PAD = 151643
IGNORE = -100
SEED = 20261122
RANK = 8
ALPHA = 16
LR = 1e-4
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
PROBE_IDS = (42, 43, 44, 45)
PROBE_ATOL = 0.0
PROBE_RTOL = 0.0
PROFILE = "qwen3-14b-sft-smoke-v1"
ARTIFACTS = (
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
    "probe.safetensors",
)
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


@dataclass(frozen=True)
class Example:
    item_id: str
    group_id: str
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    prompt_tokens: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def _parse_example(row: Any) -> Example:
    _require(
        isinstance(row, dict) and row.keys() == {"item_id", "group_id", "input_ids", "labels"},
        "Expected only item_id, group_id, input_ids and labels per example",
    )
    for field in ("item_id", "group_id"):
        value = row[field]
        _require(
            isinstance(value, str) and IDENTIFIER.fullmatch(value) is not None, f"Invalid {field}"
        )
    ids, labels = row["input_ids"], row["labels"]
    _require(
        isinstance(ids, list)
        and isinstance(labels, list)
        and 3 <= len(ids) == len(labels) <= MAX_TOKENS,
        f"Require aligned input_ids and labels within {MAX_TOKENS} tokens",
    )
    _require(
        all(type(token) is int and 0 <= token < VOCAB_SIZE and token != PAD for token in ids),
        "Invalid token ID or padding in unpadded input",
    )
    _require(all(type(label) is int for label in labels), "Labels must be integers")
    prefix = next((index for index, label in enumerate(labels) if label != IGNORE), len(labels))
    _require(
        0 < prefix <= len(ids) - 2 and labels[prefix:] == ids[prefix:],
        "Require masked prompt followed by an exact supervised suffix",
    )
    _require(ids[-1] == EOS and EOS not in ids[prefix:-1], "Require one EOS ending the suffix")
    return Example(row["item_id"], row["group_id"], tuple(ids), tuple(labels), prefix)


def parse_manifest(raw: bytes, expected_sha256: str) -> tuple[Example, ...]:
    """Validate the exact reviewed bytes before handing any tokens to the runtime."""
    _require(len(raw) <= MAX_MANIFEST_BYTES, "Manifest exceeds byte limit")
    _require(hashlib.sha256(raw).hexdigest() == expected_sha256, "Manifest SHA-256 mismatch")
    manifest = json.loads(raw, object_pairs_hook=_object)
    _require(
        isinstance(manifest, dict)
        and manifest.keys() == {"schema_version", "partition", "tokenizer_revision", "examples"},
        "Expected a train-only pretokenized manifest",
    )
    _require(
        type(manifest["schema_version"]) is int and manifest["schema_version"] == 1,
        "Manifest schema_version must be integer 1",
    )
    _require(manifest["partition"] == "train", "Manifest partition must be train")
    _require(manifest["tokenizer_revision"] == REVISION, "Tokenizer revision mismatch")
    rows = manifest["examples"]
    _require(isinstance(rows, list) and 1 <= len(rows) <= MAX_EXAMPLES, "Require 1 to 16 examples")
    examples = tuple(_parse_example(row) for row in rows)
    _require(len({row.item_id for row in examples}) == len(examples), "Duplicate item ID")
    return examples


def _snapshot(path: Path) -> Path:
    snapshot = path.resolve(strict=True)
    _require(
        snapshot.is_dir()
        and snapshot.parts[-3:] == ("models--Qwen--Qwen3-14B", "snapshots", REVISION),
        "Expected the local Qwen3-14B HF snapshot directory at the pinned revision",
    )
    return snapshot


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _runtime() -> tuple[Any, dict[str, Any]]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    _require(torch.cuda.device_count() == 1, "Expose exactly one CUDA device")
    torch.cuda.set_device(0)
    _require(torch.cuda.is_bf16_supported(including_emulation=False), "Native CUDA BF16 required")
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch, {
        "packages": {
            name: version(name) for name in ("torch", "transformers", "peft", "safetensors")
        },
        "cuda": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "sdpa_backend": "math",
    }


def _base(torch: Any, snapshot: Path) -> Any:
    from transformers import AutoModelForCausalLM

    base, loading = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=None,
        output_loading_info=True,
    )
    _require(
        not any(loading[key] for key in ("missing_keys", "mismatched_keys", "error_msgs")),
        "Local snapshot did not initialize every required base weight",
    )
    _require(
        base.config.model_type == "qwen3"
        and base.config.vocab_size == VOCAB_SIZE
        and base.config._attn_implementation == "sdpa",
        "Loaded model differs from the pinned Qwen3 profile",
    )
    base.config.use_cache = False
    return base.to("cuda:0")


def _parameters(
    torch: Any, model: Any, *, trainable: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    expected = {
        f"base_model.model.model.layers.{layer}.self_attn.{target}.lora_{side}.default.weight"
        for layer in range(model.config.num_hidden_layers)
        for target in TARGETS
        for side in ("A", "B")
    }
    params = dict(model.named_parameters())
    adapter = {name: param for name, param in params.items() if ".lora_" in name}
    base = {name: param for name, param in params.items() if name not in adapter}
    _require(
        adapter.keys() == expected and bool(adapter) and bool(base), "Unexpected parameter set"
    )
    _require(
        all(
            param.shape[0 if ".lora_A." in name else 1] == RANK
            and param.requires_grad == trainable
            and param.dtype == torch.float32
            and str(param.device) == "cuda:0"
            for name, param in adapter.items()
        ),
        "Unexpected adapter rank, dtype, device or trainability",
    )
    _require(
        all(
            param.dtype == torch.bfloat16 and str(param.device) == "cuda:0"
            for param in base.values()
        ),
        "Expected frozen BF16 parameters on cuda:0",
    )
    _check_frozen(base)
    return adapter, base


def _check_frozen(base: dict[str, Any]) -> None:
    _require(
        all(not param.requires_grad and param.grad is None for param in base.values()),
        "A base parameter is trainable or has a gradient",
    )


def _base_hash(torch: Any, base: dict[str, Any]) -> str:
    """Hash every frozen parameter byte with a bounded host staging buffer."""
    digest = hashlib.sha256()
    for name, param in sorted(base.items()):
        _require(param.is_contiguous(), "Expected contiguous frozen Qwen3 parameter")
        digest.update(f"{name}:{tuple(param.shape)}\n".encode())
        raw = param.detach().view(torch.uint8).view(-1)
        for chunk in raw.split(16 * 1024**2):
            digest.update(memoryview(chunk.cpu().numpy()))
    return digest.hexdigest()


def _probe(torch: Any, model: Any) -> Any:
    model.eval()
    ids = torch.tensor([PROBE_IDS], device="cuda:0")
    with torch.inference_mode(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        logits = model(input_ids=ids, logits_to_keep=1).logits[0, -1].float().cpu()
    _require(logits.shape == (VOCAB_SIZE,) and torch.isfinite(logits).all().item(), "Bad probe")
    return logits


def _step(torch: Any, model: Any, optimizer: Any, adapter: dict[str, Any], row: Example) -> float:
    optimizer.zero_grad(set_to_none=True)
    ids = torch.tensor([row.input_ids], device="cuda:0")
    labels = torch.tensor([row.labels], device="cuda:0")
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
        _require(torch.isfinite(loss).item(), f"Nonfinite loss for {row.item_id}")
        loss.backward()
    gradients = [param.grad for param in adapter.values()]
    _require(all(grad is not None for grad in gradients), f"Missing gradient for {row.item_id}")
    _require(
        torch.stack([torch.isfinite(grad).all() for grad in gradients]).all().item(),
        f"Nonfinite gradient for {row.item_id}",
    )
    optimizer.step()
    return float(loss.item())


def _summary(rows: tuple[Example, ...]) -> dict[str, int]:
    return {
        "examples": len(rows),
        "groups": len({row.group_id for row in rows}),
        "input_tokens": sum(len(row.input_ids) for row in rows),
        "supervised_tokens": sum(len(row.input_ids) - row.prompt_tokens for row in rows),
        "max_sequence_tokens": max(len(row.input_ids) for row in rows),
    }


def _train(
    snapshot: Path, run_dir: Path, rows: tuple[Example, ...], manifest_sha: str
) -> dict[str, Any]:
    torch, runtime = _runtime()
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file

    run_dir.mkdir()
    torch.cuda.reset_peak_memory_stats()
    model = get_peft_model(
        _base(torch, snapshot),
        LoraConfig(
            r=RANK,
            lora_alpha=ALPHA,
            lora_dropout=0.0,
            bias="none",
            target_modules=list(TARGETS),
            task_type="CAUSAL_LM",
        ),
        autocast_adapter_dtype=True,
    )
    adapter, base = _parameters(torch, model, trainable=True)
    initial = {name: param.detach().cpu() for name, param in adapter.items()}
    _require(
        all(
            not value.count_nonzero().item()
            for name, value in initial.items()
            if ".lora_B." in name
        ),
        "Expected fresh zero-B adapter initialization",
    )
    base_sha = _base_hash(torch, base)
    initial_probe = _probe(torch, model)
    with model.disable_adapter():
        base_probe = _probe(torch, model)
    _require(torch.equal(initial_probe, base_probe), "Zero-B adapter changed initial logits")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    optimizer = torch.optim.AdamW(adapter.values(), lr=LR, weight_decay=0.0)
    losses = []
    for row in rows:
        losses.append(_step(torch, model, optimizer, adapter, row))
        _check_frozen(base)
    optimizer.zero_grad(set_to_none=True)
    _require(
        torch.stack([torch.isfinite(param).all() for param in adapter.values()]).all().item(),
        "Nonfinite adapter parameter after update",
    )
    changed = [
        name
        for name, param in adapter.items()
        if not torch.equal(param.detach().cpu(), initial[name])
    ]
    _require(any(".lora_B." in name for name in changed), "No adapter B tensor updated")
    _require(_base_hash(torch, base) == base_sha, "Frozen base bytes changed")
    model.gradient_checkpointing_disable()
    probe = _probe(torch, model)
    with model.disable_adapter():
        frozen_probe = _probe(torch, model)
    _require(torch.equal(frozen_probe, base_probe), "Base-only logits changed after training")
    _require(not torch.equal(probe, base_probe), "Trained adapter did not change probe logits")
    model.save_pretrained(run_dir / "adapter", safe_serialization=True, save_embedding_layers=False)
    save_file({"logits": probe, "base_logits": base_probe}, run_dir / "probe.safetensors")
    report = {
        "profile": PROFILE,
        "model_revision": REVISION,
        "manifest_sha256": manifest_sha,
        "runtime": runtime,
        "seed": SEED,
        "batch_size": 1,
        "loss_normalization": "per-example mean over shifted supervised tokens",
        "learning_rate": LR,
        "rank": RANK,
        "lora_alpha": ALPHA,
        "target_modules": list(TARGETS),
        "base_sha256": base_sha,
        "probe_input_ids": list(PROBE_IDS),
        "probe_atol": PROBE_ATOL,
        "probe_rtol": PROBE_RTOL,
        "adapter_effect_max_abs": (probe - base_probe).abs().max().item(),
        "artifacts": {path: _digest(run_dir / path) for path in ARTIFACTS},
        **_summary(rows),
        "updates": len(losses),
        "losses": losses,
        "changed_adapter_tensors": len(changed),
        "unchanged_base_tensors": len(base),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    with (run_dir / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, indent=2)
        stream.write("\n")
    return report


def _reload_report(run_dir: Path) -> dict[str, Any]:
    report = json.loads((run_dir / "report.json").read_bytes(), object_pairs_hook=_object)
    _require(
        isinstance(report, dict)
        and report.get("profile") == PROFILE
        and report.get("model_revision") == REVISION
        and report.get("probe_input_ids") == list(PROBE_IDS)
        and report.get("probe_atol") == PROBE_ATOL
        and report.get("probe_rtol") == PROBE_RTOL,
        "Run receipt does not match the pinned smoke and probe profile",
    )
    _require(
        report.get("artifacts") == {path: _digest(run_dir / path) for path in ARTIFACTS},
        "Smoke artifact SHA-256 mismatch",
    )
    return cast(dict[str, Any], report)


def _reload(snapshot: Path, run_dir: Path) -> dict[str, Any]:
    report = _reload_report(run_dir)
    torch, runtime = _runtime()
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    _require(report.get("runtime") == runtime, "Fresh-process runtime differs from training")
    model = PeftModel.from_pretrained(
        _base(torch, snapshot),
        run_dir / "adapter",
        local_files_only=True,
        is_trainable=False,
        autocast_adapter_dtype=True,
    )
    config = model.peft_config["default"]
    _require(
        config.r == RANK and config.lora_alpha == ALPHA and config.target_modules == set(TARGETS),
        "Reloaded adapter rank, scale or targets differ",
    )
    _, base = _parameters(torch, model, trainable=False)
    _require(_base_hash(torch, base) == report.get("base_sha256"), "Reloaded base SHA-256 mismatch")
    saved = load_file(run_dir / ARTIFACTS[1])
    restored = get_peft_model_state_dict(model, save_embedding_layers=False)
    torch.testing.assert_close(restored, saved, rtol=0, atol=0, check_device=False)
    expected = load_file(run_dir / "probe.safetensors")
    actual = _probe(torch, model)
    with model.disable_adapter():
        actual_base = _probe(torch, model)
    torch.testing.assert_close(actual, expected["logits"], rtol=PROBE_RTOL, atol=PROBE_ATOL)
    torch.testing.assert_close(
        actual_base, expected["base_logits"], rtol=PROBE_RTOL, atol=PROBE_ATOL
    )
    _require(not torch.equal(actual, actual_base), "Reloaded adapter did not change probe logits")
    return {
        "profile": PROFILE,
        "status": "reload_passed",
        "probe_max_abs_error": (actual - expected["logits"]).abs().max().item(),
        "adapter_effect_max_abs": (actual - actual_base).abs().max().item(),
        "probe_atol": PROBE_ATOL,
        "probe_rtol": PROBE_RTOL,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="validate reviewed manifest without CUDA")
    train = commands.add_parser("train", help="run one pass over the manifest on one visible GPU")
    reload = commands.add_parser("reload", help="verify adapter and probe in a fresh invocation")
    for command in (validate, train):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--manifest-sha256", required=True)
    for command in (train, reload):
        command.add_argument("--snapshot", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "reload":
            outcome = _reload(_snapshot(args.snapshot), args.run_dir)
        else:
            with args.manifest.open("rb") as stream:
                rows = parse_manifest(stream.read(MAX_MANIFEST_BYTES + 1), args.manifest_sha256)
            if args.command == "train":
                outcome = _train(_snapshot(args.snapshot), args.run_dir, rows, args.manifest_sha256)
            else:
                outcome = {"status": "manifest_valid", **_summary(rows)}
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(outcome, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
