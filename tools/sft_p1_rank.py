"""Matched P1 SFT for Qwen3-14B ranks 8 and 32.

Each SHA-pinned JSON file uses schema_version 1, partition train or validation,
tokenizer_revision and examples. Rows use the smoke's item_id, group_id,
input_ids and labels schema. Validate on CPU before running either rank. Under
.venv-train, expose one CUDA device and use a fresh run directory for each rank.
The final step is fixed in advance. Validation loss is diagnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tools import sft_14b_smoke as smoke

PROFILE = "qwen3-14b-p1-sft-rank-v1"
RANKS = (8, 32)
MAX_EXAMPLES = 192
MAX_MANIFEST_BYTES = 12 * 1024**2
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
Partition = Literal["train", "validation"]


@dataclass(frozen=True)
class Manifest:
    partition: Partition
    sha256: str
    rows: tuple[smoke.Example, ...]


def parse_manifest(raw: bytes, expected_sha256: str, *, partition: Partition) -> Manifest:
    """Check schema, exact byte binding, and assistant mask without loading Torch."""
    smoke._require(partition in {"train", "validation"}, "Only train and validation are supported")
    smoke._require(len(raw) <= MAX_MANIFEST_BYTES, "Manifest exceeds byte limit")
    smoke._require(hashlib.sha256(raw).hexdigest() == expected_sha256, "Manifest SHA-256 mismatch")
    value = json.loads(raw, object_pairs_hook=smoke._object)
    smoke._require(
        isinstance(value, dict)
        and value.keys() == {"schema_version", "partition", "tokenizer_revision", "examples"},
        "Expected a pretokenized rank manifest",
    )
    smoke._require(
        type(value["schema_version"]) is int and value["schema_version"] == 1,
        "Manifest schema_version must be integer 1",
    )
    smoke._require(value["partition"] == partition, f"Manifest partition must be {partition}")
    smoke._require(value["tokenizer_revision"] == smoke.REVISION, "Tokenizer revision mismatch")
    rows = value["examples"]
    smoke._require(
        isinstance(rows, list) and 1 <= len(rows) <= MAX_EXAMPLES,
        f"Require 1 to {MAX_EXAMPLES} examples in {partition}",
    )
    examples = tuple(smoke._parse_example(row) for row in rows)
    smoke._require(len({row.item_id for row in examples}) == len(examples), "Duplicate item ID")
    return Manifest(partition, expected_sha256, examples)


def _read_manifest(path: Path, expected_sha256: str, *, partition: Partition) -> Manifest:
    with path.open("rb") as stream:
        return parse_manifest(
            stream.read(MAX_MANIFEST_BYTES + 1), expected_sha256, partition=partition
        )


def _check_pair(train: Manifest, validation: Manifest) -> None:
    smoke._require(
        train.partition == "train" and validation.partition == "validation",
        "Expected train and validation manifests",
    )
    smoke._require(
        {row.item_id for row in train.rows}.isdisjoint(row.item_id for row in validation.rows),
        "Train and validation item IDs overlap",
    )
    smoke._require(
        {row.group_id for row in train.rows}.isdisjoint(row.group_id for row in validation.rows),
        "Train and validation group IDs overlap",
    )


def _adapter_settings(rank: int) -> dict[str, Any]:
    smoke._require(type(rank) is int and rank in RANKS, "Rank must be 8 or 32")
    return {
        "r": rank,
        "lora_alpha": 2 * rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": list(smoke.TARGETS),
        "task_type": "CAUSAL_LM",
        "init_lora_weights": True,
        "use_rslora": False,
    }


def _parameters(torch: Any, model: Any, rank: int) -> tuple[dict[str, Any], dict[str, Any]]:
    # The smoke's parameter helper is hard-coded to rank eight.
    expected = {
        f"base_model.model.model.layers.{layer}.self_attn.{target}.lora_{side}.default.weight"
        for layer in range(model.config.num_hidden_layers)
        for target in smoke.TARGETS
        for side in ("A", "B")
    }
    params = dict(model.named_parameters())
    adapter = {name: param for name, param in params.items() if param.requires_grad}
    base = {name: param for name, param in params.items() if name not in adapter}
    smoke._require(bool(expected) and adapter.keys() == expected and bool(base), "Bad LoRA targets")
    smoke._require(
        all(
            param.shape[0 if ".lora_A." in name else 1] == rank
            and param.dtype == torch.float32
            and str(param.device) == "cuda:0"
            for name, param in adapter.items()
        ),
        "Unexpected LoRA parameter rank, dtype, or device",
    )
    smoke._require(
        all(
            param.dtype == torch.bfloat16 and str(param.device) == "cuda:0"
            for param in base.values()
        ),
        "Expected frozen BF16 base on cuda:0",
    )
    smoke._check_frozen(base)
    return adapter, base


def _loss_summary(rows: tuple[smoke.Example, ...], losses: list[float]) -> dict[str, float | int]:
    smoke._require(bool(rows) and all(math.isfinite(loss) for loss in losses), "Bad loss metrics")
    counts = [len(row.labels) - row.prompt_tokens for row in rows]
    total = sum(counts)
    sum_nll = math.fsum(loss * count for loss, count in zip(losses, counts, strict=True))
    return {"supervised_tokens": total, "sum_nll": sum_nll, "mean_nll": sum_nll / total}


def _validation_loss(
    torch: Any, model: Any, rows: tuple[smoke.Example, ...]
) -> dict[str, float | int]:
    model.eval()
    losses = []
    with torch.inference_mode(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for row in rows:
            ids = torch.tensor([row.input_ids], device="cuda:0")
            labels = torch.tensor([row.labels], device="cuda:0")
            loss = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss
            value = float(loss.item())
            smoke._require(math.isfinite(value), f"Nonfinite validation loss for {row.item_id}")
            losses.append(value)
    return _loss_summary(rows, losses)


def _train(
    snapshot: Path,
    run_dir: Path,
    train: Manifest,
    validation: Manifest,
    *,
    rank: int,
    passes: int = 1,
) -> dict[str, Any]:
    settings = _adapter_settings(rank)
    smoke._require(type(passes) is int and passes in (1, 3), "Expected one or three passes")
    _check_pair(train, validation)
    run_dir.mkdir()
    torch, runtime = smoke._runtime()
    from peft import LoraConfig, get_peft_model

    torch.cuda.reset_peak_memory_stats()
    model = get_peft_model(
        smoke._base(torch, snapshot), LoraConfig(**settings), autocast_adapter_dtype=True
    )
    adapter, base = _parameters(torch, model, rank)
    adapter_b = [param.detach() for name, param in adapter.items() if ".lora_B." in name]
    smoke._require(
        all(not value.count_nonzero().item() for value in adapter_b),
        "Expected fresh zero-B adapter",
    )
    base_sha256 = smoke._base_hash(torch, base)
    validation_before = _validation_loss(torch, model, validation.rows)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    optimizer = torch.optim.AdamW(adapter.values(), lr=smoke.LR, weight_decay=0.0)
    training_rows = train.rows * passes
    losses = []
    for row in training_rows:
        losses.append(smoke._step(torch, model, optimizer, adapter, row))
        smoke._check_frozen(base)
        if passes > 1 and len(losses) % len(train.rows) == 0:
            print(f"Completed pass {len(losses) // len(train.rows)}/{passes}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    model.gradient_checkpointing_disable()
    smoke._require(
        torch.stack([torch.isfinite(param).all() for param in adapter.values()]).all().item(),
        "Nonfinite adapter parameter after update",
    )
    changed_b = sum(bool(value.count_nonzero().item()) for value in adapter_b)
    smoke._require(changed_b > 0, "No LoRA B parameter changed")
    smoke._require(smoke._base_hash(torch, base) == base_sha256, "Frozen base bytes changed")
    validation_after = _validation_loss(torch, model, validation.rows)
    adapter_dir = run_dir / "adapter"
    model.save_pretrained(str(adapter_dir), safe_serialization=True, save_embedding_layers=False)
    report = {
        "profile": PROFILE,
        "model_revision": smoke.REVISION,
        "tokenizer_revision": smoke.REVISION,
        "runtime": runtime,
        "seed": smoke.SEED,
        "passes": passes,
        "batch_size": 1,
        "gradient_checkpointing": "non_reentrant",
        "optimizer": "AdamW",
        "learning_rate": smoke.LR,
        "weight_decay": 0.0,
        "training_objective": "per-example mean over shifted supervised tokens",
        "selection": "fixed_final_step",
        "lora": settings,
        "trainable_parameters": sum(param.numel() for param in adapter.values()),
        "changed_b_tensors": changed_b,
        "base_sha256": base_sha256,
        "updates": len(losses),
        "train": {
            "sha256": train.sha256,
            **smoke._summary(train.rows),
            "loss": _loss_summary(training_rows, losses),
        },
        "validation": {
            "sha256": validation.sha256,
            **smoke._summary(validation.rows),
            "before": validation_before,
            "after": validation_after,
        },
        "adapter_files": {name: smoke._digest(adapter_dir / name) for name in ADAPTER_FILES},
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    with (run_dir / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="validate both manifests on CPU")
    train_parser = commands.add_parser(
        "train", help="train one rank and save its fixed final adapter"
    )
    for command in (validate, train_parser):
        command.add_argument("--train", type=Path, required=True)
        command.add_argument("--train-sha256", required=True)
        command.add_argument("--validation", type=Path, required=True)
        command.add_argument("--validation-sha256", required=True)
    train_parser.add_argument("--rank", type=int, choices=RANKS, required=True)
    train_parser.add_argument("--passes", type=int, choices=(1, 3), default=1)
    train_parser.add_argument("--snapshot", type=Path, required=True)
    train_parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        train = _read_manifest(args.train, args.train_sha256, partition="train")
        validation = _read_manifest(args.validation, args.validation_sha256, partition="validation")
        _check_pair(train, validation)
        if args.command == "train":
            outcome = _train(
                smoke._snapshot(args.snapshot),
                args.run_dir,
                train,
                validation,
                rank=args.rank,
                passes=args.passes,
            )
        else:
            outcome = {
                "status": "manifests_valid",
                "train": {"sha256": train.sha256, **smoke._summary(train.rows)},
                "validation": {"sha256": validation.sha256, **smoke._summary(validation.rows)},
            }
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(outcome, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
