"""Synthetic tests for the matched P1 rank runner's CPU-facing contract."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools import sft_14b_smoke as smoke
from tools import sft_p1_rank as rank


def _row(item: str, group: str, *, target_tokens: int = 2) -> dict[str, object]:
    target = [42] * (target_tokens - 1) + [smoke.EOS]
    return {
        "item_id": item,
        "group_id": group,
        "input_ids": [41, smoke.EOS, *target],
        "labels": [smoke.IGNORE, smoke.IGNORE, *target],
    }


def _document(kind: rank.Partition, rows: list[dict[str, object]], **extra: object) -> bytes:
    return json.dumps(
        {
            "schema_version": 1,
            "partition": kind,
            "tokenizer_revision": smoke.REVISION,
            "examples": rows,
            **extra,
        }
    ).encode()


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _parse(partition: rank.Partition, *rows: dict[str, object]) -> rank.Manifest:
    raw = _document(partition, list(rows))
    return rank.parse_manifest(raw, _sha(raw), partition=partition)


def test_accepts_hundred_rows_and_preserves_order_and_masks() -> None:
    rows = [_row(f"t{i}", f"g{i // 2}") for i in range(105, 0, -1)]
    train = _parse("train", *rows)
    validation = _parse("validation", _row("v", "other"))
    rank._check_pair(train, validation)
    assert [row.item_id for row in train.rows] == [row["item_id"] for row in rows]
    assert train.rows[0].prompt_tokens == 2
    assert train.rows[0].labels == (smoke.IGNORE, smoke.IGNORE, 42, smoke.EOS)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"partition": "test"}, "partition must be train"),
        ({"partition": "validation"}, "partition must be train"),
        ({"schema_version": True}, "schema_version"),
        ({"tokenizer_revision": "main"}, "Tokenizer revision mismatch"),
        ({"reference": "unexpected"}, "pretokenized rank manifest"),
        ({"examples": []}, "Require 1 to"),
        ({"examples": [_row("t", "g")] * (rank.MAX_EXAMPLES + 1)}, "Require 1 to"),
    ],
)
def test_rejects_wrong_schema_or_partition(extra: dict[str, object], message: str) -> None:
    raw = _document("train", [_row("t", "g")], **extra)
    with pytest.raises(ValueError, match=message):
        rank.parse_manifest(raw, _sha(raw), partition="train")


def test_rejects_bad_hash_duplicate_json_keys_and_file_overflow() -> None:
    raw = _document("train", [_row("t", "g")])
    with pytest.raises(ValueError, match="SHA-256"):
        rank.parse_manifest(raw, "0" * 64, partition="train")
    duplicate = b'{"partition":"train","partition":"validation"}'
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        rank.parse_manifest(duplicate, _sha(duplicate), partition="train")
    with pytest.raises(ValueError, match="byte limit"):
        rank.parse_manifest(b" " * (rank.MAX_MANIFEST_BYTES + 1), "0" * 64, partition="train")


def test_reuses_explicit_mask_checks_and_rejects_duplicate_items() -> None:
    with pytest.raises(ValueError, match="masked prompt"):
        _parse("train", {**_row("t", "g"), "labels": [41, smoke.EOS, 42, smoke.EOS]})
    with pytest.raises(ValueError, match="Duplicate item ID"):
        _parse("validation", _row("v", "g1"), _row("v", "g2"))


@pytest.mark.parametrize(
    ("validation_row", "message"),
    [
        (_row("t", "other"), "item IDs overlap"),
        (_row("v", "g"), "group IDs overlap"),
    ],
)
def test_disjoint_validation(validation_row: dict[str, object], message: str) -> None:
    train = _parse("train", _row("t", "g"))
    with pytest.raises(ValueError, match=message):
        rank._check_pair(train, _parse("validation", validation_row))
    with pytest.raises(ValueError, match="Expected train and validation"):
        rank._check_pair(train, train)


def test_rank_settings_change_only_rank_and_alpha() -> None:
    settings8, settings32 = (rank._adapter_settings(r) for r in (8, 32))
    assert (settings8["r"], settings8["lora_alpha"]) == (8, 16)
    assert (settings32["r"], settings32["lora_alpha"]) == (32, 64)
    assert settings8["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert settings8["use_rslora"] is False
    assert {key for key in settings8 if settings8[key] != settings32[key]} == {"r", "lora_alpha"}
    with pytest.raises(ValueError, match="Rank must be"):
        rank._adapter_settings(16)


def test_loss_weights_supervised_shifted_tokens_and_rejects_missing_or_invalid_losses() -> None:
    rows = _parse("validation", _row("v1", "g1"), _row("v2", "g2", target_tokens=3)).rows
    assert rank._loss_summary(rows, [3.0, 1.0]) == {
        "sum_nll": 9.0,
        "mean_nll": 1.8,
        "supervised_tokens": 5,
    }
    with pytest.raises(ValueError):
        rank._loss_summary(rows, [1.0])
    with pytest.raises(ValueError, match="Bad loss metrics"):
        rank._loss_summary(rows, [float("nan"), 1.0])


def test_training_refuses_existing_run_directory_before_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_runtime() -> None:
        pytest.fail("Runtime was called for an existing run directory")

    monkeypatch.setattr(smoke, "_runtime", unexpected_runtime)
    train = _parse("train", _row("t", "g"))
    validation = _parse("validation", _row("v", "other"))
    with pytest.raises(FileExistsError):
        rank._train(tmp_path, tmp_path, train, validation, rank=32)


def test_cli_validates_synthetic_manifests_and_exposes_fixed_rank_choices(tmp_path: Path) -> None:
    train = _document("train", [_row("t", "g")])
    validation = _document("validation", [_row("v", "other")])
    train_path, validation_path = tmp_path / "train.json", tmp_path / "validation.json"
    train_path.write_bytes(train)
    validation_path.write_bytes(validation)
    args = [sys.executable, "-m", "tools.sft_p1_rank"]
    report = subprocess.check_output(
        [
            *args,
            "validate",
            "--train",
            str(train_path),
            "--train-sha256",
            _sha(train),
            "--validation",
            str(validation_path),
            "--validation-sha256",
            _sha(validation),
        ],
        text=True,
    )
    result = json.loads(report)
    assert result["status"] == "manifests_valid"
    assert result["train"]["sha256"] == _sha(train)
    assert result["validation"]["supervised_tokens"] == 2
    help_text = subprocess.check_output([*args, "train", "--help"], text=True)
    assert "--rank {8,32}" in help_text and "--snapshot" in help_text
