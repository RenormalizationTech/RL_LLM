"""Synthetic checks of the 14B smoke's offline input and artifact boundaries."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools import sft_14b_smoke as smoke


def _row(**overrides: object) -> dict[str, object]:
    return {
        "item_id": "item-1",
        "group_id": "group-1",
        "input_ids": [43, smoke.EOS, 45, 46, smoke.EOS],
        "labels": [smoke.IGNORE, smoke.IGNORE, smoke.IGNORE, 46, smoke.EOS],
        **overrides,
    }


def _manifest(**overrides: object) -> dict[str, object]:
    return {
        "schema_version": 1,
        "partition": "train",
        "tokenizer_revision": smoke.REVISION,
        "examples": [_row()],
        **overrides,
    }


def _digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _parse(value: dict[str, object]) -> tuple[smoke.Example, ...]:
    raw = json.dumps(value).encode()
    return smoke.parse_manifest(raw, _digest(raw))


def test_manifest_preserves_reviewed_order_and_explicit_mask() -> None:
    result = _parse(_manifest(examples=[_row(item_id="item-2"), _row()]))
    assert [row.item_id for row in result] == ["item-2", "item-1"]
    assert result[0].input_ids == (43, smoke.EOS, 45, 46, smoke.EOS)
    assert result[0].labels == (smoke.IGNORE, smoke.IGNORE, smoke.IGNORE, 46, smoke.EOS)
    assert result[0].prompt_tokens == 3
    assert smoke._summary(result) == {
        "examples": 2,
        "groups": 1,
        "input_tokens": 10,
        "supervised_tokens": 4,
        "max_sequence_tokens": 5,
    }


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"schema_version": True}, "schema_version"),
        ({"partition": "validation"}, "partition"),
        ({"partition": "test"}, "partition"),
        ({"tokenizer_revision": "main"}, "Tokenizer revision"),
        ({"source_content": "unexpected"}, "pretokenized manifest"),
        ({"examples": []}, "1 to 16"),
        ({"examples": [_row()] * (smoke.MAX_EXAMPLES + 1)}, "1 to 16"),
        ({"examples": [_row(), _row(group_id="different")]}, "Duplicate item ID"),
    ],
)
def test_rejects_unreviewable_manifest(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _parse(_manifest(**overrides))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"question": "unexpected"}, "only item_id"),
        ({"item_id": ""}, "item_id"),
        ({"group_id": 4}, "group_id"),
        ({"labels": [-100, 46, smoke.EOS]}, "aligned"),
        ({"labels": [-100, -100, -100, True, smoke.EOS]}, "integers"),
        ({"labels": [43, smoke.EOS, 45, 46, smoke.EOS]}, "masked prompt"),
        ({"labels": [-100, -100, 45, -100, smoke.EOS]}, "supervised suffix"),
        ({"labels": [-100, -100, -100, 47, smoke.EOS]}, "supervised suffix"),
        ({"labels": [-100, -100, -100, -100, smoke.EOS]}, "supervised suffix"),
        ({"input_ids": [True, smoke.EOS, 45, 46, smoke.EOS]}, "Invalid token ID"),
        ({"input_ids": [smoke.VOCAB_SIZE, smoke.EOS, 45, 46, smoke.EOS]}, "Invalid token ID"),
        ({"input_ids": [smoke.PAD, smoke.EOS, 45, 46, smoke.EOS]}, "padding"),
        (
            {"input_ids": [43, 44, 45, 46, 47], "labels": [-100, -100, -100, 46, 47]},
            "EOS",
        ),
        (
            {
                "input_ids": [43, 44, smoke.EOS, 46, smoke.EOS],
                "labels": [-100, -100, smoke.EOS, 46, smoke.EOS],
            },
            "one EOS",
        ),
    ],
)
def test_rejects_bad_pretokenized_examples(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _parse(_manifest(examples=[_row(**overrides)]))


def test_enforces_sequence_limit_without_truncation() -> None:
    longest = smoke.MAX_TOKENS
    ids = [43] * (longest - 2) + [46, smoke.EOS]
    labels = [smoke.IGNORE] * (longest - 2) + [46, smoke.EOS]
    row = _row(input_ids=ids, labels=labels)
    assert len(_parse(_manifest(examples=[row]))[0].input_ids) == longest
    row = _row(input_ids=[43, *ids], labels=[smoke.IGNORE, *labels])
    with pytest.raises(ValueError, match="4096"):
        _parse(_manifest(examples=[row]))


def test_manifest_digest_byte_cap_and_duplicate_keys() -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        smoke.parse_manifest(b"{}", "0" * 64)
    with pytest.raises(ValueError, match="byte limit"):
        smoke.parse_manifest(b" " * (smoke.MAX_MANIFEST_BYTES + 1), "0" * 64)
    raw = b'{"partition":"test","partition":"train"}'
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        smoke.parse_manifest(raw, _digest(raw))


def test_snapshot_requires_pinned_cache_path(tmp_path: Path) -> None:
    root = tmp_path / "models--Qwen--Qwen3-14B" / "snapshots"
    pinned = root / smoke.REVISION
    pinned.mkdir(parents=True)
    wrong = root / "another-revision"
    wrong.mkdir()
    assert smoke._snapshot(pinned) == pinned
    with pytest.raises(ValueError, match="pinned revision"):
        smoke._snapshot(wrong)


def test_reload_receipt_binds_artifacts_and_fixed_tolerance(tmp_path: Path) -> None:
    artifacts = {}
    for name in smoke.ARTIFACTS:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        raw = name.encode()
        path.write_bytes(raw)
        artifacts[name] = _digest(raw)
    receipt = {
        "profile": smoke.PROFILE,
        "model_revision": smoke.REVISION,
        "probe_input_ids": list(smoke.PROBE_IDS),
        "probe_atol": smoke.PROBE_ATOL,
        "probe_rtol": smoke.PROBE_RTOL,
        "artifacts": artifacts,
    }
    report = tmp_path / "report.json"
    report.write_text(json.dumps(receipt))
    assert smoke._reload_report(tmp_path) == receipt
    report.write_text(json.dumps({**receipt, "probe_atol": 1}))
    with pytest.raises(ValueError, match="probe profile"):
        smoke._reload_report(tmp_path)
    report.write_text(json.dumps(receipt))
    (tmp_path / "probe.safetensors").write_bytes(b"modified")
    with pytest.raises(ValueError, match="artifact SHA-256"):
        smoke._reload_report(tmp_path)


def test_cli_help_and_validation_without_training(tmp_path: Path) -> None:
    args = [sys.executable, "-m", "tools.sft_14b_smoke"]
    for command in ("train", "reload"):
        help_text = subprocess.check_output([*args, command, "--help"], text=True)
        assert "--snapshot" in help_text and "--run-dir" in help_text
    raw = json.dumps(_manifest()).encode()
    path = tmp_path / "manifest.json"
    path.write_bytes(raw)
    result = subprocess.check_output(
        [*args, "validate", "--manifest", str(path), "--manifest-sha256", _digest(raw)], text=True
    )
    assert json.loads(result)["status"] == "manifest_valid"
