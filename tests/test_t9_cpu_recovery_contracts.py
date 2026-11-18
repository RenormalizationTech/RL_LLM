"""Control-manifest tests with opaque dummy leaves, never tensor/model evidence."""

import copy
import json

import pytest

from tools.t9_cpu_recovery import contracts as c


def checkpoint(step=0, produced_by=None):
    files = {name: (name + " opaque fixture").encode() for name in c.CHECKPOINT_FILES}
    files["adapter.safetensors"] += str(step).encode()
    files["cursor.json"] += str(step).encode()
    value = dict(
        schema_version=2,
        kind="checkpoint",
        run_id="software-only",
        logical_step=step,
        policy_snapshot_sha256=c.sha(b"policy" + str(step).encode()),
        frozen_base_tensor_sha256=c.sha(b"dummy-base"),
        reference_tensor_sha256=c.sha(b"dummy-base"),
        files={name: c.file_ref(raw) for name, raw in files.items()},
        produced_by=produced_by,
    )
    return value, files


def test_canonical_closed_manifest_and_domain_separation():
    value, _ = checkpoint()
    validated = c.validate_manifest("checkpoint", value)
    assert validated == value and validated is not value
    raw = c.canonical(value)
    assert c.parse(raw) == value and not raw.endswith(b"\n")
    a, b = c.object_ref("checkpoint", raw), c.object_ref("rollout_core", raw)
    assert a["sha256"] == b["sha256"] and a["object_id"] != b["object_id"]
    assert c.DOMAINS["checkpoint"] == b"rl-llm/t9cpu/checkpoint/v2\0"


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": True},
        {"schema_version": 2.0},
        {"schema_version": 1},
        {"logical_step": True},
        {"logical_step": 4},
        {"run_id": "../other"},
        {"run_id": "x" * 129},
        {"extra": 1},
        {"policy_snapshot_sha256": "main"},
        {"produced_by": {}},
    ],
)
def test_closed_checkpoint_invalid_changes(change):
    value, _ = checkpoint()
    value.update(change)
    with pytest.raises(c.ContractError):
        c.validate_manifest("checkpoint", value)


@pytest.mark.parametrize(
    "raw",
    [b'{"a":1,"\\u0061":2}', b'{"a":NaN}', b'{"a":Infinity}', b'{"a":2.0}', b'{"a":1e2}', b"\xff"],
)
def test_parser_strictness(raw):
    with pytest.raises(c.ContractError):
        c.parse(raw)


def test_parser_exact_size_and_one_over():
    raw = b'"' + b"x" * (c.JSON_BYTES - 2) + b'"'
    assert len(c.parse(raw)) == c.JSON_BYTES - 2
    with pytest.raises(c.ContractError):
        c.parse(raw + b" ")


def test_ref_bounds_and_full_payload_whitelist():
    value, _ = checkpoint()
    value["files"]["base.safetensors"]["bytes"] = c.TENSOR_BYTES
    c.validate_manifest("checkpoint", value)
    value["files"]["base.safetensors"]["bytes"] += 1
    with pytest.raises(c.ContractError):
        c.validate_manifest("checkpoint", value)
    value, _ = checkpoint()
    value["files"]["base.safetensors"]["bytes"] = c.TENSOR_BYTES
    value["files"]["adapter.safetensors"]["bytes"] = c.TENSOR_BYTES
    with pytest.raises(c.ContractError, match="Bundle byte bound"):
        c.validate_manifest("checkpoint", value)
    value, _ = checkpoint()
    value["files"]["../private"] = value["files"].pop("rng.json")
    with pytest.raises(c.ContractError):
        c.validate_manifest("checkpoint", value)


def test_object_ref_has_no_arbitrary_path():
    ref = c.object_ref("checkpoint", b"{}")
    c.validate_ref(ref, object_ref=True)
    bad = copy.deepcopy(ref)
    bad["path"] = "/tmp/arbitrary"
    with pytest.raises(c.ContractError):
        c.validate_ref(bad, object_ref=True)
    with pytest.raises(c.ContractError):
        c.object_ref([], b"{}")
    assert json.loads(c.canonical(ref)) == ref


def test_validation_owns_input_before_computing_identity(monkeypatch):
    value, _ = checkpoint()
    original_canonical = c.canonical

    def mutate_caller_after_encoding(owned):
        raw = original_canonical(owned)
        value["unexpected_after_validation"] = True
        return raw

    monkeypatch.setattr(c, "canonical", mutate_caller_after_encoding)
    result = c.validate_manifest("checkpoint", value)
    assert "unexpected_after_validation" in value
    assert "unexpected_after_validation" not in result
