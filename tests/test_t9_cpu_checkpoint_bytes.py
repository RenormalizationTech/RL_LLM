"""Literal static packets and rehashed cross-leaf integrity attacks, no native imports."""

import builtins
import hashlib
import io
import json
import struct
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from tools.t9_cpu_recovery import checkpoint_bytes as parser
from tools.t9_cpu_recovery.config_bytes import FrozenConfigContext
from tools.t9_cpu_recovery.contracts import ContractError, canonical, file_ref
from tools.t9_cpu_recovery.state_bytes import FrozenStateContext


def ref(raw):
    return (
        len(raw),
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(b"rl-llm/t9cpu/checkpoint/v2\0" + raw).hexdigest(),
    )


def packet(step=0):
    review = json.loads(Path("results/reviews/t9_cpu_checkpoint_reference.json").read_bytes())
    vector = next(r for r in review["vectors"] if r["logical_step"] == step)
    root = Path(vector["root"])
    raw = (root / "checkpoint.json").read_bytes()
    leaves = {name: (root / name).read_bytes() for name in vector["file_refs"]}
    cfg = FrozenConfigContext(
        "t9cpu-config-context-v1", (("harness_source", "1" * 64),), (("dependency_lock", "2" * 64),)
    )
    state = FrozenStateContext("t9cpu-state-context-v1", step, leaves["cursor.json"], 5056, 5056)
    ctx = parser.FrozenCheckpointContext(
        "t9cpu-checkpoint-context-v1", ref(raw), "cpu-leaf-software", step, cfg, state
    )
    return raw, leaves, ctx, vector


def rebind(manifest, leaves, ctx):
    manifest["files"] = {name: file_ref(raw) for name, raw in leaves.items()}
    raw = canonical(manifest)
    return raw, replace(ctx, expected_manifest_ref=ref(raw))


@pytest.mark.parametrize("step", [0, 3])
def test_both_independent_literal_packets_are_static_only(step):
    raw, leaves, ctx, expected = packet(step)
    out = parser.validate_checkpoint_bytes(raw, leaves, ctx)
    assert out.policy_snapshot_sha256 == expected["expected_policy_sha256"]
    assert out.object_id == expected["expected_manifest_ref"]["object_id"]
    assert out.base_semantic_sha256 == expected["expected_frozen_base_semantic_sha256"]
    assert out.manifest_raw == raw and out.logical_step == step
    assert tuple(x.name for x in out.leaves) == tuple(sorted(leaves))
    assert all(x.raw == leaves[x.name] for x in out.leaves)
    assert out.runtime_compatibility_unassessed and out.graph_verification_unassessed
    assert not out.G4_proof_verified and not out.restore_authorized and not out.training_authorized
    with pytest.raises(FrozenInstanceError):
        out.object_id = "forged"


def test_manifest_identity_checked_before_control_parse(monkeypatch):
    raw, leaves, ctx, _ = packet()

    def forbidden(*args):
        raise AssertionError("Unverified manifest parsed")

    monkeypatch.setattr(parser, "parse", forbidden)
    with pytest.raises(ContractError):
        parser.validate_checkpoint_bytes(raw + b" ", leaves, ctx)
    with pytest.raises(ContractError):
        parser.validate_checkpoint_bytes(
            raw,
            leaves,
            replace(ctx, expected_manifest_ref=(len(raw), ctx.expected_manifest_ref[1], "f" * 64)),
        )


def test_last_bad_leaf_precedes_every_leaf_validator(monkeypatch):
    raw, leaves, ctx, _ = packet()
    leaves["scheduler.json"] += b" "

    def forbidden(*args):
        raise AssertionError("Partial packet interpreted")

    for name in ("validate_config_bytes", "validate_safetensors_bytes", "validate_state_bytes"):
        monkeypatch.setattr(parser, name, forbidden)
    with pytest.raises(ContractError):
        parser.validate_checkpoint_bytes(raw, leaves, ctx)


@pytest.mark.parametrize(
    "field", ["frozen_base_tensor_sha256", "reference_tensor_sha256", "policy_snapshot_sha256"]
)
def test_rehashed_lying_identity_headers_rejected(field):
    raw, leaves, ctx, _ = packet()
    manifest = json.loads(raw)
    manifest[field] = "f" * 64
    changed, updated = rebind(manifest, leaves, ctx)
    with pytest.raises(ContractError):
        parser.validate_checkpoint_bytes(changed, leaves, updated)


def mutate_tensor(raw, name, value):
    length = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + length])
    offset = header[name]["data_offsets"][0]
    position = 8 + length + offset
    return raw[:position] + struct.pack("<f", value) + raw[position + 4 :]


def semantic_tensor_sha(raw):
    length = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8 : 8 + length])
    payload = raw[8 + length :]
    body = []
    for name in sorted(header):
        entry = header[name]
        start, stop = entry["data_offsets"]
        body.append(
            dict(
                name=name,
                dtype=entry["dtype"],
                shape=entry["shape"],
                data_sha256=hashlib.sha256(payload[start:stop]).hexdigest(),
            )
        )
    return hashlib.sha256(b"t9cpu-tensor-semantic-v1\0" + canonical(body)).hexdigest()


def test_arbitrary_finite_adapter_is_only_static_evidence_not_trajectory_authority():
    raw, leaves, ctx, expected = packet()
    name = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"
    leaves["adapter.safetensors"] = mutate_tensor(leaves["adapter.safetensors"], name, 32.0)
    adapter_sha = semantic_tensor_sha(leaves["adapter.safetensors"])
    body = dict(
        config_sha256=file_ref(leaves["config.json"])["sha256"],
        base_tensor_sha256=expected["expected_frozen_base_semantic_sha256"],
        adapter_tensor_sha256=adapter_sha,
    )
    manifest = json.loads(raw)
    manifest["policy_snapshot_sha256"] = hashlib.sha256(
        b"t9cpu-policy-state-v1\0" + canonical(body)
    ).hexdigest()
    changed, updated = rebind(manifest, leaves, ctx)
    out = parser.validate_checkpoint_bytes(changed, leaves, updated)
    assert out.adapter_semantic_sha256 == adapter_sha and out.graph_verification_unassessed
    assert not out.restore_authorized and not out.training_authorized
    with pytest.raises(ContractError):
        parser.validate_checkpoint_bytes(changed, leaves, ctx)


def test_rng_structural_validation_does_not_claim_native_restoration():
    raw, leaves, ctx, _ = packet()
    value = json.loads(leaves["rng.json"])
    value["torch_cpu"]["state_u8"] = [0] * 5056
    leaves["rng.json"] = canonical(value)
    changed, updated = rebind(json.loads(raw), leaves, ctx)
    out = parser.validate_checkpoint_bytes(changed, leaves, updated)
    assert out.runtime_compatibility_unassessed and not out.restore_authorized


def test_changed_base_rejected_even_after_all_merkle_refs_rebound():
    raw, leaves, ctx, _ = packet()
    leaves["base.safetensors"] = mutate_tensor(
        leaves["base.safetensors"], "model.norm.weight", 1.25
    )
    changed, updated = rebind(json.loads(raw), leaves, ctx)
    with pytest.raises(ContractError):
        parser.validate_checkpoint_bytes(changed, leaves, updated)


@pytest.mark.parametrize("kind", ["optimizer_json", "optimizer_tensor", "cursor", "scheduler"])
def test_step_lr_cursor_cross_leaf_mismatches(kind):
    raw, leaves, ctx, _ = packet(3)
    if kind == "optimizer_tensor":
        blob = leaves["optimizer.safetensors"]
        length = int.from_bytes(blob[:8], "little")
        name = next(n for n in json.loads(blob[8 : 8 + length]) if n.startswith("step::"))
        leaves["optimizer.safetensors"] = mutate_tensor(blob, name, 2.0)
    else:
        filename = {
            "optimizer_json": "optimizer.json",
            "cursor": "cursor.json",
            "scheduler": "scheduler.json",
        }[kind]
        value = json.loads(leaves[filename])
        if kind == "optimizer_json":
            value["step_count"] = 2
        elif kind == "cursor":
            value["data_cursor"] = 1
        else:
            value["_last_lr_hex"] = [(0.003).hex()]
        leaves[filename] = canonical(value)
    changed, updated = rebind(json.loads(raw), leaves, ctx)
    with pytest.raises(ContractError):
        parser.validate_checkpoint_bytes(changed, leaves, updated)


@pytest.mark.parametrize("change", ["missing", "extra", "mutable", "oversize", "aggregate"])
def test_mapping_and_byte_bounds_before_context_consumption(change, monkeypatch):
    raw, leaves, ctx, _ = packet()
    if change == "missing":
        del leaves["rng.json"]
    elif change == "extra":
        leaves["extra"] = b"{}"
    elif change == "mutable":
        leaves["rng.json"] = bytearray(leaves["rng.json"])
    elif change == "oversize":
        leaves["rng.json"] = b"x" * (parser.JSON_BYTES + 1)
    else:
        blob = b"x" * parser.TENSOR_BYTES
        for name in leaves:
            if name.endswith(".safetensors"):
                leaves[name] = blob

    def forbidden(*args):
        raise AssertionError("Invalid mapping reached context decoder")

    monkeypatch.setattr(parser, "_own_context", forbidden)
    with pytest.raises(ContractError):
        parser.validate_checkpoint_bytes(raw, leaves, ctx)


@pytest.mark.parametrize("change", ["noncanonical", "extra", "run", "step", "producer"])
def test_rehashed_control_schema_and_context_binding(change):
    raw, leaves, ctx, _ = packet()
    manifest = json.loads(raw)
    if change == "extra":
        manifest["extra"] = 1
    elif change == "run":
        manifest["run_id"] = "foreign"
    elif change == "step":
        manifest["logical_step"] = True
    elif change == "producer":
        manifest["produced_by"] = dict(extra=1)
    changed = (
        json.dumps(manifest, indent=2).encode() if change == "noncanonical" else canonical(manifest)
    )
    updated = replace(ctx, expected_manifest_ref=ref(changed))
    with pytest.raises(ContractError):
        parser.validate_checkpoint_bytes(changed, leaves, updated)


def test_owned_context_mapping_and_no_io(monkeypatch):
    raw, leaves, ctx, expected = packet(3)
    original = parser.validate_config_bytes

    def mutate(blob, expected_ref, owned_config):
        leaves["base.safetensors"] = b"modified caller mapping"
        object.__setattr__(ctx, "run_id", "foreign")
        object.__setattr__(ctx.state_context, "expected_cursor", b"{}")
        object.__setattr__(ctx.config_context, "source_pins", (("foreign", "f" * 64),))
        return original(blob, expected_ref, owned_config)

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected file I/O")

    monkeypatch.setattr(parser, "validate_config_bytes", mutate)
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    out = parser.validate_checkpoint_bytes(raw, leaves, ctx)
    assert (
        out.run_id == "cpu-leaf-software"
        and out.policy_snapshot_sha256 == expected["expected_policy_sha256"]
    )
    assert (
        next(x for x in out.leaves if x.name == "base.safetensors").raw
        != leaves["base.safetensors"]
    )


def test_forged_nested_context_and_known_rng_lengths_rejected():
    raw, leaves, ctx, _ = packet()
    object.__setattr__(ctx.state_context, "torch_rng_bytes", 4)
    with pytest.raises(ContractError):
        parser.validate_checkpoint_bytes(raw, leaves, ctx)
