"""Stable-only complete packets from existing C0 bytes; not GRPO trajectory evidence."""

import dataclasses
import hashlib
import json
import subprocess
import sys
from unittest.mock import patch

import pytest

from tests.test_t9_cpu_state_bytes_2048 import (
    C0,
    MANIFEST,
    REFERENCE,
    ROOT,
    context_from,
    fixture_context,
    profile_from,
)
from tools.t9_cpu_recovery import checkpoint_bytes_2048 as checkpoint
from tools.t9_cpu_recovery.checkpoint_bytes_2048 import (
    PRISTINE_BASE,
    FrozenCheckpoint2048,
    owned_checkpoint,
    validate_checkpoint_bytes2048,
)
from tools.t9_cpu_recovery.contracts import ContractError, canonical, file_ref, object_ref
from tools.t9_cpu_recovery.state_bytes_2048 import owned_state

C0_REPORT = json.loads((C0 / "report.json").read_bytes())
B1_REFERENCE = json.loads(
    (ROOT / "results/reviews/t9_cpu_b1_independent_profile_reference_v1.json").read_bytes()
)
STABLE_CASES = [case for case in MANIFEST["cases"] if case["phase"] == "stable"]


def bundle(mode="sampled", K=1, step=0):
    state = fixture_context(mode=mode, K=K, step=step)
    profile = state.profile_context
    independent_config = next(
        p["dummy-config"]
        for p in B1_REFERENCE["expected_profiles"]
        if p["mode"] == mode and p["K"] == K
    )
    config = (ROOT / independent_config["path"]).read_bytes()
    assert file_ref(config) == {k: independent_config[k] for k in ("bytes", "sha256")}
    leaves = dict(
        **{
            "config.json": config,
            "base.safetensors": (C0 / "probe-base.safetensors").read_bytes(),
            "adapter.safetensors": (C0 / f"probe-adapter-step{step}.safetensors").read_bytes(),
            "optimizer.safetensors": (C0 / f"probe-optimizer-step{step}.safetensors").read_bytes(),
            "optimizer.json": (C0 / f"probe-optimizer-step{step}.json").read_bytes(),
            "scheduler.json": (C0 / f"probe-scheduler-step{step}.json").read_bytes(),
            "rng.json": (REFERENCE / "rng-v3.canonical.json").read_bytes(),
            "cursor.json": state.expected_cursor,
        }
    )
    for name, original_name in (
        ("base.safetensors", "probe-base.safetensors"),
        ("adapter.safetensors", f"probe-adapter-step{step}.safetensors"),
        ("optimizer.safetensors", f"probe-optimizer-step{step}.safetensors"),
    ):
        expected = next(t["ref"] for t in C0_REPORT["tensor_files"] if t["file"] == original_name)
        assert file_ref(leaves[name]) == expected
    adapter_semantic = next(
        t["semantic_sha256"]
        for t in C0_REPORT["tensor_files"]
        if t["file"] == f"probe-adapter-step{step}.safetensors"
    )
    policy = hashlib.sha256(
        b"t9cpu-policy-state-v1\0"
        + canonical(
            dict(
                config_sha256=independent_config["sha256"],
                base_tensor_sha256=PRISTINE_BASE,
                adapter_tensor_sha256=adapter_semantic,
            )
        )
    ).hexdigest()
    earlier = dict(bytes=1, sha256="1" * 64, object_id="2" * 64)
    manifest = dict(
        schema_version=2,
        kind="checkpoint",
        run_id="pure-software2048",
        logical_step=step,
        policy_snapshot_sha256=policy,
        frozen_base_tensor_sha256=PRISTINE_BASE,
        reference_tensor_sha256=PRISTINE_BASE,
        files={name: file_ref(raw) for name, raw in leaves.items()},
        produced_by=None
        if step == 0
        else dict(
            prepared_update=earlier,
            step_intent=dict(bytes=1, sha256="3" * 64, object_id="4" * 64),
            reward_vector_sha256="5" * 64,
        ),
    )
    raw = canonical(manifest)
    reference = dict(
        bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
        object_id=hashlib.sha256(b"rl-llm/t9cpu/checkpoint/v2\0" + raw).hexdigest(),
    )
    assert object_ref("checkpoint", raw) == reference
    context = FrozenCheckpoint2048(
        "t9cpu-checkpoint-context2048-v1",
        (reference["bytes"], reference["sha256"], reference["object_id"]),
        "pure-software2048",
        step,
        profile,
        state,
    )
    return raw, leaves, context


def repin(manifest, context):
    raw = canonical(manifest)
    reference = object_ref("checkpoint", raw)
    return raw, dataclasses.replace(
        context,
        expected_manifest_ref=(reference["bytes"], reference["sha256"], reference["object_id"]),
    )


@pytest.mark.parametrize("case", STABLE_CASES, ids=lambda c: c["case_id"])
def test_all16_stable_packets_exact_claims_and_false_authority(case):
    raw, leaves, ctx = bundle(case["mode"], case["K"], case["logical_step"])
    originals = dict(leaves)
    result = validate_checkpoint_bytes2048(raw, leaves, ctx)
    assert result.protocol == "t9cpu-validated-static-checkpoint2048-v1"
    assert result.logical_step == ctx.logical_step
    assert result.manifest_raw == raw
    assert result.state_context_sha256 == case["context_sha256"]
    assert result.base_semantic_sha256 == PRISTINE_BASE
    assert result.runtime_compatibility_unassessed is result.graph_verification_unassessed is True
    assert (
        result.restore_authorized is result.training_authorized is result.G4_proof_verified is False
    )
    assert leaves == originals
    leaves["cursor.json"] = b"changed caller mapping"
    assert (
        next(leaf.raw for leaf in result.leaves if leaf.name == "cursor.json")
        == originals["cursor.json"]
    )
    owned = owned_checkpoint(ctx)
    assert owned is not ctx and owned.config_context is not ctx.config_context
    assert owned.state_context is not ctx.state_context


@pytest.mark.parametrize("case", MANIFEST["cases"], ids=lambda c: c["case_id"])
def test_checkpoint_context_stable_only_all28_phase_goldens(case):
    _, _, valid = bundle()
    state = context_from(json.loads((REFERENCE / case["context"]["path"]).read_bytes()))
    if case["stable_checkpoint_context_admitted"]:
        value = dataclasses.replace(
            valid,
            logical_step=case["logical_step"],
            config_context=state.profile_context,
            state_context=state,
        )
        assert value.state_context.phase == "stable"
    else:
        with pytest.raises(ContractError):
            dataclasses.replace(
                valid,
                logical_step=case["logical_step"],
                config_context=state.profile_context,
                state_context=state,
            )


def test_independent_foreign_full_context_rejects_same_normative_profile():
    negative = next(n for n in MANIFEST["negatives"] if n["target"] == "checkpoint_context_binding")
    projection = json.loads((REFERENCE / negative["body"]["path"]).read_bytes())
    state = context_from(projection["state_context"])
    assert owned_state(state).profile_context.mode == "sampled"
    _, _, ctx = bundle()
    profile = profile_from(projection["config_profile_context"])
    assert state.profile_context.mode == profile.mode and state.profile_context.K == profile.K
    with pytest.raises(ContractError, match="full profile context mismatch"):
        dataclasses.replace(ctx, config_context=profile, state_context=state)
    for field in ("source_pins", "runtime_pins"):
        changed = dataclasses.replace(ctx.config_context, **{field: (("changed.py", "9" * 64),)})
        with pytest.raises(ContractError):
            dataclasses.replace(ctx, config_context=changed)


@pytest.mark.parametrize(
    "name",
    [
        "config.json",
        "base.safetensors",
        "adapter.safetensors",
        "optimizer.safetensors",
        "optimizer.json",
        "scheduler.json",
        "rng.json",
        "cursor.json",
    ],
)
def test_all_actual8_hashes_before_any_actual_leaf_decoder(name):
    raw, leaves, ctx = bundle()
    # Make a first leaf syntactically invalid BUT correctly hash-bound, then
    # corrupt a distinct actual raw leaf. No actual decoder may run at all.
    manifest = json.loads(raw)
    leaves["config.json"] = b"not configuration JSON"
    manifest["files"]["config.json"] = file_ref(leaves["config.json"])
    raw, ctx = repin(manifest, ctx)
    leaves[name] += b"changed"
    with (
        patch.object(checkpoint, "validate_config_bytes2048", side_effect=AssertionError),
        patch.object(checkpoint, "validate_safetensors_bytes", side_effect=AssertionError),
        patch.object(checkpoint, "validate_state_bytes2048", side_effect=AssertionError),
    ):
        with pytest.raises(ContractError, match="leaf identity"):
            validate_checkpoint_bytes2048(raw, leaves, ctx)


@pytest.mark.parametrize(
    "attack",
    [
        "config_claims",
        "policy",
        "base_ref",
        "reference",
        "run",
        "step",
        "cursor",
        "old_rng",
        "old_cursor",
        "half_scheduler",
        "half_optimizer",
    ],
)
def test_repinned_semantic_crossbindings_reject(attack):
    raw, leaves, ctx = bundle(step=1)
    manifest = json.loads(raw)
    if attack == "config_claims":
        value = json.loads(leaves["config.json"])
        value["source_sha256"] = {"source.py": "f" * 64}
        leaves["config.json"] = canonical(value)
    elif attack == "policy":
        manifest["policy_snapshot_sha256"] = "f" * 64
    elif attack == "base_ref":
        manifest["frozen_base_tensor_sha256"] = "f" * 64
    elif attack == "reference":
        manifest["reference_tensor_sha256"] = "f" * 64
    elif attack == "run":
        manifest["run_id"] = "foreign"
    elif attack == "step":
        manifest["logical_step"] = 2
    elif attack == "cursor":
        value = json.loads(leaves["cursor.json"])
        value["num_input_tokens_seen"] += 1
        leaves["cursor.json"] = canonical(value)
    elif attack == "old_rng":
        leaves["rng.json"] = (C0 / "probe-rng-step1.json").read_bytes()
    elif attack == "old_cursor":
        leaves["cursor.json"] = (C0 / "probe-cursor-step1.json").read_bytes()
    elif attack == "half_scheduler":
        leaves["scheduler.json"] = (C0 / "probe-scheduler-step0.json").read_bytes()
    else:
        leaves["optimizer.json"] = (C0 / "probe-optimizer-step0.json").read_bytes()
    manifest["files"] = {name: file_ref(value) for name, value in leaves.items()}
    raw, ctx = repin(manifest, ctx)
    with pytest.raises(ContractError):
        validate_checkpoint_bytes2048(raw, leaves, ctx)


@pytest.mark.parametrize(
    "field,value",
    [
        ("logical_step", True),
        ("logical_step", 1.0),
        ("protocol", "t9cpu-checkpoint-context-v1"),
        ("expected_manifest_ref", [1, "1" * 64, "2" * 64]),
        ("run_id", True),
    ],
)
def test_tampered_context_never_coerced(field, value):
    raw, leaves, ctx = bundle()
    object.__setattr__(ctx, field, value)
    with pytest.raises(ContractError):
        validate_checkpoint_bytes2048(raw, leaves, ctx)


@pytest.mark.parametrize(
    "attack", ["missing", "extra", "bytearray", "manifest_hash", "duplicate", "noncanonical"]
)
def test_closed_byte_input_snapshot_and_manifest_identity(attack):
    raw, leaves, ctx = bundle()
    if attack == "missing":
        del leaves["rng.json"]
    elif attack == "extra":
        leaves["extra.json"] = b"{}"
    elif attack == "bytearray":
        leaves["rng.json"] = bytearray(leaves["rng.json"])
    elif attack == "manifest_hash":
        raw += b" "
    elif attack == "duplicate":
        raw = b'{"kind":"checkpoint",' + raw[1:]
        ref = object_ref("checkpoint", raw)
        ctx = dataclasses.replace(
            ctx, expected_manifest_ref=(ref["bytes"], ref["sha256"], ref["object_id"])
        )
    else:
        raw += b"\n"
        ref = object_ref("checkpoint", raw)
        ctx = dataclasses.replace(
            ctx, expected_manifest_ref=(ref["bytes"], ref["sha256"], ref["object_id"])
        )
    with pytest.raises(ContractError):
        validate_checkpoint_bytes2048(raw, leaves, ctx)


def test_pure_imports_and_read_free_validation():
    script = r"""
import importlib.abc,sys
class Trap(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in {'torch','numpy','transformers','trl','peft','cmt_rl','cmt_verifier'}:
   raise RuntimeError('forbidden_import:'+name)
sys.meta_path.insert(0,Trap());sys.path.insert(0,sys.argv[1])
from tools.t9_cpu_recovery import state_bytes_2048,checkpoint_bytes_2048
assert not any(n in sys.modules for n in ('torch','numpy','cmt_rl','cmt_verifier'))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(ROOT)], capture_output=True, timeout=10
    )
    assert result.returncode == 0, result.stderr.decode()
    raw, leaves, ctx = bundle()
    with patch("builtins.open", side_effect=AssertionError("unexpected IO")):
        assert validate_checkpoint_bytes2048(raw, leaves, ctx).restore_authorized is False
