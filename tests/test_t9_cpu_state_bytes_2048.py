"""Independent phase/context/RNG syntax references; no native state restoration."""

import dataclasses
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.t9_cpu_recovery.contracts import ContractError, canonical, file_ref
from tools.t9_cpu_recovery.profile_2048 import FrozenProfile2048, profile_context_sha256
from tools.t9_cpu_recovery.state_bytes import FrozenStateContext
from tools.t9_cpu_recovery.state_bytes_2048 import (
    MECHANICS_REUSE_PINS,
    FrozenState2048,
    owned_state,
    profile_context_record,
    state_context_record,
    state_context_sha256,
    validate_state_bytes2048,
)

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "artifacts/t9-cpu-recovery/b2-independent-state-reference-v1"
MANIFEST = json.loads((REFERENCE / "manifest.json").read_bytes())
C0 = ROOT / "artifacts/t9-cpu-recovery/native-layouts-v1"


def profile_from(value):
    return FrozenProfile2048(
        value["protocol"],
        value["mode"],
        value["K"],
        tuple(sorted(value["source_sha256"].items())),
        tuple(sorted(value["runtime_sha256"].items())),
    )


def context_from(value):
    fields = dict(value)
    fields["profile_context"] = profile_from(fields["profile_context"])
    fields["expected_cursor"] = canonical(fields["expected_cursor"])
    return FrozenState2048(**fields)


def fixture_context(mode="sampled", K=1, phase="stable", step=0):
    return context_from(
        json.loads((REFERENCE / f"{mode}-K{K}-{phase}-s{step}.context.json").read_bytes())
    )


@pytest.mark.parametrize("case", MANIFEST["cases"], ids=lambda c: c["case_id"])
def test_all_independent_28_phase_contexts_and_state_bytes(case):
    raw_context = (REFERENCE / case["context"]["path"]).read_bytes()
    assert file_ref(raw_context) == {k: case["context"][k] for k in ("bytes", "sha256")}
    projection = json.loads(raw_context)
    ctx = context_from(projection)
    assert state_context_record(ctx) == projection
    assert state_context_sha256(ctx) == case["context_sha256"]
    assert profile_context_sha256(ctx.profile_context) == case["profile_context_sha256"]
    assert profile_context_record(ctx.profile_context) == projection["profile_context"]
    for kind, raw in (
        ("cursor", (REFERENCE / case["expected_cursor"]["path"]).read_bytes()),
        ("rng", (REFERENCE / case["rng"]["path"]).read_bytes()),
        ("optimizer", (C0 / f"probe-optimizer-step{case['logical_step']}.json").read_bytes()),
        ("scheduler", (C0 / f"probe-scheduler-step{case['logical_step']}.json").read_bytes()),
    ):
        if kind in ("rng", "cursor"):
            expected_ref = case["rng" if kind == "rng" else "expected_cursor"]
            assert file_ref(raw) == {key: expected_ref[key] for key in ("bytes", "sha256")}
        else:
            native_report = json.loads((C0 / "report.json").read_bytes())
            assert (
                file_ref(raw)
                == native_report["state_files"][f"probe-{kind}-step{case['logical_step']}.json"]
            )
        result = validate_state_bytes2048(raw, file_ref(raw), kind, ctx)
        assert result.context_sha256 == case["context_sha256"]
        assert result.logical_step == case["logical_step"] and result.phase == case["phase"]
        assert result.canonical_bytes == result.raw == raw
        assert result.rng_length_constraints_checked is (kind == "rng")
        assert (
            result.runtime_compatibility_unassessed is result.graph_verification_unassessed is True
        )
        assert (
            result.restore_authorized
            is result.training_authorized
            is result.G4_proof_verified
            is False
        )
    owned = owned_state(ctx)
    assert owned is not ctx and owned.profile_context is not ctx.profile_context
    assert owned.expected_cursor is ctx.expected_cursor


@pytest.mark.parametrize("negative", MANIFEST["negatives"][:-1], ids=lambda n: n["case_id"])
def test_independent_negative_state_schema(negative):
    raw = (REFERENCE / negative["body"]["path"]).read_bytes()
    assert file_ref(raw) == {k: negative["body"][k] for k in ("bytes", "sha256")}
    if negative["target"] == "state_context":
        with pytest.raises((ContractError, TypeError)):
            context_from(json.loads(raw))
    else:
        with pytest.raises(ContractError):
            validate_state_bytes2048(raw, file_ref(raw), "rng", fixture_context())


@pytest.mark.parametrize(
    "field,value",
    [
        ("phase", None),
        ("phase", "unknown"),
        ("phase", True),
        ("logical_step", True),
        ("logical_step", 1.0),
        ("logical_step", 4),
        ("protocol", "t9cpu-state-context-v1"),
        ("expected_cursor", b"{}"),
    ],
)
def test_context_revalidation_every_consumption(field, value):
    ctx = fixture_context()
    object.__setattr__(ctx, field, value)
    raw = (REFERENCE / "rng-v3.canonical.json").read_bytes()
    with pytest.raises(ContractError):
        validate_state_bytes2048(raw, file_ref(raw), "rng", ctx)


@pytest.mark.parametrize(
    "counter",
    [
        "next_update_index",
        "selection_cursor",
        "rollout_calls",
        "scripted_provider_calls",
        "trainer_global_step",
        "trainer_private_step",
        "num_input_tokens_seen",
        "scheduler_steps",
        "optimizer_steps",
    ],
)
@pytest.mark.parametrize("value", [True, 1.0, None, -1, 100001])
def test_no_counter_type_coercion_even_in_external_expected_cursor(counter, value):
    ctx = fixture_context()
    cursor = json.loads(ctx.expected_cursor)
    cursor[counter] = value
    with pytest.raises(ContractError):
        dataclasses.replace(ctx, expected_cursor=canonical(cursor))


def test_external_committed_token_total_is_not_invented_formula_or_provenance():
    ctx = fixture_context(step=1)
    value = json.loads(ctx.expected_cursor)
    value["num_input_tokens_seen"] = 123
    altered = dataclasses.replace(ctx, expected_cursor=canonical(value))
    result = validate_state_bytes2048(
        altered.expected_cursor, file_ref(altered.expected_cursor), "cursor", altered
    )
    assert result.graph_verification_unassessed and not result.restore_authorized
    assert state_context_sha256(ctx) != state_context_sha256(altered)
    with pytest.raises(ContractError):
        validate_state_bytes2048(
            altered.expected_cursor, file_ref(altered.expected_cursor), "cursor", ctx
        )
    for step, phase in ((3, "stable"), (2, "rollout_reserved")):
        assert fixture_context(step=step, phase=phase).logical_step == step
    with pytest.raises(ContractError):
        dataclasses.replace(fixture_context(step=3), phase="rollout_reserved")
    for K in (1, 2):
        ctx = fixture_context(mode="scripted", K=K, phase="rollout_reserved", step=1)
        assert json.loads(ctx.expected_cursor)["scripted_provider_calls"] == 2
        assert json.loads(ctx.expected_cursor)["selection_cursor"] == 1


@pytest.mark.parametrize(
    "attack",
    [
        "legacy",
        "python_bool",
        "python_length",
        "python_cursor",
        "numpy_bool",
        "numpy_length",
        "numpy_position",
        "hex_nonfinite",
        "hex_noncanonical",
        "torch_length",
        "torch_byte_bool",
        "torch_device",
        "shuffle_bool",
        "generator_present",
        "seed_consumed",
        "explicit_stream",
        "duplicate",
        "escaped_duplicate",
        "noncanonical",
    ],
)
def test_rng_schema_and_boundaries(attack):
    raw = (REFERENCE / "rng-v3.canonical.json").read_bytes()
    value = json.loads(raw)
    if attack == "legacy":
        value["schema_version"] = 2
    elif attack == "python_bool":
        value["python"]["version"] = True
    elif attack == "python_length":
        value["python"]["mt_state"].pop()
    elif attack == "python_cursor":
        value["python"]["mt_state"][-1] = 625
    elif attack == "numpy_bool":
        value["numpy"]["has_gauss"] = False
    elif attack == "numpy_length":
        value["numpy"]["keys"].append(0)
    elif attack == "numpy_position":
        value["numpy"]["position"] = 625
    elif attack == "hex_nonfinite":
        value["numpy"]["cached_gauss_hex"] = "inf"
    elif attack == "hex_noncanonical":
        value["numpy"]["cached_gauss_hex"] = "0x0p+0"
    elif attack == "torch_length":
        value["torch_cpu"]["state_u8"].pop()
    elif attack == "torch_byte_bool":
        value["torch_cpu"]["state_u8"][0] = False
    elif attack == "torch_device":
        value["torch_cpu"]["device"] = "cuda"
    elif attack == "shuffle_bool":
        value["selection"]["shuffle"] = 0
    elif attack == "generator_present":
        value["selection"]["generator_state"] = value["torch_cpu"]
    elif attack == "seed_consumed":
        value["selection"]["seed_consumed"] = 0
    elif attack == "explicit_stream":
        value["explicit_generators"] = [{}]
    raw = canonical(value)
    if attack == "duplicate":
        raw = b'{"kind":"t9cpu_rng_v3",' + raw[1:]
    elif attack == "escaped_duplicate":
        raw = b'{"k\\u0069nd":"t9cpu_rng_v3",' + raw[1:]
    elif attack == "noncanonical":
        raw += b"\n"
    with pytest.raises(ContractError):
        validate_state_bytes2048(raw, file_ref(raw), "rng", fixture_context())


def test_raw_identity_before_decoder_and_old_context_rejected():
    ctx = fixture_context()
    raw = (REFERENCE / "rng-v3.canonical.json").read_bytes()
    with patch("tools.t9_cpu_recovery.state_bytes_2048._decode", side_effect=AssertionError):
        with pytest.raises(ContractError):
            validate_state_bytes2048(raw + b" ", file_ref(raw), "rng", ctx)
        with pytest.raises(ContractError):
            validate_state_bytes2048(
                b"x" * 1048577, dict(bytes=1048577, sha256="1" * 64), "rng", ctx
            )
    legacy_cursor = (C0 / "probe-cursor-step0.json").read_bytes()
    old = FrozenStateContext("t9cpu-state-context-v1", 0, legacy_cursor, 5056, 5056)
    with pytest.raises(ContractError):
        validate_state_bytes2048(raw, file_ref(raw), "rng", old)
    for name, expected in MECHANICS_REUSE_PINS:
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected
