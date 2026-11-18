"""Literal new-profile boundaries; accepted1024 code remains unchanged."""

import dataclasses
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.t9_cpu_recovery.config_bytes import PROFILE, PROFILE_SHA256, FrozenConfigContext
from tools.t9_cpu_recovery.contracts import ContractError, canonical, file_ref
from tools.t9_cpu_recovery.profile_2048 import (
    FrozenProfile2048,
    expected_config_bytes,
    owned_profile,
    profile_bytes,
    profile_context_sha256,
    profile_sha256,
    tokenizer_sha256,
    validate_config_bytes2048,
)

LITERALS = (
    ("scripted", 1, 5074, "47231697fe64cf9d7cbb10714ce58b0a898653400f2546720580ba21ee559b59"),
    ("scripted", 2, 5074, "bb7866ec2beb107a67343be179f5b3678e548fd41fd6839f31fcdf57552d65ac"),
    ("sampled", 1, 5069, "cd7a5c0d4b66d45dc4261d603b3845cceecd871755630e98e07bd6e88abb6bbb"),
    ("sampled", 2, 5069, "415c929d4cff7c2583c72c0cb15a255dd24fbe52a862c9d319d0678c2841e240"),
)


def context(mode="sampled", K=1):
    return FrozenProfile2048(
        "t9cpu-profile-context2048-v1",
        mode,
        K,
        (("source.py", "1" * 64),),
        (("runtime.py", "2" * 64),),
    )


@pytest.mark.parametrize("mode,K,size,expected", LITERALS)
def test_literal_variants_and_exact_native67(mode, K, size, expected):
    raw = profile_bytes(mode, K)
    assert len(raw) == size and hashlib.sha256(raw).hexdigest() == expected
    assert profile_sha256(mode, K) == expected
    value = json.loads(raw)
    assert value["schema_version"] == 3 and value["kind"] == "t9cpu_config_v3"
    assert (value["mode"], value["K"], value["B"]) == (mode, K, K * 4)
    assert value["grpo"]["max_prompt_tokens"] == 2048
    assert value["model"]["max_position_embeddings"] == 4096
    assert value["rng_roles"]["selection"] == dict(
        mode="fixed_indexed",
        shuffle=False,
        rng_role="none",
        generator_state=None,
        seed_consumed=False,
    )
    assert value["rng_roles"]["explicit_generators"] == []
    assert value["rng_roles"]["schedule"] == [0, 0, 0]
    expected_native = json.loads(
        Path("results/reviews/t9_cpu_c1_trainer_design_v4.json").read_bytes()
    )["generation"]["full_ctor_to_dict_fields"]
    expected_native["max_new_tokens"] = 256 if mode == "scripted" else 8

    def normalized(item):
        if type(item) is float:
            return item.hex()
        if type(item) is dict:
            return {key: normalized(child) for key, child in item.items()}
        if type(item) is list:
            return [normalized(child) for child in item]
        return item

    assert canonical(value["grpo"]["generation_config"]) == canonical(normalized(expected_native))
    assert len(value["grpo"]["generation_config"]) == 67
    assert value["grpo"]["max_completion_length"] == expected_native["max_new_tokens"]
    assert value["grpo"]["generation_batch_size"] == K * 4
    assert value["seeds"] == dict(
        model=20261130, training=20261201, data_seed_configured_unused=20261202
    )
    ctx = context(mode, K)
    expected_config = expected_config_bytes(ctx)
    result = validate_config_bytes2048(expected_config, file_ref(expected_config), ctx)
    assert result.raw == expected_config and result.profile_sha256 == expected
    assert result.context is not ctx and result.context == ctx
    assert (
        result.restore_authorized is result.training_authorized is result.G4_proof_verified is False
    )
    assert result.runtime_compatibility_unassessed is True
    assert result.context_sha256 == profile_context_sha256(ctx)


@pytest.mark.parametrize(
    "mode,K",
    [("sampled", True), ("sampled", 1.0), ("sampled", 0), ("sampled", 3), ("other", 1), (False, 1)],
)
def test_closed_modes_and_strict_integer_K(mode, K):
    with pytest.raises(ContractError):
        profile_bytes(mode, K)


@pytest.mark.parametrize(
    "pins",
    [
        [("a", "1" * 64)],
        (("a", "x" * 64),),
        (("a", "1" * 64), ("a", "2" * 64)),
        (("../a", "1" * 64),),
        (("/a", "1" * 64),),
        (("a\n", "1" * 64),),
        (("z", "1" * 64), ("a", "2" * 64)),
    ],
)
def test_immutable_sorted_safe_pins(pins):
    with pytest.raises(ContractError):
        dataclasses.replace(context(), source_pins=pins)


@pytest.mark.parametrize(
    "field,value",
    [("protocol", "old"), ("mode", "other"), ("K", True), ("source_pins", (("x", False),))],
)
def test_tampered_context_revalidated(field, value):
    ctx = context()
    object.__setattr__(ctx, field, value)
    with pytest.raises(ContractError):
        expected_config_bytes(ctx)


def test_profile_and_config_copy_isolation_and_version_boundaries():
    a = json.loads(profile_bytes("sampled", 1))
    a["rng_roles"]["schedule"][0] = 9
    assert json.loads(profile_bytes("sampled", 1))["rng_roles"]["schedule"] == [0, 0, 0]
    assert len(PROFILE) == 4023 and hashlib.sha256(PROFILE).hexdigest() == PROFILE_SHA256
    assert json.loads(PROFILE)["grpo"]["max_prompt_tokens"] == 1024
    old = FrozenConfigContext("t9cpu-config-context-v1", (("a", "1" * 64),), (("b", "2" * 64),))
    with pytest.raises(ContractError):
        owned_profile(old)
    raw = expected_config_bytes(context())
    with pytest.raises(ContractError):
        validate_config_bytes2048(raw, file_ref(raw), context("sampled", 2))
    assert len({profile_sha256(mode, K) for mode, K, _, _ in LITERALS}) == 4
    assert (
        tokenizer_sha256()
        == hashlib.sha256(canonical(json.loads(PROFILE)["tokenizer"])).hexdigest()
    )


@pytest.mark.parametrize(
    "attack", ["duplicate", "escaped_duplicate", "bool", "extra", "nonfinite", "whitespace"]
)
def test_strict_config_bytes_even_after_repinned_hash(attack):
    ctx = context()
    raw = expected_config_bytes(ctx)
    if attack == "duplicate":
        raw = b'{"schema_version":3,' + raw[1:]
    elif attack == "escaped_duplicate":
        raw = b'{"schema_versio\\u006e":3,' + raw[1:]
    elif attack == "bool":
        raw = raw.replace(b'"K":1', b'"K":true', 1)
    elif attack == "extra":
        raw = b'{"foreign":0,' + raw[1:]
    elif attack == "nonfinite":
        raw = raw.replace(b'"K":1', b'"K":NaN', 1)
    else:
        raw += b"\n"
    with pytest.raises(ContractError):
        validate_config_bytes2048(raw, file_ref(raw), ctx)


def test_raw_hash_and_size_before_configuration_semantics():
    ctx = context()
    raw = expected_config_bytes(ctx)
    with patch(
        "tools.t9_cpu_recovery.profile_2048.expected_config_bytes", side_effect=AssertionError
    ):
        with pytest.raises(ContractError):
            validate_config_bytes2048(raw + b" ", file_ref(raw), ctx)
        with pytest.raises(ContractError):
            validate_config_bytes2048(b"x" * 65537, dict(bytes=65537, sha256="0" * 64), ctx)
