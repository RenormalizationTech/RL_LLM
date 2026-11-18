"""Independent SCI raw fixtures and bounded pure-byte attacks; no tensor libraries."""

import dataclasses
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.t9_cpu_recovery.contracts import ContractError, canonical, file_ref
from tools.t9_cpu_recovery.leaf_contracts import named_layout
from tools.t9_cpu_recovery.profile_2048 import profile_sha256, tokenizer_sha256
from tools.t9_cpu_recovery.token_bytes_2048 import (
    PARSER_REUSE_PINS,
    FrozenToken2048,
    context_sha256,
    validate_stats_bytes2048,
    validate_token_bytes2048,
)

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "artifacts/t9-cpu-recovery/b1-independent-token-reference-v1"
MANIFEST = json.loads((REFERENCE / "manifest.json").read_bytes())


def context(B=4, P=16, C=8, mode="sampled"):
    return FrozenToken2048(
        "t9cpu-token-context2048-v1",
        "prospective_cpu_recovery_2048",
        mode,
        B,
        P,
        C,
        tokenizer_sha256(),
        profile_sha256(mode, B // 4),
    )


def tensors(arrays):
    header = {}
    payload = b""
    for name, (dtype, shape, values) in arrays.items():
        raw = b"".join(struct.pack("<q" if dtype == "I64" else "<f", v) for v in values)
        header[name] = dict(
            dtype=dtype, shape=list(shape), data_offsets=[len(payload), len(payload) + len(raw)]
        )
        payload += raw
    encoded = canonical(header)
    return struct.pack("<Q", len(encoded)) + encoded + payload


def packet(P=16, C=8, mode="sampled", end_eos=True):
    row = [39] * C
    if end_eos:
        row[-1] = 1
    return tensors(
        dict(
            prompt_ids=("I64", (4, P), [39] * (4 * P)),
            prompt_mask=("I64", (4, P), [1] * (4 * P)),
            completion_ids=("I64", (4, C), row * 4),
            completion_mask=("I64", (4, C), [1] * (4 * C)),
        )
    )


def reheader(raw, mutate):
    length = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + length])
    mutate(header)
    encoded = canonical(header)
    return struct.pack("<Q", len(encoded)) + encoded + raw[8 + length :]


@pytest.mark.parametrize("case", MANIFEST["cases"], ids=lambda c: c["case_id"])
def test_independent_scientific_raw_vectors(case):
    admitted = case["expected"]["admitted_under_new2048_context"]
    if case["P"] > 2048:
        with pytest.raises(ContractError):
            context(case["B"], case["P"], case["C"])
        return
    ctx = context(case["B"], case["P"], case["C"])
    token_raw = (REFERENCE / case["token_file"]["path"]).read_bytes()
    stats_raw = (REFERENCE / case["stats_file"]["path"]).read_bytes()
    assert file_ref(token_raw) == {k: case["token_file"][k] for k in ("bytes", "sha256")}
    assert file_ref(stats_raw) == {k: case["stats_file"][k] for k in ("bytes", "sha256")}
    if not admitted:
        with pytest.raises(ContractError):
            tokens = validate_token_bytes2048(token_raw, file_ref(token_raw), ctx)
            validate_stats_bytes2048(stats_raw, file_ref(stats_raw), ctx, tokens)
        return
    tokens = validate_token_bytes2048(token_raw, file_ref(token_raw), ctx)
    stats = validate_stats_bytes2048(stats_raw, file_ref(stats_raw), ctx, tokens)
    expected = case["expected"]
    assert [list(c.rectangular_ids) for c in tokens.completions] == expected["rectangular_ids"]
    assert [list(c.effective_ids) for c in tokens.completions] == expected["effective_ids"]
    assert [list(c.completion_mask) for c in tokens.completions] == expected["completion_masks"]
    assert [c.raw.decode("ascii") for c in tokens.completions] == expected["raw_ascii"]
    assert [c.truncated for c in tokens.completions] == expected["truncated"]
    assert [c.termination for c in tokens.completions] == expected["termination"]
    assert tokens.semantic_sha256 == case["token_file"]["semantic"]["tensor_semantic_sha256"]
    assert stats.semantic_sha256 == case["stats_file"]["semantic"]["tensor_semantic_sha256"]
    assert stats.tokens_file_sha256 == tokens.file_sha256
    assert tokens.context_sha256 == stats.context_sha256 == context_sha256(ctx)
    assert tokens.context is not ctx
    for result in (tokens, stats):
        assert (
            result.restore_authorized
            is result.training_authorized
            is result.G4_proof_verified
            is False
        )
        assert result.runtime_compatibility_unassessed is True


@pytest.mark.parametrize(
    "mode,C,eos",
    [
        ("scripted", 1, True),
        ("scripted", 256, True),
        ("scripted", 256, False),
        ("sampled", 1, True),
        ("sampled", 8, False),
    ],
)
def test_scripted_and_sampled_real_caps(mode, C, eos):
    raw = packet(C=C, mode=mode, end_eos=eos)
    result = validate_token_bytes2048(raw, file_ref(raw), context(C=C, mode=mode))
    assert all(c.truncated is not eos for c in result.completions)
    assert result.completions[0].raw == b"A" * (C - int(eos))
    assert result.completions[0].termination == ("eos" if eos else "length")


@pytest.mark.parametrize("mode,C", [("sampled", 3), ("scripted", 255)])
def test_short_noEOS_is_incomplete_not_repaired(mode, C):
    raw = packet(C=C, mode=mode, end_eos=False)
    with pytest.raises(ContractError, match="Incomplete generation"):
        validate_token_bytes2048(raw, file_ref(raw), context(C=C, mode=mode))


@pytest.mark.parametrize(
    "field,value",
    [
        ("protocol", "t9cpu-tensor-layout-v1"),
        ("purpose", "synthetic_parser_test"),
        ("mode", "other"),
        ("B", True),
        ("B", 4.0),
        ("B", 3),
        ("P", 2049),
        ("P", 0),
        ("P", True),
        ("C", 9),
        ("C", 0),
        ("C", 1.0),
        ("tokenizer_sha256", "f" * 64),
        ("profile_sha256", "f" * 64),
    ],
)
def test_explicit_context_rejects_wrong_versions_types_and_ids(field, value):
    with pytest.raises(ContractError):
        dataclasses.replace(context(), **{field: value})


def test_old_layout_cannot_qualify2048_and_mutation_cannot_bypass_context():
    old = named_layout("tokens", B=4, P=1024, C=8, generation_mode="sampled")
    raw = packet(P=1024)
    with pytest.raises(ContractError):
        validate_token_bytes2048(raw, file_ref(raw), old)
    with pytest.raises(ContractError):
        named_layout("tokens", B=4, P=1025, C=8, generation_mode="sampled")
    ctx = context()
    object.__setattr__(ctx, "P", True)
    with pytest.raises(ContractError):
        validate_token_bytes2048(packet(), file_ref(packet()), ctx)


@pytest.mark.parametrize(
    "attack",
    [
        "dtype",
        "rank",
        "shape",
        "bool_shape",
        "negative_offset",
        "bool_offset",
        "overlap",
        "hole",
        "extra",
        "trailing",
        "duplicate",
        "escaped_duplicate",
        "header_limit",
    ],
)
def test_tensor_header_and_offset_attacks(attack):
    raw = packet()

    def mutate(header):
        if attack == "dtype":
            header["prompt_ids"]["dtype"] = "F32"
        elif attack == "rank":
            header["prompt_ids"]["shape"] = [64]
        elif attack == "shape":
            header["prompt_ids"]["shape"] = [4, 15]
        elif attack == "bool_shape":
            header["prompt_ids"]["shape"] = [True, 16]
        elif attack == "negative_offset":
            header["prompt_ids"]["data_offsets"][0] = -1
        elif attack == "bool_offset":
            header["prompt_ids"]["data_offsets"][0] = False
        elif attack == "overlap":
            header["completion_mask"]["data_offsets"] = header["completion_ids"]["data_offsets"]
        elif attack == "hole":
            header["prompt_ids"]["data_offsets"] = [8, 520]
        elif attack == "extra":
            header["foreign"] = header["prompt_ids"]

    if attack in (
        "dtype",
        "rank",
        "shape",
        "bool_shape",
        "negative_offset",
        "bool_offset",
        "overlap",
        "hole",
        "extra",
    ):
        raw = reheader(raw, mutate)
    elif attack == "trailing":
        raw += b"\0"
    elif attack in ("duplicate", "escaped_duplicate"):
        length = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8 : 8 + length])
        spelling = b'"prompt_ids"' if attack == "duplicate" else b'"prompt\\u005fids"'
        head = (
            b"{" + spelling + b":" + canonical(header["prompt_ids"]) + b"," + canonical(header)[1:]
        )
        raw = struct.pack("<Q", len(head)) + head + raw[8 + length :]
    else:
        raw = struct.pack("<Q", 65537) + b"{}"
    with pytest.raises(ContractError):
        validate_token_bytes2048(raw, file_ref(raw), context())


@pytest.mark.parametrize(
    "which,value",
    [
        ("prompt_ids", -1),
        ("prompt_ids", 101),
        ("prompt_ids", 1),
        ("prompt_mask", 2),
        ("completion_ids", 101),
        ("completion_mask", -1),
    ],
)
def test_token_and_binary_mask_scalar_bounds(which, value):
    values = dict(
        prompt_ids=[39] * 64,
        prompt_mask=[1] * 64,
        completion_ids=([39] * 7 + [1]) * 4,
        completion_mask=[1] * 32,
    )
    values[which][0] = value
    raw = tensors(
        {
            name: ("I64", (4, 16 if name.startswith("prompt") else 8), items)
            for name, items in values.items()
        }
    )
    with pytest.raises(ContractError):
        validate_token_bytes2048(raw, file_ref(raw), context())


@pytest.mark.parametrize(
    "mask,ids",
    [([0] * 16, [0] * 16), ([1] * 15 + [0], [39] * 15 + [0]), ([0] + [1] * 15, [39] * 16)],
)
def test_prompt_padding_semantics(mask, ids):
    raw = tensors(
        dict(
            prompt_ids=("I64", (4, 16), ids * 4),
            prompt_mask=("I64", (4, 16), mask * 4),
            completion_ids=("I64", (4, 8), ([39] * 7 + [1]) * 4),
            completion_mask=("I64", (4, 8), [1] * 32),
        )
    )
    with pytest.raises(ContractError):
        validate_token_bytes2048(raw, file_ref(raw), context())


def test_stats_rederive_masks_from_bytes_not_mutated_result():
    case = next(c for c in MANIFEST["cases"] if c["case_id"] == "edge-masked_stat")
    token_raw = (REFERENCE / case["token_file"]["path"]).read_bytes()
    stats_raw = (REFERENCE / case["stats_file"]["path"]).read_bytes()
    tokens = validate_token_bytes2048(token_raw, file_ref(token_raw), context())
    fake = dataclasses.replace(
        tokens,
        completions=tuple(
            dataclasses.replace(c, effective_ids=c.rectangular_ids, completion_mask=(1,) * 8)
            for c in tokens.completions
        ),
    )
    with pytest.raises(ContractError):
        validate_stats_bytes2048(stats_raw, file_ref(stats_raw), context(), fake)
    with pytest.raises(ContractError):
        validate_stats_bytes2048(stats_raw, file_ref(stats_raw), context(P=17), tokens)


def test_raw_hash_and_resource_limits_precede_parser():
    raw = packet()
    with patch("tools.t9_cpu_recovery.token_bytes_2048._header", side_effect=AssertionError):
        with pytest.raises(ContractError):
            validate_token_bytes2048(raw + b"x", file_ref(raw), context())
        with pytest.raises(ContractError):
            validate_token_bytes2048(
                b"x" * 1048577, dict(bytes=1048577, sha256="0" * 64), context()
            )


def test_parser_reuse_is_pinned_only_and_no_native_core_imports_or_IO():
    for name, expected in PARSER_REUSE_PINS:
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected
    script = r"""
import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in {'numpy','torch','cmt_rl','cmt_verifier','transformers','trl','peft'}:
   raise RuntimeError('forbidden_import:'+name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv[1])
from tools.t9_cpu_recovery import profile_2048,token_bytes_2048
from unittest.mock import patch
with patch('builtins.open',side_effect=RuntimeError('unexpected_IO')):
 for mode in ('scripted','sampled'):
  for K in (1,2):
   ctx=profile_2048.FrozenProfile2048('t9cpu-profile-context2048-v1',mode,K,(('a','1'*64),),(('b','2'*64),))
   raw=profile_2048.expected_config_bytes(ctx)
   profile_2048.validate_config_bytes2048(raw,{'bytes':len(raw),'sha256':profile_2048.sha(raw)},ctx)
assert not any(n in sys.modules for n in ('numpy','torch','cmt_rl','cmt_verifier'))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(ROOT)], capture_output=True, timeout=10
    )
    assert result.returncode == 0, result.stderr.decode()
