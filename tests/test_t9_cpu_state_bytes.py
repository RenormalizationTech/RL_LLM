"""Frozen preimplementation vectors and adversarial state-schema cases."""

import builtins
import copy
import hashlib
import io
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from tools.t9_cpu_recovery import state_bytes as parser
from tools.t9_cpu_recovery.contracts import JSON_BYTES, ContractError, file_ref

ROOT = Path("artifacts/t9-cpu-recovery/state-reference-v1")


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def context(step=0, torch_length=4, sampler_length=4, cursor=None):
    return parser.FrozenStateContext(
        "t9cpu-state-context-v1",
        step,
        cursor if cursor is not None else (ROOT / f"cursor-step{step}.json").read_bytes(),
        torch_length,
        sampler_length,
    )


def vector(kind, step=0):
    return json.loads(
        (ROOT / ("rng-synthetic.json" if kind == "rng" else f"{kind}-step{step}.json")).read_bytes()
    )


def check(value, kind, ctx=None):
    raw = encoded(value)
    return parser.validate_state_bytes(raw, file_ref(raw), kind, ctx or context())


def test_all_ten_independent_literal_vectors_and_context_golden():
    ref = json.loads(Path("results/reviews/t9_cpu_state_reference.json").read_bytes())
    for row in ref["vectors"]:
        raw = Path(row["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == row["sha256"]
        out = parser.validate_state_bytes(
            raw, {"bytes": row["bytes"], "sha256": row["sha256"]}, row["kind"], context(row["step"])
        )
        assert out.raw == out.canonical_bytes == raw and out.file_bytes == len(raw)
        assert out.file_sha256 == row["sha256"] and out.logical_step == row["step"]
        assert out.runtime_compatibility_unassessed
        assert (
            not out.restore_authorized and not out.training_authorized and not out.G4_proof_verified
        )
        with pytest.raises(FrozenInstanceError):
            out.kind = "forged"
    # Independent scientific reference, built before this parser existed.
    review = json.loads(
        Path("results/reviews/t9_cpu_s1b_state_design_science_review.json").read_bytes()
    )
    for row in review["context_golden_examples"]:
        expected = row["context_digest_input"]
        c = parser.FrozenStateContext(
            expected["protocol"],
            expected["logical_step"],
            encoded(expected["expected_cursor"]),
            expected["torch_rng_bytes"],
            expected["sampler_rng_bytes"],
        )
        step = c.logical_step
        assert (
            check(vector("optimizer", step), "optimizer", c).context_sha256 == row["context_sha256"]
        )


def test_hash_bounds_before_any_decoder(monkeypatch):
    ctx = context()

    def forbidden(*args):
        raise AssertionError("Unverified bytes interpreted")

    monkeypatch.setattr(parser, "_decode", forbidden)
    for raw, ref in (
        (b"malicious", file_ref(b"different")),
        (b"x" * (JSON_BYTES + 1), file_ref(b"x")),
    ):
        with pytest.raises(ContractError):
            parser.validate_state_bytes(raw, ref, "rng", ctx)


@pytest.mark.parametrize("kind", ["optimizer", "scheduler", "rng", "cursor"])
def test_every_top_field_required_no_extra_or_version_coercion(kind):
    value = vector(kind)
    for key in value:
        bad = copy.deepcopy(value)
        del bad[key]
        with pytest.raises(ContractError):
            check(bad, kind)
    for key, wrong in (("extra", 1), ("schema_version", True), ("kind", "foreign")):
        bad = copy.deepcopy(value)
        bad[key] = wrong
        with pytest.raises(ContractError):
            check(bad, kind)


@pytest.mark.parametrize(
    "key,wrong",
    [
        ("lr_hex", (0.004).hex()),
        ("lr_hex", 0.003),
        ("lr_hex", "nan"),
        ("eps_hex", "inf"),
        ("weight_decay_hex", (-0.0).hex()),
        ("initial_lr_hex", " 0x1.89374bc6a7efap-9"),
        ("amsgrad", 0),
        ("foreach", None),
        ("fused", True),
        ("decoupled_weight_decay", 1),
        ("betas_hex", [(0.9).hex()]),
    ],
)
def test_optimizer_group_failures(key, wrong):
    value = vector("optimizer")
    value["group"][key] = wrong
    with pytest.raises(ContractError):
        check(value, "optimizer")


def test_optimizer_parameter_order_nested_extras_and_step():
    value = vector("optimizer")
    for mutation in (
        lambda v: v["param_names"].reverse(),
        lambda v: v["group"].update(extra=True),
        lambda v: v.update(step_count=True),
        lambda v: v.update(step_count=1),
    ):
        bad = copy.deepcopy(value)
        mutation(bad)
        with pytest.raises(ContractError):
            check(bad, "optimizer")


@pytest.mark.parametrize("step,lr_hex", [(1, "0x1.3a92a30553262p-9"), (3, "0x1.92a737110e455p-10")])
def test_scheduler_exact_iterative_trajectory(step, lr_hex):
    ctx = context(step)
    value = vector("scheduler", step)
    assert value["_last_lr_hex"] == [lr_hex]
    assert check(value, "scheduler", ctx)
    if step == 3:
        value["_last_lr_hex"] = ["0x1.92a737110e456p-10"]
        with pytest.raises(ContractError):
            check(value, "scheduler", ctx)


@pytest.mark.parametrize(
    "key,wrong",
    [
        ("step_size", True),
        ("last_epoch", 1),
        ("_step_count", 0),
        ("_is_initial", 0),
        ("_get_lr_called_within_step", True),
        ("base_lrs_hex", []),
        ("gamma_hex", "0X1.999999999999AP-1"),
    ],
)
def test_scheduler_failures(key, wrong):
    value = vector("scheduler")
    value[key] = wrong
    with pytest.raises(ContractError):
        check(value, "scheduler")


@pytest.mark.parametrize(
    "section,key,wrong",
    [
        ("python", "version", True),
        ("python", "mt_state", [0] * 624),
        ("python", "gauss_hex_or_null", "nan"),
        ("numpy", "keys", [0] * 625),
        ("numpy", "algorithm", "PCG64"),
        ("numpy", "position", 625),
        ("numpy", "has_gauss", True),
        ("numpy", "cached_gauss_hex", "0"),
        ("torch_cpu", "device", "cuda"),
        ("torch_cpu", "state_u8", []),
        ("torch_cpu", "state_u8", [0, 1, 2, 256]),
        ("sampler_torch_cpu", "state_u8", [True, 0, 1, 2]),
    ],
)
def test_rng_closed_ranges(section, key, wrong):
    value = vector("rng")
    value[section][key] = wrong
    with pytest.raises(ContractError):
        check(value, "rng")


def test_rng_uint32_index_and_individual_length_pins():
    for section, field, index, value in (
        ("python", "mt_state", 0, 2**32),
        ("python", "mt_state", 624, 625),
        ("numpy", "keys", 1, -1),
    ):
        bad = vector("rng")
        bad[section][field][index] = value
        with pytest.raises(ContractError):
            check(bad, "rng")
    value = vector("rng")
    for ctx in (
        context(torch_length=3, sampler_length=None),
        context(torch_length=None, sampler_length=3),
    ):
        with pytest.raises(ContractError):
            check(value, "rng", ctx)
    for ctx in (
        context(torch_length=4, sampler_length=None),
        context(torch_length=None, sampler_length=4),
        context(torch_length=None, sampler_length=None),
    ):
        out = check(value, "rng", ctx)
        assert not out.rng_length_constraints_checked and out.runtime_compatibility_unassessed
    assert check(value, "rng").rng_length_constraints_checked


def test_rng_bounds_exact_and_one_over():
    value = vector("rng")
    value["torch_cpu"]["state_u8"] = [0] * 16384
    assert check(value, "rng", context(torch_length=16384))
    value["torch_cpu"]["state_u8"].append(0)
    with pytest.raises(ContractError):
        check(value, "rng", context(torch_length=None))


def test_cursor_external_binding_without_invented_trajectory():
    value = vector("cursor", 1)
    value.update(data_cursor=37, sampler_cursor=52, trainer_private_step=17)
    ctx = context(1, cursor=encoded(value))
    assert check(value, "cursor", ctx)
    value["data_cursor"] += 1
    with pytest.raises(ContractError):
        check(value, "cursor", ctx)
    for key in ("next_update_index", "trainer_global_step", "optimizer_steps", "scheduler_steps"):
        bad = vector("cursor")
        bad[key] = 1
        with pytest.raises(ContractError):
            context(cursor=encoded(bad))
    bad = vector("cursor")
    bad["sampler_cursor"] = True
    with pytest.raises(ContractError):
        context(cursor=encoded(bad))


@pytest.mark.parametrize(
    "raw",
    [
        b'{"x":1,"\\u0078":2}',
        b'{"x":0.0}',
        b'{"x":NaN}',
        b"\xef\xbb\xbf{}",
        b'{"x":' + b"[" * 13 + b"0" + b"]" * 13 + b"}",
        b'{"x":111111111111111111111}',
        b'{"x":"' + b"a" * 1538 + b'"}',
        b'{"x":[' + b"{}," * 256 + b"{}]}",
        b'{"x":"' + b"a" * 257 + b'"}',
        b'{"x":[0' + b",0" * 16384 + b"]}",
        b"{}\n",
        b"\xff",
    ],
)
def test_lexical_and_resource_negatives(raw):
    with pytest.raises(ContractError):
        parser.validate_state_bytes(raw, file_ref(raw), "rng", context())


def test_preparse_lexical_bound_trap(monkeypatch):
    ctx = context()
    raw = b'{"x":' + b"[" * 13 + b"0" + b"]" * 13 + b"}"
    original = parser.parse

    def trap(value):
        if value == raw:
            raise AssertionError("Depth should fail before decoder")
        return original(value)

    monkeypatch.setattr(parser, "parse", trap)
    with pytest.raises(ContractError):
        parser.validate_state_bytes(raw, file_ref(raw), "rng", ctx)


def test_owned_context_and_fileref_survive_caller_mutation(monkeypatch):
    ctx = context()
    raw = encoded(vector("rng"))
    ref = file_ref(raw)
    expected = check(vector("rng"), "rng", ctx).context_sha256
    original = parser._decode

    def mutate(value):
        if value == raw:
            object.__setattr__(ctx, "logical_step", 3)
            object.__setattr__(ctx, "torch_rng_bytes", 3)
            ref["sha256"] = "f" * 64
        return original(value)

    monkeypatch.setattr(parser, "_decode", mutate)
    out = parser.validate_state_bytes(raw, ref, "rng", ctx)
    assert out.logical_step == 0 and out.context_sha256 == expected
    assert out.file_sha256 == hashlib.sha256(raw).hexdigest()


def test_forged_context_revalidated_and_no_io(monkeypatch):
    ctx = context()
    bad = copy.copy(ctx)
    object.__setattr__(bad, "torch_rng_bytes", True)
    with pytest.raises(ContractError):
        check(vector("rng"), "rng", bad)
    with pytest.raises(ContractError):
        replace(ctx, expected_cursor=b"{}")
    raw = encoded(vector("optimizer"))

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected filesystem I/O")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    assert parser.validate_state_bytes(raw, file_ref(raw), "optimizer", ctx)


@pytest.mark.parametrize("kind", [True, 1, "config", ""])
def test_unknown_kind(kind):
    with pytest.raises(ContractError):
        check(vector("rng"), kind)
