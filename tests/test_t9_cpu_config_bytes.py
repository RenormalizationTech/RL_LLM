"""Independent fixed config vectors and untrusted-payload/context negatives."""

import builtins
import copy
import io
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from tools.t9_cpu_recovery import config_bytes as parser
from tools.t9_cpu_recovery.contracts import ContractError, canonical, file_ref


def context(index=0):
    row = json.loads(Path("results/reviews/t9_cpu_config_reference.json").read_bytes())["vectors"][
        index
    ]
    c = row["context"]
    return parser.FrozenConfigContext(
        c["protocol"],
        tuple(sorted(c["source_sha256"].items())),
        tuple(sorted(c["runtime_sha256"].items())),
    )


def test_both_frozen_reference_config_context_and_profile_digests():
    ref = json.loads(Path("results/reviews/t9_cpu_config_reference.json").read_bytes())
    outputs = []
    for index, vector in enumerate(ref["vectors"]):
        raw = Path(vector["path"]).read_bytes()
        expected = {"bytes": vector["bytes"], "sha256": vector["sha256"]}
        out = parser.validate_config_bytes(raw, expected, context(index))
        assert raw == parser.expected_config_bytes(context(index)) == out.raw
        assert out.context_sha256 == vector["context_sha256"]
        assert out.file_sha256 == vector["sha256"] and out.profile_sha256 == ref["profile_sha256"]
        assert out.runtime_compatibility_unassessed
        assert (
            not out.restore_authorized and not out.training_authorized and not out.G4_proof_verified
        )
        with pytest.raises(FrozenInstanceError):
            out.file_sha256 = "forged"
        outputs.append(out)
    assert outputs[0].file_sha256 != outputs[1].file_sha256
    assert outputs[0].context_sha256 != outputs[1].context_sha256
    assert outputs[0].profile_sha256 == outputs[1].profile_sha256


def test_wrong_hash_bound_or_type_precedes_context_and_template(monkeypatch):
    def forbidden(*args):
        raise AssertionError("Unverified raw reached context or template")

    monkeypatch.setattr(parser, "_own_context", forbidden)
    monkeypatch.setattr(parser, "expected_config_bytes", forbidden)
    for raw, ref in (
        (b"wrong", file_ref(b"other")),
        (b"x" * (parser.CONFIG_BYTES + 1), file_ref(b"x")),
        (bytearray(b"x"), file_ref(b"x")),
    ):
        with pytest.raises(ContractError):
            parser.validate_config_bytes(raw, ref, None)


def leaves(value, path=()):
    if type(value) is dict:
        for k, v in value.items():
            yield from leaves(v, path + (k,))
    elif type(value) is list:
        for k, v in enumerate(value):
            yield from leaves(v, path + (k,))
    else:
        yield path, value


def test_every_profile_scalar_change_and_bool_int_equivalence_rejected():
    raw = parser.expected_config_bytes(context())
    obj = json.loads(raw)
    cases = 0
    for path, value in leaves(obj):
        changed = copy.deepcopy(obj)
        cursor = changed
        for k in path[:-1]:
            cursor = cursor[k]
        wrong = (
            not value
            if type(value) is bool
            else value + 1
            if type(value) is int
            else value + "!"
            if type(value) is str
            else 0
        )
        cursor[path[-1]] = wrong
        bad = canonical(changed)
        with pytest.raises(ContractError):
            parser.validate_config_bytes(bad, file_ref(bad), context())
        cases += 1
    assert cases > 200
    changed = copy.deepcopy(obj)
    changed["schema_version"] = True
    bad = canonical(changed)
    with pytest.raises(ContractError):
        parser.validate_config_bytes(bad, file_ref(bad), context())


@pytest.mark.parametrize(
    "raw",
    [
        b'{"x":1,"\\u0078":2}',
        b'{"x":0.0}',
        b'{"x":NaN}',
        b"{" + b"[" * 1000,
        b'{"x":"' + b"x" * 60000 + b'"}',
        b"\xff",
        b"{}\n",
        b"x" * 65536,
    ],
)
def test_untrusted_raw_never_decoded_even_when_hash_valid(raw, monkeypatch):
    ctx = context()
    original = parser.json.loads

    def only_fixed_profile(value, *args, **kwargs):
        assert value is parser.PROFILE, "Untrusted configuration JSON decoded"
        return original(value, *args, **kwargs)

    monkeypatch.setattr(parser.json, "loads", only_fixed_profile)
    with pytest.raises(ContractError):
        parser.validate_config_bytes(raw, file_ref(raw), ctx)


def test_noncanonical_extra_missing_and_other_context_rejected():
    ctx = context()
    raw = parser.expected_config_bytes(ctx)
    obj = json.loads(raw)
    bads = [
        json.dumps(obj, indent=2).encode(),
        canonical(dict(obj, extra=1)),
        canonical({k: v for k, v in obj.items() if k != "model"}),
        parser.expected_config_bytes(context(1)),
    ]
    for bad in bads:
        with pytest.raises(ContractError):
            parser.validate_config_bytes(bad, file_ref(bad), ctx)


@pytest.mark.parametrize(
    "pins",
    [
        [],
        (),
        (("z", "a" * 64), ("a", "b" * 64)),
        (("same", "a" * 64), ("same", "a" * 64)),
        (["mutable", "a" * 64],),
        (("x", "A" * 64),),
        (("space label", "a" * 64),),
        (("a" * 129, "a" * 64),),
        tuple((f"s{i:02}", "a" * 64) for i in range(33)),
    ],
)
def test_context_pin_type_order_bounds(pins):
    with pytest.raises(ContractError):
        parser.FrozenConfigContext("t9cpu-config-context-v1", pins, (("r", "b" * 64),))


def test_exact_pin_limits_and_forged_context_revalidation():
    pins = tuple((f"s{i:02}" + "x" * 125, "a" * 64) for i in range(32))
    ctx = parser.FrozenConfigContext("t9cpu-config-context-v1", pins, pins)
    raw = parser.expected_config_bytes(ctx)
    assert len(raw) <= 65536 and parser.validate_config_bytes(raw, file_ref(raw), ctx)
    forged = copy.copy(ctx)
    object.__setattr__(forged, "source_pins", [("mutable", "a" * 64)])
    with pytest.raises(ContractError):
        parser.expected_config_bytes(forged)


def test_owned_snapshot_and_no_file_io(monkeypatch):
    ctx = context()
    raw = parser.expected_config_bytes(ctx)
    ref = file_ref(raw)
    expected = parser.validate_config_bytes(raw, ref, ctx).context_sha256
    original = parser.expected_config_bytes

    def mutate(owned):
        object.__setattr__(ctx, "runtime_pins", (("foreign", "f" * 64),))
        ref["sha256"] = "e" * 64
        return original(owned)

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected filesystem I/O")

    monkeypatch.setattr(parser, "expected_config_bytes", mutate)
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(io, "open", forbidden)
    out = parser.validate_config_bytes(raw, ref, ctx)
    assert out.context_sha256 == expected and out.file_sha256 == file_ref(raw)["sha256"]


def test_fixed_profile_integrity(monkeypatch):
    ctx = context()
    monkeypatch.setattr(parser, "PROFILE", parser.PROFILE[:-1] + b"]")
    with pytest.raises(ContractError):
        parser.expected_config_bytes(ctx)
