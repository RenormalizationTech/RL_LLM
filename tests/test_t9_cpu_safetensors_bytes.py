"""Manual byte encodings and independently frozen literals, never product encoders."""

import hashlib
import json
import struct
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from tests.test_t9_cpu_leaf_contracts import from_record, synthetic
from tools.t9_cpu_recovery import safetensors_bytes as parser
from tools.t9_cpu_recovery.contracts import TENSOR_BYTES, ContractError, file_ref
from tools.t9_cpu_recovery.leaf_contracts import TensorExpectation, named_layout


def packed(entries, *, order=None):
    payload, header = b"", {}
    for name in order if order is not None else sorted(entries):
        dtype, shape, data = entries[name]
        header[name] = dict(
            dtype=dtype, shape=list(shape), data_offsets=[len(payload), len(payload) + len(data)]
        )
        payload += data
    return framed(json.dumps(header, separators=(",", ":")).encode(), payload)


def framed(header, payload=b""):
    return struct.pack("<Q", len(header)) + header + payload


def test_all_independently_frozen_vectors():
    reference = json.loads(Path("results/reviews/t9_cpu_tensor_reference.json").read_bytes())
    outputs = []
    for vector in reference["vectors"]:
        raw = Path(vector["path"]).read_bytes()
        ref = {"bytes": vector["bytes"], "sha256": vector["sha256"]}
        assert hashlib.sha256(raw).hexdigest() == vector["sha256"]
        layout = from_record(vector["expected_layout"])
        if vector["expected_accept"]:
            result = parser.validate_safetensors_bytes(raw, ref, layout)
            assert result.semantic_sha256 == vector["expected_semantic_sha256"]
            assert result.raw == raw and result.file_sha256 == vector["sha256"]
            assert result.runtime_compatibility_unassessed
            assert (
                not result.restore_authorized
                and not result.training_authorized
                and not result.G4_proof_verified
            )
            with pytest.raises(FrozenInstanceError):
                result.semantic_sha256 = "forged"
            outputs.append(result)
        else:
            with pytest.raises(ContractError):
                parser.validate_safetensors_bytes(raw, ref, layout)
    assert outputs[0].semantic_sha256 == outputs[1].semantic_sha256
    assert outputs[0].file_sha256 != outputs[1].file_sha256


def test_hash_and_byte_bound_before_header_interpretation(monkeypatch):
    layout = synthetic(TensorExpectation("x", "F32", (1,)))

    def forbidden(_):
        raise AssertionError("Unverified bytes interpreted")

    monkeypatch.setattr(parser, "_header", forbidden)
    with pytest.raises(ContractError):
        parser.validate_safetensors_bytes(b"malicious", file_ref(b"different"), layout)
    with pytest.raises(ContractError):
        parser.validate_safetensors_bytes(b"x" * (TENSOR_BYTES + 1), file_ref(b"small"), layout)


@pytest.mark.parametrize(
    "header",
    [
        b'{"x":{"dtype":"F32","shape":[true],"data_offsets":[0,4]}}',
        b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[false,4]}}',
        b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0.0,4]}}',
        b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"extra":1}}',
        b'{"x":{"dtype":"F16","shape":[1],"data_offsets":[0,4]}}',
        b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"\\u0078":{}}',
        b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"__metadata__":{"key":"value"}}',
        b' {"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',
        b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}\n',
        b'{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}\x00',
    ],
)
def test_header_type_key_and_padding_failures(header):
    raw = framed(header, struct.pack("<f", 1))
    with pytest.raises(ContractError):
        parser.validate_safetensors_bytes(
            raw, file_ref(raw), synthetic(TensorExpectation("x", "F32", (1,)))
        )


@pytest.mark.parametrize("bits", [0x7FC00000, 0x7F800001, 0x7F800000, 0xFF800000])
def test_nonfinite_bitpatterns_even_in_zero_range(bits):
    raw = packed({"x": ("F32", (1,), struct.pack("<I", bits))})
    layout = synthetic(
        TensorExpectation("x", "F32", (1,), "log_probability", zero_ranges=((0, 1),))
    )
    with pytest.raises(ContractError):
        parser.validate_safetensors_bytes(raw, file_ref(raw), layout)


def test_zero_ranges_chunk_boundary_and_rule_identity():
    values = [-1.0] * (5 * 4096)
    values[16383:16386] = [0.0, -0.0, 0.0]
    raw = packed({"x": ("F32", (5, 4096), struct.pack("<" + "f" * len(values), *values))})
    layout = synthetic(
        TensorExpectation("x", "F32", (5, 4096), "log_probability", zero_ranges=((16383, 16386),))
    )
    result = parser.validate_safetensors_bytes(raw, file_ref(raw), layout)
    assert result.layout == layout and result.descriptors[0].elements == len(values)
    bad = synthetic(
        TensorExpectation("x", "F32", (5, 4096), "log_probability", zero_ranges=((0, 1),))
    )
    with pytest.raises(ContractError):
        parser.validate_safetensors_bytes(raw, file_ref(raw), bad)


def test_header_size_exact_one_over_and_empty_payload():
    layout = named_layout("optimizer", logical_step=0)
    raw = framed(b"{}" + b" " * (parser.HEADER_BYTES - 2))
    assert parser.validate_safetensors_bytes(raw, file_ref(raw), layout).descriptors == ()
    too_big = framed(b"{}" + b" " * (parser.HEADER_BYTES - 1))
    with pytest.raises(ContractError):
        parser.validate_safetensors_bytes(too_big, file_ref(too_big), layout)
    with pytest.raises(ContractError):
        parser.validate_safetensors_bytes(raw + b"x", file_ref(raw + b"x"), layout)


def test_tied_equality_is_bit_preserving():
    layout = synthetic(
        TensorExpectation("a", "F32", (1,)),
        TensorExpectation("b", "F32", (1,)),
        equal_pairs=(("a", "b"),),
    )
    raw = packed(
        {"a": ("F32", (1,), struct.pack("<f", -0.0)), "b": ("F32", (1,), struct.pack("<f", 0.0))}
    )
    with pytest.raises(ContractError):
        parser.validate_safetensors_bytes(raw, file_ref(raw), layout)


@pytest.mark.parametrize(
    "value,rule,dtype",
    [
        (-1.0, "nonnegative", "F32"),
        (2.25, "exact_step", "F32"),
        (0.1, "log_probability", "F32"),
        (101, "token_id", "I64"),
        (-1, "token_id", "I64"),
        (2, "binary_mask", "I64"),
    ],
)
def test_rule_violations(value, rule, dtype):
    data = struct.pack("<f" if dtype == "F32" else "<q", value)
    raw = packed({"x": (dtype, (1,), data)})
    layout = synthetic(
        TensorExpectation("x", dtype, (1,), rule, 2 if rule == "exact_step" else None)
    )
    with pytest.raises(ContractError):
        parser.validate_safetensors_bytes(raw, file_ref(raw), layout)


@pytest.mark.parametrize(
    "offsets",
    [
        ((0, 4), (0, 4)),
        ((0, 4), (5, 9)),
        ((0, 4), (4, 9)),
        ((0, 4), (4, 3)),
        ((0, 4), (-1, 3)),
        ((0, 4), (4, 12)),
    ],
)
def test_bad_partitions_before_value_scan(offsets, monkeypatch):
    header = {
        name: dict(dtype="F32", shape=[1], data_offsets=list(pair))
        for name, pair in zip(("a", "b"), offsets, strict=True)
    }
    raw = framed(json.dumps(header).encode(), struct.pack("<ff", 1, 2))
    layout = synthetic(TensorExpectation("a", "F32", (1,)), TensorExpectation("b", "F32", (1,)))

    def forbid_scan(*args):
        raise AssertionError("Invalid partition interpreted as values")

    monkeypatch.setattr(parser, "_scan", forbid_scan)
    with pytest.raises(ContractError):
        parser.validate_safetensors_bytes(raw, file_ref(raw), layout)


def test_layout_and_file_ref_caller_mutation_after_snapshot(monkeypatch):
    tensor = TensorExpectation("x", "F32", (1,))
    layout = synthetic(tensor)
    raw = packed({"x": ("F32", (1,), struct.pack("<f", -1.0))})
    ref = file_ref(raw)
    original_header = parser._header

    def mutate_caller(data):
        object.__setattr__(tensor, "value_rule", "nonnegative")
        ref["sha256"] = "f" * 64
        return original_header(data)

    monkeypatch.setattr(parser, "_header", mutate_caller)
    result = parser.validate_safetensors_bytes(raw, ref, layout)
    assert result.layout.tensors[0].value_rule == "finite"
    assert result.file_sha256 == hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize(
    "raw",
    [
        b"short",
        struct.pack("<Q", 2**64 - 1),
        framed(b'{"x":"\xff"}'),
        framed(b'{"extra":' + b"[" * 13 + b"]" * 13 + b"}"),
        framed(b'{"n":123456789012345678901}'),
    ],
)
def test_framing_encoding_depth_and_integer_bounds(raw):
    layout = synthetic(TensorExpectation("x", "F32", (1,)))
    with pytest.raises(ContractError):
        parser.validate_safetensors_bytes(raw, file_ref(raw), layout)


def test_empty_metadata_and_finite_extremes():
    raw = framed(b'{"__metadata__":{}}')
    result = parser.validate_safetensors_bytes(
        raw, file_ref(raw), named_layout("optimizer", logical_step=0)
    )
    assert not result.descriptors
    data = struct.pack("<III", 0x7F7FFFFF, 0xFF7FFFFF, 0x80000000)
    raw = packed({"x": ("F32", (3,), data)})
    result = parser.validate_safetensors_bytes(
        raw, file_ref(raw), synthetic(TensorExpectation("x", "F32", (3,)))
    )
    assert result.descriptors[0].elements == 3


def test_all_prospective_named_layouts_on_synthetic_bytes():
    layouts = [
        named_layout("base"),
        named_layout("adapter"),
        named_layout("optimizer", logical_step=2),
        named_layout("tokens", B=4, P=2, C=3, generation_mode="scripted"),
        named_layout("stats", B=4, C=3, generation_mode="scripted", zero_ranges=((2, 3),)),
    ]
    for layout in layouts:
        entries = {}
        for tensor in layout.tensors:
            count = 1
            for dimension in tensor.shape:
                count *= dimension
            value = tensor.exact_step if tensor.value_rule == "exact_step" else 0
            data = struct.pack(
                "<" + ("f" if tensor.dtype == "F32" else "q") * count, *([value] * count)
            )
            entries[tensor.name] = (tensor.dtype, tensor.shape, data)
        raw = packed(entries)
        result = parser.validate_safetensors_bytes(raw, file_ref(raw), layout)
        assert len(result.descriptors) == len(layout.tensors)
        assert not result.restore_authorized
