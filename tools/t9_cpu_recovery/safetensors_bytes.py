"""Restricted hash-first safetensors byte validation, without tensor libraries or I/O."""

import hashlib
import math
import struct

from tools.t9_cpu_recovery.contracts import (
    TENSOR_BYTES,
    ContractError,
    canonical,
    file_ref,
    integer,
    parse,
    record,
    require,
    sha,
    validate_ref,
)
from tools.t9_cpu_recovery.leaf_contracts import (
    TensorDescriptor,
    ValidatedTensorLeaf,
    elements,
    layout_digest,
    owned_layout,
)

HEADER_BYTES = 65536
SCAN_BYTES = 65536


def _header(raw):
    require(len(raw) >= 8, "Short tensor framing")
    length = struct.unpack("<Q", raw[:8])[0]
    require(2 <= length <= HEADER_BYTES and 8 + length <= len(raw), "Tensor header bound")
    header = raw[8 : 8 + length]
    require(
        header.startswith(b"{") and header.rstrip(b" ").endswith(b"}"), "Header framing/padding"
    )
    try:
        text = header.decode("utf-8")
    except UnicodeError as exc:
        raise ContractError("Header encoding") from exc
    depth, quoted, escaped, digits = 0, False, False, 0
    for ch in text:
        if quoted:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted = True
            digits = 0
        elif ch in "[{":
            depth += 1
            require(depth <= 12, "Header nesting bound")
            digits = 0
        elif ch in "]}":
            depth -= 1
            digits = 0
        elif ch in "0123456789":
            digits += 1
            require(digits <= 20, "Header integer bound")
        else:
            digits = 0
    value = parse(header)
    require(type(value) is dict, "Tensor header object required")
    if "__metadata__" in value:
        require(
            type(value["__metadata__"]) is dict and not value["__metadata__"],
            "Metadata unsupported",
        )
        del value["__metadata__"]
    return value, 8 + length


def _scan(view, expectation):
    fmt = "<f" if expectation.dtype == "F32" else "<q"
    width = 4 if expectation.dtype == "F32" else 8
    index, interval = 0, 0
    ranges = expectation.zero_ranges
    for offset in range(0, len(view), SCAN_BYTES):
        chunk = view[offset : offset + SCAN_BYTES]
        require(len(chunk) % width == 0, "Tensor scalar alignment")
        for (value,) in struct.iter_unpack(fmt, chunk):
            if expectation.dtype == "F32":
                require(math.isfinite(value), "Nonfinite tensor value")
                if expectation.value_rule == "nonnegative":
                    require(value >= 0, "Negative moment square")
                elif expectation.value_rule == "exact_step":
                    require(value == expectation.exact_step, "Step value mismatch")
                elif expectation.value_rule == "log_probability":
                    require(value <= 1e-6, "Positive log probability")
            elif expectation.value_rule == "token_id":
                require(0 <= value <= 100, "Token vocabulary range")
            else:
                require(value in (0, 1), "Binary mask range")
            while interval < len(ranges) and index >= ranges[interval][1]:
                interval += 1
            if interval < len(ranges) and ranges[interval][0] <= index < ranges[interval][1]:
                require(value == 0, "Nonzero masked statistic")
            index += 1
    require(index == elements(expectation.shape), "Scalar count mismatch")


def validate_safetensors_bytes(raw, expected_file_ref, layout):
    """Return evidence bound to exact bytes AND expected rules, never execution authority."""
    require(type(raw) is bytes and 0 < len(raw) <= TENSOR_BYTES, "Tensor byte bound")
    require(
        type(expected_file_ref) is dict and len(expected_file_ref) == 2,
        "Expected file reference required",
    )
    ref = expected_file_ref.copy()
    validate_ref(ref, limit=TENSOR_BYTES)
    require(file_ref(raw) == ref, "Tensor file identity mismatch")
    expected = owned_layout(layout)
    header, payload_start = _header(raw)
    expected_by_name = {t.name: t for t in expected.tensors}
    require(set(header) == set(expected_by_name), "Tensor key set mismatch")
    payload = memoryview(raw)[payload_start:]
    descriptors = []
    for name, tensor in expected_by_name.items():
        entry = header[name]
        record(entry, "dtype shape data_offsets")
        require(
            type(entry["dtype"]) is str and entry["dtype"] == tensor.dtype, "Tensor dtype mismatch"
        )
        require(type(entry["shape"]) is list and len(entry["shape"]) <= 2, "Header shape required")
        for dim in entry["shape"]:
            integer(dim, 1, 4096)
        shape = tuple(entry["shape"])
        count = elements(shape)
        require(shape == tensor.shape, "Tensor shape mismatch")
        offsets = entry["data_offsets"]
        require(type(offsets) is list and len(offsets) == 2, "Offset pair required")
        for offset in offsets:
            integer(offset, 0, len(payload))
        begin, end = offsets
        require(
            end > begin and end - begin == count * (4 if tensor.dtype == "F32" else 8),
            "Tensor byte count mismatch",
        )
        descriptors.append(TensorDescriptor(name, tensor.dtype, shape, begin, end, count, ""))
    cursor = 0
    for item in sorted(descriptors, key=lambda t: (t.start, t.end, t.name)):
        require(item.start == cursor, "Payload overlap or hole")
        cursor = item.end
    require(cursor == len(payload), "Unindexed tensor payload")
    descriptors = [
        TensorDescriptor(
            t.name,
            t.dtype,
            t.shape,
            t.start,
            t.end,
            t.elements,
            hashlib.sha256(payload[t.start : t.end]).hexdigest(),
        )
        for t in descriptors
    ]
    by_name = {d.name: d for d in descriptors}
    for name, tensor in expected_by_name.items():
        item = by_name[name]
        _scan(payload[item.start : item.end], tensor)
    for left, right in expected.equal_pairs:
        a, b = by_name[left], by_name[right]
        require(payload[a.start : a.end] == payload[b.start : b.end], "Equal tensor bytes mismatch")
    ordered = tuple(sorted(descriptors, key=lambda t: t.name))
    semantic = [
        dict(name=t.name, dtype=t.dtype, shape=t.shape, data_sha256=t.data_sha256) for t in ordered
    ]
    return ValidatedTensorLeaf(
        "t9cpu-validated-tensor-bytes-v1",
        expected,
        layout_digest(expected),
        raw,
        len(raw),
        ref["sha256"],
        ordered,
        sha(b"t9cpu-tensor-semantic-v1\0" + canonical(semantic)),
    )
