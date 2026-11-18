"""Closed CPU checkpoint state bytes, without native objects or restoration."""

import math
from dataclasses import dataclass, field

from tools.t9_cpu_recovery.contracts import (
    JSON_BYTES,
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
from tools.t9_cpu_recovery.leaf_contracts import ADAPTER

CURSOR_COUNTERS = tuple(
    (
        "next_update_index data_cursor sampler_cursor rollout_calls scripted_provider_calls "
        "trainer_global_step trainer_private_step num_input_tokens_seen "
        "scheduler_steps optimizer_steps"
    ).split()
)
KINDS = ("optimizer", "scheduler", "rng", "cursor")


def _decode(raw):
    require(type(raw) is bytes and 0 < len(raw) <= JSON_BYTES, "JSON byte bound")
    try:
        text = raw.decode("utf-8")
    except UnicodeError as exc:
        raise ContractError("JSON encoding") from exc
    depth, digits, objects, quoted, escaped, string_bytes = 0, 0, 0, False, False, 0
    for ch in text:
        if quoted:
            string_bytes += 1
            require(string_bytes <= 1537, "JSON string lexical bound")
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
        elif ch == '"':
            quoted, digits, string_bytes = True, 0, 0
        elif ch in "[{":
            depth += 1
            objects += ch == "{"
            require(depth <= 12 and objects <= 256, "JSON structural bound")
            digits = 0
        elif ch in "]}":
            depth -= 1
            digits = 0
        elif ch in "0123456789":
            digits += 1
            require(digits <= 20, "Integer lexical bound")
        else:
            digits = 0
    value = parse(raw)
    _bounds(value)
    require(type(value) is dict and canonical(value) == raw, "Canonical JSON object required")
    return value


def _bounds(value):
    if type(value) is dict:
        for k, v in value.items():
            require(len(k) <= 256, "JSON key bound")
            _bounds(v)
    elif type(value) is list:
        require(len(value) <= 16384, "JSON array bound")
        for item in value:
            _bounds(item)
    elif type(value) is str:
        require(len(value) <= 256, "JSON string bound")


def _prefix(value, kind, fields):
    record(value, "schema_version kind " + fields)
    require(
        type(value["schema_version"]) is int and value["schema_version"] == 2,
        "State schema version",
    )
    require(
        type(value["kind"]) is str and value["kind"] == f"t9cpu_{kind}_v2", "State kind mismatch"
    )


def _hex(value):
    require(type(value) is str and 0 < len(value) <= 64, "Canonical float hex required")
    try:
        number = float.fromhex(value)
    except (ValueError, OverflowError) as exc:
        raise ContractError("Invalid float hex") from exc
    require(math.isfinite(number) and number.hex() == value, "Noncanonical finite float hex")
    return number


def _fixed_hex(value, expected):
    _hex(value)
    require(value == expected.hex(), "Frozen floating value mismatch")


def _array(value, size):
    require(type(value) is list and len(value) == size, "State array length")


def _lr(step):
    result = 0.003
    for _ in range(step):
        result *= 0.8
    return result


def _cursor(value, step):
    _prefix(value, "cursor", " ".join(CURSOR_COUNTERS))
    for k in CURSOR_COUNTERS:
        integer(value[k], 0, 100000)
    for k in ("next_update_index", "trainer_global_step", "scheduler_steps", "optimizer_steps"):
        require(value[k] == step, "Stable checkpoint step mismatch")


@dataclass(frozen=True, slots=True)
class FrozenStateContext:
    protocol: str
    logical_step: int
    expected_cursor: bytes
    torch_rng_bytes: int | None = None
    sampler_rng_bytes: int | None = None

    def __post_init__(self):
        require(
            type(self.protocol) is str and self.protocol == "t9cpu-state-context-v1",
            "State context protocol",
        )
        integer(self.logical_step, 0, 3)
        require(
            type(self.expected_cursor) is bytes and 0 < len(self.expected_cursor) <= 4096,
            "Expected cursor byte bound",
        )
        _cursor(_decode(self.expected_cursor), self.logical_step)
        for length in (self.torch_rng_bytes, self.sampler_rng_bytes):
            if length is not None:
                integer(length, 1, 16384)


def _own_context(context):
    require(type(context) is FrozenStateContext, "Exact state context required")
    return FrozenStateContext(
        context.protocol,
        context.logical_step,
        context.expected_cursor,
        context.torch_rng_bytes,
        context.sampler_rng_bytes,
    )


def _context_digest(context):
    return sha(
        b"t9cpu-state-context-v1\0"
        + canonical(
            {
                "protocol": context.protocol,
                "logical_step": context.logical_step,
                "expected_cursor": _decode(context.expected_cursor),
                "torch_rng_bytes": context.torch_rng_bytes,
                "sampler_rng_bytes": context.sampler_rng_bytes,
            }
        )
    )


def _optimizer(value, step):
    _prefix(value, "optimizer", "param_names step_count group")
    require(
        type(value["param_names"]) is list and value["param_names"] == [n for n, _ in ADAPTER],
        "Optimizer parameter order",
    )
    integer(value["step_count"], 0, 3)
    require(value["step_count"] == step, "Optimizer step mismatch")
    group = value["group"]
    record(
        group,
        "lr_hex initial_lr_hex betas_hex eps_hex weight_decay_hex amsgrad foreach fused "
        "maximize capturable differentiable decoupled_weight_decay",
    )
    for k, expected in (
        ("lr_hex", _lr(step)),
        ("initial_lr_hex", 0.003),
        ("eps_hex", 1e-8),
        ("weight_decay_hex", 0.0),
    ):
        _fixed_hex(group[k], expected)
    _array(group["betas_hex"], 2)
    for item, expected in zip(group["betas_hex"], (0.9, 0.999), strict=True):
        _fixed_hex(item, expected)
    for k in ("amsgrad", "foreach", "fused", "maximize", "capturable", "differentiable"):
        require(group[k] is False, "Unsupported optimizer flag")
    require(group["decoupled_weight_decay"] is True, "AdamW decay flag")


def _scheduler(value, step):
    _prefix(
        value,
        "scheduler",
        "step_size gamma_hex base_lrs_hex last_epoch _step_count "
        "_is_initial _get_lr_called_within_step _last_lr_hex",
    )
    for key, expected in (("step_size", 1), ("last_epoch", step), ("_step_count", step + 1)):
        integer(value[key], 0, 4)
        require(value[key] == expected, "Scheduler counter mismatch")
    _fixed_hex(value["gamma_hex"], 0.8)
    for key, expected in (("base_lrs_hex", 0.003), ("_last_lr_hex", _lr(step))):
        _array(value[key], 1)
        _fixed_hex(value[key][0], expected)
    require(
        value["_is_initial"] is False and value["_get_lr_called_within_step"] is False,
        "Unstable scheduler state",
    )


def _rng(value, context):
    _prefix(value, "rng", "python numpy torch_cpu sampler_torch_cpu")
    p = value["python"]
    record(p, "version mt_state gauss_hex_or_null")
    integer(p["version"], 3, 3)
    _array(p["mt_state"], 625)
    for item in p["mt_state"][:624]:
        integer(item, 0, 2**32 - 1)
    integer(p["mt_state"][624], 0, 624)
    if p["gauss_hex_or_null"] is not None:
        _hex(p["gauss_hex_or_null"])
    n = value["numpy"]
    record(n, "algorithm keys position has_gauss cached_gauss_hex")
    require(type(n["algorithm"]) is str and n["algorithm"] == "MT19937", "NumPy algorithm")
    _array(n["keys"], 624)
    for item in n["keys"]:
        integer(item, 0, 2**32 - 1)
    integer(n["position"], 0, 624)
    integer(n["has_gauss"], 0, 1)
    _hex(n["cached_gauss_hex"])
    for key, length in (
        ("torch_cpu", context.torch_rng_bytes),
        ("sampler_torch_cpu", context.sampler_rng_bytes),
    ):
        t = value[key]
        record(t, "device state_u8")
        require(type(t["device"]) is str and t["device"] == "cpu", "RNG device")
        require(
            type(t["state_u8"]) is list and 1 <= len(t["state_u8"]) <= 16384,
            "RNG byte length bound",
        )
        if length is not None:
            require(len(t["state_u8"]) == length, "RNG byte length pin mismatch")
        for item in t["state_u8"]:
            integer(item, 0, 255)


@dataclass(frozen=True, slots=True)
class ValidatedStateLeaf:
    protocol: str
    kind: str
    raw: bytes
    canonical_bytes: bytes
    file_bytes: int
    file_sha256: str
    context_sha256: str
    logical_step: int
    rng_length_constraints_checked: bool
    runtime_compatibility_unassessed: bool = field(default=True, init=False)
    restore_authorized: bool = field(default=False, init=False)
    training_authorized: bool = field(default=False, init=False)
    G4_proof_verified: bool = field(default=False, init=False)


def validate_state_bytes(raw, expected_file_ref, kind, context):
    """Bind a static schema check to immutable bytes and an independently supplied context."""
    require(type(raw) is bytes and 0 < len(raw) <= JSON_BYTES, "State byte bound")
    require(
        type(expected_file_ref) is dict and len(expected_file_ref) == 2,
        "Expected file reference required",
    )
    ref = expected_file_ref.copy()
    validate_ref(ref, limit=JSON_BYTES)
    require(file_ref(raw) == ref, "State file identity mismatch")
    require(type(kind) is str and kind in KINDS, "Unsupported state kind")
    owned = _own_context(context)
    value = _decode(raw)
    if kind == "optimizer":
        _optimizer(value, owned.logical_step)
    elif kind == "scheduler":
        _scheduler(value, owned.logical_step)
    elif kind == "rng":
        _rng(value, owned)
    else:
        _cursor(value, owned.logical_step)
        require(raw == owned.expected_cursor, "Cursor expectation mismatch")
    return ValidatedStateLeaf(
        "t9cpu-validated-state-bytes-v1",
        kind,
        raw,
        canonical(value),
        len(raw),
        ref["sha256"],
        _context_digest(owned),
        owned.logical_step,
        kind == "rng" and owned.torch_rng_bytes is not None and owned.sampler_rng_bytes is not None,
    )
