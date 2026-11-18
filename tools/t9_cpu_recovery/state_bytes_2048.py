"""Explicit stable/reserved2048 state syntax; no native imports, IO or restore authority."""

from dataclasses import dataclass, field

from tools.t9_cpu_recovery.contracts import (
    JSON_BYTES,
    canonical,
    file_ref,
    integer,
    record,
    require,
    sha,
    validate_ref,
)
from tools.t9_cpu_recovery.profile_2048 import (
    FrozenProfile2048,
    owned_profile,
    profile_context_sha256,
)
from tools.t9_cpu_recovery.state_bytes import _array, _decode, _hex, _optimizer, _scheduler

CURSOR_FIELDS = (
    "next_update_index selection_cursor rollout_calls scripted_provider_calls "
    "trainer_global_step trainer_private_step num_input_tokens_seen scheduler_steps optimizer_steps"
).split()
MECHANICS_REUSE_PINS = (
    (
        "tools/t9_cpu_recovery/state_bytes.py",
        "740ecaf8d84a2a0984a37975d675419cd602229b36c60cdd2c6426c6a48a33d8",
    ),
    (
        "tools/t9_cpu_recovery/contracts.py",
        "d5de3feffcb97a5d1d67923f9863e0cea84cbcfd61b6f6275934983142e68296",
    ),
)


def _phase(phase, logical_step):
    require(type(phase) is str and phase in ("stable", "rollout_reserved"), "State2048 phase")
    integer(logical_step, 0, 3 if phase == "stable" else 2)


def profile_context_record(context):
    owned = owned_profile(context)
    return dict(
        protocol=owned.protocol,
        mode=owned.mode,
        K=owned.K,
        source_sha256=dict(owned.source_pins),
        runtime_sha256=dict(owned.runtime_pins),
    )


def _prefix_v3(value, kind, fields):
    record(value, "schema_version kind " + fields)
    require(
        type(value["schema_version"]) is int and value["schema_version"] == 3,
        "State2048 schema version",
    )
    require(
        type(value["kind"]) is str and value["kind"] == "t9cpu_" + kind + "_v3", "State2048 kind"
    )


def _cursor(value, phase, logical_step, profile):
    _phase(phase, logical_step)
    owned = owned_profile(profile)
    _prefix_v3(value, "cursor", " ".join(CURSOR_FIELDS))
    for name in CURSOR_FIELDS:
        integer(value[name], 0, 100000)
    for name in (
        "next_update_index",
        "selection_cursor",
        "trainer_global_step",
        "trainer_private_step",
        "optimizer_steps",
        "scheduler_steps",
    ):
        require(value[name] == logical_step, "State2048 stable parent counter")
    events = logical_step + int(phase == "rollout_reserved")
    require(value["rollout_calls"] == events, "State2048 complete batch event count")
    require(
        value["scripted_provider_calls"] == (events if owned.mode == "scripted" else 0),
        "State2048 provider event count",
    )
    if logical_step == 0:
        require(value["num_input_tokens_seen"] == 0, "State2048 genesis committed tokens")
    # For s>0 the expected committed token count is externally supplied. Only a
    # later graph verifier can derive it from actual original masks; no B*4*s rule.


@dataclass(frozen=True, slots=True)
class FrozenState2048:
    protocol: str
    phase: str
    logical_step: int
    profile_context: FrozenProfile2048
    expected_cursor: bytes

    def __post_init__(self):
        require(
            type(self.protocol) is str and self.protocol == "t9cpu-state-context2048-v1",
            "State2048 context version",
        )
        _phase(self.phase, self.logical_step)
        profile = owned_profile(self.profile_context)
        require(
            type(self.expected_cursor) is bytes and 0 < len(self.expected_cursor) <= 4096,
            "State2048 expected cursor bound",
        )
        _cursor(_decode(self.expected_cursor), self.phase, self.logical_step, profile)


def owned_state(context):
    require(type(context) is FrozenState2048, "Exact2048 state context")
    return FrozenState2048(
        context.protocol,
        context.phase,
        context.logical_step,
        owned_profile(context.profile_context),
        context.expected_cursor,
    )


def state_context_record(context):
    owned = owned_state(context)
    return dict(
        protocol=owned.protocol,
        phase=owned.phase,
        logical_step=owned.logical_step,
        profile_context=profile_context_record(owned.profile_context),
        expected_cursor=_decode(owned.expected_cursor),
    )


def state_context_sha256(context):
    return sha(b"t9cpu-state-context2048-v1\0" + canonical(state_context_record(context)))


def _rng(value):
    _prefix_v3(value, "rng", "python numpy torch_cpu selection explicit_generators")
    python = value["python"]
    record(python, "version mt_state gauss_hex_or_null")
    integer(python["version"], 3, 3)
    _array(python["mt_state"], 625)
    for item in python["mt_state"][:624]:
        integer(item, 0, 2**32 - 1)
    integer(python["mt_state"][624], 0, 624)
    if python["gauss_hex_or_null"] is not None:
        _hex(python["gauss_hex_or_null"])
    numpy = value["numpy"]
    record(numpy, "algorithm keys position has_gauss cached_gauss_hex")
    require(type(numpy["algorithm"]) is str and numpy["algorithm"] == "MT19937", "NumPy algorithm")
    _array(numpy["keys"], 624)
    for item in numpy["keys"]:
        integer(item, 0, 2**32 - 1)
    integer(numpy["position"], 0, 624)
    integer(numpy["has_gauss"], 0, 1)
    _hex(numpy["cached_gauss_hex"])
    torch = value["torch_cpu"]
    record(torch, "device state_u8")
    require(type(torch["device"]) is str and torch["device"] == "cpu", "Torch CPU device")
    _array(torch["state_u8"], 5056)
    for item in torch["state_u8"]:
        integer(item, 0, 255)
    selection = value["selection"]
    record(selection, "mode shuffle rng_role generator_state seed_consumed")
    require(
        type(selection["mode"]) is str
        and selection["mode"] == "fixed_indexed"
        and selection["shuffle"] is False
        and type(selection["rng_role"]) is str
        and selection["rng_role"] == "none"
        and selection["generator_state"] is None
        and selection["seed_consumed"] is False,
        "Explicit no-selection-RNG roles",
    )
    require(
        type(value["explicit_generators"]) is list and not value["explicit_generators"],
        "Explicit generator list must be empty",
    )


@dataclass(frozen=True, slots=True)
class ValidatedState2048:
    protocol: str
    kind: str
    raw: bytes
    canonical_bytes: bytes
    file_bytes: int
    file_sha256: str
    context_sha256: str
    profile_context_sha256: str
    logical_step: int
    phase: str
    rng_length_constraints_checked: bool
    runtime_compatibility_unassessed: bool = field(default=True, init=False)
    graph_verification_unassessed: bool = field(default=True, init=False)
    restore_authorized: bool = field(default=False, init=False)
    training_authorized: bool = field(default=False, init=False)
    G4_proof_verified: bool = field(default=False, init=False)


def validate_state_bytes2048(raw, expected_file_ref, kind, context):
    require(type(raw) is bytes and 0 < len(raw) <= JSON_BYTES, "State2048 byte bound")
    require(type(expected_file_ref) is dict, "State2048 file reference")
    reference = expected_file_ref.copy()
    validate_ref(reference, limit=JSON_BYTES)
    require(file_ref(raw) == reference, "State2048 raw identity")
    require(
        type(kind) is str and kind in ("rng", "cursor", "optimizer", "scheduler"), "State2048 kind"
    )
    owned = owned_state(context)
    value = _decode(raw)
    if kind == "optimizer":
        _optimizer(value, owned.logical_step)
    elif kind == "scheduler":
        _scheduler(value, owned.logical_step)
    elif kind == "rng":
        _rng(value)
    else:
        _cursor(value, owned.phase, owned.logical_step, owned.profile_context)
        require(raw == owned.expected_cursor, "State2048 cursor expectation")
    return ValidatedState2048(
        "t9cpu-validated-state-bytes2048-v1",
        kind,
        raw,
        canonical(value),
        len(raw),
        reference["sha256"],
        state_context_sha256(owned),
        profile_context_sha256(owned.profile_context),
        owned.logical_step,
        owned.phase,
        kind == "rng",
    )
