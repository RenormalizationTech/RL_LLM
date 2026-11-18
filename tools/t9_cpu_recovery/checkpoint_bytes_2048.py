"""Stable-only complete2048 checkpoint byte evidence, never a restore capability."""

from dataclasses import dataclass, field

from tools.t9_cpu_recovery.contracts import (
    CHECKPOINT_BYTES,
    CHECKPOINT_FILES,
    JSON_BYTES,
    TENSOR_BYTES,
    canonical,
    file_ref,
    identifier,
    integer,
    object_ref,
    parse,
    require,
    sha,
    validate_manifest,
    validate_ref,
)
from tools.t9_cpu_recovery.leaf_contracts import named_layout
from tools.t9_cpu_recovery.profile_2048 import (
    FrozenProfile2048,
    owned_profile,
    validate_config_bytes2048,
)
from tools.t9_cpu_recovery.safetensors_bytes import validate_safetensors_bytes
from tools.t9_cpu_recovery.state_bytes_2048 import (
    FrozenState2048,
    owned_state,
    profile_context_record,
    state_context_sha256,
    validate_state_bytes2048,
)

PRISTINE_BASE = "38a022759a30f7f3ce76ebf42b833763e3ffe13ff5a771859f1fe54d3386f6ea"


def _reference(value):
    require(type(value) is tuple and len(value) == 3, "Immutable checkpoint2048 manifest ref")
    reference = dict(zip(("bytes", "sha256", "object_id"), value, strict=True))
    validate_ref(reference, object_ref=True)
    return reference


@dataclass(frozen=True, slots=True)
class FrozenCheckpoint2048:
    protocol: str
    expected_manifest_ref: tuple[int, str, str]
    run_id: str
    logical_step: int
    config_context: FrozenProfile2048
    state_context: FrozenState2048

    def __post_init__(self):
        require(
            type(self.protocol) is str and self.protocol == "t9cpu-checkpoint-context2048-v1",
            "Checkpoint2048 context version",
        )
        _reference(self.expected_manifest_ref)
        identifier(self.run_id)
        integer(self.logical_step, 0, 3)
        profile = owned_profile(self.config_context)
        state = owned_state(self.state_context)
        require(
            state.phase == "stable" and state.logical_step == self.logical_step,
            "Checkpoint2048 stable step required",
        )
        require(
            canonical(profile_context_record(profile))
            == canonical(profile_context_record(state.profile_context)),
            "Checkpoint2048 full profile context mismatch",
        )


def owned_checkpoint(context):
    require(type(context) is FrozenCheckpoint2048, "Exact2048 checkpoint context")
    reference = _reference(context.expected_manifest_ref)
    return FrozenCheckpoint2048(
        context.protocol,
        (reference["bytes"], reference["sha256"], reference["object_id"]),
        context.run_id,
        context.logical_step,
        owned_profile(context.config_context),
        owned_state(context.state_context),
    )


@dataclass(frozen=True, slots=True)
class CheckpointLeaf2048:
    name: str
    raw: bytes
    file_sha256: str


@dataclass(frozen=True, slots=True)
class ValidatedCheckpoint2048:
    protocol: str
    manifest_raw: bytes
    manifest_sha256: str
    object_id: str
    run_id: str
    logical_step: int
    leaves: tuple[CheckpointLeaf2048, ...]
    base_semantic_sha256: str
    adapter_semantic_sha256: str
    policy_snapshot_sha256: str
    state_context_sha256: str
    runtime_compatibility_unassessed: bool = field(default=True, init=False)
    graph_verification_unassessed: bool = field(default=True, init=False)
    G4_proof_verified: bool = field(default=False, init=False)
    restore_authorized: bool = field(default=False, init=False)
    training_authorized: bool = field(default=False, init=False)


def validate_checkpoint_bytes2048(manifest_raw, leaves, context):
    require(
        type(manifest_raw) is bytes and 0 < len(manifest_raw) <= JSON_BYTES,
        "Checkpoint2048 manifest byte bound",
    )
    require(type(leaves) is dict and len(leaves) == 8, "Exact eight2048 leaves")
    actual = leaves.copy()
    require(
        all(type(name) is str for name in actual) and set(actual) == CHECKPOINT_FILES,
        "Checkpoint2048 filenames",
    )
    total = len(manifest_raw)
    for name, raw in actual.items():
        limit = TENSOR_BYTES if name.endswith(".safetensors") else JSON_BYTES
        require(type(raw) is bytes and 0 < len(raw) <= limit, "Checkpoint2048 leaf byte bound")
        total += len(raw)
    require(total <= CHECKPOINT_BYTES, "Checkpoint2048 whole byte bound")
    # Trusted expected-context validation is not decoding any actual leaf.
    owned = owned_checkpoint(context)
    expected = _reference(owned.expected_manifest_ref)
    require(object_ref("checkpoint", manifest_raw) == expected, "Checkpoint2048 manifest identity")
    manifest = validate_manifest("checkpoint", parse(manifest_raw))
    require(canonical(manifest) == manifest_raw, "Canonical checkpoint2048 manifest")
    require(
        manifest["run_id"] == owned.run_id and manifest["logical_step"] == owned.logical_step,
        "Checkpoint2048 run/step",
    )
    # No actual config/state/tensor decoder can run until ALL8 actual hashes pass.
    for name in sorted(CHECKPOINT_FILES):
        require(file_ref(actual[name]) == manifest["files"][name], "Checkpoint2048 leaf identity")
    config = validate_config_bytes2048(
        actual["config.json"], manifest["files"]["config.json"], owned.config_context
    )
    base = validate_safetensors_bytes(
        actual["base.safetensors"], manifest["files"]["base.safetensors"], named_layout("base")
    )
    adapter = validate_safetensors_bytes(
        actual["adapter.safetensors"],
        manifest["files"]["adapter.safetensors"],
        named_layout("adapter"),
    )
    validate_safetensors_bytes(
        actual["optimizer.safetensors"],
        manifest["files"]["optimizer.safetensors"],
        named_layout("optimizer", logical_step=owned.logical_step),
    )
    for kind in ("optimizer", "scheduler", "rng", "cursor"):
        name = kind + ".json"
        validate_state_bytes2048(actual[name], manifest["files"][name], kind, owned.state_context)
    require(
        base.semantic_sha256 == PRISTINE_BASE
        and manifest["frozen_base_tensor_sha256"] == PRISTINE_BASE
        and manifest["reference_tensor_sha256"] == PRISTINE_BASE,
        "Checkpoint2048 base/reference",
    )
    policy = sha(
        b"t9cpu-policy-state-v1\0"
        + canonical(
            dict(
                config_sha256=config.file_sha256,
                base_tensor_sha256=base.semantic_sha256,
                adapter_tensor_sha256=adapter.semantic_sha256,
            )
        )
    )
    require(manifest["policy_snapshot_sha256"] == policy, "Checkpoint2048 policy identity")
    return ValidatedCheckpoint2048(
        "t9cpu-validated-static-checkpoint2048-v1",
        manifest_raw,
        expected["sha256"],
        expected["object_id"],
        owned.run_id,
        owned.logical_step,
        tuple(
            CheckpointLeaf2048(name, actual[name], manifest["files"][name]["sha256"])
            for name in sorted(CHECKPOINT_FILES)
        ),
        base.semantic_sha256,
        adapter.semantic_sha256,
        policy,
        state_context_sha256(owned.state_context),
    )
