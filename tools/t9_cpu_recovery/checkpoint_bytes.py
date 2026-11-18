"""Static checkpoint byte evidence, explicitly without graph or execution authority."""

from dataclasses import dataclass, field

from tools.t9_cpu_recovery.config_bytes import FrozenConfigContext, validate_config_bytes
from tools.t9_cpu_recovery.config_bytes import _own_context as own_config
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
from tools.t9_cpu_recovery.safetensors_bytes import validate_safetensors_bytes
from tools.t9_cpu_recovery.state_bytes import FrozenStateContext, validate_state_bytes
from tools.t9_cpu_recovery.state_bytes import _own_context as own_state

PRISTINE_BASE = "38a022759a30f7f3ce76ebf42b833763e3ffe13ff5a771859f1fe54d3386f6ea"


def _ref(value):
    require(type(value) is tuple and len(value) == 3, "Immutable manifest ref required")
    ref = dict(zip(("bytes", "sha256", "object_id"), value, strict=True))
    validate_ref(ref, object_ref=True)
    return ref


@dataclass(frozen=True, slots=True)
class FrozenCheckpointContext:
    protocol: str
    expected_manifest_ref: tuple[int, str, str]
    run_id: str
    logical_step: int
    config_context: FrozenConfigContext
    state_context: FrozenStateContext

    def __post_init__(self):
        require(
            type(self.protocol) is str and self.protocol == "t9cpu-checkpoint-context-v1",
            "Checkpoint context protocol",
        )
        _ref(self.expected_manifest_ref)
        identifier(self.run_id)
        integer(self.logical_step, 0, 3)
        own_config(self.config_context)
        state = own_state(self.state_context)
        require(state.logical_step == self.logical_step, "Checkpoint/state step mismatch")
        require(
            state.torch_rng_bytes == state.sampler_rng_bytes == 5056,
            "Fixed CPU RNG length pins required",
        )


def _own_context(context):
    require(type(context) is FrozenCheckpointContext, "Exact checkpoint context required")
    # Ref elements are strict immutable scalars, nested contexts get private fresh copies.
    ref = _ref(context.expected_manifest_ref)
    return FrozenCheckpointContext(
        context.protocol,
        (ref["bytes"], ref["sha256"], ref["object_id"]),
        context.run_id,
        context.logical_step,
        own_config(context.config_context),
        own_state(context.state_context),
    )


@dataclass(frozen=True, slots=True)
class CheckpointLeafBytes:
    name: str
    raw: bytes
    file_sha256: str


@dataclass(frozen=True, slots=True)
class ValidatedCheckpointBytes:
    protocol: str
    manifest_raw: bytes
    manifest_sha256: str
    object_id: str
    run_id: str
    logical_step: int
    leaves: tuple[CheckpointLeafBytes, ...]
    base_semantic_sha256: str
    adapter_semantic_sha256: str
    policy_snapshot_sha256: str
    runtime_compatibility_unassessed: bool = field(default=True, init=False)
    graph_verification_unassessed: bool = field(default=True, init=False)
    G4_proof_verified: bool = field(default=False, init=False)
    restore_authorized: bool = field(default=False, init=False)
    training_authorized: bool = field(default=False, init=False)


def validate_checkpoint_bytes(manifest_raw, leaves, context):
    """Validate a whole static packet; unresolved graph nodes remain unresolved."""
    require(
        type(manifest_raw) is bytes and 0 < len(manifest_raw) <= JSON_BYTES, "Manifest byte bound"
    )
    require(type(leaves) is dict and len(leaves) == 8, "Exact eight leaf mapping required")
    owned_leaves = leaves.copy()
    require(all(type(k) is str for k in owned_leaves), "Literal filename strings required")
    require(set(owned_leaves) == CHECKPOINT_FILES, "Checkpoint filename set")
    total = len(manifest_raw)
    for name, raw in owned_leaves.items():
        limit = TENSOR_BYTES if name.endswith(".safetensors") else JSON_BYTES
        require(type(raw) is bytes and 0 < len(raw) <= limit, "Leaf byte bound")
        total += len(raw)
    require(total <= CHECKPOINT_BYTES, "Whole checkpoint byte bound")
    owned = _own_context(context)
    expected = _ref(owned.expected_manifest_ref)
    require(object_ref("checkpoint", manifest_raw) == expected, "Manifest identity mismatch")
    manifest = validate_manifest("checkpoint", parse(manifest_raw))
    require(canonical(manifest) == manifest_raw, "Canonical checkpoint manifest required")
    require(
        manifest["run_id"] == owned.run_id and manifest["logical_step"] == owned.logical_step,
        "Checkpoint run/step binding",
    )
    # All actual leaf hashes pass before any actual leaf is decoded or scanned.
    for name in sorted(CHECKPOINT_FILES):
        require(file_ref(owned_leaves[name]) == manifest["files"][name], "Leaf identity mismatch")
    config = validate_config_bytes(
        owned_leaves["config.json"], manifest["files"]["config.json"], owned.config_context
    )
    base = validate_safetensors_bytes(
        owned_leaves["base.safetensors"],
        manifest["files"]["base.safetensors"],
        named_layout("base"),
    )
    adapter = validate_safetensors_bytes(
        owned_leaves["adapter.safetensors"],
        manifest["files"]["adapter.safetensors"],
        named_layout("adapter"),
    )
    validate_safetensors_bytes(
        owned_leaves["optimizer.safetensors"],
        manifest["files"]["optimizer.safetensors"],
        named_layout("optimizer", logical_step=owned.logical_step),
    )
    for kind in ("optimizer", "scheduler", "rng", "cursor"):
        name = kind + ".json"
        validate_state_bytes(owned_leaves[name], manifest["files"][name], kind, owned.state_context)
    require(base.semantic_sha256 == PRISTINE_BASE, "Fixed pristine base identity")
    require(
        manifest["frozen_base_tensor_sha256"] == PRISTINE_BASE
        and manifest["reference_tensor_sha256"] == PRISTINE_BASE,
        "Base/reference binding",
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
    require(manifest["policy_snapshot_sha256"] == policy, "Policy identity mismatch")
    return ValidatedCheckpointBytes(
        "t9cpu-validated-static-checkpoint-v1",
        manifest_raw,
        expected["sha256"],
        expected["object_id"],
        owned.run_id,
        owned.logical_step,
        tuple(
            CheckpointLeafBytes(name, owned_leaves[name], manifest["files"][name]["sha256"])
            for name in sorted(CHECKPOINT_FILES)
        ),
        base.semantic_sha256,
        adapter.semantic_sha256,
        policy,
    )
