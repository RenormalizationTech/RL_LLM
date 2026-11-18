"""Owned in-memory T1a packets. Byte evidence grants no runtime authority."""

from dataclasses import dataclass, fields

from tools.t9_cpu_recovery.contracts import (
    MANIFEST_NAMES,
    ContractError,
    canonical,
    file_ref,
    identifier,
    parse,
    sha,
    validate_ref,
)
from tools.t9_cpu_recovery.profile_2048 import FrozenProfile2048, owned_profile
from tools.t9_cpu_recovery.state_bytes_2048 import profile_context_record

LIMITS = tuple(
    sorted(
        dict(
            cooperative_wall_seconds_max=10,
            graph_depth_max=32,
            inspector_logical_input_bytes_max=16777216,
            operations_max=1000000,
            published_nodes_max=64,
        ).items()
    )
)
KINDS = tuple(MANIFEST_NAMES)
CONTEXT_PROTOCOL = "t9cpu-t1a-inspection-context2048-v1"
VIEW_PROTOCOL = "t9cpu-t1a-static-view2048-v1"
BINDINGS_PROTOCOL = "t9cpu-t1a-static-bindings2048-v1"
DOMAINS = {
    "context": b"t9cpu-t1a-context2048-v1\0",
    "inventory": b"t9cpu-t1a-inventory2048-v1\0",
    "view": b"t9cpu-t1a-view2048-v1\0",
}


class InspectionContractError(ContractError):
    """Invalid trusted carrier/context, never a candidate grade or static view."""


def check(condition, reason):
    if not condition:
        raise InspectionContractError(reason)


def ref_wire(value):
    check(type(value) is tuple and len(value) == 3, "Object reference tuple")
    result = dict(zip(("bytes", "sha256", "object_id"), value, strict=True))
    try:
        validate_ref(result, object_ref=True)
    except ContractError as exc:
        raise InspectionContractError("Object reference primitives") from exc
    return result


def ref_tuple(value):
    return tuple(value[k] for k in ("bytes", "sha256", "object_id"))


def _label(value, *, nullable=False):
    if value is None and nullable:
        return
    check(type(value) is str and 0 < len(value) <= 128 and value.isascii(), "ASCII label")


def _pairs(value):
    check(type(value) is tuple, "Immutable leaf tuple")
    names = []
    for item in value:
        check(type(item) is tuple and len(item) == 2, "Immutable leaf pair")
        name, raw = item
        check(
            type(name) is str
            and 1 <= len(name) <= 160
            and name.isascii()
            and name not in (".", "..")
            and not any(c in name for c in "/\\\0"),
            "Flat leaf filename",
        )
        check(type(raw) is bytes, "Exact immutable leaf bytes")
        names.append(name)
    check(names == sorted(set(names)), "Sorted unique leaf names")
    return tuple((name, raw) for name, raw in value)


@dataclass(frozen=True, slots=True)
class ApprovedPublicInput2048:
    task_json_utf8: bytes
    prompt_utf8: bytes
    answer_contract_json_utf8: bytes
    example_id: str
    purpose: str
    partition: str | None
    development_role: str | None

    def __post_init__(self):
        for name in ("task_json_utf8", "prompt_utf8", "answer_contract_json_utf8"):
            value = getattr(self, name)
            check(type(value) is bytes and 0 < len(value) <= 1048576, "Approved byte bound")
        _label(self.example_id)
        _label(self.purpose)
        _label(self.partition, nullable=True)
        _label(self.development_role, nullable=True)
        try:
            task = canonical_record(self.task_json_utf8)
            contract = canonical_record(self.answer_contract_json_utf8)
            prompt = self.prompt_utf8.decode("utf-8")
            check(type(task) is dict and type(contract) is dict, "Approved object bytes")
            for name, expected in (
                ("example_id", self.example_id),
                ("prompt", prompt),
                ("answer_contract", contract),
                ("purpose", self.purpose),
                ("partition", self.partition),
                ("development_role", self.development_role),
            ):
                check(
                    name in task and canonical(task[name]) == canonical(expected),
                    "Approved primitive binding",
                )
        except (ContractError, UnicodeError) as exc:
            raise InspectionContractError("Approved canonical public binding") from exc

    def to_wire(self):
        value = owned_public(self)
        return dict(
            task_json_ref=file_ref(value.task_json_utf8),
            prompt_utf8_ref=file_ref(value.prompt_utf8),
            answer_contract_json_ref=file_ref(value.answer_contract_json_utf8),
            example_id=value.example_id,
            purpose=value.purpose,
            partition=value.partition,
            development_role=value.development_role,
        )


def owned_public(value):
    check(type(value) is ApprovedPublicInput2048, "Exact approved public carrier")
    return ApprovedPublicInput2048(*(getattr(value, f.name) for f in fields(value)))


@dataclass(frozen=True, slots=True)
class FrozenInspectionContext2048:
    protocol: str
    run_id: str
    expected_genesis_ref: tuple[int, str, str]
    profile_context: FrozenProfile2048
    approved_public_inputs: tuple[ApprovedPublicInput2048, ...]
    selection_schedule: tuple[int, ...]
    focus_update_index: int | None
    limits: tuple[tuple[str, int], ...] = LIMITS

    def __post_init__(self):
        check(type(self.protocol) is str and self.protocol == CONTEXT_PROTOCOL, "Context protocol")
        try:
            identifier(self.run_id)
        except ContractError as exc:
            raise InspectionContractError("Run identifier") from exc
        check(len(self.run_id) <= 64, "Run identifier bound")
        ref_wire(self.expected_genesis_ref)
        try:
            profile = owned_profile(self.profile_context)
        except ContractError as exc:
            raise InspectionContractError("Profile context") from exc
        check(
            type(self.approved_public_inputs) is tuple
            and 1 <= len(self.approved_public_inputs) <= 64,
            "Approved inputs tuple bound",
        )
        approved = tuple(owned_public(v) for v in self.approved_public_inputs)
        check(
            type(self.selection_schedule) is tuple
            and len(self.selection_schedule) == 3
            and all(type(v) is int and v == 0 for v in self.selection_schedule),
            "Fixed schedule",
        )
        check(
            self.focus_update_index is None
            or type(self.focus_update_index) is int
            and 1 <= self.focus_update_index <= 3,
            "Focus index",
        )
        check(
            type(self.limits) is tuple
            and len(self.limits) == len(LIMITS)
            and all(
                type(x) is tuple and len(x) == 2 and type(x[0]) is str and type(x[1]) is int
                for x in self.limits
            )
            and self.limits == LIMITS,
            "Fixed runtime limits",
        )
        object.__setattr__(self, "profile_context", profile)
        object.__setattr__(self, "approved_public_inputs", approved)

    def to_wire(self):
        c = owned_context(self)
        return dict(
            protocol=c.protocol,
            run_id=c.run_id,
            expected_genesis_ref=ref_wire(c.expected_genesis_ref),
            profile_context=profile_context_record(c.profile_context),
            approved_public_inputs=[p.to_wire() for p in c.approved_public_inputs],
            selection_schedule=list(c.selection_schedule),
            focus_update_index=c.focus_update_index,
            limits=dict(c.limits),
        )


def owned_context(value):
    check(type(value) is FrozenInspectionContext2048, "Exact inspection context")
    return FrozenInspectionContext2048(*(getattr(value, f.name) for f in fields(value)))


@dataclass(frozen=True, slots=True)
class NodeBytes2048:
    kind: str
    manifest_ref: tuple[int, str, str]
    manifest_raw: bytes
    leaves: tuple[tuple[str, bytes], ...]

    def __post_init__(self):
        check(type(self.kind) is str and self.kind in KINDS, "Declared node kind")
        ref_wire(self.manifest_ref)
        check(type(self.manifest_raw) is bytes, "Exact manifest bytes")
        object.__setattr__(self, "leaves", _pairs(self.leaves))

    def to_wire(self):
        n = owned_node(self)
        return dict(
            kind=n.kind,
            claimed_manifest_ref=ref_wire(n.manifest_ref),
            manifest_raw_ref=file_ref(n.manifest_raw),
            leaves=[dict(name=k, raw_ref=file_ref(v)) for k, v in n.leaves],
        )


def owned_node(value):
    check(type(value) is NodeBytes2048, "Exact node carrier")
    return NodeBytes2048(value.kind, value.manifest_ref, value.manifest_raw, value.leaves)


@dataclass(frozen=True, slots=True)
class GenerationIntentBytes2048:
    intent_raw: bytes
    pre_generation_rng_raw: bytes | None

    def __post_init__(self):
        check(type(self.intent_raw) is bytes, "Exact generation intent bytes")
        check(
            self.pre_generation_rng_raw is None or type(self.pre_generation_rng_raw) is bytes,
            "Exact intent RNG bytes or missing",
        )

    def to_wire(self):
        value = owned_intent(self)
        return dict(
            intent_raw_ref=file_ref(value.intent_raw),
            pre_generation_rng_raw_ref=(
                None
                if value.pre_generation_rng_raw is None
                else file_ref(value.pre_generation_rng_raw)
            ),
        )


def owned_intent(value):
    check(type(value) is GenerationIntentBytes2048, "Exact generation intent carrier")
    return GenerationIntentBytes2048(value.intent_raw, value.pre_generation_rng_raw)


@dataclass(frozen=True, slots=True)
class InspectionInventory2048:
    published_nodes: tuple[NodeBytes2048, ...]
    generation_intent: GenerationIntentBytes2048 | None = None
    partial_artifacts: tuple[tuple[str, bytes], ...] = ()

    def __post_init__(self):
        check(type(self.published_nodes) is tuple, "Immutable published nodes")
        nodes = tuple(owned_node(n) for n in self.published_nodes)
        keys = [(n.kind, n.manifest_ref[2]) for n in nodes]
        check(keys == sorted(set(keys)), "Sorted unique published nodes")
        intent = None if self.generation_intent is None else owned_intent(self.generation_intent)
        object.__setattr__(self, "published_nodes", nodes)
        object.__setattr__(self, "generation_intent", intent)
        object.__setattr__(self, "partial_artifacts", _pairs(self.partial_artifacts))

    def to_wire(self):
        value = owned_inventory(self)
        return dict(
            published_nodes=[n.to_wire() for n in value.published_nodes],
            generation_intent=None
            if value.generation_intent is None
            else value.generation_intent.to_wire(),
            partial_artifacts=[
                dict(name=k, raw_ref=file_ref(v)) for k, v in value.partial_artifacts
            ],
        )


def owned_inventory(value):
    check(type(value) is InspectionInventory2048, "Exact inventory")
    return InspectionInventory2048(
        value.published_nodes, value.generation_intent, value.partial_artifacts
    )


STATUSES = (
    "STATIC_TIP",
    "STOP_INCOMPLETE_GENERATION",
    "NEEDS_PREPARATION",
    "NEEDS_PROOF_T1B",
    "INTEGRITY_ERROR",
    "UNAVAILABLE",
)
REASONS = (
    "NO_ACTIVE_ORIGINAL",
    "NO_COMPLETE_CORE",
    "COMPLETE_CORE_NEEDS_PREPARATION",
    "OPAQUE_G4_UNATTESTED",
    "COMMITTED_CHAIN_UNATTESTED",
    "LEAF_IDENTITY",
    "NODE_IDENTITY",
    "NODE_SCHEMA",
    "GRAPH_MISSING",
    "GRAPH_LINK",
    "COMMIT_CONFLICT",
    "CHECKPOINT_SEMANTICS",
    "ORIGINAL_BINDING",
    "TENSOR_SEMANTICS",
    "BUDGET_EXHAUSTED",
)


@dataclass(frozen=True, slots=True)
class StaticView2048:
    status: str
    reason: str
    original_stage: str
    tip_logical_step: int | None = None
    tip_committed_tokens: int | None = None
    B: int | None = None
    P: int | None = None
    C: int | None = None
    focus_token_delta: int | None = None
    complete_core: bool = False
    static_checks_complete: bool = False
    schema_version: int = 1
    protocol: str = VIEW_PROTOCOL
    G4_structure_verified: bool = False
    G4_proof_verified: bool = False
    restore_authorized: bool = False
    training_authorized: bool = False
    runtime_compatibility_unassessed: bool = True
    publication_durability_unassessed: bool = True

    def __post_init__(self):
        check(
            type(self.schema_version) is int
            and self.schema_version == 1
            and type(self.protocol) is str
            and self.protocol == VIEW_PROTOCOL,
            "View version",
        )
        check(
            type(self.status) is str
            and self.status in STATUSES
            and type(self.reason) is str
            and self.reason in REASONS,
            "View state",
        )
        check(
            type(self.original_stage) is str
            and self.original_stage
            in (
                "none",
                "intent_only",
                "partial_rollout",
                "complete_core",
                "prepared",
                "step_intent",
                "uncommitted_post",
                "committed",
                "corrupt",
                "unavailable",
            ),
            "View original stage",
        )
        for name in (
            "G4_structure_verified",
            "G4_proof_verified",
            "restore_authorized",
            "training_authorized",
        ):
            check(getattr(self, name) is False, "No authority flags")
        for name in ("runtime_compatibility_unassessed", "publication_durability_unassessed"):
            check(getattr(self, name) is True, "Unassessed flags")
        check(
            type(self.complete_core) is bool and type(self.static_checks_complete) is bool,
            "Strict view flags",
        )
        for name, maximum in (
            ("tip_logical_step", 3),
            ("tip_committed_tokens", 100000),
            ("B", 8),
            ("P", 2048),
            ("C", 256),
            ("focus_token_delta", 100000),
        ):
            v = getattr(self, name)
            check(v is None or type(v) is int and 0 <= v <= maximum, "View counters")
        if self.status in ("INTEGRITY_ERROR", "UNAVAILABLE"):
            check(
                not self.complete_core
                and not self.static_checks_complete
                and all(
                    getattr(self, n) is None
                    for n in (
                        "tip_logical_step",
                        "tip_committed_tokens",
                        "B",
                        "P",
                        "C",
                        "focus_token_delta",
                    )
                ),
                "Redacted failure view",
            )

    def to_wire(self):
        value = StaticView2048(*(getattr(self, f.name) for f in fields(self)))
        return {f.name: getattr(value, f.name) for f in fields(value)}

    def canonical_bytes(self):
        return canonical(self.to_wire())


@dataclass(frozen=True, slots=True)
class StaticBindings2048:
    context_sha256: str | None
    inventory_sha256: str | None
    view_sha256: str
    visited_object_refs: tuple[tuple[str, tuple[int, str, str]], ...] = ()
    selected_tip_ref: tuple[int, str, str] | None = None
    selected_commit_ref: tuple[int, str, str] | None = None
    focus_core_ref: tuple[int, str, str] | None = None
    focus_prepared_ref: tuple[int, str, str] | None = None
    focus_intent_ref: tuple[int, str, str] | None = None
    protocol: str = BINDINGS_PROTOCOL

    def __post_init__(self):
        check(
            type(self.protocol) is str and self.protocol == BINDINGS_PROTOCOL, "Bindings protocol"
        )
        from tools.t9_cpu_recovery.contracts import hash_value

        try:
            for name in ("context_sha256", "inventory_sha256", "view_sha256"):
                v = getattr(self, name)
                if v is not None or name == "view_sha256":
                    hash_value(v)
        except ContractError as exc:
            raise InspectionContractError("Bindings hash") from exc
        check((self.context_sha256 is None) == (self.inventory_sha256 is None), "Hash pairing")
        check(type(self.visited_object_refs) is tuple, "Immutable visited tuple")
        keys = []
        for item in self.visited_object_refs:
            check(
                type(item) is tuple
                and len(item) == 2
                and type(item[0]) is str
                and item[0] in KINDS,
                "Visited node",
            )
            ref_wire(item[1])
            keys.append((item[0], item[1][2]))
        check(keys == sorted(set(keys)), "Visited order")
        for name in (
            "selected_tip_ref",
            "selected_commit_ref",
            "focus_core_ref",
            "focus_prepared_ref",
            "focus_intent_ref",
        ):
            v = getattr(self, name)
            if v is not None:
                ref_wire(v)

    def to_wire(self):
        value = StaticBindings2048(*(getattr(self, f.name) for f in fields(self)))
        result = {
            name: getattr(value, name)
            for name in ("protocol", "context_sha256", "inventory_sha256", "view_sha256")
        }
        result["visited_object_refs"] = [
            dict(kind=k, manifest_ref=ref_wire(r)) for k, r in value.visited_object_refs
        ]
        for name in (
            "selected_tip_ref",
            "selected_commit_ref",
            "focus_core_ref",
            "focus_prepared_ref",
            "focus_intent_ref",
        ):
            v = getattr(value, name)
            result[name] = None if v is None else ref_wire(v)
        return result

    def canonical_bytes(self):
        return canonical(self.to_wire())


def projection_sha256(kind, value):
    check(type(kind) is str and kind in DOMAINS, "Projection domain")
    return sha(DOMAINS[kind] + canonical(value))


def canonical_record(raw):
    """Closed-schema callers separately validate fields; no opaque G4 parser use."""
    value = parse(raw)
    check(canonical(value) == raw, "Canonical record bytes")
    return value
