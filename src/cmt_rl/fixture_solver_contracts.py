"""Closed S2c abstract software graph packets. These types grant no data authority."""

import hashlib
import json
import re
from dataclasses import dataclass
from math import gcd
from typing import Annotated, Any, ClassVar, Final, Literal, Self

from pydantic import Field, model_validator
from pydantic.config import ExtraValues

from cmt_verifier.contracts import StrictRecord, VersionOne

PROTOCOL: Final = "fixture-s2c-solver-v2"
SPEC_SHA256 = "ac46f8a294fa05e4a9ad90ed36efa3b21724584d4177a942718457a709116a52"
BOUNDARY_SHA256 = "f2f35185f1e936ae98c7026b10259c0efed82853bfb3a86d08d42f19219f1f89"
FAMILIES = ("p1", "sw", "normal_order")
SLOTS = (
    "exact",
    "equivalent",
    "critical",
    "base_control",
    "panel_p1_75",
    "panel_sw_25",
    "panel_sw_50",
)
TIERS = ("partial", "noncritical_zero", "critical_fallback", "none")
INPUT_BYTES = 4194304
PROOF_BYTES = 8388608
CONTAINERS = 100000
DEPTH = 16
DIGITS = 78
DOMAINS = (
    ("input", "fixture-s2c-input-v2"),
    ("local", "fixture-s2c-local-proof-v2"),
    ("family", "fixture-s2c-family-proof-v2"),
    ("summary", "fixture-s2c-summary-v2"),
)
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
ID = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")]
Family = Literal["p1", "sw", "normal_order"]
Slot = Literal[
    "exact", "equivalent", "critical", "base_control", "panel_p1_75", "panel_sw_25", "panel_sw_50"
]
Tier = Literal["partial", "noncritical_zero", "critical_fallback", "none"]
Bit = Annotated[int, Field(ge=0, le=1)]
Profile = Annotated[tuple[Bit, ...], Field(min_length=1, max_length=3)]
Position = Annotated[int, Field(ge=0, le=31)]
Nonnegative = Annotated[int, Field(ge=0)]
Coordinate = tuple[Nonnegative, Nonnegative, Nonnegative]
Map = Annotated[
    tuple[tuple[Coordinate, tuple[int, Annotated[int, Field(gt=0)]]], ...], Field(max_length=30)
]


class InvalidPacket(ValueError):
    """Bounded closed packet failed validation, not mathematical infeasibility."""


class LimitReached(RuntimeError):
    def __init__(self, reason: str, stage: str) -> None:
        self.reason = reason
        self.stage = stage
        super().__init__(reason)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8", "strict")


def domain_hash(domain: str, value: object) -> str:
    return sha(domain.encode("ascii") + b"\0" + canonical(value))


def packet_hash(kind: str, raw: bytes) -> str:
    try:
        domain = dict(DOMAINS)[kind]
    except KeyError as exc:
        raise InvalidPacket("Unknown packet kind") from exc
    return sha(domain.encode("ascii") + b"\0" + raw)


def is_hash(value: object) -> bool:
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def owned(value: Any) -> Any:
    """Convert decoder arrays to owned tuples for strict Python-mode validation."""
    if type(value) is list:
        return tuple(owned(v) for v in value)
    if type(value) is dict:
        return {k: owned(v) for k, v in value.items()}
    return value


def wire(value: Any) -> Any:
    if isinstance(value, WireRecord):
        return value.wire()
    if type(value) is tuple:
        return [wire(v) for v in value]
    return value


class WireRecord(StrictRecord):
    FIELDS: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def model_validate(
        cls,
        obj: Any,
        *,
        strict: bool | None = None,
        extra: ExtraValues | None = None,
        from_attributes: bool | None = None,
        context: Any | None = None,
        by_alias: bool | None = None,
        by_name: bool | None = None,
    ) -> Self:
        if (
            strict is False
            or extra not in (None, "forbid")
            or from_attributes
            or context is not None
        ):
            raise InvalidPacket("Strict owned packet records required")
        return super().model_validate(
            obj, strict=True, extra="forbid", from_attributes=False, by_alias=False, by_name=True
        )

    @classmethod
    def model_validate_json(
        cls,
        json_data: str | bytes | bytearray,
        *,
        strict: bool | None = None,
        extra: ExtraValues | None = None,
        context: Any | None = None,
        by_alias: bool | None = None,
        by_name: bool | None = None,
    ) -> Self:
        # Records are not alternate deserializers. Public raw APIs enforce shared
        # lexical/resource accounting, hash-first identity and initial scope.
        raise InvalidPacket("Use solve_abstract/check_abstract raw packet entrypoints")

    def wire(self) -> dict[str, Any]:
        # Explicit frozen projections, never a generic model_dump hash envelope.
        return {name: wire(getattr(self, name)) for name in self.FIELDS}


def utf8(value: str, maximum: int, *, nonempty: bool = True) -> bytes:
    try:
        raw = value.encode("utf-8", "strict")
    except UnicodeError as exc:
        raise InvalidPacket("Invalid UTF8 text") from exc
    if len(raw) > maximum:
        raise LimitReached("byte_limit", "json_text")
    if nonempty and not raw:
        raise InvalidPacket("Empty text")
    return raw


def validate_map(value: Map) -> None:
    keys = tuple(key for key, _ in value)
    if keys != tuple(sorted(set(keys))):
        raise ValueError("Sorted unique map coordinates required")
    for _, (n, d) in value:
        if max(n.bit_length(), d.bit_length()) > 256 or gcd(n, d) != 1:
            raise ValueError("Reduced bounded rational pair required")


class CandidateRef(WireRecord):
    FIELDS = ("catalog_id", "position")
    catalog_id: Slot
    position: Position

    @model_validator(mode="after")
    def bounded_position(self) -> Self:
        if (
            self.catalog_id == "exact"
            and self.position != 0
            or self.catalog_id == "equivalent"
            and self.position >= 8
        ):
            raise ValueError("Catalog position bound")
        return self


class Quota(WireRecord):
    FIELDS = ("family", "groups", "panel_p1_75", "panel_sw_25", "panel_sw_50", "algebraic_minimum")
    family: Family
    groups: Annotated[int, Field(ge=0, le=20)]
    panel_p1_75: Annotated[int, Field(ge=0, le=10)]
    panel_sw_25: Annotated[int, Field(ge=0, le=5)]
    panel_sw_50: Annotated[int, Field(ge=0, le=5)]
    algebraic_minimum: Annotated[int, Field(ge=0, le=5)]

    @model_validator(mode="after")
    def family_constraints(self) -> Self:
        if self.algebraic_minimum not in (0, 5):
            raise ValueError("Only minimum0 or5 is supported")
        if (self.family != "p1" and self.panel_p1_75) or (
            self.family != "sw" and (self.panel_sw_25 or self.panel_sw_50)
        ):
            raise ValueError("Cross-family quota coupling forbidden")
        if self.family == "normal_order" and self.groups > 10:
            raise ValueError("Normal-order group bound")
        return self


class Candidate(WireRecord):
    FIELDS = (
        "catalog_id",
        "position",
        "descriptor_sha256",
        "state",
        "admitted_final_json",
        "candidate_map",
        "ticks",
        "critical_predicates",
        "algebraic",
        "locally_eligible",
        "active_tier_eligible",
        "rejection",
    )
    catalog_id: Slot
    position: Position
    descriptor_sha256: Hash
    state: Literal["graded", "unadmitted"]
    admitted_final_json: str | None
    candidate_map: Map | None
    ticks: Annotated[int, Field(ge=0, le=4)] | None
    critical_predicates: Annotated[tuple[str, ...], Field(max_length=30)]
    algebraic: bool
    locally_eligible: bool
    active_tier_eligible: bool
    rejection: (
        Literal[
            "construction_ineligible",
            "format_rejected",
            "duplicate_admitted_bytes",
            "target_ticks_mismatch",
            "not_distinct_from_exact",
            "critical_predicate_required",
            "noncritical_zero_required",
        ]
        | None
    )

    @model_validator(mode="after")
    def coherent(self) -> Self:
        CandidateRef(catalog_id=self.catalog_id, position=self.position)
        if self.critical_predicates != tuple(sorted(set(self.critical_predicates))) or any(
            not 1 <= len(x) <= 128 or not x.isascii() for x in self.critical_predicates
        ):
            raise ValueError("Sorted bounded ASCII predicates required")
        if self.state == "unadmitted":
            if (
                self.admitted_final_json is not None
                or self.candidate_map is not None
                or self.ticks is not None
                or self.critical_predicates
                or self.algebraic
                or self.locally_eligible
                or self.active_tier_eligible
                or self.rejection not in ("construction_ineligible", "format_rejected")
            ):
                raise ValueError("Unadmitted row coherence")
            return self
        if self.admitted_final_json is None or self.candidate_map is None or self.ticks is None:
            raise ValueError("Graded row requires byte/map/tick labels")
        raw = utf8(self.admitted_final_json, 4096, nonempty=False)
        if raw != raw.strip(b" \t\r\n"):
            raise ValueError("Admitted text has outer whitespace")
        validate_map(self.candidate_map)
        if (
            self.locally_eligible != (self.rejection is None)
            or self.rejection in ("construction_ineligible", "format_rejected")
            or self.active_tier_eligible
            and not self.locally_eligible
            or self.algebraic
            and self.catalog_id != "equivalent"
        ):
            raise ValueError("Eligibility/grade metadata coherence")
        if self.catalog_id != "base_control" and self.active_tier_eligible != self.locally_eligible:
            raise ValueError("Noncontrol eligibility flags differ")
        return self


class Group(WireRecord):
    FIELDS = (
        "group_id",
        "example_id",
        "family",
        "public_problem_json",
        "prompt",
        "answer_contract_json",
        "truth_map",
        "pool_sha256",
        "control_tier",
        "candidates",
    )
    group_id: ID
    example_id: ID
    family: Family
    public_problem_json: str
    prompt: str
    answer_contract_json: str
    truth_map: Map
    pool_sha256: Hash
    control_tier: Tier
    candidates: Annotated[tuple[Candidate, ...], Field(max_length=169)]

    @model_validator(mode="after")
    def graph_metadata(self) -> Self:
        validate_map(self.truth_map)
        ordering = tuple((SLOTS.index(c.catalog_id), c.position) for c in self.candidates)
        if ordering != tuple(sorted(set(ordering))):
            raise ValueError("Candidate order/duplicate position")
        return self


class Input(WireRecord):
    FIELDS = (
        "schema_version",
        "protocol",
        "purpose",
        "role",
        "plan_sha256",
        "solver_spec_sha256",
        "nomination_spec_sha256",
        "quotas",
        "groups",
    )
    schema_version: VersionOne
    protocol: Literal["fixture-s2c-solver-v2"]
    purpose: Literal["abstract_software_graph"]
    role: Literal["software"]
    plan_sha256: Hash
    solver_spec_sha256: Hash
    nomination_spec_sha256: Hash
    quotas: Annotated[tuple[Quota, ...], Field(max_length=3)]
    groups: Annotated[tuple[Group, ...], Field(max_length=50)]

    @model_validator(mode="after")
    def structure(self) -> Self:
        if self.solver_spec_sha256 != SPEC_SHA256:
            raise ValueError("Unsupported solver specification")
        families = tuple(q.family for q in self.quotas)
        if families != tuple(sorted(set(families), key=FAMILIES.index)):
            raise ValueError("Quota order/uniqueness")
        order = tuple((FAMILIES.index(g.family), g.group_id, g.example_id) for g in self.groups)
        if (
            order != tuple(sorted(order))
            or len({g.group_id for g in self.groups}) != len(self.groups)
            or len({g.example_id for g in self.groups}) != len(self.groups)
        ):
            raise ValueError("Group ordering/unique IDs")
        if any(g.family not in families for g in self.groups) or any(
            sum(g.family == q.family for g in self.groups) != q.groups for q in self.quotas
        ):
            raise ValueError("Quota/group count mismatch")
        return self


class SlotEdges(WireRecord):
    FIELDS = ("slot", "candidate_refs")
    slot: Slot
    candidate_refs: Annotated[tuple[CandidateRef, ...], Field(max_length=32)]


class Assignment(WireRecord):
    FIELDS = ("slot", "candidate_ref")
    slot: Slot
    candidate_ref: CandidateRef

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if self.candidate_ref.catalog_id != self.slot:
            raise ValueError("Assignment/ref slot mismatch")
        return self


class Hall(WireRecord):
    FIELDS = ("resource_kind", "slots", "neighbor_sha256")
    resource_kind: Literal["positive_bytes", "negative_maps"]
    slots: Annotated[tuple[Slot, ...], Field(min_length=1, max_length=6)]
    neighbor_sha256: Annotated[tuple[Hash, ...], Field(max_length=192)]

    @model_validator(mode="after")
    def deficit(self) -> Self:
        if (
            self.slots != tuple(sorted(set(self.slots), key=SLOTS.index))
            or self.neighbor_sha256 != tuple(sorted(set(self.neighbor_sha256)))
            or len(self.neighbor_sha256) >= len(self.slots)
        ):
            raise ValueError("Hall witness must prove strict deficit")
        return self


class ProfileProof(WireRecord):
    FIELDS = ("profile", "state", "slot_candidates", "matching", "chosen_rows", "hall")
    profile: Profile
    state: Literal["feasible", "infeasible"]
    slot_candidates: Annotated[tuple[SlotEdges, ...], Field(min_length=4, max_length=6)]
    matching: Annotated[tuple[Assignment, ...], Field(max_length=6)]
    chosen_rows: Annotated[tuple[Assignment, ...], Field(max_length=6)]
    hall: Hall | None


class LocalGroup(WireRecord):
    FIELDS = ("group_id", "profiles")
    group_id: ID
    profiles: Annotated[tuple[ProfileProof, ...], Field(min_length=2, max_length=8)]


class LocalProof(WireRecord):
    FIELDS = ("schema_version", "protocol", "input_sha256", "groups")
    schema_version: VersionOne
    protocol: Literal["fixture-s2c-solver-v2"]
    input_sha256: Hash
    groups: Annotated[tuple[LocalGroup, ...], Field(max_length=50)]


class OptionRef(WireRecord):
    FIELDS = ("group_id", "profile", "option_rank_sha256")
    group_id: ID
    profile: Profile
    option_rank_sha256: Hash


class FamilyProof(WireRecord):
    FIELDS = (
        "schema_version",
        "protocol",
        "input_sha256",
        "local_proof_sha256",
        "family",
        "group_order",
        "quota",
        "state_shape",
        "forward_layers",
        "suffix_layers",
        "state",
        "chosen_options",
        "actual_algebraic_count",
    )
    schema_version: VersionOne
    protocol: Literal["fixture-s2c-solver-v2"]
    input_sha256: Hash
    local_proof_sha256: Hash
    family: Family
    group_order: Annotated[tuple[ID, ...], Field(max_length=20)]
    quota: Quota
    state_shape: Annotated[
        tuple[Annotated[int, Field(ge=1, le=11)], ...], Field(min_length=1, max_length=3)
    ]
    forward_layers: Annotated[tuple[str, ...], Field(min_length=1, max_length=21)]
    suffix_layers: Annotated[tuple[str, ...], Field(min_length=1, max_length=21)]
    state: Literal["feasible", "infeasible"]
    chosen_options: Annotated[tuple[OptionRef, ...], Field(max_length=20)]
    actual_algebraic_count: Annotated[int, Field(ge=0, le=20)] | None


class FamilyRef(WireRecord):
    FIELDS = ("family", "family_proof_sha256")
    family: Family
    family_proof_sha256: Hash


class Selected(WireRecord):
    FIELDS = ("group_id", "slot", "candidate_ref")
    group_id: ID
    slot: Slot
    candidate_ref: CandidateRef


class AlgebraicCount(WireRecord):
    FIELDS = ("family", "count")
    family: Family
    count: Annotated[int, Field(ge=0, le=20)]


class TierCount(WireRecord):
    FIELDS = ("tier", "count")
    tier: Tier
    count: Annotated[int, Field(ge=0, le=50)]


class Counts(WireRecord):
    FIELDS = (
        "groups",
        "base_cases",
        "panel_cases",
        "unique_cases",
        "algebraic_by_family",
        "control_tiers",
    )
    groups: Annotated[int, Field(ge=0, le=50)]
    base_cases: Annotated[int, Field(ge=0, le=200)]
    panel_cases: Annotated[int, Field(ge=0, le=20)]
    unique_cases: Annotated[int, Field(ge=0, le=220)]
    algebraic_by_family: Annotated[tuple[AlgebraicCount, ...], Field(max_length=3)]
    control_tiers: Annotated[tuple[TierCount, ...], Field(min_length=4, max_length=4)]


class Stop(WireRecord):
    FIELDS = ("stage", "reason", "family", "group_id")
    stage: Literal["input", "local_matching", "family_dp", "reconstruct", "proof_serialization"]
    reason: Literal[
        "operation_limit",
        "wall_limit",
        "memory_limit",
        "byte_limit",
        "incomplete_pool",
        "identity_conflict",
        "terminal_unreachable",
        "invalid_input",
    ]
    family: Family | None
    group_id: ID | None


class Summary(WireRecord):
    FIELDS = (
        "schema_version",
        "protocol",
        "input_sha256",
        "local_proof_sha256",
        "family_proofs",
        "state",
        "selected_refs",
        "counts",
        "stop",
    )
    schema_version: VersionOne
    protocol: Literal["fixture-s2c-solver-v2"]
    input_sha256: Hash
    local_proof_sha256: Hash | None
    family_proofs: Annotated[tuple[FamilyRef, ...], Field(max_length=3)]
    state: Literal[
        "software_graph_feasible",
        "quota_infeasible",
        "allocation_unavailable",
        "input_integrity_error",
    ]
    selected_refs: Annotated[tuple[Selected, ...], Field(max_length=220)]
    counts: Counts | None
    stop: Stop | None

    @model_validator(mode="after")
    def state_fields(self) -> Self:
        if self.state == "software_graph_feasible":
            if self.counts is None or self.stop is not None or self.local_proof_sha256 is None:
                raise ValueError("Feasible summary requires complete evidence")
        elif self.selected_refs or self.counts is not None or self.stop is None:
            raise ValueError("Failure may not expose a partial selection")
        return self


class EarlyFailure(WireRecord):
    FIELDS = (
        "schema_version",
        "protocol",
        "state",
        "stage",
        "reason",
        "expected_input_sha256",
        "verified_input_sha256",
        "summary_sha256",
        "selected_refs",
        "counts",
    )
    schema_version: VersionOne = 1
    protocol: Literal["fixture-s2c-software-failure-v1"] = "fixture-s2c-software-failure-v1"
    state: Literal["allocation_unavailable", "input_integrity_error"]
    stage: Literal["input", "json_text", "proof_parse", "proof_serialization"]
    reason: Literal[
        "byte_limit",
        "depth_limit",
        "integer_limit",
        "container_limit",
        "wall_limit",
        "memory_limit",
        "invalid_input",
        "identity_conflict",
    ]
    expected_input_sha256: Hash | None
    verified_input_sha256: None = None
    summary_sha256: None = None
    selected_refs: tuple[()] = ()
    counts: None = None


@dataclass(frozen=True, slots=True)
class PacketRef:
    kind: str
    bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class ProofPacket:
    kind: str
    raw: bytes
    ref: PacketRef


@dataclass(frozen=True, slots=True)
class ExecutionEvidence:
    counters: tuple[tuple[str, int], ...]
    wall_seconds: float
    hard_CPU_or_AS_isolation_proven: bool = False


@dataclass(frozen=True, slots=True)
class SolveResult:
    state: str
    input_sha256: str | None
    packets: tuple[ProofPacket, ...]
    failure: EarlyFailure | None
    execution: ExecutionEvidence


@dataclass(frozen=True, slots=True)
class CheckResult:
    state: str
    input_sha256: str | None
    packet_refs: tuple[PacketRef, ...]
    failure: EarlyFailure | None
    execution: ExecutionEvidence
    # Runtime observation only: never a proof or an expansion of EarlyFailure.
    operational_stop: Stop | None = None
