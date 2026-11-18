"""Closed immutable S2b software catalog records; serialized proof is not authority."""

import hashlib
import json
from math import gcd
from typing import Annotated, Any, Literal, Self

from pydantic import Field, model_validator
from pydantic.config import ExtraValues

from cmt_rl.fixture_catalog_spec import PROTOCOL, SPEC_SHA256, TABLE_VERSION
from cmt_rl.private_rubric_contracts import RubricAnnotation
from cmt_verifier.contracts import Identity, StrictRecord, VersionOne

Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Index = Annotated[int, Field(ge=0, le=31)]
Ticks = Annotated[int, Field(ge=0, le=4)]
Task = Literal["p1", "sw", "normal_order", "hp_plus", "hp_minus"]
CatalogId = Literal[
    "exact", "equivalent", "critical", "base_control", "panel_p1_75", "panel_sw_25", "panel_sw_50"
]
PoolName = Literal[
    "nonzero_independent",
    "mandatory_independent",
    "essential_independent",
    "secondary_independent",
    "zero_independent",
]
Coordinate = tuple[
    Annotated[int, Field(ge=0, le=2)],
    Annotated[int, Field(ge=0, le=4)],
    Annotated[int, Field(ge=0, le=4)],
]
Pair = tuple[int, Annotated[int, Field(gt=0)]]
CompleteMap = Annotated[tuple[tuple[Coordinate, Pair], ...], Field(min_length=3, max_length=30)]
ConstructionReason = Literal[
    "task_not_supported",
    "partial_target_not_supported",
    "no_informative_core",
    "partial_core_count",
    "requires_no_core",
    "selector_absent",
    "empty_selector",
    "too_few_operator_terms",
    "alternative_slot_unavailable",
    "alternative_equals_truth",
    "scratch_bound",
    "raw_nomination_storage_limit",
]
Rejection = Literal[
    "format_rejected",
    "duplicate_admitted_bytes",
    "target_ticks_mismatch",
    "not_distinct_from_exact",
    "critical_predicate_required",
    "noncritical_zero_required",
]


class CatalogIntegrityError(ValueError):
    """Foreign authority or inconsistent catalog evidence; never infeasibility/grade zero."""


def canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def domain_hash(domain: str, value: object) -> str:
    return digest(domain.encode("ascii") + b"\0" + canonical(value))


def _pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _integer(value: str) -> int:
    if len(value.lstrip("-")) > 310:
        raise ValueError("Integer exceeds private scratch bound")
    return int(value)


def _reject_number(value: str) -> object:
    raise ValueError("Only exact integers are permitted in catalog records")


class CatalogRecord(StrictRecord):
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
        if strict is False or extra not in (None, "forbid") or context is not None:
            raise ValueError("Strict closed records required")
        if not isinstance(json_data, str | bytes | bytearray):
            raise ValueError("JSON bytes required")
        raw = (
            json_data.encode("utf-8", "strict") if isinstance(json_data, str) else bytes(json_data)
        )
        if len(raw) > 2_097_152:
            raise ValueError("Catalog JSON byte bound")
        depth = 0
        quoted = escaped = False
        for char in raw.decode("utf-8", "strict"):
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in "[{":
                depth += 1
                if depth > 24:
                    raise ValueError("Catalog JSON depth bound")
            elif char in "]}":
                depth -= 1
        json.loads(
            raw,
            object_pairs_hook=_pairs,
            parse_int=_integer,
            parse_float=_reject_number,
            parse_constant=_reject_number,
        )
        return super().model_validate_json(raw, strict=True, extra="forbid")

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
            raise ValueError("Strict closed records required")
        return super().model_validate(obj, strict=True, extra="forbid", from_attributes=False)


class SoftwareBinding(CatalogRecord):
    schema_version: VersionOne
    scope: Literal["software_fixture_only"]
    software_purpose: Literal["excluded_software", "manual_software"]
    software_case_id: Identity
    corpus_file_sha256: Hash
    corpus_case_name: Annotated[str, Field(min_length=1, max_length=128)]
    problem_sha256: Hash
    proposed_final_sha256: Hash

    @property
    def sha256(self) -> str:
        return domain_hash("fixture-s2b-case-binding-v1", self.model_dump(mode="json"))


class Number(CatalogRecord):
    n: int
    d: Annotated[int, Field(gt=0)]

    @model_validator(mode="after")
    def reduced(self) -> Self:
        if gcd(self.n, self.d) != 1 or max(self.n.bit_length(), self.d.bit_length()) > 1024:
            raise ValueError("Noncanonical/bounded private number")
        return self


class EmptyArguments(CatalogRecord):
    pass


class RewriteArguments(CatalogRecord):
    pool: Literal["nonzero_independent"]
    mode: Literal["all"]


class RankArguments(CatalogRecord):
    pool: PoolName
    rank: Index


class AddArguments(RankArguments):
    delta: Number


class SetArguments(RankArguments):
    value: Number


class ScaleArguments(CatalogRecord):
    pool: PoolName
    factor: Number
    require_no_core: bool


class PartialArguments(CatalogRecord):
    target_ticks: Annotated[int, Field(ge=1, le=3)]
    variant: Literal["core_cyclic_or_secondary_rank", "secondary_rank", "core_cyclic_offset"]
    index: Index
    factor: Number


class AlternativeArguments(CatalogRecord):
    alternative_table: Literal["critical_alternatives", "control_alternatives"]
    slot: Annotated[int, Field(ge=0, le=7)]


Arguments = (
    EmptyArguments
    | RewriteArguments
    | RankArguments
    | AddArguments
    | SetArguments
    | ScaleArguments
    | PartialArguments
    | AlternativeArguments
)


class Gate(CatalogRecord):
    kind: Literal[
        "exact",
        "equivalent",
        "critical",
        "control_partial",
        "control_noncritical_zero",
        "control_critical_fallback",
        "panel",
    ]
    target_ticks: Ticks
    algebraic: bool | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if (self.algebraic is not None) != (self.kind == "equivalent"):
            raise ValueError("Only equivalent gates declare algebraic flag")
        if (
            (self.kind in ("exact", "equivalent") and self.target_ticks != 4)
            or (
                self.kind in ("critical", "control_noncritical_zero", "control_critical_fallback")
                and self.target_ticks != 0
            )
            or (self.kind in ("panel", "control_partial") and self.target_ticks not in (1, 2, 3))
        ):
            raise ValueError("Gate target mismatch")
        return self


class Descriptor(CatalogRecord):
    position: Index
    operation: Literal[
        "source_exact",
        "identity_map",
        "rewrite_nonzero",
        "reverse_terms",
        "negate_one",
        "add_one",
        "set_one",
        "scale_pool",
        "partial",
        "alternative",
    ]
    arguments: Arguments
    supported_tasks: Annotated[tuple[Task, ...], Field(min_length=1, max_length=5)]
    admission_gate: Gate
    json_profile: Literal["compact", "reverse_objects", "spaced", "indent_two", "indent_tab"]
    scalar_profile: Literal["plain", "plus_zero", "times_one", "divide_one"]

    @model_validator(mode="after")
    def operation_arguments(self) -> Self:
        expected = {
            "source_exact": EmptyArguments,
            "identity_map": EmptyArguments,
            "reverse_terms": EmptyArguments,
            "rewrite_nonzero": RewriteArguments,
            "negate_one": RankArguments,
            "add_one": AddArguments,
            "set_one": SetArguments,
            "scale_pool": ScaleArguments,
            "partial": PartialArguments,
            "alternative": AlternativeArguments,
        }[self.operation]
        if type(self.arguments) is not expected:
            raise ValueError("Operation/argument mismatch")
        if len(set(self.supported_tasks)) != len(self.supported_tasks):
            raise ValueError("Duplicate supported task")
        if isinstance(self.arguments, PartialArguments):
            if self.arguments.target_ticks != self.admission_gate.target_ticks:
                raise ValueError("Partial target mismatch")
            if (
                self.arguments.variant == "secondary_rank" and self.arguments.target_ticks != 3
            ) or (
                self.arguments.variant == "core_cyclic_offset"
                and self.arguments.target_ticks not in (1, 2)
            ):
                raise ValueError("Partial variant mismatch")
        if (self.admission_gate.algebraic is True) != (self.scalar_profile != "plain"):
            raise ValueError("Algebraic spell/gate mismatch")
        return self

    def projection(self) -> dict[str, Any]:
        result = self.model_dump(mode="json")
        if self.admission_gate.algebraic is None:
            del result["admission_gate"]["algebraic"]
        return result

    @property
    def sha256(self) -> str:
        return domain_hash("fixture-s2b-descriptor-v1", self.projection())


def check_map(value: CompleteMap) -> None:
    keys = tuple(k for k, _ in value)
    if len(set(keys)) != len(keys) or tuple(sorted(keys)) != keys:
        raise ValueError("Map key domain/order")
    domains = (
        tuple((o, 0, 0) for o in range(3)),
        tuple((o, i, j) for o in range(3) for i in range(2) for j in range(2)),
        tuple((e, p, q) for e in range(1) for p in range(5) for q in range(5 - p)),
        tuple((e, p, q) for e in range(2) for p in range(5) for q in range(5 - p)),
    )
    if keys not in domains:
        raise ValueError("Complete supported coordinate domain required")
    for _, (n, d) in value:
        if gcd(n, d) != 1 or max(n.bit_length(), d.bit_length()) > 1024:
            raise ValueError("Private scratch map must be bounded/canonical")


class CatalogRow(CatalogRecord):
    position: Index
    descriptor_sha256: Hash
    construction_state: Literal[
        "constructed", "construction_ineligible", "not_evaluated_due_to_abort"
    ]
    construction_reason: ConstructionReason | None
    resolved_target_ticks: Ticks
    resolved_keys: tuple[Coordinate, ...]
    keep_keys: tuple[Coordinate, ...]
    changed_keys: tuple[Coordinate, ...]
    proposed_complete_map_or_null: CompleteMap | None
    raw_json_or_null: Annotated[bytes, Field(min_length=1, max_length=8192)] | None
    raw_length_or_null: Annotated[int, Field(ge=1, le=8192)] | None
    raw_sha256_or_null: Hash | None
    admission_state: Literal["not_run", "format_rejected", "graded", "unavailable"]
    admitted_final_json_or_null: Annotated[bytes, Field(min_length=1, max_length=4096)] | None
    admitted_sha256_or_null: Hash | None
    candidate_map_sha256_or_null: Hash | None
    annotation_or_null: RubricAnnotation | None
    local_rejection_or_null: Rejection | None
    locally_eligible: bool
    active_tier_eligible: bool

    @model_validator(mode="after")
    def coherent(self) -> Self:
        for part in (self.resolved_keys, self.keep_keys, self.changed_keys):
            if len(part) > 30 or len(set(part)) != len(part):
                raise ValueError("Selector domain")
        if self.proposed_complete_map_or_null is not None:
            check_map(self.proposed_complete_map_or_null)
        raw, admitted, annotation = (
            self.raw_json_or_null,
            self.admitted_final_json_or_null,
            self.annotation_or_null,
        )
        if raw is None:
            if self.raw_length_or_null is not None or self.raw_sha256_or_null is not None:
                raise ValueError("Absent raw reference")
        elif self.raw_length_or_null != len(raw) or self.raw_sha256_or_null != digest(raw):
            raise ValueError("Raw byte binding")
        if (admitted is None) != (self.admitted_sha256_or_null is None):
            raise ValueError("Admitted reference presence")
        if admitted is not None and (
            raw is None
            or admitted != raw.strip(b" \t\r\n")
            or digest(admitted) != self.admitted_sha256_or_null
        ):
            raise ValueError("Admitted original bytes mismatch")
        if self.construction_state != "constructed":
            if (
                raw is not None
                or admitted is not None
                or annotation is not None
                or self.admission_state != "not_run"
                or self.candidate_map_sha256_or_null is not None
                or self.locally_eligible
                or self.active_tier_eligible
                or self.local_rejection_or_null is not None
            ):
                raise ValueError("Unconstructed state cannot grade")
            if (self.construction_reason is not None) != (
                self.construction_state == "construction_ineligible"
            ):
                raise ValueError("Construction reason mismatch")
            return self
        if raw is None or self.proposed_complete_map_or_null is None or self.construction_reason:
            raise ValueError("Constructed witness missing")
        if annotation is not None:
            # Revalidate nested instances/model_copy forgeries through accepted S1 validators.
            annotation = RubricAnnotation.model_validate(annotation)
            if annotation.candidate_sha256 != digest(raw) or (
                self.admission_state != "unavailable" and annotation.state != self.admission_state
            ):
                raise ValueError("Annotation raw/state binding")
        if self.admission_state == "unavailable":
            if (
                admitted is not None
                or self.candidate_map_sha256_or_null is not None
                or self.locally_eligible
                or self.active_tier_eligible
                or self.local_rejection_or_null is not None
            ):
                raise ValueError("Unavailable cannot be a label")
            return self
        if annotation is None:
            raise ValueError("Grading annotation missing")
        if self.admission_state == "format_rejected":
            if (
                admitted is not None
                or self.candidate_map_sha256_or_null is not None
                or self.local_rejection_or_null != "format_rejected"
                or self.locally_eligible
                or self.active_tier_eligible
            ):
                raise ValueError("Format rejection coherence")
        elif self.admission_state == "graded":
            if (
                admitted is None
                or self.candidate_map_sha256_or_null is None
                or self.locally_eligible != (self.local_rejection_or_null is None)
                or self.active_tier_eligible
                and not self.locally_eligible
            ):
                raise ValueError("Graded row coherence")
        else:
            raise ValueError("Constructed row requires grading disposition")
        return self


class TierSummary(CatalogRecord):
    active_tier: Literal["partial", "noncritical_zero", "critical_fallback", "none"]
    partial_positions: tuple[Index, ...]
    noncritical_zero_positions: tuple[Index, ...]
    critical_fallback_positions: tuple[Index, ...]

    @model_validator(mode="after")
    def ordered(self) -> Self:
        for part in (
            self.partial_positions,
            self.noncritical_zero_positions,
            self.critical_fallback_positions,
        ):
            if tuple(sorted(set(part))) != part:
                raise ValueError("Tier positions must be unique/ordered")
        return self


def byte_ref(raw: bytes | None) -> dict[str, object] | None:
    return None if raw is None else {"bytes": len(raw), "sha256": digest(raw)}


def semantic_row(row: CatalogRow) -> dict[str, Any]:
    row = CatalogRow.model_validate(row)
    data = row.model_dump(
        mode="json",
        exclude={
            "raw_json_or_null",
            "raw_length_or_null",
            "raw_sha256_or_null",
            "admitted_final_json_or_null",
            "admitted_sha256_or_null",
        },
    )
    result = {
        name: data[name]
        for name in (
            "position",
            "descriptor_sha256",
            "construction_state",
            "construction_reason",
            "resolved_target_ticks",
            "resolved_keys",
            "keep_keys",
            "changed_keys",
            "proposed_complete_map_or_null",
            "admission_state",
            "candidate_map_sha256_or_null",
            "local_rejection_or_null",
            "locally_eligible",
            "active_tier_eligible",
        )
    }
    result["raw_ref_or_null"] = byte_ref(row.raw_json_or_null)
    result["admitted_ref_or_null"] = byte_ref(row.admitted_final_json_or_null)
    annotation = data["annotation_or_null"]
    result["annotation_or_null"] = None
    if annotation is not None:
        semantic = {
            name: annotation[name]
            for name in (
                "schema_version",
                "rubric_sha256",
                "problem_sha256",
                "truth_sha256",
                "candidate_sha256",
                "source_sha256",
                "state",
                "judge_eligible",
                "ticks",
                "trace",
                "reasons",
                "critical_predicates",
                "reachable_ticks",
            )
        }
        if annotation["trace"] is not None:
            semantic["trace"] = {
                name: annotation["trace"][name]
                for name in (
                    "coordinates",
                    "mandatory",
                    "essential",
                    "secondary",
                    "zero",
                    "exact",
                    "independent_essential_count",
                    "independent_essential_exact",
                )
            }
        result["annotation_or_null"] = semantic
    return result


class CatalogPool(CatalogRecord):
    schema_version: VersionOne = 1
    protocol: Literal["fixture-catalog-v2"] = PROTOCOL
    table_version: Literal["s2b-nominations-v1"] = TABLE_VERSION
    spec_sha256: Hash
    software_binding_sha256: Hash
    catalog_id: CatalogId
    source_truth_map_sha256: Hash
    exact_final_sha256: Hash
    descriptors: Annotated[tuple[Descriptor, ...], Field(min_length=1, max_length=32)]
    records: Annotated[tuple[CatalogRow, ...], Field(min_length=1, max_length=32)]
    control_tier_summary: TierSummary
    state: Literal["complete", "unavailable"]
    abort_reason: Literal["s1_unavailable", "internal_error"] | None
    pool_content_sha256: Hash
    execution_sha256: Hash

    def content_projection(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "table_version": self.table_version,
            "spec_sha256": self.spec_sha256,
            "software_binding_sha256": self.software_binding_sha256,
            "catalog_id": self.catalog_id,
            "source_truth_map_sha256": self.source_truth_map_sha256,
            "exact_final_sha256": self.exact_final_sha256,
            "descriptor_count": len(self.descriptors),
            "records": [semantic_row(r) for r in self.records],
            "control_tier_summary": self.control_tier_summary.model_dump(mode="json"),
        }

    def execution_projection(self) -> dict[str, Any]:
        return {
            "protocol": "fixture-s2b-execution-v1",
            "spec_sha256": self.spec_sha256,
            "pool_content_sha256": self.pool_content_sha256,
            "software_binding_sha256": self.software_binding_sha256,
            "records": [
                {
                    "position": r.position,
                    "descriptor_sha256": r.descriptor_sha256,
                    "raw_sha256_or_null": r.raw_sha256_or_null,
                    "candidate_map_sha256_or_null": r.candidate_map_sha256_or_null,
                    "full_S1_annotation_or_null": None
                    if r.annotation_or_null is None
                    else r.annotation_or_null.model_dump(mode="json"),
                }
                for r in self.records
            ],
        }

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if self.spec_sha256 != SPEC_SHA256:
            raise ValueError("Unsupported specification")
        count = 1 if self.catalog_id == "exact" else 8 if self.catalog_id == "equivalent" else 32
        if len(self.records) != count or len(self.descriptors) != count:
            raise ValueError("Complete inventory required")
        aborted = False
        for i, (d, r) in enumerate(zip(self.descriptors, self.records, strict=True)):
            if (
                d.position != i
                or r.position != i
                or r.descriptor_sha256 != d.sha256
                or r.resolved_target_ticks != d.admission_gate.target_ticks
            ):
                raise ValueError("Inventory ordering/descriptor binding")
            if aborted and r.construction_state != "not_evaluated_due_to_abort":
                raise ValueError("Work after abort")
            aborted |= (
                r.admission_state == "unavailable"
                or r.construction_state == "not_evaluated_due_to_abort"
            )
        if (self.state == "unavailable") != aborted or (self.abort_reason is not None) != aborted:
            raise ValueError("Abort state mismatch")
        tiers = ("partial", "noncritical_zero", "critical_fallback")
        groups = {
            name: tuple(
                r.position
                for d, r in zip(self.descriptors, self.records, strict=True)
                if self.catalog_id == "base_control"
                and r.locally_eligible
                and d.admission_gate.kind == "control_" + name
            )
            for name in tiers
        }
        active = next((name for name in tiers if groups[name]), "none")
        expected_summary = {
            "active_tier": active,
            **{name + "_positions": groups[name] for name in tiers},
        }
        if self.control_tier_summary.model_dump() != expected_summary:
            raise ValueError("Tier summary contradicts complete local inventory")
        if any(
            r.active_tier_eligible
            != (
                r.locally_eligible
                and (
                    self.catalog_id != "base_control"
                    or d.admission_gate.kind == "control_" + active
                )
            )
            for d, r in zip(self.descriptors, self.records, strict=True)
        ):
            raise ValueError("Active tier flags contradict local eligibility")
        if (
            domain_hash("fixture-s2b-pool-v1", self.content_projection())
            != self.pool_content_sha256
        ):
            raise ValueError("Semantic content digest")
        if (
            domain_hash("fixture-s2b-execution-v1", self.execution_projection())
            != self.execution_sha256
        ):
            raise ValueError("Execution evidence digest")
        return self


class Construction(CatalogRecord):
    """Pure constructor result: no proof or grade is granted by this record."""

    reason: ConstructionReason | None
    resolved_keys: tuple[Coordinate, ...]
    keep_keys: tuple[Coordinate, ...]
    changed_keys: tuple[Coordinate, ...]
    proposed_map: CompleteMap | None
    raw: Annotated[bytes, Field(min_length=1, max_length=8192)] | None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if (self.reason is None) != (self.raw is not None):
            raise ValueError("Construction/raw state mismatch")
        if self.proposed_map is not None:
            check_map(self.proposed_map)
        if self.raw is not None and self.proposed_map is None:
            raise ValueError("Constructed map required")
        for part in (self.resolved_keys, self.keep_keys, self.changed_keys):
            if len(part) > 30 or len(set(part)) != len(part):
                raise ValueError("Unique bounded selectors required")
        return self
