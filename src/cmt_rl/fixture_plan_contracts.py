"""Closed metadata-only inventory and planning contracts; no data authority or I/O."""

import hashlib
import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator
from pydantic.config import ExtraValues

Hash = Annotated[str, Field(strict=True, min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")]
Role = Literal["judge_rubric_tuning", "judge_acceptance"]
Family = Literal["p1", "sw", "normal_order"]
Predicate = Literal[
    "p1_d2", "p1_d3_extreme", "p1_d3_interior", "p1_d4_extreme", "sw_ordinary", "normal_ordinary"
]
Reason = Literal[
    "schema",
    "pin",
    "bounds",
    "duplicate_key",
    "encoding",
    "version",
    "identity",
    "count",
    "order",
    "digest",
]
ROLES: tuple[Role, ...] = ("judge_rubric_tuning", "judge_acceptance")
FAMILIES: tuple[Family, ...] = ("p1", "sw", "normal_order")
INVENTORY_BYTES = 131072
PLAN_BYTES = 262144
JSON_DEPTH = 12
INTEGER_DIGITS = 8


class MetadataContractError(ValueError):
    """Invalid metadata, never a reward/grade or a partial usable plan."""

    def __init__(self, reason: Reason) -> None:
        self.reason = reason
        super().__init__(reason)


def canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def domain_hash(domain: str, value: object) -> str:
    return digest(domain.encode("ascii") + b"\0" + canonical(value))


def _true(value: bool) -> bool:
    if value is not True:
        raise ValueError("Expected strict true flag")
    return value


def _false(value: bool) -> bool:
    if value is not False:
        raise ValueError("Expected strict false flag")
    return value


TrueFlag = Annotated[bool, Field(strict=True), AfterValidator(_true)]
FalseFlag = Annotated[bool, Field(strict=True), AfterValidator(_false)]
F1 = Annotated[int, Field(strict=True, ge=1, le=1)]
F4 = Annotated[int, Field(strict=True, ge=4, le=4)]
F5 = Annotated[int, Field(strict=True, ge=5, le=5)]
F10 = Annotated[int, Field(strict=True, ge=10, le=10)]
F20 = Annotated[int, Field(strict=True, ge=20, le=20)]
F32 = Annotated[int, Field(strict=True, ge=32, le=32)]
F40 = Annotated[int, Field(strict=True, ge=40, le=40)]
F50 = Annotated[int, Field(strict=True, ge=50, le=50)]
F200 = Annotated[int, Field(strict=True, ge=200, le=200)]
F220 = Annotated[int, Field(strict=True, ge=220, le=220)]
F260 = Annotated[int, Field(strict=True, ge=260, le=260)]
F4096 = Annotated[int, Field(strict=True, ge=4096, le=4096)]
F8192 = Annotated[int, Field(strict=True, ge=8192, le=8192)]
F8320 = Annotated[int, Field(strict=True, ge=8320, le=8320)]

REVIEW_PINS: Mapping[str, str] = MappingProxyType(
    {
        "inventory_file_sha256": "5c308714dc7b78016df325e1db287988d10ce0538e9225396c44ca9d3efd43c7",
        "inventory_semantic_sha256": (
            "90b1e8afe4e8acb8517fe46f2b3f10625c56d8af299aaf858f0ad494ade7912e"
        ),
        "dataset_content_sha256": (
            "bd58dc2e2a271e0c793062cd0f585700eeed3032a3b7f7b24ec6ebe4f89cd7ab"
        ),
        "s1_acceptance_sha256": "69d058b16d492f727d0f6a0cfb98efa9800902b614540d90d823d8eafcb12cb0",
        "s1_handoff_sha256": "a5e40985c7c684a4802a7e2a3d5675076b5adfdf78050b26bcb0cb205cf741d3",
        "blueprint_sha256": "f39cfdd45fcae5c3b481edee6e88a94e9417e18c1b5d769e78a03f16bc770315",
        "s2_design_sha256": "5ae0dbdc4604a6fa8f999656aaf666f4cd8b4d80928f96691a28c51b6f11b721",
        "s2_pm_review_sha256": "28e6a12aff6149ceb8b8af99a5b4a97ac550d274522ab411c3313051c217cca6",
        "s2_pm_requirements_sha256": (
            "2512a73fe662014112d5fe652b692f9fbced5f3b06001ef9784a891f8bfb691b"
        ),
        "s2a_spec_sha256": "b525f19342754ea77f558a6c5570a7b836870641159ff4bb8d7c7ad3fba7aa16",
    }
)
ROLE_ASSIGNMENT_PINS: Mapping[Role, str] = MappingProxyType(
    {
        "judge_rubric_tuning": "8f5e1cf8fa266969f6262039f7fc778bfa708125a1e56cce9d61a579af71f26c",
        "judge_acceptance": "1f85cd709119d8b65dfe299060577086b93ee1cc57751366ab5d001cddddb259",
    }
)
DATA_ACCESS = "COMPLETE and content_manifest metadata only; no public/private row files opened"
ACCEPTANCE_STATUS = (
    "identifiers visible; acceptance problem content, labels and judge outcomes untouched"
)


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise MetadataContractError("duplicate_key")
        result[key] = value
    return result


def _integer(text: str) -> int:
    if len(text.removeprefix("-")) > INTEGER_DIGITS:
        raise MetadataContractError("bounds")
    return int(text)


def _no_number(text: str) -> object:
    raise MetadataContractError("schema")


def checked_json(raw: str | bytes | bytearray, limit: int) -> bytes:
    """Bound before copying/decoding, then lexical checks before Pydantic JSON mode."""
    if type(raw) not in (str, bytes, bytearray):
        raise MetadataContractError("schema")
    if len(raw) > limit:
        raise MetadataContractError("bounds")
    try:
        data = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
        if len(data) > limit:
            raise MetadataContractError("bounds")
        text = data.decode("utf-8")
    except UnicodeError as exc:
        raise MetadataContractError("encoding") from exc
    depth, quoted, escaped = 0, False, False
    for character in text:
        if quoted:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                quoted = False
        elif character == '"':
            quoted = True
        elif character in "[{":
            depth += 1
            if depth > JSON_DEPTH:
                raise MetadataContractError("bounds")
        elif character in "]}":
            depth -= 1
    try:
        json.loads(
            text,
            object_pairs_hook=_unique,
            parse_int=_integer,
            parse_float=_no_number,
            parse_constant=_no_number,
        )
    except json.JSONDecodeError as exc:
        raise MetadataContractError("schema") from exc
    return data


class MetadataRecord(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        validate_default=True,
        revalidate_instances="always",
    )
    json_limit: ClassVar[int] = PLAN_BYTES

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
            raise MetadataContractError("schema")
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
        if strict is False or extra not in (None, "forbid") or context is not None:
            raise MetadataContractError("schema")
        data = checked_json(json_data, cls.json_limit)
        return super().model_validate_json(
            data, strict=True, extra="forbid", by_alias=False, by_name=True
        )


class InventoryGroup(MetadataRecord):
    partition: Literal["ml_development"]
    development_role: Role
    example_id: Hash
    leakage_group_id: Hash
    family: Family
    predicate: Predicate

    @model_validator(mode="after")
    def family_predicate(self) -> Self:
        allowed = {
            "p1": ("p1_d2", "p1_d3_extreme", "p1_d3_interior", "p1_d4_extreme"),
            "sw": ("sw_ordinary",),
            "normal_order": ("normal_ordinary",),
        }
        if self.predicate not in allowed[self.family]:
            raise MetadataContractError("identity")
        return self


class InventoryFamilyCounts(MetadataRecord):
    p1: F20
    sw: F20
    normal_order: F10


class InventoryRoleBucket(MetadataRecord):
    family_counts: InventoryFamilyCounts
    groups: Annotated[tuple[InventoryGroup, ...], Field(min_length=50, max_length=50)]

    @model_validator(mode="after")
    def complete(self) -> Self:
        check_groups(self.groups)
        if len({row.development_role for row in self.groups}) != 1:
            raise MetadataContractError("identity")
        for family in FAMILIES:
            if sum(row.family == family for row in self.groups) != getattr(
                self.family_counts, family
            ):
                raise MetadataContractError("count")
        return self


class InventoryRoles(MetadataRecord):
    judge_rubric_tuning: InventoryRoleBucket
    judge_acceptance: InventoryRoleBucket

    @model_validator(mode="after")
    def identities(self) -> Self:
        check_roles(self)
        return self


class RoleInventory(MetadataRecord):
    json_limit: ClassVar[int] = INVENTORY_BYTES
    schema_version: F1
    version: Literal["judge-role-inventory-v1"]
    dataset_content_sha256: Hash
    content_manifest_sha256: Hash
    roles: InventoryRoles
    role_groups_disjoint: TrueFlag
    model_selection_examples_disjoint: TrueFlag
    data_access: Literal[
        "COMPLETE and content_manifest metadata only; no public/private row files opened"
    ]
    acceptance_status: Literal[
        "identifiers visible; acceptance problem content, labels and judge outcomes untouched"
    ]
    fixture_generation: FalseFlag

    @model_validator(mode="after")
    def reviewed(self) -> Self:
        if (
            self.dataset_content_sha256 != REVIEW_PINS["dataset_content_sha256"]
            or self.content_manifest_sha256 != self.dataset_content_sha256
        ):
            raise MetadataContractError("pin")
        if (
            domain_hash("fixture-role-inventory-v1", payload(self))
            != REVIEW_PINS["inventory_semantic_sha256"]
        ):
            raise MetadataContractError("identity")
        return self


class InventorySnapshot(MetadataRecord):
    raw_json: Annotated[bytes, Field(max_length=INVENTORY_BYTES)]
    file_sha256: Hash
    semantic_sha256: Hash
    inventory: RoleInventory

    @model_validator(mode="after")
    def original_bytes(self) -> Self:
        if (
            self.file_sha256 != REVIEW_PINS["inventory_file_sha256"]
            or digest(self.raw_json) != self.file_sha256
        ):
            raise MetadataContractError("pin")
        parsed = RoleInventory.model_validate_json(self.raw_json)
        if (
            parsed != self.inventory
            or self.semantic_sha256 != REVIEW_PINS["inventory_semantic_sha256"]
        ):
            raise MetadataContractError("digest")
        return self


class PlannerSourceClaim(MetadataRecord):
    version: Literal["fixture-metadata-planner-source-v1"]
    attestation: Literal["caller_provided_provenance_not_authorization"]
    fixture_plan_contracts_sha256: Hash
    fixture_plan_sha256: Hash


class ReviewPins(MetadataRecord):
    inventory_file_sha256: Hash
    inventory_semantic_sha256: Hash
    dataset_content_sha256: Hash
    s1_acceptance_sha256: Hash
    s1_handoff_sha256: Hash
    blueprint_sha256: Hash
    s2_design_sha256: Hash
    s2_pm_review_sha256: Hash
    s2_pm_requirements_sha256: Hash
    s2a_spec_sha256: Hash

    @model_validator(mode="after")
    def reviewed(self) -> Self:
        if any(getattr(self, name) != value for name, value in REVIEW_PINS.items()):
            raise MetadataContractError("pin")
        return self


Catalog = Literal[
    "exact", "equivalent", "critical", "base_control", "panel_p1_75", "panel_sw_25", "panel_sw_50"
]


class PlannedGroup(InventoryGroup):
    assignment_sha256: Hash
    requested_catalogs: Annotated[tuple[Catalog, ...], Field(min_length=4, max_length=6)]
    repeat_base: bool

    @model_validator(mode="after")
    def derived(self) -> Self:
        if self.assignment_sha256 != assignment_hash(self):
            raise MetadataContractError("digest")
        if self.requested_catalogs != catalogs_for(self.family):
            raise MetadataContractError("identity")
        return self


class FamilyPanelQuotas(MetadataRecord):
    p1_ticks3_groups: F10
    sw_ticks1_groups: F5
    sw_ticks2_groups: F5


class AlgebraicMinima(MetadataRecord):
    p1: F5
    sw: F5
    normal_order: F5


class RepeatGroupCounts(MetadataRecord):
    p1: F4
    sw: F4
    normal_order: Annotated[int, Field(strict=True, ge=2, le=2)]


class RoleRequirements(MetadataRecord):
    source_groups: F50
    source_family_counts: InventoryFamilyCounts
    base_slots_per_group: F4
    base_cases: F200
    panel_cases: F20
    unique_cases: F220
    panel_group_quotas: FamilyPanelQuotas
    minimum_algebraic_equivalents: AlgebraicMinima
    repeat_group_counts: RepeatGroupCounts
    repeat_cases: F40
    scheduled_observations: F260
    candidate_catalogs: F260
    max_full_candidate_evaluations: F8320
    max_candidates_per_catalog: F32
    raw_nomination_storage_bytes: F8192
    admitted_final_json_bytes: F4096

    @model_validator(mode="after")
    def arithmetic(self) -> Self:
        if (
            sum(getattr(self.source_family_counts, f) for f in FAMILIES) != self.source_groups
            or self.source_groups * self.base_slots_per_group != self.base_cases
            or sum(
                getattr(self.panel_group_quotas, k)
                for k in ("p1_ticks3_groups", "sw_ticks1_groups", "sw_ticks2_groups")
            )
            != self.panel_cases
            or self.base_cases + self.panel_cases != self.unique_cases
            or sum(getattr(self.repeat_group_counts, f) for f in FAMILIES)
            * self.base_slots_per_group
            != self.repeat_cases
            or self.unique_cases + self.repeat_cases != self.scheduled_observations
            or self.candidate_catalogs * self.max_candidates_per_catalog
            != self.max_full_candidate_evaluations
        ):
            raise MetadataContractError("count")
        return self


class RolePlan(MetadataRecord):
    role: Role
    groups: Annotated[tuple[PlannedGroup, ...], Field(min_length=50, max_length=50)]
    assignments_sha256: Hash
    requirements: RoleRequirements

    @model_validator(mode="after")
    def complete(self) -> Self:
        check_groups(self.groups)
        if any(row.development_role != self.role for row in self.groups):
            raise MetadataContractError("identity")
        expected = role_assignment_hash(self.role, self.groups)
        if self.assignments_sha256 != expected or expected != ROLE_ASSIGNMENT_PINS[self.role]:
            raise MetadataContractError("identity")
        repeat_ids = repeat_group_ids(self.role, self.groups)
        if any(row.repeat_base != (row.leakage_group_id in repeat_ids) for row in self.groups):
            raise MetadataContractError("identity")
        r = self.requirements
        for family in FAMILIES:
            if sum(g.family == family for g in self.groups) != getattr(
                r.source_family_counts, family
            ):
                raise MetadataContractError("count")
        if (
            len(self.groups) != r.source_groups
            or sum(len(g.requested_catalogs) for g in self.groups) != r.candidate_catalogs
            or sum(g.repeat_base for g in self.groups) * r.base_slots_per_group != r.repeat_cases
        ):
            raise MetadataContractError("count")
        return self


class PlannedRoles(MetadataRecord):
    judge_rubric_tuning: RolePlan
    judge_acceptance: RolePlan

    @model_validator(mode="after")
    def identities(self) -> Self:
        check_roles(self)
        for role in ROLES:
            if getattr(self, role).role != role:
                raise MetadataContractError("identity")
        return self


class FixturePlanBody(MetadataRecord):
    schema_version: F1
    protocol: Literal["fixture-metadata-plan-v1"]
    purpose: Literal["role_fixture_metadata_plan_v1"]
    visibility: Literal["private_planning_metadata"]
    assessment_state: Literal["numerical_feasibility_unassessed"]
    production_access_authorized: FalseFlag
    calibration_authorized: FalseFlag
    public_case_ids_state: Literal["not_minted"]
    review_pins: ReviewPins
    planner_sources: PlannerSourceClaim
    inventory_assignments_sha256: Hash
    ordering_policy: Literal["inventory-example-id-ascending-v1"]
    repeat_policy: Literal["sha256-role-family-group-v1"]
    roles: PlannedRoles

    @model_validator(mode="after")
    def assignments(self) -> Self:
        if self.inventory_assignments_sha256 != all_assignment_hash(self.roles):
            raise MetadataContractError("digest")
        return self


class FixturePlan(MetadataRecord):
    body: FixturePlanBody
    plan_sha256: Hash

    @model_validator(mode="after")
    def nonrecursive_id(self) -> Self:
        if self.plan_sha256 != domain_hash("fixture-metadata-plan-v1", payload(self.body)):
            raise MetadataContractError("digest")
        return self


ASSIGNMENT_FIELDS = (
    "partition",
    "development_role",
    "example_id",
    "leakage_group_id",
    "family",
    "predicate",
)
# This explicit table is the hash whitelist, not inferred from future model fields.
FIELD_WHITELISTS: Mapping[type[MetadataRecord], tuple[str, ...]] = MappingProxyType(
    {
        InventoryGroup: (
            "partition",
            "development_role",
            "example_id",
            "leakage_group_id",
            "family",
            "predicate",
        ),
        InventoryFamilyCounts: ("p1", "sw", "normal_order"),
        InventoryRoleBucket: ("family_counts", "groups"),
        InventoryRoles: ("judge_rubric_tuning", "judge_acceptance"),
        RoleInventory: (
            "schema_version",
            "version",
            "dataset_content_sha256",
            "content_manifest_sha256",
            "roles",
            "role_groups_disjoint",
            "model_selection_examples_disjoint",
            "data_access",
            "acceptance_status",
            "fixture_generation",
        ),
        InventorySnapshot: ("raw_json", "file_sha256", "semantic_sha256", "inventory"),
        PlannerSourceClaim: (
            "version",
            "attestation",
            "fixture_plan_contracts_sha256",
            "fixture_plan_sha256",
        ),
        ReviewPins: (
            "inventory_file_sha256",
            "inventory_semantic_sha256",
            "dataset_content_sha256",
            "s1_acceptance_sha256",
            "s1_handoff_sha256",
            "blueprint_sha256",
            "s2_design_sha256",
            "s2_pm_review_sha256",
            "s2_pm_requirements_sha256",
            "s2a_spec_sha256",
        ),
        PlannedGroup: (
            "partition",
            "development_role",
            "example_id",
            "leakage_group_id",
            "family",
            "predicate",
            "assignment_sha256",
            "requested_catalogs",
            "repeat_base",
        ),
        FamilyPanelQuotas: ("p1_ticks3_groups", "sw_ticks1_groups", "sw_ticks2_groups"),
        AlgebraicMinima: ("p1", "sw", "normal_order"),
        RepeatGroupCounts: ("p1", "sw", "normal_order"),
        RoleRequirements: (
            "source_groups",
            "source_family_counts",
            "base_slots_per_group",
            "base_cases",
            "panel_cases",
            "unique_cases",
            "panel_group_quotas",
            "minimum_algebraic_equivalents",
            "repeat_group_counts",
            "repeat_cases",
            "scheduled_observations",
            "candidate_catalogs",
            "max_full_candidate_evaluations",
            "max_candidates_per_catalog",
            "raw_nomination_storage_bytes",
            "admitted_final_json_bytes",
        ),
        RolePlan: ("role", "groups", "assignments_sha256", "requirements"),
        PlannedRoles: ("judge_rubric_tuning", "judge_acceptance"),
        FixturePlanBody: (
            "schema_version",
            "protocol",
            "purpose",
            "visibility",
            "assessment_state",
            "production_access_authorized",
            "calibration_authorized",
            "public_case_ids_state",
            "review_pins",
            "planner_sources",
            "inventory_assignments_sha256",
            "ordering_policy",
            "repeat_policy",
            "roles",
        ),
        FixturePlan: ("body", "plan_sha256"),
    }
)


def _json_value(value: object) -> object:
    if isinstance(value, MetadataRecord):
        return payload(value)
    if type(value) is tuple:
        return [_json_value(item) for item in value]
    if type(value) in (str, int, bool):
        return value
    raise MetadataContractError("schema")


def payload(record: MetadataRecord) -> dict[str, object]:
    names = FIELD_WHITELISTS.get(type(record))
    if (
        names is None
        or set(type(record).model_fields) != set(names)
        or set(record.__dict__) != set(names)
        or record.__pydantic_extra__
    ):
        raise MetadataContractError("schema")
    return {name: _json_value(getattr(record, name)) for name in names}


def source_assignment(row: InventoryGroup) -> dict[str, object]:
    return {name: getattr(row, name) for name in ASSIGNMENT_FIELDS}


def assignment_hash(row: InventoryGroup) -> str:
    return domain_hash("fixture-inventory-assignment-v1", source_assignment(row))


def role_assignment_payload(role: Role, groups: tuple[InventoryGroup, ...]) -> dict[str, object]:
    return {"role": role, "groups": [source_assignment(row) for row in groups]}


def role_assignment_hash(role: Role, groups: tuple[InventoryGroup, ...]) -> str:
    return domain_hash("fixture-role-assignments-v1", role_assignment_payload(role, groups))


def all_assignment_hash(roles: InventoryRoles | PlannedRoles) -> str:
    return domain_hash(
        "fixture-all-assignments-v1",
        {role: role_assignment_payload(role, getattr(roles, role).groups) for role in ROLES},
    )


def check_groups(groups: tuple[InventoryGroup, ...]) -> None:
    ids = tuple(row.example_id for row in groups)
    if ids != tuple(sorted(ids)):
        raise MetadataContractError("order")
    if len(set(ids)) != 50 or len({row.leakage_group_id for row in groups}) != 50:
        raise MetadataContractError("identity")


def check_roles(roles: InventoryRoles | PlannedRoles) -> None:
    examples: set[str] = set()
    groups: set[str] = set()
    for role in ROLES:
        rows = getattr(roles, role).groups
        if any(row.development_role != role for row in rows):
            raise MetadataContractError("identity")
        role_examples = {row.example_id for row in rows}
        role_groups = {row.leakage_group_id for row in rows}
        if examples & role_examples or groups & role_groups:
            raise MetadataContractError("identity")
        examples |= role_examples
        groups |= role_groups


def catalogs_for(family: Family) -> tuple[Catalog, ...]:
    base: tuple[Catalog, ...] = ("exact", "equivalent", "critical", "base_control")
    if family == "p1":
        return base + ("panel_p1_75",)
    if family == "sw":
        return base + ("panel_sw_25", "panel_sw_50")
    return base


def repeat_group_ids(role: Role, groups: tuple[InventoryGroup, ...]) -> frozenset[str]:
    selected: set[str] = set()
    for family in FAMILIES:

        def key(row: InventoryGroup, family: Family = family) -> tuple[str, str, str]:
            rank = domain_hash(
                "fixture-repeat-group-v1",
                {
                    "protocol": "fixture-metadata-plan-v1",
                    "role": role,
                    "family": family,
                    "leakage_group_id": row.leakage_group_id,
                },
            )
            return rank, row.leakage_group_id, row.example_id

        ordered = sorted((row for row in groups if row.family == family), key=key)
        selected.update(
            row.leakage_group_id for row in ordered[: 2 if family == "normal_order" else 4]
        )
    return frozenset(selected)
