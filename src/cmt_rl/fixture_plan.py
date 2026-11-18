"""Pure byte/object metadata planning. No filesystem, oracle, transport or grants."""

from pydantic import ValidationError

from cmt_rl.fixture_plan_contracts import (
    INVENTORY_BYTES,
    PLAN_BYTES,
    REVIEW_PINS,
    ROLES,
    AlgebraicMinima,
    FamilyPanelQuotas,
    FixturePlan,
    FixturePlanBody,
    InventoryFamilyCounts,
    InventorySnapshot,
    MetadataContractError,
    MetadataRecord,
    PlannedGroup,
    PlannedRoles,
    PlannerSourceClaim,
    RepeatGroupCounts,
    ReviewPins,
    RoleInventory,
    RolePlan,
    RoleRequirements,
    all_assignment_hash,
    assignment_hash,
    canonical,
    catalogs_for,
    digest,
    domain_hash,
    payload,
    repeat_group_ids,
    role_assignment_hash,
)


def _error(exc: ValidationError) -> MetadataContractError:
    for item in exc.errors():
        error = item.get("ctx", {}).get("error")
        if isinstance(error, MetadataContractError):
            return MetadataContractError(error.reason)
    return MetadataContractError("schema")


def _revalidate[T: MetadataRecord](cls: type[T], value: object) -> T:
    if type(value) is not cls:
        raise MetadataContractError("schema")
    try:
        return cls.model_validate(value, strict=True)
    except ValidationError as exc:
        raise _error(exc) from exc


def _hash_argument(value: str) -> str:
    if (
        type(value) is not str
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise MetadataContractError("schema")
    return value


def _raw(raw: bytes, limit: int) -> None:
    if type(raw) is not bytes:
        raise MetadataContractError("schema")
    if len(raw) > limit:
        raise MetadataContractError("bounds")


def load_inventory(raw_json: bytes, *, expected_file_sha256: str) -> InventorySnapshot:
    _raw(raw_json, INVENTORY_BYTES)
    expected = _hash_argument(expected_file_sha256)
    if expected != REVIEW_PINS["inventory_file_sha256"] or digest(raw_json) != expected:
        raise MetadataContractError("pin")
    try:
        inventory = RoleInventory.model_validate_json(raw_json)
        return InventorySnapshot(
            raw_json=raw_json,
            file_sha256=expected,
            semantic_sha256=domain_hash("fixture-role-inventory-v1", payload(inventory)),
            inventory=inventory,
        )
    except ValidationError as exc:
        raise _error(exc) from exc


def _requirements() -> RoleRequirements:
    return RoleRequirements(
        source_groups=50,
        source_family_counts=InventoryFamilyCounts(p1=20, sw=20, normal_order=10),
        base_slots_per_group=4,
        base_cases=200,
        panel_cases=20,
        unique_cases=220,
        panel_group_quotas=FamilyPanelQuotas(
            p1_ticks3_groups=10, sw_ticks1_groups=5, sw_ticks2_groups=5
        ),
        minimum_algebraic_equivalents=AlgebraicMinima(p1=5, sw=5, normal_order=5),
        repeat_group_counts=RepeatGroupCounts(p1=4, sw=4, normal_order=2),
        repeat_cases=40,
        scheduled_observations=260,
        candidate_catalogs=260,
        max_full_candidate_evaluations=8320,
        max_candidates_per_catalog=32,
        raw_nomination_storage_bytes=8192,
        admitted_final_json_bytes=4096,
    )


def plan_from_inventory(
    inventory: InventorySnapshot, *, planner_sources: PlannerSourceClaim
) -> FixturePlan:
    snapshot = _revalidate(InventorySnapshot, inventory)
    sources = _revalidate(PlannerSourceClaim, planner_sources)
    roles: dict[str, RolePlan] = {}
    for role in ROLES:
        rows = getattr(snapshot.inventory.roles, role).groups
        repeat_ids = repeat_group_ids(role, rows)
        planned = tuple(
            PlannedGroup(
                partition=row.partition,
                development_role=row.development_role,
                example_id=row.example_id,
                leakage_group_id=row.leakage_group_id,
                family=row.family,
                predicate=row.predicate,
                assignment_sha256=assignment_hash(row),
                requested_catalogs=catalogs_for(row.family),
                repeat_base=row.leakage_group_id in repeat_ids,
            )
            for row in rows
        )
        roles[role] = RolePlan(
            role=role,
            groups=planned,
            assignments_sha256=role_assignment_hash(role, rows),
            requirements=_requirements(),
        )
    body = FixturePlanBody(
        schema_version=1,
        protocol="fixture-metadata-plan-v1",
        purpose="role_fixture_metadata_plan_v1",
        visibility="private_planning_metadata",
        assessment_state="numerical_feasibility_unassessed",
        production_access_authorized=False,
        calibration_authorized=False,
        public_case_ids_state="not_minted",
        review_pins=ReviewPins(**REVIEW_PINS),
        planner_sources=sources,
        inventory_assignments_sha256=all_assignment_hash(snapshot.inventory.roles),
        ordering_policy="inventory-example-id-ascending-v1",
        repeat_policy="sha256-role-family-group-v1",
        roles=PlannedRoles(
            judge_rubric_tuning=roles["judge_rubric_tuning"],
            judge_acceptance=roles["judge_acceptance"],
        ),
    )
    return FixturePlan(
        body=body, plan_sha256=domain_hash("fixture-metadata-plan-v1", payload(body))
    )


def validate_plan(
    plan: FixturePlan,
    inventory: InventorySnapshot,
    *,
    expected_plan_sha256: str,
    expected_planner_sources: PlannerSourceClaim,
) -> FixturePlan:
    actual = _revalidate(FixturePlan, plan)
    snapshot = _revalidate(InventorySnapshot, inventory)
    sources = _revalidate(PlannerSourceClaim, expected_planner_sources)
    if actual.plan_sha256 != _hash_argument(expected_plan_sha256):
        raise MetadataContractError("pin")
    if actual.body.planner_sources != sources:
        raise MetadataContractError("pin")
    expected = plan_from_inventory(snapshot, planner_sources=sources)
    if actual != expected:
        raise MetadataContractError("identity")
    return actual


def dump_plan(
    plan: FixturePlan, inventory: InventorySnapshot, *, expected_planner_sources: PlannerSourceClaim
) -> bytes:
    actual = _revalidate(FixturePlan, plan)
    verified = validate_plan(
        actual,
        inventory,
        expected_plan_sha256=actual.plan_sha256,
        expected_planner_sources=expected_planner_sources,
    )
    raw = canonical(payload(verified))
    _raw(raw, PLAN_BYTES)
    return raw


def load_plan(
    raw_json: bytes,
    inventory: InventorySnapshot,
    *,
    expected_plan_sha256: str,
    expected_planner_sources: PlannerSourceClaim,
) -> FixturePlan:
    _raw(raw_json, PLAN_BYTES)
    try:
        parsed = FixturePlan.model_validate_json(raw_json)
    except ValidationError as exc:
        raise _error(exc) from exc
    actual = validate_plan(
        parsed,
        inventory,
        expected_plan_sha256=expected_plan_sha256,
        expected_planner_sources=expected_planner_sources,
    )
    if raw_json != canonical(payload(actual)):
        raise MetadataContractError("digest")
    return actual
