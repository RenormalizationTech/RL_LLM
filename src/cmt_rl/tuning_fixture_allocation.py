"""Tuning-only eligibility, independent annotation audit and bounded graph witnesses.

The graph API is mathematical evidence only. It grants neither data access nor export
readiness; real entrypoints recheck original catalogs and official metadata.
"""

import itertools
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from cmt_rl.dataset_build import render_public
from cmt_rl.dataset_keys import eligibility, family_of
from cmt_rl.fixture_catalog_contracts import CatalogId, domain_hash
from cmt_rl.fixture_plan import load_inventory, load_plan
from cmt_rl.fixture_plan_contracts import (
    REVIEW_PINS,
    FixturePlan,
    PlannerSourceClaim,
)
from cmt_rl.fixture_solver import (
    _Budget,
    _canonical_matching,
    _choose,
    _Edge,
    _hall,
    _layer,
    _match,
    _Option,
    _profiles,
    _shape,
    _states,
    _terminal,
)
from cmt_rl.fixture_solver_contracts import (
    FAMILIES,
    Assignment,
    Candidate,
    Family,
    Hall,
    LimitReached,
    OptionRef,
    Quota,
    Slot,
)
from cmt_rl.independent_annotation import IndependentAnnotation, annotate
from cmt_rl.tuning_fixture_catalogs import validate_tuning_catalogs
from cmt_rl.tuning_fixture_contracts import (
    Hash,
    TuningCatalogBuild,
    TuningCatalogRow,
    TuningReferenceInput,
    source_pins_sha256,
    verify_source_pins,
)
from cmt_verifier.contracts import StrictRecord

TUNING_FAMILIES: tuple[Family, ...] = ("p1", "sw", "normal_order")

PLAN_SHA256 = "739fe4a52e35e0e10a73b64dccefa4ee6dc116ab00208e599607b4a75b31959a"
PLAN_FILE_SHA256 = "6933e80021cb192e34ef9bb6ed3b995abefffea5c07becdb44f47a733457641e"
# Accepted Stage1/R1 and scope-neutral algorithm/renderer dependencies. No old raw APIs.
DEPENDENCIES: dict[str, str] = {
    "cmt_rl/independent_annotation.py": (
        "30cb5490a486b2d9b33e20e2a53a9ffb2c44f910b298e57a4185a1ad8eedacf6"
    ),
    "cmt_rl/tuning_fixture_contracts.py": (
        "cf64f8c1d4e7232aa6ebdda51f853650e519d37093a4a011abfb74d776e0a266"
    ),
    "cmt_rl/tuning_fixture_truth.py": (
        "79b0b00d2ac676d40675aaf3363aff8c3fb8e3dd27e590811461f5262a152ee0"
    ),
    "cmt_rl/_tuning_fixture_truth_entry.py": (
        "f9a78e61df4a26a20405d30736cbfdcd8ae245192cb7541c74cfb7f3b209c1f3"
    ),
    "cmt_rl/tuning_fixture_catalogs.py": (
        "859f9c516c62366866a25e4a510333bddc2f29690aaa18754808b1610ca049c6"
    ),
    "cmt_rl/fixture_solver.py": (
        "21ccb9d103d76abd1c02fdd0172cb32cd9d52bdb975c223f3c4387a995d338a5"
    ),
    "cmt_rl/fixture_solver_contracts.py": (
        "0b347049700ef5ad761bd764fe064061bc5b36a600c127217b4aeabf5a7baa36"
    ),
    "cmt_rl/fixture_plan.py": ("b92821e5850abf957985de63664f5b2352eb0e1aab6287bf836257f1b96bbac0"),
    "cmt_rl/fixture_plan_contracts.py": (
        "70ce46c5bf2d2c96ab1ddd5dc7778b4ab9f768fce349b884713d3212e714bb71"
    ),
    "cmt_rl/dataset_build.py": ("94f9698c1d4367211e12abb49dcfda239bfad07259ef20f2a26f533af3d22cb0"),
    "cmt_verifier/perturbation.py": (
        "48d6d108afa414568a66801cf17b3b3995124a439d7dcfa7948ecf01f17e9f2d"
    ),
    "cmt_verifier/schrieffer_wolff.py": (
        "f5a63dca05072b3e39bc5f5956f63de25c6f1a85c9a2c2f35710b180e0fb7840"
    ),
    "cmt_verifier/operators.py": (
        "1c584526fcb4a502a17d82c4eb7a7866454e3b06cb125e37fd5ca9eec3f2abdb"
    ),
}


def verify_dependencies() -> None:
    from cmt_rl.fixture_catalog_contracts import digest

    verify_source_pins()
    root = Path(__file__).resolve().parent.parent
    if not DEPENDENCIES:
        raise ValueError("Missing stage2 dependency pins")
    for name, expected in DEPENDENCIES.items():
        if digest((root / name).read_bytes()) != expected:
            raise ValueError("Stage2 dependency source mismatch: " + name)


def implementation_sha256() -> str:
    """Freeze this identity before builds, never use it to grind nomination ranks."""
    from cmt_rl.fixture_catalog_contracts import digest

    root = Path(__file__).resolve().parent
    return domain_hash(
        "tuning-stage2-implementation-v1",
        {
            "dependencies": DEPENDENCIES,
            "stage1": source_pins_sha256(),
            "allocation": digest(Path(__file__).read_bytes()),
            "export": digest((root / "tuning_fixture_export.py").read_bytes()),
        },
    )


class Binding(StrictRecord):
    example_id: Hash
    binding_sha256: Hash


class TuningFreeze(StrictRecord):
    """Caller-preserved pre-build identities, not authorization or a grant."""

    role: Literal["judge_rubric_tuning"] = "judge_rubric_tuning"
    content_sha256: Hash
    plan_sha256: Hash
    implementation_sha256: Hash
    bindings: Annotated[tuple[Binding, ...], Field(min_length=50, max_length=50)]


class CatalogInput(StrictRecord):
    build: TuningCatalogBuild
    # Supplied original PublicRow.prompt; checked, preserved and exported byte-for-byte.
    public_prompt: Annotated[str, Field(max_length=32768)]


class GraphGroup(StrictRecord):
    group_id: Annotated[str, Field(min_length=1, max_length=128)]
    family: Family
    pool_sha256: Hash
    control_tier: Literal["partial", "noncritical_zero", "critical_fallback", "none"]
    candidates: Annotated[tuple[Candidate, ...], Field(max_length=169)]


class TuningGraph(StrictRecord):
    role: Literal["judge_rubric_tuning"] = "judge_rubric_tuning"
    evidence_mode: Literal["abstract_software_test", "tuning_candidate"]
    context_sha256: Hash
    groups: Annotated[tuple[GraphGroup, ...], Field(min_length=50, max_length=50)]

    @property
    def sha256(self) -> str:
        return domain_hash("tuning-allocation-graph-v1", self.model_dump(mode="json"))


class LocalWitness(StrictRecord):
    group_id: str
    profile: Annotated[
        tuple[Annotated[int, Field(ge=0, le=1)], ...], Field(min_length=1, max_length=3)
    ]
    assignments: Annotated[tuple[Assignment, ...], Field(max_length=6)]
    hall: Hall | None


class FamilyWitness(StrictRecord):
    family: Family
    group_order: Annotated[tuple[str, ...], Field(max_length=20)]
    forward: Annotated[tuple[Annotated[bytes, Field(max_length=216)], ...], Field(max_length=21)]
    suffix: Annotated[tuple[Annotated[bytes, Field(max_length=216)], ...], Field(max_length=21)]
    chosen: Annotated[tuple[OptionRef, ...], Field(max_length=20)]


class AllocationEvidence(StrictRecord):
    status: Literal["math_feasible", "infeasible", "unavailable"]
    graph_sha256: Hash
    reason: str
    local: Annotated[tuple[LocalWitness, ...], Field(max_length=260)] = ()
    families: Annotated[tuple[FamilyWitness, ...], Field(max_length=3)] = ()
    selected: Annotated[tuple[tuple[str, Assignment], ...], Field(max_length=220)] = ()


@dataclass(frozen=True)
class GroupAudit:
    status: Literal["agreed", "reference_rejected", "unavailable", "disagreement"]
    checked_rows: int
    reason: str
    build: TuningCatalogBuild
    annotations: tuple[tuple[CatalogId, int, IndependentAnnotation], ...] = ()


class AuditBlocked(ValueError):
    def __init__(self, audits: tuple[GroupAudit, ...]) -> None:
        self.audits = audits
        super().__init__(
            "Tuning build blocked: " + ",".join(a.status for a in audits if a.status != "agreed")
        )


def compare_annotation(value: TuningReferenceInput, row: TuningCatalogRow) -> IndependentAnnotation:
    """All constructed positions, including format rejections and inactive entries."""
    proposal, product = row.construction, row.annotation
    if proposal is None or proposal.raw is None or product is None:
        raise ValueError("Constructed comparison requires original raw bytes and annotation")
    independent = annotate(
        value.problem, proposal.raw, expected_truth=value.values(), reference_id=value.sha256
    )
    if independent.state == "unavailable":
        if independent.reason == "supplied_truth_mismatch":
            raise ValueError("R1 truth disagreement: supplied_truth_mismatch")
        raise ValueError("R1 unavailable: " + independent.reason)
    if independent.truth != value.values():
        raise ValueError("R1 truth mismatch")
    if product.state == "format_rejected":
        if (
            independent.state != "format_invalid"
            or independent.reasons != product.reasons
            or independent.ticks is not None
        ):
            raise ValueError("R1 format_invalid/format_rejected reason mismatch")
        return independent
    trace = product.trace
    if trace is None or product.candidate_map is None or independent.state != "graded":
        raise ValueError("R1 graded state mismatch")
    candidate = tuple((k, Fraction(n, d)) for k, (n, d) in product.candidate_map)
    if (
        independent.candidate != candidate
        or (
            independent.ticks,
            independent.reasons,
            independent.critical_predicates,
            independent.reachable_ticks,
        )
        != (product.ticks, product.reasons, product.critical_predicates, product.reachable_ticks)
        or (
            independent.mandatory,
            independent.essential,
            independent.secondary,
            independent.zero,
            independent.exact,
        )
        != (trace.mandatory, trace.essential, trace.secondary, trace.zero, trace.exact)
        or independent.independent_essential is None
        or len(independent.independent_essential) != trace.independent_essential_count
        or independent.independent_essential_exact != trace.independent_essential_exact
    ):
        raise ValueError("R1 full-tuple disagreement")
    expected_core = tuple(
        k for k in trace.essential if len(trace.coordinates) != 12 or k[1] <= k[2]
    )
    if independent.independent_essential != expected_core:
        raise ValueError("R1 independent essential coordinates mismatch")
    return independent


def audit_catalogs(item: CatalogInput) -> GroupAudit:
    item = CatalogInput.model_validate(item)
    original = item.build
    if (
        item.public_prompt != render_public(original.source_input.problem)
        or len(item.public_prompt.encode()) > 32768
    ):
        raise ValueError("Original public prompt mismatch")
    fresh = validate_tuning_catalogs(original, original.source_input)
    if fresh.reference_check.state == "rejected":
        return GroupAudit("reference_rejected", 0, "reference_rejected", fresh)
    if fresh.reference_check.state != "certified" or any(
        c.state != "complete" for c in fresh.catalogs
    ):
        return GroupAudit("unavailable", 0, "Fresh rebuild returned unavailable", fresh)
    notes: list[tuple[CatalogId, int, IndependentAnnotation]] = []
    for catalog in fresh.catalogs:
        for row in catalog.records:
            if row.construction is None or row.construction.raw is None:
                continue
            try:
                result = compare_annotation(fresh.source_input, row)
            except ValueError as exc:
                return GroupAudit(
                    "unavailable" if str(exc).startswith("R1 unavailable:") else "disagreement",
                    len(notes),
                    str(exc),
                    fresh,
                    tuple(notes),
                )
            notes.append((catalog.catalog_id, row.descriptor.position, result))
    return GroupAudit("agreed", len(notes), "all_constructed_positions_agree", fresh, tuple(notes))


def validate_eligibility(
    inventory_raw: bytes, plan_raw: bytes, freeze: TuningFreeze, items: tuple[CatalogInput, ...]
) -> FixturePlan:
    """Metadata only until all source identities and full50 membership are established."""
    from cmt_rl.fixture_catalog_contracts import digest

    verify_dependencies()
    freeze = TuningFreeze.model_validate(freeze)
    inventory = load_inventory(
        inventory_raw, expected_file_sha256=REVIEW_PINS["inventory_file_sha256"]
    )
    sources = PlannerSourceClaim(
        version="fixture-metadata-planner-source-v1",
        attestation="caller_provided_provenance_not_authorization",
        fixture_plan_contracts_sha256=DEPENDENCIES["cmt_rl/fixture_plan_contracts.py"],
        fixture_plan_sha256=DEPENDENCIES["cmt_rl/fixture_plan.py"],
    )
    if digest(plan_raw) != PLAN_FILE_SHA256:
        raise ValueError("Expected original official metadata plan bytes")
    plan = load_plan(
        plan_raw, inventory, expected_plan_sha256=PLAN_SHA256, expected_planner_sources=sources
    )
    if (
        freeze.plan_sha256 != PLAN_SHA256
        or freeze.content_sha256 != REVIEW_PINS["dataset_content_sha256"]
        or freeze.implementation_sha256 != implementation_sha256()
    ):
        raise ValueError("Pre-build content/plan/implementation freeze mismatch")
    planned = plan.body.roles.judge_rubric_tuning.groups
    canonical_ids = tuple(g.example_id for g in planned)
    if tuple(b.example_id for b in freeze.bindings) != canonical_ids:
        raise ValueError("Frozen bindings must follow official canonical metadata order")
    bindings = {b.example_id: b.binding_sha256 for b in freeze.bindings}
    supplied = tuple(CatalogInput.model_validate(i) for i in items)
    ids = [i.build.source_input.example_id for i in supplied]
    if len(bindings) != 50 or set(bindings) != {g.example_id for g in planned}:
        raise ValueError("Complete unique frozen binding inventory required")
    if len(ids) != 50 or len(set(ids)) != 50 or set(ids) != set(bindings):
        raise ValueError("Exact50 original tuning assignments required")
    if tuple(ids) != canonical_ids:
        raise ValueError("Original catalog inputs must follow official canonical metadata order")
    expected = {g.example_id: g for g in planned}
    for item in supplied:
        source = item.build.source_input
        row = expected[source.example_id]
        if (
            source.input_evidence != "tuning_candidate"
            or source.plan_sha256 != freeze.plan_sha256
            or source.content_sha256 != freeze.content_sha256
            or source.binding_sha256 != bindings[source.example_id]
            or source.leakage_group_id != row.leakage_group_id
            or family_of(source.problem) != row.family
            or eligibility(source.problem) != row.predicate
            or item.public_prompt != render_public(source.problem)
        ):
            raise ValueError("Original role/problem/predicate/binding/prompt mismatch")
    return plan


def _quotas() -> tuple[Quota, ...]:
    return tuple(
        Quota(
            family=f,
            groups=n,
            panel_p1_75=10 if f == "p1" else 0,
            panel_sw_25=5 if f == "sw" else 0,
            panel_sw_50=5 if f == "sw" else 0,
            algebraic_minimum=5,
        )
        for f, n in zip(TUNING_FAMILIES, (20, 20, 10), strict=True)
    )


def _ordered(graph: TuningGraph) -> tuple[GraphGroup, ...]:
    graph = TuningGraph.model_validate(graph)
    if len({g.group_id for g in graph.groups}) != 50 or Counter(
        g.family for g in graph.groups
    ) != Counter(p1=20, sw=20, normal_order=10):
        raise ValueError("Unique50 groups and20/20/10 quotas required")
    for g in graph.groups:
        refs = [(c.catalog_id, c.position) for c in g.candidates]
        if len(set(refs)) != len(refs):
            raise ValueError("Duplicate candidate position")
        available = {
            _control_tier(c)
            for c in g.candidates
            if c.catalog_id == "base_control" and c.locally_eligible
        }
        active = next(
            (t for t in ("partial", "noncritical_zero", "critical_fallback") if t in available),
            "none",
        )
        if active != g.control_tier or any(
            c.active_tier_eligible
            != (
                c.locally_eligible
                and (c.catalog_id != "base_control" or _control_tier(c) == active)
            )
            for c in g.candidates
        ):
            raise ValueError("Frozen control tier precedence mismatch")
    return tuple(
        sorted(
            graph.groups,
            key=lambda g: (
                FAMILIES.index(g.family),
                domain_hash(
                    "tuning-group-rank-v1", [graph.role, graph.context_sha256, g.family, g.group_id]
                ),
                g.group_id,
            ),
        )
    )


def _edges(graph: TuningGraph, group: GraphGroup) -> tuple[_Edge, ...]:
    from cmt_rl.fixture_catalog_contracts import canonical, digest

    edges = []
    for c in group.candidates:
        if c.state != "graded":
            continue
        assert c.admitted_final_json is not None and c.candidate_map is not None
        raw = c.admitted_final_json.encode()
        map_raw = canonical(c.candidate_map)
        edges.append(
            _Edge(
                c,
                domain_hash(
                    "tuning-candidate-rank-v1",
                    [
                        graph.role,
                        graph.context_sha256,
                        group.group_id,
                        group.pool_sha256,
                        c.model_dump(mode="json"),
                    ],
                ),
                raw,
                digest(raw),
                domain_hash("fixture-s2c-map-v2", c.candidate_map),
                map_raw,
            )
        )
    return tuple(sorted(edges, key=lambda e: e.sort_key))


def _adjacency(
    group: GraphGroup, edges: tuple[_Edge, ...], profile: tuple[int, ...]
) -> dict[Slot, tuple[_Edge, ...]]:
    slots: list[Slot] = ["exact", "equivalent", "critical", "base_control"]
    if group.family == "p1" and profile[0]:
        slots.append("panel_p1_75")
    if group.family == "sw":
        extra_slots: tuple[Slot, Slot] = ("panel_sw_25", "panel_sw_50")
        slots.extend(s for s, enabled in zip(extra_slots, profile[:2], strict=True) if enabled)
    result: dict[Slot, tuple[_Edge, ...]] = {}
    for slot in slots:
        target = {
            "exact": 4,
            "equivalent": 4,
            "critical": 0,
            "panel_p1_75": 3,
            "panel_sw_25": 1,
            "panel_sw_50": 2,
        }.get(slot)
        result[slot] = tuple(
            e
            for e in edges
            if e.row.catalog_id == slot
            and e.row.locally_eligible
            and e.row.active_tier_eligible
            and (target is None or e.row.ticks == target)
            and (slot != "equivalent" or e.row.algebraic == bool(profile[-1]))
            and (slot != "critical" or bool(e.row.critical_predicates))
            and (slot != "base_control" or _control_tier(e.row) == group.control_tier)
        )
    return result


def _control_tier(c: Candidate) -> str:
    if c.ticks in (1, 2, 3):
        return "partial"
    if c.ticks == 0:
        return "critical_fallback" if c.critical_predicates else "noncritical_zero"
    if c.locally_eligible:
        raise ValueError("A locally eligible control must be negative")
    return "none"


def _option(
    graph: TuningGraph, group: GraphGroup, witness: LocalWitness, edges: tuple[_Edge, ...]
) -> _Option:
    indexed = {(e.row.catalog_id, e.row.position): e for e in edges}
    chosen = tuple(indexed[(a.slot, a.candidate_ref.position)] for a in witness.assignments)
    rank = domain_hash(
        "tuning-option-rank-v1",
        [
            graph.role,
            graph.context_sha256,
            group.group_id,
            witness.profile,
            [e.witness_ref() for e in chosen],
        ],
    )
    return _Option(
        OptionRef(group_id=group.group_id, profile=witness.profile, option_rank_sha256=rank),
        witness.assignments,
        tuple(e.sort_key for e in chosen),
    )


def allocate_graph(graph: TuningGraph) -> AllocationEvidence:
    """Pure abstract/tuning math. Never validates physical labels or role eligibility."""
    verify_dependencies()
    ordered = _ordered(graph)
    budget = _Budget()
    locals_: list[LocalWitness] = []
    family_proofs = []
    selected: list[tuple[str, Assignment]] = []
    try:
        edges_by_id = {g.group_id: _edges(graph, g) for g in ordered}
        for group in ordered:
            for profile in _profiles(group.family):
                adjacency = _adjacency(group, edges_by_id[group.group_id], profile)
                matching = _match(adjacency, {}, budget)
                feasible = len(matching) == len(adjacency)
                if feasible:
                    matching = _canonical_matching(adjacency, budget, matching)
                locals_.append(
                    LocalWitness(
                        group_id=group.group_id,
                        profile=profile,
                        assignments=tuple(
                            Assignment(slot=s, candidate_ref=matching[s].ref)
                            for s in adjacency
                            if s in matching
                        ),
                        hall=None if feasible else _hall(adjacency, matching, budget),
                    )
                )
        for quota in _quotas():
            groups = tuple(g for g in ordered if g.family == quota.family)
            options = tuple(
                tuple(
                    sorted(
                        (
                            _option(graph, g, w, edges_by_id[g.group_id])
                            for w in locals_
                            if w.group_id == g.group_id and w.hall is None
                        ),
                        key=lambda o: (o.ref.option_rank_sha256, o.ref.profile, o.tie),
                    )
                )
                for g in groups
            )
            zero = bytes([1]) + bytes(len(_states(quota.family)) - 1)
            forward = [zero]
            for choices in options:
                forward.append(_layer(forward[-1], choices, quota, budget))
            suffix = [zero] * (len(groups) + 1)
            for i in reversed(range(len(groups))):
                suffix[i] = _layer(suffix[i + 1], options[i], quota, budget)
            feasible = _terminal(forward[-1], quota)
            chosen = _choose(options, tuple(suffix), quota, budget) if feasible else ()
            family_proofs.append(
                FamilyWitness(
                    family=quota.family,
                    group_order=tuple(g.group_id for g in groups),
                    forward=tuple(forward),
                    suffix=tuple(suffix),
                    chosen=tuple(o.ref for o in chosen),
                )
            )
            if not feasible:
                return AllocationEvidence(
                    status="infeasible",
                    graph_sha256=graph.sha256,
                    reason="family_quota_unreachable",
                    local=tuple(locals_),
                    families=tuple(family_proofs),
                )
            selected.extend((o.ref.group_id, a) for o in chosen for a in o.witness)
        return AllocationEvidence(
            status="math_feasible",
            graph_sha256=graph.sha256,
            reason="witness_only",
            local=tuple(locals_),
            families=tuple(family_proofs),
            selected=tuple(selected),
        )
    except (LimitReached, MemoryError):
        return AllocationEvidence(
            status="unavailable", graph_sha256=graph.sha256, reason="bounded_math_unavailable"
        )


def _reachable(previous: bytes, options: tuple[_Option, ...], quota: Quota) -> bytes:
    """Checker recurrence, implemented separately from producer _layer/_advance."""
    states = tuple(itertools.product(*(range(x) for x in _shape(quota.family))))
    if len(previous) != len(states) or any(b not in (0, 1) for b in previous):
        raise ValueError("Invalid recurrence layer")
    target = (
        (quota.panel_p1_75,)
        if quota.family == "p1"
        else ((quota.panel_sw_25, quota.panel_sw_50) if quota.family == "sw" else ())
    )
    reached = set()
    for state, bit in zip(states, previous, strict=True):
        if bit:
            for option in options:
                panel = tuple(
                    a + b for a, b in zip(state[:-1], option.ref.profile[:-1], strict=True)
                )
                if all(a <= b for a, b in zip(panel, target, strict=True)):
                    reached.add((*panel, min(5, state[-1] + option.ref.profile[-1])))
    return bytes(int(s in reached) for s in states)


def check_graph(graph: TuningGraph, proof: AllocationEvidence) -> bool:
    """Independent witness validation; never calls allocate_graph or its producer DP."""
    verify_dependencies()
    proof = AllocationEvidence.model_validate(proof)
    ordered = _ordered(graph)
    if proof.graph_sha256 != graph.sha256 or proof.status == "unavailable":
        return False
    budget = _Budget()
    expected_keys = tuple((g.group_id, p) for g in ordered for p in _profiles(g.family))
    if tuple((w.group_id, w.profile) for w in proof.local) != expected_keys:
        raise ValueError("Incomplete local profile inventory")
    options_by_group: dict[str, tuple[_Option, ...]] = {}
    for g in ordered:
        edges = _edges(graph, g)
        local_options: list[_Option] = []
        for witness in (w for w in proof.local if w.group_id == g.group_id):
            adjacency = _adjacency(g, edges, witness.profile)
            if witness.hall is not None:
                hall = witness.hall
                maximum = _match(adjacency, {}, budget)
                if witness.assignments != tuple(
                    Assignment(slot=s, candidate_ref=maximum[s].ref)
                    for s in adjacency
                    if s in maximum
                ):
                    raise ValueError("Infeasible matching diagnostic mismatch")
                if (
                    not hall.slots
                    or len(set(hall.slots)) != len(hall.slots)
                    or any(s not in adjacency for s in hall.slots)
                    or any(
                        (s in ("exact", "equivalent")) != (hall.resource_kind == "positive_bytes")
                        for s in hall.slots
                    )
                ):
                    raise ValueError("Invalid Hall slot set")
                neighbors = {e.resource for s in hall.slots for e in adjacency[s]}
                if tuple(sorted(neighbors)) != hall.neighbor_sha256 or len(neighbors) >= len(
                    hall.slots
                ):
                    raise ValueError("Invalid Hall deficit")
                continue
            if tuple(a.slot for a in witness.assignments) != tuple(adjacency):
                raise ValueError("Incomplete matching witness")
            used: dict[bool, set[str]] = {True: set(), False: set()}
            fixed: dict[Slot, _Edge] = {}
            for assignment in witness.assignments:
                matches = [
                    e for e in adjacency[assignment.slot] if e.ref == assignment.candidate_ref
                ]
                if len(matches) != 1:
                    raise ValueError("Witness candidate outside graph")
                chosen = matches[0]
                side = assignment.slot in ("exact", "equivalent")
                if chosen.resource in used[side]:
                    raise ValueError("Duplicate matching resource")
                # Every lexically earlier edge must fail to complete the fixed prefix.
                for earlier in adjacency[assignment.slot]:
                    if earlier == chosen:
                        break
                    trial = {**fixed, assignment.slot: earlier}
                    if earlier.resource not in used[side] and len(
                        _match(adjacency, trial, budget)
                    ) == len(adjacency):
                        raise ValueError("Noncanonical matching prefix")
                used[side].add(chosen.resource)
                fixed[assignment.slot] = chosen
            local_options.append(_option(graph, g, witness, edges))
        options_by_group[g.group_id] = tuple(
            sorted(local_options, key=lambda o: (o.ref.option_rank_sha256, o.ref.profile, o.tie))
        )
    selected: list[tuple[str, Assignment]] = []
    infeasible = False
    if not 1 <= len(proof.families) <= 3:
        raise ValueError("Missing family witnesses")
    for quota, family in zip(_quotas(), proof.families, strict=False):
        groups = tuple(g for g in ordered if g.family == quota.family)
        if family.family != quota.family or family.group_order != tuple(g.group_id for g in groups):
            raise ValueError("Family witness order mismatch")
        opts = tuple(options_by_group[g.group_id] for g in groups)
        zero = bytes([1]) + bytes(len(_states(quota.family)) - 1)
        if (
            len(family.forward) != len(groups) + 1
            or len(family.suffix) != len(groups) + 1
            or family.forward[0] != zero
            or family.suffix[-1] != zero
        ):
            raise ValueError("Missing DP base layers")
        for i, choices in enumerate(opts):
            if _reachable(family.forward[i], choices, quota) != family.forward[i + 1]:
                raise ValueError("Forward recurrence mismatch")
        for i in reversed(range(len(groups))):
            if _reachable(family.suffix[i + 1], opts[i], quota) != family.suffix[i]:
                raise ValueError("Suffix recurrence mismatch")
        states = _states(quota.family)
        target = (
            (quota.panel_p1_75,)
            if quota.family == "p1"
            else ((quota.panel_sw_25, quota.panel_sw_50) if quota.family == "sw" else ())
        )
        feasible = any(
            bit and s[:-1] == target and s[-1] >= 5
            for s, bit in zip(states, family.forward[-1], strict=True)
        )
        if not feasible:
            if family.chosen or family is not proof.families[-1]:
                raise ValueError("Infeasible family cannot select or continue")
            infeasible = True
            break
        prefix = (0,) * len(_shape(quota.family))
        if len(family.chosen) != len(groups):
            raise ValueError("Missing family selection")
        for i, (choices, ref) in enumerate(zip(opts, family.chosen, strict=True)):
            canonical = None
            for option in choices:
                panels = tuple(
                    a + b for a, b in zip(prefix[:-1], option.ref.profile[:-1], strict=True)
                )
                if any(a > b for a, b in zip(panels, target, strict=True)):
                    continue
                advanced = (*panels, min(5, prefix[-1] + option.ref.profile[-1]))
                if any(
                    bit
                    and all(
                        a + b == t for a, b, t in zip(advanced[:-1], s[:-1], target, strict=True)
                    )
                    and advanced[-1] + s[-1] >= 5
                    for s, bit in zip(states, family.suffix[i + 1], strict=True)
                ):
                    canonical = option
                    prefix = advanced
                    break
            if canonical is None or canonical.ref != ref:
                raise ValueError("Noncanonical family selection")
            selected.extend((ref.group_id, a) for a in canonical.witness)
    if infeasible:
        if proof.status != "infeasible" or proof.selected:
            raise ValueError("False infeasibility disposition")
    elif (
        len(proof.families) != 3
        or proof.status != "math_feasible"
        or proof.selected != tuple(selected)
    ):
        raise ValueError("Incomplete/foreign selected witness")
    return True


def graph_from_audits(freeze: TuningFreeze, audits: tuple[GroupAudit, ...]) -> TuningGraph:
    groups = []
    for audit in audits:
        if audit.status != "agreed":
            raise AuditBlocked(audits)
        b = audit.build
        source = b.source_input
        candidates = []
        for catalog in b.catalogs:
            for row in catalog.records:
                proposal, a = row.construction, row.annotation
                graded = row.admission_state == "graded"
                candidates.append(
                    Candidate(
                        catalog_id=catalog.catalog_id,
                        position=row.descriptor.position,
                        descriptor_sha256=row.descriptor.sha256,
                        state="graded" if graded else "unadmitted",
                        admitted_final_json=proposal.raw.strip(b" \t\r\n").decode()
                        if graded and proposal and proposal.raw
                        else None,
                        candidate_map=a.candidate_map if graded and a else None,
                        ticks=a.ticks if graded and a else None,
                        critical_predicates=tuple(sorted(a.critical_predicates))
                        if graded and a
                        else (),
                        algebraic=bool(row.descriptor.admission_gate.algebraic)
                        if graded
                        else False,
                        locally_eligible=row.locally_eligible,
                        active_tier_eligible=row.active_tier_eligible,
                        rejection=row.rejection
                        if graded
                        else (
                            "format_rejected"
                            if row.admission_state == "format_rejected"
                            else "construction_ineligible"
                        ),
                    )
                )
        tier = next(
            c.control_tier_summary.active_tier for c in b.catalogs if c.catalog_id == "base_control"
        )
        primary_family = family_of(source.problem)
        if primary_family == "hp_demo":
            raise ValueError("HP cannot enter tuning allocation")
        groups.append(
            GraphGroup(
                group_id=source.leakage_group_id,
                family=primary_family,
                pool_sha256=domain_hash("tuning-group-catalogs-v1", b.model_dump(mode="json")),
                control_tier=tier,
                candidates=tuple(candidates),
            )
        )
    return TuningGraph(
        evidence_mode="tuning_candidate",
        context_sha256=domain_hash("tuning-frozen-context-v1", freeze.model_dump(mode="json")),
        groups=tuple(groups),
    )


def prepare_graph(
    inventory_raw: bytes, plan_raw: bytes, freeze: TuningFreeze, items: tuple[CatalogInput, ...]
) -> tuple[FixturePlan, tuple[GroupAudit, ...], TuningGraph]:
    plan = validate_eligibility(inventory_raw, plan_raw, freeze, items)
    audits = tuple(audit_catalogs(i) for i in items)
    if any(a.status != "agreed" for a in audits):
        raise AuditBlocked(audits)
    return plan, audits, graph_from_audits(freeze, audits)


def allocate_tuning_catalogs(
    inventory_raw: bytes, plan_raw: bytes, freeze: TuningFreeze, items: tuple[CatalogInput, ...]
) -> AllocationEvidence:
    _, _, graph = prepare_graph(inventory_raw, plan_raw, freeze, items)
    return allocate_graph(graph)


def check_tuning_allocation(
    inventory_raw: bytes,
    plan_raw: bytes,
    freeze: TuningFreeze,
    items: tuple[CatalogInput, ...],
    evidence: AllocationEvidence,
) -> bool:
    _, _, graph = prepare_graph(inventory_raw, plan_raw, freeze, items)
    return check_graph(graph, evidence)
