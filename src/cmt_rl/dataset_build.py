"""Resolve a complete frozen software pool before any group-level allocation."""

import hashlib
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from cmt_rl.dataset_keys import (
    ORDINARY_P1,
    STRUCTURAL_P1,
    active_words,
    canonical_json,
    digest,
    eligibility,
    family_of,
    inversions,
    is_structural,
    leakage_group_id,
)
from cmt_rl.dataset_pool import generate_candidate
from cmt_rl.dataset_protocol import (
    FINAL_TARGETS,
    Assignment,
    BuildConfig,
    Candidate,
    Counts,
    ExclusionGroup,
    ExclusionRegistry,
    FamilyCounts,
    FileHash,
    InspectionInventory,
    Oracle,
    Partition,
    PoolAuditRow,
    PoolConfig,
    PoolReport,
    PrimaryFamily,
    PrivateRow,
    Problem,
    PublicRow,
    Reference,
    Role,
)
from cmt_verifier.operator_contracts import OperatorProblem
from cmt_verifier.operator_oracle import check_operator_polynomial
from cmt_verifier.operators import operator_final, operator_public_prompt, operator_reference
from cmt_verifier.p1_contracts import P1Problem
from cmt_verifier.p1_oracle import check_energy_series
from cmt_verifier.perturbation import energy_reference, public_prompt, series_final
from cmt_verifier.schrieffer_wolff import matrix_series_final, sw_public_prompt, sw_reference
from cmt_verifier.sw_contracts import SWProblem
from cmt_verifier.sw_oracle import check_sw_series

FAMILIES: tuple[PrimaryFamily, ...] = ("p1", "sw", "normal_order")
PARTITIONS: tuple[Partition, ...] = ("train", "ml_development", "parameter_test", "structural_test")


class DatasetError(ValueError):
    pass


class ShortfallError(DatasetError):
    def __init__(self, report: PoolReport) -> None:
        super().__init__("Frozen candidate pool shortfall: " + "; ".join(report.shortfalls))
        self.report = report
        self.inventory: InspectionInventory | None = None


class InspectedBuildError(DatasetError):
    def __init__(self, message: str, inventory: InspectionInventory, report: PoolReport) -> None:
        super().__init__(message)
        self.inventory = inventory
        self.report = report


@dataclass(frozen=True)
class ResolvedGroup:
    family: PrimaryFamily
    key: str
    label: str
    representative: Candidate


@dataclass(frozen=True)
class BuildProduct:
    public: tuple[PublicRow, ...]
    private: tuple[PrivateRow, ...]
    report: PoolReport
    pool_sha256: str
    future_exclusions: tuple[ExclusionGroup, ...]
    inventory: InspectionInventory
    pending_inventory: Path | None = None


def render_public(problem: Problem) -> str:
    if isinstance(problem, P1Problem):
        return public_prompt(problem)
    if isinstance(problem, SWProblem):
        return sw_public_prompt(problem)
    return operator_public_prompt(problem)


def source_hashes() -> tuple[FileHash, ...]:
    import cmt_rl
    import cmt_verifier

    rows = []
    for package in (cmt_rl, cmt_verifier):
        root = Path(cast(str, package.__file__)).parent
        for path in sorted(root.rglob("*.py")):
            rows.append(
                FileHash(
                    path=package.__name__ + "/" + path.relative_to(root).as_posix(),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
    return tuple(rows)


def _requirements(counts: FamilyCounts) -> dict[tuple[PrimaryFamily, str], int]:
    result: dict[tuple[PrimaryFamily, str], int] = {}
    for family in FAMILIES:
        c = cast(Counts, getattr(counts, family))
        ordinary = c.train + c.ml_development + c.parameter_test
        if family == "p1":
            result.update({(family, label): ordinary // 4 for label in ORDINARY_P1})
            result.update({(family, label): c.structural_test // 2 for label in STRUCTURAL_P1})
        else:
            prefix = "sw" if family == "sw" else "normal"
            result[(family, prefix + "_ordinary")] = ordinary
            result[(family, prefix + "_structural")] = c.structural_test
    return result


def _shortfalls(groups: tuple[ResolvedGroup, ...], counts: FamilyCounts) -> tuple[str, ...]:
    available: dict[tuple[PrimaryFamily, str], int] = defaultdict(int)
    for group in groups:
        available[(group.family, group.label)] += 1
    return tuple(
        f"{family}/{label}: need {needed}, available {available[(family, label)]}"
        for (family, label), needed in sorted(_requirements(counts).items())
        if available[(family, label)] < needed
    )


def _resolve_pool(
    config: PoolConfig,
    registry: ExclusionRegistry,
    candidates: tuple[Candidate | None, ...],
    jobs: tuple[tuple[PoolConfig, PrimaryFamily, int], ...],
    audit: list[PoolAuditRow],
) -> tuple[tuple[ResolvedGroup, ...], PoolReport]:
    if len(candidates) != len(jobs):
        raise DatasetError("Pool cardinality mismatch")
    excluded = {row.leakage_group_id for row in registry.groups}
    grouped: dict[str, list[tuple[Candidate, str | None]]] = defaultdict(list)
    patterns: set[tuple[str, ...]] = set()
    for candidate, (_, family, index) in zip(candidates, jobs, strict=True):
        if candidate is None:
            audit.append(
                PoolAuditRow(
                    family=family,
                    index=index,
                    full_instance_hash=None,
                    leakage_group_id=None,
                    predicate=None,
                    excluded=False,
                    rejection="proposal_attempts_exhausted",
                )
            )
            continue
        if (
            candidate.family != family
            or candidate.index != index
            or family_of(candidate.problem) != family
        ):
            raise DatasetError("Pool identity/family mismatch")
        key = leakage_group_id(candidate.problem)
        audit.append(
            PoolAuditRow(
                family=family,
                index=index,
                full_instance_hash=candidate.problem.digest(),
                leakage_group_id=key,
                predicate=None,
                excluded=key in excluded,
                rejection="resolution_incomplete",
            )
        )
        label = eligibility(candidate.problem)
        audit[-1] = audit[-1].model_copy(
            update={
                "predicate": label,
                "rejection": None if label else "ineligible_raw_structure",
            }
        )
        grouped[key].append((candidate, label))
        if isinstance(candidate.problem, OperatorProblem):
            patterns.update(
                word for word in active_words(candidate.problem) if inversions(word) >= 3
            )
    resolved = []
    promotions = []
    for key, rows in sorted(grouped.items()):
        if key in excluded:
            continue
        structural = {label for _, label in rows if label is not None and is_structural(label)}
        ordinary = {label for _, label in rows if label is not None and not is_structural(label)}
        if structural and ordinary:
            promotions.append(key)
        labels = structural or ordinary
        if not labels:
            continue
        # Family predicates are mutually exclusive for a fixed descriptor,
        # except equivalent raw presentations may promote an ordinary group.
        label = sorted(labels)[0]
        representatives = [candidate for candidate, predicate in rows if predicate == label]
        representative = min(representatives, key=lambda row: (row.problem.digest(), row.index))
        if eligibility(representative.problem) != label:
            raise DatasetError("Representative fails its raw eligibility predicate")
        resolved.append(ResolvedGroup(representative.family, key, label, representative))
    groups = tuple(resolved)
    available = tuple(
        (family, label, sum(g.family == family and g.label == label for g in groups))
        for family, label in sorted(_requirements(FINAL_TARGETS))
    )

    def adjoint(word: tuple[str, ...]) -> tuple[str, ...]:
        return tuple("adag" if token == "a" else "a" for token in reversed(word))

    report = PoolReport(
        rows=tuple(audit),
        structural_promotions=tuple(promotions),
        available_groups=available,
        raw_structural_patterns=tuple(sorted(patterns)),
        raw_structural_adjoint_classes=len({min(word, adjoint(word)) for word in patterns}),
        shortfalls=_shortfalls(groups, config.counts),
        final_target_shortfalls=_shortfalls(groups, FINAL_TARGETS),
    )
    return groups, report


def inspection_inventory(
    config: PoolConfig,
    registry: ExclusionRegistry,
    candidates: tuple[Candidate | None, ...],
    jobs: tuple[tuple[PoolConfig, PrimaryFamily, int], ...],
    report: PoolReport,
) -> InspectionInventory:
    families = {row.leakage_group_id: row.family for row in registry.groups}
    for row in report.rows:
        if row.leakage_group_id:
            families[row.leakage_group_id] = row.family
    future = tuple(
        ExclusionGroup(family=families[key], leakage_group_id=key) for key in sorted(families)
    )
    pool_sha256 = digest([row.model_dump(mode="json") if row else None for row in candidates])
    return InspectionInventory(
        purpose=(
            "pending_sealed_pool_inspection"
            if getattr(config, "stage", None) == "sealed_ml"
            else "software_validation_inspection"
        ),
        config_sha256=digest(config.model_dump(mode="json")),
        pool_sha256=pool_sha256,
        groups=future,
        attempted_rows=min(len(candidates), len(jobs)),
        constructed_rows=sum(row is not None for row in candidates[: len(jobs)]),
        construction_failures=tuple(
            PoolAuditRow(
                family=family,
                index=index,
                full_instance_hash=None,
                leakage_group_id=None,
                predicate=None,
                excluded=False,
                rejection="proposal_attempts_exhausted",
            )
            for candidate, (_, family, index) in zip(candidates, jobs, strict=False)
            if candidate is None
        ),
    )


def resolve_pool(
    config: PoolConfig,
    registry: ExclusionRegistry,
    candidates: tuple[Candidate | None, ...],
    jobs: tuple[tuple[PoolConfig, PrimaryFamily, int], ...],
) -> tuple[tuple[ResolvedGroup, ...], PoolReport]:
    """Retain every successfully keyed prefix even if a later row is invalid."""
    audit: list[PoolAuditRow] = []
    try:
        return _resolve_pool(config, registry, candidates, jobs, audit)
    except Exception as exc:
        report = PoolReport(
            rows=tuple(audit),
            structural_promotions=(),
            available_groups=(),
            raw_structural_patterns=(),
            raw_structural_adjoint_classes=0,
            shortfalls=("Pool resolution failed",),
            final_target_shortfalls=(),
        )
        inventory = inspection_inventory(config, registry, candidates, jobs, report)
        raise InspectedBuildError(
            "Pool resolution failed; successfully grouped prefix retained", inventory, report
        ) from exc


def allocate(
    config: PoolConfig, groups: tuple[ResolvedGroup, ...]
) -> tuple[tuple[Assignment, Candidate], ...]:
    buckets: dict[tuple[PrimaryFamily, str], list[ResolvedGroup]] = defaultdict(list)
    for group in groups:
        buckets[(group.family, group.label)].append(group)
    for rows in buckets.values():
        rows.sort(
            key=lambda group: digest(
                (config.seed, config.salt, "allocation", group.family, group.key)
            )
        )
    selected: list[tuple[Assignment, Candidate]] = []
    for family in FAMILIES:
        counts = cast(Counts, getattr(config.counts, family))
        for partition in PARTITIONS:
            count = cast(int, getattr(counts, partition))
            labels = (
                (STRUCTURAL_P1 if partition == "structural_test" else ORDINARY_P1)
                if family == "p1"
                else (
                    ("sw_" if family == "sw" else "normal_")
                    + ("structural" if partition == "structural_test" else "ordinary"),
                )
            )
            amount = count // len(labels)
            picked = []
            for label in labels:
                bucket = buckets[(family, label)]
                if len(bucket) < amount:
                    raise DatasetError("Allocation shortfall after feasibility gate")
                picked.extend(bucket[:amount])
                del bucket[:amount]
            picked.sort(
                key=lambda group: digest((config.seed, config.salt, "development-role", group.key))
            )
            roles = cast(
                tuple[Role, ...],
                (
                    (
                        ("model_selection",) * (count // 2)
                        + ("judge_rubric_tuning",) * (count // 4)
                        + ("judge_acceptance",) * (count // 4)
                    )
                    if partition == "ml_development"
                    else ()
                ),
            )
            for i, group in enumerate(picked):
                assignment = Assignment(
                    example_id=group.representative.problem.problem_id,
                    leakage_group_id=group.key,
                    family=family,
                    partition=partition,
                    development_role=roles[i] if roles else None,
                    predicate=group.label,
                )
                selected.append((assignment, group.representative))
    keys = [assignment.leakage_group_id for assignment, _ in selected]
    if len(keys) != len(set(keys)):
        raise DatasetError("Canonical group crosses allocations")
    return tuple(sorted(selected, key=lambda row: row[0].example_id))


def certify(assignment: Assignment, candidate: Candidate) -> tuple[PublicRow, PrivateRow]:
    problem = candidate.problem
    reference: Reference
    oracle: Oracle
    if isinstance(problem, P1Problem):
        reference = energy_reference(problem)
        oracle = check_energy_series(problem, reference.coefficients)
        series_final(reference.coefficients)
    elif isinstance(problem, SWProblem):
        reference = sw_reference(problem)
        oracle = check_sw_series(problem, reference.coefficients)
        matrix_series_final(reference.coefficients)
    else:
        reference = operator_reference(problem)
        oracle = check_operator_polynomial(problem, reference.terms)
        operator_final(reference.terms)
    if not oracle.accepted:
        raise DatasetError("Independent oracle certification failed")
    return (
        PublicRow(example_id=assignment.example_id, problem=problem, prompt=render_public(problem)),
        PrivateRow(
            assignment=assignment,
            full_instance_hash=problem.digest(),
            reference=reference,
            oracle=oracle,
            candidate_index=candidate.index,
        ),
    )


def _build_product(
    config: PoolConfig,
    registry: ExclusionRegistry,
    *,
    workers: int = 1,
    candidates: tuple[Candidate | None, ...] | None = None,
    inspection_output: Path | None = None,
) -> BuildProduct:
    config = type(config).model_validate(config)
    registry = ExclusionRegistry.model_validate(registry)
    registry_bytes = (canonical_json(registry.model_dump(mode="json")) + "\n").encode()
    if hashlib.sha256(registry_bytes).hexdigest() != config.exclusion_registry_sha256:
        raise DatasetError("Pinned exclusion registry mismatch")
    if type(workers) is not int or not 1 <= workers <= 4:
        raise DatasetError("Workers must be an integer in [1,4]")
    jobs = tuple(
        (config, family, index)
        for family in FAMILIES
        for index in range(getattr(config.pool_caps, family))
    )
    if candidates is None:
        if workers == 1:
            candidates = tuple(generate_candidate(job) for job in jobs)
        else:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                candidates = tuple(pool.map(generate_candidate, jobs))
    try:
        groups, report = resolve_pool(config, registry, candidates, jobs)
    except InspectedBuildError as exc:
        if inspection_output is not None:
            exc.inventory.write_new(inspection_output)
        raise
    inventory = inspection_inventory(config, registry, candidates, jobs, report)
    future = inventory.groups
    pool_sha256 = inventory.pool_sha256
    if inspection_output is not None:
        inventory.write_new(inspection_output)
    if report.shortfalls:
        failure = ShortfallError(report)
        failure.inventory = inventory
        raise failure
    try:
        selected = allocate(config, groups)
        rows = tuple(certify(assignment, candidate) for assignment, candidate in selected)
    except Exception as exc:
        raise InspectedBuildError(
            "Allocation/reference/certification failed; inspected inventory retained",
            inventory,
            report,
        ) from exc
    return BuildProduct(
        public=tuple(row[0] for row in rows),
        private=tuple(row[1] for row in rows),
        report=report,
        pool_sha256=pool_sha256,
        future_exclusions=future,
        inventory=inventory,
    )


def build_product(
    config: BuildConfig,
    registry: ExclusionRegistry,
    *,
    workers: int = 1,
    candidates: tuple[Candidate | None, ...] | None = None,
    inspection_output: Path | None = None,
) -> BuildProduct:
    """Stage-A entrypoint remains software-only; stage B has its own freeze gate."""
    config = BuildConfig.model_validate(config)
    return _build_product(
        config,
        registry,
        workers=workers,
        candidates=candidates,
        inspection_output=inspection_output,
    )
