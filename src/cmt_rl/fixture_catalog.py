"""Private, software-only fixed catalogs using supplied unchanged S1 authority.

This API never certifies truth, selects a fixture or grants production access.
"""

from fractions import Fraction
from typing import Any, Literal

from cmt_rl.fixture_catalog_construct import (
    ConstructionInput,
    construct,
    descriptors,
    keys_for,
    map_digest,
    pairs,
)
from cmt_rl.fixture_catalog_contracts import (
    CatalogId,
    CatalogIntegrityError,
    CatalogPool,
    CatalogRow,
    Construction,
    Descriptor,
    Rejection,
    SoftwareBinding,
    Task,
    TierSummary,
    canonical,
    digest,
    domain_hash,
)
from cmt_rl.fixture_catalog_spec import SPEC_SHA256, plain, software_bindings
from cmt_rl.private_rubric import grade_private, grader_source_digest
from cmt_rl.private_rubric_contracts import (
    Problem,
    RubricAnnotation,
    RubricSpec,
    VerifiedTruth,
    problem_bytes,
)
from cmt_rl.private_truth_worker import complete_map, parse_final, require_authority
from cmt_verifier.operator_contracts import OperatorProblem
from cmt_verifier.p1_contracts import P1Problem
from cmt_verifier.sw_contracts import SWProblem


def _authorize(
    problem: Problem,
    truth: VerifiedTruth,
    binding: SoftwareBinding,
    expected_spec_pin: str,
    rubric: RubricSpec,
) -> tuple[SoftwareBinding, ConstructionInput]:
    if type(expected_spec_pin) is not str or expected_spec_pin != SPEC_SHA256:
        raise CatalogIntegrityError("Unsupported or unpinned catalog specification")
    try:
        binding = SoftwareBinding.model_validate(binding)
        rubric = RubricSpec.model_validate(rubric)
        require_authority(problem, truth)
        known = [
            entry for entry in software_bindings() if entry["binding_sha256"] == binding.sha256
        ]
        if len(known) != 1 or canonical(binding.model_dump(mode="json")) != canonical(
            plain(known[0]["binding"])
        ):
            raise CatalogIntegrityError("Not an approved software binding")
        raw_problem = problem_bytes(problem)
        if (
            truth.identity.case_id != binding.software_case_id
            or truth.identity.purpose != binding.software_purpose
            or binding.problem_sha256 != digest(raw_problem)
            or binding.proposed_final_sha256 != digest(truth.proposed_json)
            or raw_problem != known[0]["problem_json"].encode("utf-8")
            or truth.proposed_json != known[0]["proposed_final_json"].encode("utf-8")
        ):
            raise CatalogIntegrityError("Original software input binding mismatch")
        task: Task = (
            "p1"
            if isinstance(problem, P1Problem)
            else "sw"
            if isinstance(problem, SWProblem)
            else problem.task
        )
        if task != known[0]["task"]:
            raise CatalogIntegrityError("Approved software task mismatch")
        baseline: tuple[tuple[tuple[int, int, int], Fraction], ...] = ()
        if isinstance(problem, OperatorProblem) and task == "normal_order":
            mapping = dict.fromkeys(keys_for(task), Fraction(0))
            # Counts-only baseline, not normal ordering or a new physics derivation.
            for term in problem.input_terms:
                key = (0, term.word.count("adag"), term.word.count("a"))
                mapping[key] += term.coefficient.as_fraction()
            baseline = tuple(mapping.items())
        return binding, ConstructionInput(
            task, truth.coefficients, truth.proposed_json, binding.sha256, baseline
        )
    except CatalogIntegrityError:
        raise
    except Exception as exc:
        raise CatalogIntegrityError("Original process-local software authority required") from exc


def _blank(descriptor: Descriptor) -> dict[str, Any]:
    return dict(
        position=descriptor.position,
        descriptor_sha256=descriptor.sha256,
        construction_reason=None,
        resolved_target_ticks=descriptor.admission_gate.target_ticks,
        resolved_keys=(),
        keep_keys=(),
        changed_keys=(),
        proposed_complete_map_or_null=None,
        raw_json_or_null=None,
        raw_length_or_null=None,
        raw_sha256_or_null=None,
        admission_state="not_run",
        admitted_final_json_or_null=None,
        admitted_sha256_or_null=None,
        candidate_map_sha256_or_null=None,
        annotation_or_null=None,
        local_rejection_or_null=None,
        locally_eligible=False,
        active_tier_eligible=False,
    )


def _construction_row(descriptor: Descriptor, proposal: Construction) -> dict[str, Any]:
    data = _blank(descriptor)
    data.update(
        construction_state="constructed" if proposal.raw is not None else "construction_ineligible",
        construction_reason=proposal.reason,
        resolved_keys=proposal.resolved_keys,
        keep_keys=proposal.keep_keys,
        changed_keys=proposal.changed_keys,
        proposed_complete_map_or_null=proposal.proposed_map,
        raw_json_or_null=proposal.raw,
        raw_length_or_null=None if proposal.raw is None else len(proposal.raw),
        raw_sha256_or_null=None if proposal.raw is None else digest(proposal.raw),
    )
    return data


def _annotation_bindings(
    annotation: RubricAnnotation,
    problem: Problem,
    truth: VerifiedTruth,
    raw: bytes,
    rubric: RubricSpec,
) -> RubricAnnotation:
    annotation = RubricAnnotation.model_validate(annotation)
    if (
        annotation.problem_sha256 != digest(problem_bytes(problem))
        or annotation.truth_sha256 != digest(truth.proposed_json)
        or annotation.candidate_sha256 != digest(raw)
        or annotation.rubric_sha256 != digest(rubric.model_dump_json().encode())
        or annotation.source_sha256 != grader_source_digest()
        or annotation.certificate_sha256 != digest(truth.certificate.model_dump_json().encode())
    ):
        raise CatalogIntegrityError("S1 annotation is not bound to this original call")
    return annotation


def _rejection(
    descriptor: Descriptor,
    annotation: RubricAnnotation,
    admitted: bytes,
    exact: bytes,
    seen: set[bytes],
) -> Rejection | None:
    gate = descriptor.admission_gate
    if admitted in seen:
        return "duplicate_admitted_bytes"
    if annotation.ticks != gate.target_ticks:
        return "target_ticks_mismatch"
    if gate.kind == "equivalent" and admitted == exact:
        return "not_distinct_from_exact"
    if (
        gate.kind in ("critical", "control_critical_fallback")
        and not annotation.critical_predicates
    ):
        return "critical_predicate_required"
    if gate.kind == "control_noncritical_zero" and annotation.critical_predicates:
        return "noncritical_zero_required"
    return None


def _tiers(
    catalog_id: CatalogId, ds: tuple[Descriptor, ...], rows: tuple[CatalogRow, ...]
) -> tuple[TierSummary, tuple[CatalogRow, ...]]:
    groups = {
        tier: tuple(
            r.position
            for d, r in zip(ds, rows, strict=True)
            if d.admission_gate.kind == "control_" + tier and r.locally_eligible
        )
        for tier in ("partial", "noncritical_zero", "critical_fallback")
    }
    active = (
        next((tier for tier in groups if groups[tier]), "none")
        if catalog_id == "base_control"
        else "none"
    )
    if catalog_id != "base_control":
        groups = {tier: () for tier in groups}
    summary = TierSummary.model_validate(
        dict(
            active_tier=active,
            partial_positions=groups["partial"],
            noncritical_zero_positions=groups["noncritical_zero"],
            critical_fallback_positions=groups["critical_fallback"],
        )
    )
    updated = tuple(
        CatalogRow.model_validate(
            r.model_copy(
                update={
                    "active_tier_eligible": r.locally_eligible
                    and (
                        catalog_id != "base_control" or d.admission_gate.kind == "control_" + active
                    )
                }
            )
        )
        for d, r in zip(ds, rows, strict=True)
    )
    return summary, updated


def _pool(
    context: ConstructionInput,
    binding: SoftwareBinding,
    catalog_id: CatalogId,
    ds: tuple[Descriptor, ...],
    rows: tuple[CatalogRow, ...],
    abort_reason: Literal["s1_unavailable", "internal_error"] | None,
) -> CatalogPool:
    summary, rows = _tiers(catalog_id, ds, rows)
    data: dict[str, Any] = dict(
        spec_sha256=SPEC_SHA256,
        software_binding_sha256=binding.sha256,
        catalog_id=catalog_id,
        source_truth_map_sha256=map_digest(context.task, pairs(context.values)),
        exact_final_sha256=digest(context.source_json.strip(b" \t\r\n")),
        descriptors=ds,
        records=rows,
        control_tier_summary=summary,
        state="complete" if abort_reason is None else "unavailable",
        abort_reason=abort_reason,
    )
    # Temporary projection never escapes; final record validates both hashes.
    projection = CatalogPool.model_construct(**data)
    data["pool_content_sha256"] = domain_hash(
        "fixture-s2b-pool-v1", projection.content_projection()
    )
    projection = CatalogPool.model_construct(**data)
    data["execution_sha256"] = domain_hash(
        "fixture-s2b-execution-v1", projection.execution_projection()
    )
    return CatalogPool.model_validate(data)


def build_software_catalog(
    problem: Problem,
    truth: VerifiedTruth,
    binding: SoftwareBinding,
    catalog_id: CatalogId,
    expected_spec_pin: str,
    *,
    rubric: RubricSpec | None = None,
) -> CatalogPool:
    """Visit the complete fixed catalog exactly once; no authority minting or selection.

    Infrastructure failures retain processed rows and reserve all remaining positions.
    Foreign original inputs/authority raise CatalogIntegrityError before any grading.
    """
    rubric = RubricSpec.model_validate(RubricSpec() if rubric is None else rubric)
    binding, context = _authorize(problem, truth, binding, expected_spec_pin, rubric)
    ds = descriptors(catalog_id)
    rows: list[CatalogRow] = []
    seen: set[bytes] = set()
    abort: Literal["s1_unavailable", "internal_error"] | None = None
    for descriptor in ds:
        if abort is not None:
            data = _blank(descriptor)
            data["construction_state"] = "not_evaluated_due_to_abort"
            rows.append(CatalogRow.model_validate(data))
            continue
        try:
            proposal = construct(context, catalog_id, descriptor)
        except Exception:
            abort = "internal_error"
            data = _blank(descriptor)
            data["construction_state"] = "not_evaluated_due_to_abort"
            rows.append(CatalogRow.model_validate(data))
            continue
        data = _construction_row(descriptor, proposal)
        if proposal.raw is None:
            rows.append(CatalogRow.model_validate(data))
            continue
        raw = proposal.raw
        try:
            annotation = _annotation_bindings(
                grade_private(problem, raw, truth, rubric), problem, truth, raw, rubric
            )
            data["annotation_or_null"] = annotation
            if annotation.state == "unavailable":
                abort = "s1_unavailable"
                data["admission_state"] = "unavailable"
            elif annotation.state == "format_rejected":
                data.update(
                    admission_state="format_rejected", local_rejection_or_null="format_rejected"
                )
                if descriptor.operation == "source_exact":
                    abort = "internal_error"
                    data["admission_state"] = "unavailable"
                    data["local_rejection_or_null"] = None
            else:
                admitted = raw.strip(b" \t\r\n")
                parsed = complete_map(problem, parse_final(problem, raw))
                if pairs(parsed) != proposal.proposed_map:
                    raise CatalogIntegrityError("Admitted map differs from nominated map")
                if descriptor.operation == "source_exact" and annotation.ticks != 4:
                    abort = "internal_error"
                    data["admission_state"] = "unavailable"
                else:
                    rejection = _rejection(
                        descriptor,
                        annotation,
                        admitted,
                        context.source_json.strip(b" \t\r\n"),
                        seen,
                    )
                    seen.add(admitted)
                    data.update(
                        admission_state="graded",
                        admitted_final_json_or_null=admitted,
                        admitted_sha256_or_null=digest(admitted),
                        candidate_map_sha256_or_null=map_digest(context.task, pairs(parsed)),
                        local_rejection_or_null=rejection,
                        locally_eligible=rejection is None,
                        active_tier_eligible=rejection is None,
                    )
        except Exception:
            # Internal/unavailable failures cannot become candidate grades or infeasibility.
            # A validated returned annotation, if any, remains diagnostic execution evidence.
            abort = "internal_error"
            data.update(
                admission_state="unavailable",
                admitted_final_json_or_null=None,
                admitted_sha256_or_null=None,
                candidate_map_sha256_or_null=None,
                local_rejection_or_null=None,
                locally_eligible=False,
                active_tier_eligible=False,
            )
        rows.append(CatalogRow.model_validate(data))
    return _pool(context, binding, catalog_id, ds, tuple(rows), abort)


def validate_pool(
    pool: CatalogPool,
    problem: Problem,
    truth: VerifiedTruth,
    binding: SoftwareBinding,
    expected_spec_pin: str,
    *,
    rubric: RubricSpec | None = None,
) -> CatalogPool:
    """Freshly reconstruct every position, including rejected/locally inactive records.

    Full S1 evidence is bound to the supplied original authority before regrading.
    A separately fresh certificate can build a new pool with identical semantic
    content; its execution evidence is distinct and retains its own authority.
    """
    try:
        pool = CatalogPool.model_validate(pool)
    except Exception as exc:
        raise CatalogIntegrityError("Malformed catalog") from exc
    checked_rubric = RubricSpec.model_validate(RubricSpec() if rubric is None else rubric)
    binding, _ = _authorize(problem, truth, binding, expected_spec_pin, checked_rubric)
    for row in pool.records:
        if row.annotation_or_null is not None:
            assert row.raw_json_or_null is not None
            _annotation_bindings(
                row.annotation_or_null, problem, truth, row.raw_json_or_null, checked_rubric
            )
    rebuilt = build_software_catalog(
        problem, truth, binding, pool.catalog_id, expected_spec_pin, rubric=rubric
    )
    if rebuilt.state == "unavailable":
        return rebuilt
    if pool.content_projection() != rebuilt.content_projection() or pool.state != rebuilt.state:
        raise CatalogIntegrityError(
            "Catalog inventory/nomination/annotation/rejection/tier mismatch"
        )
    # Original execution binding and independently rebuilt stable semantics passed.
    return pool
