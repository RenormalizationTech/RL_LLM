"""Scientific acceptance catalogs from fresh reference checks; no allocation/export."""

from cmt_rl.acceptance_fixture_contracts import (
    AcceptanceAnnotation,
    AcceptanceCatalog,
    AcceptanceCatalogBuild,
    AcceptanceCatalogRow,
    AcceptanceReferenceInput,
    admission_rejection,
    catalogs_for_family,
    source_pins_sha256,
    verify_source_pins,
)
from cmt_rl.acceptance_fixture_truth import check_acceptance_reference, reference_final
from cmt_rl.fixture_catalog_construct import ConstructionInput, construct, descriptors, pairs
from cmt_rl.fixture_catalog_contracts import CatalogId, Task, TierSummary
from cmt_rl.private_rubric import commuting_baseline, evaluate_components
from cmt_rl.private_truth_worker import complete_map, parse_final
from cmt_verifier.operator_contracts import OperatorProblem
from cmt_verifier.p1_contracts import P1Problem
from cmt_verifier.rational import CandidateInvalid
from cmt_verifier.sw_contracts import SWProblem


def _annotate(value: AcceptanceReferenceInput, raw: bytes) -> AcceptanceAnnotation:
    """Constructor side only. Independently authored R1 must cross-check later."""
    try:
        candidate = complete_map(value.problem, parse_final(value.problem, raw))
    except CandidateInvalid as exc:
        return AcceptanceAnnotation(
            state="format_rejected",
            ticks=None,
            trace=None,
            reasons=(str(exc.reason),),
            critical_predicates=(),
            reachable_ticks=(),
            candidate_map=None,
        )
    ticks, trace, reasons, critical, reachable = evaluate_components(
        value.problem, value.values(), candidate
    )
    return AcceptanceAnnotation(
        state="graded",
        ticks=ticks,
        trace=trace,
        reasons=reasons,
        critical_predicates=critical,
        reachable_ticks=reachable,
        candidate_map=pairs(candidate),
    )


def _catalog(
    value: AcceptanceReferenceInput,
    context: ConstructionInput | None,
    catalog_id: CatalogId,
    reference_certified: bool,
) -> AcceptanceCatalog:
    rows: list[AcceptanceCatalogRow] = []
    seen: set[bytes] = set()
    abort: str | None = None if reference_certified else "reference_not_certified"
    for descriptor in descriptors(catalog_id):
        if abort:
            rows.append(
                AcceptanceCatalogRow(
                    descriptor=descriptor, construction=None, admission_state="not_run"
                )
            )
            continue
        proposal = None
        try:
            assert context is not None
            proposal = construct(context, catalog_id, descriptor)
            if proposal.raw is None:
                rows.append(
                    AcceptanceCatalogRow(
                        descriptor=descriptor, construction=proposal, admission_state="not_run"
                    )
                )
                continue
            annotation = _annotate(value, proposal.raw)
            if annotation.state == "format_rejected":
                if descriptor.operation == "source_exact":
                    raise ValueError("Exact reference final is not format-admissible")
                rows.append(
                    AcceptanceCatalogRow(
                        descriptor=descriptor,
                        construction=proposal,
                        annotation=annotation,
                        admission_state="format_rejected",
                        rejection="format_rejected",
                    )
                )
                continue
            if annotation.candidate_map != proposal.proposed_map:
                raise ValueError("Parsed map differs from constructor-intended map")
            if descriptor.operation == "source_exact" and annotation.ticks != 4:
                raise ValueError("Exact source final did not grade exact")
            admitted = proposal.raw.strip(b" \t\r\n")
            rejection = admission_rejection(
                descriptor, annotation, admitted, context.source_json.strip(b" \t\r\n"), seen
            )
            seen.add(admitted)  # Rejected graded positions also participate in deduplication.
            rows.append(
                AcceptanceCatalogRow(
                    descriptor=descriptor,
                    construction=proposal,
                    annotation=annotation,
                    admission_state="graded",
                    rejection=rejection,
                    locally_eligible=rejection is None,
                    active_tier_eligible=rejection is None,
                )
            )
        except Exception:
            abort = "internal_error"
            rows.append(
                AcceptanceCatalogRow(
                    descriptor=descriptor, construction=proposal, admission_state="unavailable"
                )
            )
    tiers = ("partial", "noncritical_zero", "critical_fallback")
    positions = {
        t: tuple(
            r.descriptor.position
            for r in rows
            if catalog_id == "base_control"
            and r.locally_eligible
            and r.descriptor.admission_gate.kind == "control_" + t
        )
        for t in tiers
    }
    active = next((t for t in tiers if positions[t]), "none")
    rows = [
        AcceptanceCatalogRow.model_validate(
            r.model_copy(
                update={
                    "active_tier_eligible": r.locally_eligible
                    and (
                        catalog_id != "base_control"
                        or r.descriptor.admission_gate.kind == "control_" + active
                    )
                }
            )
        )
        for r in rows
    ]
    summary = TierSummary.model_validate(
        {"active_tier": active, **{t + "_positions": positions[t] for t in tiers}}
    )
    return AcceptanceCatalog.model_validate(
        {
            "catalog_id": catalog_id,
            "records": tuple(rows),
            "control_tier_summary": summary,
            "state": "complete" if abort is None else "unavailable",
            "abort_reason": abort,
        }
    )


def build_acceptance_catalogs(value: AcceptanceReferenceInput) -> AcceptanceCatalogBuild:
    """Fresh reference check, original bounded nominations, complete private inventory.

    Supplied metadata is not authenticated role membership or custody authority.
    No serialized ReferenceCheck is accepted in place of the fresh child check.
    """
    value = AcceptanceReferenceInput.model_validate(value)
    verify_source_pins()
    reference = check_acceptance_reference(value)
    p = value.problem
    task: Task = (
        "p1" if isinstance(p, P1Problem) else "sw" if isinstance(p, SWProblem) else "normal_order"
    )
    context = None
    if reference.state == "certified":
        baseline = tuple(commuting_baseline(p).items()) if isinstance(p, OperatorProblem) else ()
        context = ConstructionInput(
            task, value.values(), reference_final(value), value.binding_sha256, baseline
        )
    catalogs = tuple(
        _catalog(value, context, cid, reference.state == "certified")
        for cid in catalogs_for_family(p)
    )
    return AcceptanceCatalogBuild(
        input_evidence=value.input_evidence,
        input_sha256=value.sha256,
        binding_sha256=value.binding_sha256,
        source_pins_sha256=source_pins_sha256(),
        source_input=value,
        problem_json=value.problem.model_dump_json().encode(),
        reference_check=reference,
        catalogs=catalogs,
    )


def validate_acceptance_catalogs(
    supplied: AcceptanceCatalogBuild, value: AcceptanceReferenceInput
) -> AcceptanceCatalogBuild:
    """Fresh reference check and full recomputation; record possession grants nothing."""
    supplied = AcceptanceCatalogBuild.model_validate(supplied)
    rebuilt = build_acceptance_catalogs(value)
    if rebuilt.reference_check.state == "unavailable" or any(
        c.state == "unavailable" for c in rebuilt.catalogs
    ):
        return rebuilt
    if supplied != rebuilt:
        raise ValueError("Acceptance input/catalog/annotation/rejection/tier evidence mismatch")
    return supplied
