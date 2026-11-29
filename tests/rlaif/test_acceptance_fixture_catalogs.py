"""Software-shaped catalogs only; no production inventory or role rows."""

import ast
from pathlib import Path

import pytest
from pydantic import ValidationError

from cmt_rl.acceptance_fixture_catalogs import (
    _annotate,
    build_acceptance_catalogs,
    validate_acceptance_catalogs,
)
from cmt_rl.acceptance_fixture_contracts import (
    AcceptanceCatalogBuild,
    AcceptanceReferenceInput,
    admission_rejection,
)
from cmt_rl.fixture_catalog_construct import construct, descriptors, pairs
from cmt_rl.private_truth_worker import complete_map, parse_final
from cmt_verifier.contracts import MatrixSeries, OperatorPolynomial, Series
from cmt_verifier.operator_contracts import OperatorProblem, OperatorReference
from cmt_verifier.p1_contracts import P1Problem, P1Reference, exact
from cmt_verifier.sw_contracts import SWProblem, SWReference
from tests.rlaif.test_acceptance_fixture_truth import software_input


@pytest.fixture
def catalog_input(p1_examples: dict[str, tuple[P1Problem, Series]]) -> AcceptanceReferenceInput:
    p, coefficients = p1_examples["nonzero_cubic"]
    return software_input(p, P1Reference(problem_digest=p.digest(), coefficients=coefficients))


def assert_complete(value: AcceptanceReferenceInput, built: AcceptanceCatalogBuild) -> None:
    assert built.input_evidence == "software_test" and built.role == "judge_acceptance"
    assert built.independent_annotation_status == "pending_R1_cross_check"
    assert built.allocation_status == built.export_status == "not_implemented_stage1"
    assert built.reference_check.state == "certified"
    for pool in built.catalogs:
        assert pool.state == "complete"
        assert tuple(r.descriptor for r in pool.records) == descriptors(pool.catalog_id)
        seen: set[bytes] = set()
        exact = built.catalogs[0].records[0].construction
        assert exact is not None and exact.raw is not None
        for row in pool.records:
            proposal, annotation = row.construction, row.annotation
            assert proposal is not None
            if proposal.raw is None:
                assert row.admission_state == "not_run" and proposal.reason is not None
                continue
            if row.admission_state == "format_rejected":
                assert annotation is not None and annotation.ticks is None
                assert row.rejection == "format_rejected" and not row.locally_eligible
                continue
            assert annotation is not None and annotation.state == "graded"
            parsed = complete_map(value.problem, parse_final(value.problem, proposal.raw))
            assert annotation.candidate_map == proposal.proposed_map == pairs(parsed)
            admitted = proposal.raw.strip(b" \t\r\n")
            assert row.rejection == admission_rejection(
                row.descriptor, annotation, admitted, exact.raw, seen
            )
            seen.add(admitted)
            assert row.locally_eligible == (row.rejection is None)


def test_complete_family_catalogs_and_map_roundtrips(
    p1_examples: dict[str, tuple[P1Problem, Series]],
    sw_examples: dict[str, tuple[SWProblem, MatrixSeries]],
    operator_examples: dict[str, tuple[OperatorProblem, OperatorPolynomial]],
) -> None:
    p, co = p1_examples["nonzero_cubic"]
    s, matrices = sw_examples["degenerate_retained_general_vd"]
    o, terms = operator_examples["a2_adagger2"]
    values = (
        software_input(p, P1Reference(problem_digest=p.digest(), coefficients=co)),
        software_input(s, SWReference(problem_digest=s.digest(), coefficients=matrices)),
        software_input(o, OperatorReference(problem_digest=o.digest(), terms=terms)),
    )
    for value, expected_positions in zip(values, (105, 137, 73), strict=True):
        built = build_acceptance_catalogs(value)
        assert_complete(value, built)
        assert sum(len(c.records) for c in built.catalogs) == expected_positions
        assert AcceptanceCatalogBuild.model_validate(built) == built
        assert AcceptanceCatalogBuild.model_validate_json(built.model_dump_json()) == built
        assert built.problem_json == value.problem.model_dump_json().encode()


@pytest.mark.parametrize(
    ("name", "tier"),
    [
        ("nonzero_cubic", "partial"),
        ("diagonal", "noncritical_zero"),
    ],
)
def test_control_tier_precedence_p1(
    p1_examples: dict[str, tuple[P1Problem, Series]], name: str, tier: str
) -> None:
    p, coefficients = p1_examples[name]
    value = software_input(p, P1Reference(problem_digest=p.digest(), coefficients=coefficients))
    built = build_acceptance_catalogs(value)
    assert_complete(value, built)
    pool = next(c for c in built.catalogs if c.catalog_id == "base_control")
    assert pool.control_tier_summary.active_tier == tier
    for row in pool.records:
        assert row.active_tier_eligible == (
            row.locally_eligible and row.descriptor.admission_gate.kind == "control_" + tier
        )


def test_zero_map_critical_fallback_without_fictitious_sign_flip(
    operator_examples: dict[str, tuple[OperatorProblem, OperatorPolynomial]],
) -> None:
    p, terms = operator_examples["zero_cancellation"]
    value = software_input(p, OperatorReference(problem_digest=p.digest(), terms=terms))
    built = build_acceptance_catalogs(value)
    assert_complete(value, built)
    pool = next(c for c in built.catalogs if c.catalog_id == "base_control")
    assert pool.control_tier_summary.active_tier == "critical_fallback"
    active = [r for r in pool.records if r.active_tier_eligible]
    assert active and all(r.annotation and r.annotation.critical_predicates for r in active)
    equivalents = built.catalogs[1]
    assert not any(
        r.locally_eligible and r.descriptor.admission_gate.algebraic for r in equivalents.records
    )  # A real bounded shortfall, never refill.


def test_deterministic_catalogs_and_fresh_validation(
    catalog_input: AcceptanceReferenceInput,
) -> None:
    built = build_acceptance_catalogs(catalog_input)
    assert validate_acceptance_catalogs(built, catalog_input) == built
    assert build_acceptance_catalogs(catalog_input) == built


def test_rejected_reference_reserves_all_positions(catalog_input: AcceptanceReferenceInput) -> None:
    assert isinstance(catalog_input.reference, P1Reference)
    r = catalog_input.reference
    wrong = r.model_copy(update={"coefficients": (*r.coefficients[:2], exact(7))})
    built = build_acceptance_catalogs(catalog_input.model_copy(update={"reference": wrong}))
    assert built.reference_check.state == "rejected"
    assert all(
        c.state == "unavailable" and c.abort_reason == "reference_not_certified"
        for c in built.catalogs
    )
    assert all(
        r.construction is None and r.annotation is None for c in built.catalogs for r in c.records
    )


def test_unencodable_reference_not_usable_catalog(catalog_input: AcceptanceReferenceInput) -> None:
    assert isinstance(catalog_input.reference, P1Reference)
    r = catalog_input.reference.model_copy(
        update={"coefficients": (exact(10**12), exact(0), exact(0))}
    )
    built = build_acceptance_catalogs(catalog_input.model_copy(update={"reference": r}))
    assert built.reference_check.reason == "bounds"
    assert all(c.state == "unavailable" for c in built.catalogs)


def test_failure_retains_prefix_and_unprocessed_suffix(
    catalog_input: AcceptanceReferenceInput, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failed(context, catalog_id, descriptor):  # type: ignore[no-untyped-def]
        if catalog_id == "critical" and descriptor.position == 2:
            raise RuntimeError("Synthetic failure")
        return construct(context, catalog_id, descriptor)

    monkeypatch.setattr("cmt_rl.acceptance_fixture_catalogs.construct", failed)
    built = build_acceptance_catalogs(catalog_input)
    pool = next(c for c in built.catalogs if c.catalog_id == "critical")
    assert pool.state == "unavailable" and pool.abort_reason == "internal_error"
    assert all(r.construction is not None for r in pool.records[:2])
    assert pool.records[2].admission_state == "unavailable"
    assert all(r.construction is None and r.admission_state == "not_run" for r in pool.records[3:])


def test_nomination_parser_disagreement_is_unavailable(
    catalog_input: AcceptanceReferenceInput, monkeypatch: pytest.MonkeyPatch
) -> None:
    def wrong(context, catalog_id, descriptor):  # type: ignore[no-untyped-def]
        proposal = construct(context, catalog_id, descriptor)
        if catalog_id == "exact":
            return proposal.model_copy(
                update={"raw": b'{"kind":"series","coefficients":["0","0","0"]}'}
            )
        return proposal

    monkeypatch.setattr("cmt_rl.acceptance_fixture_catalogs.construct", wrong)
    built = build_acceptance_catalogs(catalog_input)
    assert built.catalogs[0].state == "unavailable"
    assert not built.catalogs[0].records[0].locally_eligible


def test_forged_evidence_cannot_skip_fresh_reconstruction(
    catalog_input: AcceptanceReferenceInput,
) -> None:
    built = build_acceptance_catalogs(catalog_input)
    forged = built.model_copy(update={"binding_sha256": "0" * 64})
    with pytest.raises(ValueError, match="binding mismatch|evidence mismatch"):
        validate_acceptance_catalogs(forged, catalog_input)
    pool = built.catalogs[-1]
    with pytest.raises(ValidationError):
        type(pool).model_validate(pool.model_copy(update={"records": pool.records[:-1]}))


def test_rejection_precedence_matches_frozen_rules(catalog_input: AcceptanceReferenceInput) -> None:
    raw = b'{"kind":"series","coefficients":["0","0","0"]}'
    annotation = _annotate(catalog_input, raw)
    equivalent = descriptors("equivalent")[0]
    assert (
        admission_rejection(equivalent, annotation, raw, raw, {raw}) == "duplicate_admitted_bytes"
    )
    assert admission_rejection(equivalent, annotation, raw, raw, set()) == "target_ticks_mismatch"
    exact = build_acceptance_catalogs(catalog_input).catalogs[0].records[0]
    assert exact.construction is not None and exact.construction.raw is not None
    correct = exact.construction.raw
    assert exact.annotation is not None
    assert (
        admission_rejection(equivalent, exact.annotation, correct, correct, set())
        == "not_distinct_from_exact"
    )
    critical = descriptors("critical")[0]
    noncritical_zero = annotation.model_copy(update={"ticks": 0, "critical_predicates": ()})
    assert (
        admission_rejection(critical, noncritical_zero, raw, correct, set())
        == "critical_predicate_required"
    )
    control = next(
        d
        for d in descriptors("base_control")
        if d.admission_gate.kind == "control_noncritical_zero"
    )
    critical_zero = annotation.model_copy(update={"ticks": 0, "critical_predicates": ("test",)})
    assert (
        admission_rejection(control, critical_zero, raw, correct, set())
        == "noncritical_zero_required"
    )


def test_never_calls_software_authority_or_solver_entrypoints() -> None:
    root = Path(__file__).resolve().parents[2] / "src/cmt_rl"
    forbidden = {
        "certify_proposed_truth",
        "require_authority",
        "VerifiedTruth",
        "SoftwareBinding",
        "build_software_catalog",
        "solve_abstract",
        "check_abstract",
        "prepare_software_graph",
    }
    for filename in (
        "acceptance_fixture_contracts.py",
        "acceptance_fixture_truth.py",
        "acceptance_fixture_catalogs.py",
    ):
        tree = ast.parse((root / filename).read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not forbidden.intersection(names | attrs)


def test_format_rejection_retains_raw_and_continues(
    catalog_input: AcceptanceReferenceInput, monkeypatch: pytest.MonkeyPatch
) -> None:
    def malformed(context, catalog_id, descriptor):  # type: ignore[no-untyped-def]
        proposal = construct(context, catalog_id, descriptor)
        if catalog_id == "critical" and descriptor.position == 0:
            return proposal.model_copy(update={"raw": b"{"})
        return proposal

    monkeypatch.setattr("cmt_rl.acceptance_fixture_catalogs.construct", malformed)
    built = build_acceptance_catalogs(catalog_input)
    pool = next(c for c in built.catalogs if c.catalog_id == "critical")
    assert pool.state == "complete"
    first = pool.records[0]
    assert first.construction is not None and first.construction.raw == b"{"
    assert first.admission_state == first.rejection == "format_rejected"
    assert first.annotation is not None and first.annotation.reasons == ("json",)
    assert first.annotation.ticks is None and not first.locally_eligible
    assert all(r.construction is not None for r in pool.records[1:])


def test_same_five_manual_cases_identical_context_catalogs_and_R1() -> None:
    from cmt_rl import acceptance_fixture_catalogs as accept
    from cmt_rl import tuning_fixture_catalogs as tune
    from cmt_rl.acceptance_fixture_allocation import compare_annotation as acceptance_R1
    from cmt_rl.acceptance_fixture_contracts import Reference, catalogs_for_family
    from cmt_rl.fixture_catalog_construct import ConstructionInput
    from cmt_rl.fixture_catalog_contracts import Task
    from cmt_rl.fixture_catalog_spec import software_bindings
    from cmt_rl.private_rubric import commuting_baseline
    from cmt_rl.private_rubric_contracts import Problem
    from cmt_rl.tuning_fixture_allocation import compare_annotation as tuning_R1
    from tests.rlaif.test_acceptance_fixture_truth import software_input as acceptance_input
    from tests.rlaif.test_tuning_fixture_truth import software_input as tuning_input

    cases = positions = compared = 0
    for entry in software_bindings():
        if entry["task"] in ("hp_plus", "hp_minus"):
            continue
        problem: Problem
        if entry["task"] == "p1":
            problem = P1Problem.model_validate_json(entry["problem_json"])
        elif entry["task"] == "sw":
            problem = SWProblem.model_validate_json(entry["problem_json"])
        else:
            problem = OperatorProblem.model_validate_json(entry["problem_json"])
        parsed = parse_final(problem, entry["proposed_final_json"].encode())
        ref: Reference
        if isinstance(problem, P1Problem):
            ref = P1Reference.model_validate(
                {"problem_digest": problem.digest(), "coefficients": parsed}
            )
            task: Task = "p1"
        elif isinstance(problem, SWProblem):
            ref = SWReference.model_validate(
                {"problem_digest": problem.digest(), "coefficients": parsed}
            )
            task = "sw"
        else:
            ref = OperatorReference.model_validate(
                {"problem_digest": problem.digest(), "terms": parsed}
            )
            task = "normal_order"
        av, tv = acceptance_input(problem, ref), tuning_input(problem, ref)
        baseline = (
            tuple(commuting_baseline(problem).items())
            if isinstance(problem, OperatorProblem)
            else ()
        )
        context = ConstructionInput(
            task,
            av.values(),
            entry["proposed_final_json"].encode(),
            entry["binding_sha256"],
            baseline,
        )
        for cid in catalogs_for_family(problem):
            left, right = (
                tune._catalog(tv, context, cid, True),
                accept._catalog(av, context, cid, True),
            )
            assert left == right
            positions += len(left.records)
            for row in right.records:
                if row.construction is not None and row.construction.raw is not None:
                    a, t = acceptance_R1(av, row).to_json(), tuning_R1(tv, row).to_json()
                    a.pop("reference_id")
                    t.pop("reference_id")
                    assert a == t
                    compared += 1
        cases += 1
    assert cases == 5 and positions == 493 and compared > 0
