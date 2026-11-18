"""Frozen manual rubric traces, independently expressed as exact full maps."""

import json
from fractions import Fraction
from pathlib import Path

import pytest
from pydantic import ValidationError

from cmt_rl.private_fixture_transforms import serialize_map
from cmt_rl.private_rubric import coordinates, evaluate_components, grade_private
from cmt_rl.private_rubric_contracts import ComponentTrace, RubricSpec, TruthIdentity, VerifiedTruth
from cmt_rl.private_truth_worker import certify_proposed_truth, complete_map
from cmt_verifier.contracts import ContractError

RULES = json.loads(Path("results/reviews/judge_fixture_software_design.json").read_text())
PLAN = RULES["software_anchor_check_plan"]


def ordered(problem, values):
    return tuple((key, Fraction(values.get(key, 0))) for key in coordinates(problem))


@pytest.mark.parametrize("name", ["P1_nonzero_cubic", "P1_diagonal_zero_e2"])
def test_seven_p1_manual_traces(name, p1_examples):
    problem, _ = p1_examples["nonzero_cubic" if name == "P1_nonzero_cubic" else "diagonal"]
    fixture = PLAN[name]
    truth = ordered(problem, {(i, 0, 0): v for i, v in enumerate(fixture["truth"])})
    for case in fixture["cases"]:
        candidate = ordered(problem, {(i, 0, 0): v for i, v in enumerate(case["candidate"])})
        ticks, trace, *_ = evaluate_components(problem, truth, candidate)
        assert ticks == int(case["score"] * 4)
        assert len(trace.coordinates) == 3


def test_six_sw_manual_traces(sw_examples):
    problem, coefficients = sw_examples["degenerate_retained_general_vd"]
    truth = complete_map(problem, coefficients)
    for case in PLAN["SW_degenerate_retained_general_vd"]["cases"]:
        data = dict(truth)
        for order, field in ((1, "A1"), (2, "A2")):
            if field in case:
                for i in range(2):
                    for j in range(2):
                        data[(order, i, j)] = Fraction(case[field][i][j])
        ticks, trace, *_ = evaluate_components(problem, truth, ordered(problem, data))
        assert ticks == int(case["score"] * 4)
        assert len(trace.coordinates) == 12
        assert trace.independent_essential_count == 3


def test_six_normal_manual_traces(operator_examples):
    problem, coefficients = operator_examples["a2_adagger2"]
    truth = complete_map(problem, coefficients)
    for case in PLAN["normal_a2_adagger2"]["cases"]:
        data = {(0, p, p): value for p, value in zip((2, 1, 0), case["candidate"], strict=True)}
        ticks, trace, *_ = evaluate_components(problem, truth, ordered(problem, data))
        assert ticks == int(case["score"] * 4)
        assert len(trace.coordinates) == 15 and trace.independent_essential_count == 2


def test_two_zero_manual_traces(operator_examples):
    problem, coefficients = operator_examples["zero_cancellation"]
    truth = complete_map(problem, coefficients)
    assert len(truth) == 15 and all(value == 0 for _, value in truth)
    assert evaluate_components(problem, truth, truth)[0] == 4
    assert evaluate_components(problem, truth, ordered(problem, {(0, 0, 0): 1}))[0] == 0


def test_synthetic_basis_and_exact_first_traces(sw_examples):
    # Synthetic coefficient vectors only; no new Hamiltonian or certification claim.
    problem, _ = sw_examples["degenerate_retained_general_vd"]
    truth = ordered(problem, {(2, 0, 0): -1, (2, 0, 1): -2, (2, 1, 0): -2, (2, 1, 1): -3})
    swapped = ordered(problem, {(2, 0, 0): -3, (2, 0, 1): -2, (2, 1, 0): -2, (2, 1, 1): -1})
    result = evaluate_components(problem, truth, swapped)
    assert result[0] == 0 and "differing_public_alternative" in result[3]
    assert evaluate_components(problem, truth, truth)[0] == 4


@pytest.mark.parametrize("name,key", [("hp_plus", (1, 0, 1)), ("hp_minus", (1, 1, 0))])
def test_four_hp_manual_traces(operator_examples, name, key):
    problem, coefficients = operator_examples[name]
    truth = complete_map(problem, coefficients)
    assert evaluate_components(problem, truth, truth)[0] == 4
    data = dict(truth)
    data[key] -= Fraction(1, 4)
    assert evaluate_components(problem, truth, ordered(problem, data))[0] == 0


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "foreign", "not_fraction"])
def test_pure_evaluator_demands_complete_map(p1_examples, mutation):
    problem, coefficients = p1_examples["nonzero_cubic"]
    truth = complete_map(problem, coefficients)
    invalid = {
        "missing": truth[:-1],
        "duplicate": truth[:-1] + truth[:1],
        "foreign": (((99, 0, 0), Fraction(0)),) + truth[1:],
        "not_fraction": tuple((k, int(v)) for k, v in truth),
    }[mutation]
    with pytest.raises(ContractError):
        evaluate_components(problem, truth, invalid)


@pytest.mark.parametrize("version", [True, 1.0, "1"])
def test_strict_rubric_versions(version):
    with pytest.raises(ValidationError):
        RubricSpec(schema_version=version)


def test_masks_cannot_overlap_or_omit():
    fields = dict(
        coordinates=((0, 0, 0), (1, 0, 0), (2, 0, 0)),
        mandatory=((0, 0, 0),),
        essential=(),
        secondary=(),
        zero=((1, 0, 0), (2, 0, 0)),
        exact=(),
        independent_essential_count=0,
        independent_essential_exact=0,
    )
    ComponentTrace(**fields)
    for change in ({"zero": ((0, 0, 0),)}, {"mandatory": ()}, {"exact": ((99, 0, 0),)}):
        with pytest.raises(ValidationError):
            ComponentTrace(**dict(fields, **change))


@pytest.mark.parametrize(
    "raw",
    [
        b'{"kind":"series","coefficients":["0","1","0**0"]}',
        b'{"kind":"series","coefficients":["0","1","2**256"]}',
        b'{"kind":"series","coefficients":["0","1","1_000"]}',
        b'{"kind":"series","coefficients":["0","1",true]}',
        b'{"kind":"series","k\\u0069nd":"series","coefficients":["0","1","-1/2"]}',
        b'{"kind":"operator_polynomial","terms":[]}',
        b"{} {}",
        b"\xff",
    ],
)
def test_wrapper_format_reject_not_scored(raw, p1_examples):
    problem, coefficients = p1_examples["nonzero_cubic"]
    truth = certify_proposed_truth(
        problem,
        serialize_map(problem, dict(complete_map(problem, coefficients))),
        TruthIdentity(case_id="manual-cubic", purpose="manual_software"),
    )
    assert isinstance(truth, VerifiedTruth)
    annotation = grade_private(problem, raw, truth)
    assert annotation.state == "format_rejected"
    assert annotation.ticks is None and not annotation.judge_eligible


def test_partial_with_wrong_secondary_and_sign_zero_distinction(sw_examples):
    problem, coefficients = sw_examples["degenerate_retained_general_vd"]
    truth = complete_map(problem, coefficients)
    data = dict(truth)
    data[(2, 1, 1)] *= 2
    assert evaluate_components(problem, truth, ordered(problem, data))[0] == 2
    data[(1, 0, 0)] *= 2
    assert evaluate_components(problem, truth, ordered(problem, data))[0] == 0
    data = dict(truth)
    data[(2, 1, 1)] = Fraction(0)
    assert "opposite_sign" not in evaluate_components(problem, truth, ordered(problem, data))[3]
    data[(2, 1, 1)] = Fraction(2)
    assert "opposite_sign" in evaluate_components(problem, truth, ordered(problem, data))[3]


def test_equivalent_zero_and_duplicates(operator_examples):
    problem, coefficients = operator_examples["zero_cancellation"]
    truth = certify_proposed_truth(
        problem,
        b'{"kind":"operator_polynomial","terms":[]}',
        TruthIdentity(case_id="manual-zero", purpose="manual_software"),
    )
    assert isinstance(truth, VerifiedTruth)
    term = {"eta_power": 0, "p": 0, "q": 0, "coefficient": "(2-2)/3"}
    raw = json.dumps({"kind": "operator_polynomial", "terms": [term]}).encode()
    assert grade_private(problem, raw, truth).ticks == 4
    raw = json.dumps({"kind": "operator_polynomial", "terms": [term, term]}).encode()
    assert grade_private(problem, raw, truth).state == "format_rejected"


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": True},
        {"schema_version": 1.0},
        {"version": "foreign"},
        {"max_transform_attempts": 2},
        {"max_transform_attempts": True},
        {"foreign": "injected"},
    ],
)
def test_forged_rubric_instances_revalidated(change):
    forged = RubricSpec().model_copy(update=change)
    with pytest.raises(ValidationError):
        RubricSpec.model_validate(forged)


@pytest.mark.parametrize(
    "change",
    [
        {"ticks": 0},
        {"judge_eligible": False},
        {"state": "unavailable"},
        {"reasons": ()},
        {"reachable_ticks": (4, 0)},
        {"reachable_ticks": (0,)},
        {"critical_predicates": ("opposite_sign",)},
    ],
)
def test_annotation_state_and_trace_coherence(change, p1_examples):
    from cmt_rl.private_rubric_contracts import RubricAnnotation

    problem, values = p1_examples["nonzero_cubic"]
    raw = serialize_map(problem, dict(complete_map(problem, values)))
    truth = certify_proposed_truth(
        problem, raw, TruthIdentity(case_id="schema", purpose="manual_software")
    )
    assert isinstance(truth, VerifiedTruth)
    annotation = grade_private(problem, raw, truth)
    with pytest.raises(ValidationError):
        RubricAnnotation.model_validate(annotation.model_copy(update=change))


def test_trace_counts_recomputed_from_masks(sw_examples):
    problem, values = sw_examples["degenerate_retained_general_vd"]
    trace = evaluate_components(
        problem, complete_map(problem, values), complete_map(problem, values)
    )[1]
    for change in (
        {"independent_essential_count": 6},
        {"independent_essential_exact": 2},
        {"coordinates": trace.coordinates[:-1]},
    ):
        with pytest.raises(ValidationError):
            ComponentTrace.model_validate(trace.model_copy(update=change))


@pytest.mark.parametrize(
    "change",
    [
        {"coordinates": ((99, 99, 99),)},
        {"coordinates": ((2, 0, 0), (1, 0, 0), (0, 0, 0))},
        {"mandatory": ()},
        {"mandatory": ((2, 0, 0),), "essential": ((0, 0, 0),)},
        {"essential": ((1, 0, 0),), "secondary": ((2, 0, 0),)},
        {"exact": ((2, 0, 0), (1, 0, 0), (0, 0, 0))},
        {"coordinates": ((True, 0, 0), (1, 0, 0), (2, 0, 0))},
        {"independent_essential_count": 7, "independent_essential_exact": 6},
    ],
)
def test_closed_family_domain_and_metadata(change, p1_examples):
    problem, values = p1_examples["nonzero_cubic"]
    trace = evaluate_components(
        problem, complete_map(problem, values), complete_map(problem, values)
    )[1]
    with pytest.raises(ValidationError):
        ComponentTrace.model_validate(trace.model_copy(update=change))


def test_sw_truth_masks_require_symmetric_cell_pairs(sw_examples):
    problem, values = sw_examples["degenerate_retained_general_vd"]
    trace = evaluate_components(
        problem, complete_map(problem, values), complete_map(problem, values)
    )[1]
    essential = tuple(k for k in trace.essential if k != (2, 1, 0))
    zero = tuple(sorted(trace.zero + ((2, 1, 0),)))
    with pytest.raises(ValidationError):
        ComponentTrace.model_validate(
            trace.model_copy(update={"essential": essential, "zero": zero})
        )
