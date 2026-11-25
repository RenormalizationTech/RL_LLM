"""Synthetic exact SW worked targets and verifier integration."""

import json
from fractions import Fraction

import pytest

from cmt_rl import sw_worked_solution
from cmt_rl.sw_worked_solution import render_sw_training_example
from cmt_verifier import CompletionInput, ContractError, MatrixSeriesRequest, verify_series
from cmt_verifier.contracts import MatrixSeries
from cmt_verifier.p1_contracts import exact
from cmt_verifier.perturbation import ReferenceEncodingError
from cmt_verifier.schrieffer_wolff import matrix_series_final, sw_public_prompt, sw_reference
from cmt_verifier.sw_contracts import SWProblem, validate_matrix_series
from cmt_verifier.sw_oracle import check_sw_series
from tools.audit_sft_physics_steps import audit_sw_steps


def _problem(retained: tuple[int, int] = (2, 0)) -> SWProblem:
    matrix = (
        (-2, Fraction(-1, 2), Fraction(-3, 4), 1),
        (Fraction(-1, 2), 0, 2, 5),
        (Fraction(-3, 4), 2, Fraction(3, 2), Fraction(1, 2)),
        (1, 5, Fraction(1, 2), 0),
    )
    return SWProblem(
        problem_id="sft-sw-synthetic",
        dimension=4,
        basis=("p-low", "q-first", "p-high", "q-second"),
        h0_diagonal=tuple(exact(value) for value in (-1, 2, Fraction(1, 2), 4)),
        v=tuple(tuple(exact(value) for value in row) for row in matrix),
        retained=retained,
    )


def _reversed_coefficients() -> MatrixSeries:
    return (
        ((exact(Fraction(1, 2)), exact(0)), (exact(0), exact(-1))),
        (
            (exact(Fraction(3, 2)), exact(Fraction(-3, 4))),
            (exact(Fraction(-3, 4)), exact(-2)),
        ),
        (
            (exact(Fraction(-115, 42)), exact(Fraction(53, 140))),
            (exact(Fraction(53, 140)), exact(Fraction(-17, 60))),
        ),
    )


def test_independent_displayed_step_audit_rejects_changed_gap() -> None:
    problem = _problem()
    worked = render_sw_training_example(problem).worked_answer
    audit_sw_steps(problem, worked)
    wrong = worked.replace("(1/2) - (2) = -3/2", "(1/2) - (2) = 3/2", 1)
    assert wrong != worked
    with pytest.raises(ValueError, match="displayed-step"):
        audit_sw_steps(problem, wrong)


def test_signed_per_q_off_diagonals_and_canonical_final_round_trip() -> None:
    problem = _problem()
    expected = _reversed_coefficients()
    assert check_sw_series(problem, expected).accepted
    example = render_sw_training_example(problem)
    answer = example.worked_answer
    assert "Use retained order (2, 0) (p-high, p-low)" in answer
    assert "[S1,H0] = -V_od" in answer
    assert "C2 = (1/2)[S1,V_od]_PP" in answer
    assert "C0 = (H0)_PP = [[1/2, 0], [0, -1]]" in answer
    assert "C1 = V_PP = [[3/2, -3/4], [-3/4, -2]]" in answer
    assert "E_2 - E_1 = (1/2) - (2) = -3/2." in answer
    assert "E_0 - E_1 = (-1) - (2) = -3." in answer
    assert "E_2 - E_3 = (1/2) - (4) = -7/2." in answer
    assert "E_0 - E_3 = (-1) - (4) = -5." in answer
    assert "C2_q[2,0] = ((2)*(-1/2)/2)*(1/(-3/2) + 1/(-3)) = 1/2." in answer
    assert "C2_q[2,0] = ((1/2)*(1)/2)*(1/(-7/2) + 1/(-5)) = -17/140." in answer
    assert "The q = 1 contribution in retained order is [[-8/3, 1/2], [1/2, -1/12]]." in answer
    assert (
        "The q = 3 contribution in retained order is [[-1/14, -17/140], [-17/140, -1/5]]." in answer
    )
    assert "C2 = [[-115/42, 53/140], [53/140, -17/60]]." in answer
    assert answer.count("<final>") == answer.count("</final>") == 1
    assert answer.splitlines()[-1] == matrix_series_final(expected)
    request = MatrixSeriesRequest(
        request_id="sw-render",
        problem_id=problem.problem_id,
        group_id="synthetic",
        sample_id="synthetic",
        reference=expected,
    )
    verification = verify_series(request, CompletionInput(raw=answer.encode()))
    assert verification.status == "correct"
    assert verification.coefficients == expected


def test_reversing_retained_order_switches_both_axes_at_each_order() -> None:
    forward = _problem((0, 2))
    swapped = validate_matrix_series(
        tuple(((m[1][1], m[1][0]), (m[0][1], m[0][0])) for m in _reversed_coefficients())
    )
    example = render_sw_training_example(forward)
    assert check_sw_series(forward, swapped).accepted
    assert "Use retained order (0, 2) (p-low, p-high)" in example.worked_answer
    assert "C2_q[0,2] = ((-1/2)*(2)/2)*(1/(-3) + 1/(-3/2)) = 1/2." in example.worked_answer
    assert example.worked_answer.endswith(matrix_series_final(swapped))


def test_degenerate_eliminated_states_contribute_separately() -> None:
    problem = _problem().model_copy(
        update={"h0_diagonal": (exact(-1), exact(2), exact(Fraction(1, 2)), exact(2))}
    )
    example = render_sw_training_example(problem)
    assert "The q = 1 contribution in retained order is [[-8/3, 1/2], [1/2, -1/12]]." in (
        example.worked_answer
    )
    assert "The q = 3 contribution in retained order is [[-1/6, -1/4], [-1/4, -1/3]]." in (
        example.worked_answer
    )
    assert "C2 = [[-17/6, 1/4], [1/4, -5/12]]." in example.worked_answer


def test_public_prompt_is_unchanged_and_separate_from_the_worked_target() -> None:
    problem = _problem()
    example = render_sw_training_example(problem)
    assert example == render_sw_training_example(problem)
    assert example.prompt == sw_public_prompt(problem)
    assert json.loads(example.prompt.splitlines()[1]) == problem.model_dump(mode="json")
    assert "signed gaps are" not in example.prompt
    assert problem.digest() not in example.prompt
    assert example.worked_answer.splitlines()[-1] not in example.prompt


def test_declines_target_with_an_uncertified_coefficient(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = _problem()
    reference = sw_reference(problem)
    c0, c1, c2 = reference.coefficients
    wrong: MatrixSeries = c0, c1, ((c2[0][0], exact(0)), (exact(0), c2[1][1]))
    assert not check_sw_series(problem, wrong).accepted
    monkeypatch.setattr(
        sw_worked_solution,
        "sw_reference",
        lambda _: reference.model_copy(update={"coefficients": wrong}),
    )
    with pytest.raises(ContractError, match="independent BCH certification"):
        render_sw_training_example(problem)


def test_rejects_invalid_domain_and_unencodable_final() -> None:
    problem = _problem()
    invalid = problem.model_copy(update={"retained": (1, 2)})
    with pytest.raises(ContractError, match="Invalid trusted SW problem"):
        render_sw_training_example(invalid)
    unencodable = problem.model_copy(
        update={"h0_diagonal": (exact(-1), exact(2), exact(-(10**12)), exact(4))}
    )
    with pytest.raises(ReferenceEncodingError, match="rational-v1 literal limits"):
        render_sw_training_example(unencodable)
