"""Synthetic exact P1 worked solutions and verifier integration."""

import json
from fractions import Fraction

import pytest

from cmt_rl import p1_worked_solution
from cmt_rl.p1_worked_solution import render_p1_training_example
from cmt_verifier import CompletionInput, ContractError, verify_series
from cmt_verifier.contracts import Series, SeriesRequest
from cmt_verifier.p1_contracts import P1Problem, RationalComplex, exact
from cmt_verifier.p1_oracle import check_energy_series
from cmt_verifier.perturbation import (
    ReferenceEncodingError,
    energy_reference,
    public_prompt,
    series_final,
)


def _problem(
    energies: tuple[int | Fraction, ...],
    target: int,
    diagonal: int | Fraction,
    couplings: dict[int, tuple[int | Fraction, int | Fraction]],
) -> P1Problem:
    dimension = len(energies)
    zero = RationalComplex(real=exact(0))
    matrix = [[zero for _ in energies] for _ in energies]
    matrix[target][target] = RationalComplex(real=exact(diagonal))
    for m, (real, imag) in couplings.items():
        matrix[target][m] = RationalComplex(real=exact(real), imag=exact(imag))
        matrix[m][target] = matrix[target][m].conjugate()
    return P1Problem(
        problem_id="sft-p1-synthetic",
        dimension=dimension,
        basis=tuple(f"state-{i}" for i in range(dimension)),
        h0_diagonal=tuple(exact(value) for value in energies),
        v=tuple(tuple(row) for row in matrix),
        target=target,
    )


def test_exact_gaps_complex_norms_and_canonical_final_round_trip() -> None:
    problem = _problem(
        (Fraction(-3, 2), Fraction(1, 2), 2, 3),
        1,
        Fraction(-2, 3),
        {0: (Fraction(3, 2), Fraction(-1, 2)), 2: (Fraction(1, 2), 1)},
    )
    expected: Series = (exact(Fraction(1, 2)), exact(Fraction(-2, 3)), exact(Fraction(5, 12)))
    assert check_energy_series(problem, expected).accepted
    example = render_p1_training_example(problem)
    answer = example.worked_answer
    assert "target n = 1 (state-1)" in answer
    assert "<n|psi_n(lambda)> = 1" in answer
    assert "c_m^(1) = V[m,n]/gap_m" in answer
    assert "V[m,n] = conjugate(V[n,m])" in answer
    assert "gap_m = (1/2) - (-3/2) = 2; |V[1,0]|^2 = (3/2)^2 + (-1/2)^2 = 5/2" in answer
    assert "gap_m = (1/2) - (2) = -3/2; |V[1,2]|^2 = (1/2)^2 + (1)^2 = 5/4" in answer
    assert "term = (5/4)/(-3/2) = -5/6" in answer
    assert "gap_m = (1/2) - (3) = -5/2; |V[1,3]|^2 = (0)^2 + (0)^2 = 0" in answer
    assert "e2 = (5/4) + (-5/6) + (0) = 5/12." in answer
    assert answer.count("<final>") == answer.count("</final>") == 1
    assert answer.splitlines()[-1] == series_final(expected)
    request = SeriesRequest(
        request_id="p1-render",
        problem_id=problem.problem_id,
        group_id="synthetic",
        sample_id="synthetic",
        reference=expected,
    )
    verification = verify_series(request, CompletionInput(raw=answer.encode()))
    assert verification.status == "correct"
    assert verification.coefficients == expected


def test_opposite_signed_contributions_cancel_exactly() -> None:
    problem = _problem((-1, 0, 1), 1, 2, {0: (1, 0), 2: (0, -1)})
    example = render_p1_training_example(problem)
    assert "term = (1)/(1) = 1." in example.worked_answer
    assert "term = (1)/(-1) = -1." in example.worked_answer
    assert "e2 = (1) + (-1) = 0." in example.worked_answer
    assert example.worked_answer.endswith(series_final((exact(0), exact(2), exact(0))))


def test_public_prompt_is_unchanged_and_separate_from_answer() -> None:
    problem = _problem((0, 2), 0, 1, {1: (0, 1)})
    example = render_p1_training_example(problem)
    assert example == render_p1_training_example(problem)
    assert example.prompt == public_prompt(problem)
    assert json.loads(example.prompt.splitlines()[1]) == problem.model_dump(mode="json")
    assert "intermediate normalization" not in example.prompt
    assert "reference" not in example.prompt
    assert problem.digest() not in example.prompt
    assert example.worked_answer.splitlines()[-1] not in example.prompt


def test_oracle_rejects_an_incorrect_reference_before_rendering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem = _problem((0, 2), 0, 1, {1: (0, 1)})
    reference = energy_reference(problem)
    wrong = reference.model_copy(
        update={"coefficients": (exact(2), reference.coefficients[1], reference.coefficients[2])}
    )
    assert not check_energy_series(problem, wrong.coefficients).accepted
    monkeypatch.setattr(p1_worked_solution, "energy_reference", lambda _: wrong)
    with pytest.raises(ContractError, match="characteristic-polynomial certification"):
        render_p1_training_example(problem)


def test_renderer_rejects_unencodable_final_and_invalid_problem() -> None:
    problem = _problem((10**12, 0), 0, 0, {})
    with pytest.raises(ReferenceEncodingError, match="rational-v1 limits"):
        render_p1_training_example(problem)
    degenerate = problem.model_copy(update={"h0_diagonal": (exact(0), exact(0))})
    with pytest.raises(ContractError, match="Invalid trusted P1 problem"):
        render_p1_training_example(degenerate)
