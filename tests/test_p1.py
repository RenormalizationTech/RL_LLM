import json
from fractions import Fraction
from pathlib import Path
from typing import cast

import pytest
from pydantic import ValidationError

from cmt_verifier import CompletionInput, ContractError, verify_series
from cmt_verifier.contracts import Series
from cmt_verifier.p1_contracts import P1Problem, RationalComplex, exact, validate_problem
from cmt_verifier.p1_oracle import check_energy_series
from cmt_verifier.perturbation import energy_reference, grading_request, public_prompt, series_final

ADVISOR = json.loads(
    (Path(__file__).resolve().parents[1] / "results/reviews/p1_reference_fixtures.json").read_text()
)
NAMES = [fixture["id"] for fixture in ADVISOR["fixtures"]]


@pytest.mark.parametrize("name", NAMES)
def test_analytic_anchors(p1_examples: dict[str, tuple[P1Problem, Series]], name: str) -> None:
    problem, expected = p1_examples[name]
    reference = energy_reference(problem)
    assert reference.coefficients == expected
    oracle = check_energy_series(problem, expected)
    fixture = next(f for f in ADVISOR["fixtures"] if f["id"] == name)
    assert oracle.accepted and oracle.simple_root and oracle.target_matches
    assert oracle.root_derivative.as_fraction() == Fraction(fixture["target_root_derivative"])
    residuals = {
        str(power): str(value.as_fraction())
        for power, value in enumerate(oracle.residual_coefficients)
        if value.numerator
    }
    assert residuals == fixture["residual_coefficients"]
    request = grading_request(problem, reference, request_id="anchor", group_id="g", sample_id="s")
    assert (
        verify_series(request, CompletionInput(raw=series_final(expected).encode())).status
        == "correct"
    )


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("index", [0, 1, 2])
def test_all_24_coefficient_mutations(
    p1_examples: dict[str, tuple[P1Problem, Series]],
    name: str,
    index: int,
) -> None:
    problem, expected = p1_examples[name]
    mutated = list(expected)
    mutated[index] = exact(expected[index].as_fraction() + 1)
    assert not check_energy_series(problem, cast(Series, tuple(mutated))).accepted


@pytest.mark.parametrize(
    "mutation", ADVISOR["physics_mutation_candidates"], ids=lambda item: item["mutation"]
)
def test_six_physics_mutations(
    p1_examples: dict[str, tuple[P1Problem, Series]],
    mutation: dict[str, object],
) -> None:
    assert isinstance(mutation["fixture_id"], str)
    problem, _ = p1_examples[mutation["fixture_id"]]
    assert isinstance(mutation["candidate_coefficients"], list)
    candidate = cast(
        Series, tuple(exact(Fraction(value)) for value in mutation["candidate_coefficients"])
    )
    assert not check_energy_series(problem, candidate).accepted
    request = grading_request(
        problem, energy_reference(problem), request_id="mutation", group_id="g", sample_id="s"
    )
    assert (
        verify_series(request, CompletionInput(raw=series_final(candidate).encode())).status
        == "incorrect"
    )


def test_wrong_branch_passes_residual_but_not_target(
    p1_examples: dict[str, tuple[P1Problem, Series]],
) -> None:
    lower, _ = p1_examples["lower_branch"]
    _, upper_series = p1_examples["upper_branch"]
    result = check_energy_series(lower, upper_series)
    assert result.residual_through_order2 and result.simple_root
    assert not result.target_matches and not result.accepted


def test_missing_conjugation_changes_sign_for_imaginary_coupling(
    p1_examples: dict[str, tuple[P1Problem, Series]],
) -> None:
    lower, _ = p1_examples["lower_branch"]
    zero = RationalComplex(real=exact(0))
    imaginary = RationalComplex(real=exact(0), imag=exact(1))
    problem = validate_problem(
        lower.model_copy(
            update={
                "v": ((zero, imaginary), (imaginary.conjugate(), zero)),
            }
        )
    )
    reference = energy_reference(problem)
    assert reference.coefficients[2].as_fraction() == Fraction(-1, 2)
    # Incorrect V_nm**2 gives i**2 / (0-2) = +1/2 instead of |i|**2 / (0-2).
    wrong = (exact(0), exact(0), exact(Fraction(1, 2)))
    assert not check_energy_series(problem, wrong).accepted
    request = grading_request(
        problem, reference, request_id="imaginary", group_id="g", sample_id="s"
    )
    assert (
        verify_series(request, CompletionInput(raw=series_final(wrong).encode())).status
        == "incorrect"
    )


@pytest.mark.parametrize("name", NAMES)
def test_basis_permutation_energy_shift_and_v_sign(
    p1_examples: dict[str, tuple[P1Problem, Series]],
    name: str,
) -> None:
    problem, expected = p1_examples[name]
    permutation = tuple(reversed(range(problem.dimension)))
    permuted = validate_problem(
        problem.model_copy(
            update={
                "basis": tuple(problem.basis[i] for i in permutation),
                "h0_diagonal": tuple(problem.h0_diagonal[i] for i in permutation),
                "v": tuple(tuple(problem.v[i][j] for j in permutation) for i in permutation),
                "target": permutation.index(problem.target),
            }
        )
    )
    assert energy_reference(permuted).coefficients == expected
    assert check_energy_series(permuted, expected).accepted
    shifted = validate_problem(
        problem.model_copy(
            update={
                "h0_diagonal": tuple(
                    exact(value.as_fraction() + Fraction(3, 2)) for value in problem.h0_diagonal
                ),
            }
        )
    )
    shifted_expected = (exact(expected[0].as_fraction() + Fraction(3, 2)), expected[1], expected[2])
    assert energy_reference(shifted).coefficients == shifted_expected
    assert check_energy_series(shifted, shifted_expected).accepted
    flipped = validate_problem(
        problem.model_copy(
            update={
                "v": tuple(
                    tuple(
                        RationalComplex(
                            real=exact(-value.real.as_fraction()),
                            imag=exact(-value.imag.as_fraction()),
                        )
                        for value in row
                    )
                    for row in problem.v
                ),
            }
        )
    )
    flipped_expected = (expected[0], exact(-expected[1].as_fraction()), expected[2])
    assert energy_reference(flipped).coefficients == flipped_expected
    assert check_energy_series(flipped, flipped_expected).accepted


def test_oracle_does_not_call_coefficient_helper(
    monkeypatch: pytest.MonkeyPatch,
    p1_examples: dict[str, tuple[P1Problem, Series]],
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Independent oracle called the coefficient helper")

    monkeypatch.setattr("cmt_verifier.perturbation.energy_reference", forbidden)
    for problem, expected in p1_examples.values():
        assert check_energy_series(problem, expected).accepted


@pytest.mark.parametrize(
    "update",
    [
        {"dimension": True},
        {"dimension": 5},
        {"dimension": 2.0},
        {"basis": ("same", "same")},
        {"basis": ("b0",)},
        {"target": True},
        {"target": 2},
        {"order": True},
        {"minimum_gap": exact(0)},
        {"minimum_gap": exact(-1)},
        {"h0_diagonal": (exact(0), exact(0))},
        {"h0_diagonal": (exact(0), exact(Fraction(1, 4)))},
        {"h0_diagonal": (exact(0),)},
        {"unused": 0},
    ],
)
def test_invalid_physics_contracts(
    p1_examples: dict[str, tuple[P1Problem, Series]],
    update: dict[str, object],
) -> None:
    problem, _ = p1_examples["lower_branch"]
    with pytest.raises(ContractError):
        validate_problem(problem.model_copy(update=update))


def test_hermiticity_and_non_target_degeneracy(
    p1_examples: dict[str, tuple[P1Problem, Series]],
) -> None:
    valid, _ = p1_examples["nontarget_degeneracy"]
    assert valid.h0_diagonal[1] == valid.h0_diagonal[2]
    assert check_energy_series(valid, energy_reference(valid).coefficients).accepted
    lower, _ = p1_examples["lower_branch"]
    matrix = [list(row) for row in lower.v]
    matrix[0][1] = RationalComplex(real=exact(2))
    with pytest.raises(ContractError):
        validate_problem(lower.model_copy(update={"v": tuple(tuple(row) for row in matrix)}))
    matrix = [list(row) for row in lower.v]
    matrix[0][0] = RationalComplex(real=exact(0), imag=exact(1))
    with pytest.raises(ContractError):
        validate_problem(lower.model_copy(update={"v": tuple(tuple(row) for row in matrix)}))


def test_private_binding_and_public_prompt(
    p1_examples: dict[str, tuple[P1Problem, Series]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lower, _ = p1_examples["lower_branch"]
    upper, _ = p1_examples["upper_branch"]
    reference = energy_reference(lower)
    with pytest.raises(ContractError):
        grading_request(upper, reference, request_id="r", group_id="g", sample_id="s")
    monkeypatch.setattr("cmt_verifier.perturbation.energy_reference", lambda _: None)
    prompt = public_prompt(lower)
    assert json.loads(prompt.splitlines()[1]) == lower.model_dump(mode="json")
    assert "reference" not in prompt and "nondegenerate-formula" not in prompt
    assert "dimensionless" in prompt and "zero-based" in prompt


def test_exact_helper_rejects_boolean() -> None:
    with pytest.raises(ContractError):
        exact(True)
    with pytest.raises(ValidationError):
        RationalComplex.model_validate({"real": {"numerator": 1.0}})
