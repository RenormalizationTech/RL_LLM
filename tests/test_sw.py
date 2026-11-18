import json
from fractions import Fraction
from pathlib import Path

import pytest
import sympy as sp  # type: ignore[import-untyped]

from cmt_rl.rewards import verifier_reward
from cmt_verifier import CompletionInput, ContractError, verify_series
from cmt_verifier.contracts import MatrixSeries
from cmt_verifier.p1_contracts import exact
from cmt_verifier.schrieffer_wolff import (
    matrix_series_final,
    sw_grading_request,
    sw_public_prompt,
    sw_reference,
)
from cmt_verifier.sw_contracts import SWProblem, validate_matrix_series, validate_sw_problem
from cmt_verifier.sw_oracle import check_sw_series

ADVISOR = json.loads(
    (Path(__file__).resolve().parents[1] / "results/reviews/sw_reference_fixtures.json").read_text()
)
NAMES = [fixture["id"] for fixture in ADVISOR["fixtures"]]
MUTATIONS = [
    (fixture["id"], mutation)
    for fixture in ADVISOR["fixtures"]
    for mutation in fixture["mutations"]
]


@pytest.mark.parametrize("name", NAMES)
def test_sw_analytic_bch_and_service(
    sw_examples: dict[str, tuple[SWProblem, MatrixSeries]],
    name: str,
) -> None:
    problem, expected = sw_examples[name]
    reference = sw_reference(problem)
    assert reference.coefficients == expected
    oracle = check_sw_series(problem, expected)
    fixture = next(f for f in ADVISOR["fixtures"] if f["id"] == name)
    assert oracle.accepted and len(oracle.coefficient_checks) == 12
    for field, key in (
        (oracle.s1, "s1"),
        (oracle.s2, "s2"),
        (oracle.s1_only_second_order_offblock, "s1_only_second_order_off_block"),
    ):
        assert tuple(tuple(str(value.as_fraction()) for value in row) for row in field) == tuple(
            tuple(row) for row in fixture[key]
        )
    assert oracle.first_order_offblock_zero and oracle.second_order_offblock_zero
    assert oracle.generators_skew_and_offblock and oracle.coefficients_symmetric
    request = sw_grading_request(problem, reference, request_id="r", group_id="g", sample_id="s")
    result = verify_series(request, CompletionInput(raw=matrix_series_final(expected).encode()))
    assert result.kind == "matrix_series" and result.status == "correct"
    assert result.coefficient_checks == (True,) * 12
    assert verifier_reward(result).score == 1.0


@pytest.mark.parametrize(
    "name,mutation", MUTATIONS, ids=[f"{name}-{m['mutation']}" for name, m in MUTATIONS]
)
def test_sw_all_14_mutations(
    sw_examples: dict[str, tuple[SWProblem, MatrixSeries]],
    name: str,
    mutation: dict[str, object],
) -> None:
    problem, expected = sw_examples[name]
    quadratic = mutation["quadratic_candidate"]
    assert isinstance(quadratic, list)
    candidate = validate_matrix_series(
        (
            expected[0],
            expected[1],
            tuple(tuple(exact(Fraction(value)) for value in row) for row in quadratic),
        )
    )
    assert not check_sw_series(problem, candidate).accepted
    request = sw_grading_request(
        problem, sw_reference(problem), request_id="m", group_id="g", sample_id="s"
    )
    result = verify_series(request, CompletionInput(raw=matrix_series_final(candidate).encode()))
    assert result.status == "incorrect" and len(result.coefficient_checks or ()) == 12
    assert verifier_reward(result).score == 0.0


def test_s2_needed_for_full_cancellation(
    sw_examples: dict[str, tuple[SWProblem, MatrixSeries]],
) -> None:
    problem, coefficients = sw_examples["degenerate_retained_general_vd"]
    oracle = check_sw_series(problem, coefficients)
    assert oracle.s1_only_projection_matches and oracle.accepted
    assert any(
        value.numerator != 0 for row in oracle.s1_only_second_order_offblock for value in row
    )
    assert any(value.numerator != 0 for row in oracle.s2 for value in row)
    assert oracle.second_order_offblock_zero


def test_isospectral_fixed_basis_swap_is_wrong(
    sw_examples: dict[str, tuple[SWProblem, MatrixSeries]],
) -> None:
    problem, expected = sw_examples["degenerate_retained_general_vd"]
    swapped = validate_matrix_series(
        tuple(((matrix[1][1], matrix[1][0]), (matrix[0][1], matrix[0][0])) for matrix in expected)
    )
    lam = sp.Symbol("lambda")
    matrices = []
    for series in (expected, swapped):
        matrices.append(
            sum(
                (
                    sp.Matrix(
                        [
                            [sp.Rational(cell.numerator, cell.denominator) for cell in row]
                            for row in matrix
                        ]
                    )
                    * lam**power
                    for power, matrix in enumerate(series)
                ),
                sp.zeros(2),
            )
        )
    assert sp.expand(matrices[0].det() - matrices[1].det()) == 0
    assert sp.expand(sp.trace(matrices[0]) - sp.trace(matrices[1])) == 0
    assert not check_sw_series(problem, swapped).accepted
    request = sw_grading_request(
        problem, sw_reference(problem), request_id="swap", group_id="g", sample_id="s"
    )
    assert (
        verify_series(request, CompletionInput(raw=matrix_series_final(swapped).encode())).status
        == "incorrect"
    )
    reversed_problem = validate_sw_problem(problem.model_copy(update={"retained": (1, 0)}))
    assert sw_reference(reversed_problem).coefficients == swapped


def test_oracle_independence(
    monkeypatch: pytest.MonkeyPatch,
    sw_examples: dict[str, tuple[SWProblem, MatrixSeries]],
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("BCH oracle called the symmetric-denominator reference helper")

    monkeypatch.setattr("cmt_verifier.schrieffer_wolff.sw_reference", forbidden)
    for problem, expected in sw_examples.values():
        assert check_sw_series(problem, expected).accepted


@pytest.mark.parametrize(
    "update",
    [
        {"dimension": 2},
        {"dimension": True},
        {"retained": (0, 0)},
        {"retained": (0, 3)},
        {"retained": (0, 2)},
        {"retained": (False, 1)},
        {"basis": ("a", "a", "b")},
        {"minimum_gap": exact(Fraction(1, 4))},
        {"h0_diagonal": (exact(0), exact(0), exact(0))},
        {"h0_diagonal": (exact(0), exact(0), exact(Fraction(1, 4)))},
        {"v": ((exact(0),),)},
        {"unknown": 0},
    ],
)
def test_sw_trusted_domain_errors(
    sw_examples: dict[str, tuple[SWProblem, MatrixSeries]],
    update: dict[str, object],
) -> None:
    problem, _ = sw_examples["degenerate_retained_general_vd"]
    with pytest.raises(ContractError):
        validate_sw_problem(problem.model_copy(update=update))


def test_exact_overflow_is_trusted_contract_error(
    sw_examples: dict[str, tuple[SWProblem, MatrixSeries]],
) -> None:
    problem, _ = sw_examples["degenerate_retained_general_vd"]
    zero, huge = exact(0), exact(2**200)
    problem = validate_sw_problem(
        problem.model_copy(
            update={
                "v": ((zero, zero, huge), (zero, zero, zero), (huge, zero, zero)),
            }
        )
    )
    with pytest.raises(ContractError, match="rational bound"):
        sw_reference(problem)


def test_sw_public_private_binding(sw_examples: dict[str, tuple[SWProblem, MatrixSeries]]) -> None:
    problem, _ = sw_examples["degenerate_retained_general_vd"]
    prompt = sw_public_prompt(problem)
    assert json.loads(prompt.splitlines()[1]) == problem.model_dump(mode="json")
    assert "reference" not in prompt and "symmetric-denominators" not in prompt
    changed = validate_sw_problem(problem.model_copy(update={"retained": (1, 0)}))
    with pytest.raises(ContractError):
        sw_grading_request(
            changed, sw_reference(problem), request_id="r", group_id="g", sample_id="s"
        )
