"""High-precision diagnostics on fixed development anchors, not correctness proofs."""

import json
from fractions import Fraction
from typing import Any

import mpmath as mp  # type: ignore[import-untyped]
import pytest

from cmt_verifier.contracts import Rational, Series
from cmt_verifier.p1_contracts import P1Problem


def _mpq(value: Rational | Fraction) -> Any:
    return mp.mpf(value.numerator) / mp.mpf(value.denominator)


@pytest.mark.parametrize(
    "name",
    [
        "lower_branch",
        "upper_branch",
        "nonzero_cubic",
        "complex_coupling",
        "four_dimensional",
        "diagonal",
    ],
)
def test_high_precision_branch_and_remainder(
    p1_examples: dict[str, tuple[P1Problem, Series]],
    name: str,
) -> None:
    problem, coefficients = p1_examples[name]
    target = problem.h0_diagonal[problem.target].as_fraction()
    gap = min(
        abs(target - value.as_fraction())
        for m, value in enumerate(problem.h0_diagonal)
        if m != problem.target
    )
    # This upper-bounds the operator norm using |re|+|im| for each matrix entry.
    norm_bound = max(
        sum(
            (abs(value.real.as_fraction()) + abs(value.imag.as_fraction()) for value in row),
            Fraction(0),
        )
        for row in problem.v
    )
    scale = max(Fraction(1), norm_bound)
    initial = min(Fraction(1, 64), gap / (16 * scale))
    window = tuple(initial / 2**step for step in range(4))
    rows = []
    with mp.workdps(90):
        previous = _mpq(problem.h0_diagonal[problem.target])
        previous_error = None
        floor = mp.mpf("1e-70")
        diagnostic_bound = 128 * _mpq(scale) ** 3 / _mpq(gap) ** 2
        for parameter in window:
            lam = _mpq(parameter)
            matrix = mp.matrix(
                [
                    [
                        (_mpq(problem.h0_diagonal[i]) if i == j else mp.mpf(0))
                        + lam * mp.mpc(_mpq(problem.v[i][j].real), _mpq(problem.v[i][j].imag))
                        for j in range(problem.dimension)
                    ]
                    for i in range(problem.dimension)
                ]
            )
            eigenvalues = mp.eighe(matrix, eigvals_only=True)
            isolated = [
                index
                for index in range(problem.dimension)
                if abs(eigenvalues[index] - _mpq(Fraction(target))) < _mpq(gap) / 3
            ]
            assert len(isolated) == 1
            nearest = min(
                range(problem.dimension), key=lambda index: abs(eigenvalues[index] - previous)
            )
            assert nearest == isolated[0]
            observed = eigenvalues[nearest]
            approximate = sum(_mpq(value) * lam**order for order, value in enumerate(coefficients))
            error = abs(observed - approximate)
            scaled = error / abs(lam) ** 3
            assert scaled <= diagnostic_bound or error <= floor
            if previous_error is not None and previous_error > floor and error > floor:
                assert error / previous_error < mp.mpf("0.14")
            rows.append(
                {
                    "lambda": str(parameter),
                    "absolute_error": mp.nstr(error, 24),
                    "error_over_lambda_cubed": mp.nstr(scaled, 24),
                }
            )
            previous, previous_error = observed, error
        if name == "nonzero_cubic":
            assert abs(scaled - mp.mpf("0.5")) < mp.mpf("0.01")
        if name == "diagonal":
            assert all(mp.mpf(row["absolute_error"]) < floor for row in rows)
    print(
        "P1_NUMERIC "
        + json.dumps(
            {
                "anchor": name,
                "precision_digits": 90,
                "gap": str(gap),
                "v_norm_upper_bound": str(norm_bound),
                "rows": rows,
                "purpose": "development diagnostic; exact oracle is decisive",
            },
            sort_keys=True,
        )
    )
