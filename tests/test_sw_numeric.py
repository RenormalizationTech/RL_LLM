"""Finite-window low-cluster spectral diagnostics, not fixed-basis certification."""

import json
from fractions import Fraction
from typing import Any

import mpmath as mp  # type: ignore[import-untyped]
import pytest

from cmt_verifier.contracts import MatrixSeries, Rational
from cmt_verifier.sw_contracts import SWProblem


def _mpq(value: Rational | Fraction) -> Any:
    return mp.mpf(value.numerator) / mp.mpf(value.denominator)


@pytest.mark.parametrize(
    "name",
    [
        "degenerate_retained_general_vd",
        "unequal_retained_energies",
        "two_eliminated_levels",
        "degenerate_eliminated",
    ],
)
def test_sw_high_precision_low_cluster(
    sw_examples: dict[str, tuple[SWProblem, MatrixSeries]],
    name: str,
) -> None:
    problem, coefficients = sw_examples[name]
    highest_p = max(problem.h0_diagonal[p].as_fraction() for p in problem.retained)
    lowest_q = min(problem.h0_diagonal[q].as_fraction() for q in problem.eliminated)
    gap = lowest_q - highest_p
    norm_bound = max(
        sum((abs(value.as_fraction()) for value in row), Fraction(0)) for row in problem.v
    )
    scale = max(Fraction(1), norm_bound)
    initial = min(Fraction(1, 64), gap / (32 * scale))
    rows = []
    with mp.workdps(90):
        floor = mp.mpf("1e-70")
        midpoint = _mpq((highest_p + lowest_q) / 2)
        previous_error = None
        diagnostic_bound = 128 * _mpq(scale) ** 3 / _mpq(gap) ** 2
        for step in range(4):
            parameter = initial / 2**step
            lam = _mpq(parameter)
            full = mp.matrix(
                [
                    [
                        (_mpq(problem.h0_diagonal[i]) if i == j else mp.mpf(0))
                        + lam * _mpq(problem.v[i][j])
                        for j in range(problem.dimension)
                    ]
                    for i in range(problem.dimension)
                ]
            )
            full_eigenvalues = mp.eigsy(full, eigvals_only=True)
            low = [value for value in full_eigenvalues if value < midpoint]
            assert len(low) == 2
            effective = mp.matrix(
                [
                    [
                        sum(
                            _mpq(matrix[i][j]) * lam**power
                            for power, matrix in enumerate(coefficients)
                        )
                        for j in range(2)
                    ]
                    for i in range(2)
                ]
            )
            effective_values = mp.eigsy(effective, eigvals_only=True)
            error = max(abs(low[i] - effective_values[i]) for i in range(2))
            scaled = error / abs(lam) ** 3
            assert scaled <= diagnostic_bound or error <= floor
            if previous_error is not None and previous_error > floor and error > floor:
                assert error / previous_error < mp.mpf("0.15")
            rows.append(
                {
                    "lambda": str(parameter),
                    "max_cluster_error": mp.nstr(error, 24),
                    "error_over_lambda_cubed": mp.nstr(scaled, 24),
                }
            )
            previous_error = error
    print(
        "SW_NUMERIC "
        + json.dumps(
            {
                "anchor": name,
                "precision_digits": 90,
                "cross_gap": str(gap),
                "v_norm_upper_bound": str(norm_bound),
                "rows": rows,
                "purpose": "low-two cluster diagnostic only; exact BCH certifies fixed basis",
            },
            sort_keys=True,
        )
    )
