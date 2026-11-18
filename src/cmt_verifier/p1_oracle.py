"""Independent determinant/residual oracle, with no perturbation-helper imports.

Only trusted, bounded 2--4 dimensional inputs enter this development oracle.
All symbolic expressions are constructed from exact objects, never strings.
"""

from typing import Annotated, Any, Literal

import sympy as sp  # type: ignore[import-untyped]
from pydantic import Field

from cmt_verifier.contracts import ContractError, Rational, Series, StrictRecord
from cmt_verifier.p1_contracts import P1Problem, validate_problem, validate_series


class P1OracleResult(StrictRecord):
    method: Literal["characteristic-polynomial-v1"] = "characteristic-polynomial-v1"
    target_matches: bool
    root_derivative: Rational
    residual_coefficients: Annotated[tuple[Rational, ...], Field(min_length=3, max_length=9)]

    @property
    def simple_root(self) -> bool:
        return self.root_derivative.numerator != 0

    @property
    def residual_through_order2(self) -> bool:
        return all(value.numerator == 0 for value in self.residual_coefficients[:3])

    @property
    def accepted(self) -> bool:
        return self.target_matches and self.simple_root and self.residual_through_order2


def _q(value: Rational) -> Any:
    return sp.Rational(value.numerator, value.denominator)


def _rational(value: Any) -> Rational:
    if not value.is_Rational:
        raise ContractError("Hermitian characteristic residual must be rational and real")
    numerator, denominator = value.as_numer_denom()
    return Rational(numerator=int(numerator), denominator=int(denominator))


def check_energy_series(problem: P1Problem, coefficients: Series) -> P1OracleResult:
    """Check p(E_app,lambda), the requested target, and the target simple root.

    p is built by the matrix characteristic-polynomial algorithm. No energy
    coefficient formula is used. Cubic and higher residuals are diagnostic.
    """
    problem = validate_problem(problem)
    coefficients = validate_series(coefficients)
    energy, parameter = sp.symbols("E lambda")
    hamiltonian = sp.Matrix(
        [
            [
                (_q(problem.h0_diagonal[i]) if i == j else 0)
                + parameter * (_q(problem.v[i][j].real) + sp.I * _q(problem.v[i][j].imag))
                for j in range(problem.dimension)
            ]
            for i in range(problem.dimension)
        ]
    )
    polynomial = hamiltonian.charpoly(energy).as_expr()
    approximate = sum(_q(value) * parameter**power for power, value in enumerate(coefficients))
    residual = sp.Poly(polynomial.subs(energy, approximate), parameter, domain=sp.QQ)
    target_energy = _q(problem.h0_diagonal[problem.target])
    derivative = sp.diff(polynomial, energy).subs({energy: target_energy, parameter: 0})
    return P1OracleResult(
        target_matches=coefficients[0] == problem.h0_diagonal[problem.target],
        root_derivative=_rational(derivative),
        residual_coefficients=tuple(
            _rational(residual.nth(power)) for power in range(2 * problem.dimension + 1)
        ),
    )
