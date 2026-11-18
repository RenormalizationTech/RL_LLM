"""Independent SW off-block linear solves and explicit BCH; no reference helper."""

from typing import Any, Literal

import sympy as sp  # type: ignore[import-untyped]
from pydantic import ValidationError

from cmt_verifier.contracts import (
    ContractError,
    MatrixSeries,
    Rational,
    StrictRecord,
    flatten_coefficients,
)
from cmt_verifier.sw_contracts import SWProblem, validate_matrix_series, validate_sw_problem


class SWOracleResult(StrictRecord):
    method: Literal["linear-solve-bch-v1"] = "linear-solve-bch-v1"
    projected_coefficients: MatrixSeries
    coefficient_checks: tuple[bool, ...]
    s1: tuple[tuple[Rational, ...], ...]
    s2: tuple[tuple[Rational, ...], ...]
    s1_only_second_order_offblock: tuple[tuple[Rational, ...], ...]
    first_order_offblock_zero: bool
    second_order_offblock_zero: bool
    generators_skew_and_offblock: bool
    coefficients_symmetric: bool
    s1_only_projection_matches: bool

    @property
    def accepted(self) -> bool:
        return (
            len(self.coefficient_checks) == 12
            and all(self.coefficient_checks)
            and self.first_order_offblock_zero
            and self.second_order_offblock_zero
            and self.generators_skew_and_offblock
            and self.coefficients_symmetric
            and self.s1_only_projection_matches
        )


def _q(value: Rational) -> Any:
    return sp.Rational(value.numerator, value.denominator)


def _pair(value: Any) -> Rational:
    if not value.is_Rational:
        raise ContractError("SW exact oracle produced a non-rational value")
    numerator, denominator = value.as_numer_denom()
    try:
        return Rational(numerator=int(numerator), denominator=int(denominator))
    except ValidationError as exc:
        raise ContractError("SW oracle value exceeds the rational bound") from exc


def _pairs(matrix: Any) -> tuple[tuple[Rational, ...], ...]:
    return tuple(tuple(_pair(matrix[i, j]) for j in range(matrix.cols)) for i in range(matrix.rows))


def _commutator(left: Any, right: Any) -> Any:
    return left * right - right * left


def check_sw_series(problem: SWProblem, coefficients: MatrixSeries) -> SWOracleResult:
    problem = validate_sw_problem(problem)
    coefficients = validate_matrix_series(coefficients)
    d, p, q = problem.dimension, problem.retained, problem.eliminated
    h0 = sp.diag(*(_q(value) for value in problem.h0_diagonal))
    v = sp.Matrix([[_q(value) for value in row] for row in problem.v])
    vd = sp.Matrix(d, d, lambda i, j: v[i, j] if ((i in p) == (j in p)) else 0)

    def solve_generator(rhs: Any) -> Any:
        variables = sp.symbols(f"x0:{len(p) * len(q)}")
        trial = sp.zeros(d)
        for variable, (i, j) in zip(variables, ((i, j) for i in p for j in q), strict=True):
            trial[i, j], trial[j, i] = variable, -variable
        residual = _commutator(trial, h0) - rhs
        equations = [residual[i, j] for i in p for j in q]
        system, values = sp.linear_eq_to_matrix(equations, variables)
        solution = system.LUsolve(values)
        return trial.subs(dict(zip(variables, solution, strict=True)))

    s1 = solve_generator(-(v - vd))
    s2 = solve_generator(-_commutator(s1, vd))
    c1 = v + _commutator(s1, h0)
    s1_only_c2 = _commutator(s1, v) + _commutator(s1, _commutator(s1, h0)) / 2
    c2 = _commutator(s2, h0) + s1_only_c2
    projected = validate_matrix_series(
        tuple(_pairs(matrix.extract(p, p)) for matrix in (h0, c1, c2))
    )
    checks = tuple(
        left == right
        for left, right in zip(
            flatten_coefficients(projected), flatten_coefficients(coefficients), strict=True
        )
    )

    def offblock_zero(matrix: Any) -> bool:
        return all(matrix[i, j] == matrix[j, i] == 0 for i in p for j in q)

    def gauge(matrix: Any) -> bool:
        return bool(
            matrix.T == -matrix
            and all(matrix[i, j] == 0 for block in (p, q) for i in block for j in block)
        )

    return SWOracleResult(
        projected_coefficients=projected,
        coefficient_checks=checks,
        s1=_pairs(s1),
        s2=_pairs(s2),
        s1_only_second_order_offblock=_pairs(s1_only_c2.extract(p, q)),
        first_order_offblock_zero=offblock_zero(c1),
        second_order_offblock_zero=offblock_zero(c2),
        generators_skew_and_offblock=gauge(s1) and gauge(s2),
        coefficients_symmetric=all(matrix == matrix.T for matrix in (h0, c1, c2)),
        s1_only_projection_matches=bool(s1_only_c2.extract(p, p) == c2.extract(p, p)),
    )
