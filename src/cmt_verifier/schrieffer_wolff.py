"""Exact symmetric-denominator SW references and public/private adapters."""

import json
from fractions import Fraction

from pydantic import ValidationError

from cmt_verifier.contracts import ContractError, MatrixSeries, MatrixSeriesRequest
from cmt_verifier.p1_contracts import exact
from cmt_verifier.perturbation import ReferenceEncodingError
from cmt_verifier.rational import LITERAL_DIGITS
from cmt_verifier.sw_contracts import (
    SWProblem,
    SWReference,
    validate_matrix_series,
    validate_sw_problem,
)


def sw_reference(problem: SWProblem) -> SWReference:
    problem = validate_sw_problem(problem)
    energies = tuple(value.as_fraction() for value in problem.h0_diagonal)
    v = tuple(tuple(value.as_fraction() for value in row) for row in problem.v)
    p = problem.retained
    try:
        quadratic = []
        for i in p:
            row = []
            for j in p:
                value = sum(
                    (
                        v[i][q]
                        * v[q][j]
                        * (1 / (energies[i] - energies[q]) + 1 / (energies[j] - energies[q]))
                        / 2
                        for q in problem.eliminated
                    ),
                    Fraction(0),
                )
                row.append(exact(value))
            quadratic.append(tuple(row))
        coefficients = validate_matrix_series(
            (
                tuple(tuple(exact(energies[i] if i == j else 0) for j in p) for i in p),
                tuple(tuple(problem.v[i][j] for j in p) for i in p),
                tuple(quadratic),
            )
        )
        return SWReference(problem_digest=problem.digest(), coefficients=coefficients)
    except ValidationError as exc:
        raise ContractError("SW reference exceeds the rational bound") from exc


def matrix_series_final(coefficients: MatrixSeries) -> str:
    coefficients = validate_matrix_series(coefficients)
    matrices = []
    for matrix in coefficients:
        rows = []
        for row in matrix:
            cells = []
            for value in row:
                if (
                    max(len(str(abs(value.numerator))), len(str(value.denominator)))
                    > LITERAL_DIGITS
                ):
                    raise ReferenceEncodingError("SW reference exceeds rational-v1 literal limits")
                cells.append(
                    str(value.numerator)
                    if value.denominator == 1
                    else f"{value.numerator}/{value.denominator}"
                )
            rows.append(cells)
        matrices.append(rows)
    return (
        "<final>"
        + json.dumps({"kind": "matrix_series", "coefficients": matrices}, separators=(",", ":"))
        + "</final>"
    )


def sw_grading_request(
    problem: SWProblem,
    reference: SWReference,
    *,
    request_id: str,
    group_id: str,
    sample_id: str,
) -> MatrixSeriesRequest:
    problem = validate_sw_problem(problem)
    try:
        reference = SWReference.model_validate(reference)
        if reference.problem_digest != problem.digest():
            raise ContractError("SW reference belongs to a different fixed-basis problem")
        return MatrixSeriesRequest(
            request_id=request_id,
            problem_id=problem.problem_id,
            group_id=group_id,
            sample_id=sample_id,
            reference=reference.coefficients,
        )
    except ValidationError as exc:
        raise ContractError("Invalid trusted SW grading identity/reference") from exc


def sw_public_prompt(problem: SWProblem) -> str:
    problem = validate_sw_problem(problem)
    return (
        "Compute the fixed-basis effective Hamiltonian for H=H0+lambda*V through order two. "
        "Use exp(S)Hexp(-S), S antisymmetric, PSP=QSQ=0. H0 is diagonal and V is real "
        "symmetric. Retained is an ordered pair of zero-based full-basis indices; preserve "
        "that exact row/column order. P is the lower two-state cluster; Q is its complement. "
        f"All entries use {problem.energy_unit}; lambda is dimensionless. Scalars below are "
        "canonical numerator/positive-denominator pairs.\n"
        + json.dumps(problem.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        + '\nReturn exactly one <final> JSON block with kind "matrix_series" and coefficients '
        "as three 2x2 arrays of rational strings, ordered by lambda powers 0,1,2. "
        "Use integer literals, parentheses, unary signs, + - * /, signed literal powers "
        "from -4 to 4; no decimals, names, calls or 0**0. Each scalar: 256 bytes, "
        "64 AST nodes/depth 12, 12-digit literals, 256-bit reduced numerator/denominator "
        "at every node. Final JSON: 4096 bytes. Completion: 32768 UTF-8 bytes. "
        "Every matrix cell is graded, including both off-diagonal cells."
    )
