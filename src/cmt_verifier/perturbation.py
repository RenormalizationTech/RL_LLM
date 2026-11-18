"""Exact nondegenerate energy coefficients; no floating-point arithmetic."""

import json
from fractions import Fraction

from pydantic import ValidationError

from cmt_verifier.contracts import ContractError, Series, SeriesRequest
from cmt_verifier.p1_contracts import (
    P1Problem,
    P1Reference,
    exact,
    validate_problem,
    validate_series,
)
from cmt_verifier.rational import LITERAL_DIGITS


def energy_reference(problem: P1Problem) -> P1Reference:
    problem = validate_problem(problem)
    n = problem.target
    e0 = problem.h0_diagonal[n].as_fraction()
    e1 = problem.v[n][n].real.as_fraction()
    e2 = Fraction(0)
    for m in range(problem.dimension):
        if m != n:
            coupling = problem.v[n][m]
            norm_squared = coupling.real.as_fraction() ** 2 + coupling.imag.as_fraction() ** 2
            e2 += norm_squared / (e0 - problem.h0_diagonal[m].as_fraction())
    try:
        coefficients = (exact(e0), exact(e1), exact(e2))
    except ValidationError as exc:
        raise ContractError("Exact reference exceeds the supported rational bound") from exc
    return P1Reference(problem_digest=problem.digest(), coefficients=coefficients)


class ReferenceEncodingError(ContractError):
    """A trusted reference cannot be spelled in the current candidate grammar."""


def series_final(coefficients: Series) -> str:
    """Encode a private reference in T2's grammar; never add it to a public prompt."""
    values = validate_series(coefficients)
    strings = []
    for value in values:
        if max(len(str(abs(value.numerator))), len(str(value.denominator))) > LITERAL_DIGITS:
            raise ReferenceEncodingError("Reference integer literals exceed rational-v1 limits")
        strings.append(
            str(value.numerator)
            if value.denominator == 1
            else f"{value.numerator}/{value.denominator}"
        )
    return (
        "<final>"
        + json.dumps({"kind": "series", "coefficients": strings}, separators=(",", ":"))
        + "</final>"
    )


def grading_request(
    problem: P1Problem,
    reference: P1Reference,
    *,
    request_id: str,
    group_id: str,
    sample_id: str,
) -> SeriesRequest:
    problem = validate_problem(problem)
    try:
        reference = P1Reference.model_validate(reference)
        if reference.problem_digest != problem.digest():
            raise ContractError("Reference belongs to a different physics problem")
        return SeriesRequest(
            request_id=request_id,
            problem_id=problem.problem_id,
            group_id=group_id,
            sample_id=sample_id,
            reference=reference.coefficients,
        )
    except ValidationError as exc:
        raise ContractError("Invalid private reference or grading identity") from exc


def public_prompt(problem: P1Problem) -> str:
    """Render only public inputs. The API has no reference parameter."""
    problem = validate_problem(problem)
    inputs = problem.model_dump(mode="json")
    return (
        "Compute the energy coefficients e0, e1, e2 of the specified nondegenerate target "
        "for H=H0+lambda*V through order lambda**2. H0 is diagonal in the ordered basis; "
        "target is a zero-based basis index. Each real/imaginary scalar is an exact "
        "numerator/positive-denominator pair. All matrix entries and energy coefficients "
        f"use {problem.energy_unit}; lambda is dimensionless.\n"
        + json.dumps(inputs, sort_keys=True, separators=(",", ":"))
        + '\nReturn exactly one <final> JSON block with kind "series" and exactly three '
        "coefficient strings ordered [e0,e1,e2]. Use exact rational arithmetic with "
        "integer literals, parentheses, unary signs, + - * / and signed literal integer "
        "powers from -4 to 4; no decimals, symbols, functions or 0**0. "
        "Scalar limits: 256 bytes, 64 AST nodes, depth 12, 12-digit integer literals, "
        "256-bit reduced numerator/denominator at every arithmetic node. "
        "Final JSON limit: 4096 bytes; whole completion limit: 32768 UTF-8 bytes. "
        "Optional explanation outside the final block is not graded."
    )
