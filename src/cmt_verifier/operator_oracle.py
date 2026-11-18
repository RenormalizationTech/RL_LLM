"""Exact unnormalized right-to-left ladder oracle; no rewrite/helper imports.

For a fixed shift and eta power, both amplitudes are polynomials of degree at
most four. Five exact points certify this bounded class. Occupations 4..8 and
word/monomial length <=4 give headroom below cutoff 13, also checked at 17.
Private Fraction amplitudes may exceed coefficient serialization bounds.
"""

from fractions import Fraction
from typing import Literal, Self

from pydantic import model_validator

from cmt_verifier.contracts import (
    ContractError,
    OperatorPolynomial,
    StrictRecord,
    canonical_operator_terms,
)
from cmt_verifier.operator_contracts import OperatorProblem, validate_operator_problem

POINTS = (4, 5, 6, 7, 8)
SHIFTS = tuple(range(-4, 5))
CUTOFFS = (13, 17)
# Six 256-bit rational coefficients summed after <=4 bounded ladder actions
# need <=1554 canonical bits. Use a conservative explicit private scratch cap.
ACTION_BITS = 1600


class OperatorOracleResult(StrictRecord):
    method: Literal["unnormalized-ladder-degree4-v1"] = "unnormalized-ladder-degree4-v1"
    occupations: tuple[int, ...] = POINTS
    shifts: tuple[int, ...] = SHIFTS
    cutoffs: tuple[int, int] = CUTOFFS
    max_polynomial_degree: int = 4
    amplitude_checks: tuple[bool, ...]
    headroom_checked: bool
    cutoff_stable: bool
    max_action_bits: int

    @model_validator(mode="after")
    def proof_domain(self) -> Self:
        if (
            self.occupations != POINTS
            or self.shifts != SHIFTS
            or self.cutoffs != CUTOFFS
            or self.max_polynomial_degree != 4
            or len(self.amplitude_checks) != 180
            or not 0 <= self.max_action_bits <= ACTION_BITS
        ):
            raise ValueError("Invalid bounded ladder certificate domain")
        return self

    @property
    def accepted(self) -> bool:
        return self.headroom_checked and self.cutoff_stable and all(self.amplitude_checks)


def _action(word: tuple[str, ...], n: int, cutoff: int) -> tuple[int, int]:
    state, amplitude = n, 1
    for token in reversed(word):
        if token == "a":
            amplitude *= state
            state -= 1
        else:
            state += 1
        if not 0 <= state < cutoff:
            raise ContractError("Ladder action lacks required cutoff headroom")
    return state - n, amplitude


def check_operator_polynomial(
    problem: OperatorProblem, terms: OperatorPolynomial
) -> OperatorOracleResult:
    problem = validate_operator_problem(problem)
    terms = canonical_operator_terms(terms, max_eta=0 if problem.task == "normal_order" else 1)
    comparisons: list[bool] = []
    records: list[tuple[Fraction, ...]] = []
    max_bits = 0
    for cutoff in CUTOFFS:
        expected: dict[tuple[int, int, int], Fraction] = {}
        actual: dict[tuple[int, int, int], Fraction] = {}
        for n in POINTS:
            if problem.task == "normal_order":
                for term in problem.input_terms:
                    shift, amplitude = _action(term.word, n, cutoff)
                    key = (0, shift, n)
                    expected[key] = (
                        expected.get(key, Fraction(0)) + term.coefficient.as_fraction() * amplitude
                    )
            elif problem.task == "hp_plus":
                expected[(0, -1, n)] = Fraction(n)
                expected[(1, -1, n)] = Fraction(-n * (n - 1), 4)
            else:
                expected[(0, 1, n)] = Fraction(1)
                expected[(1, 1, n)] = Fraction(-n, 4)
            for monomial in terms:
                word = ("adag",) * monomial.p + ("a",) * monomial.q
                shift, amplitude = _action(word, n, cutoff)
                key = (monomial.eta_power, shift, n)
                actual[key] = (
                    actual.get(key, Fraction(0)) + monomial.coefficient.as_fraction() * amplitude
                )
        values: list[Fraction] = []
        for eta in range(2):
            for shift in SHIFTS:
                for n in POINTS:
                    left = expected.get((eta, shift, n), Fraction(0))
                    right = actual.get((eta, shift, n), Fraction(0))
                    for value in (left, right):
                        bits = max(value.numerator.bit_length(), value.denominator.bit_length())
                        if bits > ACTION_BITS:
                            raise ContractError(
                                "Bounded ladder scratch arithmetic exceeded its class cap"
                            )
                        max_bits = max(max_bits, bits)
                    comparisons.append(left == right)
                    values.extend((left, right))
        records.append(tuple(values))
    return OperatorOracleResult(
        amplitude_checks=tuple(comparisons),
        headroom_checked=True,
        cutoff_stable=records[0] == records[1],
        max_action_bits=max_bits,
    )
