"""Versioned, exact leakage descriptors and raw structural predicates.

These are deliberately second-order/task-specific equivalence relations, not
general Hamiltonian canonicalizers or hashes of final answers.
"""

import hashlib
import json
from fractions import Fraction
from itertools import permutations, product
from typing import Literal

from cmt_verifier.operator_contracts import OperatorProblem, validate_operator_problem
from cmt_verifier.operators import operator_reference
from cmt_verifier.p1_contracts import P1Problem, validate_problem
from cmt_verifier.sw_contracts import SWProblem, validate_sw_problem

Family = Literal["p1", "sw", "normal_order", "hp_demo"]
ORDINARY_P1 = ("p1_d2", "p1_d3_extreme", "p1_d3_interior", "p1_d4_extreme")
STRUCTURAL_P1 = ("p1_d4_interior", "p1_cancellation")


def canonical_json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def _r(value: Fraction) -> tuple[int, int]:
    return value.numerator, value.denominator


def p1_descriptor(problem: P1Problem) -> dict[str, object]:
    problem = validate_problem(problem)
    n = problem.target
    groups: dict[Fraction, Fraction] = {}
    for m, energy in enumerate(problem.h0_diagonal):
        if m != n:
            v = problem.v[n][m]
            weight = v.real.as_fraction() ** 2 + v.imag.as_fraction() ** 2
            if weight:
                gap = problem.h0_diagonal[n].as_fraction() - energy.as_fraction()
                groups[gap] = groups.get(gap, Fraction(0)) + weight
    return {
        "version": "p1-leakage-v1",
        "target_vnn": _r(abs(problem.v[n][n].real.as_fraction())),
        "channels": tuple((_r(gap), _r(weight)) for gap, weight in sorted(groups.items())),
    }


def _sw_data(
    problem: SWProblem,
) -> tuple[
    tuple[Fraction, ...], tuple[tuple[Fraction, ...], ...], dict[Fraction, tuple[Fraction, ...]]
]:
    p = problem.retained
    origin = min(problem.h0_diagonal[i].as_fraction() for i in p)
    energies = tuple(problem.h0_diagonal[i].as_fraction() - origin for i in p)
    vpp = tuple(tuple(problem.v[i][j].as_fraction() for j in p) for i in p)
    grams: dict[Fraction, tuple[Fraction, ...]] = {}
    for q in problem.eliminated:
        energy = problem.h0_diagonal[q].as_fraction() - origin
        b = tuple(problem.v[i][q].as_fraction() for i in p)
        old = grams.get(energy, (Fraction(0),) * 4)
        grams[energy] = tuple(old[2 * i + j] + b[i] * b[j] for i in range(2) for j in range(2))
    return energies, vpp, {energy: g for energy, g in grams.items() if any(g)}


def sw_descriptor(problem: SWProblem) -> dict[str, object]:
    problem = validate_sw_problem(problem)
    energies, vpp, grams = _sw_data(problem)
    options: list[dict[str, object]] = []
    for permutation in permutations(range(2)):
        for signs in product((-1, 1), repeat=2):
            for reversal in (-1, 1):
                options.append(
                    {
                        "version": "sw-leakage-v1",
                        "retained_energies": tuple(_r(energies[i]) for i in permutation),
                        "vpp": tuple(
                            tuple(
                                _r(
                                    reversal
                                    * signs[i]
                                    * signs[j]
                                    * vpp[permutation[i]][permutation[j]]
                                )
                                for j in range(2)
                            )
                            for i in range(2)
                        ),
                        "q_grams": tuple(
                            (
                                _r(energy),
                                tuple(
                                    _r(signs[i] * signs[j] * g[2 * permutation[i] + permutation[j]])
                                    for i in range(2)
                                    for j in range(2)
                                ),
                            )
                            for energy, g in sorted(grams.items())
                        ),
                    }
                )
    return min(options, key=canonical_json)


def normal_descriptor(problem: OperatorProblem) -> dict[str, object]:
    problem = validate_operator_problem(problem)
    if problem.task != "normal_order":
        return {"version": "hp-related-demonstration-v1"}
    values = {
        (term.p, term.q): term.coefficient.as_fraction()
        for term in operator_reference(problem).terms
    }

    def normalized(
        mapping: dict[tuple[int, int], Fraction],
    ) -> tuple[tuple[int, int, tuple[int, int]], ...]:
        if not mapping:
            return ()
        scale = mapping[min(mapping)]
        return tuple(
            (p, q, _r(coefficient / scale)) for (p, q), coefficient in sorted(mapping.items())
        )

    original = normalized(values)
    adjoint = normalized({(q, p): value for (p, q), value in values.items()})
    return {"version": "normal-leakage-v1", "terms": min((original, adjoint), key=canonical_json)}


def family_of(problem: P1Problem | SWProblem | OperatorProblem) -> Family:
    if isinstance(problem, P1Problem):
        return "p1"
    if isinstance(problem, SWProblem):
        return "sw"
    return "normal_order" if problem.task == "normal_order" else "hp_demo"


def leakage_group_id(problem: P1Problem | SWProblem | OperatorProblem) -> str:
    if isinstance(problem, P1Problem):
        return digest(p1_descriptor(problem))
    if isinstance(problem, SWProblem):
        return digest(sw_descriptor(problem))
    return digest(normal_descriptor(problem))


def active_words(problem: OperatorProblem) -> dict[tuple[str, ...], Fraction]:
    problem = validate_operator_problem(problem)
    values: dict[tuple[str, ...], Fraction] = {}
    for term in problem.input_terms:
        values[term.word] = values.get(term.word, Fraction(0)) + term.coefficient.as_fraction()
    return {word: value for word, value in values.items() if value}


def inversions(word: tuple[str, ...]) -> int:
    return sum(
        left == "a" and right == "adag" for i, left in enumerate(word) for right in word[i + 1 :]
    )


def eligibility(problem: P1Problem | SWProblem | OperatorProblem) -> str | None:
    if isinstance(problem, P1Problem):
        problem = validate_problem(problem)
        n = problem.target
        if problem.minimum_gap.as_fraction() < Fraction(1, 2):
            return None
        if any(
            problem.v[i][j].real.numerator or problem.v[i][j].imag.numerator
            for i in range(problem.dimension)
            for j in range(problem.dimension)
            if i != n and j != n and i != j
        ):
            return None
        contributions = []
        for m in range(problem.dimension):
            if m != n:
                v = problem.v[n][m]
                weight = v.real.as_fraction() ** 2 + v.imag.as_fraction() ** 2
                if weight:
                    contributions.append(
                        weight
                        / (
                            problem.h0_diagonal[n].as_fraction()
                            - problem.h0_diagonal[m].as_fraction()
                        )
                    )
        count = len(contributions)
        interior = any(value > 0 for value in contributions) and any(
            value < 0 for value in contributions
        )
        correction = sum(contributions, Fraction(0))
        if problem.dimension in (3, 4) and count >= 2 and interior and not correction:
            return "p1_cancellation"
        if problem.dimension == 4 and count == 3 and interior and correction:
            return "p1_d4_interior"
        if problem.dimension == 2 and count == 1:
            return "p1_d2"
        if problem.dimension == 3 and count == 2:
            return (
                "p1_d3_interior"
                if interior and correction
                else "p1_d3_extreme"
                if not interior
                else None
            )
        if problem.dimension == 4 and count == 3 and not interior:
            return "p1_d4_extreme"
        return None
    if isinstance(problem, SWProblem):
        problem = validate_sw_problem(problem)
        qenergies = tuple(problem.h0_diagonal[q].as_fraction() for q in problem.eliminated)
        if problem.dimension == 3 or len(set(qenergies)) == len(qenergies):
            return "sw_ordinary"
        _, _, grams = _sw_data(problem)
        if len(grams) == 1:
            gram = next(iter(grams.values()))
            if gram[0] * gram[3] - gram[1] * gram[2] != 0:
                return "sw_structural"
        return None
    problem = validate_operator_problem(problem)
    if problem.task != "normal_order":
        return None
    return (
        "normal_structural"
        if any(inversions(word) >= 3 for word in active_words(problem))
        else "normal_ordinary"
    )


def is_structural(label: str | None) -> bool:
    return label in (*STRUCTURAL_P1, "sw_structural", "normal_structural")
