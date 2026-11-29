"""R1 independent offline annotator: exact truth, rubric-v1 masks, predicates and ticks.

Scope: CPU-only scientific function for software/tuning fixture agreement checks.
It is not a runtime reward, judge, certifier, custody or data-reading framework.

Independence boundary (PH2 R1):
* Physics truth is re-derived here by routes different from the product references:
  P1 via the bivariate characteristic polynomial and simple-root series (with a
  truncated determinant residual check); SW via explicit S1/S2 linear solves and an
  exact truncated BCH transform (cross-checked against the symmetric-denominator
  closed form computed here); bosons via unnormalized ladder action, per-shift exact
  solves on n=4..8 and verification on n=0..8 at Fock cutoffs 13 and 17.
* Masks, critical predicates, public alternatives, reachable anchors and ticks are
  re-derived from the PH1 rubric_v1 decision order.
* Shared, disclosed primitives only: the accepted strict problem types
  (cmt_verifier.*_contracts) and the accepted bounded rational/format parser
  (cmt_verifier.rational.parse_completion). No new parser is introduced.
* This module must not import cmt_rl.private_rubric*, cmt_rl.private_truth_worker,
  cmt_rl.private_fixture_transforms, cmt_rl.fixture_* or the cmt_verifier
  oracle/perturbation/schrieffer_wolff/operators modules (enforced by tests).
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, cast

from pydantic import ValidationError

from cmt_verifier.contracts import MAX_BITS, ContractError, MatrixSeries, OperatorPolynomial, Series
from cmt_verifier.operator_contracts import OperatorProblem
from cmt_verifier.p1_contracts import P1Problem
from cmt_verifier.rational import FINAL_BYTES, CandidateInvalid, parse_completion
from cmt_verifier.sw_contracts import SWProblem

ANNOTATOR_VERSION = "independent-annotator-r1-v1"
RUBRIC_VERSION = "private-component-rubric-v1"

Key = tuple[int, int, int]
ExactMap = tuple[tuple[Key, Fraction], ...]
Problem = P1Problem | SWProblem | OperatorProblem
State = Literal["graded", "format_invalid", "unavailable"]
TruthReason = Literal[
    "no_simple_root",
    "nonreal_series",
    "residual_nonzero",
    "off_block_residual",
    "closed_form_mismatch",
    "ladder_inconsistent",
    "cutoff_mismatch",
    "degree_bounds",
    "answer_bounds",
    "supplied_truth_mismatch",
]

FIT_POINTS = (4, 5, 6, 7, 8)
CHECK_POINTS = tuple(range(9))
CUTOFFS = (13, 17)
MAX_TERMS = 6


class TruthUnavailableError(Exception):
    def __init__(self, reason: TruthReason) -> None:
        super().__init__(reason)
        self.reason: TruthReason = reason


# ---------------------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------------------


def coordinates(problem: Problem) -> tuple[Key, ...]:
    if isinstance(problem, P1Problem):
        return ((0, 0, 0), (1, 0, 0), (2, 0, 0))
    if isinstance(problem, SWProblem):
        return tuple((o, i, j) for o in range(3) for i in range(2) for j in range(2))
    etas = 1 if problem.task == "normal_order" else 2
    return tuple((e, p, q) for e in range(etas) for p in range(5) for q in range(5 - p))


# ---------------------------------------------------------------------------
# P1: characteristic polynomial and simple-root series over Gaussian rationals
# ---------------------------------------------------------------------------

Gauss = tuple[Fraction, Fraction]
ZERO_G: Gauss = (Fraction(0), Fraction(0))


def _gadd(x: Gauss, y: Gauss) -> Gauss:
    return (x[0] + y[0], x[1] + y[1])


def _gmul(x: Gauss, y: Gauss) -> Gauss:
    return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def _gdiv(x: Gauss, y: Gauss) -> Gauss:
    norm = y[0] * y[0] + y[1] * y[1]
    return _gmul(x, (y[0] / norm, -y[1] / norm))


def _gneg(x: Gauss) -> Gauss:
    return (-x[0], -x[1])


Poly2 = dict[tuple[int, int], Gauss]  # (power of x, power of lambda) -> coefficient


def _pmul(a: Poly2, b: Poly2) -> Poly2:
    out: Poly2 = {}
    for (i, j), u in a.items():
        for (k, m), w in b.items():
            key = (i + k, j + m)
            out[key] = _gadd(out.get(key, ZERO_G), _gmul(u, w))
    return {k: v for k, v in out.items() if v != ZERO_G}


def _permutation_sign(perm: tuple[int, ...]) -> int:
    sign = 1
    for i in range(len(perm)):
        for j in range(i + 1, len(perm)):
            if perm[i] > perm[j]:
                sign = -sign
    return sign


def _leibniz(entries: list[list[Poly2]]) -> Poly2:
    d = len(entries)
    total: Poly2 = {}
    for perm in itertools.permutations(range(d)):
        term: Poly2 = {(0, 0): (Fraction(_permutation_sign(perm)), Fraction(0))}
        for row, col in enumerate(perm):
            term = _pmul(term, entries[row][col])
            if not term:
                break
        for key, value in term.items():
            total[key] = _gadd(total.get(key, ZERO_G), value)
    return {k: v for k, v in total.items() if v != ZERO_G}


def _p1_truth(problem: P1Problem) -> dict[Key, Fraction]:
    d = problem.dimension
    h0 = [e.as_fraction() for e in problem.h0_diagonal]
    v: list[list[Gauss]] = [
        [(c.real.as_fraction(), c.imag.as_fraction()) for c in row] for row in problem.v
    ]
    e0 = h0[problem.target]
    # P(E0 + x, lambda) = det(H0 - E0 - x + lambda V), a polynomial in x and lambda.
    entries: list[list[Poly2]] = []
    for r in range(d):
        row: list[Poly2] = []
        for col in range(d):
            cell: Poly2 = {}
            if r == col:
                if h0[r] - e0:
                    cell[(0, 0)] = (h0[r] - e0, Fraction(0))
                cell[(1, 0)] = (Fraction(-1), Fraction(0))
            if v[r][col] != ZERO_G:
                cell[(0, 1)] = v[r][col]
            row.append(cell)
        entries.append(row)
    poly = _leibniz(entries)

    def coef(i: int, j: int) -> Gauss:
        return poly.get((i, j), ZERO_G)

    if coef(0, 0) != ZERO_G or coef(1, 0) == ZERO_G:
        raise TruthUnavailableError("no_simple_root")
    e1 = _gneg(_gdiv(coef(0, 1), coef(1, 0)))
    # lambda^2 condition: c10 e2 + c20 e1^2 + c11 e1 + c02 = 0
    rest = _gadd(_gadd(_gmul(coef(2, 0), _gmul(e1, e1)), _gmul(coef(1, 1), e1)), coef(0, 2))
    e2 = _gneg(_gdiv(rest, coef(1, 0)))
    if e1[1] or e2[1]:
        raise TruthUnavailableError("nonreal_series")
    # Independent residual: det(H0 + lambda V - E(lambda)) truncated through lambda^2.
    series_entries: list[list[Poly2]] = []
    for r in range(d):
        row = []
        for col in range(d):
            cell = {}
            if r == col:
                for power, value in ((0, h0[r] - e0), (1, -e1[0]), (2, -e2[0])):
                    if value:
                        cell[(0, power)] = (value, Fraction(0))
            if v[r][col] != ZERO_G:
                cell[(0, 1)] = _gadd(cell.get((0, 1), ZERO_G), v[r][col])
            row.append({k: x for k, x in cell.items() if x != ZERO_G})
        series_entries.append(row)
    residual = _leibniz(series_entries)
    if any(residual.get((0, power), ZERO_G) != ZERO_G for power in range(3)):
        raise TruthUnavailableError("residual_nonzero")
    return {(0, 0, 0): e0, (1, 0, 0): e1[0], (2, 0, 0): e2[0]}


# ---------------------------------------------------------------------------
# SW: explicit S1/S2 solves and truncated BCH, exact rationals
# ---------------------------------------------------------------------------

Mat = list[list[Fraction]]


def _zeros(d: int) -> Mat:
    return [[Fraction(0)] * d for _ in range(d)]


def _mm(a: Mat, b: Mat) -> Mat:
    d = len(a)
    return [
        [sum((a[i][k] * b[k][j] for k in range(d)), Fraction(0)) for j in range(d)]
        for i in range(d)
    ]


def _madd(a: Mat, b: Mat, scale: Fraction = Fraction(1)) -> Mat:
    return [
        [x + scale * y for x, y in zip(ra, rb, strict=True)] for ra, rb in zip(a, b, strict=True)
    ]


def _comm(a: Mat, b: Mat) -> Mat:
    return _madd(_mm(a, b), _mm(b, a), Fraction(-1))


SeriesMat = list[Mat]  # index = lambda power 0..2


def _sadd(a: SeriesMat, b: SeriesMat, scale: Fraction = Fraction(1)) -> SeriesMat:
    return [_madd(x, y, scale) for x, y in zip(a, b, strict=True)]


def _scomm(a: SeriesMat, b: SeriesMat) -> SeriesMat:
    d = len(a[0])
    out = [_zeros(d) for _ in range(3)]
    for i in range(3):
        for j in range(3 - i):
            out[i + j] = _madd(out[i + j], _comm(a[i], b[j]))
    return out


def _sw_truth(problem: SWProblem) -> dict[Key, Fraction]:
    d = problem.dimension
    energy = [e.as_fraction() for e in problem.h0_diagonal]
    v = [[x.as_fraction() for x in row] for row in problem.v]
    retained = set(problem.retained)

    def off(a: int, b: int) -> bool:
        return (a in retained) != (b in retained)

    h0 = _zeros(d)
    for i in range(d):
        h0[i][i] = energy[i]
    # Order 1: V_od + [S1, H0] = 0, with [S1, H0]_ab = S1_ab (E_b - E_a).
    s1 = _zeros(d)
    for a in range(d):
        for b in range(d):
            if off(a, b):
                s1[a][b] = v[a][b] / (energy[a] - energy[b])
    # Order 2 before S2: X2 = [S1, V] + 1/2 [S1, [S1, H0]]; S2 removes its off-block part.
    x2 = _madd(_comm(s1, v), _comm(s1, _comm(s1, h0)), Fraction(1, 2))
    s2 = _zeros(d)
    for a in range(d):
        for b in range(d):
            if off(a, b):
                s2[a][b] = x2[a][b] / (energy[a] - energy[b])
    for s in (s1, s2):
        if any(s[a][b] != -s[b][a] for a in range(d) for b in range(d)):
            raise TruthUnavailableError("off_block_residual")
    big_h: SeriesMat = [h0, v, _zeros(d)]
    big_s: SeriesMat = [_zeros(d), s1, s2]
    # exp(S) H exp(-S) = H + [S,H] + 1/2 [S,[S,H]] + ..., exact through lambda^2.
    first = _scomm(big_s, big_h)
    transformed = _sadd(_sadd(big_h, first), _scomm(big_s, first), Fraction(1, 2))
    for order in range(3):
        m = transformed[order]
        if any(m[a][b] for a in range(d) for b in range(d) if off(a, b)):
            raise TruthUnavailableError("off_block_residual")
        if any(m[a][b] != m[b][a] for a in range(d) for b in range(d)):
            raise TruthUnavailableError("off_block_residual")
    p = problem.retained
    truth = {
        (o, i, j): transformed[o][p[i]][p[j]] for o in range(3) for i in range(2) for j in range(2)
    }
    # Internal cross-check: symmetric-denominator closed form for the P block.
    q = problem.eliminated
    for i in range(2):
        for j in range(2):
            a, b = p[i], p[j]
            closed = Fraction(1, 2) * sum(
                (
                    v[a][m] * v[m][b] * (1 / (energy[a] - energy[m]) + 1 / (energy[b] - energy[m]))
                    for m in q
                ),
                Fraction(0),
            )
            if closed != truth[(2, i, j)] or v[a][b] != truth[(1, i, j)]:
                raise TruthUnavailableError("closed_form_mismatch")
            if (energy[a] if a == b else Fraction(0)) != truth[(0, i, j)]:
                raise TruthUnavailableError("closed_form_mismatch")
    return truth


# ---------------------------------------------------------------------------
# Bosons: unnormalized ladder |n) = (adag)^n |0>, a|n) = n|n-1), adag|n) = |n+1)
# ---------------------------------------------------------------------------

Ket = dict[int, Fraction]


def _apply_word(word: tuple[str, ...], n: int, cutoff: int) -> Ket:
    state: Ket = {n: Fraction(1)}
    for token in reversed(word):  # rightmost operator acts first
        new: Ket = {}
        for m, amp in state.items():
            if token == "adag":
                if m + 1 < cutoff:  # genuine Fock truncation
                    new[m + 1] = new.get(m + 1, Fraction(0)) + amp
            elif m > 0:
                new[m - 1] = new.get(m - 1, Fraction(0)) + m * amp
        state = {k: x for k, x in new.items() if x}
    return state


def _falling(n: int, q: int) -> int:
    out = 1
    for i in range(q):
        out *= n - i
    return out


def _monomial_action(terms: dict[tuple[int, int], Fraction], n: int, cutoff: int) -> Ket:
    out: Ket = {}
    for (p, q), coefficient in terms.items():
        if q > n:
            continue
        target = n - q + p
        if target >= cutoff:
            continue
        out[target] = out.get(target, Fraction(0)) + coefficient * _falling(n, q)
    return {k: x for k, x in out.items() if x}


def _solve(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    size = len(rhs)
    a = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(size):
        pivot = next((r for r in range(col, size) if a[r][col]), None)
        if pivot is None:
            raise TruthUnavailableError("ladder_inconsistent")
        a[col], a[pivot] = a[pivot], a[col]
        for r in range(size):
            if r != col and a[r][col]:
                factor = a[r][col] / a[col][col]
                a[r] = [x - factor * y for x, y in zip(a[r], a[col], strict=True)]
    return [a[i][size] / a[i][i] for i in range(size)]


def _amplitudes_to_terms(
    amplitude: dict[int, dict[int, Fraction]],
) -> dict[tuple[int, int], Fraction]:
    """amplitude[s][n] = coefficient of |n+s) in O|n); returns normal-ordered (p,q) -> c."""
    terms: dict[tuple[int, int], Fraction] = {}
    for s in range(-4, 5):
        q0 = max(0, -s)
        unknowns = [q0 + j for j in range(5)]
        matrix = [[Fraction(_falling(n, q)) for q in unknowns] for n in FIT_POINTS]
        rhs = [amplitude.get(s, {}).get(n, Fraction(0)) for n in FIT_POINTS]
        for q, c in zip(unknowns, _solve(matrix, rhs), strict=True):
            if c:
                p = q + s
                if p < 0 or p + q > 4:
                    raise TruthUnavailableError("degree_bounds")
                terms[(p, q)] = c
    return terms


def _operator_truth(problem: OperatorProblem) -> dict[Key, Fraction]:
    truth = dict.fromkeys(coordinates(problem), Fraction(0))
    if problem.task == "normal_order":
        words = [(t.coefficient.as_fraction(), tuple(t.word)) for t in problem.input_terms]

        def action(n: int, cutoff: int) -> Ket:
            out: Ket = {}
            for coefficient, word in words:
                for m, amp in _apply_word(word, n, cutoff).items():
                    out[m] = out.get(m, Fraction(0)) + coefficient * amp
            return {k: x for k, x in out.items() if x}

        amplitude: dict[int, dict[int, Fraction]] = {}
        for n in FIT_POINTS:
            for m, x in action(n, max(CUTOFFS)).items():
                amplitude.setdefault(m - n, {})[n] = x
        terms = _amplitudes_to_terms(amplitude)
        for n in CHECK_POINTS:
            actions = [action(n, cutoff) for cutoff in CUTOFFS]
            if any(a != actions[0] for a in actions):
                raise TruthUnavailableError("cutoff_mismatch")
            for cutoff, expected in zip(CUTOFFS, actions, strict=True):
                if _monomial_action(terms, n, cutoff) != expected:
                    raise TruthUnavailableError("ladder_inconsistent")
        for (p, q), c in terms.items():
            truth[(0, p, q)] = c
    else:
        # sqrt(1 - x) = 1 + binom(1/2, 1)(-x) + O(x^2); x = eta * N / 2.
        half_binomial = Fraction(1, 2)
        shift = -1 if problem.task == "hp_plus" else 1
        for eta in (0, 1):
            amplitude = {shift: {}}
            for n in FIT_POINTS + CHECK_POINTS:
                if problem.task == "hp_plus":
                    # sqrt(1 - eta N/2) a |n) = n * sqrt(1 - eta (n-1)/2) |n-1)
                    occupation, ladder = n - 1, Fraction(n)
                else:
                    # adag sqrt(1 - eta N/2) |n) = sqrt(1 - eta n/2) |n+1)
                    occupation, ladder = n, Fraction(1)
                factor = Fraction(1) if eta == 0 else -half_binomial * Fraction(occupation, 2)
                amplitude[shift][n] = ladder * factor if n > 0 or shift > 0 else Fraction(0)
            terms = _amplitudes_to_terms(amplitude)
            for n in CHECK_POINTS:
                expected = {n + shift: amplitude[shift][n]} if amplitude[shift][n] else {}
                for cutoff in CUTOFFS:
                    if _monomial_action(terms, n, cutoff) != expected:
                        raise TruthUnavailableError("ladder_inconsistent")
            for (p, q), c in terms.items():
                truth[(eta, p, q)] = c
    if sum(1 for x in truth.values() if x) > MAX_TERMS:
        raise TruthUnavailableError("answer_bounds")
    return truth


def validate_trusted_problem(problem: object) -> Problem:
    """Revalidate a trusted problem. Malformed/unsupported input raises ContractError:
    it is a caller error, never an annotation state and never a zero grade."""
    for cls in (P1Problem, SWProblem, OperatorProblem):
        if type(problem) is cls:
            try:
                return cls.model_validate(problem)
            except ValidationError as exc:
                raise ContractError("Invalid trusted problem for independent annotation") from exc
    raise ContractError("Unsupported trusted problem type for independent annotation")


def derive_truth(problem: Problem) -> ExactMap:
    """Independent exact truth as a complete ordered Fraction map.

    Raises ContractError for malformed trusted input and TruthUnavailableError when an
    independent check fails or the truth is not representable under the answer contract
    (256-bit reduced numerator/denominator; at most six operator terms)."""
    problem = validate_trusted_problem(problem)
    if isinstance(problem, P1Problem):
        values = _p1_truth(problem)
    elif isinstance(problem, SWProblem):
        values = _sw_truth(problem)
    else:
        values = _operator_truth(problem)
    if any(
        v.numerator.bit_length() > MAX_BITS or v.denominator.bit_length() > MAX_BITS
        for v in values.values()
    ):
        raise TruthUnavailableError("answer_bounds")
    return tuple((key, values[key]) for key in coordinates(problem))


# ---------------------------------------------------------------------------
# Candidate parsing (shared accepted parser, disclosed)
# ---------------------------------------------------------------------------


def candidate_map(problem: Problem, final: bytes) -> ExactMap:
    """Parse exact final payload bytes with the accepted parser; raises CandidateInvalid."""
    if type(final) is not bytes or len(final) > FINAL_BYTES:
        raise CandidateInvalid("bounds")
    if isinstance(problem, P1Problem):
        series = cast(
            Series, parse_completion(b"<final>" + final + b"</final>", False, kind="series")
        )
        return tuple(((i, 0, 0), x.as_fraction()) for i, x in enumerate(series))
    if isinstance(problem, SWProblem):
        mats = cast(
            MatrixSeries,
            parse_completion(b"<final>" + final + b"</final>", False, kind="matrix_series"),
        )
        return tuple(
            ((o, i, j), mats[o][i][j].as_fraction())
            for o in range(3)
            for i in range(2)
            for j in range(2)
        )
    terms = cast(
        OperatorPolynomial,
        parse_completion(
            b"<final>" + final + b"</final>",
            False,
            kind="operator_polynomial",
            max_eta=0 if problem.task == "normal_order" else 1,
        ),
    )
    lookup = {(t.eta_power, t.p, t.q): t.coefficient.as_fraction() for t in terms}
    return tuple((key, lookup.get(key, Fraction(0))) for key in coordinates(problem))


# ---------------------------------------------------------------------------
# Rubric v1, re-derived from the PH1 decision order
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Masks:
    mandatory: tuple[Key, ...]
    essential: tuple[Key, ...]
    secondary: tuple[Key, ...]
    zero: tuple[Key, ...]
    independent_essential: tuple[Key, ...]


def commuting_baseline(problem: OperatorProblem) -> dict[Key, Fraction]:
    base = dict.fromkeys(coordinates(problem), Fraction(0))
    for term in problem.input_terms:
        key = (0, sum(t == "adag" for t in term.word), sum(t == "a" for t in term.word))
        base[key] += term.coefficient.as_fraction()
    return base


def masks(problem: Problem, truth: dict[Key, Fraction]) -> Masks:
    keys = coordinates(problem)
    nonzero = {k for k in keys if truth[k]}
    if isinstance(problem, P1Problem):
        mandatory = {(0, 0, 0)}
        essential = {(2, 0, 0)} & nonzero
        secondary = {(1, 0, 0)} & nonzero
    elif isinstance(problem, SWProblem):
        mandatory = {k for k in keys if k[0] == 0}
        essential = {k for k in nonzero if k[0] == 2}
        secondary = {k for k in nonzero if k[0] == 1}
    elif problem.task == "normal_order":
        base = commuting_baseline(problem)
        mandatory = set()
        essential = {k for k in nonzero if truth[k] != base[k]}
        secondary = nonzero - essential
    else:
        mandatory, essential, secondary = set(), set(nonzero), set()
    zero = set(keys) - mandatory - essential - secondary
    independent = {k for k in essential if not isinstance(problem, SWProblem) or k[1] <= k[2]}
    return Masks(*(tuple(sorted(s)) for s in (mandatory, essential, secondary, zero, independent)))


def public_alternatives(
    problem: Problem, truth: dict[Key, Fraction]
) -> tuple[dict[Key, Fraction], ...]:
    keys = coordinates(problem)
    found: list[dict[Key, Fraction]] = []
    if isinstance(problem, SWProblem):
        # U A U^T for U a signed 2x2 permutation, applied to all three orders together.
        for perm in ((0, 1), (1, 0)):
            for signs in itertools.product((1, -1), repeat=2):
                found.append(
                    {
                        (o, i, j): signs[i] * signs[j] * truth[(o, perm[i], perm[j])]
                        for (o, i, j) in keys
                    }
                )
    elif isinstance(problem, OperatorProblem):
        if problem.task == "normal_order":
            found.append(commuting_baseline(problem))
        else:
            # Reversed ladder/sqrt order: a*sqrt(.) or sqrt(.)*adag adds -eta/4 a or -eta/4 adag.
            wrong = dict(truth)
            wrong[(1, 0, 1) if problem.task == "hp_plus" else (1, 1, 0)] -= Fraction(1, 4)
            found.append(wrong)
    unique: list[dict[Key, Fraction]] = []
    for alt in found:
        if alt != truth and alt not in unique:
            unique.append(alt)
    return tuple(unique)


def reachable_ticks(problem: Problem, m: Masks) -> tuple[int, ...]:
    hp = isinstance(problem, OperatorProblem) and problem.task != "normal_order"
    count = len(m.independent_essential)
    ticks = {0, 4}
    if not hp:
        if count >= 2:
            ticks.add(2)
        if count >= 3:
            ticks.add(1)
        if count >= 1 and m.secondary:
            ticks.add(3)
    return tuple(sorted(ticks))


def grade(
    problem: Problem, truth: dict[Key, Fraction], candidate: dict[Key, Fraction]
) -> tuple[int, tuple[str, ...], tuple[str, ...], tuple[Key, ...], Masks]:
    keys = coordinates(problem)
    m = masks(problem, truth)
    exact = tuple(k for k in keys if candidate[k] == truth[k])
    exact_set = set(exact)
    # 1. exact-first
    if len(exact) == len(keys):
        return 4, ("all_exact",), (), exact, m
    # 2. critical predicates, fixed reporting order
    critical: list[str] = []
    if not set(m.mandatory) <= exact_set:
        critical.append("mandatory_identity")
    if isinstance(problem, SWProblem) and any(
        candidate[(o, 0, 1)] != candidate[(o, 1, 0)] for o in range(3)
    ):
        critical.append("matrix_asymmetry")
    if any(truth[k] and (truth[k] > 0) != (candidate[k] > 0) and candidate[k] for k in keys):
        critical.append("opposite_sign")
    if any(candidate[k] for k in m.zero):
        critical.append("required_zero_or_spurious")
    if any(candidate == alt for alt in public_alternatives(problem, truth)):
        critical.append("differing_public_alternative")
    if critical:
        return 0, ("critical_error",), tuple(critical), exact, m
    hp = isinstance(problem, OperatorProblem) and problem.task != "normal_order"
    count = len(m.independent_essential)
    hits = sum(k in exact_set for k in m.independent_essential)
    # 3. binary family or no informative core
    if hp or count == 0:
        return 0, ("binary_or_no_core",), (), exact, m
    # 4. missing core
    if hits == 0:
        return 0, ("no_exact_core",), (), exact, m
    wrong_secondary = [k for k in m.secondary if k not in exact_set]
    if hits == count:
        # 5. complete core, only same-sign secondary magnitude errors
        if wrong_secondary and all(candidate[k] * truth[k] > 0 for k in wrong_secondary):
            return 3, ("same_sign_secondary_only",), (), exact, m
    elif not wrong_secondary:
        # 6. partial core with every secondary exact
        return (1 if 3 * hits <= count else 2), ("partial_exact_core",), (), exact, m
    # 7. otherwise
    return 0, ("ineligible_partial",), (), exact, m


# ---------------------------------------------------------------------------
# Public entry
# ---------------------------------------------------------------------------


def _q(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}"


def _keys_json(keys: tuple[Key, ...]) -> list[list[int]]:
    return [list(k) for k in keys]


def _map_json(values: ExactMap | None) -> list[list[object]] | None:
    return None if values is None else [[list(k), _q(v)] for k, v in values]


@dataclass(frozen=True)
class IndependentAnnotation:
    annotator_version: str
    rubric_version: str
    family: str
    task: str
    problem_id: str
    reference_id: str | None
    state: State
    reason: str
    truth: ExactMap | None
    supplied_truth: ExactMap | None
    candidate: ExactMap | None
    mandatory: tuple[Key, ...] | None
    essential: tuple[Key, ...] | None
    secondary: tuple[Key, ...] | None
    zero: tuple[Key, ...] | None
    independent_essential: tuple[Key, ...] | None
    exact: tuple[Key, ...] | None
    independent_essential_exact: int | None
    ticks: int | None
    reasons: tuple[str, ...]
    critical_predicates: tuple[str, ...]
    reachable_ticks: tuple[int, ...]

    @property
    def score(self) -> Fraction | None:
        return None if self.ticks is None else Fraction(self.ticks, 4)

    def to_json(self) -> dict[str, object]:
        def keys(v: tuple[Key, ...] | None) -> list[list[int]] | None:
            return None if v is None else _keys_json(v)

        return {
            "annotator_version": self.annotator_version,
            "rubric_version": self.rubric_version,
            "family": self.family,
            "task": self.task,
            "problem_id": self.problem_id,
            "reference_id": self.reference_id,
            "state": self.state,
            "reason": self.reason,
            "truth": _map_json(self.truth),
            "supplied_truth": _map_json(self.supplied_truth),
            "candidate": _map_json(self.candidate),
            "mandatory": keys(self.mandatory),
            "essential": keys(self.essential),
            "secondary": keys(self.secondary),
            "zero": keys(self.zero),
            "independent_essential": keys(self.independent_essential),
            "exact": keys(self.exact),
            "independent_essential_exact": self.independent_essential_exact,
            "ticks": self.ticks,
            "score": None if self.score is None else _q(self.score),
            "reasons": list(self.reasons),
            "critical_predicates": list(self.critical_predicates),
            "reachable_ticks": list(self.reachable_ticks),
        }

    def to_json_bytes(self) -> bytes:
        return json.dumps(
            self.to_json(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()


def _family_task(problem: Problem) -> tuple[str, str, str]:
    if isinstance(problem, P1Problem):
        return "p1", "p1", problem.problem_id
    if isinstance(problem, SWProblem):
        return "sw", "sw", problem.problem_id
    return "operator", problem.task, problem.problem_id


def _check_supplied(problem: Problem, supplied: object) -> ExactMap:
    """A supplied expected truth is trusted input: wrong shape/type raises ContractError."""
    keys = coordinates(problem)
    if (
        type(supplied) is not tuple
        or len(supplied) != len(keys)
        or any(type(pair) is not tuple or len(pair) != 2 for pair in supplied)
        or tuple(pair[0] for pair in supplied) != keys
        or any(type(pair[1]) is not Fraction for pair in supplied)
    ):
        raise ContractError("Supplied expected truth must be a complete ordered Fraction map")
    return cast(ExactMap, supplied)


def annotate(
    problem: Problem,
    candidate_final_json: bytes,
    *,
    expected_truth: ExactMap | None = None,
    reference_id: str | None = None,
) -> IndependentAnnotation:
    """Annotate exact final payload bytes (without <final> tags) for one problem.

    Trusted-input errors (malformed/unsupported problem, malformed supplied truth,
    non-bytes reference id) raise ContractError before any state is produced.
    Precedence: truth (unavailable) before candidate format (format_invalid).
    ``format_invalid`` corresponds to the product's ``format_rejected``; integration
    must map the names explicitly.
    A supplied expected truth never replaces the independent truth; any inequality is
    ``unavailable/supplied_truth_mismatch`` with both maps reported.
    """
    problem = validate_trusted_problem(problem)
    if reference_id is not None and type(reference_id) is not str:
        raise ContractError("reference_id must be a string or None")
    supplied: ExactMap | None = (
        None if expected_truth is None else _check_supplied(problem, expected_truth)
    )
    family, task, problem_id = _family_task(problem)
    empty = dict(
        annotator_version=ANNOTATOR_VERSION,
        rubric_version=RUBRIC_VERSION,
        family=family,
        task=task,
        problem_id=problem_id,
        reference_id=reference_id,
        mandatory=None,
        essential=None,
        secondary=None,
        zero=None,
        independent_essential=None,
        exact=None,
        independent_essential_exact=None,
        ticks=None,
        critical_predicates=(),
        reachable_ticks=(),
    )
    truth: ExactMap | None = None
    try:
        truth = derive_truth(problem)
        if supplied is not None:
            if supplied != truth:
                raise TruthUnavailableError("supplied_truth_mismatch")
    except TruthUnavailableError as exc:
        return IndependentAnnotation(
            **empty,  # type: ignore[arg-type]
            state="unavailable",
            reason=exc.reason,
            truth=truth,
            supplied_truth=supplied if exc.reason == "supplied_truth_mismatch" else None,
            candidate=None,
            reasons=(exc.reason,),
        )
    assert truth is not None
    try:
        candidate = candidate_map(problem, candidate_final_json)
    except CandidateInvalid as exc:
        return IndependentAnnotation(
            **empty,  # type: ignore[arg-type]
            state="format_invalid",
            reason=str(exc.reason),
            truth=truth,
            supplied_truth=supplied,
            candidate=None,
            reasons=(str(exc.reason),),
        )
    truth_d, cand_d = dict(truth), dict(candidate)
    ticks, reasons, critical, exact, m = grade(problem, truth_d, cand_d)
    return IndependentAnnotation(
        annotator_version=ANNOTATOR_VERSION,
        rubric_version=RUBRIC_VERSION,
        family=family,
        task=task,
        problem_id=problem_id,
        reference_id=reference_id,
        state="graded",
        reason=reasons[0],
        truth=truth,
        supplied_truth=supplied,
        candidate=candidate,
        mandatory=m.mandatory,
        essential=m.essential,
        secondary=m.secondary,
        zero=m.zero,
        independent_essential=m.independent_essential,
        exact=exact,
        independent_essential_exact=sum(k in set(exact) for k in m.independent_essential),
        ticks=ticks,
        reasons=reasons,
        critical_predicates=critical,
        reachable_ticks=reachable_ticks(problem, m),
    )
