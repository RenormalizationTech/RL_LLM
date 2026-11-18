"""Frozen bounded software candidate pools; RNG streams never depend on quotas/workers."""

import random
from fractions import Fraction
from itertools import product

from cmt_rl.dataset_keys import digest, inversions
from cmt_rl.dataset_protocol import Candidate, PoolConfig, PrimaryFamily, Problem
from cmt_rl.p1_development import _pool
from cmt_verifier.operator_contracts import OperatorProblem, WeightedWord
from cmt_verifier.p1_contracts import P1Problem, RationalComplex, exact
from cmt_verifier.sw_contracts import SWProblem


def opaque_problem(problem: Problem) -> Problem:
    identity = digest(problem.model_dump(mode="json", exclude={"problem_id"}))
    return problem.model_copy(update={"problem_id": identity})


def _p1(rng: random.Random, index: int, attempts: int) -> P1Problem | None:
    mode = index % 6
    d = 2 if mode == 0 else 3 if mode in (1, 2) else 4
    hpool, vpool = _pool(8, 4), _pool(3, 4)
    positive = tuple(value for value in hpool if value >= Fraction(1, 2))
    nonzero = tuple(value for value in vpool if value)
    energies: tuple[Fraction, ...]
    couplings: tuple[RationalComplex, ...]
    for _ in range(attempts):
        if mode == 5:
            d = rng.choice((3, 4))
            gap, u, v = rng.choice(positive), rng.choice(nonzero), rng.choice(nonzero)
            energies = (Fraction(0), -gap, gap) if d == 3 else (Fraction(0), -gap, gap, gap)
            n = 0
            couplings = (
                (RationalComplex(real=exact(u), imag=exact(v)),) * 2
                if d == 3
                else (
                    RationalComplex(real=exact(u), imag=exact(v)),
                    RationalComplex(real=exact(u)),
                    RationalComplex(real=exact(v)),
                )
            )
        else:
            energies = tuple(rng.sample(hpool, d))
            ordered = sorted(range(d), key=lambda i: energies[i])
            n = (
                rng.choice((ordered[0], ordered[-1]))
                if mode in (0, 1, 3)
                else rng.choice(ordered[1:-1])
            )
            if any(
                abs(energies[n] - energy) < Fraction(1, 2)
                for i, energy in enumerate(energies)
                if i != n
            ):
                continue
            couplings = tuple(
                RationalComplex(real=exact(rng.choice(nonzero)), imag=exact(rng.choice(vpool)))
                for _ in range(d - 1)
            )
        zero = RationalComplex(real=exact(0))
        matrix = [[zero for _ in range(d)] for _ in range(d)]
        matrix[n][n] = RationalComplex(real=exact(rng.choice(vpool)))
        for m, coupling in zip((i for i in range(d) if i != n), couplings, strict=True):
            matrix[n][m] = coupling
            matrix[m][n] = coupling.conjugate()
        permutation = list(range(d))
        rng.shuffle(permutation)
        return P1Problem(
            problem_id="proposal",
            dimension=d,
            basis=tuple(f"b{i}" for i in permutation),
            h0_diagonal=tuple(exact(energies[i]) for i in permutation),
            v=tuple(tuple(matrix[i][j] for j in permutation) for i in permutation),
            target=permutation.index(n),
        )
    return None


def _sw(rng: random.Random, index: int, attempts: int) -> SWProblem | None:
    mode = index % 3
    d = 3 if mode == 0 else 4
    hpool, vpool = _pool(8, 4), _pool(3, 4)
    for _ in range(attempts):
        if mode == 2:
            distinct = sorted(rng.sample(hpool, 3))
            energies = [distinct[0], distinct[1], distinct[2], distinct[2]]
            rng.shuffle(energies)
        else:
            energies = rng.sample(hpool, d)
        ordered = sorted(range(d), key=lambda i: energies[i])
        if energies[ordered[2]] - energies[ordered[1]] < Fraction(1, 2):
            continue
        retained = rng.sample(ordered[:2], 2)
        matrix = [[exact(0) for _ in range(d)] for _ in range(d)]
        for i in range(d):
            for j in range(i, d):
                matrix[i][j] = matrix[j][i] = exact(rng.choice(vpool))
        return SWProblem(
            problem_id="proposal",
            dimension=d,
            basis=tuple(f"b{i}" for i in range(d)),
            h0_diagonal=tuple(exact(value) for value in energies),
            v=tuple(tuple(row) for row in matrix),
            retained=(retained[0], retained[1]),
        )
    return None


def _normal(rng: random.Random, index: int) -> OperatorProblem:
    catalog = tuple(word for length in range(5) for word in product(("a", "adag"), repeat=length))
    high = tuple(word for word in catalog if inversions(word) >= 3)
    low = tuple(word for word in catalog if inversions(word) <= 2)
    # Two active words with varied ratios create distinct canonical polynomials;
    # classifying merged inputs later handles cancellation and equivalent forms.
    first = rng.choice(high if index % 2 else low)
    second = rng.choice(catalog if index % 2 else low)
    coefficients = tuple(value for value in _pool(3, 4) if value)
    terms = tuple(
        WeightedWord.model_validate({"word": word, "coefficient": exact(rng.choice(coefficients))})
        for word in (first, second)
    )
    return OperatorProblem(problem_id="proposal", task="normal_order", input_terms=terms)


def generate_candidate(job: tuple[PoolConfig, PrimaryFamily, int]) -> Candidate | None:
    config, family, index = job
    config = type(config).model_validate(config)
    rng = random.Random(
        int(
            digest(
                {
                    "version": "bounded-candidate-pool-v1",
                    "seed": config.seed,
                    "salt": config.salt,
                    "family": family,
                    "index": index,
                }
            ),
            16,
        )
    )
    problem: Problem | None
    if family == "p1":
        problem = _p1(rng, index, config.proposal_attempts)
    elif family == "sw":
        problem = _sw(rng, index, config.proposal_attempts)
    else:
        problem = _normal(rng, index)
    return (
        Candidate(family=family, index=index, problem=opaque_problem(problem))
        if problem is not None
        else None
    )
