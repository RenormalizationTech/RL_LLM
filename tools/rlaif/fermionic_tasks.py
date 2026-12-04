"""Exact scalar targets for normal ordering on three fermion modes."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations, permutations

from sympy import Matrix

from tools.rlaif.answer_key_campaign import PublicTask
from tools.student_rl14b.contracts import digest

MODES = 3
TIERS = (4, 6, 8)
PER_TIER = 8
COUNT = len(TIERS) * PER_TIER
CONFIRMATION_COUNT = 32
PRELIMINARY_SUBMITTED = 7
type Word = tuple[int, ...]
type Polynomial = dict[Word, Fraction]


@dataclass(frozen=True)
class FermionicCase:
    terms: Polynomial
    target: Word
    ordered: Polynomial
    answer: Fraction
    length: int


@cache
def normal_word(word: Word) -> tuple[tuple[Word, int], ...]:
    for index, (left, right) in enumerate(zip(word[:-1], word[1:], strict=True)):
        if left == right:
            return ()
        if left > right:
            before, after = word[:index], word[index + 2 :]
            result = {key: -value for key, value in normal_word(before + (right, left) + after)}
            if left == right + MODES:
                for key, value in normal_word(before + after):
                    result[key] = result.get(key, 0) + value
            return tuple((key, value) for key, value in result.items() if value)
    return ((word, 1),)


def fock_matrix(word: Word) -> tuple[int, ...]:
    dim = 1 << MODES
    matrix = [0] * (dim * dim)
    for initial in range(dim):
        state, sign = initial, 1
        for token in reversed(word):
            mode = token % MODES
            mask = 1 << mode
            if bool(state & mask) == (token < MODES):
                break
            if (state & (mask - 1)).bit_count() % 2:
                sign = -sign
            state ^= mask
        else:
            matrix[state * dim + initial] = sign
    return tuple(matrix)


def matrix_elements(terms: Polynomial) -> tuple[Fraction, ...]:
    vectors = [(weight, fock_matrix(word)) for word, weight in terms.items()]
    return tuple(
        sum((weight * vector[i] for weight, vector in vectors), Fraction())
        for i in range(1 << (2 * MODES))
    )


def check_basis() -> int:
    tokens = range(2 * MODES)
    words = [word for length in range(len(tokens) + 1) for word in combinations(tokens, length)]
    det = int(Matrix([fock_matrix(word) for word in words]).det())
    if abs(det) != 1:
        raise ValueError("Canonical monomials must form a basis of the full Fock operator space")
    return len(words)


def draw_word(rng: random.Random, length: int) -> Word:
    creators = rng.choices(range(MODES), k=length // 2)
    annihilators = [mode if rng.randrange(5) else rng.randrange(MODES) for mode in creators]
    word = creators + [mode + MODES for mode in annihilators]
    rng.shuffle(word)
    return tuple(word)


def render(word: Word) -> str:
    return " ".join(f"{'C' if token < MODES else 'A'}{token % MODES}" for token in word)


def render_problem(terms: Polynomial, target: Word, *, stop_after_final: bool = False) -> str:
    expression = " +\n".join(f"({weight}) [{render(word)}]" for word, weight in terms.items())
    problem = (
        "For three fermionic modes 0, 1, and 2, let Ci create and Ai annihilate a fermion in "
        "mode i. Use Ai Cj = delta(i,j) I - Cj Ai, where delta(i,j) is 1 when i=j and 0 "
        "otherwise. Any two creation operators anticommute, as do any two annihilation "
        "operators. Ci Ci = Ai Ai = 0. Products inside brackets are in written order.\n"
        "Write the operator in the basis with all C operators on the left, and increasing "
        "mode index from left to right within each of the C and A blocks.\n"
        f"Operator:\n{expression}\n"
        f"What is the exact coefficient of [{render(target)}] in that basis? A missing term "
        "has coefficient zero. "
    )
    if stop_after_final:
        return problem + (
            "Your last line must be a single <final> block containing just the exact integer "
            "or fraction in plain text, for example <final>17/19</final>. The example only "
            "shows the format. A brief derivation may precede this line. Stop immediately "
            "after the closing tag. Do not add text or punctuation after it."
        )
    return problem + (
        "An explanation is optional. End with exactly one <final> block "
        "containing only an integer or fraction, as in <final>17/19</final>. "
        "The example only shows the format."
    )


def operator_identity(
    ordered: Polynomial, target: Word, *, scale_invariant: bool
) -> tuple[tuple[tuple[Word, Fraction], ...], Word]:
    terms = sorted(ordered.items())
    scale = terms[0][1] if scale_invariant else Fraction(1)
    return tuple((word, factor / scale) for word, factor in terms), target


def structural_identity(
    ordered: Polynomial, target: Word
) -> tuple[tuple[tuple[Word, Fraction], ...], Word]:
    identities = []
    for modes in permutations(range(MODES)):
        substitution = modes + tuple(mode + MODES for mode in modes)
        transformed = {}
        for word, value in ordered.items():
            ((permuted, sign),) = normal_word(tuple(substitution[token] for token in word))
            transformed[permuted] = sign * value
        ((target_word, _),) = normal_word(tuple(substitution[token] for token in target))
        identities.append(operator_identity(transformed, target_word, scale_invariant=True))
    return min(identities)


def input_pair_identity(words: tuple[Word, ...]) -> tuple[Word, ...]:
    """Ignore weights, mode names, summand order, and Hermitian conjugation."""
    adjoints = tuple(tuple((token + MODES) % (2 * MODES) for token in reversed(w)) for w in words)
    return min(
        tuple(sorted(tuple(substitution[token] for token in word) for word in candidate))
        for modes in permutations(range(MODES))
        for substitution in (modes + tuple(mode + MODES for mode in modes),)
        for candidate in (words, adjoints)
    )


def generate_cases(
    lengths: tuple[int, ...],
    per_length: int,
    seed: int,
    *,
    prior: tuple[FermionicCase, ...] = (),
    structural: bool = False,
    zero_positions: frozenset[int] | None = None,
    reserved_input_pairs: frozenset[tuple[Word, ...]] = frozenset(),
    unique_input_pairs: bool = False,
) -> list[FermionicCase]:
    rng = random.Random(seed)
    cases = []

    def identity(case: FermionicCase) -> tuple[tuple[tuple[Word, Fraction], ...], Word]:
        if structural:
            return structural_identity(case.ordered, case.target)
        return operator_identity(case.ordered, case.target, scale_invariant=bool(prior))

    seen_words = {tuple(sorted(case.terms)) for case in prior}
    seen_operators = {identity(case) for case in prior}
    seen_input_pairs = set(reserved_input_pairs)
    for length in lengths:
        candidates: set[Word] = set()
        for _ in range(12000):
            word = draw_word(rng, length)
            if normal_word(word):
                candidates.add(word)
            if len(candidates) >= 384:
                break
        pool = sorted(candidates)
        for index in range(per_length):
            want_zero = index % 4 == 2 if zero_positions is None else index in zero_positions
            for _ in range(16000 if structural else 2000):
                words = tuple(rng.sample(pool, 2 if length == 4 else 3))
                signature = tuple(sorted(words))
                if signature in seen_words:
                    continue
                input_pair = (
                    input_pair_identity(signature) if seen_input_pairs or unique_input_pairs else ()
                )
                if input_pair in seen_input_pairs:
                    continue
                expansions = [dict(normal_word(word)) for word in words]
                targets = sorted(
                    target
                    for target in set().union(*expansions)
                    if len(target) in (2, 4)
                    and len(target) < length
                    and sum(target in expansion for expansion in expansions) >= 2
                )
                if not targets:
                    continue
                target = rng.choice(targets)
                weights = [
                    Fraction(rng.choice((-5, -3, -2, -1, 1, 2, 3, 5)), rng.choice((1, 2, 3, 5)))
                    for _ in words
                ]
                if want_zero:
                    compensate = next(
                        i for i, expansion in enumerate(expansions) if target in expansion
                    )
                    rest = sum(
                        weight * expansion.get(target, 0)
                        for i, (weight, expansion) in enumerate(
                            zip(weights, expansions, strict=True)
                        )
                        if i != compensate
                    )
                    if not rest:
                        continue
                    weights[compensate] = -rest / expansions[compensate][target]
                expected: Polynomial = defaultdict(Fraction)
                for weight, expansion in zip(weights, expansions, strict=True):
                    for word, coefficient in expansion.items():
                        expected[word] += weight * coefficient
                expected = {word: value for word, value in expected.items() if value}
                answer = expected.get(target, Fraction())
                if (answer == 0) != want_zero or not expected:
                    continue
                case = FermionicCase(
                    dict(zip(words, weights, strict=True)), target, expected, answer, length
                )
                operator_id = identity(case)
                if operator_id in seen_operators:
                    continue
                if matrix_elements(case.terms) != matrix_elements(expected):
                    raise ValueError("Anticommutator expansion failed the exact Fock-space check")
                cases.append(case)
                seen_words.add(signature)
                seen_operators.add(operator_id)
                if unique_input_pairs:
                    seen_input_pairs.add(input_pair)
                break
            else:
                raise RuntimeError(f"Could not freeze case {index} for length {length}")
    rng.shuffle(cases)
    return cases


def confirmation_cases(
    prior: list[FermionicCase],
) -> tuple[list[FermionicCase], list[FermionicCase]]:
    preliminary = generate_cases((4,), CONFIRMATION_COUNT, 213626501, prior=tuple(prior))
    exposed = prior + preliminary[:PRELIMINARY_SUBMITTED]
    final = generate_cases(
        (4,), CONFIRMATION_COUNT, 926175360, prior=tuple(exposed), structural=True
    )
    return preliminary, final


def seen_physics_cases() -> list[FermionicCase]:
    initial = generate_cases(TIERS, PER_TIER, 995722801)
    preliminary, final = confirmation_cases(initial)
    return initial + preliminary[:PRELIMINARY_SUBMITTED] + final


def make_screen(
    *, confirmation: bool = False, legacy: bool = False
) -> tuple[list[PublicTask], dict[str, dict[str, str | int]], int]:
    rank = check_basis()
    cases = generate_cases(TIERS, PER_TIER, 995722801)
    version = "fermionic-normal-order-screen-v1"
    if confirmation:
        prelim, final = confirmation_cases(cases)
        if legacy:
            cases = prelim
            version = "fermionic-normal-order-length4-confirmation-v1"
        else:
            cases = final
            version = "fermionic-normal-order-length4-confirmation-v2"
    problems = []
    refs: dict[str, dict[str, str | int]] = {}
    for case in cases:
        prompt = render_problem(case.terms, case.target, stop_after_final=confirmation)
        case_id = digest([version, prompt])[:20]
        problems.append(PublicTask(case_id, prompt))
        refs[case_id] = {"answer": str(case.answer), "word_length": case.length}
    if len(refs) != len(cases):
        raise ValueError("Repeated generated prompt")
    return problems, refs, rank
