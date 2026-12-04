"""Fresh exact-answer tasks for a local teacher–student RLAIF screen."""

import hashlib
import random
import re
from dataclasses import dataclass
from fractions import Fraction
from itertools import product

ANSWER_RULE = (
    " Give the exact answer as an integer or a fraction a/b. Finish with exactly one "
    "<final>answer</final> block containing only that number."
)
TIERS = ("linear-3", "linear-4", "count-6", "count-8", "trace-5", "trace-8")
ADAPTIVE_TIERS = ("linear-4", "pairtrace-6")


@dataclass(frozen=True)
class Task:
    case_id: str
    tier: str
    prompt: str
    answer: str


def final_answer(text: str) -> Fraction | None:
    if len(text.encode()) > 65536 or text.count("<final>") != 1 or text.count("</final>") != 1:
        return None
    final = re.search(r"<final>\s*([+-]?\d{1,16}(?:\s*/\s*[+-]?\d{1,16})?)\s*</final>\s*\Z", text)
    if final is None:
        return None
    numerator, separator, denominator = final[1].partition("/")
    den = int(denominator) if separator else 1
    return Fraction(int(numerator), den) if den else None


def linear_answer(matrix: list[list[int]], rhs: list[int]) -> tuple[Fraction, ...] | None:
    rows = [
        [Fraction(value) for value in row + [constant]]
        for row, constant in zip(matrix, rhs, strict=True)
    ]
    size = len(rows)
    for k in range(size):
        pivot = next((i for i in range(k, size) if rows[i][k]), None)
        if pivot is None:
            return None
        rows[k], rows[pivot] = rows[pivot], rows[k]
        divisor = rows[k][k]
        rows[k] = [value / divisor for value in rows[k]]
        for i, row in enumerate(rows):
            if i != k and row[k]:
                rows[i] = [x - row[k] * y for x, y in zip(row, rows[k], strict=True)]
    return tuple(row[-1] for row in rows)


def linear(rng: random.Random, size: int) -> tuple[str, Fraction]:
    for _ in range(100):
        # A short RHS keeps the setup simple while the exact solution is often fractional.
        matrix = [
            [rng.choice((-4, -3, -2, -1, 1, 2, 3, 4)) for _ in range(size)] for _ in range(size)
        ]
        rhs = [rng.randint(-9, 9) for _ in range(size)]
        solution = linear_answer(matrix, rhs)
        if solution is not None and solution[0].denominator > 2:
            if any(
                sum(a * x for a, x in zip(row, solution, strict=True)) != b
                for row, b in zip(matrix, rhs, strict=True)
            ):
                raise ValueError("Exact linear solver failed substitution")
            equations = [
                " + ".join(f"({a})*x{i + 1}" for i, a in enumerate(row)) + f" = {b}"
                for row, b in zip(matrix, rhs, strict=True)
            ]
            return "Find x1 in this uniquely solvable system over the rationals.\n" + "\n".join(
                equations
            ), solution[0]
    raise ValueError("Candidate pool could not generate a nontrivial linear system")


def counting(rng: random.Random, size: int) -> tuple[str, Fraction]:
    alphabet = rng.choice((3, 4))
    total = rng.randint(size - 1, size + 2)
    parity = rng.randrange(2)
    value = sum(
        sum(digits) == total
        and sum(digits[::2]) % 2 == parity
        and all(x != y for x, y in zip(digits[:-1], digits[1:], strict=True))
        for digits in product(range(alphabet), repeat=size)
    )
    prompt = (
        f"How many ordered strings of length {size} over digits 0 through {alphabet - 1} "
        f"have digit sum {total}, no two adjacent digits equal, and an "
        f"{'odd' if parity else 'even'} sum in positions 1, 3, 5, and so on? "
        "Positions are one-based. A leading zero is allowed."
    )
    return prompt, Fraction(value)


def tracing(rng: random.Random, size: int) -> tuple[str, Fraction]:
    initial = rng.randrange(2, 10)
    delta = rng.randrange(2, 6)
    modulus = rng.choice((11, 13, 17))
    step = rng.randrange(2, 6)
    values = [rng.randrange(1, 10) for _ in range(size)]
    # Equivalent condition and parity calculation independently of the displayed program.
    states = [initial]
    terms = []
    for index, entry in enumerate(values):
        before = states[-1]
        terms.append(before if (before + entry + index) % 3 == 0 else -entry)
        states.append((step * before + delta * entry + index) % modulus)
    value = sum(terms) + states[-1]
    code = (
        f"xs = {values}\n"
        f"state, total = {initial}, 0\n"
        "for i, x in enumerate(xs):\n"
        "    if (state + x + i) % 3 == 0:\n"
        "        total += state\n"
        "    else:\n"
        "        total -= x\n"
        f"    state = ({step} * state + {delta} * x + i) % {modulus}\n"
        "print(total + state)"
    )
    return (
        "What single number does this Python 3 program print?\n```python\n" + code + "\n```",
        Fraction(value),
    )


def paired_tracing(rng: random.Random, size: int) -> tuple[str, Fraction]:
    values = [rng.randrange(1, 10) for _ in range(size)]
    a, b = initial = rng.randrange(2, 9), rng.randrange(2, 9)
    modulus = rng.choice((11, 13, 17))
    for i, x in enumerate(values):
        if (a + x + i) % 3 == 0:
            a, b = (b + x + i) % modulus, (2 * a + b) % modulus
        else:
            b = (b + x + a) % modulus
            a = (2 * a + b + i) % modulus
    code = (
        f"xs = {values}\n"
        f"a, b = {initial[0]}, {initial[1]}\n"
        "for i, x in enumerate(xs):\n"
        "    if (a + x + i) % 3 == 0:\n"
        f"        a, b = (b + x + i) % {modulus}, (2 * a + b) % {modulus}\n"
        "    else:\n"
        f"        b = (b + x + a) % {modulus}\n"
        f"        a = (2 * a + b + i) % {modulus}\n"
        "print(100 * a + b)"
    )
    return (
        "What single number does this Python 3 program print?\n```python\n" + code + "\n```",
        Fraction(100 * a + b),
    )


def make_task(tier: str, split: str, index: int) -> Task:
    if (
        tier not in (*TIERS, *ADAPTIVE_TIERS)
        or split
        not in (
            "screen",
            "confirmation",
            "adaptive-screen",
            "adaptive-confirmation",
            "answer-key-smoke",
        )
        or index < 0
    ):
        raise ValueError("Unknown canonical task tier, split, or index")
    key = hashlib.sha256(f"canonical-rlaif-v1:{split}:{tier}:{index}".encode()).hexdigest()
    rng = random.Random(int(key, 16))
    family, length = tier.split("-")
    generator = {
        "linear": linear,
        "count": counting,
        "trace": tracing,
        "pairtrace": paired_tracing,
    }[family]
    prompt, answer = generator(rng, int(length))
    rule = ANSWER_RULE
    if split.startswith("adaptive-") or split == "answer-key-smoke":
        rule = (
            " A brief explanation is optional. End with exactly one <final> block containing "
            "only the exact number, as in <final>7/3</final>. The example only shows the format."
        )
    return Task(key[:20], tier, prompt + rule, str(answer))
