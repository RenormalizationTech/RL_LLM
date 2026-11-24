"""Check the rendered P1_CHANNEL schema and score either trace's channel contributions."""

import json
import re
from fractions import Fraction

from cmt_rl.p1_arithmetic_worked_solution import CHANNEL_PREFIX
from cmt_rl.p1_development import _unique_config_object
from cmt_verifier.contracts import Series
from cmt_verifier.p1_contracts import P1Problem
from tools.build_sft_p1_rank import _CHANNEL

FIELDS = ("e0", "em", "re_v", "im_v", "gap", "norm_squared", "contribution", "running_sum")
RATIONAL = re.compile(r"-?[0-9]{1,20}(?:/[0-9]{1,20})?")


def arithmetic_channel(line: str) -> tuple[int, dict[str, Fraction]]:
    value = json.loads(line.removeprefix(CHANNEL_PREFIX), object_pairs_hook=_unique_config_object)
    if not isinstance(value, dict) or value.keys() != {"m", *FIELDS} or type(value["m"]) is not int:
        raise ValueError("Invalid arithmetic channel schema")
    result: dict[str, Fraction] = {}
    for name in FIELDS:
        text = value[name]
        if not isinstance(text, str) or RATIONAL.fullmatch(text) is None:
            raise ValueError("Invalid arithmetic channel rational")
        result[name] = Fraction(text)
        if str(result[name]) != text:
            raise ValueError("Noncanonical arithmetic channel rational")
    return value["m"], result


def expected_channel(problem: P1Problem, m: int) -> dict[str, Fraction]:
    n = problem.target
    first, neighbor = (problem.h0_diagonal[i].as_fraction() for i in (n, m))
    v = problem.v[m][n]
    real, imaginary = v.real.as_fraction(), -v.imag.as_fraction()
    gap = first - neighbor
    norm = real * real + imaginary * imaginary
    return dict(
        e0=first,
        em=neighbor,
        re_v=real,
        im_v=imaginary,
        gap=gap,
        norm_squared=norm,
        contribution=norm / gap,
    )


def audit_p1_arithmetic_trace(problem: P1Problem, worked: str, final: Series) -> None:
    seen = [
        arithmetic_channel(line) for line in worked.splitlines() if line.startswith(CHANNEL_PREFIX)
    ]
    if [m for m, _ in seen] != [m for m in range(problem.dimension) if m != problem.target]:
        raise ValueError("Arithmetic trace lacks ordered source channels")
    total = Fraction(0)
    for m, parsed in seen:
        expected = expected_channel(problem, m)
        total += expected["contribution"]
        if parsed != {**expected, "running_sum": total}:
            raise ValueError("Arithmetic trace does not match exact source recomputation")
    if total != final[2].as_fraction():
        raise ValueError("Arithmetic running sum and certified final differ")


def score_channels(problem: P1Problem, worked: str, style: str) -> dict[str, int]:
    expected = {
        m: expected_channel(problem, m) for m in range(problem.dimension) if m != problem.target
    }
    recognized: dict[int, dict[str, Fraction]] = {}
    repeated = set()
    for line in worked.splitlines():
        try:
            if style == "arithmetic" and line.startswith(CHANNEL_PREFIX):
                m, parsed = arithmetic_channel(line)
            elif style == "control" and (match := _CHANNEL.fullmatch(line.strip())) is not None:
                m = int(match[1])
                if (int(match[6]), int(match[7])) != (problem.target, m):
                    continue
                fields = (*match.group(3, 4), *match.group(8, 9), *match.group(5, 10, 13))
                parsed = dict(zip(FIELDS[:-1], map(Fraction, fields), strict=True))
            else:
                continue
        except (ValueError, ZeroDivisionError, RecursionError):
            continue
        if m in expected:
            if m in recognized:
                repeated.add(m)
            recognized[m] = parsed
    for m in repeated:
        del recognized[m]
    return {
        "expected": len(expected),
        "recognized": len(recognized),
        **{
            name: sum(values[name] == expected[m][name] for m, values in recognized.items())
            for name in FIELDS[:-1]
        },
    }
