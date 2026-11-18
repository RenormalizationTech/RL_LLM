import ast
import json
from fractions import Fraction
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from cmt_verifier.rational import CandidateInvalid, parse_completion, parse_scalar

ADVISOR = json.loads(
    (Path(__file__).resolve().parents[1] / "results/reviews/t2_adversarial_cases.json").read_text()
)


@pytest.mark.parametrize("case", ADVISOR["rational_positive"])
def test_advisor_positive(case: dict[str, str]) -> None:
    assert parse_scalar(case["expression"]) == Fraction(case["expected"])


@pytest.mark.parametrize("expression", ADVISOR["rational_invalid"])
def test_advisor_invalid(expression: str) -> None:
    with pytest.raises(CandidateInvalid):
        parse_scalar(expression)


@given(
    left=st.integers(-1000, 1000),
    right=st.integers(1, 1000),
    denominator=st.integers(1, 1000),
    op=st.sampled_from(["+", "-", "*", "/"]),
)
def test_exact_arithmetic(left: int, right: int, denominator: int, op: str) -> None:
    first, second = Fraction(left, denominator), Fraction(right)
    expected = {"+": first + second, "-": first - second, "*": first * second, "/": first / second}[
        op
    ]
    assert parse_scalar(f"({left}/{denominator}){op}{right}") == expected


@given(raw=st.binary(max_size=200))
def test_arbitrary_bytes_never_become_internal_error(raw: bytes) -> None:
    try:
        parse_completion(raw, False)
    except CandidateInvalid:
        pass


def test_literal_and_scalar_byte_boundaries() -> None:
    assert parse_scalar("999999999999") == 999999999999
    assert parse_scalar(" " * 255 + "0") == 0
    for expression in ("1000000000000", " " * 256 + "0"):
        with pytest.raises(CandidateInvalid, match="bounds"):
            parse_scalar(expression)


def _balanced_sum(count: int) -> str:
    if count == 1:
        return "1"
    return f"({_balanced_sum(count // 2)}+{_balanced_sum(count - count // 2)})"


def test_ast_node_boundaries() -> None:
    at_limit = "-" + _balanced_sum(21)
    over_limit = _balanced_sum(22)
    assert len(list(ast.walk(ast.parse(at_limit, mode="eval")))) == 64
    assert len(list(ast.walk(ast.parse(over_limit, mode="eval")))) == 65
    assert parse_scalar(at_limit) == -21
    with pytest.raises(CandidateInvalid, match="bounds"):
        parse_scalar(over_limit)


def test_ast_depth_boundaries() -> None:
    assert parse_scalar("-" * 10 + "1") == 1  # Root depth 1, constant depth 12.
    with pytest.raises(CandidateInvalid, match="bounds"):
        parse_scalar("-" * 11 + "1")


def test_intermediate_bit_boundaries() -> None:
    power_255 = "(((2**4)**4)**4)**3*((2**4)**3)**4*(2**3)**4*2**3"
    assert parse_scalar(power_255) == Fraction(2**255)
    assert parse_scalar(f"1/({power_255})") == Fraction(1, 2**255)
    for expression in (f"({power_255})*2", f"(({power_255})*2)*0", f"1/(({power_255})*2)"):
        with pytest.raises(CandidateInvalid, match="bounds"):
            parse_scalar(expression)


@pytest.mark.parametrize("expression", ["2**--2", "2**(2/1)", "2**(3-1)", "2**2.0"])
def test_exponents_are_literal_only(expression: str) -> None:
    with pytest.raises(CandidateInvalid):
        parse_scalar(expression)
