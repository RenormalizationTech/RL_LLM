"""Synthetic grammar, exactness, domain and resource checks for the symbolic scorer."""

import pytest

from cmt_rl import cmphysbench_symbolic
from cmt_rl.cmphysbench_symbolic import (
    MAX_CHARS,
    MAX_DEPTH,
    MAX_DIGITS,
    MAX_TOKENS,
    ExpressionAudit,
    Issue,
    audit_expression,
    score_expression,
)
from cmt_rl.sft_worked_solution import extract_candidate


@pytest.mark.parametrize(
    ("candidate", "reference"),
    [
        ("(x+y)^2", "x^2+2x*y+y^2"),
        (r"\frac{x^2-y^2}{x-y}", "x+y"),
        (r"\tfrac{1}{x^{-2}}", "x^2"),
        (r"\frac{1}{x}+\dfrac{1}{y}", "(x+y)/(x*y)"),
        ("0.1+0.2", ".3"),
        ("0.125(x+1)", "(x+1)/8"),
        ("-x^2", "-(x*x)"),
        ("x--y", "x+y"),
        (r"$2\alpha\cdot m_{eff}$", r"\(m_{eff}\times(\alpha*2)\)"),
        (r"\Delta_{1}+x_a", r"x_{a}+\Delta_1"),
        ("2x/3", "(2*x)/3"),
        ("1/2*x", "x/2"),
        ("1/(2x)", r"\frac{1}{2*x}"),
    ],
)
def test_exact_equivalences(candidate: str, reference: str) -> None:
    grade = score_expression(candidate, reference)
    assert grade.outcome == "correct"
    assert grade.candidate.supported and grade.reference.supported
    assert grade.comparison_issue is None


@pytest.mark.parametrize(
    ("candidate", "reference"),
    [
        ("(x-y)^2", "x^2+2x*y+y^2"),
        ("-x^2", "(-x)^2"),
        ("x^3", "x^2"),
        ("(x+1)/y^2", "(x+1)/y"),
        ("0.30000000001", "0.3"),
        ("x_1", "x_2"),
        (r"\alpha+1", r"\beta+1"),
        ("x+y", "x"),
    ],
)
def test_exact_mutations_are_incorrect(candidate: str, reference: str) -> None:
    result = score_expression(candidate, reference)
    assert result.outcome == "incorrect"
    assert result.candidate.supported and result.reference.supported


@pytest.mark.parametrize(
    ("candidate", "issue"),
    [
        (r"\sin(x)", "unsupported"),
        (r"\sqrt{x^2}", "unsupported"),
        (r"x=\frac{1}{y}", "unsupported"),
        (r"2\,\mathrm{m}", "unsupported"),
        (r"\pi", "unsupported"),
        ("i^2", "ambiguous"),
        ("e+x", "ambiguous"),
        ("1/2x", "ambiguous"),
        ("1/-2(x+1)", "ambiguous"),
        ("f(x)", "ambiguous"),
        ("xy", "unsupported"),
        ("x_12", "unsupported"),
        ("x^12", "unsupported"),
        ("x^{0.5}", "unsupported"),
        ("x^{y}", "unsupported"),
        ("1/(x-x)", "undefined"),
        ("(x-x)^0", "undefined"),
        ("(x-x)^{-1}", "undefined"),
        ("0*(1/0)", "undefined"),
        ("x+", "syntax"),
        (r"\frac{x}{y", "syntax"),
        ("", "syntax"),
        ("__import__('os')", "unsupported"),
    ],
)
def test_out_of_scope_or_undefined_answers_remain_unresolved(candidate: str, issue: Issue) -> None:
    result = score_expression(candidate, "1")
    assert result.outcome == "unresolved"
    assert result.candidate == ExpressionAudit(issue)
    assert result.reference.supported


def test_unsupported_reference_cannot_be_credited_even_if_text_matches() -> None:
    result = score_expression(r"\cos(x)", r"\cos(x)")
    assert result.outcome == "unresolved"
    assert result.reference.issue == result.candidate.issue == "unsupported"
    assert score_expression("1", r"\cos(x)").reference.issue == "unsupported"


def test_domain_exclusions_survive_cancellation_and_are_side_specific() -> None:
    result = score_expression(r"\frac{x^2-1}{x-1}", "x+1")
    assert result.outcome == "correct"
    # Sorted primitive integer polynomial 1 - x must be nonzero.
    assert result.candidate.exclusions == ((((), 1), ((("x", 1),), -1)),)
    assert result.reference.exclusions == ()
    assert result.candidate.exclusions == audit_expression(r"\frac{1}{2-2x}").exclusions


def test_nested_poles_zero_power_and_zero_product_retain_guards() -> None:
    x_nonzero = (((("x", 1),), 1),)
    y_nonzero = (((("y", 1),), 1),)
    result = score_expression(r"\frac{1}{x/y}", r"\frac{y}{x}")
    assert result.outcome == "correct"
    assert result.candidate.exclusions == (x_nonzero, y_nonzero)
    assert result.reference.exclusions == (x_nonzero,)
    assert audit_expression("x^0").exclusions == (x_nonzero,)
    assert audit_expression("0*(1/x)").exclusions == (x_nonzero,)
    assert audit_expression("1/x+2/x").exclusions == (x_nonzero,)


@pytest.mark.parametrize(
    "text",
    [
        " " * MAX_CHARS + "x",
        "x+" * (MAX_TOKENS // 2) + "x",
        "(" * (MAX_DEPTH + 1) + "x" + ")" * (MAX_DEPTH + 1),
        "9" * (MAX_DIGITS + 1),
        "123456789012.1",
        "x^9",
        "(x^8)^4",
        "999999999999^8",
        "(a+b+c+d+f+g)^8",
        "+".join(f"x_{{{n}}}" for n in range(13)),
    ],
)
def test_bounds_fail_closed(text: str) -> None:
    assert audit_expression(text).issue == "bounds"
    result = score_expression(text, text)
    assert result.outcome == "unresolved"
    assert result.reference.issue == "bounds"


def test_comparison_can_exceed_bounds_even_if_both_sides_parse() -> None:
    result = score_expression("(x^8)^3/(y^8)^3", "(-(x^8)^3)/(-(y^8)^3)")
    assert result.outcome == "unresolved"
    assert result.candidate.supported and result.reference.supported
    assert result.comparison_issue == "bounds"


def test_work_budget_limits_parsing_and_cross_multiplication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cmphysbench_symbolic, "MAX_WORK", 1)
    assert audit_expression("x*x").issue == "bounds"
    result = score_expression("x", "y")
    assert result.candidate.supported and result.reference.supported
    assert result.outcome == "unresolved" and result.comparison_issue == "bounds"


def test_grade_consumes_only_an_extracted_single_component() -> None:
    reference = "x^2+2x+1"
    parsed = extract_candidate(
        'Expand the square.\n<final>\n["(x+1)^2"]\n</final>', truncated=False
    )
    assert parsed.status == "parsed" and parsed.candidate is not None
    (candidate,) = parsed.candidate.final_answers
    assert score_expression(candidate, reference).outcome == "correct"
    malformed = extract_candidate('Expand the square.\n<final>\n["(x+1)^2"]', truncated=False)
    assert malformed.status == "malformed" and malformed.candidate is None
