"""Exact normal-order training targets with independent ladder certification."""

from collections import Counter
from fractions import Fraction

from cmt_rl.sft_worked_solution import TrainingExample
from cmt_verifier.contracts import ContractError, OperatorTerm
from cmt_verifier.operator_contracts import OperatorProblem, validate_operator_problem
from cmt_verifier.operator_oracle import check_operator_polynomial
from cmt_verifier.operators import operator_final, operator_public_prompt
from cmt_verifier.p1_contracts import exact

Monomial = tuple[int, int]


def _format(values: dict[Monomial, Fraction] | Counter[Monomial]) -> str:
    return (
        " + ".join(f"({value})*adag^{p}*a^{q}" for (p, q), value in sorted(values.items()) if value)
        or "0"
    )


def render_normal_order_training_example(problem: OperatorProblem) -> TrainingExample:
    """Append operators in their given order and verify the resulting exact polynomial."""
    problem = validate_operator_problem(problem)
    if problem.task != "normal_order":
        raise ContractError("Worked renderer covers normal ordering only")
    lines = [
        "Use a*adag = adag*a + 1. Appending a to adag^p*a^q increases q by one.",
        "Appending adag uses a^q*adag = adag*a^q + q*a^(q-1), with the second term zero for q=0.",
        "Keep the written operator order. In the expansions below, adag^0*a^0 means identity.",
    ]
    combined: dict[Monomial, Fraction] = {}
    for index, source in enumerate(problem.input_terms, start=1):
        values: Counter[Monomial] = Counter({(0, 0): 1})
        prefix: list[str] = []
        for symbol in source.word:
            moved: Counter[Monomial] = Counter()
            for (p, q), value in values.items():
                if symbol == "a":
                    moved[p, q + 1] += value
                else:
                    moved[p + 1, q] += value
                    if q:
                        moved[p, q - 1] += q * value
            values = moved
            prefix.append(symbol)
            lines.append(f"Input term {index}, prefix {'*'.join(prefix)} = {_format(values)}.")
        coefficient = source.coefficient.as_fraction()
        weighted = {key: coefficient * value for key, value in values.items()}
        lines.append(f"Apply input coefficient {coefficient} to term {index}: {_format(weighted)}.")
        for key, value in weighted.items():
            combined[key] = combined.get(key, Fraction(0)) + value
    terms = tuple(
        OperatorTerm(eta_power=0, p=p, q=q, coefficient=exact(value))
        for (p, q), value in sorted(combined.items())
        if value
    )
    if not check_operator_polynomial(problem, terms).accepted:
        raise ContractError("Normal-order worked solution failed exact ladder certification")
    lines.extend((f"Combine like monomials: {_format(combined)}.", "", operator_final(terms)))
    return TrainingExample(operator_public_prompt(problem), "\n".join(lines))
