"""Reference rewriting under a adag = adag a + 1, bounded to words of length four."""

import json
from collections import defaultdict
from fractions import Fraction

from pydantic import ValidationError

from cmt_verifier.contracts import (
    ContractError,
    OperatorPolynomial,
    OperatorRequest,
    OperatorTerm,
    canonical_operator_terms,
)
from cmt_verifier.operator_contracts import (
    OperatorProblem,
    OperatorReference,
    validate_operator_problem,
)
from cmt_verifier.p1_contracts import exact
from cmt_verifier.perturbation import ReferenceEncodingError
from cmt_verifier.rational import LITERAL_DIGITS


def _rewrite(word: tuple[str, ...], budget: list[int]) -> dict[tuple[int, int], int]:
    budget[0] -= 1
    if budget[0] < 0:
        raise ContractError("Bounded rewrite budget exceeded")
    for i in range(len(word) - 1):
        if word[i : i + 2] == ("a", "adag"):
            swapped = word[:i] + ("adag", "a") + word[i + 2 :]
            contracted = word[:i] + word[i + 2 :]
            result: dict[tuple[int, int], int] = defaultdict(int)
            for branch in (_rewrite(swapped, budget), _rewrite(contracted, budget)):
                for key, coefficient in branch.items():
                    result[key] += coefficient
            return dict(result)
    return {(word.count("adag"), word.count("a")): 1}


def operator_reference(problem: OperatorProblem) -> OperatorReference:
    problem = validate_operator_problem(problem)
    if problem.task == "normal_order":
        words = [(0, term.word, term.coefficient.as_fraction()) for term in problem.input_terms]
    elif problem.task == "hp_plus":
        words = [(0, ("a",), Fraction(1)), (1, ("adag", "a", "a"), Fraction(-1, 4))]
    else:
        words = [(0, ("adag",), Fraction(1)), (1, ("adag", "adag", "a"), Fraction(-1, 4))]
    values: dict[tuple[int, int, int], Fraction] = defaultdict(Fraction)
    for eta, word, coefficient in words:
        for (p, q), factor in _rewrite(word, [128]).items():
            values[(eta, p, q)] += coefficient * factor
    try:
        terms = tuple(
            OperatorTerm(eta_power=eta, p=p, q=q, coefficient=exact(coefficient))
            for (eta, p, q), coefficient in sorted(values.items())
            if coefficient
        )
        return OperatorReference(
            problem_digest=problem.digest(), terms=canonical_operator_terms(terms)
        )
    except ValidationError as exc:
        raise ContractError("Operator reference exceeds the rational coefficient bound") from exc


def operator_final(terms: OperatorPolynomial) -> str:
    terms = canonical_operator_terms(terms)
    payload = []
    for term in terms:
        value = term.coefficient
        if max(len(str(abs(value.numerator))), len(str(value.denominator))) > LITERAL_DIGITS:
            raise ReferenceEncodingError("Operator reference exceeds literal spelling limits")
        coefficient = (
            str(value.numerator)
            if value.denominator == 1
            else f"{value.numerator}/{value.denominator}"
        )
        payload.append(
            {"eta_power": term.eta_power, "p": term.p, "q": term.q, "coefficient": coefficient}
        )
    return (
        "<final>"
        + json.dumps({"kind": "operator_polynomial", "terms": payload}, separators=(",", ":"))
        + "</final>"
    )


def operator_grading_request(
    problem: OperatorProblem,
    reference: OperatorReference,
    *,
    request_id: str,
    group_id: str,
    sample_id: str,
) -> OperatorRequest:
    problem = validate_operator_problem(problem)
    try:
        reference = OperatorReference.model_validate(reference)
        if reference.problem_digest != problem.digest():
            raise ContractError("Operator reference belongs to another problem")
        return OperatorRequest(
            request_id=request_id,
            problem_id=problem.problem_id,
            group_id=group_id,
            sample_id=sample_id,
            task=problem.task,
            reference=reference.terms,
        )
    except ValidationError as exc:
        raise ContractError("Invalid trusted operator grading reference/identity") from exc


def operator_public_prompt(problem: OperatorProblem) -> str:
    problem = validate_operator_problem(problem)
    if problem.task == "normal_order":
        task = (
            "Normal-order the given sum of at most two weighted words, preserving written "
            "operator order under [a,adag]=1. Empty word means identity; empty sum is zero."
        )
    else:
        definition = (
            "Aplus=sqrt(1-eta*N/2)*a"
            if problem.task == "hp_plus"
            else "Aminus=adag*sqrt(1-eta*N/2)"
        )
        task = (
            f"Expand {definition}, N=adag*a, eta=1/S, through eta order one. "
            "Aplus=Sp/sqrt(2S), Aminus=Sm/sqrt(2S). Use fixed occupation n=O(1), "
            "n/(2S)<<1. These are asymptotic coefficients, not exact finite-spin identities."
        )
    return (
        task
        + "\n"
        + json.dumps(problem.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        + (
            '\nReturn one <final> JSON block with kind "operator_polynomial" and terms containing '
            "eta_power,p,q as strict nonnegative integers and coefficient as a rational string. "
            "The basis is eta**eta_power*(adag)**p*a**q. At most six terms; p+q<=4; "
            "normal-order task eta_power=0 only, HP eta_power=0 or 1. No duplicate monomial keys; "
            "term order is arbitrary, missing terms mean zero, [] is zero. "
            "Use integer literals, parentheses, unary signs, + - * /, literal signed powers -4..4; "
            "no names/decimals/calls/0**0. Each scalar: 256 bytes, 64 AST nodes/depth 12, "
            "12-digit literals, 256-bit reduced rational at every node. Final JSON<=4096 bytes; "
            "completion<=32768 UTF-8 bytes. Optional explanation outside final is not graded."
        )
    )
