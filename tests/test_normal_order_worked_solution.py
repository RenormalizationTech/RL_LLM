import pytest

from cmt_rl.normal_order_worked_solution import render_normal_order_training_example
from cmt_verifier.contracts import ContractError
from cmt_verifier.operator_contracts import OperatorProblem, WeightedWord
from cmt_verifier.operators import operator_final, operator_public_prompt, operator_reference
from cmt_verifier.p1_contracts import exact
from tools.audit_sft_physics_steps import audit_normal_order_steps


def test_trace_preserves_order_and_recovers_the_contraction() -> None:
    problem = OperatorProblem(
        problem_id="normal-commutator",
        task="normal_order",
        input_terms=(
            WeightedWord(word=("a", "adag"), coefficient=exact(1)),
            WeightedWord(word=("adag", "a"), coefficient=exact(-1)),
        ),
    )
    result = render_normal_order_training_example(problem)
    assert result.prompt == operator_public_prompt(problem)
    assert "prefix a*adag = (1)*adag^0*a^0 + (1)*adag^1*a^1." in result.worked_answer
    assert "prefix adag*a = (1)*adag^1*a^1." in result.worked_answer
    assert "Combine like monomials: (1)*adag^0*a^0." in result.worked_answer
    assert result.worked_answer.splitlines()[-1] == operator_final(
        operator_reference(problem).terms
    )
    audit_normal_order_steps(problem, result.worked_answer)
    with pytest.raises(ValueError, match="prefix checks"):
        audit_normal_order_steps(
            problem, result.worked_answer.replace("prefix a*adag", "prefix adag*a", 1)
        )


def test_zero_polynomial_and_hp_exclusion() -> None:
    zero = OperatorProblem(problem_id="normal-zero", task="normal_order", input_terms=())
    result = render_normal_order_training_example(zero)
    assert "Combine like monomials: 0." in result.worked_answer
    assert result.worked_answer.endswith(operator_final(()))
    hp = OperatorProblem(problem_id="hp-only", task="hp_plus", input_terms=())
    with pytest.raises(ContractError, match="normal ordering only"):
        render_normal_order_training_example(hp)
