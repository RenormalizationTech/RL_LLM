import json
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest
from pydantic import ValidationError

from cmt_rl.rewards import verifier_reward
from cmt_verifier import CompletionInput, ContractError, verify_series
from cmt_verifier.contracts import (
    OPERATOR_KEYS,
    OperatorPolynomial,
    OperatorRequest,
    OperatorTerm,
    VerificationResult,
    canonical_operator_terms,
)
from cmt_verifier.operator_contracts import OperatorProblem, WeightedWord, validate_operator_problem
from cmt_verifier.operator_oracle import check_operator_polynomial
from cmt_verifier.operators import (
    operator_final,
    operator_grading_request,
    operator_public_prompt,
    operator_reference,
)
from cmt_verifier.p1_contracts import exact

ADVISOR = json.loads(
    (
        Path(__file__).resolve().parents[1] / "results/reviews/boson_reference_fixtures.json"
    ).read_text()
)
NAMES = [fixture["id"] for fixture in ADVISOR["fixtures"]]
MUTATIONS = [
    (fixture["id"], mutation)
    for fixture in ADVISOR["fixtures"]
    for mutation in fixture["mutations"]
]


@pytest.mark.parametrize("name", NAMES)
def test_operator_anchors(
    operator_examples: dict[str, tuple[OperatorProblem, OperatorPolynomial]],
    name: str,
) -> None:
    problem, expected = operator_examples[name]
    reference = operator_reference(problem)
    assert reference.terms == expected
    proof = check_operator_polynomial(problem, expected)
    assert proof.accepted and len(proof.amplitude_checks) == 180
    assert proof.occupations == (4, 5, 6, 7, 8) and proof.cutoffs == (13, 17)
    assert proof.max_polynomial_degree == 4 and proof.headroom_checked and proof.cutoff_stable
    request = operator_grading_request(
        problem, reference, request_id="anchor", group_id="g", sample_id="s"
    )
    result = verify_series(request, CompletionInput(raw=operator_final(expected).encode()))
    assert result.status == "correct" and result.kind == "operator_polynomial"
    assert result.coefficient_checks == (True,) * 30 and verifier_reward(result).score == 1.0


@pytest.mark.parametrize(
    "name,mutation", MUTATIONS, ids=[f"{name}-{mutation['id']}" for name, mutation in MUTATIONS]
)
def test_operator_mutations(
    operator_examples: dict[str, tuple[OperatorProblem, OperatorPolynomial]],
    name: str,
    mutation: dict[str, object],
) -> None:
    problem, _ = operator_examples[name]
    assert isinstance(mutation["candidate_terms"], list)
    terms = canonical_operator_terms(
        tuple(
            OperatorTerm(
                eta_power=term["eta_power"],
                p=term["p"],
                q=term["q"],
                coefficient=exact(Fraction(term["coefficient"])),
            )
            for term in mutation["candidate_terms"]
        )
    )
    assert not check_operator_polynomial(problem, terms).accepted
    request = operator_grading_request(
        problem, operator_reference(problem), request_id="mutation", group_id="g", sample_id="s"
    )
    result = verify_series(request, CompletionInput(raw=operator_final(terms).encode()))
    assert result.status == "incorrect" and verifier_reward(result).score == 0.0


@pytest.mark.parametrize(
    "word", [word for length in range(5) for word in product(("a", "adag"), repeat=length)]
)
def test_every_bounded_single_word(word: tuple[str, ...]) -> None:
    term = WeightedWord.model_validate({"coefficient": exact(Fraction(2, 3)), "word": word})
    problem = OperatorProblem(problem_id="exhaustive", task="normal_order", input_terms=(term,))
    assert check_operator_polynomial(problem, operator_reference(problem).terms).accepted


def test_independent_oracle_has_no_rewrite_dependency(
    operator_examples: dict[str, tuple[OperatorProblem, OperatorPolynomial]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Ladder oracle called rewriting/reference helper")

    monkeypatch.setattr("cmt_verifier.operators._rewrite", forbidden)
    monkeypatch.setattr("cmt_verifier.operators.operator_reference", forbidden)
    for problem, expected in operator_examples.values():
        assert check_operator_polynomial(problem, expected).accepted


def test_wide_private_actions_preserve_legal_coefficient() -> None:
    value = exact(2**255)
    problem = OperatorProblem(
        problem_id="wide",
        task="normal_order",
        input_terms=(WeightedWord(coefficient=value, word=("a", "a", "a", "a")),),
    )
    reference = operator_reference(problem)
    proof = check_operator_polynomial(problem, reference.terms)
    assert proof.accepted and proof.max_action_bits > 256
    expression = "(((2**4)**4)**4)**3*((2**4)**3)**4*(2**3)**4*2**3"
    raw = (
        "<final>"
        + json.dumps(
            {
                "kind": "operator_polynomial",
                "terms": [{"eta_power": 0, "p": 0, "q": 4, "coefficient": expression}],
            }
        )
        + "</final>"
    )
    request = operator_grading_request(
        problem, reference, request_id="wide", group_id="g", sample_id="s"
    )
    assert verify_series(request, CompletionInput(raw=raw.encode())).status == "correct"


def test_zero_map_has_nonvacuous_checks(
    operator_examples: dict[str, tuple[OperatorProblem, OperatorPolynomial]],
) -> None:
    problem, expected = operator_examples["zero_cancellation"]
    assert expected == () and len(OPERATOR_KEYS) == 30
    request = operator_grading_request(
        problem, operator_reference(problem), request_id="zero", group_id="g", sample_id="s"
    )
    result = verify_series(request, CompletionInput(raw=operator_final(()).encode()))
    assert result.status == "correct" and result.coefficient_checks == (True,) * 30
    with pytest.raises(ValidationError):
        VerificationResult.model_validate(result.model_dump() | {"coefficient_checks": ()})
    extra = (OperatorTerm(eta_power=0, p=4, q=0, coefficient=exact(1)),)
    assert not check_operator_polynomial(problem, extra).accepted
    assert (
        verify_series(request, CompletionInput(raw=operator_final(extra).encode())).status
        == "incorrect"
    )


@pytest.mark.parametrize(
    "update",
    [
        {"input_terms": (WeightedWord(coefficient=exact(1), word=()),) * 3},
        {"task": "other"},
        {"commutator": "[a,adag]=0"},
        {"eta": "1/2S"},
        {"unknown": 0},
    ],
)
def test_invalid_trusted_operator_problem(update: dict[str, object]) -> None:
    problem = OperatorProblem(problem_id="bad", task="normal_order")
    with pytest.raises(ContractError):
        validate_operator_problem(problem.model_copy(update=update))


def test_invalid_words_and_polynomial_bounds() -> None:
    for word in (("a",) * 5, ("A",), ("a", False)):
        with pytest.raises(ValidationError):
            WeightedWord.model_validate({"coefficient": exact(1), "word": word})
    with pytest.raises(ValidationError):
        OperatorTerm(eta_power=True, p=0, q=0, coefficient=exact(1))
    with pytest.raises(ValidationError):
        OperatorTerm(eta_power=0, p=3, q=2, coefficient=exact(1))
    term = OperatorTerm(eta_power=0, p=0, q=0, coefficient=exact(1))
    with pytest.raises(ContractError):
        canonical_operator_terms((term, term))
    with pytest.raises(ContractError):
        canonical_operator_terms((term,) * 7)
    with pytest.raises(ContractError):
        check_operator_polynomial(
            OperatorProblem(problem_id="bad", task="normal_order"),
            (OperatorTerm(eta_power=1, p=0, q=0, coefficient=exact(1)),),
        )


def test_operator_public_private_binding(
    operator_examples: dict[str, tuple[OperatorProblem, OperatorPolynomial]],
) -> None:
    problem, _ = operator_examples["hp_plus"]
    reference = operator_reference(problem)
    prompt = operator_public_prompt(problem)
    assert json.loads(prompt.splitlines()[1]) == problem.model_dump(mode="json")
    assert "reference" not in prompt and "asymptotic" in prompt
    assert "not exact finite-spin" in prompt
    changed = problem.model_copy(update={"problem_id": "another"})
    with pytest.raises(ContractError):
        operator_grading_request(changed, reference, request_id="bad", group_id="g", sample_id="s")
    with pytest.raises(ValidationError):
        OperatorRequest(
            request_id="r",
            problem_id="p",
            group_id="g",
            sample_id="s",
            task="normal_order",
            reference=(OperatorTerm(eta_power=1, p=0, q=0, coefficient=exact(1)),),
        )
