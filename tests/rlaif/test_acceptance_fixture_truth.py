"""Excluded/manual examples only; these factories never establish acceptance feasibility."""

import pytest
from pydantic import ValidationError

from cmt_rl.acceptance_fixture_contracts import (
    AcceptanceReferenceInput,
    Reference,
    verify_source_pins,
)
from cmt_rl.acceptance_fixture_truth import check_acceptance_reference, reference_final
from cmt_rl.dataset_keys import digest as physical_digest
from cmt_rl.dataset_keys import leakage_group_id
from cmt_verifier.contracts import MatrixSeries, OperatorPolynomial, Series
from cmt_verifier.operator_contracts import OperatorProblem, OperatorReference
from cmt_verifier.operators import operator_final
from cmt_verifier.p1_contracts import P1Problem, P1Reference, exact
from cmt_verifier.perturbation import series_final
from cmt_verifier.schrieffer_wolff import matrix_series_final
from cmt_verifier.sw_contracts import SWProblem, SWReference


def software_input(
    problem: P1Problem | SWProblem | OperatorProblem, reference: Reference
) -> AcceptanceReferenceInput:
    """Reidentify a known software example; all metadata remains test-only."""
    pid = physical_digest(problem.model_dump(mode="json", exclude={"problem_id"}))
    problem = problem.model_copy(update={"problem_id": pid})
    reference = reference.model_copy(update={"problem_digest": problem.digest()})
    return AcceptanceReferenceInput(
        input_evidence="software_test",
        content_sha256="1" * 64,
        plan_sha256="2" * 64,
        example_id=pid,
        leakage_group_id=leakage_group_id(problem),
        problem=problem,
        reference=reference,
    )


@pytest.fixture
def known_p1(p1_examples: dict[str, tuple[P1Problem, Series]]) -> AcceptanceReferenceInput:
    p, coefficients = p1_examples["nonzero_cubic"]
    return software_input(p, P1Reference(problem_digest=p.digest(), coefficients=coefficients))


def test_all_excluded_p1_references(p1_examples: dict[str, tuple[P1Problem, Series]]) -> None:
    for p, coefficients in p1_examples.values():
        value = software_input(p, P1Reference(problem_digest=p.digest(), coefficients=coefficients))
        assert reference_final(value).startswith(b'{"kind":')
        result = check_acceptance_reference(value)
        assert result.state == "certified", (p.problem_id, result)
        assert reference_final(value) == series_final(coefficients)[7:-8].encode()
        assert result.method == "characteristic-polynomial-v1" and result.checks == (True,) * 5
        assert result.input_sha256 == value.sha256


def test_all_excluded_sw_references(sw_examples: dict[str, tuple[SWProblem, MatrixSeries]]) -> None:
    for p, coefficients in sw_examples.values():
        value = software_input(p, SWReference(problem_digest=p.digest(), coefficients=coefficients))
        assert reference_final(value).startswith(b'{"kind":')
        result = check_acceptance_reference(value)
        assert result.state == "certified", (p.problem_id, result)
        assert reference_final(value) == matrix_series_final(coefficients)[7:-8].encode()
        assert result.method == "linear-solve-bch-v1" and result.checks == (True,) * 17


def test_all_excluded_normal_references(
    operator_examples: dict[str, tuple[OperatorProblem, OperatorPolynomial]],
) -> None:
    for p, terms in operator_examples.values():
        if p.task != "normal_order":
            continue
        value = software_input(p, OperatorReference(problem_digest=p.digest(), terms=terms))
        assert reference_final(value).startswith(b'{"kind":')
        result = check_acceptance_reference(value)
        assert result.state == "certified", (p.problem_id, result)
        # Retain 180 amplitudes AND both cutoff/headroom predicates, unlike an aggregate flag.
        assert reference_final(value) == operator_final(terms)[7:-8].encode()
        assert result.method == "unnormalized-ladder-degree4-v1"
        assert result.checks == (True,) * 182


def test_wrong_typed_reference_is_rejected_without_zero(known_p1: AcceptanceReferenceInput) -> None:
    assert isinstance(known_p1.reference, P1Reference)
    r = known_p1.reference
    wrong = r.model_copy(update={"coefficients": (*r.coefficients[:2], exact(9))})
    result = check_acceptance_reference(known_p1.model_copy(update={"reference": wrong}))
    assert result.state == "rejected" and not all(result.checks)
    assert not hasattr(result, "score") and not hasattr(result, "score_ticks")


@pytest.mark.parametrize(
    "change",
    [
        {"role": "judge_rubric_tuning"},
        {"partition": "train"},
        {"example_id": "0" * 64},
        {"leakage_group_id": "0" * 64},
    ],
)
def test_wrong_role_or_ids_rejected_before_child(
    known_p1: AcceptanceReferenceInput, monkeypatch: pytest.MonkeyPatch, change: dict[str, str]
) -> None:
    def forbidden(raw: bytes) -> bytes:
        raise AssertionError("Child must not run")

    monkeypatch.setattr("cmt_rl.acceptance_fixture_truth._exchange", forbidden)
    with pytest.raises(ValidationError):
        check_acceptance_reference(known_p1.model_copy(update=change))


def test_reference_digest_checked_before_child(known_p1: AcceptanceReferenceInput) -> None:
    ref = known_p1.reference.model_copy(update={"problem_digest": "0" * 64})
    with pytest.raises(ValidationError, match="digest mismatch"):
        check_acceptance_reference(known_p1.model_copy(update={"reference": ref}))


def test_hp_excluded(
    operator_examples: dict[str, tuple[OperatorProblem, OperatorPolynomial]],
) -> None:
    p, terms = operator_examples["hp_plus"]
    with pytest.raises(ValidationError, match="HP is excluded"):
        software_input(p, OperatorReference(problem_digest=p.digest(), terms=terms))


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (TimeoutError, "timeout"),
        (ChildProcessError, "worker_error"),
        (ValueError, "bad_ipc"),
    ],
)
def test_child_failures_unavailable_and_next_valid(
    known_p1: AcceptanceReferenceInput,
    monkeypatch: pytest.MonkeyPatch,
    failure: type[Exception],
    reason: str,
) -> None:
    with monkeypatch.context() as patch:

        def broken(raw: bytes) -> bytes:
            raise failure

        patch.setattr("cmt_rl.acceptance_fixture_truth._exchange", broken)
        result = check_acceptance_reference(known_p1)
        assert result.state == "unavailable" and result.reason == reason
        assert result.checks == () and result.oracle_result_sha256 is None
    assert check_acceptance_reference(known_p1).state == "certified"


def test_foreign_child_result_rejected(
    known_p1: AcceptanceReferenceInput, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = check_acceptance_reference(known_p1).model_copy(update={"input_sha256": "0" * 64})
    monkeypatch.setattr(
        "cmt_rl.acceptance_fixture_truth._exchange", lambda raw: result.model_dump_json().encode()
    )
    assert check_acceptance_reference(known_p1).reason == "bad_ipc"


def test_unencodable_reference_unavailable_before_oracle(
    known_p1: AcceptanceReferenceInput, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(known_p1.reference, P1Reference)
    coefficients = (exact(10**12), *known_p1.reference.coefficients[1:])
    ref = known_p1.reference.model_copy(update={"coefficients": coefficients})

    def forbidden(raw: bytes) -> bytes:
        raise AssertionError("Unencodable proposed final cannot reach oracle")

    monkeypatch.setattr("cmt_rl.acceptance_fixture_truth._exchange", forbidden)
    result = check_acceptance_reference(known_p1.model_copy(update={"reference": ref}))
    assert result.state == "unavailable" and result.reason == "bounds"


def test_dependency_pins_detect_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    from cmt_rl import acceptance_fixture_contracts as contracts

    verify_source_pins()
    pins = dict(contracts.REUSED_SOURCE_SHA256)
    assert "cmt_verifier/operators.py" in pins and "cmt_verifier/perturbation.py" in pins
    pins["cmt_verifier/p1_oracle.py"] = "0" * 64
    monkeypatch.setattr(contracts, "REUSED_SOURCE_SHA256", pins)
    with pytest.raises(ValueError, match="dependency source mismatch"):
        verify_source_pins()


def test_all_sw_predicates_are_obligations(
    sw_examples: dict[str, tuple[SWProblem, MatrixSeries]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # In-process child math test: individually negate each non-cell predicate.
    from cmt_rl.acceptance_fixture_truth import _evaluate
    from cmt_verifier import sw_oracle

    p, coefficients = sw_examples["degenerate_retained_general_vd"]
    value = software_input(p, SWReference(problem_digest=p.digest(), coefficients=coefficients))
    original = sw_oracle.check_sw_series(p, coefficients)
    fields = (
        "first_order_offblock_zero",
        "second_order_offblock_zero",
        "generators_skew_and_offblock",
        "coefficients_symmetric",
        "s1_only_projection_matches",
    )
    for field in fields:
        changed = original.model_copy(update={field: False})
        with monkeypatch.context() as patch:
            patch.setattr(sw_oracle, "check_sw_series", lambda *args, result=changed: result)
            result = _evaluate(value)
            assert result.state == "rejected" and result.checks.count(False) == 1
