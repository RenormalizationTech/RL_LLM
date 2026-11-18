from fractions import Fraction

import pytest
from pydantic import ValidationError

from cmt_rl.rewards import RewardResult, verifier_reward
from cmt_verifier import (
    CompletionInput,
    ContractError,
    Rational,
    SeriesRequest,
    VerificationResult,
    WorkerLimits,
    validate_request,
    verify_series,
)
from cmt_verifier.contracts import Reason, Status, make_result


@pytest.mark.parametrize(
    "pair",
    [
        {"numerator": True},
        {"numerator": 1.0},
        {"numerator": "1"},
        {"numerator": 1, "denominator": False},
        {"numerator": 1, "denominator": 0},
        {"numerator": 1, "denominator": -1},
        {"numerator": 2, "denominator": 4},
        {"numerator": 0, "denominator": 2},
        {"numerator": 2**256},
        {"numerator": 1, "denominator": 2**256},
        {"numerator": 1, "extra": 0},
    ],
)
def test_invalid_trusted_rational(pair: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Rational.model_validate(pair)


def test_rational_exact_boundary() -> None:
    value = Rational(numerator=-(2**255), denominator=1)
    assert value.as_fraction() == Fraction(-(2**255))
    assert Rational(numerator=1, denominator=2**255).as_fraction() == Fraction(1, 2**255)


@pytest.mark.parametrize(
    "update",
    [
        {"order": True},
        {"order": 2.0},
        {"order": 3},
        {"schema_version": True},
        {"grammar_version": "other"},
        {"reference": []},
        {"reference": [0, 0, 0]},
        {"reference": (Rational(numerator=0),)},
        {"request_id": ""},
        {"target": 0},
    ],
)
def test_trusted_request_errors_raise(
    series_request: SeriesRequest,
    good_completion: CompletionInput,
    update: dict[str, object],
) -> None:
    data = series_request.model_dump()
    data.update(update)
    with pytest.raises(ContractError):
        validate_request(data)
    forged = series_request.model_copy(update=update)
    with pytest.raises(ContractError):
        verify_series(forged, good_completion)


def test_trusted_envelope_and_limits_errors(
    series_request: SeriesRequest,
    good_completion: CompletionInput,
) -> None:
    with pytest.raises(ContractError):
        verify_series(series_request, good_completion.model_copy(update={"truncated": "true"}))
    with pytest.raises(ContractError):
        verify_series(
            series_request,
            good_completion,
            limits=WorkerLimits.model_construct(
                wall_seconds=float("nan"),
                cpu_seconds=2,
                memory_bytes=512 * 1024**2,
            ),
        )


def test_request_json_round_trip(series_request: SeriesRequest) -> None:
    restored = SeriesRequest.model_validate_json(series_request.model_dump_json())
    assert restored == series_request
    assert restored.digest() == series_request.digest()


@pytest.mark.parametrize(
    "status,reason,state,score",
    [
        ("invalid", "json", "ready", 0.0),
        ("unknown", "unknown", "unavailable", None),
        ("timeout", "timeout", "unavailable", None),
        ("error", "worker_died", "unavailable", None),
    ],
)
def test_reward_status_mapping(
    series_request: SeriesRequest,
    status: Status,
    reason: Reason,
    state: str,
    score: float | None,
) -> None:
    result = make_result(series_request, status, reason)
    reward = verifier_reward(result)
    assert reward.state == state and reward.score == score
    assert VerificationResult.model_validate_json(result.model_dump_json()) == result


def test_no_fabricated_reward(series_request: SeriesRequest) -> None:
    result = make_result(series_request, "timeout", "timeout")
    with pytest.raises(ValidationError):
        RewardResult(verification=result, state="ready", score=0.0)
    with pytest.raises(ValidationError):
        make_result(series_request, "correct", "verified")
