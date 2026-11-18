"""Scripted independent mock transport only; no endpoint or inference activity."""

from unittest.mock import patch

import pytest
from pydantic import ValidationError

from cmt_rl.judge_contracts import JudgeContractError, TransportOutcome, sha256
from cmt_rl.judge_request import PreparedJudgeRequest, prepare_judge_request
from cmt_rl.judge_scores import ScoreUnavailable
from cmt_rl.judge_transport import MockReply, ScriptedMockTransport, score_transport_outcome
from tests.g1_helpers import context, original, snapshot, spec, tasks


@pytest.fixture(scope="module")
def prepared() -> PreparedJudgeRequest:
    value = original(tasks()[0])
    return prepare_judge_request(value, snapshot(value), spec())


@pytest.mark.parametrize(
    ("body", "ticks"),
    [
        (b'{"score":0}', 0),
        (b'{"score":0.25}', 1),
        (b'{"score":5e-1}', 2),
        (b'{"score":0.7500}', 3),
        (b'{"score":1}', 4),
    ],
)
def test_scripted_anchors_and_exact_call_bytes(
    prepared: PreparedJudgeRequest, body: bytes, ticks: int
) -> None:
    mock = ScriptedMockTransport((MockReply(raw_response=body),))
    attempt = context(prepared.fingerprint)
    with patch("socket.socket", side_effect=AssertionError("network forbidden")):
        result = mock.send(prepared, attempt)
        score = score_transport_outcome(prepared, attempt, result)
    assert score.score_ticks == ticks and score.trainer_float() == ticks / 4
    assert len(mock.calls) == 1 and mock.calls[0].wire_bytes == prepared.wire_bytes
    assert mock.calls[0].attempt == attempt
    assert result.usage["output_tokens"] is None
    assert TransportOutcome.from_json(result.model_dump_json()) == result
    assert mock.capabilities.reliable_idempotency is False


@pytest.mark.parametrize(
    "reply",
    [
        MockReply(raw_response=b'{"score":0.750000000000000000001}'),
        MockReply(raw_response=b'{"score":true}'),
        MockReply(raw_response=b"not JSON"),
        MockReply(raw_response=b"\xff"),
        MockReply(refused=True),
        MockReply(truncated=True),
        MockReply(capture_complete=False),
        MockReply(finish_reason="length"),
        MockReply(model_digest_override="0" * 64),
        MockReply(runtime_digest_override="0" * 64),
        MockReply(attest_identity=False),
        MockReply(state="unavailable", reason="timeout", raw_response=b"", execution="uncertain"),
    ],
)
def test_every_failure_remains_unavailable_not_zero(
    prepared: PreparedJudgeRequest, reply: MockReply
) -> None:
    mock = ScriptedMockTransport((reply,))
    attempt = context(prepared.fingerprint)
    result = mock.send(prepared, attempt)
    score = score_transport_outcome(prepared, attempt, result)
    assert score.state == "unavailable" and score.score_ticks is None
    with pytest.raises(ScoreUnavailable):
        score.trainer_float()
    assert len(mock.calls) == 1


def test_request_or_context_tamper_rejected_before_mock_call(
    prepared: PreparedJudgeRequest,
) -> None:
    mock = ScriptedMockTransport((MockReply(),))
    attempt = context(prepared.fingerprint)
    with pytest.raises(JudgeContractError):
        mock.send(prepared.model_copy(update={"wire_bytes": b"{}"}), attempt)
    with pytest.raises(JudgeContractError):
        mock.send(prepared, attempt.model_copy(update={"request_fingerprint": "0" * 64}))
    assert mock.calls == ()
    assert mock.send(prepared, attempt).state == "response"


def test_mutable_mock_script_inputs_are_snapshotted(prepared: PreparedJudgeRequest) -> None:
    reply = MockReply(raw_response=b'{"score":0.25}')
    replies = [reply]
    mock = ScriptedMockTransport(tuple(replies))
    replies.clear()
    reply.__dict__["raw_response"] = b'{"score":1}'
    attempt = context(prepared.fingerprint)
    result = mock.send(prepared, attempt)
    assert score_transport_outcome(prepared, attempt, result).score_ticks == 1
    call = mock.calls[0]
    call.__dict__["wire_bytes"] = b"tampered exposed view"
    assert mock.calls[0].wire_bytes == prepared.wire_bytes


@pytest.mark.parametrize(
    "update",
    [
        {"raw_response": b'{"score":0}'},
        {"raw_response_sha256": "0" * 64},
        {"score_content": b'{"score":0}'},
        {"score_content_sha256": "0" * 64},
    ],
)
def test_response_proof_tamper_is_not_consumed(
    prepared: PreparedJudgeRequest, update: dict[str, object]
) -> None:
    mock = ScriptedMockTransport((MockReply(),))
    attempt = context(prepared.fingerprint)
    result = mock.send(prepared, attempt).model_copy(update=update)
    with pytest.raises(JudgeContractError):
        score_transport_outcome(prepared, attempt, result)


def test_foreign_outcome_attempt_and_mock_namespace_separation(
    prepared: PreparedJudgeRequest,
) -> None:
    attempt = context(prepared.fingerprint)
    mock = ScriptedMockTransport((MockReply(),))
    result = mock.send(prepared, attempt)
    foreign = result.model_copy(
        update={"attempt": attempt.model_copy(update={"attempt_id": "foreign"})}
    )
    with pytest.raises(JudgeContractError):
        score_transport_outcome(prepared, attempt, foreign)
    local_spec = prepared.spec.model_copy(
        update={
            "transport_kind": "ollama_local",
            "endpoint": "http://127.0.0.1:11435/api/chat",
            "model_digest": sha256(b"synthetic-local-pin"),
        }
    )
    local = prepare_judge_request(
        prepared.original_snapshot.original(), prepared.original_snapshot, local_spec
    )
    assert local.fingerprint != prepared.fingerprint
    with pytest.raises(JudgeContractError):
        mock.send(local, context(local.fingerprint))
    assert len(mock.calls) == 1


def test_mock_failure_then_next_scripted_response_does_not_fallback(
    prepared: PreparedJudgeRequest,
) -> None:
    mock = ScriptedMockTransport(
        (
            MockReply(
                state="unavailable", reason="connection", execution="not_executed", raw_response=b""
            ),
            MockReply(raw_response=b'{"score":0.75}'),
        )
    )
    a = context(prepared.fingerprint, token="first")
    first = score_transport_outcome(prepared, a, mock.send(prepared, a))
    assert first.score_ticks is None and first.state == "unavailable"
    b = context(prepared.fingerprint, token="second")
    second = score_transport_outcome(prepared, b, mock.send(prepared, b))
    assert second.score_ticks == 3 and len(mock.calls) == 2
    with pytest.raises(JudgeContractError):
        mock.send(prepared, context(prepared.fingerprint, token="third"))
    assert len(mock.calls) == 2


def test_attempt_metadata_and_idempotency_are_not_fabricated(
    prepared: PreparedJudgeRequest,
) -> None:
    from cmt_rl.judge_transport import TransportCapabilities

    for update in (
        {"fence_epoch": True},
        {"lease_expires_unix_ns": 99},
        {"mode": "calibration"},
        {"schema_version": 1.0},
    ):
        mock = ScriptedMockTransport((MockReply(),))
        with pytest.raises(JudgeContractError):
            mock.send(prepared, context(prepared.fingerprint).model_copy(update=update))
        assert mock.calls == ()
    with pytest.raises(ValidationError):
        TransportCapabilities(reliable_idempotency=True)


@pytest.mark.parametrize("execution", ["not_executed", "uncertain"])
def test_science_p1_mock_execution_must_be_established(
    prepared: PreparedJudgeRequest, execution: str
) -> None:
    from typing import Literal, cast

    reply = MockReply(execution=cast(Literal["not_executed", "executed", "uncertain"], execution))
    mock = ScriptedMockTransport((reply,))
    attempt = context(prepared.fingerprint)
    outcome = mock.send(prepared, attempt)
    assert outcome.state == "unavailable" and outcome.reason == "unknown_execution"
    assert outcome.execution == execution and outcome.raw_response == b'{"score":1}'
    assert len(mock.calls) == 1
    score = score_transport_outcome(prepared, attempt, outcome)
    assert score.state == "unavailable" and score.score_ticks is None
    with pytest.raises(ScoreUnavailable):
        score.trainer_float()
    assert TransportOutcome.from_json(outcome.model_dump_json()) == outcome


@pytest.mark.parametrize("execution", ["not_executed", "uncertain"])
def test_science_p1_direct_and_replayed_contradiction_rejected(
    prepared: PreparedJudgeRequest, execution: str
) -> None:
    mock = ScriptedMockTransport((MockReply(),))
    attempt = context(prepared.fingerprint)
    good = mock.send(prepared, attempt)
    direct = good.model_dump()
    direct["execution"] = execution
    with pytest.raises(ValidationError):
        TransportOutcome.model_validate(direct)
    forged = good.model_copy(update={"execution": execution})
    with pytest.raises(JudgeContractError):
        score_transport_outcome(prepared, attempt, forged)
    with pytest.raises(ValidationError):
        TransportOutcome.from_json(forged.model_dump_json())
    assert good.raw_response == b'{"score":1}' and good.execution == "executed"


def test_science_p2_mock_independent_content_cannot_override_raw(
    prepared: PreparedJudgeRequest,
) -> None:
    mock = ScriptedMockTransport(
        (MockReply(raw_response=b'{"score":0}', score_content=b'{"score":1}'),)
    )
    attempt = context(prepared.fingerprint)
    outcome = mock.send(prepared, attempt)
    assert outcome.state == "unavailable" and outcome.reason == "bad_content_binding"
    assert outcome.raw_response == b'{"score":0}'
    assert outcome.raw_response_sha256 == sha256(outcome.raw_response)
    assert outcome.score_content is None and len(mock.calls) == 1
    assert score_transport_outcome(prepared, attempt, outcome).score_ticks is None


def test_science_p2_recomputed_content_hash_still_not_extraction_proof(
    prepared: PreparedJudgeRequest,
) -> None:
    mock = ScriptedMockTransport((MockReply(raw_response=b'{"score":0}'),))
    attempt = context(prepared.fingerprint)
    good = mock.send(prepared, attempt)
    assert score_transport_outcome(prepared, attempt, good).score_ticks == 0
    changes = {"score_content": b'{"score":1}', "score_content_sha256": sha256(b'{"score":1}')}
    forged = good.model_copy(update=changes)
    with pytest.raises(JudgeContractError):
        score_transport_outcome(prepared, attempt, forged)
    with pytest.raises(ValidationError):
        TransportOutcome.model_validate(dict(good.model_dump(), **changes))
    with pytest.raises(ValidationError):
        TransportOutcome.from_json(forged.model_dump_json())
    unknown = good.model_copy(update={"content_codec": "future-ollama-envelope"})
    with pytest.raises(JudgeContractError):
        score_transport_outcome(prepared, attempt, unknown)
    with pytest.raises(JudgeContractError):
        mock.send(prepared.model_copy(update={"wire_bytes": b"{}"}), attempt)
    assert len(mock.calls) == 1 and good.raw_response == b'{"score":0}'
