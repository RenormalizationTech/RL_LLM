"""Generic transport protocol and scripted mocks. No sockets, SDKs or inference."""

from typing import Annotated, Literal, Protocol, Self

from pydantic import ConfigDict, Field, model_validator

from cmt_rl.judge_contracts import (
    AttemptContext,
    CanonicalJSON,
    Hash,
    JudgeContractError,
    JudgeRecord,
    TransportOutcome,
    TransportReason,
    canonical_object,
    sha256,
)
from cmt_rl.judge_request import PreparedJudgeRequest, validate_prepared_request
from cmt_rl.judge_scores import ScoreValidation, parse_score_response, unavailable_score
from cmt_verifier.contracts import VersionOne


class TransportCapabilities(JudgeRecord):
    schema_version: VersionOne = 1
    transport_kind: Literal["mock", "ollama_local"] = "mock"
    reliable_idempotency: bool = False

    @model_validator(mode="after")
    def no_false_guarantee(self) -> Self:
        if self.reliable_idempotency:
            raise ValueError("G1 declares no verified durable idempotency capability")
        return self


class JudgeTransport(Protocol):
    @property
    def capabilities(self) -> TransportCapabilities: ...
    def send(self, request: PreparedJudgeRequest, context: AttemptContext) -> TransportOutcome: ...


class MockReply(JudgeRecord):
    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")
    state: Literal["response", "unavailable"] = "response"
    reason: Literal[
        "received", "timeout", "connection", "internal", "unsupported", "unknown_execution"
    ] = "received"
    raw_response: Annotated[bytes, Field(max_length=65536)] = b'{"score":1}'
    score_content: Annotated[bytes, Field(max_length=65536)] | None = None
    capture_complete: bool = True
    refused: bool = False
    truncated: bool = False
    finish_reason: str = "stop"
    attest_identity: bool = True
    model_digest_override: Hash | None = None
    runtime_digest_override: Hash | None = None
    usage_json: CanonicalJSON = b'{"input_tokens":null,"output_tokens":null}'
    execution: Literal["not_executed", "executed", "uncertain"] = "executed"

    @model_validator(mode="after")
    def coherent(self) -> Self:
        canonical_object(self.usage_json)
        if (self.state == "response") != (self.reason == "received"):
            raise ValueError("Mock reply state/reason mismatch")
        return self


class MockCall(JudgeRecord):
    attempt: AttemptContext
    request_fingerprint: Hash
    wire_bytes: bytes


def _context(request: PreparedJudgeRequest, context: AttemptContext) -> AttemptContext:
    try:
        context = AttemptContext.model_validate(context)
    except ValueError as exc:
        raise JudgeContractError("Invalid attempt correlation context") from exc
    if context.request_fingerprint != request.fingerprint:
        raise JudgeContractError("Foreign attempt/request fingerprint")
    return context


class ScriptedMockTransport:
    def __init__(self, replies: tuple[MockReply, ...]) -> None:
        self._replies = tuple(MockReply.model_validate(reply) for reply in replies)
        self._calls: list[MockCall] = []

    @property
    def capabilities(self) -> TransportCapabilities:
        return TransportCapabilities()

    @property
    def calls(self) -> tuple[MockCall, ...]:
        return tuple(MockCall.model_validate(call) for call in self._calls)

    def send(self, request: PreparedJudgeRequest, context: AttemptContext) -> TransportOutcome:
        request = validate_prepared_request(request)
        context = _context(request, context)
        if request.spec.transport_kind != "mock":
            raise JudgeContractError("Mock cannot execute a real-local fingerprint")
        index = len(self._calls)
        if index >= len(self._replies):
            raise JudgeContractError("Mock script exhausted before submission")
        reply = MockReply.model_validate(self._replies[index])
        self._calls.append(
            MockCall(
                attempt=context,
                request_fingerprint=request.fingerprint,
                wire_bytes=request.wire_bytes,
            )
        )
        state = reply.state
        reason: TransportReason = reply.reason
        if state == "response" and reply.execution != "executed":
            state = "unavailable"
            reason = "unknown_execution"
        if reply.score_content is not None and reply.score_content != reply.raw_response:
            state = "unavailable"
            reason = "bad_content_binding"
        # direct-score-v1 has no independent extraction override. Future local
        # provider-envelope codecs require their own bounded reviewed version.
        score_content = reply.raw_response if state == "response" else None
        return TransportOutcome(
            attempt=context,
            state=state,
            reason=reason,
            raw_response=reply.raw_response,
            raw_response_sha256=sha256(reply.raw_response),
            score_content_sha256=sha256(score_content) if score_content is not None else None,
            score_content=score_content,
            capture_complete=reply.capture_complete,
            reported_total_bytes=len(reply.raw_response) if reply.capture_complete else None,
            refused=reply.refused,
            truncated=reply.truncated,
            finish_reason=reply.finish_reason,
            provider_request_id="mock-" + context.attempt_id,
            observed_model_digest=(reply.model_digest_override or request.spec.model_digest)
            if reply.attest_identity
            else None,
            runtime_attestation_digest=(
                reply.runtime_digest_override or request.spec.runtime_artifact_digest
            )
            if reply.attest_identity
            else None,
            usage_json=reply.usage_json,
            execution=reply.execution,
        )


def score_transport_outcome(
    request: PreparedJudgeRequest, context: AttemptContext, outcome: TransportOutcome
) -> ScoreValidation:
    request = validate_prepared_request(request)
    context = _context(request, context)
    try:
        outcome = TransportOutcome.model_validate(outcome)
    except ValueError as exc:
        raise JudgeContractError("Invalid transport outcome") from exc
    if outcome.content_codec != request.spec.response_codec_version:
        raise JudgeContractError("Unsupported/mismatched frozen response extraction codec")
    if outcome.attempt != context:
        raise JudgeContractError("Foreign/stale attempt outcome")
    if outcome.execution != "executed":
        return unavailable_score(outcome.raw_response, "transport")
    if outcome.state == "unavailable":
        return unavailable_score(outcome.raw_response, "transport")
    if (
        outcome.observed_model_digest != request.spec.model_digest
        or outcome.runtime_attestation_digest != request.spec.runtime_artifact_digest
    ):
        return unavailable_score(outcome.raw_response, "model_identity")
    if not outcome.capture_complete:
        return parse_score_response(outcome.raw_response, truncated=True)
    if outcome.finish_reason not in ("stop", "completed"):
        return unavailable_score(outcome.raw_response, "finish_state")
    assert outcome.score_content is not None
    return parse_score_response(
        outcome.score_content, refused=outcome.refused, truncated=outcome.truncated
    )
