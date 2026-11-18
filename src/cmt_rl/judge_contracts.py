"""G1 immutable judge/transport contracts; no storage, inference or reward ledger."""

import hashlib
import json
import math
from typing import Annotated, Literal, Self, cast
from urllib.parse import urlsplit

from pydantic import ConfigDict, Field, model_validator

from cmt_rl.judge_rubric import (
    PUBLIC_RUBRIC_JSON,
    RUBRIC_PROPOSAL_SHA256,
    SCORE_SCHEMA_JSON,
    SYSTEM_TEMPLATE,
)
from cmt_rl.public_tasks import PublicTask
from cmt_verifier.contracts import (
    CompletionInput,
    ContractError,
    Identity,
    StrictRecord,
    VersionOne,
)
from cmt_verifier.format_contracts import FormatRequest

Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Label = Annotated[str, Field(min_length=1, max_length=256)]
TransportReason = Literal[
    "received",
    "timeout",
    "connection",
    "internal",
    "unsupported",
    "unknown_execution",
    "bad_content_binding",
]
CanonicalJSON = Annotated[bytes, Field(max_length=256 * 1024)]


class JudgeContractError(ContractError):
    pass


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ValueError("Nonfinite JSON constant")


def decode_json(value: bytes) -> object:
    """Fresh defensive view. Never used as an independent mutable authority."""
    return json.loads(value, object_pairs_hook=_unique, parse_constant=_constant)


def _check_json(value: object, depth: int = 0) -> None:
    if depth > 32:
        raise ValueError("JSON configuration depth exceeds32")
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Nonfinite JSON configuration")
        return
    if type(value) in (list, tuple):
        for item in cast(list[object] | tuple[object, ...], value):
            _check_json(item, depth + 1)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ValueError("JSON keys must be strings")
            _check_json(item, depth + 1)
        return
    raise ValueError("Configuration must contain plain JSON data")


def freeze_json(value: object) -> bytes:
    _check_json(value)
    result = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    if len(result) > 256 * 1024:
        raise ValueError("JSON configuration byte limit")
    return result


def canonical_object(value: bytes) -> dict[str, object]:
    decoded = decode_json(value)
    if type(decoded) is not dict or freeze_json(decoded) != value:
        raise ValueError("Expected exact canonical JSON object bytes")
    return cast(dict[str, object], decoded)


class JudgeRecord(StrictRecord):
    @classmethod
    def from_json(cls, payload: str | bytes) -> Self:
        json.loads(payload, object_pairs_hook=_unique, parse_constant=_constant)
        return cls.model_validate_json(payload)


class SlotIdentity(JudgeRecord):
    schema_version: VersionOne = 1
    update_id: Identity
    slot_id: Identity
    slot_index: Annotated[int, Field(ge=0)]
    policy_snapshot_sha256: Hash
    batch_sha256: Hash
    request_id: Identity
    problem_id: Identity
    group_id: Identity
    sample_id: Identity


class OriginalSlotInput(JudgeRecord):
    identity: SlotIdentity
    task: PublicTask
    format_request: FormatRequest
    completion: CompletionInput

    @model_validator(mode="after")
    def coherent(self) -> Self:
        req = self.format_request
        expected = (
            self.identity.request_id,
            self.identity.problem_id,
            self.identity.group_id,
            self.identity.sample_id,
        )
        if expected != (req.request_id, req.problem_id, req.group_id, req.sample_id):
            raise ValueError("Original request/independent slot IDs mismatch")
        if (
            req.problem_id != self.task.example_id
            or req.answer_contract != self.task.answer_contract
        ):
            raise ValueError("Original public task/answer contract mismatch")
        return self


class OriginalSlotSnapshot(JudgeRecord):
    """Independent immutable original authority; byte fields round-trip as base64."""

    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")
    identity: SlotIdentity
    task_json: Annotated[bytes, Field(max_length=256 * 1024)]
    request_json: Annotated[bytes, Field(max_length=16 * 1024)]
    raw: bytes
    truncated: bool

    @model_validator(mode="after")
    def coherent(self) -> Self:
        task = PublicTask.model_validate_json(self.task_json)
        req = FormatRequest.from_json(self.request_json)
        if (
            task.model_dump_json().encode() != self.task_json
            or req.model_dump_json().encode() != self.request_json
        ):
            raise ValueError("Original task/request bytes are not canonical model JSON")
        OriginalSlotInput(
            identity=self.identity,
            task=task,
            format_request=req,
            completion=CompletionInput(raw=self.raw, truncated=self.truncated),
        )
        return self

    @classmethod
    def capture(cls, original: OriginalSlotInput) -> Self:
        original = OriginalSlotInput.model_validate(original)
        return cls(
            identity=original.identity,
            task_json=original.task.model_dump_json().encode(),
            request_json=original.format_request.model_dump_json().encode(),
            raw=original.completion.raw,
            truncated=original.completion.truncated,
        )

    def original(self) -> OriginalSlotInput:
        checked = type(self).model_validate(self)
        return OriginalSlotInput(
            identity=checked.identity,
            task=PublicTask.model_validate_json(checked.task_json),
            format_request=FormatRequest.from_json(checked.request_json),
            completion=CompletionInput(raw=checked.raw, truncated=checked.truncated),
        )


class FrozenJudgeSpec(JudgeRecord):
    schema_version: VersionOne = 1
    fingerprint_version: Literal["cmt-judge-fingerprint-v1"] = "cmt-judge-fingerprint-v1"
    transport_kind: Literal["mock", "ollama_local"]
    defaults_resolved: bool
    endpoint: Annotated[str, Field(min_length=1, max_length=2048)]
    model_name: Label
    model_digest: Hash
    quantization: Label
    runtime_name: Label
    runtime_version: Label
    runtime_artifact_digest: Hash
    native_template_version: Label
    native_template_utf8: Annotated[bytes, Field(max_length=65536)]
    native_template_digest: Hash
    application_template_version: Label = "judge-messages-v1"
    application_template_utf8: Annotated[bytes, Field(max_length=65536)] = SYSTEM_TEMPLATE
    application_template_digest: Hash = sha256(SYSTEM_TEMPLATE)
    renderer_version: Literal["judge-render-v1"] = "judge-render-v1"
    response_codec_version: Literal["direct-score-v1"] = "direct-score-v1"
    options_json: CanonicalJSON
    parameters_json: CanonicalJSON
    runtime_files_json: CanonicalJSON = b"{}"
    rubric_version: Literal["final-only-component-rubric-proposal-v1"] = (
        "final-only-component-rubric-proposal-v1"
    )
    rubric_proposal_sha256: Hash = RUBRIC_PROPOSAL_SHA256
    rubric_public_json: CanonicalJSON = PUBLIC_RUBRIC_JSON
    score_schema_version: Literal["judge-score-v1"] = "judge-score-v1"
    score_schema_json: CanonicalJSON = SCORE_SCHEMA_JSON

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if not self.defaults_resolved:
            raise ValueError("Unresolved runtime defaults are not a frozen spec")
        if self.endpoint.strip() != self.endpoint:
            raise ValueError("Endpoint contains surrounding whitespace")
        endpoint = urlsplit(self.endpoint)
        _ = endpoint.port
        if (
            endpoint.username is not None
            or endpoint.password is not None
            or endpoint.fragment
            or endpoint.query
        ):
            raise ValueError("Endpoint cannot contain credentials/query/fragment")
        if self.transport_kind == "mock":
            if endpoint.scheme != "mock" or not endpoint.netloc:
                raise ValueError("Mock endpoint namespace required")
        elif endpoint.scheme not in ("http", "https") or endpoint.hostname not in (
            "localhost",
            "127.0.0.1",
            "::1",
        ):
            raise ValueError("Only explicit loopback local endpoint identities supported")
        for value, identity in (
            (self.native_template_utf8, self.native_template_digest),
            (self.application_template_utf8, self.application_template_digest),
        ):
            value.decode("utf-8")
            if sha256(value) != identity:
                raise ValueError("Template byte/digest mismatch")
        for token in (b"{{PUBLIC_RUBRIC_JSON}}", b"{{SCORE_SCHEMA_JSON}}"):
            if self.application_template_utf8.count(token) != 1:
                raise ValueError("Application template tokens must occur once")
        canonical_object(self.options_json)
        canonical_object(self.runtime_files_json)
        parameters = canonical_object(self.parameters_json)
        if set(parameters) & {"model", "messages", "format", "options"}:
            raise ValueError("Provider parameters cannot override renderer-owned fields")
        if parameters.get("stream") is not False:
            raise ValueError("Explicit non-streaming request required")
        if (
            self.rubric_proposal_sha256 != RUBRIC_PROPOSAL_SHA256
            or self.rubric_public_json != PUBLIC_RUBRIC_JSON
        ):
            raise ValueError("Only approved public rubric bytes are supported")
        if self.score_schema_json != SCORE_SCHEMA_JSON:
            raise ValueError("Score schema must permit all five exact anchors")
        return self

    @property
    def options(self) -> dict[str, object]:
        return canonical_object(self.options_json)

    @property
    def parameters(self) -> dict[str, object]:
        return canonical_object(self.parameters_json)

    @property
    def score_schema(self) -> dict[str, object]:
        return canonical_object(self.score_schema_json)

    @classmethod
    def from_options(cls, *, options: object, parameters: object, **fields: object) -> Self:
        return cls.model_validate(
            dict(fields, options_json=freeze_json(options), parameters_json=freeze_json(parameters))
        )


class AttemptContext(JudgeRecord):
    """Correlation only. G2 owns durable permits, budget, leases and deadlines."""

    schema_version: VersionOne = 1
    attempt_id: Identity
    request_fingerprint: Hash
    logical_resolution_id: Identity
    mode: Literal["training", "calibration"] = "training"
    observation_id: Identity | None = None
    fence_epoch: Annotated[int, Field(ge=1)]
    lease_token: Identity
    attempt_number: Annotated[int, Field(ge=1)]
    attempt_deadline_unix_ns: Annotated[int, Field(gt=0)]
    lease_expires_unix_ns: Annotated[int, Field(gt=0)]
    idempotency_key: Identity | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if (self.mode == "calibration") != (self.observation_id is not None):
            raise ValueError("Calibration context needs an exact observation ID")
        if self.lease_expires_unix_ns <= self.attempt_deadline_unix_ns:
            raise ValueError("Lease must extend beyond attempt deadline")
        return self


class TransportOutcome(JudgeRecord):
    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")
    schema_version: VersionOne = 1
    outcome_version: Literal["judge-transport-outcome-v1"] = "judge-transport-outcome-v1"
    attempt: AttemptContext
    state: Literal["response", "unavailable"]
    reason: TransportReason
    content_codec: Literal["direct-score-v1"] = "direct-score-v1"
    raw_response: Annotated[bytes, Field(max_length=65536)] = b""
    raw_response_sha256: Hash
    score_content: Annotated[bytes, Field(max_length=65536)] | None = None
    score_content_sha256: Hash | None = None
    capture_complete: bool = True
    reported_total_bytes: Annotated[int, Field(ge=0)] | None = None
    refused: bool = False
    truncated: bool = False
    finish_reason: Label | None = None
    provider_request_id: Label | None = None
    observed_model_digest: Hash | None = None
    runtime_attestation_digest: Hash | None = None
    usage_json: CanonicalJSON = b'{"input_tokens":null,"output_tokens":null}'
    latency_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    execution: Literal["not_executed", "executed", "uncertain"]

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if sha256(self.raw_response) != self.raw_response_sha256:
            raise ValueError("Raw outcome bytes/digest mismatch")
        if (self.score_content is None) != (self.score_content_sha256 is None):
            raise ValueError("Score-content hash availability mismatch")
        if (
            self.score_content is not None
            and sha256(self.score_content) != self.score_content_sha256
        ):
            raise ValueError("Score-content bytes/digest mismatch")
        canonical_object(self.usage_json)
        if (self.state == "response") != (self.reason == "received"):
            raise ValueError("Transport state/reason mismatch")
        if self.state == "response":
            if self.execution != "executed":
                raise ValueError("Accepted response must establish executed")
            if self.score_content is None:
                raise ValueError("Response requires score content (possibly invalid)")
            if self.score_content != self.raw_response:
                raise ValueError("direct-score-v1 content must equal captured raw bytes")
        elif self.score_content is not None:
            raise ValueError("Unavailable outcome cannot carry accepted score content")
        if self.reported_total_bytes is not None and self.reported_total_bytes < len(
            self.raw_response
        ):
            raise ValueError("Reported size smaller than captured bytes")
        if (
            self.capture_complete
            and self.reported_total_bytes is not None
            and self.reported_total_bytes != len(self.raw_response)
        ):
            raise ValueError("Complete capture size mismatch")
        return self

    @property
    def usage(self) -> dict[str, object]:
        return canonical_object(self.usage_json)
