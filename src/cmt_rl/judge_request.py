"""Public-only immutable judge messages, exact wire bytes and cache identity."""

from typing import Literal, Self, cast

from pydantic import model_validator

from cmt_rl.judge_binding import bind_original, check_format_binding, validate_original_format
from cmt_rl.judge_contracts import (
    CanonicalJSON,
    FrozenJudgeSpec,
    Hash,
    JudgeContractError,
    JudgeRecord,
    OriginalSlotInput,
    OriginalSlotSnapshot,
    canonical_object,
    decode_json,
    freeze_json,
    sha256,
)
from cmt_verifier.contracts import VersionOne, WorkerLimits
from cmt_verifier.format_contracts import FormatValidation


class FormatNotReady(RuntimeError):
    """Bound fresh invalid/unavailable format; no judge request or reward is supplied."""

    def __init__(self, validation: FormatValidation) -> None:
        super().__init__("Original completion does not have available valid format")
        self.validation = validation


def _render(
    snapshot: OriginalSlotSnapshot, validation: FormatValidation, spec: FrozenJudgeSpec
) -> tuple[bytes, bytes, bytes]:
    original = snapshot.original()
    validation = check_format_binding(original, snapshot, validation)
    if validation.status != "valid" or validation.final_json is None:
        raise ValueError("Prepared judge requests require valid format")
    final = validation.final_json
    system_bytes = spec.application_template_utf8.replace(
        b"{{PUBLIC_RUBRIC_JSON}}", spec.rubric_public_json
    )
    system = system_bytes.replace(b"{{SCORE_SCHEMA_JSON}}", spec.score_schema_json).decode("utf-8")
    user = freeze_json(
        {"public_problem": original.task.prompt, "final_answer_json": final.decode("utf-8")}
    ).decode("utf-8")
    messages = freeze_json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}]
    )
    wire = canonical_object(spec.parameters_json)
    wire.update(
        model=spec.model_name,
        messages=decode_json(messages),
        format=decode_json(spec.score_schema_json),
        options=decode_json(spec.options_json),
    )
    wire_bytes = freeze_json(wire)
    # The spec is all immutable bytes/scalars. All opaque rollout/run/policy/slot
    # identity and raw prefix/suffix stay outside this content-based identity.
    fingerprint = freeze_json(
        {
            "version": spec.fingerprint_version,
            "spec": spec.model_dump(mode="json"),
            "messages_utf8": messages.decode("utf-8"),
            "wire_utf8": wire_bytes.decode("utf-8"),
            "final_json_utf8": final.decode("utf-8"),
            "answer_contract": original.format_request.answer_contract.model_dump(mode="json"),
            "format_validator_version": validation.receipt.validator_version,
        }
    )
    return messages, wire_bytes, fingerprint


def _fingerprint(value: bytes) -> str:
    return sha256(b"cmt-judge-fingerprint-v1\0" + value)


class PreparedJudgeRequest(JudgeRecord):
    schema_version: VersionOne = 1
    request_version: Literal["cmt-judge-request-v1"] = "cmt-judge-request-v1"
    original_snapshot: OriginalSlotSnapshot
    validation: FormatValidation
    spec: FrozenJudgeSpec
    final_json: bytes
    messages_json: CanonicalJSON
    wire_bytes: CanonicalJSON
    fingerprint_bytes: CanonicalJSON
    fingerprint: Hash

    @model_validator(mode="after")
    def coherent(self) -> Self:
        messages, wire, fingerprint = _render(self.original_snapshot, self.validation, self.spec)
        if (
            self.final_json != self.validation.final_json
            or self.messages_json != messages
            or self.wire_bytes != wire
            or self.fingerprint_bytes != fingerprint
            or self.fingerprint != _fingerprint(fingerprint)
        ):
            raise ValueError("Prepared canonical bytes/digest/format relationships mismatch")
        return self

    @property
    def messages(self) -> list[dict[str, str]]:
        return cast(list[dict[str, str]], decode_json(self.messages_json))

    @property
    def wire(self) -> dict[str, object]:
        return canonical_object(self.wire_bytes)

    @property
    def fingerprint_record(self) -> dict[str, object]:
        return canonical_object(self.fingerprint_bytes)


def prepare_judge_request(
    original: OriginalSlotInput,
    expected: OriginalSlotSnapshot,
    spec: FrozenJudgeSpec,
    *,
    prior_validation: FormatValidation | None = None,
    limits: WorkerLimits | None = None,
) -> PreparedJudgeRequest:
    original = bind_original(original, expected)
    try:
        spec = FrozenJudgeSpec.model_validate(spec)
    except ValueError as exc:
        raise JudgeContractError("Invalid frozen judge spec") from exc
    fresh = validate_original_format(
        original, expected, prior_validation=prior_validation, limits=limits
    )
    if fresh.status != "valid":
        raise FormatNotReady(fresh)
    messages, wire, fingerprint = _render(expected, fresh, spec)
    assert fresh.final_json is not None
    return PreparedJudgeRequest(
        original_snapshot=expected,
        validation=fresh,
        spec=spec,
        final_json=fresh.final_json,
        messages_json=messages,
        wire_bytes=wire,
        fingerprint_bytes=fingerprint,
        fingerprint=_fingerprint(fingerprint),
    )


def validate_prepared_request(
    value: PreparedJudgeRequest, *, limits: WorkerLimits | None = None
) -> PreparedJudgeRequest:
    """Consumption boundary: recheck every relationship and fresh original format."""
    try:
        checked = PreparedJudgeRequest.model_validate(value)
    except ValueError as exc:
        raise JudgeContractError("Invalid prepared judge request") from exc
    fresh = validate_original_format(
        checked.original_snapshot.original(),
        checked.original_snapshot,
        prior_validation=checked.validation,
        limits=limits,
    )
    if fresh.status != "valid":
        raise FormatNotReady(fresh)
    return checked
