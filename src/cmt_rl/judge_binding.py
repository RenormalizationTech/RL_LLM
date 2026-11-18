"""Mandatory original-input binding before every format outcome and replay route."""

from pydantic import ValidationError

from cmt_rl.judge_contracts import JudgeContractError, OriginalSlotInput, OriginalSlotSnapshot
from cmt_verifier.contracts import WorkerLimits
from cmt_verifier.format_contracts import FormatValidation, completion_digest
from cmt_verifier.format_worker import _span_bound_to_original, validate_format
from cmt_verifier.rational import RAW_BYTES


class OriginalBindingError(JudgeContractError):
    pass


def bind_original(original: OriginalSlotInput, expected: OriginalSlotSnapshot) -> OriginalSlotInput:
    try:
        expected = OriginalSlotSnapshot.model_validate(expected)
        original = OriginalSlotInput.model_validate(original)
    except (ValidationError, ValueError) as exc:
        raise OriginalBindingError("Invalid trusted original input/snapshot") from exc
    if (
        original.identity != expected.identity
        or original.task.model_dump_json().encode() != expected.task_json
        or original.format_request.model_dump_json().encode() != expected.request_json
        or original.completion.raw != expected.raw
        or original.completion.truncated != expected.truncated
    ):
        raise OriginalBindingError("Original input differs from independent slot snapshot")
    return original


def check_format_binding(
    original: OriginalSlotInput, expected: OriginalSlotSnapshot, validation: FormatValidation
) -> FormatValidation:
    """Check proof relations, not parser authenticity; never use alone for ready-zero."""
    original = bind_original(original, expected)
    try:
        validation = FormatValidation.model_validate(validation)
    except (ValidationError, ValueError) as exc:
        raise OriginalBindingError("Incoherent format proof") from exc
    req, c = original.format_request, original.completion
    r = validation.receipt
    wanted = (
        req.schema_version,
        "cmt-format-v1",
        req.answer_contract.contract_version,
        req.answer_contract.grammar_version,
        req.request_id,
        req.problem_id,
        req.group_id,
        req.sample_id,
        req.digest(),
        req.answer_contract.digest(),
        req.answer_contract.kind,
        len(c.raw),
        c.truncated,
    )
    actual = (
        r.schema_version,
        r.validator_version,
        r.contract_version,
        r.grammar_version,
        r.request_id,
        r.problem_id,
        r.group_id,
        r.sample_id,
        r.request_digest,
        r.answer_contract_digest,
        r.kind,
        r.completion_bytes,
        r.truncated,
    )
    if wanted != actual:
        raise OriginalBindingError("Format proof identity/version/raw binding mismatch")
    if len(c.raw) > RAW_BYTES:
        if (
            r.status != "format_invalid"
            or r.reason != "raw_limit"
            or r.completion_digest is not None
        ):
            raise OriginalBindingError("Oversize proof must be original raw-limit rejection")
    elif r.completion_digest != completion_digest(c):
        raise OriginalBindingError("Admitted original completion digest mismatch")
    if r.status == "valid":
        if (
            not _span_bound_to_original(c.raw, r)
            or validation.final_json != c.raw[r.final_json_start : r.final_json_end]
        ):
            raise OriginalBindingError("Final bytes/span differ from original completion")
    return validation


def validate_original_format(
    original: OriginalSlotInput,
    expected: OriginalSlotSnapshot,
    *,
    prior_validation: FormatValidation | None = None,
    limits: WorkerLimits | None = None,
) -> FormatValidation:
    """Backend must call this fresh validator, not route on caller-supplied outcomes."""
    original = bind_original(original, expected)
    if prior_validation is not None:
        prior_validation = check_format_binding(original, expected, prior_validation)
    fresh = validate_format(original.format_request, original.completion, limits=limits)
    fresh = check_format_binding(original, expected, fresh)
    if (
        prior_validation is not None
        and prior_validation.status != "unavailable"
        and fresh.status != "unavailable"
        and fresh != prior_validation
    ):
        raise OriginalBindingError(
            "Stored ready format proof contradicts fresh original validation"
        )
    return fresh
