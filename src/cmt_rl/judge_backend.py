"""Private reference-free format/judge routing. No ledger writes or physics truth."""

from dataclasses import dataclass

from cmt_rl.judge_binding import validate_original_format
from cmt_rl.judge_cache import JudgeCache
from cmt_rl.judge_cache_contracts import CacheReady, ParentRegistration
from cmt_rl.judge_contracts import FrozenJudgeSpec
from cmt_rl.judge_request import FormatNotReady, prepare_judge_request
from cmt_rl.judge_transport import JudgeTransport
from cmt_rl.reward_ledger_contracts import (
    JudgeSuccessPointer,
    ReadyAssociation,
    RewardIntegrityError,
    SlotSnapshot,
    json_object,
    model_bytes,
)
from cmt_verifier.format_contracts import FormatValidation


@dataclass(frozen=True)
class Unavailable:
    reason: str


def inspect_original(
    slot: SlotSnapshot, *, prior: FormatValidation | None = None
) -> FormatValidation:
    slot = SlotSnapshot.model_validate(slot)
    return validate_original_format(slot.original, slot.expected, prior_validation=prior)


def invalid_zero(
    slot: SlotSnapshot, validation: FormatValidation
) -> ReadyAssociation | Unavailable:
    # Caller receipts are not authority; re-invoke fresh validator before ready0.
    fresh = inspect_original(slot, prior=validation)
    if fresh.status == "unavailable":
        return Unavailable("format_unavailable")
    if fresh.status != "format_invalid":
        raise RewardIntegrityError("No authoritative invalid policy zero")
    return ReadyAssociation(
        source="shared_format_policy",
        score_ticks=0,
        original_sha=slot.original_sha,
        slot_binding_sha=slot.slot_binding_sha,
        format_validation_bytes=model_bytes(fresh),
    )


def _pointer(result: CacheReady, namespace: str) -> JudgeSuccessPointer:
    result = CacheReady.model_validate(result)
    return JudgeSuccessPointer(
        cache_namespace=namespace,
        request_fingerprint=result.request_fingerprint,
        attempt_id=result.attempt_id,
        outcome_id=result.outcome_id,
        proof_sha256=result.proof_sha256,
        score_ticks=result.score_ticks,
    )


def resolve_judge(
    slot: SlotSnapshot,
    prior: FormatValidation,
    spec: FrozenJudgeSpec,
    cache: JudgeCache,
    parent: ParentRegistration,
    transport: JudgeTransport | None,
    namespace: str,
) -> ReadyAssociation | Unavailable:
    fresh = inspect_original(slot, prior=prior)
    if fresh.status == "unavailable":
        return Unavailable("format_unavailable")
    if fresh.status != "valid":
        raise RewardIntegrityError("Judge routing requires same valid original")
    result = (
        cache.lookup(slot.original, slot.expected, spec)
        if transport is None
        else cache.resolve(
            slot.original, slot.expected, spec, parent, mode="execute", transport=transport
        )
    )
    if not isinstance(result, CacheReady):
        return Unavailable("judge_unavailable")
    try:
        request = prepare_judge_request(slot.original, slot.expected, spec, prior_validation=fresh)
    except FormatNotReady as exc:
        if exc.validation.status == "unavailable":
            return Unavailable("format_unavailable")
        raise RewardIntegrityError("Original changed after cache success") from exc
    return ReadyAssociation(
        source="judge_cache",
        score_ticks=result.score_ticks,
        original_sha=slot.original_sha,
        slot_binding_sha=slot.slot_binding_sha,
        format_validation_bytes=model_bytes(request.validation),
        current_request_fp=request.fingerprint,
        current_fingerprint_bytes=request.fingerprint_bytes,
        current_wire_bytes=request.wire_bytes,
        current_spec_bytes=model_bytes(request.spec),
        judge_success=_pointer(result, namespace),
    )


def revalidate_ready(
    slot: SlotSnapshot,
    association: ReadyAssociation,
    spec: FrozenJudgeSpec,
    cache: JudgeCache | None,
    namespace: str,
) -> ReadyAssociation | Unavailable:
    """Current original binding is independent from the winning cache attempt's original IDs."""
    slot = SlotSnapshot.model_validate(slot)
    association = ReadyAssociation.model_validate(association)
    if (
        slot.original_sha != association.original_sha
        or slot.slot_binding_sha != association.slot_binding_sha
    ):
        raise RewardIntegrityError("Ready record belongs to foreign original slot")
    json_object(association.format_validation_bytes, 65536)
    prior = FormatValidation.model_validate_json(association.format_validation_bytes)
    fresh = inspect_original(slot, prior=prior)
    if fresh.status == "unavailable":
        return Unavailable("format_unavailable")
    if association.source == "shared_format_policy":
        if (
            fresh.status != "format_invalid"
            or model_bytes(fresh) != association.format_validation_bytes
        ):
            raise RewardIntegrityError("Stored zero contradicts fresh original format")
        return association
    if fresh.status != "valid":
        raise RewardIntegrityError("Stored judge score has invalid original format")
    try:
        request = prepare_judge_request(slot.original, slot.expected, spec, prior_validation=fresh)
    except FormatNotReady as exc:
        if exc.validation.status == "unavailable":
            return Unavailable("format_unavailable")
        raise RewardIntegrityError("Stored judge request changed") from exc
    if (
        request.fingerprint != association.current_request_fp
        or request.fingerprint_bytes != association.current_fingerprint_bytes
        or request.wire_bytes != association.current_wire_bytes
        or model_bytes(request.spec) != association.current_spec_bytes
    ):
        raise RewardIntegrityError("Current visible request differs from associated cache proof")
    if cache is None:
        return Unavailable("proof_unavailable")
    result = cache.lookup(slot.original, slot.expected, spec)
    if not isinstance(result, CacheReady):
        return Unavailable("proof_unavailable")
    if _pointer(result, namespace) != association.judge_success:
        raise RewardIntegrityError("Immutable winning cache proof differs")
    return association
