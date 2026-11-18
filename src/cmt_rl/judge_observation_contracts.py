"""Strict fresh-observation plans and results; no training-cache dependency."""

import json
from typing import Annotated, Literal, Self, cast

from pydantic import Field, model_validator

from cmt_rl.judge_contracts import (
    FrozenJudgeSpec,
    Hash,
    JudgeContractError,
    JudgeRecord,
    OriginalSlotInput,
    OriginalSlotSnapshot,
    decode_json,
    freeze_json,
    sha256,
)
from cmt_verifier.contracts import Identity, VersionOne

Count = Annotated[int, Field(ge=0, le=1000000)]
Ticks = Annotated[int, Field(ge=0, le=4)]
Duration = Annotated[int, Field(gt=0, le=2**63 - 1)]
SignedTime = Annotated[int, Field(ge=-(2**63), le=2**63 - 1)]
Reason = Literal[
    "validated",
    "invalid_response",
    "format_unavailable",
    "transport",
    "identity",
    "deadline",
    "clock",
    "uncertain",
    "known_not_sent",
]


class ObservationIntegrityError(JudgeContractError):
    pass


class ObservationStorageError(RuntimeError):
    pass


class ObservationDeadlineError(ObservationStorageError):
    pass


class CacheOnlyOperation(ObservationStorageError):
    pass


def evidence_bytes(value: object) -> bytes:
    """Dedicated evidence bound includes worst-case binary-to-hex expansion."""
    result = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    if len(result) > 8 * 1024 * 1024:
        raise ObservationIntegrityError("Evidence JSON exceeds8MiB")
    return result


def evidence_object(raw: bytes) -> dict[str, object]:
    if len(raw) > 8 * 1024 * 1024:
        raise ObservationIntegrityError("Stored evidence exceeds8MiB")
    value = decode_json(raw)
    if type(value) is not dict or evidence_bytes(value) != raw:
        raise ObservationIntegrityError("Noncanonical observation evidence")
    return cast(dict[str, object], value)


class ObservationPolicy(JudgeRecord):
    schema_version: VersionOne = 1
    max_attempts: VersionOne = 1
    retries: Annotated[int, Field(ge=0, le=0)] = 0
    ambiguity_mode: Literal["stop"] = "stop"
    attempt_timeout_ns: Duration = 60_000_000_000
    cleanup_margin_ns: Duration = 5_000_000_000


class ScheduledObservation(JudgeRecord):
    case_id: Identity
    replicate_index: Count
    request_fingerprint: Hash
    order: Count


class ObservationPlan(JudgeRecord):
    schema_version: VersionOne = 1
    protocol: Literal["judge-observations-v1"] = "judge-observations-v1"
    plan_key: Identity
    schedule: Annotated[tuple[ScheduledObservation, ...], Field(min_length=1, max_length=10000)]
    max_submissions: Count
    policy: ObservationPolicy = ObservationPolicy()

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if tuple(o.order for o in self.schedule) != tuple(range(len(self.schedule))):
            raise ValueError("Schedule must be in contiguous prespecified order")
        if len({(o.case_id, o.replicate_index) for o in self.schedule}) != len(self.schedule):
            raise ValueError("Duplicate planned case/replicate")
        if self.max_submissions > len(self.schedule):
            raise ValueError("Plan budget exceeds schedule")
        return self

    @property
    def digest(self) -> str:
        return sha256(b"judge-observation-plan-v1\0" + self.model_dump_json().encode())

    def observation_id(self, order: int) -> str:
        item = self.schedule[order]
        return sha256(
            b"judge-observation-v1\0"
            + freeze_json(
                [
                    self.digest,
                    item.case_id,
                    item.replicate_index,
                    item.request_fingerprint,
                    item.order,
                ]
            )
        )


class PlanRegistration(JudgeRecord):
    definition: ObservationPlan

    @property
    def plan_digest(self) -> str:
        return self.definition.digest


class ObservationInput(JudgeRecord):
    original: OriginalSlotInput
    expected: OriginalSlotSnapshot
    spec: FrozenJudgeSpec


class ObservationKey(JudgeRecord):
    plan_digest: Hash
    observation_id: Hash


class ClockEvidence(JudgeRecord):
    wall_ns: SignedTime | None
    monotonic_ns: SignedTime | None
    healthy: bool
    previous_wall_ns: SignedTime | None = None
    previous_monotonic_ns: SignedTime | None = None


class StopEvidence(JudgeRecord):
    schema_version: VersionOne = 1
    plan_digest: Hash
    stop_kind: Literal["plan", "attempt"]
    attempt_id: Identity | None
    reason: Literal["clock", "integrity", "uncertain"]
    occurrence_id: Identity
    diagnostic_code: Literal[
        "clock_discontinuity",
        "plan_binding",
        "request_binding",
        "uncertain_intent",
        "uncertain_delivery",
        "clock_delivery",
    ]
    clock: ClockEvidence

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if (self.stop_kind == "plan") != (self.attempt_id is None):
            raise ValueError("Plan/attempt stop binding mismatch")
        if self.reason == "clock" and self.clock.healthy:
            raise ValueError("Clock stop must preserve unhealthy clock evidence")
        if self.reason == "uncertain" and self.stop_kind != "attempt":
            raise ValueError("Uncertainty requires exact existing attempt")
        allowed = {
            "clock": ("clock_discontinuity", "clock_delivery"),
            "integrity": ("plan_binding", "request_binding"),
            "uncertain": ("uncertain_intent", "uncertain_delivery"),
        }
        if self.diagnostic_code not in allowed[self.reason]:
            raise ValueError("Stop reason/diagnostic mismatch")
        return self

    @property
    def stop_id(self) -> str:
        return sha256(b"judge-observation-stop-v1\0" + self.model_dump_json().encode())


class RecordedObservation(JudgeRecord):
    plan_digest: Hash
    observation_id: Hash
    state: Literal["valid", "unavailable"]
    reason: Reason
    score_ticks: Ticks | None = None
    attempt_id: Identity
    delivery_id: Hash | None
    proof_sha256: Hash
    provenance: Literal["new_terminal", "historical", "recovered"]

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if self.state == "valid":
            if self.reason != "validated" or self.score_ticks is None or self.delivery_id is None:
                raise ValueError("Valid terminal requires replayable score")
        elif self.reason == "validated" or self.score_ticks is not None:
            raise ValueError("Unavailable terminal has no numerical score")
        return self

    def trainer_float(self) -> float:
        checked = type(self).model_validate(self)
        if checked.score_ticks is None:
            raise ObservationStorageError("Unavailable observation has no numerical score")
        return checked.score_ticks / 4.0


class ObservationPending(JudgeRecord):
    state: Literal["pending"] = "pending"
    reason: Literal[
        "missing",
        "inflight",
        "order_blocked",
        "plan_stopped",
        "budget_exhausted",
        "local_format_unavailable",
        "deadline",
        "storage",
        "clock",
    ]

    @property
    def score_ticks(self) -> None:
        return None

    def trainer_float(self) -> float:
        raise ObservationStorageError("Pending observation has no numerical score")


ObservationResult = RecordedObservation | ObservationPending


class RecoveryReport(JudgeRecord):
    plan_digest: Hash
    recovered_observation_ids: tuple[str, ...]
    stop_ids: tuple[str, ...]


class PlanCounts(JudgeRecord):
    planned: Count
    charged: Count
    terminal_valid: Count
    terminal_unavailable: Count
    pending: Count
    stopped: bool


class ImmutableObservationEvidence(JudgeRecord):
    observation_json: bytes
    attempt_json: bytes | None
    terminal_json: bytes | None
    deliveries_json: tuple[bytes, ...]
    events_json: tuple[bytes, ...]
    stops_json: tuple[bytes, ...]
