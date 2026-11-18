"""G2 immutable budgets and availability-aware single-request results."""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from cmt_rl.judge_contracts import Hash, JudgeContractError, JudgeRecord, freeze_json, sha256
from cmt_verifier.contracts import Identity, VersionOne

Count = Annotated[int, Field(ge=0, le=1000000)]
Nanoseconds = Annotated[int, Field(gt=0, le=2**63 - 1)]


class CacheIntegrityError(JudgeContractError):
    pass


class CacheStorageError(RuntimeError):
    pass


class CacheDeadlineError(CacheStorageError):
    pass


class RetryPolicy(JudgeRecord):
    schema_version: VersionOne = 1
    max_attempts: Annotated[int, Field(ge=1, le=1000)] = 1
    retryable_failures: tuple[Literal["known_not_sent", "completed_rejected"], ...] = ()
    ambiguity_mode: Literal["stop", "bounded_duplicate"] = "stop"
    max_ambiguous_duplicates: Count = 0
    attempt_timeout_ns: Nanoseconds = 60_000_000_000
    cleanup_margin_ns: Nanoseconds = 5_000_000_000

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if self.ambiguity_mode == "stop" and self.max_ambiguous_duplicates:
            raise ValueError("Stop policy cannot authorize ambiguous duplicates")
        if len(set(self.retryable_failures)) != len(self.retryable_failures):
            raise ValueError("Duplicate retry classes")
        return self


class ParentBinding(JudgeRecord):
    schema_version: VersionOne = 1
    lineage_id: Identity
    parent_checkpoint_sha256: Hash
    expected_next_step: Count
    policy_snapshot_sha256: Hash
    batch_snapshot_sha256: Hash
    execution_config_sha256: Hash

    @property
    def parent_id(self) -> str:
        return sha256(
            b"judge-parent-v1\0"
            + freeze_json([self.lineage_id, self.parent_checkpoint_sha256, self.expected_next_step])
        )


class ParentRegistration(JudgeRecord):
    binding: ParentBinding
    policy: RetryPolicy
    max_submissions: Count

    @property
    def parent_id(self) -> str:
        return self.binding.parent_id


class CacheReady(JudgeRecord):
    state: Literal["ready"] = "ready"
    request_fingerprint: Hash
    score_ticks: Annotated[int, Field(ge=0, le=4)]
    attempt_id: Identity
    outcome_id: Hash
    proof_sha256: Hash
    source: Literal["cache", "fresh"]

    def trainer_float(self) -> float:
        return type(self).model_validate(self).score_ticks / 4.0


class CacheUnavailable(JudgeRecord):
    state: Literal["unavailable"] = "unavailable"
    reason: Literal[
        "format_invalid",
        "format_unavailable",
        "miss",
        "inflight",
        "uncertain",
        "budget_exhausted",
        "deadline",
        "transport",
        "invalid_response",
        "storage",
        "clock",
    ]
    request_fingerprint: Hash | None = None

    @property
    def score_ticks(self) -> None:
        return None

    def trainer_float(self) -> float:
        raise CacheStorageError("No numerical reward for unavailable resolution")


CacheResult = CacheReady | CacheUnavailable


class RecoveryReport(JudgeRecord):
    parent_id: Hash
    uncertain_attempt_ids: tuple[str, ...]


class ImmutableAttemptEvidence(JudgeRecord):
    """Defensive immutable JSON snapshots; never a resumable send permit."""

    attempt_json: bytes
    events_json: tuple[bytes, ...]
    outcomes_json: tuple[bytes, ...]
