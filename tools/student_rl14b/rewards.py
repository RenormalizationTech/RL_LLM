"""Complete original-slot barriers; independent binary provenance, honest G4 teacher."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from tools.student_rl14b.contracts import Batch, PendingUpdate, digest


@dataclass(frozen=True)
class CompleteGroup:
    slot_ids: tuple[str, ...]
    values: tuple[float, ...]
    source: str
    evidence_sha256: str


@dataclass(frozen=True)
class CompleteUpdate:
    batch_sha256: str
    groups: tuple[CompleteGroup, ...]

    def check(self, batch: Batch) -> None:
        if self.batch_sha256 != batch.persisted_sha256 or len(self.groups) != 4:
            raise PendingUpdate("complete four G4 vectors required")
        import math

        for k, g in enumerate(self.groups):
            slots = batch.slots[k * 4 : (k + 1) * 4]
            if g.slot_ids != tuple(s.slot_id for s in slots) or len(g.values) != 4:
                raise ValueError("reward original order/binding")
            if any(not math.isfinite(v) or v not in (0.0, 0.25, 0.5, 0.75, 1.0) for v in g.values):
                raise ValueError("reward anchor")
            if any(s.truncated and value != 0 for s, value in zip(slots, g.values, strict=True)):
                raise ValueError("truncated policy reward must be0")
            if g.source == "verifier_binary" and any(v not in (0.0, 1.0) for v in g.values):
                raise ValueError("RLVR is binary")
            expected = "verifier_binary" if batch.branch == "rlvr" else "judge_g4"
            if batch.branch != "smoke" and g.source != expected:
                raise ValueError("reward provenance branch")


def rlvr_rewards(batch: Batch, results: Mapping[str, Any]) -> CompleteUpdate:
    from cmt_rl.rewards import RewardResult

    batch.check()
    if set(results) != set(s.slot_id for s in batch.slots):
        raise PendingUpdate("all16 original verifier outcomes required")
    values = []
    proofs = []
    for s in batch.slots:
        result = RewardResult.model_validate(results[s.slot_id])
        v = result.verification
        if (v.request_id, v.problem_id, v.group_id, v.sample_id) != (
            s.request_id,
            s.problem_id,
            s.group_id,
            str(s.sample),
        ):
            raise ValueError("foreign verifier observation")
        if result.state != "ready":
            raise PendingUpdate("original verifier outcome unavailable") from None
        if result.score not in (0.0, 1.0):
            raise ValueError("binary verifier reward")
        value = 0.0 if s.truncated else float(result.score)
        values.append(value)
        proofs.append(
            dict(
                verifier_result=result.model_dump(mode="json"),
                runner_truncated=s.truncated,
                policy_score=value,
            )
        )
    groups = tuple(
        CompleteGroup(
            tuple(s.slot_id for s in batch.slots[i : i + 4]),
            tuple(values[i : i + 4]),
            "verifier_binary",
            digest(proofs[i : i + 4]),
        )
        for i in range(0, 16, 4)
    )
    complete = CompleteUpdate(batch.persisted_sha256, groups)
    complete.check(batch)
    return complete


def rlaif_rewards(
    batch: Batch, vectors: tuple[Any, ...], expectations: tuple[Any, ...]
) -> CompleteUpdate:
    from cmt_rl.reward_ledger_contracts import CompleteRewardVector, SnapshotExpectation

    batch.check()
    if len(vectors) != 4 or len(expectations) != 4:
        raise PendingUpdate("four complete G4 seals required")
    groups = []
    for k, (vector, expected) in enumerate(zip(vectors, expectations, strict=True)):
        if not isinstance(vector, CompleteRewardVector):
            raise PendingUpdate("G4 vector unavailable")
        expected = SnapshotExpectation.model_validate(expected)
        content = vector.content
        slots = batch.slots[k * 4 : (k + 1) * 4]
        if (
            content.expectation != expected
            or expected.policy_snapshot_sha256 != batch.policy_sha256
        ):
            raise ValueError("G4 policy/snapshot expectation mismatch")
        if (content.group_count, content.group_size, content.slot_count) != (
            1,
            4,
            4,
        ) or content.slot_ids != tuple(s.slot_id for s in slots):
            raise ValueError("one exact original G4 per vector")
        groups.append(
            CompleteGroup(
                content.slot_ids, vector.trainer_floats(), "judge_g4", vector.content_sha256
            )
        )
    complete = CompleteUpdate(batch.persisted_sha256, tuple(groups))
    complete.check(batch)
    return complete
