"""One canonical-task batch and reward channel backed by two-model agreement."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict
from fractions import Fraction

from tools.rlaif.canonical_tasks import final_answer
from tools.student_rl14b.contracts import Batch, PendingUpdate, Slot, canonical, file_sha
from tools.student_rl14b.rewards import CompleteGroup, CompleteUpdate

BRANCH = "rlaif_answer_keys"
SOURCE = "two_model_answer_key"
TIER = "linear-4"
MODEL_NAMES = ("qwen3.8:27b-q4_K_M", "gemma4:31b")


def agree(qwen: str | None, gemma: str | None) -> Fraction | None:
    if qwen is None or gemma is None:
        return None
    first, second = final_answer(qwen), final_answer(gemma)
    return first if first is not None and first == second else None


def binary_reward(text: str, truncated: bool, key: Fraction) -> float:
    return float(not truncated and final_answer(text) == key)


class AnswerKeyBatch(Batch):
    """Keep the historical physics batch contract separate from the canonical smoke."""

    def check(self) -> None:
        if self.branch != BRANCH or self.update not in range(4) or len(self.slots) != 16:
            raise ValueError("Require a canonical K4G4 update within the four-update cap")
        if not re.fullmatch(r"[0-9a-f]{64}", self.policy_sha256):
            raise ValueError("Missing original policy digest")
        if (
            len({slot.slot_id for slot in self.slots}) != 16
            or len({slot.request_id for slot in self.slots}) != 16
        ):
            raise ValueError("Duplicate slot or request")
        groups = tuple(self.slots[i : i + 4] for i in range(0, 16, 4))
        if (
            len({group[0].group_id for group in groups}) != 4
            or len({group[0].problem_id for group in groups}) != 4
        ):
            raise ValueError("Require four distinct original problems")
        for group in groups:
            if [slot.sample for slot in group] != list(range(4)) or len(
                {(slot.group_id, slot.problem_id, slot.prompt_ids) for slot in group}
            ) != 1:
                raise ValueError("Each G4 must retain its original rollout order and prompt")
            for slot in group:
                if slot.family != TIER:
                    raise ValueError("Unexpected problem family in canonical smoke")
                slot.training_ids()
        expected = canonical(
            dict(
                update=self.update,
                branch=BRANCH,
                policy_sha256=self.policy_sha256,
                slots=[asdict(slot) for slot in self.slots],
            )
        )
        if (
            self.persisted_sha256 != file_sha(self.persisted)
            or self.persisted.read_bytes() != expected
        ):
            raise ValueError("Persisted rollout batch changed")


class AnswerKeyUpdate(CompleteUpdate):
    def check(self, batch: Batch) -> None:
        if not isinstance(batch, AnswerKeyBatch):
            raise ValueError("Answer-key rewards require the canonical batch type")
        if self.batch_sha256 != batch.persisted_sha256 or len(self.groups) != 4:
            raise PendingUpdate("All four original reward groups are required")
        for k, group in enumerate(self.groups):
            slots = batch.slots[k * 4 : (k + 1) * 4]
            if (
                group.source != SOURCE
                or not re.fullmatch(r"[0-9a-f]{64}", group.evidence_sha256)
                or group.slot_ids != tuple(slot.slot_id for slot in slots)
                or len(group.values) != 4
                or any(
                    type(value) is not float or value not in (0.0, 1.0) for value in group.values
                )
                or any(
                    slot.truncated and value != 0
                    for slot, value in zip(slots, group.values, strict=True)
                )
            ):
                raise ValueError("Invalid agreed-key reward provenance or slot binding")


def reward_group(
    slots: Sequence[Slot], texts: Sequence[str], key: Fraction | None, evidence_sha256: str
) -> CompleteGroup:
    if key is None:
        raise PendingUpdate("A key is unavailable or the teachers disagree")
    return CompleteGroup(
        tuple(slot.slot_id for slot in slots),
        tuple(
            binary_reward(text, slot.truncated, key)
            for slot, text in zip(slots, texts, strict=True)
        ),
        SOURCE,
        evidence_sha256,
    )
