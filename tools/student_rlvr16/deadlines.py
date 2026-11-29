"""Safe-point admission only, never optimizer math or automatic continuation."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, cast

TRAIN_SECONDS = 108000
UPDATE_SECONDS = 7200
MIN_REMAINING = 7200
OUTER_TIMEOUT_SECONDS = 111600
EVAL_SECONDS = 14400


class DeadlineStop(RuntimeError):
    def __init__(self, boundary: str):
        self.boundary = boundary
        super().__init__("incomplete_deadline")


class Deadline:
    def __init__(self, seconds: int = TRAIN_SECONDS, *, now: Callable[[], float] = time.monotonic):
        self.now = now
        self.started = now()
        self.end = self.started + seconds
        self.update_end: float | None = None

    def begin_update(self) -> None:
        if self.end - self.now() < MIN_REMAINING:
            raise DeadlineStop("before-rollout-admission")
        self.update_end = self.now() + UPDATE_SECONDS
        self.check("before-rollout")

    def check(self, boundary: str) -> None:
        n = self.now()
        if n >= self.end or (self.update_end is not None and n >= self.update_end):
            raise DeadlineStop(boundary)

    def finished_update(self) -> None:
        self.check("after-complete-saved-update")
        self.update_end = None


class GuardedBackend:
    """Exactly16 unchanged inner backwards. Final safe check precedes accepted mean/clip/step."""

    def __init__(self, inner: Any, deadline: Deadline):
        self.inner = inner
        self.deadline = deadline
        self.count = 0

    def backward(self, slot: Any, advantage: Any) -> tuple[float, float]:
        self.deadline.check("before-backward")
        result = self.inner.backward(slot, advantage)
        self.count += 1
        if self.count == 16:
            self.deadline.check("pre-optimizer-after-last-backward")
        return cast(tuple[float, float], result)


LAUNCHER_DESIGN = {
    "outer_timeout_seconds": OUTER_TIMEOUT_SECONDS,
    "training_safe_cap_seconds": TRAIN_SECONDS,
    "owner": "root separate exact GPU grant/launcher; worker launches nothing",
    "termination": (
        "Root must apply111600s external process timeout to the exclusively owned "
        "training process group; preserve logs/partial evidence. "
        "No automatic retry or checkpoint choice."
    ),
    "interpretation": (
        "A literal OS kill can interrupt generation/backward/step/save; only "
        "complete fully saved updates count. No promise of no partial in-memory work."
    ),
}
