"""Reduce matched SFT results while retaining unresolved grades in the denominator."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

Outcome = Literal["correct", "incorrect", "malformed", "truncated", "unresolved"]
OUTCOMES: tuple[Outcome, ...] = (
    "correct",
    "incorrect",
    "malformed",
    "truncated",
    "unresolved",
)


@dataclass(frozen=True)
class Judgment:
    item_id: str
    group_id: str
    outcome: Outcome


@dataclass(frozen=True)
class PairedSummary:
    items: int
    groups: int
    before: dict[Outcome, int]
    after: dict[Outcome, int]
    resolved_pairs: int
    resolved_gains: int
    resolved_losses: int
    accuracy_difference_bounds: tuple[float, float]


def _index(rows: Iterable[Judgment]) -> dict[str, Judgment]:
    indexed: dict[str, Judgment] = {}
    for row in rows:
        if not row.item_id or not row.group_id or row.item_id in indexed:
            raise ValueError("Incomplete identity or duplicate SFT result")
        if row.outcome not in OUTCOMES:
            raise ValueError("Unexpected SFT result or incomplete grader run")
        indexed[row.item_id] = row
    return indexed


def summarize_paired(
    before: Iterable[Judgment], after: Iterable[Judgment], *, expected_groups: dict[str, str]
) -> PairedSummary:
    """Require both arms to cover every frozen item and report worst/best differences."""
    left, right = _index(before), _index(after)
    if not expected_groups or left.keys() != expected_groups.keys() or right.keys() != left.keys():
        raise ValueError("Both SFT arms must cover the frozen evaluation IDs")

    left_counts = Counter(row.outcome for row in left.values())
    right_counts = Counter(row.outcome for row in right.values())
    gains = losses = resolved = lower = upper = 0
    for item_id, group_id in expected_groups.items():
        a, b = left[item_id], right[item_id]
        if a.group_id != group_id or b.group_id != group_id:
            raise ValueError("Both SFT arms must match the frozen group IDs")
        a_correct, b_correct = a.outcome == "correct", b.outcome == "correct"
        min_delta = int(b_correct) - int(a_correct or a.outcome == "unresolved")
        max_delta = int(b_correct or b.outcome == "unresolved") - int(a_correct)
        lower += min_delta
        upper += max_delta
        if "unresolved" not in (a.outcome, b.outcome):
            resolved += 1
            gains += int(b_correct and not a_correct)
            losses += int(a_correct and not b_correct)
    n = len(expected_groups)
    return PairedSummary(
        items=n,
        groups=len(set(expected_groups.values())),
        before={outcome: left_counts[outcome] for outcome in OUTCOMES},
        after={outcome: right_counts[outcome] for outcome in OUTCOMES},
        resolved_pairs=resolved,
        resolved_gains=gains,
        resolved_losses=losses,
        accuracy_difference_bounds=(lower / n, upper / n),
    )
