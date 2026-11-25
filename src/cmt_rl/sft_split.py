"""Allocate audited CMPhysBench metadata into grouped SFT partitions."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Split = Literal["train", "validation", "test"]
SPLITS: tuple[Split, ...] = ("train", "validation", "test")
PERCENT: dict[Split, int] = {"train": 60, "validation": 15, "test": 25}
Stratum = tuple[str, str]
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
OVERLAP_REASON = "overlap:cmt_benchmark"


class Metadata(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class SourcePin(Metadata):
    revision: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    files: Annotated[dict[str, Sha256], Field(min_length=1)]

    @field_validator("files")
    @classmethod
    def relative_paths(cls, files: dict[str, str]) -> dict[str, str]:
        for path in files:
            if re.fullmatch(r"[A-Za-z0-9_./-]+", path) is None or any(
                part in {"", ".", ".."} for part in path.split("/")
            ):
                raise ValueError("source file pins require relative repository paths")
        return files


class Sources(Metadata):
    cmphysbench: SourcePin
    cmt_benchmark: SourcePin


class Item(Metadata):
    benchmark: Literal["cmphysbench"]
    item_id: Identifier
    group_id: Identifier
    topic: Identifier
    answer_type: Identifier
    exclusion_reasons: list[Identifier]
    overlaps_cmt_benchmark: bool

    @property
    def stratum(self) -> Stratum:
        return self.topic, self.answer_type


class Manifest(Metadata):
    schema_version: Annotated[int, Field(ge=1, le=1)]
    sources: Sources
    items: list[Item]


@dataclass(frozen=True)
class GroupAssignment:
    group_id: str
    item_ids: list[str]


@dataclass(frozen=True)
class GroupExclusion:
    group_id: str
    item_ids: list[str]
    reasons_by_item: dict[str, list[str]]


@dataclass(frozen=True)
class Counts:
    items: int
    groups: int


@dataclass(frozen=True)
class StratumReport:
    topic: str
    answer_type: str
    input_items: int
    excluded_items: int
    eligible_items: int
    target_items: dict[Split, int]
    assigned_items: dict[Split, int]


@dataclass(frozen=True)
class SplitResult:
    schema_version: int
    seed: int
    sources: Sources
    target_percent: dict[Split, int]
    target_items: dict[Split, int]
    partitions: dict[Split, list[GroupAssignment]]
    exclusions: list[GroupExclusion]
    input_counts: Counts
    excluded_counts: Counts
    eligible_counts: Counts
    assigned_counts: dict[Split, Counts]
    exclusions_by_reason: dict[str, Counts]
    strata: list[StratumReport]


def _targets(total: int) -> dict[Split, int]:
    quotas = {split: total * PERCENT[split] for split in SPLITS}
    targets = {split: quotas[split] // 100 for split in SPLITS}
    remainder_order = sorted(SPLITS, key=lambda split: -(quotas[split] % 100))
    for split in remainder_order[: total - sum(targets.values())]:
        targets[split] += 1
    return targets


def _exclusion_reasons(items: list[Item]) -> dict[str, list[str]]:
    reasons_by_item = {}
    for item in items:
        reasons = set(item.exclusion_reasons)
        if item.overlaps_cmt_benchmark:
            reasons.add(OVERLAP_REASON)
        if reasons:
            reasons_by_item[item.item_id] = sorted(reasons)
    return reasons_by_item


def _stratum_cost(
    split: Split, group: Counter[Stratum], counts: Counter[Stratum], totals: Counter[Stratum]
) -> Fraction:
    cost = Fraction(0)
    for stratum, added in group.items():
        total = totals[stratum]
        before = 100 * counts[stratum] - PERCENT[split] * total
        after = before + 100 * added
        cost += Fraction(after**2 - before**2, total)
    return cost


def allocate_split(manifest: Manifest, *, seed: int) -> SplitResult:
    """Allocate whole groups toward item quotas, with topic/answer-type balance."""
    groups: dict[str, list[Item]] = defaultdict(list)
    seen: set[str] = set()
    for item in sorted(manifest.items, key=lambda item: item.item_id):
        if item.item_id in seen:
            raise ValueError(f"duplicate item ID: {item.item_id}")
        seen.add(item.item_id)
        groups[item.group_id].append(item)

    eligible: dict[str, list[Item]] = {}
    exclusions: list[GroupExclusion] = []
    reason_groups: Counter[str] = Counter()
    reason_items: Counter[str] = Counter()
    input_strata: Counter[Stratum] = Counter(item.stratum for item in manifest.items)
    eligible_strata: Counter[Stratum] = Counter()
    for group_id, items in sorted(groups.items()):
        reasons_by_item = _exclusion_reasons(items)
        if reasons_by_item:
            exclusions.append(
                GroupExclusion(group_id, [item.item_id for item in items], reasons_by_item)
            )
            for reason in {reason for reasons in reasons_by_item.values() for reason in reasons}:
                reason_groups[reason] += 1
                reason_items[reason] += len(items)
        else:
            eligible[group_id] = items
            eligible_strata.update(item.stratum for item in items)

    eligible_items = eligible_strata.total()
    targets = _targets(eligible_items)
    partitions: dict[Split, list[GroupAssignment]] = {split: [] for split in SPLITS}
    assigned_items: Counter[Split] = Counter()
    assigned_strata: dict[Split, Counter[Stratum]] = {split: Counter() for split in SPLITS}

    def group_order(group_id: str) -> tuple[int, bytes, str]:
        digest = hashlib.sha256(f"{seed}:{group_id}".encode()).digest()
        return -len(eligible[group_id]), digest, group_id

    for group_id in sorted(eligible, key=group_order):
        items = eligible[group_id]
        profile = Counter(item.stratum for item in items)
        # Prefer a split within its overall quota, then minimize joint-stratum error.
        split = min(
            SPLITS,
            key=lambda split: (
                max(0, assigned_items[split] + len(items) - targets[split]),
                _stratum_cost(split, profile, assigned_strata[split], eligible_strata),
                assigned_items[split] - targets[split],
            ),
        )
        partitions[split].append(GroupAssignment(group_id, [item.item_id for item in items]))
        assigned_items[split] += len(items)
        assigned_strata[split].update(profile)

    return SplitResult(
        schema_version=1,
        seed=seed,
        sources=manifest.sources,
        target_percent=dict(PERCENT),
        target_items=targets,
        partitions=partitions,
        exclusions=exclusions,
        input_counts=Counts(len(manifest.items), len(groups)),
        excluded_counts=Counts(len(manifest.items) - eligible_items, len(exclusions)),
        eligible_counts=Counts(eligible_items, len(eligible)),
        assigned_counts={
            split: Counts(assigned_items[split], len(partitions[split])) for split in SPLITS
        },
        exclusions_by_reason={
            reason: Counts(reason_items[reason], reason_groups[reason])
            for reason in sorted(reason_groups)
        },
        strata=[
            StratumReport(
                *stratum,
                input_strata[stratum],
                input_strata[stratum] - eligible_strata[stratum],
                eligible_strata[stratum],
                _targets(eligible_strata[stratum]),
                {split: assigned_strata[split][stratum] for split in SPLITS},
            )
            for stratum in sorted(input_strata)
        ],
    )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON key in metadata manifest")
        value[key] = item
    return value


def load_manifest(raw: bytes, *, expected_sha256: str) -> Manifest:
    """Check the local metadata bytes against their pin before validating the schema."""
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("metadata manifest SHA-256 mismatch")
    return Manifest.model_validate(json.loads(raw, object_pairs_hook=_unique_object))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="fresh JSON output path")
    args = parser.parse_args()
    try:
        manifest = load_manifest(args.input.read_bytes(), expected_sha256=args.input_sha256)
        result = allocate_split(manifest, seed=args.seed)
        payload = asdict(result)
        payload["sources"] = result.sources.model_dump(mode="json")
        payload["input_sha256"] = args.input_sha256
        encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
