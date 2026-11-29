"""Metadata-only frozen choices; no row/prompt/outcome access."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from typing import Any

from tools.student_rl14b.contracts import Meta, digest

TRAIN_NS = "student14b-pilot-train-v1"
DEV_NS = "student14b-pilot-deveval-v1"
SEED_NS = "student14b-pilot-slot-seeds-v1"


def _check(rows: tuple[Meta, ...]) -> None:
    if len({r.example_id for r in rows}) != len(rows):
        raise ValueError("duplicate metadata ID")
    identities: dict[str, tuple[str, str | None, str]] = {}
    for r in rows:
        if r.family not in ("p1", "sw", "normal_order"):
            raise ValueError("family")
        if (r.partition == "ml_development") != (r.development_role is not None):
            raise ValueError("role envelope")
        identity = (r.partition, r.development_role, r.family)
        if r.leakage_group_id in identities and identities[r.leakage_group_id] != identity:
            raise ValueError("cross-role/family leakage")
        identities[r.leakage_group_id] = identity


def select_train(rows: tuple[Meta, ...]) -> tuple[tuple[Meta, ...], ...]:
    _check(rows)
    candidates = [r for r in rows if r.partition == "train" and r.development_role is None]
    grouped: dict[str, Meta] = {}
    for r in sorted(candidates, key=lambda x: x.example_id):
        grouped.setdefault(r.leakage_group_id, r)
    chosen = {}
    for family, n in [("p1", 8), ("sw", 4), ("normal_order", 4)]:
        ranked = sorted(
            (r for r in grouped.values() if r.family == family),
            key=lambda r: (
                digest([TRAIN_NS, 20261121, family, r.leakage_group_id]),
                r.leakage_group_id,
            ),
        )
        if len(ranked) < n:
            raise ValueError("insufficient TRAIN group quota")
        chosen[family] = ranked[:n]
    return tuple(
        (chosen["p1"][2 * i], chosen["p1"][2 * i + 1], chosen["sw"][i], chosen["normal_order"][i])
        for i in range(4)
    )


def select_dev(consumed_s2: tuple[Meta, ...]) -> tuple[Meta, ...]:
    _check(consumed_s2)
    if len(consumed_s2) != 32 or len({r.leakage_group_id for r in consumed_s2}) != 32:
        raise ValueError("exact consumed S2 inventory required")
    if any(
        r.partition != "ml_development"
        or r.development_role != "model_selection"
        or len(r.seeds) != 4
        for r in consumed_s2
    ):
        raise ValueError("dev must reuse consumed S2 model_selection seeds")
    selected = []
    for family, n in [("p1", 3), ("sw", 3), ("normal_order", 2)]:
        ranked = sorted(
            (r for r in consumed_s2 if r.family == family),
            key=lambda r: (
                hashlib.sha256((DEV_NS + r.leakage_group_id).encode()).hexdigest(),
                r.leakage_group_id,
            ),
        )
        if len(ranked) < n:
            raise ValueError("dev quota")
        selected.extend(ranked[:n])
    return tuple(selected)


def slot_seed(update: int, group: str, sample: int) -> int:
    if update not in range(4) or sample not in range(4):
        raise ValueError("slot bounds")
    return int(digest([SEED_NS, 20261121, update, group, sample])[:8], 16)  # No branch name.


def selection_record(train: tuple[tuple[Meta, ...], ...], dev: tuple[Meta, ...]) -> dict[str, Any]:
    return dict(
        train_namespace=TRAIN_NS,
        dev_namespace=DEV_NS,
        seed_namespace=SEED_NS,
        framework_gradient_accumulation_steps=1,
        groups_per_update=4,
        samples_per_group=4,
        internal_microbatch=1,
        manual_backwards_per_update=16,
        train=[[asdict(r) for r in group] for group in train],
        dev=[asdict(r) for r in dev],
    )
