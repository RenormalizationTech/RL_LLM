"""Static predicates/hash ranks only; no public problems, lengths or outcomes."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Any

from tools.student_rl14b.contracts import digest
from tools.student_rlvr16.protocol import ADOPTION, FIXED, require

TRAIN_NS = "student14b-rlvr16-train-v1"
SEED_NS = "student14b-rlvr16-seed-v1"
CURRICULUM = (
    ("p1_d2", "p1_d3_interior"),
    ("p1_d3_interior", "p1_d3_extreme"),
    ("p1_d3_extreme", "p1_d3_extreme"),
    ("p1_d3_extreme", "p1_d4_extreme"),
)


def slot_seed(update: int, group: str, sample: int) -> int:
    require(
        type(update) is int and update in range(16) and type(sample) is int and sample in range(4),
        "16update/G4 seed domain",
    )
    return int(digest([SEED_NS, 20261121, update, group, sample])[:8], 16)


def select(
    assignments: list[dict[str, Any]],
    prior: dict[str, Any],
    metadata_sha256: str,
    prior_sha256: str,
) -> dict[str, Any]:
    old = [r for g in prior["train"] for r in g]
    dev = prior["dev"]
    require(len(old) == 16 and len({r["leakage_group_id"] for r in old}) == 16, "prior16 distinct")
    require(
        len(dev) == 8
        and len({r["leakage_group_id"] for r in dev}) == 8
        and Counter(r["family"] for r in dev) == dict(p1=3, sw=3, normal_order=2),
        "exact prior dev8",
    )
    require(
        all(
            r["partition"] == "ml_development"
            and r["development_role"] == "model_selection"
            and len(r["seeds"]) == 4
            for r in dev
        ),
        "consumed dev8/seeds only",
    )
    byid = {r["example_id"]: r for r in assignments}
    require(len(byid) == len(assignments), "duplicate assignment ID")
    for r in old + dev:
        a = byid[r["example_id"]]
        require(
            all(
                a[k] == r[k]
                for k in (
                    "example_id",
                    "leakage_group_id",
                    "family",
                    "partition",
                    "development_role",
                )
            ),
            "prior metadata join",
        )
    require(
        all(r["partition"] == "train" and r["development_role"] is None for r in old),
        "prior TRAIN only",
    )
    excluded = {r["leakage_group_id"] for r in old}
    devgroups = {r["leakage_group_id"] for r in dev}
    identities: dict[str, tuple[Any, ...]] = {}
    representatives: dict[str, dict[str, Any]] = {}
    for r in sorted(assignments, key=lambda r: r["example_id"]):
        group = r["leakage_group_id"]
        identity = tuple(r[k] for k in ("family", "partition", "development_role", "predicate"))
        require(
            group not in identities or identities[group] == identity,
            "cross-role/family/predicate group",
        )
        identities[group] = identity
        if r["partition"] == "train" and r["development_role"] is None and group not in excluded:
            representatives.setdefault(group, r)
    pools: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in representatives.values():
        pools[(r["family"], r["predicate"])].append(r)
    for rows in pools.values():
        rows.sort(
            key=lambda r: (
                hashlib.sha256((TRAIN_NS + r["leakage_group_id"]).encode()).hexdigest(),
                r["leakage_group_id"],
            )
        )
    used: Counter[tuple[str, str]] = Counter()
    train = []
    for u in range(16):
        wanted = (
            ("p1", CURRICULUM[u // 4][0]),
            ("p1", CURRICULUM[u // 4][1]),
            ("sw", "sw_ordinary"),
            ("normal_order", "normal_ordinary"),
        )
        group = []
        for key in wanted:
            require(used[key] < len(pools[key]), "stratum shortfall; no refill/reallocation")
            r = pools[key][used[key]]
            used[key] += 1
            group.append(
                {
                    k: r[k]
                    for k in (
                        "example_id",
                        "leakage_group_id",
                        "family",
                        "partition",
                        "development_role",
                        "predicate",
                    )
                }
                | dict(seeds=[slot_seed(u, r["leakage_group_id"], j) for j in range(4)])
            )
        train.append(group)
    chosen = {r["leakage_group_id"] for g in train for r in g}
    require(
        len(chosen) == 64 and not chosen & excluded and not chosen & devgroups, "fresh64 distinct"
    )
    return dict(
        version="student14b-RLVR16-selection-v1",
        train_namespace=TRAIN_NS,
        seed_namespace=SEED_NS,
        protocol_adoption_sha256=FIXED[ADOPTION],
        metadata_sha256=metadata_sha256,
        prior_selection_sha256=prior_sha256,
        train=train,
        dev=dev,
        updates=16,
        groups_per_update=4,
        samples_per_group=4,
        framework_gradient_accumulation_steps=1,
        manual_backwards_per_update=16,
        rank=8,
    )


def validate_selection(
    value: dict[str, Any],
    assignments: list[dict[str, Any]],
    prior: dict[str, Any],
    metadata_sha256: str,
    prior_sha256: str,
) -> None:
    require(
        value == select(assignments, prior, metadata_sha256, prior_sha256),
        "selection differs from fixed metadata ranking/curriculum/seeds/dev8",
    )
