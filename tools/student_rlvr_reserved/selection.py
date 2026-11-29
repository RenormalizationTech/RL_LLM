"""Frozen metadata-only TRAIN64 and matched model-selection dev8."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from tools.student_p1_difficulty import protocol as difficulty
from tools.student_rl14b.contracts import digest, file_sha
from tools.student_rlvr16 import contracts
from tools.student_rlvr16 import protocol as p
from tools.student_rollout_screen import protocol as prior

VERSION = "student14b-RLVR16-reserved-pilot-v1"
PREDICATES = {"p1": "p1_d4_extreme", "normal_order": "normal_ordinary"}
TRAIN_UPDATES = 16
G = 4
DEV_PER_FAMILY = 4
UPDATE_SECONDS, SOFT_SECONDS, HARD_SECONDS = 7200, 72000, 79200
DIFFICULTY = "artifacts/student14b-rlvr16/p1-difficulty-cpu.HPZOlDIf/frozen/protocol.json"
DIFFICULTY_SHA = "f6f92f4487aca60b9531601fa28c92e6798ddb365b846ce8f36b7e03e901a16e"
EVAL = {
    "results/reviews/t7_pilot_selection.json": (
        "f4c3fdac7ff82443a356196862ccbc73ec26938db6afe34e795f8496b7764d7b"
    ),
    "results/reviews/t7_pilot_selection_v2.json": (
        "b4dceca60fb76d2aab4be1ae29834f282a300157ed757949d2df1365b268ead7"
    ),
    "results/reviews/t7_14b_selection_v1.json": (
        "94e962d5dd77067a9cf87d9d8910607421a5828d836f94faabd12e527f528374"
    ),
}
DECISION = {
    "primary": "exact_gains_minus_losses",
    "pairs": 32,
    "promising_min_net": 4,
    "promising_min_positive_groups": 3,
    "promising_min_family_net": 0,
    "no_observed_gain_max_net": 0,
    "otherwise": "inconclusive",
    "descriptive_only": True,
    "supplementary_train_holdout": False,
}


def select(assignments: list[dict[str, Any]], excluded: set[str]) -> dict[str, Any]:
    p.require(
        len({row["example_id"] for row in assignments}) == len(assignments)
        and len({row["leakage_group_id"] for row in assignments}) == len(assignments),
        "duplicate metadata identity",
    )

    def pool(stage: str, family: str, size: int) -> list[dict[str, Any]]:
        partition, role = (
            ("train", None) if stage == "train" else ("ml_development", "model_selection")
        )
        rows = sorted(
            (
                r
                for r in assignments
                if (r["partition"], r["development_role"], r["family"], r["predicate"])
                == (partition, role, family, PREDICATES[family])
                and r["leakage_group_id"] not in excluded
            ),
            key=lambda r: digest([VERSION, stage, "selection", r["leakage_group_id"]]),
        )
        p.require(len(rows) >= size, f"fresh {stage}/{family} quota shortfall")
        return rows[:size]

    def bind(row: dict[str, Any], stage: str, ordinal: int, shard: int) -> dict[str, Any]:
        group = row["leakage_group_id"]
        pairs = [
            [
                int(digest([VERSION, stage, phase, ordinal, group, sample])[:8], 16)
                for phase in ("prefix", "tail")
            ]
            for sample in range(G)
        ]
        return dict(row, gpu_index=shard, seed_pairs=pairs)

    train = {family: pool("train", family, TRAIN_UPDATES * 2) for family in PREDICATES}
    updates = [
        [
            bind(train[family][2 * step + shard], "train", step, shard)
            for family in PREDICATES
            for shard in range(2)
        ]
        for step in range(TRAIN_UPDATES)
    ]
    dev = [
        bind(row, "dev", index, index // 2)
        for family in PREDICATES
        for index, row in enumerate(pool("dev", family, DEV_PER_FAMILY))
    ]
    return dict(version=VERSION, train=updates, dev=dev, decision=DECISION)


def frozen_metadata() -> dict[str, Any]:
    from cmt_rl.dataset_sealed import _header

    manifest = _header(p.path(p.DATASET), prior.DATA_SHA, "sealed_ml")
    entries = {
        p.PRIOR: p.PRIOR_SHA,
        contracts.SELECTION["path"]: contracts.SELECTION["sha256"],
        difficulty.PREVIOUS: difficulty.PREVIOUS_SHA,
        DIFFICULTY: DIFFICULTY_SHA,
        **EVAL,
    }
    recorded = {name: prior.read(prior.pin(p.path(name), sha)) for name, sha in entries.items()}
    old16 = {r["leakage_group_id"] for batch in recorded[p.PRIOR]["train"] for r in batch}
    old64 = {
        r["leakage_group_id"]
        for batch in recorded[contracts.SELECTION["path"]]["train"]
        for r in batch
    }
    old6, old8 = (
        {r["leakage_group_id"] for r in recorded[name]["groups"]}
        for name in (difficulty.PREVIOUS, DIFFICULTY)
    )
    used_train = old16 | old64 | old6 | old8
    p.require(
        (len(old16), len(old64), len(old6), len(old8), len(used_train)) == (16, 64, 6, 8, 94),
        "exact disjoint previous TRAIN sets",
    )
    v1, v2, s2 = ({r["leakage_group_id"] for r in recorded[name]["entries"]} for name in EVAL)
    dev8 = {r["leakage_group_id"] for r in recorded[p.PRIOR]["dev"]}
    p.require(
        len(v1) == len(v2) == len(s2) == 32
        and not v1 & v2
        and s2 <= v1 | v2
        and len(dev8) == 8
        and dev8 <= s2,
        "exact prior evaluation inventory",
    )
    registry = {r.leakage_group_id for r in manifest.exclusion_registry.groups}
    excluded = used_train | v1 | v2 | s2 | dev8 | registry
    rows = [r.model_dump(mode="json") for r in manifest.assignments]
    stock = Counter(
        r["family"]
        for r in rows
        if (r["partition"], r["development_role"]) == ("ml_development", "model_selection")
        and r["predicate"] in PREDICATES.values()
        and r["leakage_group_id"] not in excluded
    )
    result = select(rows, excluded)
    result.update(
        dataset_sha256=prior.DATA_SHA,
        exclusion_inputs_sha256=entries,
        prior_train_exclusions=len(used_train),
        prior_dev_exclusions=len(v1 | v2 | s2 | dev8),
        legacy_exclusions=len(registry),
        eligible_dev_by_family=dict(stock),
        gpu_uuids=list(prior.GPU_UUIDS),
        update_seconds=UPDATE_SECONDS,
        soft_seconds=SOFT_SECONDS,
        hard_seconds=HARD_SECONDS,
    )
    return result


def freeze(out: Path) -> None:
    selection = frozen_metadata()
    base = prior.parent()
    prior.interpreter(base)
    profile_sha = base["inputs_sha256"][prior.PROFILE]
    prior.pin(p.path(prior.PROFILE), profile_sha)
    out.mkdir(mode=0o700)
    p.save(out / "selection.json", selection)
    p.save(
        out / "freeze.json",
        dict(
            stage="CPU_metadata_only",
            execution_authority=False,
            selection_sha256=file_sha(out / "selection.json"),
            runtime={
                "snapshot": base["snapshot"],
                "initial_adapter_sha256": base["initial_adapter_sha256"],
                "python": base["python"],
                "python_sha256": base["python_sha256"],
                "t14_profile_sha256": profile_sha,
                "reservation_protocol_sha256": DIFFICULTY_SHA,
            },
            source_sha256={
                str(path.relative_to(p.ROOT)): file_sha(path)
                for path in sorted(Path(__file__).parent.glob("*.py"))
            },
        ),
    )
