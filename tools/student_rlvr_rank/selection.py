"""Frozen matched rank design and metadata-only group selection."""

from tools.student_rl14b.contracts import digest
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_direct import protocol as direct
from tools.student_rlvr_reserved import admission
from tools.student_rollout_screen import protocol as prior

VERSION = "student14b-direct-normal-rank-v1"
RANKS = (8, 32)
UPDATES = 120
K, G = 4, 4
HOLDOUT, TRAIN_POOL, HOLDOUT_DRAWS = 32, 96, 8
EPOCH_UPDATES, MIDPOINT = 24, 48
TRAIN_G = ("train-r8", "train-r32")
EVAL_G = ("eval-a56", "eval-r8", "eval-r32")
STAGES = TRAIN_G + EVAL_G + ("score",)
PREDICATE = ("train", None, "normal_order", "normal_ordinary")
EXCLUSION = direct.OLD + "/training-exclusion.json"
EXCLUSION_SHA = "aa7da4a216b46e01a8165bb276500a07cf068e18df0c1e57bc458d8ad620459f"
TRAIN_HARD = 12 * 3600
TRAIN_SOFT = TRAIN_HARD - 900
EVAL_SOFT, EVAL_HARD = 5 * 3600 + 2700, 6 * 3600
UPDATE_SECONDS = 7200
INIT_SEED = 20261121
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


def choose(rows, excluded):
    p.require(
        len({r["leakage_group_id"] for r in rows}) == len(rows)
        and len({r["example_id"] for r in rows}) == len(rows),
        "unique dataset identities",
    )

    def order(group, phase, index=0):
        return digest([VERSION, phase, index, group["leakage_group_id"]]), group["leakage_group_id"]

    def bind(row, stage, ordinal, gpu):
        pairs = [
            [
                int(digest([VERSION, stage, space, ordinal, row["leakage_group_id"], slot])[:8], 16)
                for space in ("prefix", "tail")
            ]
            for slot in range(G if stage == "train" else HOLDOUT_DRAWS)
        ]
        return dict(row, gpu_index=gpu, seed_pairs=pairs)

    eligible = sorted(
        (
            r
            for r in rows
            if tuple(r[k] for k in ("partition", "development_role", "family", "predicate"))
            == PREDICATE
            and r["leakage_group_id"] not in excluded
        ),
        key=lambda r: order(r, "holdout"),
    )
    p.require(len(eligible) >= HOLDOUT + TRAIN_POOL, "insufficient fresh ordinary NORMAL stock")
    holdout = [bind(row, "holdout", i, i % 2) for i, row in enumerate(eligible[:HOLDOUT])]
    pool = sorted(eligible[HOLDOUT:], key=lambda r: order(r, "train_pool"))[:TRAIN_POOL]
    positions = UPDATES * K
    epochs = []
    for epoch in range((positions + TRAIN_POOL - 1) // TRAIN_POOL):
        remaining = positions - epoch * TRAIN_POOL
        epochs.append(sorted(pool, key=lambda r: order(r, "epoch", epoch))[:remaining])
    stream = [row for epoch in epochs for row in epoch]
    p.require(
        len(stream) == positions and [len(e) for e in epochs] == [K * EPOCH_UPDATES] * 5,
        "whole K4 updates within epochs",
    )
    train = [
        [
            bind(row, "train", index, slot % 2)
            for slot, row in enumerate(stream[K * index : K * (index + 1)])
        ]
        for index in range(UPDATES)
    ]
    return dict(
        version=VERSION,
        eligible=len(eligible),
        train=train,
        holdout=holdout,
        pool_size=TRAIN_POOL,
        epoch_sizes=[len(e) for e in epochs],
        unused=len(eligible) - HOLDOUT - TRAIN_POOL,
    )


def metadata():
    manifest = admission.header()
    pilot = prior.read(prior.pin(p.path(admission.OLD_SELECTION), admission.OLD_SELECTION_SHA))
    prior_holdout = prior.read(prior.pin(p.path(EXCLUSION), EXCLUSION_SHA))
    p.require(
        prior_holdout["eligible_for_future_training"] is False
        and prior_holdout["dataset_sha256"] == prior.DATA_SHA
        and len(set(prior_holdout["leakage_group_ids"])) == 32,
        "permanent holdout exclusion",
    )
    exclusions = set(prior_holdout["leakage_group_ids"])
    exclusions.update(row.leakage_group_id for row in manifest.exclusion_registry.groups)
    inputs = {
        admission.OLD_SELECTION: admission.OLD_SELECTION_SHA,
        EXCLUSION: EXCLUSION_SHA,
        **pilot["exclusion_inputs_sha256"],
    }
    for path, sha in inputs.items():
        body = prior.read(prior.pin(p.path(path), sha))
        exclusions.update(
            g["leakage_group_id"] for key in ("entries", "groups", "dev") for g in body.get(key, ())
        )
        exclusions.update(g["leakage_group_id"] for batch in body.get("train", ()) for g in batch)
    selected = choose([r.model_dump(mode="json") for r in manifest.assignments], exclusions)
    selected.update(
        dataset_sha256=prior.DATA_SHA,
        exclusion_inputs_sha256=inputs,
        gpu_uuids=list(prior.GPU_UUIDS),
    )
    return manifest, selected


def unique_groups(schedule):
    return list({g["example_id"]: g for batch in schedule for g in batch}.values())
