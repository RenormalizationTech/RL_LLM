"""Freeze exactly two P1 strata and independently grant generation and scoring."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from tools.student_feasibility import runtime_14b_r3 as native
from tools.student_rl14b.contracts import digest, file_sha
from tools.student_rlvr16 import contracts
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr16.preflight import packet
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as prior
from tools.student_rollout_screen.device import GPU_UUIDS

VERSION = "student14b-p1-reserved-difficulty-v1"
STRATA = ("p1_d3_extreme", "p1_d4_extreme")
PREVIOUS = "artifacts/student14b-rlvr16/train-rollout-screen-cpu.fr5qbZPk/frozen/protocol.json"
PREVIOUS_SHA = "3f5913f31a1d84baf09dfc6ed13166bbece15785eba8d2adfae1d0b8e1e91d5f"
ACTIVE_SECONDS = prior.ACTIVE_SECONDS
HARD_SECONDS = prior.HARD_SECONDS


def select(train: list[dict[str, Any]], excluded: set[str]) -> list[dict[str, Any]]:
    groups = []
    for stratum in STRATA:
        eligible = sorted(
            (
                x
                for x in train
                if x["partition"] == "train"
                and x["development_role"] is None
                and x["family"] == "p1"
                and x["predicate"] == stratum
                and x["leakage_group_id"] not in excluded
            ),
            key=lambda row: digest([VERSION, "selection", row["leakage_group_id"]]),
        )
        p.require(len(eligible) >= 4, f"TRAIN quota shortfall: {stratum}")
        for i, row in enumerate(eligible[:4]):
            group = row["leakage_group_id"]
            seed_pairs = [
                [int(digest([VERSION, phase, group, j])[:8], 16) for phase in ("prefix", "tail")]
                for j in range(4)
            ]
            groups.append(dict(row, gpu_uuid=GPU_UUIDS[i // 2], seed_pairs=seed_pairs))
    p.require(len({g["leakage_group_id"] for g in groups}) == 8, "distinct TRAIN groups")
    p.require(
        len({s for g in groups for pair in g["seed_pairs"] for s in pair}) == 64,
        "fixed distinct seeds",
    )
    return groups


def inputs() -> tuple[Any, list[dict[str, Any]], dict[str, int], dict[str, Any]]:
    from cmt_rl.dataset_sealed import _header, _selection

    previous = prior.read(prior.pin(p.path(PREVIOUS), PREVIOUS_SHA))
    p.require(prior.sources() == previous["sources"], "previous screen source changed")
    manifest = _header(p.path(p.DATASET), prior.DATA_SHA, "sealed_ml")
    _, train = _selection(manifest, "train", None)
    rl16, rl64 = [
        {
            x["leakage_group_id"]
            for batch in prior.read(prior.pin(p.path(name), sha))["train"]
            for x in batch
        }
        for name, sha in (
            (p.PRIOR, p.PRIOR_SHA),
            (contracts.SELECTION["path"], contracts.SELECTION["sha256"]),
        )
    ]
    old6 = {x["leakage_group_id"] for x in previous["groups"]}
    p.require(
        (len(rl16), len(rl64), len(old6)) == (16, 64, 6) and len(rl16 | rl64 | old6) == 86,
        "exact disjoint prior TRAIN group inventory",
    )
    legacy = {row.leakage_group_id for row in manifest.exclusion_registry.groups}
    groups = select([row.model_dump(mode="json") for row in train], rl16 | rl64 | old6 | legacy)
    return (
        manifest,
        groups,
        dict(prior_rlvr=80, prior_rollout=6, legacy_registry=len(legacy)),
        previous,
    )


def sources() -> dict[str, str]:
    return {
        str(path.relative_to(p.ROOT)): file_sha(path)
        for path in sorted(Path(__file__).resolve().parent.glob("*.py"))
    }


def freeze(out: Path) -> None:
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU freeze only")
    base = prior.parent()
    prior.interpreter(base)
    manifest, groups, exclusions, previous = inputs()
    tok = prior.tokenizer(base)
    marker = pairing.markers(tok)
    p.require(
        (marker.open_id, list(marker.close)) == (previous["open_id"], previous["close_ids"]),
        "exact previous reservation tokens",
    )
    public = prior.selected_rows(manifest, groups)
    thinking = prior.read(prior.pin(p.path(prior.THINKING), base["inputs_sha256"][prior.THINKING]))
    packets = {g["example_id"]: packet(public[g["example_id"]], g, tok, thinking) for g in groups}
    out.mkdir(mode=0o700)
    p.save(out / "public-packets.json", packets)
    p.save(
        out / "protocol.json",
        dict(
            version=VERSION,
            previous_protocol_sha256=PREVIOUS_SHA,
            groups=groups,
            exclusions=exclusions,
            draws=32,
            arm="reserved",
            sources=sources(),
            public_packets_sha256=file_sha(out / "public-packets.json"),
            output=str((out / "run").relative_to(p.ROOT)),
            optimizer=False,
            **{
                k: previous[k]
                for k in (
                    "initial_adapter",
                    "prefix_limit",
                    "cap",
                    "close_ids",
                    "open_id",
                    "settings",
                    "dataset_content_sha256",
                    "snapshot",
                    "active_seconds",
                    "hard_seconds",
                )
            },
        ),
    )
    for stage in ("generate", "score"):
        p.save(
            out / f"{stage}-grant.template.json",
            dict(
                version=VERSION,
                stage=stage,
                execution_authority=False,
                protocol_sha256=file_sha(out / "protocol.json"),
                review_sha256="PENDING",
                allow_gpu=False,
                allow_private_train=False,
                **(
                    {
                        k: "PENDING"
                        for k in (
                            "generation_grant_sha256",
                            "launcher_exit_sha256",
                            "shard_completion_sha256",
                        )
                    }
                    if stage == "score"
                    else {}
                ),
            ),
        )


def admit(grant_path: Path, stage: str) -> tuple[dict[str, Any], dict[str, Any]]:
    grant = prior.read(grant_path)
    p.require(
        grant["execution_authority"] is True
        and grant["stage"] == stage
        and grant["version"] == VERSION
        and grant["allow_gpu"] is (stage == "generate")
        and grant["allow_private_train"] is (stage == "score"),
        "separate reviewed grant",
    )
    folder = grant_path.parent
    spec = prior.read(prior.pin(folder / "protocol.json", grant["protocol_sha256"]))
    review = prior.read(prior.pin(folder / "protocol.accepted.json", grant["review_sha256"]))
    p.require(
        review.get("decision") == "ACCEPTED_exact_P1_reserved_difficulty_screen"
        and review.get("protocol_sha256") == grant["protocol_sha256"],
        "accepted protocol and source",
    )
    _, groups, exclusions, previous = inputs()
    p.require(
        spec["groups"] == groups
        and spec["exclusions"] == exclusions
        and spec["sources"] == sources()
        and spec["draws"] == 32
        and spec["optimizer"] is False
        and spec["arm"] == "reserved"
        and spec["version"] == VERSION
        and spec["previous_protocol_sha256"] == PREVIOUS_SHA
        and spec["output"] == str((folder / "run").relative_to(p.ROOT))
        and all(
            spec[k] == previous[k]
            for k in (
                "initial_adapter",
                "prefix_limit",
                "cap",
                "close_ids",
                "open_id",
                "settings",
                "dataset_content_sha256",
                "snapshot",
                "active_seconds",
                "hard_seconds",
            )
        ),
        "exact frozen reserved TRAIN scope and runtime",
    )
    base = prior.parent()
    prior.interpreter(base)
    prior.pin(p.path(prior.PROFILE), base["inputs_sha256"][prior.PROFILE])
    p.require(spec["settings"] == native.generation_settings("T14"), "native T14")
    return grant, spec
