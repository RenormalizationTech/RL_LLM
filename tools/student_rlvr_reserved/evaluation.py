"""Matched final16 versus a56 dev8 scoring and the frozen descriptive decision."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tools.student_p1_difficulty import runner as reserved
from tools.student_rl14b import runtime
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_reserved import selection
from tools.student_rlvr_reserved.trajectories import MARKERS
from tools.student_rollout_screen import protocol as prior
from tools.student_rollout_screen.runner import grade

ARMS = ("a56", "final16")


def check_dev_packet(group: dict[str, Any], packet: dict[str, Any]) -> None:
    p.require(
        (group["partition"], group["development_role"]) == ("ml_development", "model_selection")
        and all(
            packet[key] == group[key]
            for key in (
                "example_id",
                "leakage_group_id",
                "family",
                "partition",
                "development_role",
            )
        )
        and hashlib.sha256(packet["public_prompt"].encode()).hexdigest()
        == packet["public_prompt_sha256"],
        "exact dev packet family, group, role and prompt",
    )


def verify_outputs(
    root: Path,
    dev: list[dict[str, Any]],
    packets: dict[str, dict[str, Any]],
    spec: dict[str, Any],
    selection_sha256: str,
    final_adapter_sha256: str,
    pins: dict[str, dict[str, Any]],
) -> dict[str, dict[tuple[str, int], tuple[int, ...]]]:
    """Read only output evidence. A caller must pass this gate before loading references."""
    p.require(
        len(dev) == 8
        and Counter(row["family"] for row in dev) == dict.fromkeys(selection.PREDICATES, 4)
        and len({row["leakage_group_id"] for row in dev}) == 8
        and all(
            (row["partition"], row["development_role"]) == ("ml_development", "model_selection")
            and row["predicate"] == selection.PREDICATES[row["family"]]
            for row in dev
        ),
        "exact fresh model-selection dev8",
    )
    p.require(
        (spec["open_id"], spec["close_ids"]) == (MARKERS.open_id, list(MARKERS.close))
        and spec["settings"] == reserved.native.generation_settings("T14"),
        "same T14 reservations",
    )
    p.require(set(pins) == set(ARMS), "both evaluation arms")
    p.require(set(packets) == {row["example_id"] for row in dev}, "exact eight dev packets")
    for group in dev:
        check_dev_packet(group, packets[group["example_id"]])
    result = {}
    for arm, adapter in zip(ARMS, (runtime.INITIAL, final_adapter_sha256), strict=True):
        arm_dir = root / arm
        p.require(set(pins[arm]["completion"]) == set(prior.GPU_UUIDS), "exact GPU exit pins")
        exit_body = prior.read(prior.pin(arm_dir / "launcher-exit.json", pins[arm]["launcher"]))
        p.require(
            exit_body
            == dict(
                returncodes=dict.fromkeys(prior.GPU_UUIDS, 0),
                hard_timeout=[],
                selection_sha256=selection_sha256,
                adapter_sha256=adapter,
                arm=arm,
                grant_sha256=pins[arm]["grant"],
            ),
            "both GPU workers exited cleanly",
        )
        draws = {}
        for index, uuid in enumerate(prior.GPU_UUIDS):
            shard = arm_dir / f"gpu{index}"
            complete = prior.read(prior.pin(shard / "complete.json", pins[arm]["completion"][uuid]))
            groups = [row for row in dev if row["gpu_index"] == index]
            want = [
                (row["example_id"], i, *pair)
                for row in groups
                for i, pair in enumerate(row["seed_pairs"])
            ]
            names = [f"draw-{i:02d}.json" for i in range(16)]
            p.require(
                len(want) == 16
                and Counter(row["family"] for row in groups)
                == dict.fromkeys(selection.PREDICATES, 2)
                and complete
                == dict(
                    arm=arm,
                    adapter_sha256=adapter,
                    selection_sha256=selection_sha256,
                    gpu_uuid=uuid,
                    grant_sha256=pins[arm]["grant"],
                    draws=complete["draws"],
                    optimizer_steps=0,
                    backwards=0,
                )
                and set(complete["draws"]) == set(names)
                and {path.name for path in shard.glob("draw-*.json")} == set(names),
                "exact complete eval shard",
            )
            for name, key in zip(names, want, strict=True):
                row = prior.read(prior.pin(shard / name, complete["draws"][name]))
                p.require(tuple(row["key"]) == key, "exact paired eval seed and slot")
                eid, sample, *_ = key
                packet = packets[eid]
                p.require(set(row["draw"]) == {"prefix", "tail"}, "exact reserved-only draw")
                item = reserved.Draw(tuple(row["draw"]["prefix"]), tuple(row["draw"]["tail"]))
                p.require((eid, sample) not in draws, "duplicate eval slot")
                draws[eid, sample] = reserved.sequence(item, tuple(packet["prompt_ids"]), spec)
        p.require(len(draws) == 32, "all 32 evaluation outputs")
        result[arm] = draws
    p.require(result[ARMS[0]].keys() == result[ARMS[1]].keys(), "exact paired evaluation outputs")
    return result


def reduce_paired(
    dev: list[dict[str, Any]],
    scored: dict[str, dict[tuple[str, int], dict[str, Any]]],
) -> dict[str, Any]:
    expected = {(group["example_id"], sample) for group in dev for sample in range(4)}
    p.require(
        len(dev) == 8
        and len(expected) == 32
        and Counter(g["family"] for g in dev) == dict.fromkeys(selection.PREDICATES, 4)
        and set(scored) == set(ARMS)
        and all(set(arm) == expected for arm in scored.values()),
        "exact32 graded pairs",
    )

    def panel(groups: list[dict[str, Any]]) -> dict[str, Any]:
        paired = [
            (scored["a56"][g["example_id"], sample], scored["final16"][g["example_id"], sample])
            for g in groups
            for sample in range(4)
        ]
        p.require(
            all(
                type(r["correct"]) is int
                and r["correct"] in (0, 1)
                and all(type(r[key]) is bool for key in ("parsed", "completed", "truncated"))
                and r["completed"] is not r["truncated"]
                for pair in paired
                for r in pair
            ),
            "resolved typed binary scores",
        )
        deltas = [after["correct"] - before["correct"] for before, after in paired]
        group_deltas = [sum(deltas[i : i + 4]) for i in range(0, len(deltas), 4)]
        return dict(
            pairs=len(paired),
            gains=deltas.count(1),
            losses=deltas.count(-1),
            net=sum(deltas),
            positive_groups=sum(value > 0 for value in group_deltas),
            group_deltas=group_deltas,
            group_delta_distribution={str(i): group_deltas.count(i) for i in range(-4, 5)},
            **{
                arm: {
                    key: sum(pair[index][key] for pair in paired)
                    for key in ("correct", "parsed", "completed", "truncated")
                }
                for index, arm in enumerate(ARMS)
            },
        )

    overall = panel(dev)
    families = {
        family: panel([g for g in dev if g["family"] == family]) for family in selection.PREDICATES
    }
    rule = selection.DECISION
    if overall["net"] <= rule["no_observed_gain_max_net"]:
        verdict = "no_observed_gain"
    elif (
        overall["net"] >= rule["promising_min_net"]
        and overall["positive_groups"] >= rule["promising_min_positive_groups"]
        and all(f["net"] >= rule["promising_min_family_net"] for f in families.values())
    ):
        verdict = "promising_for_replication"
    else:
        verdict = "inconclusive"
    return dict(verdict=verdict, descriptive_only=True, all=overall, families=families)


def score_verified(
    root: Path,
    dev: list[dict[str, Any]],
    packets: dict[str, dict[str, Any]],
    spec: dict[str, Any],
    selection_sha256: str,
    final_adapter_sha256: str,
    pins: dict[str, dict[str, Any]],
    load_selected: Callable[[], dict[str, Any]],
    tokenizer: Any,
) -> dict[str, Any]:
    """The future separately granted selected-dev loader is called only after the full gate."""
    draws = verify_outputs(root, dev, packets, spec, selection_sha256, final_adapter_sha256, pins)
    references = load_selected()
    groups = {row["example_id"]: row for row in dev}
    p.require(set(references) == set(groups), "exact eight selected dev references")
    scores = {
        arm: {
            (eid, sample): grade(
                references[eid], groups[eid], sample, tokens, arm, tokenizer, spec["settings"]
            )
            for (eid, sample), tokens in draws[arm].items()
        }
        for arm in ARMS
    }
    return reduce_paired(dev, scores)
