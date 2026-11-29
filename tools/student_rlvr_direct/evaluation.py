"""Verify both matched modes before exact grading or reference access."""

from __future__ import annotations

import math

from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_holdout import evaluation as holdout
from tools.student_rlvr_reserved.trajectories import MARKERS
from tools.student_rollout_screen import protocol as prior
from tools.student_rollout_screen.runner import grade

from . import protocol

ARMS = ("a56", "final16")
MODES = ("thinking_on", "direct")
COUNTS = ("correct", "parsed", "completed", "truncated", "forced_close")


def keys(spec, gpu):
    return [key for key in holdout.keys(spec, "main", gpu) if key[0] in ARMS]


def get_packet(packets, arm, group):
    pack = holdout.get_packet(packets, arm, group)
    p.require(
        protocol.closed_prompt(pack["prompt_ids"]), "direct prompt starts with thinking closed"
    )
    return pack


def evidence(stage, spec, protocol_sha, grant_sha):
    return dict(
        stage=stage,
        cap=4096,
        protocol_sha256=protocol_sha,
        grant_sha256=grant_sha,
        initial_adapter_sha256=spec["initial_adapter_sha256"],
        final_adapter_sha256=spec["final_adapter_sha256"],
    )


def receipt_pins(folder, stage):
    out = folder / stage
    return dict(
        grant=file_sha(folder / f"{stage}.approved.json"),
        launch=file_sha(out / "launch.json"),
        launcher=file_sha(out / "launcher-exit.json"),
        completion={
            uuid: file_sha(out / f"gpu{i}/complete.json") for i, uuid in enumerate(prior.GPU_UUIDS)
        },
    )


def old_receipts():
    pins = protocol.PINS
    return dict(
        grant=pins["main.approved.json"],
        launch=pins["main/launch.json"],
        launcher=pins["main/launcher-exit.json"],
        completion={
            uuid: pins[f"main/gpu{i}/complete.json"] for i, uuid in enumerate(prior.GPU_UUIDS)
        },
    )


def verify_mode(folder, spec, packets, pins, mode):
    direct = mode == "direct"
    stage = "direct" if direct else "main"
    out = folder / stage
    p.require(set(pins) == {"grant", "launch", "launcher", "completion"}, "exact receipt pins")
    prior.pin(folder / f"{stage}.approved.json", pins["grant"])
    common = evidence(stage, spec, file_sha(folder / "protocol.json"), pins["grant"])
    launch = prior.read(prior.pin(out / "launch.json", pins["launch"]))
    p.require(
        all(launch[k] == v for k, v in common.items())
        and set(launch["workers"]) == set(prior.GPU_UUIDS)
        and launch["hard_seconds"] == (protocol.HARD if direct else spec["hard_seconds"][stage])
        and type(launch["start_ns"]) is int,
        "exact launched stage",
    )
    exit_path = prior.pin(out / "launcher-exit.json", pins["launcher"])
    p.require(
        prior.read(exit_path)
        == dict(**common, returncodes=dict.fromkeys(prior.GPU_UUIDS, 0), hard_timeout=[]),
        "both workers exited cleanly",
    )
    wall = (exit_path.stat().st_mtime_ns - launch["start_ns"]) / 1e9
    p.require(wall > 0, "positive observed stage wall time")
    p.require(set(pins["completion"]) == set(prior.GPU_UUIDS), "exact worker receipts")
    groups = {g["example_id"]: g for g in spec["groups"]}
    merged = {}
    for i, uuid in enumerate(prior.GPU_UUIDS):
        shard = out / f"gpu{i}"
        complete = prior.read(prior.pin(shard / "complete.json", pins["completion"][uuid]))
        slots = keys(spec, i) if direct else holdout.keys(spec, stage, i)
        names = [f"draw-{j:03d}.json" for j in range(len(slots))]
        p.require(
            len(slots) == (64 if direct else 80)
            and complete
            == dict(
                **common, gpu_uuid=uuid, draws=complete["draws"], optimizer_steps=0, backwards=0
            )
            and set(complete["draws"]) == set(names)
            and {f.name for f in shard.glob("draw-*.json")} == set(names),
            "exact fully saved output inventory",
        )
        for slot, name in zip(slots, names, strict=True):
            arm, eid, sample, *_ = slot
            if arm not in ARMS:
                continue
            row = prior.read(prior.pin(shard / name, complete["draws"][name]))
            fields = {"key", "draw", "elapsed_seconds"} if direct else {"key", "draw"}
            p.require(
                set(row) == fields
                and tuple(row["key"]) == slot
                and set(row["draw"]) == {"prefix", "tail"},
                "exact stored arm, group, slot and seeds",
            )
            elapsed = row.get("elapsed_seconds")
            if direct:
                p.require(
                    type(elapsed) is float and math.isfinite(elapsed) and 0 < elapsed <= wall,
                    "valid per-draw generation duration",
                )
            pack = (get_packet if direct else holdout.get_packet)(packets, arm, groups[eid])
            item = holdout.Draw(tuple(row["draw"]["prefix"]), tuple(row["draw"]["tail"]))
            sequence, forced = holdout.checked(
                item, tuple(pack["prompt_ids"]), 4096, spec["settings"]
            )
            key = arm, eid, sample
            p.require(key not in merged, "unique merged draw")
            sampled = item.prefix + item.tail
            merged[key] = (
                sequence,
                forced,
                sampled.count(MARKERS.open_id),
                sampled.count(MARKERS.close[0]),
                elapsed,
            )
    p.require(len(merged) == 128, "exact 128 matched draws")
    return merged, wall


def compare(groups, before, after):
    deltas = [
        after[g["example_id"], i]["correct"] - before[g["example_id"], i]["correct"]
        for g in groups
        for i in range(2)
    ]
    return dict(
        groups=len(groups),
        pairs=len(deltas),
        gains=deltas.count(1),
        losses=deltas.count(-1),
        net=sum(deltas),
        group_deltas=[a + b for a, b in zip(deltas[::2], deltas[1::2], strict=True)],
    )


def summarize(rows):
    lengths = [r["length"] for r in rows]
    elapsed = [r["elapsed_seconds"] for r in rows if r["elapsed_seconds"] is not None]

    def describe(values):
        return dict(
            total=sum(values), mean=sum(values) / len(values), min=min(values), max=max(values)
        )

    return dict(
        **{k: sum(r[k] for r in rows) for k in COUNTS},
        draws=len(rows),
        generated_tokens=describe(lengths),
        sampled_tokens=describe([r["length"] - 2 * r["forced_close"] for r in rows]),
        generated_open_think_tokens=sum(r["open_markers"] for r in rows),
        draws_with_generated_open_think=sum(r["open_markers"] > 0 for r in rows),
        generated_close_think_tokens=sum(r["close_markers"] for r in rows),
        draws_with_generated_close_think=sum(r["close_markers"] > 0 for r in rows),
        generation_seconds=describe(elapsed) if elapsed else None,
    )


def reduce(spec, scored, accepted, walls):
    panels = {}
    for family in ("p1", "normal_order", "all"):
        groups = [g for g in spec["groups"] if family in (g["family"], "all")]
        arms = {}
        uplifts = {}
        for mode in MODES:
            arms[mode] = {
                arm: summarize(
                    [scored[mode][arm][g["example_id"], i] for g in groups for i in range(2)]
                )
                for arm in ARMS
            }
            uplifts[mode] = compare(groups, scored[mode]["a56"], scored[mode]["final16"])
        if family != "all":
            for arm, observed in arms["thinking_on"].items():
                expected = accepted["arms"]["main"][family][arm]
                p.require(
                    {k: observed[k] for k in expected} == expected, "accepted regrade arm totals"
                )
            name = "p1" if family == "p1" else "normal"
            p.require(
                uplifts["thinking_on"] == accepted["main"][f"{name}_final16_minus_a56"],
                "accepted regrade paired uplift",
            )
        on, direct = (uplifts[m] for m in MODES)
        panels[family] = dict(
            arms=arms,
            final16_minus_a56=uplifts,
            direct_minus_thinking_on={
                arm: compare(groups, scored["thinking_on"][arm], scored["direct"][arm])
                for arm in ARMS
            },
            direct_minus_thinking_on_uplift=dict(
                net=direct["net"] - on["net"],
                group_deltas=[
                    b - a for a, b in zip(on["group_deltas"], direct["group_deltas"], strict=True)
                ],
            ),
        )
    return dict(
        status="complete_descriptive_only",
        families=panels,
        draws_per_mode=128,
        wall_seconds=dict(thinking_on_main_including_format=walls[0], direct=walls[1]),
    )


def score_verified(folder, spec, pins, packets, selected_refs, tokenizer):
    old, old_packets, accepted = protocol.accepted()
    on, on_wall = verify_mode(p.path(protocol.OLD), old, old_packets, old_receipts(), "thinking_on")
    off, off_wall = verify_mode(folder, spec, packets, pins, "direct")
    p.require(on.keys() == off.keys(), "exact same paired draw slots")
    groups = {g["example_id"]: g for g in spec["groups"]}
    refs = selected_refs()
    p.require(set(refs) == set(groups) and len(groups) == 32, "exact selected TRAIN references")
    scored = {}
    for mode, draws in zip(MODES, (on, off), strict=True):
        scored[mode] = {arm: {} for arm in ARMS}
        for (arm, eid, i), (seq, forced, opens, closes, elapsed) in draws.items():
            scored[mode][arm][eid, i] = dict(
                grade(refs[eid], groups[eid], i, seq, f"{mode}-{arm}", tokenizer, spec["settings"]),
                forced_close=forced,
                open_markers=opens,
                close_markers=closes,
                elapsed_seconds=elapsed,
            )
    return reduce(spec, scored, accepted, (on_wall, off_wall))
