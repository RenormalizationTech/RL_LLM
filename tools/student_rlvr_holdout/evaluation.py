"""Fixed reserved generation, exact shard binding, and aggregate-only paired reduction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.student_feasibility import runtime_14b_r3 as native
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_holdout import protocol
from tools.student_rlvr_reserved.trajectories import MARKERS
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as prior
from tools.student_rollout_screen.runner import grade


@dataclass(frozen=True)
class Draw:
    prefix: tuple[int, ...]
    tail: tuple[int, ...] = ()


def generate(prompt: tuple[int, ...], seed: int, tail_seed: int, cap: int, draw: Callable) -> Draw:
    prefix = draw(prompt, cap - protocol.RESERVE, seed)
    pairing.checked(prefix, cap - protocol.RESERVE)
    if prefix[-1] in pairing.EOS:
        return Draw(prefix)
    close = MARKERS.close if pairing.open_at_split(prompt, prefix, MARKERS) else ()
    tail = draw(prompt + prefix + close, protocol.RESERVE - len(close), tail_seed)
    pairing.checked(tail, protocol.RESERVE - len(close))
    return Draw(prefix, tail)


def checked(draw: Draw, prompt: tuple[int, ...], cap: int, settings: dict[str, Any]):
    prefix = draw.prefix
    pairing.checked(prefix, cap - protocol.RESERVE)
    if prefix[-1] in pairing.EOS:
        p.require(not draw.tail, "early EOS has no tail")
        return prefix, False
    close = MARKERS.close if pairing.open_at_split(prompt, prefix, MARKERS) else ()
    pairing.checked(draw.tail, protocol.RESERVE - len(close))
    seq = prefix + close + draw.tail
    native.completion_ids(list(seq), dict(settings, max_new_tokens=cap))
    return seq, bool(close)


def keys(spec: dict[str, Any], stage: str, gpu: int) -> list[tuple[str, str, int, int, int]]:
    groups = [g for g in spec["groups"] if g["gpu_index"] == gpu]
    arms = ("a56", "format", "final16") if stage == "main" else ("a56", "final16")
    return [
        (arm, g["example_id"], sample, seed, tail)
        for arm in arms
        for g in groups
        if (arm != "format" or g["family"] == "normal_order")
        and (stage == "main" or g["diagnostic"])
        for sample, (seed, tail) in enumerate(g["seed_pairs"])
    ]


def get_packet(packets: dict[str, Any], arm: str, group: dict[str, Any]) -> dict[str, Any]:
    import hashlib

    eid = group["example_id"]
    ordinary = packets["ordinary"][eid]
    pack = packets["format_only"][eid] if arm == "format" else ordinary
    suffix = "\n" + protocol.CONTROL if arm == "format" else ""
    p.require(
        all(
            pack[field] == group[field]
            for field in ("example_id", "leakage_group_id", "family", "partition")
        )
        and group["partition"] == "train"
        and group["development_role"] is None
        and (arm != "format" or group["family"] == "normal_order")
        and pack["public_prompt"] == ordinary["public_prompt"] + suffix
        and hashlib.sha256(pack["public_prompt"].encode()).hexdigest()
        == pack["public_prompt_sha256"]
        and bool(pack["prompt_ids"]),
        "exact public holdout packet and format-only suffix",
    )
    return pack


def verify(
    folder: Path,
    spec: dict[str, Any],
    pins: dict[str, Any],
    packets: dict[str, Any],
) -> dict[tuple[str, str, str, int], tuple[tuple[int, ...], bool]]:
    p.require(set(pins) == set(protocol.CAP), "both stage receipts")
    groups = {g["example_id"]: g for g in spec["groups"]}
    merged = {}
    for stage, cap in protocol.CAP.items():
        pin = pins[stage]
        out = folder / stage
        common = dict(
            stage=stage,
            cap=cap,
            grant_sha256=pin["grant"],
            protocol_sha256=file_sha(folder / "protocol.json"),
            initial_adapter_sha256=spec["initial_adapter_sha256"],
            final_adapter_sha256=spec["final_adapter_sha256"],
        )
        exit_ = prior.read(prior.pin(out / "launcher-exit.json", pin["launcher"]))
        p.require(
            exit_ == dict(**common, returncodes=dict.fromkeys(prior.GPU_UUIDS, 0), hard_timeout=[]),
            "both workers exited cleanly",
        )
        p.require(set(pin["completion"]) == set(prior.GPU_UUIDS), "exact completion receipts")
        for gpu, uuid in enumerate(prior.GPU_UUIDS):
            shard = out / f"gpu{gpu}"
            complete = prior.read(prior.pin(shard / "complete.json", pin["completion"][uuid]))
            expected = keys(spec, stage, gpu)
            names = [f"draw-{i:03d}.json" for i in range(len(expected))]
            p.require(
                len(expected) == spec["output_counts"][stage] // 2
                and complete
                == dict(
                    **common, gpu_uuid=uuid, draws=complete["draws"], optimizer_steps=0, backwards=0
                )
                and set(complete["draws"]) == set(names)
                and {f.name for f in shard.glob("draw-*.json")} == set(names),
                "exact complete draw shard",
            )
            for key, name in zip(expected, names, strict=True):
                row = prior.read(prior.pin(shard / name, complete["draws"][name]))
                p.require(
                    tuple(row["key"]) == key and set(row["draw"]) == {"prefix", "tail"},
                    "exact stored arm, group, slot and seeds",
                )
                arm, eid, sample, *_ = key
                combined_key = stage, arm, eid, sample
                p.require(combined_key not in merged, "unique draw")
                pack = get_packet(packets, arm, groups[eid])
                item = Draw(tuple(row["draw"]["prefix"]), tuple(row["draw"]["tail"]))
                merged[combined_key] = checked(
                    item, tuple(pack["prompt_ids"]), cap, spec["settings"]
                )
    p.require(len(merged) == sum(spec["output_counts"].values()), "exact full output barrier")
    return merged


def reduce(
    spec: dict[str, Any], scored: dict[tuple[str, str, str, int], dict[str, Any]]
) -> dict[str, Any]:
    def against(groups, before, after):
        panel = [
            (scored[*before, g["example_id"], i], scored[*after, g["example_id"], i])
            for g in groups
            for i in range(2)
        ]
        deltas = [b["correct"] - a["correct"] for a, b in panel]
        return dict(
            groups=len(groups),
            pairs=len(panel),
            gains=deltas.count(1),
            losses=deltas.count(-1),
            net=sum(deltas),
            group_deltas=[deltas[i] + deltas[i + 1] for i in range(0, len(deltas), 2)],
        )

    def arm_panel(stage, family, arm):
        groups = [
            g
            for g in spec["groups"]
            if g["family"] == family and (stage == "main" or g["diagnostic"])
        ]
        rows = [scored[stage, arm, g["example_id"], i] for g in groups for i in range(2)]
        return {
            key: sum(r[key] for r in rows)
            for key in ("correct", "parsed", "completed", "truncated", "forced_close")
        } | {"draws": len(rows)}

    p1 = [g for g in spec["groups"] if g["family"] == "p1"]
    normal = [g for g in spec["groups"] if g["family"] == "normal_order"]
    diagnostic = [g for g in p1 if g["diagnostic"]]
    a56, final, fmt = ("main", "a56"), ("main", "final16"), ("main", "format")
    da56, dfinal = ("diagnostic", "a56"), ("diagnostic", "final16")
    return dict(
        status="complete_descriptive_only",
        main=dict(
            p1_final16_minus_a56=against(p1, a56, final),
            normal_final16_minus_a56=against(normal, a56, final),
            normal_final16_minus_format=against(normal, fmt, final),
            normal_format_minus_a56=against(normal, a56, fmt),
        ),
        diagnostic=dict(
            a56_8192_minus_4096=against(diagnostic, a56, da56),
            final16_8192_minus_4096=against(diagnostic, final, dfinal),
            adapter_gap_4096=against(diagnostic, a56, final),
            adapter_gap_8192=against(diagnostic, da56, dfinal),
        ),
        arms={
            "main": {
                family: {arm: arm_panel("main", family, arm) for arm in arms}
                for family, arms in (
                    ("p1", ("a56", "final16")),
                    ("normal_order", ("a56", "format", "final16")),
                )
            },
            "diagnostic": {
                "p1": {arm: arm_panel("diagnostic", "p1", arm) for arm in ("a56", "final16")}
            },
        },
    )


def score_verified(
    folder: Path,
    spec: dict[str, Any],
    pins: dict[str, Any],
    packets: dict[str, Any],
    selected_refs: Callable[[], dict[str, Any]],
    tokenizer: Any,
) -> dict[str, Any]:
    draws = verify(folder, spec, pins, packets)
    refs = selected_refs()
    groups = {g["example_id"]: g for g in spec["groups"]}
    p.require(set(refs) == set(groups), "exact 32 selected TRAIN references")
    scores = {}
    for key, (seq, forced) in draws.items():
        stage, arm, eid, sample = key
        settings = dict(spec["settings"], max_new_tokens=protocol.CAP[stage])
        scores[key] = dict(
            grade(refs[eid], groups[eid], sample, seq, f"{stage}-{arm}", tokenizer, settings),
            forced_close=forced,
        )
    return reduce(spec, scores)
