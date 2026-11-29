"""New exact live-RLVR grant and frozen input checks; no data is opened at import."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from tools.student_feasibility import runtime_14b_r3 as accepted
from tools.student_rl14b import runtime as core
from tools.student_rl14b.contracts import FAMILIES, Meta, canonical, digest, file_sha

VERSION = "student14b-RLVR-pilot-grant-v1"
ACCEPTANCE = "results/reviews/student14b_RL_L0_source_acceptance_v2.json"
ADOPTION = "results/reviews/student14b_RL_runtime_profile_adoption_v1.json"
FIXED_ACCEPTED = {
    ACCEPTANCE: "d7341c314988ce18eb9ce6c5bc6b0ec8bd7199b45bf61f6bf271d5de26e63c70",
    ADOPTION: "18569276fcd77d2e2df6ac6f67b8f69ca2e4fbbc22cf1f3bcc9157a5e3398c78",
}


def validate_inputs(
    selection: dict[str, Any], packets: list[dict[str, Any]], report: dict[str, Any]
) -> tuple[tuple[Meta, ...], ...]:
    """Structural binding only; loader later checks actual TRAIN membership/prompt."""
    train = tuple(
        tuple(Meta(**{**r, "seeds": tuple(r["seeds"])}) for r in g) for g in selection["train"]
    )
    if len(train) != 4 or any(tuple(r.family for r in g) != FAMILIES for g in train):
        raise ValueError("exact4 updates with2P1/1SW/1normal")
    rows = [r for g in train for r in g]
    if (
        len(rows) != 16
        or len({r.example_id for r in rows}) != 16
        or len({r.leakage_group_id for r in rows}) != 16
    ):
        raise ValueError("16 distinct original TRAIN groups")
    if any(r.partition != "train" or r.development_role is not None for r in rows):
        raise ValueError("TRAIN only, no development training")
    if (
        selection.get("framework_gradient_accumulation_steps") != 1
        or selection.get("manual_backwards_per_update") != 16
    ):
        raise ValueError("framework1 /16 manual B1 backwards")
    if len(packets) != 16 or len({p["example_id"] for p in packets}) != 16:
        raise ValueError("exact16 public/token packets")
    byid = {p["example_id"]: p for p in packets}
    if set(byid) != {r.example_id for r in rows}:
        raise ValueError("frozen public/token IDs")
    for r in rows:
        p = byid[r.example_id]
        if (p["leakage_group_id"], p["family"], p["partition"]) != (
            r.leakage_group_id,
            r.family,
            "train",
        ):
            raise ValueError("public metadata binding")
        ids = p["prompt_ids"]
        if not ids or any(type(t) is not int or not 0 <= t < 151936 for t in ids):
            raise ValueError("T14 untruncated prompt token IDs")
        import hashlib

        if hashlib.sha256(p["public_prompt"].encode()).hexdigest() != p["public_prompt_sha256"]:
            raise ValueError("public prompt bytes/hash")
    if (report.get("status"), report.get("partition"), report.get("max_new_tokens")) != (
        "complete_train_public_preflight",
        "train",
        4096,
    ):
        raise ValueError("completed TRAIN public preflight")
    if report["prompt_max"] != max(len(p["prompt_ids"]) for p in packets) or report[
        "prompt_min"
    ] != min(len(p["prompt_ids"]) for p in packets):
        raise ValueError("actual TRAIN prompt geometry")
    return train


def required_sources() -> tuple[Path, ...]:
    return core.source_paths() + tuple(
        sorted((core.ROOT / "tools/student_rl14b_live").glob("*.py"))
    )


def validate_grant(
    value: dict[str, Any],
    output: Path,
    *,
    root: Path = core.ROOT,
    required: tuple[Path, ...] | None = None,
) -> None:
    if sys.flags.optimize or value.get("version") != VERSION or value.get("stage") != "rlvr_pilot":
        raise ValueError("new RLVR-only exact grant required; no legacy grant")
    if any(k in value for k in ("upstream_t7_passed", "t7_acceptance_record")):
        raise ValueError("no legacy T7 pass laundering")
    expected = dict(
        branch="rlvr",
        updates=4,
        groups_per_update=4,
        samples_per_group=4,
        max_new_tokens=4096,
        initial_adapter_sha256=core.INITIAL,
        training_partition="train",
        training_development_role=None,
        allow_gpu=True,
        allow_model_load=True,
        allow_train_public=True,
        allow_private_references=True,
        allow_live_judge=False,
        allow_rlaif=False,
        output=str(output.resolve()),
        gpu_uuid="GPU-aa216da4-ec97-3a00-c0e0-1d658433b27e",
    )
    if any(value.get(k) != v or type(value.get(k)) is not type(v) for k, v in expected.items()):
        raise ValueError("fixed RLVR scope/caps/role/resource profile")
    pins = value["inputs_sha256"]
    for name, sha in core.FIXED.items():
        if pins.get(name) != sha:
            raise ValueError("protocol and clarification pins")
    for path in (
        required_sources() + core.input_paths() + (root / ACCEPTANCE, root / ADOPTION)
        if required is None
        else required
    ):
        relative = str(path.relative_to(root))
        if pins.get(relative) != file_sha(path):
            raise ValueError("complete source/evidence pins")
    if required is None:
        for name, sha in accepted.FROZEN_INPUTS.items():
            if pins.get("results/reviews/" + name) != sha:
                raise ValueError("unchanged T14/S0/cache/decode evidence required")
        for name, sha in FIXED_ACCEPTED.items():
            if pins.get(name) != sha:
                raise ValueError("accepted L0/runtime adoption identity")
        prior = json.loads((root / ACCEPTANCE).read_bytes())
        for name, sha in prior["source_sha256"].items():
            if file_sha(root / name) != sha:
                raise ValueError("accepted L0 source/test bytes must remain unchanged")
        protocol = json.loads((root / core.PROTOCOL).read_bytes())
        for name, sha in protocol["normative_plan_sha256"].items():
            if pins.get(name) != sha:
                raise ValueError("all normative plan/addendum pins required")
    for name, sha in pins.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or file_sha(path) != sha:
            raise ValueError("exact pinned input mismatch")
    for field in (
        "selection",
        "public_tokens",
        "preflight",
        "l1_report",
        "l1_freeze",
        "l1_acceptance",
    ):
        entry = value[field]
        if pins.get(entry["path"]) != entry["sha256"]:
            raise ValueError("required stage artifact pin")
    pre = json.loads((root / value["preflight"]["path"]).read_bytes())
    if (
        pre.get("selection_sha256") != value["selection"]["sha256"]
        or pre.get("public_tokens_sha256") != value["public_tokens"]["sha256"]
    ):
        raise ValueError("preflight selection/packet binding")
    l1 = json.loads((root / value["l1_report"]["path"]).read_bytes())
    if (
        l1.get("status"),
        l1.get("memory_decision"),
        l1.get("real_updates"),
        l1.get("replay_actions"),
        l1.get("total_optimizer_steps"),
    ) != ("L1_passed", "passed", 2, 1, 3):
        raise ValueError("accepted positive L1 mechanics/memory prerequisite")
    if (
        l1.get("initial_adapter_sha256") != core.INITIAL
        or l1.get("synthetic_adapter_ineligible_for_pilot_initialization") is not True
    ):
        raise ValueError("L1 exact initial identity and synthetic adapter separation")
    freeze = json.loads((root / value["l1_freeze"]["path"]).read_bytes())
    l1grant = freeze["grant"]
    if (
        freeze.get("stage") != "L1_optimizer_smoke"
        or l1grant.get("initial_adapter_sha256") != core.INITIAL
    ):
        raise ValueError("L1 source/runtime freeze and initial identity")
    for prior_field, current_field in (
        ("train_selection", "selection"),
        ("train_preflight", "preflight"),
    ):
        if l1grant[prior_field]["sha256"] != value[current_field]["sha256"]:
            raise ValueError("positive L1 must use exactly this frozen TRAIN geometry/selection")
    if (
        l1grant.get("protocol_sha256") != core.FIXED[core.PROTOCOL]
        or l1grant.get("clarification_sha256") != core.FIXED[core.CLARIFICATION]
    ):
        raise ValueError("L1 scientific protocol identity")
    approval = json.loads((root / value["l1_acceptance"]["path"]).read_bytes())
    if (
        approval.get("version") != "student14b-RL-L1-acceptance-v1"
        or approval.get("decision") != "ACCEPTED_L1_optimizer_smoke"
        or approval.get("report_sha256") != value["l1_report"]["sha256"]
        or approval.get("freeze_sha256") != value["l1_freeze"]["sha256"]
    ):
        raise ValueError("root L1 acceptance must bind exact report")
    if (
        value.get("protocol_sha256") != core.FIXED[core.PROTOCOL]
        or value.get("clarification_sha256") != core.FIXED[core.CLARIFICATION]
    ):
        raise ValueError("fixed scientific protocol")


def prepare(
    grant: Path, output: Path, dataset: Path
) -> tuple[dict[str, Any], tuple[tuple[Meta, ...], ...], dict[str, dict[str, Any]]]:
    value = json.loads(grant.read_bytes())
    validate_grant(value, output)
    if Path(value["dataset_root"]).resolve() != dataset.resolve():
        raise ValueError("exact granted TRAIN root")
    python = value["python"]
    if (
        Path(python).absolute() != Path(sys.executable).absolute()
        or file_sha(Path(python)) != value["python_sha256"]
    ):
        raise ValueError("actual interpreter path/bytes")
    core.verify_import_profile(value)
    s0 = json.loads((core.ROOT / "results/reviews/t7_14b_selection_v1.json").read_bytes())
    if value["dataset_content_sha256"] != s0["dataset_content_sha256"]:
        raise ValueError("exact sealed ML content identity")
    # Only now may a future granted execution open frozen TRAIN public packets.
    selection = json.loads((core.ROOT / value["selection"]["path"]).read_bytes())
    packets = [
        json.loads(line)
        for line in (core.ROOT / value["public_tokens"]["path"]).read_bytes().splitlines()
    ]
    report = json.loads((core.ROOT / value["preflight"]["path"]).read_bytes())
    train = validate_inputs(selection, packets, report)
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    (output / "freeze.json").write_bytes(
        canonical(
            dict(
                version=VERSION,
                grant_sha256=file_sha(grant),
                grant=value,
                source_sha256={
                    str(p.relative_to(core.ROOT)): file_sha(p) for p in required_sources()
                },
                initial_adapter=core.INITIAL,
                training_partition="train",
                rlaif_refused=True,
            )
        )
    )
    return value, train, {p["example_id"]: p for p in packets}


def bindings() -> dict[str, str]:
    return dict(
        core.bindings("rlvr"),
        live_source_sha256=digest(
            {str(p.relative_to(core.ROOT)): file_sha(p) for p in required_sources()}
        ),
    )
