"""Explicit model_selection-only final-step4 evaluation admission and cached joins."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, cast

from tools.student_feasibility import runtime_14b_r3 as accepted
from tools.student_rl14b import runtime as core
from tools.student_rl14b.contracts import Meta, file_sha
from tools.student_rl14b.selectors import select_dev
from tools.student_rl14b_eval.adapter import validate_final_state
from tools.student_rl14b_eval.metrics import expected_slots, validate_rows

VERSION = "student14b-final4-dev-eval-grant-v1"


def fixed_dev(s2: dict[str, Any], selection: dict[str, Any]) -> tuple[Meta, ...]:
    if (
        s2.get("selection_version") != "t7-14b-selection-v1"
        or s2.get("sampling_namespace") != "t7-14b-sampling-v1"
    ):
        raise ValueError("original consumed32 T14 metadata required")
    consumed = tuple(
        Meta(
            e["example_id"],
            e["leakage_group_id"],
            e["family"],
            "ml_development",
            "model_selection",
            tuple(e["sampling_seeds"]["T14"]),
        )
        for e in s2["entries"]
    )
    expected = select_dev(consumed)
    actual = tuple(Meta(**{**r, "seeds": tuple(r["seeds"])}) for r in selection["dev"])
    if actual != expected:
        raise ValueError("prespecified8 hash selection/seeds; no outcome selection")
    expected_slots(actual)
    return actual


def baseline_binding(
    execution: dict[str, Any], settings: dict[str, Any], smoke_sha256: str
) -> dict[str, Any]:
    if (
        execution.get("adapter_disabled") is not True
        or execution.get("adapter_state_sha256") != core.INITIAL
        or execution.get("smoke_sha256") != smoke_sha256
    ):
        raise ValueError("cached baseline must be original a56 adapter-disabled S2")
    if (
        execution.get("settings") != settings
        or execution.get("batch") != 1
        or execution.get("revision") != accepted.revision_identity()
    ):
        raise ValueError("original S2 profile/settings identity")
    return dict(
        kind="cached_S2_adapter_disabled_equals_original_zeroB_enabled",
        initial_adapter_sha256=core.INITIAL,
        baseline_regenerated=False,
        postupdate_completions_claimed_identical=False,
    )


def reference_approval(
    approval: dict[str, Any], grant: dict[str, Any], dev: tuple[Meta, ...]
) -> None:
    ids = {m.example_id for m in dev}
    if grant.get("reference_access") != "approved_dev8_reference_bundle_v1":
        raise ValueError("only root-pinned selected8 private bundle")
    if (
        approval.get("version"),
        approval.get("decision"),
        approval.get("partition"),
        approval.get("development_role"),
    ) != (
        "student14b-dev8-reference-approval-v1",
        "ACCEPTED_selected8_bundle",
        "ml_development",
        "model_selection",
    ):
        raise ValueError("root selected8 bundle approval required")
    if (
        len(approval["example_ids"]) != 8
        or set(approval["example_ids"]) != ids
        or approval["bundle_sha256"] != grant["reference_bundle"]["sha256"]
        or approval["dataset_content_sha256"] != grant["dataset_content_sha256"]
    ):
        raise ValueError("selected8 role/provenance/bundle bytes")


BUNDLE_DISCLOSURE = (
    "whole public/private model_selection byte streams read and hashed; "
    "92 non-target rows (incl. 36 pristine groups) neither decoded nor parsed nor used"
)


def consumed_inventory(v1: dict[str, Any], v2: dict[str, Any], s2: dict[str, Any]) -> set[str]:
    groups = []
    for selection in (v1, v2, s2):
        entries = selection["entries"]
        ids = {e["leakage_group_id"] for e in entries}
        if len(entries) != 32 or len(ids) != 32:
            raise ValueError("each historical inventory must contain32 distinct groups")
        groups.append(ids)
    first, second, current = groups
    if first & second or len(first | second) != 64 or not current <= first | second:
        raise ValueError("disjoint original v1+v2 consumed64 and14B subset required")
    return first | second


def bundle_provenance(
    bundle: dict[str, Any],
    grant: dict[str, Any],
    dev: tuple[Meta, ...],
    line_positions: dict[str, int],
    role_groups: set[str],
    consumed_groups: set[str],
    source_views: dict[str, str],
) -> None:
    from tools.student_rl14b.contracts import digest

    pristine = role_groups - consumed_groups
    if (
        len(role_groups) != 100
        or len(consumed_groups) != 64
        or not consumed_groups <= role_groups
        or len(pristine) != 36
    ):
        raise ValueError("100 role groups /64 consumed /36 pristine metadata")
    if any(m.leakage_group_id in pristine for m in dev):
        raise ValueError("pristine target forbidden")
    expected = dict(
        version="student14b-dev8-reference-bundle-v1",
        dataset_content_sha256=grant["dataset_content_sha256"],
        manifest_sha256=grant["dataset_content_sha256"],
        source_view_sha256=source_views,
        role_assignment_count=100,
        line_indices=line_positions,
        dev_selection_sha256=grant["dev_selection"]["sha256"],
        consumed_s2_selection_sha256=grant["s2_selection"]["sha256"],
        consumed_v1_selection_sha256=grant["consumed_v1_selection"]["sha256"],
        consumed_v2_selection_sha256=grant["consumed_v2_selection"]["sha256"],
        pristine_group_set_sha256=digest(sorted(pristine)),
        byte_access_disclosure=BUNDLE_DISCLOSURE,
    )
    if len(line_positions) != 8 or any(bundle.get(k) != v for k, v in expected.items()):
        raise ValueError("selected8 LF/provenance/byte-access binding")


def decode_reference_values(values: list[Any]) -> tuple[Any, ...]:
    """Use the accepted JSON boundary: arrays become strict tuple fields safely."""
    from cmt_rl.dataset_sealed_protocol import ReferenceExample

    return tuple(ReferenceExample.from_json(json.dumps(value, allow_nan=False)) for value in values)


def required_sources() -> tuple[Path, ...]:
    return (
        core.source_paths()
        + tuple(sorted((core.ROOT / "tools/student_rl14b_live").glob("*.py")))
        + tuple(sorted((core.ROOT / "tools/student_rl14b_eval").glob("*.py")))
        + (core.ROOT / "tools/student_feasibility/behavior_14b_r3.py",)
    )


def validate_grant(
    value: dict[str, Any],
    output: Path,
    *,
    root: Path = core.ROOT,
    required: tuple[Path, ...] | None = None,
) -> None:
    if sys.flags.optimize or value.get("version") != VERSION:
        raise ValueError("new eval-only exact grant")
    expected = dict(
        stage="final4_dev_eval",
        branch="rlvr",
        groups=8,
        slots=32,
        step=4,
        partition="ml_development",
        development_role="model_selection",
        initial_adapter_sha256=core.INITIAL,
        allow_model_load=True,
        allow_gpu=True,
        reference_access="approved_dev8_reference_bundle_v1",
        allow_model_selection_public=True,
        allow_model_selection_private=True,
        allow_train=False,
        allow_optimizer=False,
        allow_backward=False,
        allow_baseline_regeneration=False,
        allow_rlaif=False,
        allow_live_judge=False,
        output=str(output.resolve()),
        gpu_uuid=accepted.GPU_UUID,
    )
    if any(value.get(k) != v or type(value.get(k)) is not type(v) for k, v in expected.items()):
        raise ValueError("strict final4/model_selection/eval-only scope; no unqualified RLAIF")
    pins = value["inputs_sha256"]
    for name, h in core.FIXED.items():
        if pins.get(name) != h:
            raise ValueError("adopted RL protocol/clarification")
    for path in required_sources() + core.input_paths() if required is None else required:
        if pins.get(str(path.relative_to(root))) != file_sha(path):
            raise ValueError("all actual source/input pins")
    if required is None:
        for name, h in accepted.FROZEN_INPUTS.items():
            if pins.get("results/reviews/" + name) != h:
                raise ValueError("unchanged T14/cache/S0/decode identity")
    for name, h in pins.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or file_sha(path) != h:
            raise ValueError("pinned input bytes")
    entries = (
        "dev_selection",
        "s2_selection",
        "s2_public",
        "s2_tokens",
        "s2_preflight",
        "baseline_execution",
        "baseline_report",
        "baseline_acceptance",
        "baseline_index",
        "l1_report",
        "l1_freeze",
        "l1_acceptance",
        "branch_report",
        "branch_freeze",
        "branch_acceptance",
        "branch_source_acceptance",
        "final_manifest",
        "reference_bundle",
        "reference_approval",
        "consumed_v1_selection",
        "consumed_v2_selection",
        "exporter_method",
        "exporter_adoption",
    )
    for field in entries:
        e = value[field]
        if pins.get(e["path"]) != e["sha256"]:
            raise ValueError("required exact stage binding")

    def read(field: str) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads((root / value[field]["path"]).read_bytes()))

    for field, name, h in (
        (
            "consumed_v1_selection",
            "results/reviews/t7_pilot_selection.json",
            "f4c3fdac7ff82443a356196862ccbc73ec26938db6afe34e795f8496b7764d7b",
        ),
        (
            "consumed_v2_selection",
            "results/reviews/t7_pilot_selection_v2.json",
            "b4dceca60fb76d2aab4be1ae29834f282a300157ed757949d2df1365b268ead7",
        ),
    ):
        if value[field] != dict(path=name, sha256=h):
            raise ValueError("exact two original historical metadata inventories required")
    dev = fixed_dev(read("s2_selection"), read("dev_selection"))
    reference_approval(read("reference_approval"), value, dev)
    l1 = read("l1_report")
    approval = read("l1_acceptance")
    freeze = read("l1_freeze")
    if (
        l1.get("status"),
        l1.get("memory_decision"),
        l1.get("real_updates"),
        l1.get("replay_actions"),
        l1.get("total_optimizer_steps"),
    ) != ("L1_passed", "passed", 2, 1, 3):
        raise ValueError("positive accepted L1 required")
    if (
        approval.get("version") != "student14b-RL-L1-acceptance-v1"
        or approval.get("decision") != "ACCEPTED_L1_optimizer_smoke"
        or approval.get("report_sha256") != value["l1_report"]["sha256"]
        or approval.get("freeze_sha256") != value["l1_freeze"]["sha256"]
    ):
        raise ValueError("exact root L1 acceptance")
    branch = read("branch_report")
    ba = read("branch_acceptance")
    bf = read("branch_freeze")
    if (
        ba.get("version") != "student14b-RLVR-pilot-acceptance-v1"
        or ba.get("decision") != "ACCEPTED_completed_four_updates"
        or ba.get("report_sha256") != value["branch_report"]["sha256"]
        or ba.get("final_state_manifest_sha256") != value["final_manifest"]["sha256"]
    ):
        raise ValueError("root acceptance of exact completed branch/final4 state")
    if (
        bf["grant"]["l1_report"]["sha256"] != value["l1_report"]["sha256"]
        or bf["grant"]["l1_freeze"]["sha256"] != value["l1_freeze"]["sha256"]
        or bf["grant"]["selection"]["sha256"] != value["dev_selection"]["sha256"]
    ):
        raise ValueError("branch/L1/prespecified selection freeze link")
    if (
        freeze.get("stage") != "L1_optimizer_smoke"
        or freeze["grant"]["initial_adapter_sha256"] != core.INITIAL
    ):
        raise ValueError("L1 role/initial binding")
    source = read("branch_source_acceptance")
    if source.get("decision") != "ACCEPTED_RLVR_live_source_only":
        raise ValueError("reviewed live branch source required")
    for name, h in source["source_sha256"].items():
        if (name.startswith("tools/") and bf["grant"]["inputs_sha256"].get(name) != h) or pins.get(
            name
        ) != h:
            raise ValueError("finished branch reviewed source")
    state_path = root / value["final_manifest"]["path"]
    state = validate_final_state(state_path.parent, value["final_manifest"]["sha256"], branch)
    from tools.student_rl14b.contracts import digest

    if state["bindings"].get("live_source_sha256") != digest(bf["source_sha256"]):
        raise ValueError("final state belongs to different branch source freeze")
    if state["bindings"].get("protocol") != core.FIXED[core.PROTOCOL]:
        raise ValueError("final state scientific binding")


def load_baseline(
    root: Path,
    index: dict[str, Any],
    pins: dict[str, str],
    dev: tuple[Meta, ...],
    settings: dict[str, Any],
    origin: Path,
    consumed_order: dict[str, int],
) -> list[dict[str, Any]]:
    rows = []
    if len(index["slots"]) != 32:
        raise ValueError("exact cached32 baseline records")
    for item in index["slots"]:
        for field in ("record", "raw"):
            e = item[field]
            if pins.get(e["path"]) != e["sha256"]:
                raise ValueError("original cached baseline hash required")
        row = json.loads((root / item["record"]["path"]).read_bytes())
        raw = root / item["raw"]["path"]
        number = consumed_order[row["example_id"]] * 4 + row["sample_index"]
        if (
            (root / item["record"]["path"]).resolve()
            != origin.resolve() / f"slot-{number:03d}.json"
            or raw.resolve() != origin.resolve() / f"slot-{number:03d}.raw"
        ):
            raise ValueError("original S2 historical slot/receipt paths required")
        if (
            file_sha(raw) != row["raw_sha256"]
            or raw.stat().st_size != row["raw_bytes"]
            or row["settings"] != settings
            or row["revision"] != accepted.revision_identity()
        ):
            raise ValueError("cached original raw/profile binding")
        rows.append(row)
    joined = validate_rows(rows, dev)
    if len(joined) != 32 or any(
        r["verifier_status"] not in ("correct", "incorrect", "invalid") for r in rows
    ):
        raise ValueError("cached baseline complete original outcomes; never regrade/regenerate")
    return rows
