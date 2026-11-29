"""CPU public-packet freeze and exact per-stage grant admission."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from tools.student_p1_difficulty import protocol as difficulty
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr16.preflight import packet
from tools.student_rlvr_reserved import selection
from tools.student_rlvr_reserved.trajectories import MARKERS
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as prior

STAGES = ("train", "a56", "final16", "score")
OLD_SELECTION = "artifacts/student14b-rlvr16/reserved-rlvr-cpu.Z1amp52g/frozen/selection.json"
OLD_SELECTION_SHA = "5cd0c036721d8ee0f16ee9ad909f999ad903bb29ee12641dc1b473968697dfb2"
LOCATIONS = {"train": ("train", None), "dev": ("ml_development", "model_selection")}


def selected_rows(
    manifest: Any,
    groups: list[dict[str, Any]],
    scope: str,
    *,
    private: bool = False,
) -> dict[str, Any]:
    """Hash only the granted view and parse only its selected LF rows."""
    from cmt_rl.dataset_build import render_public
    from cmt_rl.dataset_keys import eligibility, family_of, leakage_group_id
    from cmt_rl.dataset_protocol import PrivateRow, PublicRow
    from cmt_rl.dataset_sealed import _read, _selection

    partition, role = LOCATIONS[scope]
    name, assignments = _selection(manifest, partition, role)
    raw = _read(
        p.path(p.DATASET), manifest, name.replace("public_", "private_") if private else name
    )
    chunks = raw.split(b"\n")
    p.require(len(chunks) == len(assignments) + 1 and chunks[-1] == b"", "exact view LF inventory")
    wanted = {g["example_id"]: g for g in groups}
    p.require(len(wanted) == len(groups), "unique selected groups")
    rows = {}
    for index, assignment in enumerate(assignments):
        eid = assignment.example_id
        if eid not in wanted:
            continue
        p.require(
            all(wanted[eid][k] == v for k, v in assignment.model_dump(mode="json").items()),
            "exact selected assignment",
        )
        if private:
            row = PrivateRow.from_json(chunks[index].decode())
            p.require(row.assignment == assignment, "exact private assignment")
        else:
            row = PublicRow.from_json(chunks[index].decode())
            p.require(
                row.example_id == row.problem.problem_id == eid
                and family_of(row.problem) == assignment.family
                and eligibility(row.problem) == assignment.predicate
                and leakage_group_id(row.problem) == assignment.leakage_group_id
                and row.prompt == render_public(row.problem),
                "canonical public task",
            )
        rows[eid] = row
    p.require(rows.keys() == wanted.keys(), "all selected rows in the exact view")
    return rows


def header() -> Any:
    from cmt_rl.dataset_sealed import _header

    return _header(p.path(p.DATASET), prior.DATA_SHA, "sealed_ml")


def source_pins() -> dict[str, str]:
    old = prior.read(prior.pin(p.path(selection.DIFFICULTY), selection.DIFFICULTY_SHA))
    p.require(difficulty.sources() == old["sources"], "accepted difficulty package source")
    previous = prior.read(prior.pin(p.path(difficulty.PREVIOUS), difficulty.PREVIOUS_SHA))
    p.require(prior.sources() == previous["sources"], "accepted rollout package source")
    paths = {
        str(path.relative_to(p.ROOT)): file_sha(path)
        for path in sorted(Path(__file__).parent.glob("*.py"))
    }
    return previous["sources"] | old["sources"] | paths


def grant_shape(stage: str, spec_sha: str, *, live: bool) -> dict[str, Any]:
    grant = dict(
        version=selection.VERSION,
        stage=stage,
        execution_authority=live,
        allow_gpu=live and stage != "score",
        allow_optimizer=live and stage == "train",
        allow_train_references=live and stage == "train",
        allow_selected_dev_references=live and stage == "score",
        protocol_sha256=spec_sha,
        review_sha256="PENDING",
    )
    if stage in ("final16", "score"):
        grant["train_evidence"] = "PENDING"
    if stage == "score":
        grant["eval_evidence"] = "PENDING"
    return grant


def prepare(out: Path) -> None:
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU packet build only")
    base = prior.parent()
    prior.interpreter(base)
    frozen = prior.read(prior.pin(p.path(OLD_SELECTION), OLD_SELECTION_SHA))
    p.require(frozen == selection.frozen_metadata(), "exact frozen train, dev, and decision rule")
    tok = prior.tokenizer(base)
    p.require(pairing.markers(tok) == MARKERS, "accepted native marker")
    manifest = header()
    thinking = prior.read(prior.pin(p.path(prior.THINKING), base["inputs_sha256"][prior.THINKING]))
    out.mkdir(mode=0o700)
    for scope, groups in (
        ("train", [g for update in frozen["train"] for g in update]),
        ("dev", frozen["dev"]),
    ):
        public = selected_rows(manifest, groups, scope)
        packets = {
            g["example_id"]: packet(public[g["example_id"]], g, tok, thinking) for g in groups
        }
        # The reused tokenizer helper labels TRAIN by default; the role here is explicitly bound.
        for group in groups:
            packets[group["example_id"]].update(
                partition=group["partition"],
                development_role=group["development_role"],
            )
        p.save(out / f"{scope}-public.json", packets)
    spec = dict(
        version=selection.VERSION,
        selection_sha256=OLD_SELECTION_SHA,
        packet_sha256={scope: file_sha(out / f"{scope}-public.json") for scope in LOCATIONS},
        source_sha256=source_pins(),
        runtime_grant_sha256=prior.PARENT_SHA,
        snapshot=base["snapshot"],
        settings=prior.native.generation_settings("T14"),
        open_id=MARKERS.open_id,
        close_ids=list(MARKERS.close),
        hard_seconds=selection.HARD_SECONDS,
        soft_seconds=selection.SOFT_SECONDS,
        per_update_seconds=selection.UPDATE_SECONDS,
    )
    p.save(out / "protocol.json", spec)
    for stage in STAGES:
        p.save(
            out / f"{stage}-grant.template.json",
            grant_shape(
                stage,
                file_sha(out / "protocol.json"),
                live=False,
            ),
        )


def admit(grant_path: Path, stage: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    p.require(
        stage in STAGES and grant_path.name == f"{stage}.approved.json",
        "exact separately approved stage filename",
    )
    folder = grant_path.parent
    grant = prior.read(grant_path)
    expected = grant_shape(stage, file_sha(folder / "protocol.json"), live=True)
    pending = [k for k, v in expected.items() if v == "PENDING"]
    p.require(all(grant.get(k) not in (None, "PENDING") for k in pending), "resolved stage pins")
    expected.update({k: grant[k] for k in pending})
    p.require(
        set(grant) == set(expected)
        and all(
            type(grant[k]) is type(value) and grant[k] == value for k, value in expected.items()
        ),
        "exact stage scope",
    )
    review = prior.read(prior.pin(folder / "source.accepted.json", grant["review_sha256"]))
    p.require(
        review.get("decision") == "ACCEPTED_reserved_RLVR16_source_and_protocol"
        and review.get("protocol_sha256") == grant["protocol_sha256"],
        "exact source review",
    )
    spec = prior.read(folder / "protocol.json")
    base = prior.parent()
    prior.interpreter(base)
    prior.pin(p.path(prior.PROFILE), base["inputs_sha256"][prior.PROFILE])
    p.require(
        spec["version"] == selection.VERSION
        and spec["source_sha256"] == source_pins()
        and spec["selection_sha256"] == OLD_SELECTION_SHA
        and spec["runtime_grant_sha256"] == prior.PARENT_SHA
        and spec["snapshot"] == base["snapshot"]
        and spec["settings"] == prior.native.generation_settings("T14")
        and (spec["open_id"], spec["close_ids"]) == (MARKERS.open_id, list(MARKERS.close))
        and (spec["hard_seconds"], spec["soft_seconds"], spec["per_update_seconds"])
        == (selection.HARD_SECONDS, selection.SOFT_SECONDS, selection.UPDATE_SECONDS),
        "exact pinned runtime, source and scope",
    )
    selected = prior.read(prior.pin(p.path(OLD_SELECTION), spec["selection_sha256"]))
    p.require(selected == selection.frozen_metadata(), "unchanged selected groups and decision")
    return grant, spec, selected


def packets_for(folder: Path, spec: dict[str, Any], scope: str) -> dict[str, Any]:
    name = folder / f"{scope}-public.json"
    return prior.read(prior.pin(name, spec["packet_sha256"][scope]))
