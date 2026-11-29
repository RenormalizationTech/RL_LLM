"""Metadata freeze, public packet build, and three exact stage scopes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from tools.student_rl14b import runtime
from tools.student_rl14b.contracts import digest, file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr16.preflight import packet
from tools.student_rlvr_reserved import admission as pilot_admission
from tools.student_rlvr_reserved import pipeline as pilot_pipeline
from tools.student_rlvr_reserved import selection
from tools.student_rlvr_reserved.trajectories import MARKERS
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as prior

VERSION = "student14b-reserved-internal-TRAIN-holdout-v1"
PILOT = "artifacts/student14b-rlvr16/reserved-rlvr-ready.wheaN1M1/campaign-final"
PILOT_PROTOCOL_SHA = "fffefab54ebaebdd55ea2a2cae5f87b7d6b871a109d5fe8cce0ab7da5e5ac069"
PILOT_TRAIN = dict(
    grant="7a485c44d6afa0338d4b888f116fdd6b08abd64221d4e5e9b6813b831e4fccff",
    launcher="87f520bc7e7b941ea208d6b778a0e53830e96b9519332a51b4a146d344ee03c0",
    report="0646de2c113c5478b7c687a2287b293545fdd307a9ea1ebeb6f600add730b7c6",
    manifest="ba0b7714e63f272f18e3751b36fed34e4cec12d23fc47710f519cbfb2047b90e",
)
STAGES = ("main", "diagnostic", "score")
CAP = {"main": 4096, "diagnostic": 8192}
HARD = {"main": 8 * 3600, "diagnostic": 6 * 3600}
SOFT_MARGIN = 900
RESERVE = 256
CONTROL = (
    "Finish your response with the final answer in exactly one complete <final> block, "
    "using the JSON format requested above."
)


def picked(
    rows: list[dict[str, Any]], excluded: set[str]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    selected = []
    stock = {}
    for family, predicate in selection.PREDICATES.items():
        eligible = sorted(
            (
                r
                for r in rows
                if r["leakage_group_id"] not in excluded
                and (r["partition"], r["development_role"], r["family"], r["predicate"])
                == ("train", None, family, predicate)
            ),
            key=lambda r: digest([VERSION, "select", r["leakage_group_id"]]),
        )
        stock[family] = len(eligible)
        p.require(len(eligible) >= 16, "fresh TRAIN holdout quota")
        for index, group in enumerate(eligible[:16]):
            seed_pairs = [
                [
                    int(digest([VERSION, phase, group["leakage_group_id"], i])[:8], 16)
                    for phase in ("prefix", "tail")
                ]
                for i in range(2)
            ]
            selected.append(
                dict(
                    group,
                    gpu_index=index % 2,
                    hash_rank=index,
                    diagnostic=family == "p1" and index < 8,
                    seed_pairs=seed_pairs,
                )
            )
    p.require(len({g["leakage_group_id"] for g in selected}) == 32, "distinct holdout groups")
    return selected, stock


def metadata() -> tuple[Any, list[dict[str, Any]], dict[str, int]]:
    manifest = pilot_admission.header()
    pilot = prior.read(
        prior.pin(p.path(pilot_admission.OLD_SELECTION), pilot_admission.OLD_SELECTION_SHA)
    )
    groups = {g["leakage_group_id"] for batch in pilot["train"] for g in batch}
    groups.update(g["leakage_group_id"] for g in pilot["dev"])
    groups.update(g.leakage_group_id for g in manifest.exclusion_registry.groups)
    for name, sha in pilot["exclusion_inputs_sha256"].items():
        body = prior.read(prior.pin(p.path(name), sha))
        groups.update(
            g["leakage_group_id"] for key in ("entries", "groups", "dev") for g in body.get(key, ())
        )
        groups.update(g["leakage_group_id"] for batch in body.get("train", ()) for g in batch)
    rows = [r.model_dump(mode="json") for r in manifest.assignments]
    chosen, stock = picked(rows, groups)
    p.require(stock == {"p1": 59, "normal_order": 146}, "checked fresh holdout stock changed")
    return manifest, chosen, stock


def final_identity() -> dict[str, Any]:
    folder = p.path(PILOT)
    spec = prior.read(prior.pin(folder / "protocol.json", PILOT_PROTOCOL_SHA))
    return pilot_pipeline.validate_training(folder, PILOT_TRAIN, spec)


def sources() -> dict[str, str]:
    spec = prior.read(prior.pin(p.path(PILOT) / "protocol.json", PILOT_PROTOCOL_SHA))
    p.require(spec["source_sha256"] == pilot_admission.source_pins(), "accepted pilot source")
    return spec["source_sha256"] | {
        str(f.relative_to(p.ROOT)): file_sha(f) for f in sorted(Path(__file__).parent.glob("*.py"))
    }


def grant_shape(stage: str, sha: str, live: bool) -> dict[str, Any]:
    value = dict(
        version=VERSION,
        stage=stage,
        protocol_sha256=sha,
        review_sha256="PENDING",
        execution_authority=live,
        allow_gpu=live and stage != "score",
        allow_holdout_train_references=live and stage == "score",
        allow_optimizer=False,
    )
    if stage == "score":
        value["stages"] = "PENDING"
    return value


def prepare(out: Path) -> None:
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU public packet preparation")
    base = prior.parent()
    prior.interpreter(base)
    final = final_identity()
    manifest, groups, stock = metadata()
    public = pilot_admission.selected_rows(manifest, groups, "train")
    tok = prior.tokenizer(base)
    p.require(pairing.markers(tok) == MARKERS, "exact native reservation marker")
    thinking = prior.read(prior.pin(p.path(prior.THINKING), base["inputs_sha256"][prior.THINKING]))
    ordinary, control = {}, {}
    for g in groups:
        eid = g["example_id"]
        ordinary[eid] = packet(public[eid], g, tok, thinking)
        if g["family"] == "normal_order":
            from types import SimpleNamespace

            task = SimpleNamespace(example_id=eid, prompt=public[eid].prompt + "\n" + CONTROL)
            control[eid] = packet(task, g, tok, thinking)
    out.mkdir(mode=0o700)
    p.save(out / "public-packets.json", dict(ordinary=ordinary, format_only=control))
    p.save(
        out / "training-exclusion.json",
        dict(
            version=VERSION,
            purpose="internal_holdout",
            eligible_for_future_training=False,
            dataset_sha256=prior.DATA_SHA,
            leakage_group_ids=sorted(g["leakage_group_id"] for g in groups),
        ),
    )
    p.save(
        out / "protocol.json",
        dict(
            version=VERSION,
            groups=groups,
            stock=stock,
            cap=CAP,
            hard_seconds=HARD,
            reserve=RESERVE,
            open_id=MARKERS.open_id,
            close_ids=list(MARKERS.close),
            output_counts=dict(main=160, diagnostic=32),
            control_suffix=CONTROL,
            settings=prior.native.generation_settings("T14"),
            snapshot=base["snapshot"],
            source_sha256=sources(),
            final_adapter_sha256=final["adapter_sha256"],
            initial_adapter_sha256=runtime.INITIAL,
            pilot_train=PILOT_TRAIN,
            packet_sha256=file_sha(out / "public-packets.json"),
            exclusion_sha256=file_sha(out / "training-exclusion.json"),
        ),
    )
    for stage in STAGES:
        p.save(
            out / f"{stage}-grant.template.json",
            grant_shape(stage, file_sha(out / "protocol.json"), False),
        )


def admit(path: Path, stage: str) -> tuple[dict[str, Any], dict[str, Any]]:
    p.require(
        stage in STAGES and path.name == f"{stage}.approved.json", "exact stage grant filename"
    )
    folder = path.parent
    grant = prior.read(path)
    expected = grant_shape(stage, file_sha(folder / "protocol.json"), True)
    for key in ("review_sha256", "stages"):
        if key in expected:
            p.require(grant[key] != "PENDING", "resolved stage pins")
            expected[key] = grant[key]
    p.require(
        grant.keys() == expected.keys()
        and all(type(grant[k]) is type(v) and grant[k] == v for k, v in expected.items()),
        "exact stage scope",
    )
    review = prior.read(prior.pin(folder / "source.accepted.json", grant["review_sha256"]))
    p.require(
        review["decision"] == "ACCEPTED_reserved_INTERNAL_holdout"
        and review["protocol_sha256"] == grant["protocol_sha256"],
        "exact reviewed protocol",
    )
    spec = prior.read(folder / "protocol.json")
    base = prior.parent()
    prior.interpreter(base)
    prior.pin(p.path(prior.PROFILE), base["inputs_sha256"][prior.PROFILE])
    _, groups, stock = metadata()
    p.require(
        spec["groups"] == groups
        and spec["stock"] == stock
        and spec["source_sha256"] == sources()
        and spec["snapshot"] == base["snapshot"]
        and spec["settings"] == prior.native.generation_settings("T14")
        and spec["cap"] == CAP
        and spec["hard_seconds"] == HARD
        and spec["reserve"] == RESERVE
        and spec["output_counts"] == {"main": 160, "diagnostic": 32}
        and (spec["open_id"], spec["close_ids"]) == (MARKERS.open_id, list(MARKERS.close))
        and spec["control_suffix"] == CONTROL
        and spec["pilot_train"] == PILOT_TRAIN,
        "exact frozen protocol and groups",
    )
    expected_exclusion = dict(
        version=VERSION,
        purpose="internal_holdout",
        eligible_for_future_training=False,
        dataset_sha256=prior.DATA_SHA,
        leakage_group_ids=sorted(g["leakage_group_id"] for g in groups),
    )
    p.require(
        prior.read(prior.pin(folder / "training-exclusion.json", spec["exclusion_sha256"]))
        == expected_exclusion,
        "permanent holdout inventory",
    )
    return grant, spec
