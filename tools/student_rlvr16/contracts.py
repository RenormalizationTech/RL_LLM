"""Exact RLVR16 training admission and selection/protocol/state binding. No authority issued."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from tools.student_rl14b import runtime as core
from tools.student_rl14b.contracts import digest, file_sha
from tools.student_rlvr16 import l1_contracts
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr16 import selectors as s
from tools.student_rlvr16.batch import TrainMeta
from tools.student_rlvr16.deadlines import (
    MIN_REMAINING,
    OUTER_TIMEOUT_SECONDS,
    TRAIN_SECONDS,
    UPDATE_SECONDS,
)

VERSION = "student14b-RLVR16-training-grant-v1"
SELECTION = dict(
    path="artifacts/student14b-rlvr16/selection-v1/selection.json",
    sha256="ddc3fe58700d362821e07fe660979d8c4731f022113a3e094e33d26b0dd5f76f",
)
PREFLIGHT = dict(
    path="artifacts/student14b-rlvr16/tokenizer-preflight-v1/report.json",
    sha256="21bb22580c0f660344057fd898a99dc8b0a0fce89af8a21ac982b0432b7afa18",
)
RUNNER_FILES = (
    "batch.py",
    "deadlines.py",
    "rollouts.py",
    "contracts.py",
    "student.py",
    "train.py",
    "eval_contracts.py",
    "evaluate.py",
)


def source_paths() -> tuple[Path, ...]:
    return (
        l1_contracts.source_paths()
        + tuple(p.ROOT / "tools/student_rlvr16" / n for n in RUNNER_FILES)
        + tuple(sorted((p.ROOT / "tools/student_rl14b_live").glob("*.py")))
        + tuple(sorted((p.ROOT / "tools/student_rl14b_eval").glob("*.py")))
    )


def source_pins() -> dict[str, str]:
    return {str(q.relative_to(p.ROOT)): file_sha(q) for q in source_paths()}


def bindings(g: dict[str, Any]) -> dict[str, str]:
    return dict(
        core.bindings("rlvr"),
        rlvr16_adoption=p.FIXED[p.ADOPTION],
        rlvr16_selection_sha256=g["selection"]["sha256"],
        rlvr16_preflight_sha256=g["preflight"]["sha256"],
        live_source_sha256=digest(source_pins()),
    )


def validate_inputs(
    selection: dict[str, Any],
    packets: list[dict[str, Any]],
    pre: dict[str, Any],
    prior: dict[str, Any],
) -> tuple[tuple[TrainMeta, ...], ...]:
    p.require(
        selection.get("version") == "student14b-RLVR16-selection-v1"
        and selection.get("rank") == 8
        and selection.get("train_namespace") == s.TRAIN_NS
        and selection.get("seed_namespace") == s.SEED_NS
        and selection.get("protocol_adoption_sha256") == p.FIXED[p.ADOPTION],
        "exact frozen RLVR16 selection",
    )
    p.require(len(selection["train"]) == 16 and len(packets) == 64, "exact64/256")
    p.require(selection["dev"] == prior["dev"], "exact old dev8/seeds; no new selection")
    oldgroups = {m["leakage_group_id"] for group in prior["train"] for m in group}
    allrows = [m for group in selection["train"] for m in group]
    p.require(
        len({m["leakage_group_id"] for m in allrows}) == 64
        and len({m["example_id"] for m in allrows}) == 64
        and not oldgroups & {m["leakage_group_id"] for m in allrows},
        "64fresh groups",
    )
    p.require(
        pre.get("status") == "complete_RLVR16_train_public_preflight"
        and pre.get("train_groups") == 64
        and pre.get("protocol_adoption_sha256") == p.FIXED[p.ADOPTION],
        "new completed public preflight",
    )
    result = []
    byid = {row["example_id"]: row for row in packets}
    p.require(len(byid) == 64, "unique packet IDs")
    for u, group in enumerate(selection["train"]):
        p.require(
            tuple(m["predicate"] for m in group)
            == (*s.CURRICULUM[u // 4], "sw_ordinary", "normal_ordinary"),
            "static curriculum",
        )
        for m in group:
            p.require(
                m["seeds"] == [s.slot_seed(u, m["leakage_group_id"], j) for j in range(4)],
                "new frozen seeds",
            )
        metas = []
        for m in group:
            p.require(m["partition"] == "train" and m["development_role"] is None, "TRAIN only")
            row = byid[m["example_id"]]
            p.require(
                (row["leakage_group_id"], row["family"], row["partition"])
                == (m["leakage_group_id"], m["family"], "train"),
                "packet metadata",
            )
            ids = row["prompt_ids"]
            p.require(
                type(ids) is list
                and bool(ids)
                and all(type(t) is int and 0 <= t < 151936 for t in ids),
                "prompt IDs",
            )
            import hashlib

            p.require(
                hashlib.sha256(row["public_prompt"].encode()).hexdigest()
                == row["public_prompt_sha256"],
                "public prompt bytes",
            )
            metas.append(
                TrainMeta(
                    predicate=m["predicate"],
                    **{
                        k: m[k]
                        for k in (
                            "example_id",
                            "leakage_group_id",
                            "family",
                            "partition",
                            "development_role",
                        )
                    },
                    seeds=tuple(m["seeds"]),
                )
            )
        p.require(
            tuple(m.family for m in metas) == ("p1", "p1", "sw", "normal_order"),
            "family quota/order",
        )
        result.append(tuple(metas))
    p.require(
        selection.get("framework_gradient_accumulation_steps") == 1
        and selection.get("manual_backwards_per_update") == 16,
        "manual accounting",
    )
    lengths = [len(row["prompt_ids"]) for row in packets]
    p.require(
        pre.get("prompt_max") == max(lengths)
        and pre.get("prompt_min") == min(lengths)
        and pre.get("max_new_tokens") == 4096
        and pre.get("partition") == "train",
        "geometry/role",
    )
    return tuple(result)


def check_l1(
    g: dict[str, Any],
    pre: dict[str, Any],
    report: dict[str, Any],
    freeze: dict[str, Any],
    approval: dict[str, Any],
    disposition: dict[str, Any],
) -> None:
    p.require(
        report.get("status") == "L1_passed"
        and report.get("memory_decision") == "passed"
        and report.get("real_updates") == 2
        and report.get("initial_adapter_sha256") == core.INITIAL
        and report.get("synthetic_adapter_ineligible_for_pilot_initialization") is True,
        "positive original-initial L1",
    )
    p.require(
        approval.get("report_sha256") == g["l1_report"]["sha256"]
        and approval.get("freeze_sha256") == g["l1_freeze"]["sha256"],
        "accepted exact L1",
    )
    common = dict(
        initial_adapter_sha256=core.INITIAL,
        new_selection=g["selection"],
        new_preflight=g["preflight"],
        l1_report=g["l1_report"],
        l1_freeze=g["l1_freeze"],
    )
    p.require(
        all(disposition.get(k) == v for k, v in common.items()), "reviewed explicit L1 disposition"
    )
    fg = freeze["grant"]
    if disposition.get("decision") == "ACCEPTED_fresh_exact_geometry_L1":
        p.require(
            disposition.get("version") == "student14b-RLVR16-L1-disposition-v2"
            and freeze.get("stage") == "RLVR16_L1_optimizer_smoke"
            and fg.get("version") == l1_contracts.VERSION
            and fg.get("train_selection") == g["selection"]
            and fg.get("train_preflight") == g["preflight"]
            and report.get("prompt_max") == pre["prompt_max"]
            and report.get("sequence_tokens") == pre["prompt_max"] + 4096
            and report.get("backward_memory_checks") == l1_contracts.BACKWARD_CHECKS
            and report.get("total_optimizer_steps") == 2
            and report.get("initial_hash_matches") is True
            and report.get("checkpoint_reload_verified") is True,
            "fresh exact geometry and checkpoint reload",
        )
        p.require(
            approval.get("version") == "student14b-RLVR16-L1-acceptance-v2"
            and approval.get("decision") == "ACCEPTED_L1_optimizer_smoke_exact_new_geometry",
            "new root L1 acceptance",
        )
    else:
        p.require(
            disposition.get("version") == "student14b-RLVR16-L1-disposition-v1"
            and disposition.get("decision") == "ACCEPTED_unchanged_mechanics_geometry_le1010"
            and pre["prompt_max"] <= 1010
            and disposition.get("old_selection_equals_new") is False
            and disposition.get("old_geometry_prompt") == 1010,
            "explicit bounded bridge; never same selection",
        )
        p.require(
            freeze.get("stage") == "L1_optimizer_smoke"
            and approval.get("version") == "student14b-RL-L1-acceptance-v1"
            and approval.get("decision") == "ACCEPTED_L1_optimizer_smoke"
            and report.get("replay_actions") == 1
            and report.get("total_optimizer_steps") == 3,
            "original accepted L1 only",
        )
        p.require(
            disposition.get("mechanics_source_sha256")
            == {str(q.relative_to(p.ROOT)): file_sha(q) for q in core.source_paths()},
            "unchanged actual mechanics bytes",
        )
    p.require(
        fg.get("initial_adapter_sha256") == core.INITIAL, "never smoke-updated initialization"
    )


def validate_grant(
    g: dict[str, Any],
    output: Path,
    *,
    root: Path = p.ROOT,
    required: tuple[Path, ...] | None = None,
) -> None:
    p.require(sys.flags.optimize == 0, "no -O")
    expected = dict(
        version=VERSION,
        stage="RLVR16_training",
        branch="rlvr",
        updates=16,
        groups_per_update=4,
        samples_per_group=4,
        max_new_tokens=4096,
        initial_adapter_sha256=core.INITIAL,
        training_partition="train",
        training_development_role=None,
        allow_gpu=True,
        allow_model_load=True,
        allow_private_references=True,
        allow_live_judge=False,
        allow_rlaif=False,
        automatic_retry=False,
        automatic_resume=False,
        training_safe_seconds=TRAIN_SECONDS,
        update_seconds=UPDATE_SECONDS,
        minimum_update_remainder_seconds=MIN_REMAINING,
        outer_process_timeout_seconds=OUTER_TIMEOUT_SECONDS,
        private_reference_scope="entire_train_pair_only_after_original16",
        dataset_root=p.DATASET,
        gpu_uuid="GPU-aa216da4-ec97-3a00-c0e0-1d658433b27e",
        python=".venv-train/bin/python",
        output=str(output.relative_to(root)),
    )
    p.require(
        all(type(g.get(k)) is type(v) and g.get(k) == v for k, v in expected.items()),
        "new exact16 RLVR-only grant",
    )
    p.require(
        g["selection"] == SELECTION and g["preflight"] == PREFLIGHT,
        "exact root-frozen64/preflight metadata",
    )
    pins = g["inputs_sha256"]
    for n, h in p.FIXED.items():
        p.require(pins.get(n) == h, "protocol/profile pins")
    for q in source_paths() + core.input_paths() if required is None else required:
        p.require(pins.get(str(q.relative_to(root))) == file_sha(q), "reviewed sources and initial")
    p.require(
        not any(
            n.startswith(p.DATASET + "/")
            and n
            not in {
                p.DATASET + "/" + m
                for m in ("content_manifest.json", "execution.json", "COMPLETE.json")
            }
            for n in pins
        ),
        "reference view bytes only via accepted loader after original16",
    )
    p.require(
        pins.get(p.DATASET + "/content_manifest.json") == g["dataset_content_sha256"],
        "dataset identity",
    )
    for n, h in pins.items():
        p.require(file_sha(p.path(n, root)) == h, "input bytes")
    for field in (
        "selection",
        "public_tokens",
        "preflight",
        "prior_selection",
        "l1_report",
        "l1_freeze",
        "l1_acceptance",
        "l1_disposition",
    ):
        e = g[field]
        p.require(pins.get(e["path"]) == e["sha256"], "stage prerequisite")
    p.require(g["prior_selection"] == dict(path=p.PRIOR, sha256=p.PRIOR_SHA), "exact old16/dev8")
    pre = json.loads(p.entry(g, "preflight", root).read_bytes())
    p.require(
        pre.get("selection_sha256") == g["selection"]["sha256"]
        and pre.get("public_tokens_sha256") == g["public_tokens"]["sha256"],
        "preflight exact packets/selection",
    )
    check_l1(
        g,
        pre,
        *(
            json.loads(p.entry(g, k, root).read_bytes())
            for k in ("l1_report", "l1_freeze", "l1_acceptance", "l1_disposition")
        ),
    )


def prepare(
    args: Any,
) -> tuple[dict[str, Any], tuple[tuple[TrainMeta, ...], ...], dict[str, dict[str, Any]]]:
    g: dict[str, Any] = json.loads(args.grant.read_bytes())
    validate_grant(g, args.output)
    p.require(
        (p.ROOT / g["python"]).absolute() == Path(sys.executable).absolute()
        and file_sha(Path(sys.executable).resolve()) == g["python_sha256"],
        "actual interpreter",
    )
    core.verify_import_profile(g)
    selection = json.loads(p.entry(g, "selection").read_bytes())
    prior = json.loads(p.entry(g, "prior_selection").read_bytes())
    metadata = json.loads(p.path(p.DATASET + "/content_manifest.json").read_bytes())
    s.validate_selection(
        selection,
        metadata["assignments"],
        prior,
        g["dataset_content_sha256"],
        g["prior_selection"]["sha256"],
    )
    packets = [json.loads(row) for row in p.entry(g, "public_tokens").read_bytes().splitlines()]
    pre = json.loads(p.entry(g, "preflight").read_bytes())
    train = validate_inputs(selection, packets, pre, prior)
    p.require(not args.output.exists(), "fresh output; no resume/retry")
    args.output.mkdir(parents=True, mode=0o700)
    p.save(
        args.output / "freeze.json",
        dict(
            stage="RLVR16_training",
            grant_sha256=file_sha(args.grant),
            grant=g,
            source_sha256=source_pins(),
            state_bindings=bindings(g),
        ),
    )
    return g, train, {row["example_id"]: row for row in packets}
