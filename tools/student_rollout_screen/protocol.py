"""Freeze exactly six metadata-ranked TRAIN groups and their public T14 packets."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from tools.student_feasibility import runtime_14b_r3 as native
from tools.student_rl14b import runtime
from tools.student_rl14b.contracts import digest, file_sha
from tools.student_rlvr16 import contracts
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr16.preflight import packet
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen.device import GPU_UUIDS

VERSION = "student14b-train-paired-rollout-screen-v1"
DATA_SHA = "bd58dc2e2a271e0c793062cd0f585700eeed3032a3b7f7b24ec6ebe4f89cd7ab"
MODEL_AUDIT = "results/reviews/model_cache_audit_qwen3_14b_v1.json"
PARENT = "artifacts/student14b-rlvr16/rlvr16-cpu-prep.b7l8nPJW/approved-training-grant.json"
PARENT_SHA = "53f9b6699f8c46d29cac680cbcaedfb43758862cdcf370be2b51abb2e9326827"
PROFILE = "results/reviews/t7_14b_tokenizer_preflight_v1.json"
THINKING = "results/reviews/t7_14b_feasibility_protocol_v1r2.json"
ACTIVE_SECONDS = 10800
HARD_SECONDS = 14400
PREDICATES = ("p1_d3_interior", "p1_d3_extreme", "sw_ordinary", "normal_ordinary")


def read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def pin(path: Path, sha: str) -> Path:
    p.require(file_sha(path) == sha, "pinned input: " + path.name)
    return path


def select(assignments: list[dict[str, Any]], excluded: set[str]) -> list[dict[str, Any]]:
    pools: dict[str, list[dict[str, Any]]] = {name: [] for name in PREDICATES}
    for row in assignments:
        if row["partition"] == "train" and row["development_role"] is None:
            if row["predicate"] in pools and row["leakage_group_id"] not in excluded:
                pools[row["predicate"]].append(row)
    for rows in pools.values():
        rows.sort(key=lambda row: digest([VERSION, "selection", row["leakage_group_id"]]))
    selected = []
    for gpu, uuid in enumerate(GPU_UUIDS):
        for predicate, rank in (
            (PREDICATES[gpu], 0),
            ("sw_ordinary", gpu),
            ("normal_ordinary", gpu),
        ):
            p.require(len(pools[predicate]) > rank, "eligible TRAIN quota shortfall")
            row = pools[predicate][rank]
            group = row["leakage_group_id"]
            p.require(
                row["family"]
                == {"p1": "p1", "sw": "sw", "normal": "normal_order"}[predicate.split("_")[0]],
                "family/predicate mismatch",
            )
            seeds = [
                int(digest([VERSION, phase, group, i])[:8], 16)
                for i in range(4)
                for phase in ("prefix", "tail")
            ]
            selected.append(
                dict(row, gpu_uuid=uuid, seed_pairs=[seeds[i : i + 2] for i in range(0, 8, 2)])
            )
    p.require(len({row["leakage_group_id"] for row in selected}) == 6, "distinct selected groups")
    p.require(
        len({s for row in selected for pair in row["seed_pairs"] for s in pair}) == 48,
        "distinct prespecified seeds",
    )
    return selected


def metadata() -> tuple[Any, list[dict[str, Any]], dict[str, int]]:
    from cmt_rl.dataset_sealed import _header, _selection

    manifest = _header(p.path(p.DATASET), DATA_SHA, "sealed_ml")
    _, train = _selection(manifest, "train", None)
    old, new = [
        {
            row["leakage_group_id"]
            for batch in read(pin(p.path(path), sha))["train"]
            for row in batch
        }
        for path, sha in (
            (p.PRIOR, p.PRIOR_SHA),
            (contracts.SELECTION["path"], contracts.SELECTION["sha256"]),
        )
    ]
    p.require(len(old) == 16 and len(new) == 64 and not old & new, "exact prior TRAIN inventories")
    legacy = {row.leakage_group_id for row in manifest.exclusion_registry.groups}
    groups = select([x.model_dump(mode="json") for x in train], old | new | legacy)
    return manifest, groups, dict(prior_rlvr=80, sealed_legacy_exclusions=len(legacy))


def selected_rows(
    manifest: Any, groups: list[dict[str, Any]], *, private: bool = False
) -> dict[str, Any]:
    """Hash the exact TRAIN view, split LF bytes, and decode only selected rows."""
    from cmt_rl.dataset_protocol import PrivateRow, PublicRow
    from cmt_rl.dataset_sealed import _read, _selection

    name, train = _selection(manifest, "train", None)
    wanted = {x["example_id"]: x for x in groups}
    raw = _read(
        p.path(p.DATASET), manifest, name.replace("public_", "private_") if private else name
    )
    chunks = raw.split(b"\n")
    p.require(chunks[-1] == b"" and len(chunks) == len(train) + 1, "TRAIN view LF inventory")
    result = {}
    for offset, assignment in enumerate(train):
        group = wanted.get(assignment.example_id)
        if group is None:
            continue
        p.require(
            all(group[k] == getattr(assignment, k) for k in assignment.model_fields),
            "exact selected TRAIN assignment",
        )
        if private:
            row = PrivateRow.from_json(chunks[offset].decode())
            p.require(row.assignment == assignment, "TRAIN reference row identity")
        else:
            from cmt_rl.dataset_build import render_public
            from cmt_rl.dataset_keys import eligibility, family_of, leakage_group_id
            from cmt_rl.dataset_pool import opaque_problem

            row = PublicRow.from_json(chunks[offset].decode())
            p.require(
                row.example_id == row.problem.problem_id == assignment.example_id
                and opaque_problem(row.problem).problem_id == assignment.example_id
                and leakage_group_id(row.problem) == assignment.leakage_group_id
                and family_of(row.problem) == assignment.family
                and eligibility(row.problem) == assignment.predicate
                and row.prompt == render_public(row.problem),
                "canonical TRAIN public row",
            )
        result[assignment.example_id] = row
    p.require(set(result) == set(wanted), "all six selected TRAIN rows")
    return result


def sources() -> dict[str, str]:
    files = set(contracts.source_paths()) | set(Path(__file__).parent.glob("*.py"))
    tools = p.ROOT / "tools"
    files.update((tools / "sft_multifamily_eval.py", tools / "sft_p1_reserved_policy.py"))
    return {str(path.relative_to(p.ROOT)): file_sha(path) for path in sorted(files)}


def parent() -> dict[str, Any]:
    return read(pin(p.path(PARENT), PARENT_SHA))


def interpreter(base: dict[str, Any]) -> None:
    p.require(
        sys.flags.optimize == 0
        and Path(sys.executable) == p.ROOT / base["python"]
        and file_sha(Path(sys.executable).resolve()) == base["python_sha256"],
        "pinned Python",
    )
    runtime.verify_import_profile(base)


def tokenizer(base: dict[str, Any]) -> Any:
    from transformers import AutoTokenizer

    audit = read(pin(p.path(MODEL_AUDIT), base["inputs_sha256"][MODEL_AUDIT]))
    snapshot = p.path(base["snapshot"])
    p.require(
        snapshot == Path(audit["snapshot"]) and snapshot.name == native.REVISION, "exact cache"
    )
    for item in audit["files"]:
        if not item["name"].startswith("model"):
            pin(snapshot / item["name"], item["sha256"])
    value = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    profile = read(pin(p.path(PROFILE), base["inputs_sha256"][PROFILE]))
    p.require(
        hashlib.sha256(value.chat_template.encode()).hexdigest() == profile["chat_template_sha256"],
        "pinned T14 chat template",
    )
    p.require((value.eos_token_id, value.pad_token_id) == pairing.EOS, "pinned EOS/pad tokens")
    return value


def freeze(out: Path) -> None:
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU freeze requires hidden CUDA")
    base = parent()
    interpreter(base)
    manifest, groups, exclusions = metadata()
    public = selected_rows(manifest, groups)
    tok = tokenizer(base)
    marker = pairing.markers(tok)
    thinking = read(pin(p.path(THINKING), base["inputs_sha256"][THINKING]))
    packets = {
        group["example_id"]: packet(public[group["example_id"]], group, tok, thinking)
        for group in groups
    }
    out.mkdir(mode=0o700)
    p.save(out / "public-packets.json", packets)
    p.save(
        out / "protocol.json",
        dict(
            version=VERSION,
            stage="CPU_frozen_no_execution_authority",
            groups=groups,
            exclusions=exclusions,
            pairs=24,
            initial_adapter=runtime.INITIAL,
            prefix_limit=pairing.SPLIT,
            cap=pairing.CAP,
            close_ids=list(marker.close),
            open_id=marker.open_id,
            settings=native.generation_settings("T14"),
            output=str((out / "run").relative_to(p.ROOT)),
            active_seconds=ACTIVE_SECONDS,
            hard_seconds=HARD_SECONDS,
            sources=sources(),
            public_packets_sha256=file_sha(out / "public-packets.json"),
            dataset_content_sha256=DATA_SHA,
            snapshot=base["snapshot"],
            optimizer=False,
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
                generation_grant_sha256="PENDING" if stage == "score" else None,
                launcher_exit_sha256="PENDING" if stage == "score" else None,
                shard_completion_sha256="PENDING" if stage == "score" else None,
                allow_gpu=False,
                allow_private_train=False,
            ),
        )


def admit(grant_path: Path, stage: str) -> tuple[dict[str, Any], dict[str, Any]]:
    grant = read(grant_path)
    folder = grant_path.parent
    p.require(
        grant["execution_authority"] is True
        and grant["stage"] == stage
        and grant["version"] == VERSION
        and grant["allow_gpu"] is (stage == "generate")
        and grant["allow_private_train"] is (stage == "score"),
        "separately reviewed exact stage grant",
    )
    spec = read(pin(folder / "protocol.json", grant["protocol_sha256"]))
    review = read(pin(folder / "protocol.accepted.json", grant["review_sha256"]))
    p.require(
        review.get("decision") == "ACCEPTED_exact_train_paired_screen"
        and review.get("protocol_sha256") == grant["protocol_sha256"]
        and spec["sources"] == sources()
        and spec["version"] == VERSION
        and spec["output"] == str((folder / "run").relative_to(p.ROOT)),
        "reviewed protocol, launch path and source",
    )
    base = parent()
    interpreter(base)
    _, groups, exclusions = metadata()
    pin(p.path(PROFILE), base["inputs_sha256"][PROFILE])
    p.require(
        spec["settings"] == native.generation_settings("T14")
        and spec["pairs"] == 24
        and spec["dataset_content_sha256"] == DATA_SHA
        and spec["snapshot"] == base["snapshot"]
        and spec["active_seconds"] == ACTIVE_SECONDS
        and spec["hard_seconds"] == HARD_SECONDS
        and spec["initial_adapter"] == runtime.INITIAL
        and spec["optimizer"] is False
        and spec["prefix_limit"] == pairing.SPLIT
        and spec["cap"] == pairing.CAP,
        "exact frozen rollout protocol",
    )
    p.require(
        groups == spec["groups"] and exclusions == spec["exclusions"],
        "exact deterministic TRAIN selection and shards",
    )
    return grant, spec
