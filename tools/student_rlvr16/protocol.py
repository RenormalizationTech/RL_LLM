"""Frozen scientific bindings and separate metadata/tokenizer grants. No authority issued."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from tools.student_feasibility import runtime_14b_r3 as accepted
from tools.student_rl14b import runtime as core
from tools.student_rl14b.contracts import canonical, file_sha

ROOT = core.ROOT
ADOPTION = "results/reviews/student14b_RLVR_16update_protocol_adoption_v1.json"
FIXED = {
    ADOPTION: "f21ff015a2d873e9efd3a6e7d57f82314eff3cd9ac899104ef839d8082f12e1b",
    "results/reviews/student14b_RLVR_16update_protocol_draft_v1.json": (
        "e3e351842816e14e9739d2504dd43e1ad28825c0624440c8b3b67634a09242fe"
    ),
    "results/reviews/student14b_RLVR_16update_protocol_draft_v1_addendum.json": (
        "c86edf0108b9477d89feaf71e4453cafc04d17b3ddedbc3d11057a1fc8936c81"
    ),
    "results/reviews/student14b_RLVR_16update_protocol_draft_v1_clarification.json": (
        "843d596b3ddc311684c2e4bc870140b466eec91c652485d51ffb806fcac1bc8b"
    ),
    **core.FIXED,
    **{"results/reviews/" + n: h for n, h in accepted.FROZEN_INPUTS.items()},
    "results/reviews/student14b_RL_runtime_profile_adoption_v1.json": (
        "18569276fcd77d2e2df6ac6f67b8f69ca2e4fbbc22cf1f3bcc9157a5e3398c78"
    ),
}
PRIOR = "artifacts/student14b-rl/train-public-preflight-v2/selection.json"
PRIOR_SHA = "aad191a6589f64b5cdc223b79e38487f91e7785927045d2c924841cc41aa963e"
DATASET = "artifacts/t6b/production-v1"
PREFLIGHT_FILES = ("__init__.py", "protocol.py", "selectors.py", "preflight.py")


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def path(name: str, root: Path = ROOT) -> Path:
    p = Path(name)
    require(
        not p.is_absolute() and str(p) == name and ".." not in p.parts,
        "project-relative path required",
    )
    result = root / p
    require(result.resolve() == result.absolute(), "no path redirects")
    return result


def save(p: Path, value: Any) -> None:
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(canonical(value) + b"\n")
        f.flush()
        os.fsync(f.fileno())


def preflight_sources() -> tuple[Path, ...]:
    # This finite list stays frozen when later runner modules are added.
    return (
        tuple(ROOT / "tools/student_rlvr16" / n for n in PREFLIGHT_FILES)
        + core.source_paths()
        + (
            ROOT / "tools/student_rl14b_eval/contracts.py",
            ROOT / "tools/student_rl14b/selectors.py",
            ROOT / "src/cmt_rl/dataset_sealed.py",
            ROOT / "src/cmt_rl/dataset_sealed_protocol.py",
            ROOT / "src/cmt_rl/dataset_protocol.py",
            ROOT / "src/cmt_rl/public_tasks.py",
        )
    )


def entry(g: dict[str, Any], field: str, root: Path = ROOT) -> Path:
    e = g[field]
    p = path(e["path"], root)
    require(
        g["inputs_sha256"].get(e["path"]) == e["sha256"] and file_sha(p) == e["sha256"],
        "exact pinned entry",
    )
    return p


def validate(
    g: dict[str, Any],
    stage: str,
    output: Path,
    *,
    root: Path = ROOT,
    required: tuple[Path, ...] | None = None,
) -> None:
    require(sys.flags.optimize == 0 and stage in ("select", "tokenize"), "new stage only; no -O")
    expected = dict(
        version=f"student14b-RLVR16-{stage}-grant-v1",
        stage=stage,
        allow_train_metadata_read=True,
        allow_train_public_read=stage == "tokenize",
        allow_tokenizer=stage == "tokenize",
        allow_model=False,
        allow_gpu=False,
        allow_private_references=False,
        allow_optimizer=False,
        allow_rlaif=False,
        output=str(output.relative_to(root)),
        dataset_root=DATASET,
        updates=16,
        groups=64,
        samples_per_group=4,
        automatic_retry=False,
    )
    require(
        all(type(g.get(k)) is type(v) and g.get(k) == v for k, v in expected.items()),
        "exact separate RLVR16 stage grant",
    )
    require(
        not any(k in g for k in ("upstream_t7_passed", "t7_acceptance_record")),
        "legacy flags forbidden",
    )
    pins = g["inputs_sha256"]
    for n, h in FIXED.items():
        require(pins.get(n) == h, "frozen protocol/profile")
    require(
        g["prior_selection"] == dict(path=PRIOR, sha256=PRIOR_SHA), "exact prior16/dev8 metadata"
    )
    require(
        g["dataset_content_sha256"] == pins.get(DATASET + "/content_manifest.json"),
        "dataset metadata identity",
    )
    for n in (
        DATASET + "/COMPLETE.json",
        DATASET + "/execution.json",
        DATASET + "/content_manifest.json",
    ):
        require(n in pins, "complete metadata header pins")
    for p in preflight_sources() if required is None else required:
        require(pins.get(str(p.relative_to(root))) == file_sha(p), "reviewed source pins")
    metadata_names = {
        DATASET + "/" + n for n in ("content_manifest.json", "COMPLETE.json", "execution.json")
    }
    if stage == "tokenize":
        metadata_names.add(DATASET + "/public_train.jsonl")
    require(
        all(not n.startswith(DATASET + "/") or n in metadata_names for n in pins),
        "ungranted dataset views cannot be byte-read",
    )
    for n, h in pins.items():
        require(file_sha(path(n, root)) == h, "input hash")
    entry(g, "prior_selection", root)
    if stage == "tokenize":
        entry(g, "selection", root)
        entry(g, "selection_freeze", root)
        require(
            g.get("public_view_scope") == "entire_train_public_view_no_private",
            "explicit public TRAIN view scope",
        )
        require(DATASET + "/public_train.jsonl" in pins, "TRAIN public bytes pinned")
        require(g.get("python") == ".venv-train/bin/python", "accepted training interpreter")
    else:
        require(g.get("python") == ".venv/bin/python", "metadata CPU interpreter")


def prepare(args: Any, stage: str) -> dict[str, Any]:
    g: dict[str, Any] = json.loads(args.grant.read_bytes())
    validate(g, stage, args.output)
    require(
        (ROOT / g["python"]).absolute() == Path(sys.executable).absolute()
        and file_sha(Path(sys.executable).resolve()) == g["python_sha256"],
        "actual interpreter",
    )
    if stage == "tokenize":
        core.verify_import_profile(g)
    require(not args.output.exists(), "fresh output; no retry")
    args.output.mkdir(parents=True, mode=0o700)
    save(
        args.output / "freeze.json",
        dict(
            stage=stage,
            grant_sha256=file_sha(args.grant),
            grant=g,
            source_sha256={str(p.relative_to(ROOT)): file_sha(p) for p in preflight_sources()},
        ),
    )
    return g
