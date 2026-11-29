"""Fresh exact-geometry synthetic L1 only. Never a live grant or pilot initialization."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from tools.student_rl14b import runtime as core
from tools.student_rl14b.contracts import digest, file_sha
from tools.student_rlvr16 import protocol as p

VERSION = "student14b-RLVR16-L1-grant-v2"
BACKWARD_CHECKS = 32


def source_paths() -> tuple[Path, ...]:
    return p.preflight_sources() + tuple(
        p.ROOT / "tools/student_rlvr16" / n for n in ("l1_contracts.py", "l1.py")
    )


def validate_inputs(g: dict[str, Any], pre: dict[str, Any], sf: dict[str, Any]) -> None:
    p.require(
        pre.get("status") == "complete_RLVR16_train_public_preflight"
        and pre.get("partition") == "train"
        and pre.get("development_role") is None
        and pre.get("train_groups") == 64
        and pre.get("dev_groups") == 8
        and pre.get("max_new_tokens") == 4096
        and pre.get("model_loaded") is False
        and pre.get("private_reference_access") is False,
        "real64-group TRAIN-public preflight required",
    )
    p.require(
        pre.get("selection_sha256") == g["train_selection"]["sha256"]
        and pre.get("protocol_adoption_sha256") == p.FIXED[p.ADOPTION],
        "exact new selection/protocol",
    )
    p.require(
        type(pre.get("prompt_max")) is int
        and pre["prompt_max"] == g["prompt_max"]
        and pre.get("L1_sequence_tokens") == pre["prompt_max"] + 4096 == g["sequence_tokens"],
        "exact fresh synthetic geometry",
    )
    p.require(
        sf.get("stage") == "tokenize" and sf["grant"]["selection"] == g["train_selection"],
        "tokenizer source/grant freeze",
    )
    for name, h in sf["source_sha256"].items():
        p.require(g["inputs_sha256"].get(name) == h, "pinned tokenizer source")


def validate(
    g: dict[str, Any],
    output: Path,
    *,
    root: Path = p.ROOT,
    required: tuple[Path, ...] | None = None,
) -> None:
    p.require(sys.flags.optimize == 0, "no -O")
    expected = dict(
        version=VERSION,
        stage="L1_optimizer_smoke",
        branch="smoke",
        synthetic_only=True,
        real_updates=2,
        prompt_max=1015,
        sequence_tokens=5111,
        manual_backward_checks=BACKWARD_CHECKS,
        max_new_tokens=4096,
        initial_adapter_sha256=core.INITIAL,
        allow_model_load=True,
        allow_gpu=True,
        allow_optimizer=True,
        allow_train_public=False,
        allow_private_references=False,
        allow_raw_data=False,
        allow_live_judge=False,
        allow_rlaif=False,
        automatic_retry=False,
        output=str(output.relative_to(root)),
        gpu_uuid="GPU-aa216da4-ec97-3a00-c0e0-1d658433b27e",
        python=".venv-train/bin/python",
    )
    p.require(
        all(type(g.get(k)) is type(v) and g.get(k) == v for k, v in expected.items()),
        "new scoped fresh-L1 grant required",
    )
    pins = g["inputs_sha256"]
    for n, h in p.FIXED.items():
        p.require(pins.get(n) == h, "frozen protocol/profile")
    for q in source_paths() + core.input_paths() if required is None else required:
        p.require(
            pins.get(str(q.relative_to(root))) == file_sha(q), "all source/runtime/initial pins"
        )
    # This synthetic stage never opens a TRAIN view, public tokens or a selection payload.
    p.require(
        not any(n.startswith(p.DATASET + "/") or n.endswith("public_tokens.jsonl") for n in pins),
        "no dataset/token payload pins for synthetic L1",
    )
    for n, h in pins.items():
        p.require(file_sha(p.path(n, root)) == h, "pinned bytes")
    for field in ("train_selection", "train_preflight", "preflight_freeze"):
        e = g[field]
        p.require(pins.get(e["path"]) == e["sha256"], "preflight prerequisite pin")
    pre = json.loads(p.entry(g, "train_preflight", root).read_bytes())
    sf = json.loads(p.entry(g, "preflight_freeze", root).read_bytes())
    validate_inputs(g, pre, sf)


def bindings(g: dict[str, Any]) -> dict[str, str]:
    return dict(
        core.bindings("smoke"),
        rlvr16_adoption=p.FIXED[p.ADOPTION],
        rlvr16_selection_sha256=g["train_selection"]["sha256"],
        rlvr16_preflight_sha256=g["train_preflight"]["sha256"],
        live_source_sha256=digest(
            {str(q.relative_to(p.ROOT)): file_sha(q) for q in source_paths()}
        ),
    )


def prepare(grant: Path, output: Path) -> dict[str, Any]:
    g: dict[str, Any] = json.loads(grant.read_bytes())
    validate(g, output)
    p.require(
        (p.ROOT / g["python"]).absolute() == Path(sys.executable).absolute()
        and file_sha(Path(sys.executable).resolve()) == g["python_sha256"],
        "actual training interpreter",
    )
    core.verify_import_profile(g)
    p.require(not output.exists(), "fresh output; no retry")
    output.mkdir(parents=True, mode=0o700)
    p.save(
        output / "freeze.json",
        dict(
            stage="RLVR16_L1_optimizer_smoke",
            grant_sha256=file_sha(grant),
            grant=g,
            source_sha256={str(q.relative_to(p.ROOT)): file_sha(q) for q in source_paths()},
            initial_adapter_sha256=core.INITIAL,
        ),
    )
    return g
