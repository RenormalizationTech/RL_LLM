"""Final16 only: original dev8/bundle identity kept separate from new TRAIN64 selection."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, cast

from tools.student_rl14b import runtime as core
from tools.student_rl14b.contracts import digest, file_sha
from tools.student_rl14b_eval.contracts import baseline_binding as baseline_binding
from tools.student_rl14b_eval.contracts import bundle_provenance as bundle_provenance
from tools.student_rl14b_eval.contracts import consumed_inventory as consumed_inventory
from tools.student_rl14b_eval.contracts import decode_reference_values as decode_reference_values
from tools.student_rl14b_eval.contracts import fixed_dev as fixed_dev
from tools.student_rl14b_eval.contracts import load_baseline as load_baseline
from tools.student_rl14b_eval.contracts import reference_approval as reference_approval
from tools.student_rlvr16 import contracts
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr16.deadlines import EVAL_SECONDS

VERSION = "student14b-RLVR16-final16-dev-eval-grant-v1"


def validate_final_state(
    path: Path, sha256: str, report: dict[str, Any], g: dict[str, Any], *, root: Path = p.ROOT
) -> dict[str, Any]:
    p.require(file_sha(path / "manifest.json") == sha256, "exact final manifest")
    body: dict[str, Any] = json.loads((path / "manifest.json").read_bytes())
    p.require(
        body.get("version") == "student14b-minimal-state-v1"
        and body.get("position") == dict(branch="rlvr", next_update=16),
        "exact final16 state only",
    )
    p.require(
        body["bindings"] == contracts.bindings(g),
        "new protocol/source/selection/preflight bindings",
    )
    p.require(
        tuple(
            report.get(k)
            for k in (
                "status",
                "updates",
                "optimizer_steps",
                "final_step16_only",
                "memory_decision",
            )
        )
        == ("RLVR16_sixteen_update_complete", 16, 16, True, "passed"),
        "completed16 only; never partial/interrupted/best",
    )
    p.require(
        report.get("initial_adapter_sha256") == core.INITIAL
        and report.get("final_adapter_sha256") == body["adapter_sha256"]
        and p.path(report["final_state"], root).resolve() == path.resolve(),
        "report/state/original initial",
    )
    p.require(
        set(body["files_sha256"])
        == {"adapter.safetensors", "optimizer.pt", "rng.safetensors", "rng.json"},
        "minimal state inventory",
    )
    for name, h in body["files_sha256"].items():
        p.require(file_sha(path / name) == h, "state integrity")
    # Hash only. NEVER deserialize optimizer/RNG for evaluation.
    return body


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
        stage="final16_dev_eval",
        branch="rlvr",
        groups=8,
        slots=32,
        step=16,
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
        automatic_retry=False,
        eval_safe_seconds=EVAL_SECONDS,
        output=str(output.relative_to(root)),
        dataset_root=p.DATASET,
        python=".venv-train/bin/python",
        gpu_uuid="GPU-aa216da4-ec97-3a00-c0e0-1d658433b27e",
    )
    p.require(
        all(type(g.get(k)) is type(v) and g.get(k) == v for k, v in expected.items()),
        "exact final16 eval-only grant",
    )
    p.require(
        g["selection"] == contracts.SELECTION and g["preflight"] == contracts.PREFLIGHT,
        "exact frozen training selection/preflight",
    )
    pins = g["inputs_sha256"]
    for n, h in p.FIXED.items():
        p.require(pins.get(n) == h, "protocol/profile")
    for q in contracts.source_paths() + core.input_paths() if required is None else required:
        p.require(pins.get(str(q.relative_to(root))) == file_sha(q), "all source/initial pins")
    p.require(
        not any(
            n.startswith(p.DATASET + "/")
            and n
            not in {
                p.DATASET + "/" + x
                for x in ("content_manifest.json", "execution.json", "COMPLETE.json")
            }
            for n in pins
        ),
        "no full role or TRAIN semantic byte-read in eval",
    )
    for n, h in pins.items():
        p.require(file_sha(p.path(n, root)) == h, "pinned bytes")
    for field in (
        "selection",
        "preflight",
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
        "l1_disposition",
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
    ):
        e = g[field]
        p.require(pins.get(e["path"]) == e["sha256"], "exact stage entry")

    def read(field: str) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(p.entry(g, field, root).read_bytes()))

    p.require(
        g["dev_selection"] == dict(path=p.PRIOR, sha256=p.PRIOR_SHA),
        "keep original dev8 bundle selection identity",
    )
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
        p.require(
            g[field] == dict(path=name, sha256=h),
            "exact consumed64 inventories; preserve36pristine",
        )
    dev = fixed_dev(read("s2_selection"), read("dev_selection"))
    p.require(read("selection")["dev"] == read("dev_selection")["dev"], "same exact old dev8/seeds")
    reference_approval(read("reference_approval"), g, dev)
    contracts.check_l1(
        g,
        read("preflight"),
        *(read(k) for k in ("l1_report", "l1_freeze", "l1_acceptance", "l1_disposition")),
    )
    ba = read("branch_acceptance")
    bf = read("branch_freeze")
    source = read("branch_source_acceptance")
    p.require(
        ba.get("version") == "student14b-RLVR16-training-acceptance-v1"
        and ba.get("decision") == "ACCEPTED_completed_sixteen_updates"
        and ba.get("report_sha256") == g["branch_report"]["sha256"]
        and ba.get("final_state_manifest_sha256") == g["final_manifest"]["sha256"],
        "root accepted complete16 only",
    )
    for field in ("selection", "preflight", "l1_report", "l1_freeze", "l1_disposition"):
        p.require(bf["grant"][field] == g[field], "finished branch exact inputs")
    p.require(
        source.get("decision") == "ACCEPTED_RLVR16_runner_source_only", "reviewed new runner source"
    )
    for name, h in source["source_sha256"].items():
        p.require(
            pins.get(name) == h and bf["grant"]["inputs_sha256"].get(name) == h,
            "finished reviewed source bytes",
        )
    state = validate_final_state(
        p.path(g["final_manifest"]["path"], root).parent,
        g["final_manifest"]["sha256"],
        read("branch_report"),
        g,
    )
    p.require(
        state["bindings"]["live_source_sha256"] == digest(bf["source_sha256"]),
        "branch/source freeze",
    )
