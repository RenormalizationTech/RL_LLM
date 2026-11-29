"""Prepare public packets, supervise GPU stages, or run separately authorized CPU score."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tools.student_feasibility import runtime_14b_r3 as native
from tools.student_rl14b import runtime
from tools.student_rl14b.contracts import file_sha
from tools.student_rl14b_eval.adapter import copy_frozen_adapter
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr16.deadlines import Deadline
from tools.student_rlvr_reserved import admission, evaluation, pipeline, selection, training
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as prior
from tools.student_rollout_screen.device import require_headroom, require_logical_device
from tools.student_rollout_screen.runner import occupancy

PARENT_PID = "RESERVED_RLVR_PPID"
SOFT_END = "RESERVED_RLVR_SOFT_END"
GRANT_HASH = "RESERVED_RLVR_GRANT_SHA256"


def load_runtime(out: Path, gpu: int, snapshot: Path, trainable: bool):
    uuid = prior.GPU_UUIDS[gpu]
    seen = occupancy(uuid)
    p.save(out / "launch-occupancy.json", seen)
    require_headroom(uuid, os.environ.get("CUDA_VISIBLE_DEVICES", ""), seen["gpu"])
    import torch

    p.require(torch.cuda.device_count() == 1, "one visible GPU")
    require_logical_device(
        uuid,
        1,
        str(torch.cuda.get_device_properties(0).uuid),
        torch.cuda.is_bf16_supported(),
    )
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)
    torch.cuda.reset_peak_memory_stats()
    base = prior.parent()
    audit = prior.read(
        prior.pin(p.path(prior.MODEL_AUDIT), base["inputs_sha256"][prior.MODEL_AUDIT])
    )
    p.require(
        snapshot == Path(audit["snapshot"]) and snapshot.name == native.REVISION,
        "pinned Qwen cache",
    )
    for item in audit["files"]:
        prior.pin(snapshot / item["name"], item["sha256"])
    for path in runtime.input_paths()[-2:]:
        prior.pin(path, base["inputs_sha256"][str(path.relative_to(p.ROOT))])
    torch, model, tok = native.load_runtime(
        SimpleNamespace(output=out, snapshot=snapshot, adapter=runtime.INITIAL_DIR),
        trainable=trainable,
    )
    p.require(
        native.adapter_state_hash(model) == runtime.INITIAL
        and pairing.markers(tok) == training.trajectories.MARKERS,
        "pinned a56 and markers",
    )
    return torch, model, tok


def stage_pin(stage: str, grant_path: Path, spec: dict[str, Any], adapter: str) -> dict[str, Any]:
    return dict(
        arm=stage,
        selection_sha256=spec["selection_sha256"],
        grant_sha256=file_sha(grant_path),
        adapter_sha256=adapter,
    )


def training_report(out: Path, spec: dict[str, Any], reports: list[dict[str, Any]]) -> None:
    p.require([r["update"] for r in reports] == list(range(16)), "exact16 reports")
    manifest = out / "state-16/manifest.json"
    final = prior.read(manifest)
    p.require(final["position"] == {"branch": "rlvr", "next_update": 16}, "exact final16")
    p.save(
        out / "report.json",
        dict(
            status="complete_16_reserved_updates",
            selection_sha256=spec["selection_sha256"],
            optimizer_steps=16,
            final_manifest_sha256=file_sha(manifest),
            final_adapter_sha256=final["adapter_sha256"],
            marker_sha256={f.name: file_sha(f) for f in sorted(out.glob("complete-update-*.json"))},
            families={
                family: {
                    key: sum(row["families"][family][key] for row in reports)
                    for key in ("correct", "mixed_groups", "truncated")
                }
                for family in selection.PREDICATES
            },
        ),
    )


def worker(stage: str, grant_path: Path, gpu: int) -> None:
    p.require(
        gpu in (0, 1)
        and os.environ.get(PARENT_PID) == str(os.getppid())
        and os.environ.get(GRANT_HASH) == file_sha(grant_path),
        "bound supervisor child",
    )
    grant, spec, selected = admission.admit(grant_path, stage)
    folder = grant_path.parent
    out = folder / stage
    gpu_out = out / f"gpu{gpu}"
    gpu_out.mkdir(mode=0o700)
    deadline = Deadline(selection.SOFT_SECONDS)
    deadline.end = float(os.environ[SOFT_END])
    deadline.check("before-model-load")
    final = (
        pipeline.validate_training(folder, grant["train_evidence"], spec)
        if stage == "final16"
        else None
    )
    train_owner = stage == "train" and gpu == 0
    torch, model, tokenizer = load_runtime(gpu_out, gpu, p.path(spec["snapshot"]), train_owner)
    if final is not None:
        copy_frozen_adapter(
            model, folder / "train/state-16/adapter.safetensors", final["adapter_sha256"]
        )
    deadline.check("after-model-load")
    memory_points = []

    def memory(name: str) -> None:
        native.checkpoint(torch, gpu_out, name, memory_points)

    def draw_factory(check):
        return pairing.hf_draw(torch, model, check)

    memory("loaded")
    if stage == "train":
        packets = admission.packets_for(folder, spec, "train")
        if train_owner:

            def check_backward():
                memory(f"backward-{len(memory_points)}")

            def refs(groups):
                return pipeline.selected_references(groups, packets, "train")

            owner = training.Owner(
                model,
                deadline,
                dict(
                    selection_sha256=spec["selection_sha256"],
                    protocol_sha256=grant["protocol_sha256"],
                    branch="rlvr",
                ),
                check_backward,
            )
            reports = pipeline.owner_loop(
                owner,
                out,
                selected["train"],
                packets,
                tokenizer,
                spec["settings"],
                draw_factory,
                refs,
                memory=memory,
            )
            training_report(out, spec, reports)
        else:
            pipeline.rollout_loop(
                model,
                out,
                selected["train"],
                packets,
                draw_factory,
                deadline.end,
                memory=memory,
            )
            p.save(
                gpu_out / "worker-report.json",
                dict(
                    status="complete_16_rollout_shards",
                    optimizer_steps=0,
                    backwards=0,
                ),
            )
    else:
        pins = stage_pin(
            stage,
            grant_path,
            spec,
            final["adapter_sha256"] if final is not None else runtime.INITIAL,
        )
        pipeline.make_eval_shard(
            gpu_out,
            pins,
            gpu,
            selected["dev"],
            admission.packets_for(folder, spec, "dev"),
            model,
            draw_factory(lambda: deadline.check("evaluation-rollout")),
            memory,
            spec,
        )


def launch(stage: str, grant_path: Path) -> int:
    grant, spec, _ = admission.admit(grant_path, stage)
    folder = grant_path.parent
    final = (
        pipeline.validate_training(folder, grant["train_evidence"], spec)
        if stage == "final16"
        else None
    )
    out = folder / stage
    out.mkdir(mode=0o700)
    pins = stage_pin(stage, grant_path, spec, final["adapter_sha256"] if final else runtime.INITIAL)
    shared_end = str(time.monotonic() + selection.SOFT_SECONDS)
    commands = {}
    for index, uuid in enumerate(prior.GPU_UUIDS):
        argv = [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "tools.student_rlvr_reserved.runner",
            "worker",
            stage,
            str(grant_path.relative_to(p.ROOT)),
            "--gpu",
            str(index),
        ]
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=uuid,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            **{
                PARENT_PID: str(os.getpid()),
                SOFT_END: shared_end,
                GRANT_HASH: pins["grant_sha256"],
            },
        )
        commands[uuid] = argv, env
    return pipeline.supervise(out, commands, pins)


def score(grant_path: Path) -> None:
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU score requires hidden CUDA")
    grant, spec, selected = admission.admit(grant_path, "score")
    folder = grant_path.parent
    final = pipeline.validate_training(folder, grant["train_evidence"], spec)
    pins = grant["eval_evidence"]
    p.require(set(pins) == set(evaluation.ARMS), "exact arm evidence inventory")
    for arm in evaluation.ARMS:
        path = prior.pin(folder / f"{arm}.approved.json", pins[arm]["grant"])
        arm_grant, _, _ = admission.admit(path, arm)
        if arm == "final16":
            p.require(arm_grant["train_evidence"] == grant["train_evidence"], "same final16 source")
    packets = admission.packets_for(folder, spec, "dev")
    out = folder / "score"
    out.mkdir(mode=0o700)
    code = 1
    try:
        result = evaluation.score_verified(
            folder,
            selected["dev"],
            packets,
            spec,
            spec["selection_sha256"],
            final["adapter_sha256"],
            pins,
            lambda: pipeline.selected_references(selected["dev"], packets, "dev"),
            prior.tokenizer(prior.parent()),
        )
        p.save(out / "aggregate.json", result)
        code = 0
    finally:
        p.save(out / "exit.json", dict(returncode=code, grant_sha256=file_sha(grant_path)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "launch", "worker", "score"))
    parser.add_argument("values", nargs="+")
    parser.add_argument("--gpu", type=int, choices=(0, 1))
    args = parser.parse_args()
    os.umask(0o077)
    try:
        if args.command in ("prepare", "score"):
            (name,) = args.values
            (admission.prepare if args.command == "prepare" else score)(p.path(name))
        else:
            stage, name = args.values
            p.require(stage in ("train", *evaluation.ARMS), "GPU stage only")
            if args.command == "launch":
                return launch(stage, p.path(name))
            worker(stage, p.path(name), args.gpu)
    except Exception:
        # Preserve the operational diagnosis privately; the outward log is aggregate-only.
        import traceback

        if args.command == "worker" and len(args.values) == 2:
            _, name = args.values
            target = p.path(name).parent / args.values[0] / f"gpu{args.gpu}" / "FAILED.json"
            if target.parent.is_dir() and not target.exists():
                p.save(target, dict(status="incomplete", private_traceback=traceback.format_exc()))
        print(f"{args.command} stopped", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
