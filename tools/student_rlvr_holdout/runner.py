"""Supervise the two holdout stages, then run separately authorized CPU scoring."""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tools.student_rl14b import runtime, state
from tools.student_rl14b.contracts import file_sha
from tools.student_rl14b_eval.adapter import copy_frozen_adapter
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_holdout import evaluation, protocol
from tools.student_rlvr_reserved import pipeline
from tools.student_rlvr_reserved import runner as pilot
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as prior
from tools.student_rollout_screen.runner import occupancy

PARENT = "RLVR_HOLDOUT_PARENT"
DEADLINE = "RLVR_HOLDOUT_SOFT_END"
GRANT = "RLVR_HOLDOUT_GRANT"


def evidence(stage: str, grant_path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    return dict(
        stage=stage,
        cap=protocol.CAP[stage],
        grant_sha256=file_sha(grant_path),
        protocol_sha256=file_sha(grant_path.parent / "protocol.json"),
        initial_adapter_sha256=spec["initial_adapter_sha256"],
        final_adapter_sha256=spec["final_adapter_sha256"],
    )


def worker(stage: str, grant_path: Path, gpu: int) -> None:
    p.require(
        gpu in (0, 1)
        and os.environ.get(PARENT) == str(os.getppid())
        and os.environ.get(GRANT) == file_sha(grant_path),
        "bounded supervisor worker",
    )
    _, spec = protocol.admit(grant_path, stage)
    out = grant_path.parent / stage / f"gpu{gpu}"
    out.mkdir(mode=0o700)
    manifest = protocol.final_identity()
    p.require(
        manifest["adapter_sha256"] == spec["final_adapter_sha256"]
        and spec["initial_adapter_sha256"] == runtime.INITIAL,
        "exact model adapters",
    )
    packets = prior.read(
        prior.pin(grant_path.parent / "public-packets.json", spec["packet_sha256"])
    )
    torch, model, _ = pilot.load_runtime(out, gpu, p.path(spec["snapshot"]), False)
    model.eval()
    model.requires_grad_(False)
    model.gradient_checkpointing_disable()
    soft = float(os.environ[DEADLINE])

    def check_deadline():
        if time.monotonic() >= soft:
            raise TimeoutError(f"{stage} software cap")

    draw = pairing.hf_draw(torch, model, check_deadline)
    points: list[dict[str, Any]] = []
    pilot.native.checkpoint(torch, out, "loaded", points)
    groups = {g["example_id"]: g for g in spec["groups"]}
    rows = evaluation.keys(spec, stage, gpu)
    p.require(len(rows) == spec["output_counts"][stage] // 2, "exact shard slot count")
    loaded = runtime.INITIAL
    for i, key in enumerate(rows):
        arm, eid, _, seed, tail = key
        desired = spec["final_adapter_sha256"] if arm == "final16" else runtime.INITIAL
        if arm == "final16" and loaded != desired:
            adapter = p.path(protocol.PILOT) / "train/state-16/adapter.safetensors"
            prior.pin(adapter, manifest["files_sha256"]["adapter.safetensors"])
            copy_frozen_adapter(model, adapter, desired)
            loaded = desired
        p.require(loaded == desired, "correct arm load order")
        pack = evaluation.get_packet(packets, arm, groups[eid])
        prompt = tuple(pack["prompt_ids"])
        item = evaluation.generate(prompt, seed, tail, protocol.CAP[stage], draw)
        evaluation.checked(item, prompt, protocol.CAP[stage], spec["settings"])
        p.save(out / f"draw-{i:03d}.json", dict(key=list(key), draw=asdict(item)))
        pilot.native.checkpoint(torch, out, f"draw-{i:03d}", points)
        p.save(out / f"occupancy-{i:03d}.json", occupancy(prior.GPU_UUIDS[gpu]))
        print(f"{stage} GPU {gpu}: {i + 1}/{len(rows)} draws", flush=True)
    p.require(state.adapter_hash(model) == loaded, "adapter remained frozen")
    p.save(
        out / "complete.json",
        dict(
            **evidence(stage, grant_path, spec),
            gpu_uuid=prior.GPU_UUIDS[gpu],
            draws={file.name: file_sha(file) for file in sorted(out.glob("draw-*.json"))},
            optimizer_steps=0,
            backwards=0,
        ),
    )


def launch(stage: str, grant_path: Path) -> int:
    _, spec = protocol.admit(grant_path, stage)
    folder = grant_path.parent
    p.require(
        protocol.final_identity()["adapter_sha256"] == spec["final_adapter_sha256"],
        "pinned accepted final16",
    )
    out = folder / stage
    out.mkdir(mode=0o700)
    hard = protocol.HARD[stage]
    pins = evidence(stage, grant_path, spec)
    env_common = dict(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        **{
            PARENT: str(os.getpid()),
            DEADLINE: str(time.monotonic() + hard - protocol.SOFT_MARGIN),
            GRANT: pins["grant_sha256"],
        },
    )
    commands = {
        uuid: (
            [
                sys.executable,
                "-B",
                "-u",
                "-m",
                "tools.student_rlvr_holdout.runner",
                "worker",
                stage,
                str(grant_path.relative_to(p.ROOT)),
                "--gpu",
                str(index),
            ],
            dict(os.environ, CUDA_VISIBLE_DEVICES=uuid, **env_common),
        )
        for index, uuid in enumerate(prior.GPU_UUIDS)
    }
    return pipeline.supervise(out, commands, pins, hard_seconds=hard)


def score(grant_path: Path) -> None:
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only scoring")
    grant, spec = protocol.admit(grant_path, "score")
    folder = grant_path.parent
    p.require(set(grant["stages"]) == set(protocol.CAP), "exact main and diagnostic stages")
    for stage in protocol.CAP:
        path = prior.pin(folder / f"{stage}.approved.json", grant["stages"][stage]["grant"])
        protocol.admit(path, stage)
    packets = prior.read(prior.pin(folder / "public-packets.json", spec["packet_sha256"]))
    out = folder / "score"
    out.mkdir(mode=0o700)
    code = 1
    try:
        result = evaluation.score_verified(
            folder,
            spec,
            grant["stages"],
            packets,
            lambda: pipeline.selected_references(spec["groups"], packets["ordinary"], "train"),
            prior.tokenizer(prior.parent()),
        )
        p.save(out / "aggregate.json", result)
        code = 0
    finally:
        p.save(out / "exit.json", dict(returncode=code, grant_sha256=file_sha(grant_path)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "launch", "worker", "score"))
    parser.add_argument("args", nargs="+")
    parser.add_argument("--gpu", type=int, choices=(0, 1))
    options = parser.parse_args()
    os.umask(0o077)
    try:
        if options.command in ("prepare", "score"):
            (name,) = options.args
            (protocol.prepare if options.command == "prepare" else score)(p.path(name))
        else:
            stage, name = options.args
            p.require(stage in protocol.CAP, "exact GPU stage")
            if options.command == "launch":
                return launch(stage, p.path(name))
            worker(stage, p.path(name), options.gpu)
    except Exception:
        # Keep tracebacks private and expose only the stage status on stdout/stderr.
        if options.command == "worker" and len(options.args) == 2:
            import traceback

            stage, name = options.args
            out = p.path(name).parent / stage / f"gpu{options.gpu}"
            if out.is_dir() and not (out / "FAILED.json").exists():
                p.save(
                    out / "FAILED.json",
                    dict(status="incomplete", private_traceback=traceback.format_exc()),
                )
        print(f"{options.command} stopped", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
