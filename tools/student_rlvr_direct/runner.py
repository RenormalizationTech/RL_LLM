"""Prepare and supervise direct-answer generation and separate CPU scoring."""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from dataclasses import asdict

from tools.student_rl14b import runtime, state
from tools.student_rl14b.contracts import file_sha
from tools.student_rl14b_eval.adapter import copy_frozen_adapter
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_holdout import evaluation as holdout
from tools.student_rlvr_holdout.runner import DEADLINE, GRANT, PARENT
from tools.student_rlvr_reserved import pipeline
from tools.student_rlvr_reserved import runner as pilot
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as prior
from tools.student_rollout_screen.runner import occupancy

from . import evaluation, protocol


def worker(path, gpu):
    p.require(
        gpu in (0, 1)
        and os.environ.get(PARENT) == str(os.getppid())
        and os.environ.get(GRANT) == file_sha(path),
        "bounded supervisor worker",
    )
    _, spec = protocol.admit(path, "direct")
    folder = path.parent
    out = folder / "direct" / f"gpu{gpu}"
    out.mkdir(mode=0o700)
    manifest = protocol.final_identity()
    p.require(
        manifest["adapter_sha256"] == spec["final_adapter_sha256"]
        and spec["initial_adapter_sha256"] == runtime.INITIAL,
        "exact model adapters",
    )
    packets = prior.read(prior.pin(folder / "public-packets.json", spec["packet_sha256"]))
    torch, model, _ = pilot.load_runtime(out, gpu, p.path(spec["snapshot"]), False)
    model.eval()
    model.requires_grad_(False)
    model.gradient_checkpointing_disable()
    soft = float(os.environ[DEADLINE])

    def check_deadline():
        if time.monotonic() >= soft:
            raise TimeoutError("direct generation software cap")

    draw = pairing.hf_draw(torch, model, check_deadline)
    points = []
    pilot.native.checkpoint(torch, out, "loaded", points)
    groups = {g["example_id"]: g for g in spec["groups"]}
    slots = evaluation.keys(spec, gpu)
    p.require(len(slots) == 64, "exact direct shard")
    loaded = runtime.INITIAL
    for i, key in enumerate(slots):
        check_deadline()
        arm, eid, _, seed, tail = key
        desired = spec["final_adapter_sha256"] if arm == "final16" else runtime.INITIAL
        if arm == "final16" and loaded != desired:
            adapter = p.path(protocol.PILOT) / "train/state-16/adapter.safetensors"
            prior.pin(adapter, manifest["files_sha256"]["adapter.safetensors"])
            copy_frozen_adapter(model, adapter, desired)
            loaded = desired
        p.require(loaded == desired, "correct adapter per arm")
        prompt = tuple(evaluation.get_packet(packets, arm, groups[eid])["prompt_ids"])
        start = time.monotonic()
        item = holdout.generate(prompt, seed, tail, 4096, draw)
        elapsed = time.monotonic() - start
        holdout.checked(item, prompt, 4096, spec["settings"])
        p.save(
            out / f"draw-{i:03d}.json",
            dict(key=list(key), draw=asdict(item), elapsed_seconds=elapsed),
        )
        pilot.native.checkpoint(torch, out, f"draw-{i:03d}", points)
        p.save(out / f"occupancy-{i:03d}.json", occupancy(prior.GPU_UUIDS[gpu]))
        print(f"direct GPU {gpu} {i + 1}/{len(slots)} draws", flush=True)
    p.require(state.adapter_hash(model) == loaded, "adapter remained frozen")
    pins = evaluation.evidence("direct", spec, file_sha(folder / "protocol.json"), file_sha(path))
    p.save(
        out / "complete.json",
        dict(
            **pins,
            gpu_uuid=prior.GPU_UUIDS[gpu],
            draws={f.name: file_sha(f) for f in sorted(out.glob("draw-*.json"))},
            optimizer_steps=0,
            backwards=0,
        ),
    )


def launch(path):
    _, spec = protocol.admit(path, "direct")
    folder = path.parent
    p.require(
        protocol.final_identity()["adapter_sha256"] == spec["final_adapter_sha256"],
        "pinned accepted final16",
    )
    out = folder / "direct"
    out.mkdir(mode=0o700)
    pins = evaluation.evidence("direct", spec, file_sha(folder / "protocol.json"), file_sha(path))
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        **{
            PARENT: str(os.getpid()),
            DEADLINE: str(time.monotonic() + protocol.SOFT),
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
                "tools.student_rlvr_direct.runner",
                "worker",
                str(path.relative_to(p.ROOT)),
                "--gpu",
                str(i),
            ],
            dict(env, CUDA_VISIBLE_DEVICES=uuid),
        )
        for i, uuid in enumerate(prior.GPU_UUIDS)
    }
    return pipeline.supervise(out, commands, pins, hard_seconds=protocol.HARD)


def score(path):
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only scoring")
    grant, spec = protocol.admit(path, "score")
    folder = path.parent
    protocol.admit(prior.pin(folder / "direct.approved.json", grant["direct"]["grant"]), "direct")
    packets = prior.read(prior.pin(folder / "public-packets.json", spec["packet_sha256"]))
    out = folder / "score"
    out.mkdir(mode=0o700)
    code = 1
    try:
        result = evaluation.score_verified(
            folder,
            spec,
            grant["direct"],
            packets,
            lambda: pipeline.selected_references(spec["groups"], packets["ordinary"], "train"),
            prior.tokenizer(prior.parent()),
        )
        p.save(out / "aggregate.json", result)
        code = 0
    finally:
        p.save(out / "exit.json", dict(returncode=code, grant_sha256=file_sha(path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "launch", "worker", "score", "receipt-pins"))
    parser.add_argument("path")
    parser.add_argument("--gpu", type=int, choices=(0, 1))
    args = parser.parse_args()
    os.umask(0o077)
    path = p.path(args.path)
    if args.command == "worker":
        try:
            worker(path, args.gpu)
        except Exception:
            out = path.parent / "direct" / f"gpu{args.gpu}"
            if out.is_dir() and not (out / "FAILED.json").exists():
                p.save(
                    out / "FAILED.json",
                    dict(status="incomplete", private_traceback=traceback.format_exc()),
                )
            print("direct worker stopped", file=sys.stderr)
            return 1
    elif args.command == "launch":
        return launch(path)
    elif args.command == "prepare":
        protocol.prepare(path)
    elif args.command == "receipt-pins":
        import json

        print(json.dumps(evaluation.receipt_pins(path, "direct"), indent=2))
    else:
        try:
            score(path)
        except Exception:
            print("direct scoring stopped", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
