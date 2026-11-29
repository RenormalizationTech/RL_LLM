"""Launch a single reviewed rank attempt or evaluation arm; score separately on CPU."""

import argparse
import json
import os
import sys
import time
import traceback

from tools.student_rl14b import state
from tools.student_rl14b.contracts import Position, file_sha
from tools.student_rl14b_eval.adapter import copy_frozen_adapter
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr16.deadlines import Deadline
from tools.student_rlvr_reserved import pipeline
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as io

from . import evaluation, lineage, protocol, runtime, training
from . import selection as s

PARENT, GRANT, SOFT = "RLVR_RANK_PARENT", "RLVR_RANK_GRANT", "RLVR_RANK_SOFT_END"


def train_history(folder, stage, grant, spec):
    if stage == "train-r32":
        lineage.final(folder, "train-r8", grant["rank8_evidence"], spec)
    return lineage.history(folder, stage, grant["previous_attempts"], spec)


def eval_checkpoint(folder, stage, grant, spec):
    evidence = grant["training_evidence"]
    p.require(set(evidence) == set(s.TRAIN_G), "exact training evidence for both ranks")
    adapters = {name: lineage.final(folder, name, evidence[name], spec) for name in s.TRAIN_G}
    for i, receipt in enumerate(evidence["train-r32"], 1):
        path = lineage.attempt_grant(folder, "train-r32", i)
        p.require(
            io.read(io.pin(path, receipt["grant"]))["rank8_evidence"] == evidence["train-r8"],
            "rank32 successor uses the same completed rank8 lineage",
        )
    return adapters.get(stage.replace("eval", "train"), (None, spec["initial_adapter_sha256"]))


def train_child(stage, grant, spec, selected, folder, out, gpu, deadline):
    reports, checkpoints, previous_initial = train_history(folder, stage, grant, spec)
    start = len(reports)
    gpu_out = out / f"gpu{gpu}"
    gpu_out.mkdir(mode=0o700)
    rank = 8 if stage == "train-r8" else 32
    torch, model, tokenizer, initial = runtime.load(
        gpu_out, gpu, p.path(spec["snapshot"]), rank, gpu == 0
    )
    p.require(previous_initial in (None, initial), "fresh rank initialization matches lineage")
    deadline.check("after-model-load")
    points = []

    def memory(name):
        io.native.checkpoint(torch, gpu_out, name, points)

    def draw_factory(check):
        return pairing.hf_draw(torch, model, check)

    memory("loaded")
    groups = protocol.groups_for(selected, "train")
    packets = protocol.packets_for(folder, spec, groups, "train")
    if gpu == 0:
        fixed = lineage.bindings(folder, stage, spec)
        owner = training.owner_for(
            model, deadline, fixed, lambda: memory(f"backward-{len(points):05d}")
        )
        if start:
            owner.position = state.load(checkpoints[start][0], model, owner.optimizer, fixed)
            p.require(
                owner.position == Position("rlvr", start)
                and all(param.grad is None for param in model.parameters()),
                "resume only committed adapter/AdamW/RNG/data position",
            )
        training.run_owner(
            owner,
            out,
            selected["train"],
            packets,
            tokenizer,
            spec["settings"],
            draw_factory,
            lambda group: pipeline.selected_references(group, packets, "train"),
            memory,
        )
        policy = reports[-1]["adapter_sha256"] if start else initial
        markers = {f.name: file_sha(f) for f in out.glob("complete-update-*.json")}
        lineage.check_commits(out, markers, start, fixed, policy, reports, checkpoints)
        p.require(len(reports) == s.UPDATES, "complete rank before final report")
        p.save(out / "report.json", lineage.summary(spec, reports, checkpoints, initial))
    else:
        training.run_worker(
            model, out, start, selected["train"], packets, draw_factory, deadline, memory, initial
        )
        p.save(
            gpu_out / "worker-report.json",
            dict(optimizer_steps=0, backwards=0, rollout_shards=s.UPDATES - start),
        )


def eval_child(stage, path, grant, spec, selected, folder, out, gpu, deadline):
    adapter, desired = eval_checkpoint(folder, stage, grant, spec)
    rank = 32 if stage == "eval-r32" else 8
    gpu_out = out / f"gpu{gpu}"
    gpu_out.mkdir(mode=0o700)
    torch, model, _, _ = runtime.load(gpu_out, gpu, p.path(spec["snapshot"]), rank, False)
    if adapter is not None:
        copy_frozen_adapter(model, adapter, desired)
    deadline.check("after-model-load")
    points = []
    groups = selected["holdout"]
    packets = protocol.packets_for(folder, spec, groups, "holdout")
    evaluation.run_shard(
        gpu_out,
        evaluation.pins(path, stage, desired),
        gpu,
        groups,
        packets,
        spec["settings"],
        model,
        pairing.hf_draw(torch, model, lambda: deadline.check("holdout-rollout")),
        lambda key: io.native.checkpoint(torch, gpu_out, key, points),
    )


def worker(stage, path, gpu):
    p.require(
        gpu in (0, 1)
        and os.environ.get(PARENT) == str(os.getppid())
        and os.environ.get(GRANT) == file_sha(path)
        and os.environ.get("CUDA_VISIBLE_DEVICES") == io.GPU_UUIDS[gpu],
        "exact supervisor and isolated GPU mapping",
    )
    grant, spec, selected = protocol.admit(path, stage)
    folder = path.parent
    train = stage in s.TRAIN_G
    out = lineage.attempt_dir(folder, stage, grant["attempt"]) if train else folder / stage
    deadline = Deadline()
    deadline.end = float(os.environ[SOFT])
    deadline.check("before-model-load")
    if train:
        train_child(stage, grant, spec, selected, folder, out, gpu, deadline)
    else:
        eval_child(stage, path, grant, spec, selected, folder, out, gpu, deadline)


def launch(stage, path):
    p.require(stage in s.TRAIN_G + s.EVAL_G, "GPU stage only")
    grant, spec, _ = protocol.admit(path, stage)
    folder = path.parent
    if stage in s.TRAIN_G:
        reports, _, _ = train_history(folder, stage, grant, spec)
        n = grant["attempt"]
        out = lineage.attempt_dir(folder, stage, n)
        out.parent.mkdir(mode=0o700, exist_ok=True)
        common = lineage.pins(path, stage, len(reports), n)
        hard, soft = s.TRAIN_HARD, s.TRAIN_SOFT
    else:
        _, adapter = eval_checkpoint(folder, stage, grant, spec)
        out = folder / stage
        common = evaluation.pins(path, stage, adapter)
        hard, soft = s.EVAL_HARD, s.EVAL_SOFT
    out.mkdir(mode=0o700)
    shared = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        **{PARENT: str(os.getpid()), GRANT: file_sha(path), SOFT: str(time.monotonic() + soft)},
    )
    commands = {
        uuid: (
            [
                sys.executable,
                "-B",
                "-u",
                "-m",
                "tools.student_rlvr_rank.runner",
                "worker",
                stage,
                str(path.relative_to(p.ROOT)),
                "--gpu",
                str(gpu),
            ],
            dict(shared, CUDA_VISIBLE_DEVICES=uuid),
        )
        for gpu, uuid in enumerate(io.GPU_UUIDS)
    }
    return pipeline.supervise(out, commands, common, hard_seconds=hard)


def score(path):
    p.require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU score only")
    grant, spec, selected = protocol.admit(path, "score")
    folder = path.parent
    out = folder / "score"
    out.mkdir(mode=0o700)
    code = 1
    try:
        evidence = grant["evaluation_evidence"]
        p.require(set(evidence) == set(s.EVAL_G), "exact three arm receipts")
        groups = selected["holdout"]
        packets = protocol.packets_for(folder, spec, groups, "holdout")
        merged = {}
        training_evidence = None
        for stage in s.EVAL_G:
            path_eval = io.pin(folder / f"{stage}.approved.json", evidence[stage]["grant"])
            eval_grant, _, _ = protocol.admit(path_eval, stage)
            if training_evidence is None:
                training_evidence = eval_grant["training_evidence"]
            p.require(training_evidence == eval_grant["training_evidence"], "same training lineage")
            _, adapter = eval_checkpoint(folder, stage, eval_grant, spec)
            merged[stage] = evaluation.verify(
                folder,
                evaluation.pins(path_eval, stage, adapter),
                evidence[stage],
                groups,
                packets,
                spec["settings"],
            )
        result = evaluation.score(
            merged,
            groups,
            lambda: pipeline.selected_references(groups, packets, "train"),
            io.tokenizer(io.parent()),
            spec["settings"],
            spec["inference"],
        )
        p.save(out / "aggregate.json", result)
        code = 0
    finally:
        p.save(out / "exit.json", dict(returncode=code, grant_sha256=file_sha(path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("prepare", "validate", "launch", "worker", "score", "receipts")
    )
    parser.add_argument("args", nargs="+")
    parser.add_argument("--gpu", type=int, choices=(0, 1))
    a = parser.parse_args()
    os.umask(0o077)
    if a.command == "prepare":
        protocol.prepare(p.path(a.args[0]))
    elif a.command == "validate":
        protocol.validate(p.path(a.args[0]))
    elif a.command == "score":
        try:
            score(p.path(a.args[0]))
        except Exception:
            print("scoring stopped; inspect score exit", file=sys.stderr)
            return 1
    elif a.command == "receipts":
        folder, stage, *attempt = a.args
        p.require(stage in s.TRAIN_G + s.EVAL_G, "phase receipt")
        rows = (
            lineage.capture(p.path(folder), stage, int(attempt[0]))
            if stage in s.TRAIN_G
            else evaluation.capture(p.path(folder), stage)
        )
        print(json.dumps(rows, indent=2))
    else:
        stage, name = a.args
        path = p.path(name)
        if a.command == "launch":
            return launch(stage, path)
        try:
            worker(stage, path, a.gpu)
        except Exception:
            # Worker stdout/stderr is a private owned supervisor log.
            traceback.print_exc()
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
