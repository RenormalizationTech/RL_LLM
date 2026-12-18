"""Freeze and run the P1 study's P0 and P1 evaluations on two local GPUs."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from tools.rlaif import p1_online as online
from tools.rlaif import p1_replication_eval as evaluation
from tools.student_rl14b.contracts import digest, file_sha

ROOT = online.REPO / "artifacts/p1-replication-v1"
evidence = online.evidence
P0_CONTRASTS = [["grpo", "base"], ["ppo", "base"], ["ppo", "grpo"]]
P1_CONTRASTS = [["grpo-seed2", "base"], ["grpo-seed1", "shuffled"]]


def status(message):
    with (ROOT / "STATUS.md").open("a") as handle:
        handle.write(f"\n- {time.strftime('%b %d %H:%M:%S %Z')}. {message}\n")
        handle.flush()
        os.fsync(handle.fileno())


def protocol_pin():
    doc = (online.REPO / "docs/rlaif.md").read_text()
    section = doc.split("### Replication protocol\n", 1)[1].split("\n## ", 1)[0]
    return digest(section.strip())


def evaluation_plan(folder, stage, parent, excluded, policies, contrasts, upstream):
    info = evaluation.make_panel(folder, stage, excluded)
    plan = {
        "version": "p1-replication-v1",
        "stage": stage,
        "replication_protocol_sha256": protocol_pin(),
        "upstream": upstream,
        "sampler": parent["sampler"],
        "split": parent["split"],
        "reserve": parent["reserve"],
        "devices": parent["devices"],
        "worker_environment": parent["worker_environment"],
        "panel": info,
        "policies": policies,
        "contrasts": contrasts,
        "sources": {
            path.name: file_sha(path) for path in (Path(__file__), Path(evaluation.__file__))
        },
    }
    evidence._confirm(folder / "plan.json", plan)
    return file_sha(folder / "plan.json")


def freeze_p0():
    parent, binding, excluded = evaluation.archived_inputs()
    with evidence._locked(ROOT / "p0"):
        pin = evaluation_plan(
            ROOT / "p0",
            "p0",
            parent,
            excluded,
            evaluation.p0_policies(parent, binding),
            P0_CONTRASTS,
            {
                "plan_sha256": evaluation.ARCHIVE_PIN,
                "checkpoints_sha256": evaluation.ARCHIVE_BINDING,
                "historical_exclusions_sha256": parent["evaluation"]["excluded_sha256"],
                "online_evaluation_public_sha256": parent["evaluation"]["public_sha256"],
            },
        )
    status(f"Froze [P0 plan](p0/plan.json) `{pin}` with 128 groups and 6,745 exclusions.")
    return pin


def read_plan(stage, pin):
    if not evidence._digest(pin):
        raise ValueError("A frozen plan SHA-256 is required")
    plan = evidence._read(ROOT / stage / "plan.json", pin)
    if (
        plan["stage"] != stage
        or plan["replication_protocol_sha256"] != protocol_pin()
        or plan["panel"]["cases"] != 128
        or plan["panel"]["draws"] != 2
        or plan["panel"]["replicates"] != 10_000
        or (plan["sampler"]["max_new_tokens"], plan["split"], plan["reserve"]) != (3072, 2816, 256)
        or any(file_sha(Path(__file__).parent / n) != h for n, h in plan["sources"].items())
    ):
        raise ValueError("The frozen evaluation protocol or source changed")
    online.read_plan(evaluation.ARCHIVE, evaluation.ARCHIVE_PIN)
    return plan


def jobs(plan, work, commands):
    """Launch disjoint foreground worker processes and collect each exit status."""
    logs = work / "logs"
    logs.mkdir(mode=0o700, exist_ok=True)
    children = []
    try:
        for label, gpu, module, args in commands:
            dev = plan["devices"][gpu]
            cmd = [
                "taskset",
                "-c",
                ",".join(map(str, dev["cpu_affinity"])),
                sys.executable,
                "-B",
                "-u",
                "-m",
                module,
                *args,
            ]
            env = {
                **os.environ,
                **plan["worker_environment"],
                "CUDA_VISIBLE_DEVICES": dev["gpu_uuid"],
                "PYTHONPATH": os.pathsep.join(map(str, (online.REPO / "src", online.REPO))),
            }
            path = logs / f"{label}-{time.time_ns()}.log"
            with path.open("x") as log:
                child = subprocess.Popen(
                    cmd, cwd=online.REPO, env=env, stdout=log, stderr=subprocess.STDOUT
                )
            children.append((label, child))
            rel = path.relative_to(ROOT)
            status(f"Started {label}, PID {child.pid}. Log `{rel}`. Command `{shlex.join(cmd)}`.")
        result = {label: child.wait() for label, child in children}
        status(
            "Worker exit codes "
            + ", ".join(f"{label}={code}" for label, code in result.items())
            + "."
        )
        return result
    except BaseException:
        for _, child in children:
            if child.poll() is None:
                child.terminate()
        for _, child in children:
            child.wait()
        raise


def require_p0(pin, score_pin):
    plan = read_plan("p0", pin)
    folder = ROOT / "p0"
    result = evidence._read(folder / "scores.json", score_pin)
    if (
        result["plan_sha256"] != pin
        or result["shards"] != evaluation.shard_pins(folder)
        or not result["audited"]
        or result["advance"] is not True
        or set(result["counts"]) != set(plan["policies"])
        or any(c["draws"] != 256 for c in result["counts"].values())
        or not evaluation.gate_passed(result["paired"])
    ):
        raise ValueError("P1 requires complete audited P0 evidence with a positive lower bound")
    return plan, result


def run(stage, pin):
    plan = read_plan(stage, pin)
    folder = ROOT / stage
    with evidence._locked(folder / "controller"):
        if stage == "p1-eval":
            require_p0(plan["upstream"]["p0_plan_sha256"], plan["upstream"]["p0_score_sha256"])
        if not (folder / "scores.json").exists():
            codes = jobs(
                plan,
                folder,
                [
                    (
                        f"{stage}-gpu{gpu}",
                        gpu,
                        "tools.rlaif.p1_replication",
                        ["worker", stage, "--sha256", pin, "--gpu", str(gpu)],
                    )
                    for gpu in (0, 1)
                ],
            )
            if any(codes.values()):
                raise RuntimeError(f"{stage} worker failed; complete captures are required")
        result = evaluation.score(folder, plan, pin)
        score_pin = file_sha(folder / "scores.json")
        status(f"Verified [{stage} score receipt]({stage}/scores.json) `{score_pin}`.")
        if stage == "p0":
            lower = result["paired"]["exact"]["grpo_minus_base"]["ci95_points"][0]
            status(
                f"P0 advance={result['advance']}. "
                f"GRPO-minus-base full exact lower bound {lower:.6f} points."
            )
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("freeze-p0")
    for mode in ("run", "worker"):
        cmd = commands.add_parser(mode)
        cmd.add_argument("stage", choices=("p0", "p1-eval"))
        cmd.add_argument("--sha256", required=True)
        if mode == "worker":
            cmd.add_argument("--gpu", type=int, choices=(0, 1), required=True)
    args = parser.parse_args()
    if args.mode == "freeze-p0":
        print(freeze_p0())
    elif args.mode == "run":
        run(args.stage, args.sha256)
    else:
        plan = read_plan(args.stage, args.sha256)
        if args.stage == "p1-eval":
            require_p0(plan["upstream"]["p0_plan_sha256"], plan["upstream"]["p0_score_sha256"])
        evaluation.capture(ROOT / args.stage, plan, args.sha256, args.gpu)


if __name__ == "__main__":
    main()
