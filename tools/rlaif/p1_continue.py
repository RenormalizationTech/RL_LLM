"""Continue the frozen P1 overnight comparison from its verified smoke evidence."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from math import isfinite
from pathlib import Path
from unittest.mock import patch

from tools.rlaif import p1_online as online
from tools.rlaif import p1_online_eval as evaluation
from tools.student_rl14b.contracts import file_sha

PARENT = online.ROOT / "run-01"
PARENT_PIN = "89b18784b33e36b12ec9b3c208c4854cfa111d23aed4a0b715fc36ed1894d56a"
OUT = online.ROOT / "run-02-continuation"
CONTINUATION_DEADLINE = 1797472800  # 2026-12-16 21:00 EST
evidence = online.evidence


def proposal():
    plan = online.read_plan(PARENT, PARENT_PIN)
    return {
        **plan,
        "deadline": CONTINUATION_DEADLINE,
        "continuation": {
            "parent": str(PARENT.relative_to(online.ROOT)),
            "parent_sha256": PARENT_PIN,
            "path": str(OUT.relative_to(online.ROOT)),
            "source_sha256": file_sha(Path(__file__)),
        },
    }


def freeze():
    plan = proposal()
    info = plan["evaluation"]
    with evidence._locked(OUT):
        for name, pin in (
            ("public", info["public_sha256"]),
            ("oracle", info["oracle_sha256"]),
            ("excluded-groups", info["excluded_sha256"]),
        ):
            body = evidence._read(PARENT / f"{name}.json", pin)
            evidence._confirm(OUT / f"{name}.json", body)
        evidence._confirm(OUT / "online-plan.json", plan)
    return file_sha(OUT / "online-plan.json")


def read_plan(pin):
    plan = online.read_plan(OUT, pin)
    if plan != proposal():
        raise ValueError("Continuation differs from the frozen smoke protocol")
    return plan


def verify_rollout(row, case, draw, plan):
    prefix, tail, inserted = row["prefix"], row["tail"], row["inserted"]
    ids = prefix["ids"] + inserted + tail["ids"]
    sampled_logps = prefix["logps"] + tail["logps"]
    given = row["behavior_logps"]
    if (
        (row["case"], row["draw"]) != (case, draw)
        or len(prefix["ids"]) != len(prefix["logps"])
        or len(tail["ids"]) != len(tail["logps"])
        or (inserted and inserted != [151668, 271])
        or len(ids) != len(given)
        or given != prefix["logps"] + [None] * len(inserted) + tail["logps"]
        or not all(isfinite(logp) and logp <= 0 for logp in sampled_logps)
    ):
        raise ValueError("Smoke token, behavior probability or mask evidence changed")
    for sample in (prefix, tail):
        if (
            not 0
            <= sample["same_logits_ratio_error"]
            < plan["gates"]["same_logits_ratio_error_exclusive"]
        ):
            raise ValueError("Smoke identical-logit parity gate failed")
    return len(ids), len(sampled_logps)


def verify_smoke(plan, pin):
    parent = online.read_plan(PARENT, PARENT_PIN)
    if not online.smoke_passed(PARENT, parent, PARENT_PIN):
        raise ValueError("Continuation requires two verified fresh smoke updates per arm")
    smoke = {}
    for arm in online.ARMS:
        folder = PARENT / "smoke" / arm
        rows, final_pin = online.reports(folder, parent, PARENT_PIN, "smoke", arm)
        before = parent["initial_adapter"]
        pins = []
        for index, (report, slot) in enumerate(
            zip(rows, plan["schedule"]["smoke"], strict=True), 1
        ):
            batch = folder / f"batch-{index:02d}"
            checkpoint = report["checkpoint"]
            manifest = evidence._read(
                batch / "checkpoint/manifest.json", checkpoint["manifest_sha256"]
            )
            for name, expected in manifest["files_sha256"].items():
                if file_sha(batch / "checkpoint" / name) != expected:
                    raise ValueError("Smoke checkpoint file changed")
            if arm == "ppo":
                if file_sha(batch / "checkpoint/critic.safetensors") != checkpoint["critic_sha256"]:
                    raise ValueError("Smoke critic checkpoint changed")
            elif checkpoint["critic_sha256"] is not None:
                raise ValueError("Unexpected critic checkpoint in GRPO smoke")
            adapter = manifest["adapter_sha256"]
            diagnostics = report["diagnostics"]
            if (
                report["initial_adapter_sha256"] != before
                or checkpoint["adapter_sha256"] != adapter
                or checkpoint["optimizer_sha256"] != manifest["optimizer_sha256"]
                or checkpoint["position"] != {"branch": arm, "next_update": index}
                or not diagnostics["stepped"]
                or online.replay_failures(plan["gates"], diagnostics["pre"])
                or online.failed_gates(
                    plan["gates"],
                    diagnostics,
                    report["peak_allocated_gib"],
                    before != adapter,
                    arm,
                    smoke=True,
                )
            ):
                raise ValueError("Smoke checkpoint progression or safety gate changed")
            rollouts = evidence._read(batch / "rollouts.json", report["rollout_sha256"])
            schedule = [
                (case, draw) for case in slot["cases"] for draw in range(plan["draws_per_group"])
            ]
            lengths = [
                verify_rollout(row, case, draw, plan)
                for row, (case, draw) in zip(rollouts, schedule, strict=True)
            ]
            tokens, active = map(sum, zip(*lengths, strict=True))
            if (
                tokens != report["stats"]["tokens"]
                or active != report["stats"]["active_tokens"]
                or not active == diagnostics["pre"]["tokens"] == diagnostics["post"]["tokens"]
                or report["same_logits_ratio_error"]
                != max(
                    row[part]["same_logits_ratio_error"]
                    for row in rollouts
                    for part in ("prefix", "tail")
                )
            ):
                raise ValueError("Smoke action accounting or parity summary changed")
            before = adapter
            pins.append(file_sha(batch / "report.json"))
        smoke[arm] = {"reports_sha256": pins, "final_report_sha256": final_pin, "adapter": before}
    payload = {"plan_sha256": pin, "parent_sha256": PARENT_PIN, "smoke": smoke}
    evidence._confirm(OUT / "smoke-admission.json", payload)
    return payload


def launch_matched(plan, pin):
    logs = OUT / "logs"
    logs.mkdir(mode=0o700, exist_ok=True)
    workers = []
    try:
        for gpu, arm in enumerate(online.ARMS):
            device = plan["devices"][gpu]
            argv = [
                "taskset",
                "-c",
                ",".join(map(str, device["cpu_affinity"])),
                sys.executable,
                "-B",
                "-u",
                "-m",
                "tools.rlaif.p1_continue",
                "train-worker",
                "--sha256",
                pin,
                "--gpu",
                str(gpu),
                "--arm",
                arm,
            ]
            env = {
                **os.environ,
                **plan["worker_environment"],
                "CUDA_VISIBLE_DEVICES": device["gpu_uuid"],
                "PYTHONPATH": os.pathsep.join(str(p) for p in (online.REPO / "src", online.REPO)),
            }
            log = logs / f"matched-{arm}-{time.time_ns()}.log"
            with log.open("x") as output:
                proc = subprocess.Popen(
                    argv, cwd=online.REPO, env=env, stdout=output, stderr=subprocess.STDOUT
                )
            workers.append((arm, proc))
            online.update_status(
                f"- Started continuation matched {arm}, PID {proc.pid}. "
                f"Log `{log.relative_to(online.ROOT)}`. Command `{' '.join(argv)}`."
            )
        results = [(arm, proc.wait()) for arm, proc in workers]
    except BaseException:
        for _, proc in workers:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
        raise
    online.update_status(
        "- Continuation matched workers exited "
        + ", ".join(f"{arm} ({code})" for arm, code in results)
        + "."
    )
    if any(code for _, code in results):
        raise RuntimeError("A continuation matched worker failed")


def run(plan, pin, stage):
    with evidence._locked(OUT / "controller"):
        gates = verify_smoke(plan, pin)
        online.update_status(
            f"- Verified run-01 smoke lineage and admitted continuation `{pin}`. "
            f"Smoke admission receipt `{file_sha(OUT / 'smoke-admission.json')}`."
        )
        if stage in ("all", "matched"):
            launch_matched(plan, pin)
        if stage in ("all", "eval"):
            binding = evaluation.bind(OUT, plan, pin)
            online.launch_jobs(
                OUT,
                plan,
                pin,
                [
                    ("eval-worker", "eval-ppo", 0, ["--policy", "ppo", "--binding", binding]),
                    ("eval-worker", "eval-grpo", 1, ["--policy", "grpo", "--binding", binding]),
                ],
            )
            online.launch_jobs(
                OUT,
                plan,
                pin,
                [
                    ("eval-worker", "eval-base", 0, ["--policy", "base", "--binding", binding]),
                ],
            )
            evaluation.score(OUT, plan, pin, binding)
        return gates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("freeze")
    for mode in ("run", "train-worker", "verify-smoke"):
        modes.add_parser(mode).add_argument("--sha256", required=True)
    modes.choices["run"].add_argument("--stage", choices=("all", "matched", "eval"), default="all")
    modes.choices["train-worker"].add_argument("--gpu", required=True, type=int, choices=(0, 1))
    modes.choices["train-worker"].add_argument("--arm", required=True, choices=online.ARMS)
    args = parser.parse_args()
    if args.mode == "freeze":
        print(freeze())
        return
    plan = read_plan(args.sha256)
    if args.mode == "verify-smoke":
        print(verify_smoke(plan, args.sha256))
    elif args.mode == "run":
        run(plan, args.sha256, args.stage)
    else:
        online.check_worker(plan, args.gpu)
        verify_smoke(plan, args.sha256)
        # The unchanged trainer normally admits smoke under the same output
        # root and plan. The wrapper has verified the immutable parent instead.
        with patch.object(online, "smoke_passed", return_value=True):
            online.train(OUT, plan, args.sha256, "matched", args.arm, args.gpu)


if __name__ == "__main__":
    main()
