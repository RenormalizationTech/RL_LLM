"""Freeze, run and audit the local P1 PPO versus GRPO experiment."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.rlaif.p1_budget_generate import DOSE, ENSEMBLE, REPO, load_module
from tools.rlaif.p1_online_rollout import capture_batch
from tools.rlaif.p1_online_train import (
    ACTOR_LR,
    CLIP,
    CRITIC_LR,
    HEAD_CHUNK,
    KL_BETA,
    MAX_GRAD_NORM,
    OnlineTrainer,
)
from tools.student_rl14b import state
from tools.student_rl14b.contracts import Position, digest, file_sha

ROOT = REPO / "artifacts/ppo-overnight-20261216"
FIXED = ENSEMBLE / "grpo-fixed3072-v1"
FIXED_PIN = "837165f01016ca617631059e684579ef1b7a0de9f7c0f3d637f5bc90f1672de5"
OLD_FRESH = ENSEMBLE / "grpo-fresh-v1"
OLD_PANEL_PIN = "3f7f91686e26fc21caa4e96cca93472be294e20c27fc45cf3bb03adb8921be0b"
ARMS = ("ppo", "grpo")
PHASES = ("smoke", "matched")
SEED = "seed-1"
PANEL_SEED, PANEL_CASES = 26121601, 32
BOOTSTRAP_SEED, BOOTSTRAPS = 26121602, 10_000
EVAL_STAGE, EVAL_DRAWS, EVAL_BLOCK = "ppo-online-20261216", 2, 8
DEADLINE = 1797440400  # 2026-12-16 12:00 EST
GATES = {
    "same_logits_ratio_error_exclusive": 0.001,
    "pre_supported_logp_error_mean": 0.05,
    "pre_support_loss_fraction": 0.01,
    "clip_fraction_exclusive": 0.20,
    "post_reference_kl": 0.10,
    "peak_allocated_gib": 44,
}


@cache
def archive():
    parent = evidence._read(FIXED / "plan.json", FIXED_PIN)
    for name, pin in parent["sources_sha256"].items():
        if file_sha(FIXED / name) != pin:
            raise ValueError(f"Archived fixed3072 source changed at {name}")
    old_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        fixed = load_module(FIXED / "fixed_protocol.py", "fixed_protocol")
        checked_parent = fixed.read_plan(FIXED_PIN)
        training = load_module(FIXED / "training.py", "_p1_online_archive_training")
        seed_plan, _, engine, scale, pilot, keys, batches = fixed.inputs(SEED)
        truth = training.training_truth(SEED)
    finally:
        sys.dont_write_bytecode = old_bytecode
    return fixed, checked_parent, seed_plan, engine, scale, pilot, keys, batches, truth


def fresh_panel():
    fixed, _, _, _, _, pilot, keys, _, _ = archive()
    arch, am, dose_plan, _ = fixed.deps()
    prior = evidence._read(OLD_FRESH / "panel.json", OLD_PANEL_PIN)
    build_path = OLD_FRESH / "build_panel.py"
    if file_sha(build_path) != prior["generator_sha256"]:
        raise ValueError("Archived exclusion builder changed")
    with arch.imports(benchmark=am.benchmark):
        build = load_module(build_path, "_p1_online_exclusions")
    bench = am.module(DOSE / "benchmark.py", "_p1_online_panel_benchmark", am.PINS["benchmark.py"])
    prepare, corpus, _, _ = bench.sources()
    excluded = bench.excluded_groups(prepare, corpus, pilot)
    build.exclude_reserved(pilot, excluded, dose_plan)
    for path in sorted(ENSEMBLE.glob("*/public.json")):
        if path.parent != OLD_FRESH:
            for row in evidence._read(path):
                excluded.add(row.get("case_id") or row["id"])
    if (len(excluded), digest(sorted(excluded))) != (
        prior["excluded_count"],
        prior["excluded_sha256"],
    ):
        raise ValueError("Could not reproduce the archived historical exclusion inventory")
    previous = evidence._read(OLD_FRESH / "public.json", prior["public_sha256"])
    excluded.update(row["case_id"] for row in previous)
    if not keys.keys() <= excluded:
        raise ValueError("Exclusions omit a training group")
    public, oracle = bench.fresh_cases(pilot, excluded.copy(), EVAL_STAGE, PANEL_CASES, PANEL_SEED)
    if set(oracle) != {row["case_id"] for row in public} or set(oracle) & excluded:
        raise ValueError("Fresh panel contains an excluded or unscorable case")
    return public, oracle, sorted(excluded)


def coverage(keys):
    inventories = (
        ENSEMBLE / "label-pool/public.json",
        ENSEMBLE / "scale-v1/labels-train-1/public.json",
    )
    counts, seen = [], set()
    for path in inventories:
        ids = {row["id"] for row in evidence._read(path)}
        if ids & seen:
            raise ValueError("Key candidate inventories overlap")
        seen.update(ids)
        counts.append(
            {
                "source": str(path.relative_to(REPO)),
                "sha256": file_sha(path),
                "candidates": len(ids),
                "agreed": len(ids & keys.keys()),
            }
        )
    if not keys.keys() <= seen:
        raise ValueError("Teacher key inventory is not covered by the label pool")
    return counts


def freeze(out: Path) -> str:
    fixed, parent, seed, engine, _, _, keys, batches, _ = archive()
    public, oracle, excluded = fresh_panel()
    bench, _ = fixed.benchmark()
    eval_panel = SimpleNamespace(stage=EVAL_STAGE, plan={"panel_seed": PANEL_SEED})
    schedules = {"smoke": list(range(1, 3)), "matched": list(range(3, 15))}
    schedule = {
        phase: [
            {
                "attempt": attempt,
                "cases": batches[attempt - 1],
                "prompt_sha256": {case: digest(keys[case][0]) for case in batches[attempt - 1]},
                "prefix_seeds": [engine.seed(seed, attempt, "prefix_batch", n) for n in range(2)],
                "tail_seeds": [engine.seed(seed, attempt, "tail", n) for n in range(16)],
            }
            for attempt in attempts
        ]
        for phase, attempts in schedules.items()
    }
    optimizer = parent["optimizer_profile"]
    if (optimizer["adamw"]["lr"], optimizer["beta"], optimizer["max_grad_norm"]) != (
        ACTOR_LR,
        KL_BETA,
        MAX_GRAD_NORM,
    ):
        raise ValueError("Fixed actor optimizer changed")
    with evidence._locked(out):
        for name, body in (("public", public), ("oracle", oracle), ("excluded-groups", excluded)):
            evidence._confirm(out / f"{name}.json", body)
        plan = {
            "format": "p1-online-20261216-v1",
            "fixed_sha256": FIXED_PIN,
            "archive_seed": SEED,
            "archive_seed_value": seed["seed"],
            "initial_adapter": engine.INITIAL,
            "rank": parent["rank"],
            "alpha": parent["alpha"],
            "keys_sha256": seed["keys_sha256"],
            "key_coverage": coverage(keys),
            "schedule": schedule,
            "sampler": fixed.native_scope().generation_settings("T14"),
            "split": fixed.SPLIT,
            "reserve": fixed.RESERVE,
            "groups": engine.K,
            "draws_per_group": engine.G,
            "prefix_batch": engine.B,
            "optimizer": optimizer,
            "clip": CLIP,
            "critic_lr": CRITIC_LR,
            "value_discount": 1,
            "gae_lambda": 1,
            "head_chunk": HEAD_CHUNK,
            "gates": GATES,
            "deadline": DEADLINE,
            "devices": list(parent["seed_plans"].values()),
            "worker_environment": parent["worker_environment"],
            "sources": {
                path.name: file_sha(path)
                for path in sorted(Path(__file__).parent.glob("p1_online*.py"))
            },
            "evaluation": {
                "cases": PANEL_CASES,
                "draws": EVAL_DRAWS,
                "seed": PANEL_SEED,
                "stage": EVAL_STAGE,
                "prefix_seeds": [
                    bench.sample_seed(eval_panel, "prefix", offset)
                    for offset in range(0, PANEL_CASES * EVAL_DRAWS, EVAL_BLOCK)
                ],
                "tail_seeds": [
                    bench.sample_seed(eval_panel, "tail", row["case_id"], draw)
                    for row in public
                    for draw in range(EVAL_DRAWS)
                ],
                "public_sha256": digest(public),
                "oracle_sha256": digest(oracle),
                "excluded_groups": len(excluded),
                "excluded_sha256": digest(excluded),
                "bootstrap_replicates": BOOTSTRAPS,
                "bootstrap_seed": BOOTSTRAP_SEED,
            },
        }
        evidence._confirm(out / "online-plan.json", plan)
        return file_sha(out / "online-plan.json")


def read_plan(out, pin):
    plan = evidence._read(out / "online-plan.json", pin)
    if not all(
        file_sha(Path(__file__).parent / name) == sha for name, sha in plan["sources"].items()
    ):
        raise ValueError("Online source changed after freeze")
    return plan


def checkpoint_receipt(path, trainer, position, bindings):
    manifest = state.save(path, trainer.model, trainer.opt, position, bindings)
    critic_pin = None
    if trainer.critic is not None:
        critic_file = path / "critic.safetensors"
        save_file(
            {k: v.detach().cpu() for k, v in trainer.critic.state_dict().items()}, str(critic_file)
        )
        critic_pin = file_sha(critic_file)
    receipt = {
        "manifest_sha256": file_sha(path / "manifest.json"),
        "adapter_sha256": manifest["adapter_sha256"],
        "optimizer_sha256": manifest["optimizer_sha256"],
        "critic_sha256": critic_pin,
        "position": asdict(position),
    }
    for member in path.iterdir():
        evidence._flush(member)
    evidence._flush(path)
    restore(path, trainer, receipt, verify=True)
    return receipt


def restore(path, trainer, record, *, verify=False):
    manifest = evidence._read(path / "manifest.json", record["manifest_sha256"])
    prior = (
        state.tensor_hash(trainer.critic.state_dict())
        if verify and trainer.critic is not None
        else None
    )
    fresh = trainer.new_optimizer()
    position = state.load(path, trainer.model, fresh, manifest["bindings"])
    if trainer.critic is not None:
        critic = path / "critic.safetensors"
        if file_sha(critic) != record["critic_sha256"]:
            raise ValueError("Critic checkpoint bytes differ")
        trainer.critic.load_state_dict(load_file(str(critic)))
        if prior is not None and state.tensor_hash(trainer.critic.state_dict()) != prior:
            raise ValueError("Critic reload changed predictions")
    elif record["critic_sha256"] is not None:
        raise ValueError("Unexpected critic checkpoint")
    if (
        asdict(position) != record["position"]
        or state.adapter_hash(trainer.model) != record["adapter_sha256"]
        or state.optimizer_hash(fresh) != record["optimizer_sha256"]
    ):
        raise ValueError("Checkpoint adapter, optimizer, or position failed exact reload")
    trainer.opt = fresh
    return position


def grade_batch(fixed, truth, rows):
    grades = [fixed.grade(row.text, row.capped, truth[row.case]) for row in rows]
    rewards = [int(grade["exact"]) for grade in grades]
    mixed = sum(len(set(rewards[i : i + 4])) == 2 for i in range(0, len(rows), 4))
    return (
        grades,
        rewards,
        {
            "draws": len(rows),
            "exact": sum(rewards),
            "exact_e2": sum(grade["exact_e2"] for grade in grades),
            "parsed": sum(grade["usable"] for grade in grades),
            "capped": sum(row.capped for row in rows),
            "forced_close": sum(bool(row.inserted) for row in rows),
            "tokens": sum(len(row.ids) for row in rows),
            "active_tokens": sum(len(row.prefix.ids) + len(row.tail.ids) for row in rows),
            "mixed_groups": mixed,
            "mixed_group_fraction": mixed / (len(rows) / 4),
            "reward_mean": sum(rewards) / len(rows),
        },
    )


def replay_failures(gates, pre):
    return [
        name
        for name, passing in (
            (
                "mean_replay_error",
                pre["supported_logp_error_mean"] <= gates["pre_supported_logp_error_mean"],
            ),
            ("replay_support", pre["support_loss_fraction"] <= gates["pre_support_loss_fraction"]),
            ("pre_clip_fraction", pre["clip_fraction"] < gates["clip_fraction_exclusive"]),
        )
        if not passing
    ]


def failed_gates(gates, diagnostics, peak_gib, moved, arm, smoke):
    post = diagnostics["post"]
    failures = []
    for test, passed in (
        ("actor_moved", moved and diagnostics["actor_grad_norm"] > 0),
        ("post_clip_fraction", post["clip_fraction"] < gates["clip_fraction_exclusive"]),
        ("post_reference_kl", post["kl_mean"] <= gates["post_reference_kl"]),
        ("memory", peak_gib <= gates["peak_allocated_gib"]),
    ):
        if not passed:
            failures.append(test)
    if (
        arm == "ppo"
        and smoke
        and not (
            diagnostics["critic_grad_norm"] > 0
            and diagnostics["value_post_fit_mse"] < diagnostics["value"]["mse"]
        )
    ):
        failures.append("critic_fit")
    return failures


def reports(folder, plan, pin, phase, arm):
    previous, completed = pin, 0
    rows = []
    allowed = plan["schedule"][phase]
    for index, path in enumerate(sorted(folder.glob("batch-*/report.json"))):
        row = evidence._read(path)
        checkpoint = row.get("checkpoint")
        if (
            index >= len(allowed)
            or path.parent.name != f"batch-{index + 1:02d}"
            or row["plan_sha256"] != pin
            or row["previous_sha256"] != previous
            or row["arm"] != arm
            or row["phase"] != phase
            or row["attempt"] != allowed[index]["attempt"]
            or row["rollout_sha256"] != file_sha(path.parent / "rollouts.json")
            or (rows and rows[-1]["failures"])
        ):
            raise ValueError("Attempt history does not match the frozen schedule")
        if checkpoint:
            completed += 1
            manifest = evidence._read(
                path.parent / "checkpoint/manifest.json", checkpoint["manifest_sha256"]
            )
            if manifest["position"] != {"branch": arm, "next_update": completed} or manifest[
                "bindings"
            ] != {
                "plan": pin,
                "phase": phase,
                "rollout": row["rollout_sha256"],
                "previous": previous,
            }:
                raise ValueError("Published checkpoint lineage changed")
        if row["updates"] != completed:
            raise ValueError("Unexpected update count")
        previous = file_sha(path)
        rows.append(row)
    return rows, previous


def work_batch(
    path, trainer, tokenizer, plan, pin, phase, arm, slot, previous, updates, past_reward
):
    fixed, _, seed, engine, _, _, keys, _, truth = archive()
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    original = state.adapter_hash(trainer.model)
    rows = capture_batch(
        trainer.model,
        tokenizer,
        fixed,
        engine,
        seed,
        slot["attempt"],
        slot["cases"],
        keys,
        plan["sampler"],
    )
    if state.adapter_hash(trainer.model) != original:
        raise ValueError("Adapter changed while collecting the on-policy batch")
    grades, rewards, stats = grade_batch(fixed, truth, rows)
    evidence._save(
        path / "rollouts.json",
        [
            {**asdict(row), "behavior_logps": row.behavior, "reward": reward, "grade": grade}
            for row, grade, reward in zip(rows, grades, rewards, strict=True)
        ],
    )
    rollout_pin = file_sha(path / "rollouts.json")
    parity = max(
        max(row.prefix.same_logits_ratio_error, row.tail.same_logits_ratio_error) for row in rows
    )
    failures, diagnostics, checkpoint = [], None, None
    if parity >= plan["gates"]["same_logits_ratio_error_exclusive"]:
        failures.append("identical_logits_ratio")
    if not failures and (arm == "ppo" or stats["mixed_groups"]):
        try:
            diagnostics = trainer.step(
                rows,
                rewards,
                past_reward=past_reward,
                replay_gate=lambda pre: replay_failures(plan["gates"], pre),
            )
        except (ArithmeticError, RuntimeError) as exc:
            failures.append(f"{type(exc).__name__}: {exc}")
    peak = torch.cuda.max_memory_allocated() / 2**30
    if diagnostics is not None and not diagnostics["stepped"]:
        failures += diagnostics["replay_failures"]
    elif diagnostics is not None:
        failures += failed_gates(
            plan["gates"],
            diagnostics,
            peak,
            state.adapter_hash(trainer.model) != original,
            arm,
            phase == "smoke",
        )
        if not failures:
            updates += 1
            checkpoint = checkpoint_receipt(
                path / "checkpoint",
                trainer,
                Position(arm, updates),
                {"plan": pin, "phase": phase, "rollout": rollout_pin, "previous": previous},
            )
    elif phase == "smoke" and not failures:
        failures.append("smoke_requires_actor_update")
    if peak > plan["gates"]["peak_allocated_gib"] and "memory" not in failures:
        failures.append("memory")
    return {
        "plan_sha256": pin,
        "previous_sha256": previous,
        "phase": phase,
        "arm": arm,
        "attempt": slot["attempt"],
        "rollout_sha256": rollout_pin,
        "stats": stats,
        "updates": updates,
        "checkpoint": checkpoint,
        "failures": failures,
        "initial_adapter_sha256": original,
        "same_logits_ratio_error": parity,
        "peak_allocated_gib": peak,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "seconds": time.monotonic() - started,
        "diagnostics": diagnostics,
    }


def smoke_passed(out, plan, pin):
    for arm in ARMS:
        rows, _ = reports(out / "smoke" / arm, plan, pin, "smoke", arm)
        if len(rows) != 2 or rows[-1]["updates"] != 2 or any(row["failures"] for row in rows):
            return False
    return True


def train(out, plan, pin, phase, arm, gpu):
    if phase == "matched" and not smoke_passed(out, plan, pin):
        raise ValueError("Both fresh smoke arms must pass before matched training")
    _, _, _, engine, _, pilot, _, _, _ = archive()
    folder = out / phase / arm
    folder.parent.mkdir(mode=0o700, exist_ok=True)
    with evidence._locked(folder), pilot.devices.reserve_device(gpu):
        rows, previous = reports(folder, plan, pin, phase, arm)
        budget = plan["schedule"][phase]
        if rows and (rows[-1]["failures"] or len(rows) == len(budget)):
            return
        runtime = Path(tempfile.mkdtemp(prefix="runtime-", dir=folder)) / "model"
        _, model, tokenizer, initial = engine.linear._runtime(runtime, gpu, True)
        if initial != plan["initial_adapter"]:
            raise ValueError("Unexpected initial LoRA adapter")
        trainer = OnlineTrainer(model, plan["sampler"], arm, plan["optimizer"]["adamw"])
        updates = 0
        last = next((i for i in reversed(range(len(rows))) if rows[i]["checkpoint"]), None)
        if last is not None:
            position = restore(
                folder / f"batch-{last + 1:02d}/checkpoint", trainer, rows[last]["checkpoint"]
            )
            updates = position.next_update
        for index in range(len(rows), len(budget)):
            admission = max((row["seconds"] for row in rows), default=1200) * 1.25
            phase_deadline = plan["deadline"] - (7200 if phase == "matched" else 0)
            if time.time() + admission > phase_deadline:
                print(f"{arm} {phase} stopped at safe deadline boundary", flush=True)
                return
            path = Path(tempfile.mkdtemp(prefix=f"pending-{index + 1:02d}-", dir=folder))
            draws = sum(row["stats"]["draws"] for row in rows)
            past_reward = sum(row["stats"]["exact"] for row in rows) / draws if draws else 0.5
            print(f"{arm} {phase} batch {index + 1} started in {path.name}", flush=True)
            report = work_batch(
                path,
                trainer,
                tokenizer,
                plan,
                pin,
                phase,
                arm,
                budget[index],
                previous,
                updates,
                past_reward,
            )
            evidence._save(path / "report.json", report)
            final = folder / f"batch-{index + 1:02d}"
            path.rename(final)
            evidence._flush(folder)
            rows.append(report)
            previous, updates = file_sha(final / "report.json"), report["updates"]
            print(
                json.dumps(
                    {
                        key: report[key]
                        for key in ("stats", "updates", "failures", "seconds", "peak_allocated_gib")
                    }
                ),
                flush=True,
            )
            if report["failures"]:
                break


def launch_jobs(out, plan, pin, jobs):
    import subprocess

    logs = out / "logs"
    logs.mkdir(mode=0o700, exist_ok=True)
    log_files, processes = [], []
    try:
        for mode, name, gpu, options in jobs:
            device = plan["devices"][gpu]
            cmd = [
                "taskset",
                "-c",
                ",".join(map(str, device["cpu_affinity"])),
                sys.executable,
                "-B",
                "-u",
                "-m",
                "tools.rlaif.p1_online",
                mode,
                "--output",
                str(out),
                "--sha256",
                pin,
                "--gpu",
                str(gpu),
                *options,
            ]
            env = {
                **os.environ,
                **plan["worker_environment"],
                "CUDA_VISIBLE_DEVICES": device["gpu_uuid"],
                "PYTHONPATH": os.pathsep.join(str(path) for path in (REPO / "src", REPO)),
            }
            stamp = time.time_ns()
            log = logs / f"{name}-{stamp}.log"
            handle = log.open("x")
            log_files.append(handle)
            proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT)
            processes.append((name, proc))
            update_status(
                f"- Started {name}, PID {proc.pid}. Log `{log.relative_to(ROOT)}`. "
                f"Command `{' '.join(cmd)}`."
            )
        results = [(name, proc.wait()) for name, proc in processes]
    except BaseException:
        # Children are ours. Preserve their in-progress scratch directories.
        for _, proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for _, proc in processes:
            proc.wait()
        raise
    finally:
        for handle in log_files:
            handle.close()
    update_status(
        "- Workers exited " + ", ".join(f"{name} ({code})" for name, code in results) + "."
    )
    if any(code for _, code in results):
        raise RuntimeError("A P1 worker failed. See worker logs and pending batch directories.")


def update_status(line):
    with (ROOT / "STATUS.md").open("a") as handle:
        handle.write(f"\n{time.strftime('%H:%M:%S %Z')} {line}\n")
        handle.flush()
        os.fsync(handle.fileno())


def run(out, plan, pin, stage):
    from tools.rlaif import p1_online_eval as evaluation

    with evidence._locked(out / "controller"):
        for phase in PHASES:
            if stage not in ("all", phase):
                continue
            if phase == "matched" and not smoke_passed(out, plan, pin):
                raise ValueError("Matched run requires two passing fresh smoke updates per arm")
            launch_jobs(
                out,
                plan,
                pin,
                [
                    ("train-worker", f"{phase}-{arm}", gpu, ["--phase", phase, "--arm", arm])
                    for gpu, arm in enumerate(ARMS)
                ],
            )
            if phase == "smoke" and not smoke_passed(out, plan, pin):
                update_status("- Smoke did not pass. Matched training is gated pending diagnosis.")
                raise RuntimeError("Smoke gate failed")
        if stage in ("all", "eval"):
            binding = evaluation.bind(out, plan, pin)
            launch_jobs(
                out,
                plan,
                pin,
                [
                    (
                        "eval-worker",
                        f"eval-{policy}",
                        gpu,
                        ["--policy", policy, "--binding", binding],
                    )
                    for gpu, policy in enumerate(ARMS)
                ],
            )
            launch_jobs(
                out,
                plan,
                pin,
                [("eval-worker", "eval-base", 0, ["--policy", "base", "--binding", binding])],
            )
            evaluation.score(out, plan, pin, binding)


def check_worker(plan, gpu):
    device = plan["devices"][gpu]
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != device["gpu_uuid"]
        or set(os.sched_getaffinity(0)) != set(device["cpu_affinity"])
        or any(os.environ.get(key) != val for key, val in plan["worker_environment"].items())
    ):
        raise ValueError(
            "GPU UUID, CPU affinity, or offline environment differs from the frozen plan"
        )


def main():
    from tools.rlaif import p1_online_eval as evaluation

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("freeze", "run", "train-worker", "eval-worker", "score"):
        sub = modes.add_parser(mode)
        sub.add_argument("--output", required=True, type=Path)
        if mode != "freeze":
            sub.add_argument("--sha256", required=True)
        if mode in ("train-worker", "eval-worker"):
            sub.add_argument("--gpu", required=True, type=int, choices=(0, 1))
        if mode == "run":
            sub.add_argument("--stage", choices=("all", "eval", *PHASES), default="all")
        if mode == "train-worker":
            sub.add_argument("--phase", choices=PHASES, required=True)
            sub.add_argument("--arm", choices=ARMS, required=True)
        if mode == "eval-worker":
            sub.add_argument("--policy", choices=evaluation.POLICIES, required=True)
        if mode in ("eval-worker", "score"):
            sub.add_argument("--binding", required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.parent != ROOT or out == ROOT:
        parser.error(f"Use a new campaign directory immediately under {ROOT}")
    if args.mode == "freeze":
        print(freeze(out))
        return
    plan = read_plan(out, args.sha256)
    if args.mode in ("train-worker", "eval-worker"):
        check_worker(plan, args.gpu)
    if args.mode == "run":
        run(out, plan, args.sha256, args.stage)
    elif args.mode == "train-worker":
        train(out, plan, args.sha256, args.phase, args.arm, args.gpu)
    elif args.mode == "eval-worker":
        evaluation.capture(out, plan, args.sha256, args.binding, args.policy, args.gpu)
    else:
        evaluation.score(out, plan, args.sha256, args.binding)


if __name__ == "__main__":
    main()
