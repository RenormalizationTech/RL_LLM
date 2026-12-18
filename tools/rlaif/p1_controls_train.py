"""Format-only and all-draw shuffled reward fits on the archived seed 1 schedule."""

from __future__ import annotations

import random
import time
from dataclasses import asdict, replace

import torch

from tools.rlaif import p1_online as online
from tools.rlaif import p1_replication_eval as evaluation
from tools.rlaif import p1_replication_train as fit
from tools.rlaif.p1_online_rollout import capture_batch
from tools.student_rl14b import state
from tools.student_rl14b.contracts import Position, digest, file_sha

ARMS = ("format-only", "fully-shuffled")
PLACEMENT = {"format-only": 0, "fully-shuffled": 1}
PERMUTATION_SEED = 26121751
evidence = online.evidence


def schedules(archived, keys, engine, sample):
    if (
        [row["attempt"] for row in archived] != list(range(3, 15))
        or len({case for row in archived for case in row["cases"]}) != 48
        or any(
            row != fit.scheduled_attempt(keys, engine, sample, row["attempt"], row["cases"])
            for row in archived
        )
    ):
        raise ValueError("Archived seed 1 schedule or seeds changed")
    return {
        "format-only": archived,
        "fully-shuffled": [
            {
                **row,
                "permutation_seeds": [
                    int(
                        digest(["p1-controls-full", PERMUTATION_SEED, row["attempt"], case])[:16],
                        16,
                    )
                    for case in row["cases"]
                ],
            }
            for row in archived
        ],
    }


def control_rewards(arm, grades, slot):
    exact = [int(g["exact"]) for g in grades]
    usable = [bool(g["usable"]) for g in grades]
    if len(exact) != 16 or any(r and not u for r, u in zip(exact, usable, strict=True)):
        raise ValueError("Expected sixteen exact-reward scores and zero on invalid draws")
    if arm == "format-only":
        return [int(u) for u in usable], []
    if arm != "fully-shuffled" or len(slot["permutation_seeds"]) != 4:
        raise ValueError("Expected full-shuffle seeds for all four groups")
    shuffled, details = [], []
    for first, seed in zip(range(0, 16, 4), slot["permutation_seeds"], strict=True):
        before = exact[first : first + 4]
        order = list(range(4))
        random.Random(seed).shuffle(order)
        after = [before[i] for i in order]
        shuffled.extend(after)
        details.append(
            {
                "seed": seed,
                "source_positions": order,
                "before": before,
                "after": after,
                "usable": usable[first : first + 4],
                "changed_labels": sum(a != b for a, b in zip(before, after, strict=True)),
                "invalid_positives": sum(
                    r and not u for r, u in zip(after, usable[first : first + 4], strict=True)
                ),
            }
        )
    return shuffled, details


def control_stats(grades, capped, rewards):
    mixed = fit.mixed_count(rewards)
    return {
        "changed_labels": sum(r != g["exact"] for r, g in zip(rewards, grades, strict=True)),
        "training_positives": sum(rewards),
        "invalid_positives": sum(
            r and not g["usable"] for r, g in zip(rewards, grades, strict=True)
        ),
        "capped_positives": sum(r and cap for r, cap in zip(rewards, capped, strict=True)),
        "mixed_training_groups": mixed,
        "uniform_training_groups": 4 - mixed,
        "skipped_uniform": mixed == 0,
    }


def step_for_control(trainer, arm, rows, rewards, gates):
    # The archived step's capped-reward validator encodes the exact-reward rule.
    # The optimizer uses only token IDs and the behavior mask after that check.
    # Use a temporary view for fully shuffled capped positives. Evidence and
    # scoring retain the original cap status, and no action or reward is removed.
    training_rows = (
        [
            replace(row, capped=False) if row.capped and reward else row
            for row, reward in zip(rows, rewards, strict=True)
        ]
        if arm == "fully-shuffled"
        else rows
    )
    return trainer.step(
        training_rows,
        rewards,
        past_reward=0.5,
        replay_gate=lambda pre: online.replay_failures(gates, pre),
    )


def capture_update(path, trainer, tokenizer, plan, pin, arm, slot, previous, updates):
    fixed, _, _, engine, _, _, keys, _, truth = online.archive()
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    initial = state.adapter_hash(trainer.model)
    seed = {"seed": plan["seed_settings"][arm]["sample"]}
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
    if state.adapter_hash(trainer.model) != initial:
        raise ValueError("Rollout capture changed the policy")
    grades, exact, stats = online.grade_batch(fixed, truth, rows)
    rewards, permutations = control_rewards(arm, grades, slot)
    stats.update(control_stats(grades, [row.capped for row in rows], rewards))
    traces = [
        {
            **asdict(row),
            "behavior_logps": row.behavior,
            "grade": grade,
            "reward": reward,
            "exact_reward": actual,
        }
        for row, grade, reward, actual in zip(rows, grades, rewards, exact, strict=True)
    ]
    evidence._save(path / "rollouts.json", traces)
    evidence._save(path / "permutations.json", permutations)
    rollout_pin = file_sha(path / "rollouts.json")
    failures, diagnostics, checkpoint = [], None, None
    gates = plan["gates"]
    parity = max(
        max(r.prefix.same_logits_ratio_error, r.tail.same_logits_ratio_error) for r in rows
    )
    archive_parity = None
    if slot["attempt"] == plan["seed1"]["first_attempt"]:
        archive_parity = fit.first_batch_parity(plan["seed1"], traces)
        if not archive_parity["passed"]:
            failures.append("archived_first_batch_parity")
    if parity >= gates["same_logits_ratio_error_exclusive"]:
        failures.append("identical_logits_ratio")
    if not failures and not stats["skipped_uniform"]:
        try:
            diagnostics = step_for_control(trainer, arm, rows, rewards, gates)
        except (ArithmeticError, RuntimeError) as error:
            failures.append(f"{type(error).__name__}: {error}")
    peak = torch.cuda.max_memory_allocated() / 2**30
    if diagnostics is not None and not diagnostics["stepped"]:
        failures += diagnostics["replay_failures"]
    elif diagnostics is not None:
        failures += online.failed_gates(
            gates, diagnostics, peak, state.adapter_hash(trainer.model) != initial, arm, False
        )
        if not failures:
            updates += 1
            checkpoint = online.checkpoint_receipt(
                path / "checkpoint",
                trainer,
                Position(arm, updates),
                {"plan": pin, "phase": fit.PHASE, "rollout": rollout_pin, "previous": previous},
            )
    if peak > gates["peak_allocated_gib"] and "memory" not in failures:
        failures.append("memory")
    return {
        "plan_sha256": pin,
        "previous_sha256": previous,
        "phase": fit.PHASE,
        "arm": arm,
        "attempt": slot["attempt"],
        "rollout_sha256": rollout_pin,
        "permutations_sha256": file_sha(path / "permutations.json"),
        "stats": stats,
        "updates": updates,
        "checkpoint": checkpoint,
        "failures": failures,
        "initial_adapter_sha256": initial,
        "same_logits_ratio_error": parity,
        "archived_first_batch_parity": archive_parity,
        "peak_allocated_gib": peak,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "seconds": time.monotonic() - start,
        "diagnostics": diagnostics,
    }


def audit_batch(path, report, slot, plan, arm, fixed, truth):
    traces = evidence._read(path / "rollouts.json", report["rollout_sha256"])
    permutations = evidence._read(path / "permutations.json", report["permutations_sha256"])
    schedule = [(case, draw) for case in slot["cases"] for draw in range(4)]
    lengths = [
        fit.p1_continue.verify_rollout(row, case, draw, plan)
        for row, (case, draw) in zip(traces, schedule, strict=True)
    ]
    grades = [fixed.grade(r["text"], r["capped"], truth[r["case"]]) for r in traces]
    rewards, expected = control_rewards(arm, grades, slot)
    stats = report["stats"]
    counts = control_stats(grades, [r["capped"] for r in traces], rewards)
    tokens, active = map(sum, zip(*lengths, strict=True))
    parity = (
        fit.first_batch_parity(plan["seed1"], traces)
        if slot["attempt"] == plan["seed1"]["first_attempt"]
        else None
    )
    diagnostics = report["diagnostics"]
    if (
        report["archived_first_batch_parity"] != parity
        or (parity and not parity["passed"])
        or grades != [r["grade"] for r in traces]
        or [int(g["exact"]) for g in grades] != [r["exact_reward"] for r in traces]
        or rewards != [r["reward"] for r in traces]
        or permutations != expected
        or any(stats[k] != v for k, v in counts.items())
        or stats["tokens"] != tokens
        or stats["active_tokens"] != active
        or stats["draws"] != len(traces)
        or stats["capped"] != sum(r["capped"] for r in traces)
        or any(
            stats[k] != v
            for k, v in (
                ("exact", sum(g["exact"] for g in grades)),
                ("exact_e2", sum(g["exact_e2"] for g in grades)),
                ("parsed", sum(g["usable"] for g in grades)),
            )
        )
        or bool(report["checkpoint"]) == stats["skipped_uniform"]
        or bool(diagnostics) != bool(report["checkpoint"])
        or (
            diagnostics
            and not active == diagnostics["pre"]["tokens"] == diagnostics["post"]["tokens"]
        )
    ):
        raise ValueError("Control reward, safety or action evidence changed")


def audit_endpoints(work, plan, pin):
    fixed, _, _, _, _, _, _, _, truth = online.archive()
    policies, summary = dict(plan["archived_policies"]), {}
    for arm in ARMS:
        folder = work / arm
        rows, last = fit.history(folder, plan, pin, arm)
        before, checkpoint = plan["initial_adapter"], None
        for idx, report in enumerate(rows, 1):
            if report["initial_adapter_sha256"] != before:
                raise ValueError("Starting actor lineage changed")
            path = folder / f"batch-{idx:02d}"
            if not report["failures"]:
                audit_batch(path, report, plan["schedules"][arm][idx - 1], plan, arm, fixed, truth)
            if report["checkpoint"]:
                new = report["checkpoint"]["adapter_sha256"]
                d = report["diagnostics"]
                if online.replay_failures(plan["gates"], d["pre"]) or online.failed_gates(
                    plan["gates"], d, report["peak_allocated_gib"], new != before, arm, False
                ):
                    raise ValueError("Published checkpoint failed its safety audit")
                rec = path / "report.json"
                checkpoint = evaluation.checkpoint_record(online.REPO, rec, file_sha(rec), new)
                before = new
        complete = len(rows) == 12 and not any(r["failures"] for r in rows)
        summary[arm] = {
            "complete": complete,
            "batches": len(rows),
            "updates": rows[-1]["updates"] if rows else 0,
            "last_report_sha256": last,
            "failures": [failure for row in rows for failure in row["failures"]],
            "first_batch_parity": rows[0]["archived_first_batch_parity"] if rows else None,
            "totals": {
                key: sum(r["stats"][key] for r in rows)
                for key in (
                    "draws",
                    "exact",
                    "exact_e2",
                    "parsed",
                    "capped",
                    "tokens",
                    "active_tokens",
                    "changed_labels",
                    "invalid_positives",
                    "capped_positives",
                    "training_positives",
                    "mixed_training_groups",
                    "uniform_training_groups",
                    "skipped_uniform",
                )
            },
            "max_post_reference_kl": max(
                (
                    r["diagnostics"]["post"]["kl_mean"]
                    for r in rows
                    if r["diagnostics"] and r["diagnostics"]["stepped"]
                ),
                default=None,
            ),
            "peak_allocated_gib": max((r["peak_allocated_gib"] for r in rows), default=None),
        }
        if complete:
            policies[arm] = checkpoint or dict(policies["base"])
    return {"plan_sha256": pin, "arms": summary, "policies": policies}
