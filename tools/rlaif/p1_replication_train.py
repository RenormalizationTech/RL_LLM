"""Conditional matched GRPO fits and a parsed-response reward permutation control."""

from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

from tools.rlaif import p1_continue
from tools.rlaif import p1_online as online
from tools.rlaif import p1_replication as campaign
from tools.rlaif import p1_replication_eval as evaluation
from tools.rlaif.p1_online_rollout import capture_batch
from tools.rlaif.p1_online_train import OnlineTrainer
from tools.student_rl14b import state
from tools.student_rl14b.contracts import Position, digest, file_sha

ROOT = campaign.ROOT / "p1-fit"
evidence = online.evidence
ARMS = ("grpo-seed2", "shuffled")
PLACEMENT = {"grpo-seed2": 0, "shuffled": 1}
SEED2 = {"order": 26121722, "sample": 26121732}
PERMUTATION_SEED = 26121741
BATCHES = 12
PHASE = "fit"


def permutation(rewards, usable, seeds):
    """Permute among eligible draws without altering their group reward multiset."""
    if (
        len(rewards) != len(usable)
        or len(rewards) != 4 * len(seeds)
        or any(
            r not in (0, 1) or (r and not eligible)
            for r, eligible in zip(rewards, usable, strict=True)
        )
    ):
        raise ValueError("Expected full binary vectors with invalid rewards at zero")
    shuffled, details = list(rewards), []
    for group, seed in enumerate(seeds):
        start = group * 4
        eligible = [i for i in range(start, start + 4) if usable[i]]
        values = [rewards[i] for i in eligible]
        random.Random(seed).shuffle(values)
        for i, value in zip(eligible, values, strict=True):
            shuffled[i] = value
        before, after = rewards[start : start + 4], shuffled[start : start + 4]
        details.append(
            {
                "seed": seed,
                "eligible_positions": [i - start for i in eligible],
                "before": list(before),
                "after": after,
                "changed": sum(a != b for a, b in zip(before, after, strict=True)),
                "has_content_contrast": len(set(values)) > 1,
            }
        )
    return shuffled, details


def scheduled_attempt(keys, engine, sample, attempt, cases):
    seed = {"seed": sample}
    return {
        "attempt": attempt,
        "cases": cases,
        "prompt_sha256": {case: digest(keys[case][0]) for case in cases},
        "prefix_seeds": [engine.seed(seed, attempt, "prefix_batch", i) for i in range(2)],
        "tail_seeds": [engine.seed(seed, attempt, "tail", i) for i in range(16)],
    }


def frozen_schedules(keys, engine, parent):
    archived = parent["schedule"]["matched"]
    sample = parent["archive_seed_value"]
    if (
        len(archived) != BATCHES
        or len({case for row in archived for case in row["cases"]}) != 4 * BATCHES
        or any(
            row != scheduled_attempt(keys, engine, sample, row["attempt"], row["cases"])
            for row in archived
        )
    ):
        raise ValueError("Archived seed 1 schedule cannot be reproduced")
    order = sorted(keys)
    random.Random(SEED2["order"]).shuffle(order)
    seed2 = [
        scheduled_attempt(keys, engine, SEED2["sample"], i + 1, order[4 * i : 4 * i + 4])
        for i in range(BATCHES)
    ]
    if [r["cases"] for r in seed2] == [r["cases"] for r in archived] or sample == SEED2["sample"]:
        raise ValueError("Seed 2 must have independent order and sampling")
    shuffled = [
        {
            **record,
            "permutation_seeds": [
                int(
                    digest(["p1-replication-shuffle", PERMUTATION_SEED, record["attempt"], case])[
                        :16
                    ],
                    16,
                )
                for case in record["cases"]
            ],
        }
        for record in archived
    ]
    return {"grpo-seed2": seed2, "shuffled": shuffled}


def combine_exclusions(historical, p0_excluded, public):
    p0_groups = {row["case_id"] for row in public}
    if (
        len(historical) != 6745
        or p0_excluded != sorted(historical)
        or len(public) != 128
        or len(p0_groups) != 128
        or historical & p0_groups
    ):
        raise ValueError("P0 exclusions or its 128 disjoint groups changed")
    return historical | p0_groups


def verify_p0_contract(frozen, current, pin):
    marker = "\n- **P1, conditional replication.**"
    if (
        digest(frozen.strip()) != pin
        or marker not in frozen
        or marker not in current
        or frozen.split(marker, 1)[0].strip() != current.split(marker, 1)[0].strip()
    ):
        raise ValueError("P0 protocol differs from its pinned run")


def verified_p0(p0_pin, score_pin):
    plan = evidence._read(campaign.ROOT / "p0/plan.json", p0_pin)
    frozen = (campaign.ROOT / "P0-PROTOCOL.md").read_text()
    doc = (online.REPO / "docs/rlaif.md").read_text()
    current = doc.split("### Replication protocol\n", 1)[1].split("\n## ", 1)[0]
    pin = plan["replication_protocol_sha256"]
    verify_p0_contract(frozen, current, pin)
    # The original reader hashes both stages together. The validated archive
    # provides that frozen hash after the P1-only amendment.
    with patch.object(campaign, "protocol_pin", return_value=pin):
        return campaign.require_p0(p0_pin, score_pin)


def replication_inputs(p0_pin, score_pin):
    p0, _ = verified_p0(p0_pin, score_pin)
    parent, binding, historical = evaluation.archived_inputs()
    p0_root = campaign.ROOT / "p0"
    public, _ = evaluation.read_panel(p0_root, p0["panel"])
    p0_excluded = evidence._read(p0_root / "excluded-groups.json", p0["panel"]["excluded_sha256"])
    excluded = combine_exclusions(historical, p0_excluded, public)
    if p0["upstream"] != {
        "plan_sha256": evaluation.ARCHIVE_PIN,
        "checkpoints_sha256": evaluation.ARCHIVE_BINDING,
        "historical_exclusions_sha256": parent["evaluation"]["excluded_sha256"],
        "online_evaluation_public_sha256": parent["evaluation"]["public_sha256"],
    }:
        raise ValueError("P0 upstream archive bindings changed")

    archive_fit = evaluation.ARCHIVE / "matched/grpo"
    archive_rows, archive_end = online.reports(
        archive_fit, parent, evaluation.ARCHIVE_PIN, "matched", "grpo"
    )
    first = archive_fit / "batch-01/report.json"
    record = p0["policies"]["grpo"]
    if (
        len(archive_rows) != BATCHES
        or archive_rows[-1]["updates"] != BATCHES
        or any(row["failures"] for row in archive_rows)
        or not archive_end
        == record["report_sha256"]
        == binding["policies"]["grpo"]["report_sha256"]
        or record["report"] != str((archive_fit / "batch-12/report.json").relative_to(online.REPO))
        or archive_rows[0]["initial_adapter_sha256"] != parent["initial_adapter"]
    ):
        raise ValueError("Archived GRPO seed 1 lineage changed")
    verified = evaluation.checkpoint_record(
        online.REPO,
        online.REPO / record["report"],
        archive_end,
        binding["policies"]["grpo"]["adapter_sha256"],
    )
    if verified != record or p0["policies"]["base"]["adapter_sha256"] != parent["initial_adapter"]:
        raise ValueError("P0 base or GRPO checkpoint differs from the archived endpoint")
    return (
        parent,
        excluded,
        {
            "checkpoint": record,
            "first_attempt": archive_rows[0]["attempt"],
            "first_report": str(first.relative_to(online.REPO)),
            "first_report_sha256": file_sha(first),
            "first_rollout_sha256": archive_rows[0]["rollout_sha256"],
            "online_binding_sha256": evaluation.ARCHIVE_BINDING,
        },
    )


def freeze(p0_pin, score_pin):
    parent, excluded, seed1 = replication_inputs(p0_pin, score_pin)
    _, _, seed, engine, _, _, keys, _, _ = online.archive()
    with evidence._locked(ROOT):
        # Freeze the disjoint P1 evaluation panel before any fitting starts.
        eval_root = campaign.ROOT / "p1-eval"
        with evidence._locked(eval_root):
            panel = evaluation.make_panel(eval_root, "p1-eval", excluded)
        plan = {
            "version": "p1-replication-fit-v1",
            "protocol_sha256": campaign.protocol_pin(),
            "p0_plan_sha256": p0_pin,
            "p0_score_sha256": score_pin,
            "initial_adapter": parent["initial_adapter"],
            "online_plan_sha256": evaluation.ARCHIVE_PIN,
            "sampler": parent["sampler"],
            "split": parent["split"],
            "reserve": parent["reserve"],
            "devices": parent["devices"],
            "worker_environment": parent["worker_environment"],
            "gates": parent["gates"],
            "optimizer": parent["optimizer"],
            "keys_sha256": seed["keys_sha256"],
            "coverage": parent["key_coverage"],
            "batches": BATCHES,
            "rank": parent["rank"],
            "alpha": parent["alpha"],
            "seed_settings": {
                "grpo-seed2": SEED2,
                "shuffled": {"sample": parent["archive_seed_value"]},
            },
            "seed1": seed1,
            "placement": PLACEMENT,
            "permutation_seed": PERMUTATION_SEED,
            "schedules": frozen_schedules(keys, engine, parent),
            "panel": panel,
            "sources": {
                path.name: file_sha(path)
                for path in (
                    Path(__file__),
                    Path(campaign.__file__),
                    Path(evaluation.__file__),
                    Path(p1_continue.__file__),
                )
            },
        }
        evidence._confirm(ROOT / "plan.json", plan)
        pin = file_sha(ROOT / "plan.json")
    campaign.status(f"Froze [P1 fit plan](p1-fit/plan.json) `{pin}` and the disjoint P1 panel.")
    return pin


def read_plan(pin):
    if not evidence._digest(pin):
        raise ValueError("A frozen fit plan SHA-256 is required")
    plan = evidence._read(ROOT / "plan.json", pin)
    if (
        plan["protocol_sha256"] != campaign.protocol_pin()
        or plan["batches"] != BATCHES
        or any(file_sha(Path(__file__).parent / n) != h for n, h in plan["sources"].items())
    ):
        raise ValueError("The frozen fit protocol or source changed")
    parent, excluded, seed1 = replication_inputs(plan["p0_plan_sha256"], plan["p0_score_sha256"])
    _, _, seed, engine, _, _, keys, _, _ = online.archive()
    if (
        plan["online_plan_sha256"] != evaluation.ARCHIVE_PIN
        or plan["seed1"] != seed1
        or plan["panel"]["excluded_sha256"] != digest(sorted(excluded))
        or plan["panel"]["excluded_count"] != len(excluded)
        or plan["placement"] != PLACEMENT
        or plan["keys_sha256"] != seed["keys_sha256"]
        or plan["seed_settings"]
        != {"grpo-seed2": SEED2, "shuffled": {"sample": parent["archive_seed_value"]}}
        or plan["schedules"] != frozen_schedules(keys, engine, parent)
        or any(
            plan[key] != parent[key]
            for key in (
                "sampler",
                "split",
                "reserve",
                "optimizer",
                "gates",
                "devices",
                "worker_environment",
                "initial_adapter",
                "rank",
                "alpha",
            )
        )
    ):
        raise ValueError(
            "P1 exclusions, archived policies or fitting schedule differ from its inputs"
        )
    evaluation.read_panel(campaign.ROOT / "p1-eval", plan["panel"])
    return plan


def history(folder, plan, pin, arm):
    shim = {"schedule": {PHASE: plan["schedules"][arm]}}
    return online.reports(folder, shim, pin, PHASE, arm)


def reward_vector(arm, grades, rewards, slot):
    if arm != "shuffled":
        return rewards, []
    return permutation(rewards, [g["usable"] for g in grades], slot["permutation_seeds"])


def mixed_count(rewards):
    return sum(len(set(rewards[i : i + 4])) > 1 for i in range(0, len(rewards), 4))


def first_batch_parity(seed1, traces):
    path = online.REPO / seed1["first_report"]
    archived_report = evidence._read(path, seed1["first_report_sha256"])
    expected = seed1["first_rollout_sha256"]
    if (
        archived_report["rollout_sha256"] != expected
        or archived_report["attempt"] != seed1["first_attempt"]
    ):
        raise ValueError("Archived first seed 1 batch changed")
    evidence._read(path.parent / "rollouts.json", expected)
    actual = digest(
        [
            {**{k: v for k, v in row.items() if k != "exact_reward"}, "reward": row["exact_reward"]}
            for row in traces
        ]
    )
    return {"expected_sha256": expected, "actual_sha256": actual, "passed": actual == expected}


def capture_update(path, trainer, tokenizer, plan, pin, arm, slot, previous, updates):
    fixed, _, _, engine, _, _, keys, _, truth = online.archive()
    started = time.monotonic()
    seed = {"seed": plan["seed_settings"][arm]["sample"]}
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
        raise ValueError("Rollout capture changed the actor")
    grades, exact_rewards, stats = online.grade_batch(fixed, truth, rows)
    rewards, permutations = reward_vector(arm, grades, exact_rewards, slot)
    stats.update(
        mixed_training_groups=mixed_count(rewards),
        changed_labels=sum(g["changed"] for g in permutations),
        groups_with_content_contrast=sum(g["has_content_contrast"] for g in permutations),
    )
    traces = [
        {
            **asdict(row),
            "behavior_logps": row.behavior,
            "reward": reward,
            "exact_reward": exact_reward,
            "grade": grade,
        }
        for row, reward, exact_reward, grade in zip(
            rows, rewards, exact_rewards, grades, strict=True
        )
    ]
    evidence._save(path / "rollouts.json", traces)
    evidence._save(path / "permutations.json", permutations)
    rollout_pin = file_sha(path / "rollouts.json")
    parity = max(
        max(r.prefix.same_logits_ratio_error, r.tail.same_logits_ratio_error) for r in rows
    )
    failures, diagnostics, checkpoint = [], None, None
    gates = plan["gates"]
    archive_parity = None
    if arm == "shuffled" and slot["attempt"] == plan["seed1"]["first_attempt"]:
        archive_parity = first_batch_parity(plan["seed1"], traces)
        if not archive_parity["passed"]:
            failures.append("archived_first_batch_parity")
    if parity >= gates["same_logits_ratio_error_exclusive"]:
        failures.append("identical_logits_ratio")
    if not failures and stats["mixed_training_groups"]:
        try:
            diagnostics = trainer.step(
                rows,
                rewards,
                past_reward=0.5,
                replay_gate=lambda pre: online.replay_failures(gates, pre),
            )
        except (ArithmeticError, RuntimeError) as exc:
            failures.append(f"{type(exc).__name__}: {exc}")
    peak = torch.cuda.max_memory_allocated() / 2**30
    if diagnostics is not None and not diagnostics["stepped"]:
        failures += diagnostics["replay_failures"]
    elif diagnostics is not None:
        failures += online.failed_gates(
            gates, diagnostics, peak, state.adapter_hash(trainer.model) != original, arm, False
        )
        if not failures:
            updates += 1
            checkpoint = online.checkpoint_receipt(
                path / "checkpoint",
                trainer,
                Position(arm, updates),
                {"plan": pin, "phase": PHASE, "rollout": rollout_pin, "previous": previous},
            )
    if peak > gates["peak_allocated_gib"] and "memory" not in failures:
        failures.append("memory")
    return {
        "plan_sha256": pin,
        "previous_sha256": previous,
        "phase": PHASE,
        "arm": arm,
        "attempt": slot["attempt"],
        "rollout_sha256": rollout_pin,
        "permutations_sha256": file_sha(path / "permutations.json"),
        "stats": stats,
        "updates": updates,
        "checkpoint": checkpoint,
        "failures": failures,
        "initial_adapter_sha256": original,
        "same_logits_ratio_error": parity,
        "archived_first_batch_parity": archive_parity,
        "peak_allocated_gib": peak,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "seconds": time.monotonic() - started,
        "diagnostics": diagnostics,
    }


def train(plan, pin, arm, gpu):
    online.check_worker(plan, gpu)
    if plan["placement"][arm] != gpu:
        raise ValueError("P1 fit worker is on the wrong frozen GPU")
    _, _, _, engine, _, pilot, _, _, _ = online.archive()
    folder = ROOT / arm
    with evidence._locked(folder), pilot.devices.reserve_device(gpu):
        rows, previous = history(folder, plan, pin, arm)
        if rows and (rows[-1]["failures"] or len(rows) == BATCHES):
            return
        runtime = Path(tempfile.mkdtemp(prefix="runtime-", dir=folder)) / "model"
        _, model, tokenizer, initial = engine.linear._runtime(runtime, gpu, True)
        if initial != plan["initial_adapter"]:
            raise ValueError("Unexpected starting adapter")
        trainer = OnlineTrainer(model, plan["sampler"], "grpo", plan["optimizer"]["adamw"])
        last = next((i for i in reversed(range(len(rows))) if rows[i]["checkpoint"]), None)
        updates = 0
        if last is not None:
            report = rows[last]
            path = folder / f"batch-{last + 1:02d}/checkpoint"
            position = online.restore(path, trainer, report["checkpoint"])
            if position != Position(arm, report["updates"]):
                raise ValueError("Optimizer restart position changed")
            updates = position.next_update
        for index in range(len(rows), BATCHES):
            path = Path(tempfile.mkdtemp(prefix=f"pending-{index + 1:02d}-", dir=folder))
            print(f"{arm} batch {index + 1} started", flush=True)
            report = capture_update(
                path,
                trainer,
                tokenizer,
                plan,
                pin,
                arm,
                plan["schedules"][arm][index],
                previous,
                updates,
            )
            evidence._save(path / "report.json", report)
            dest = folder / f"batch-{index + 1:02d}"
            path.rename(dest)
            evidence._flush(folder)
            previous, updates = file_sha(dest / "report.json"), report["updates"]
            print(
                json.dumps({k: report[k] for k in ("stats", "updates", "failures", "seconds")}),
                flush=True,
            )
            if report["failures"]:
                break


def check_traces(path, report, slot, plan, arm, fixed, truth):
    traces = evidence._read(path / "rollouts.json", report["rollout_sha256"])
    saved = evidence._read(path / "permutations.json", report["permutations_sha256"])
    schedule = [(case, draw) for case in slot["cases"] for draw in range(4)]
    lengths = [
        p1_continue.verify_rollout(row, case, draw, plan)
        for row, (case, draw) in zip(traces, schedule, strict=True)
    ]
    grades = [fixed.grade(row["text"], row["capped"], truth[row["case"]]) for row in traces]
    exact = [int(grade["exact"]) for grade in grades]
    rewards, permutations = reward_vector(arm, grades, exact, slot)
    parity = report["archived_first_batch_parity"]
    if arm == "shuffled" and slot["attempt"] == plan["seed1"]["first_attempt"]:
        if parity != first_batch_parity(plan["seed1"], traces) or not parity["passed"]:
            raise ValueError("Shuffled first batch differs from archived seed 1")
    elif parity is not None:
        raise ValueError("Unexpected archived parity evidence")
    tokens, active = map(sum, zip(*lengths, strict=True))
    if (
        grades != [row["grade"] for row in traces]
        or exact != [row["exact_reward"] for row in traces]
        or rewards != [row["reward"] for row in traces]
        or saved != permutations
        or tokens != report["stats"]["tokens"]
        or active != report["stats"]["active_tokens"]
        or sum(exact) != report["stats"]["exact"]
        or mixed_count(rewards) != report["stats"]["mixed_training_groups"]
        or sum(g["changed"] for g in permutations) != report["stats"]["changed_labels"]
    ):
        raise ValueError("Training masks, rewards or permutation evidence changed")


def audited_endpoints(plan, pin):
    fixed, _, _, _, _, _, _, _, truth = online.archive()
    policies = {
        "base": {"adapter_sha256": plan["initial_adapter"], "updates": 0},
        "grpo-seed1": plan["seed1"]["checkpoint"],
    }
    summary = {}
    for arm in ARMS:
        folder = ROOT / arm
        rows, last_pin = history(folder, plan, pin, arm)
        prior, checkpoint = plan["initial_adapter"], None
        for i, report in enumerate(rows, 1):
            path = folder / f"batch-{i:02d}"
            slot = plan["schedules"][arm][i - 1]
            if report["initial_adapter_sha256"] != prior:
                raise ValueError("Unexpected live actor lineage")
            if not report["failures"]:
                check_traces(path, report, slot, plan, arm, fixed, truth)
                if bool(report["checkpoint"]) != bool(report["stats"]["mixed_training_groups"]):
                    raise ValueError("Update admission differs from the frozen mixed-group rule")
            if report["checkpoint"]:
                new = report["checkpoint"]["adapter_sha256"]
                diagnostics = report["diagnostics"]
                if online.replay_failures(plan["gates"], diagnostics["pre"]) or online.failed_gates(
                    plan["gates"],
                    diagnostics,
                    report["peak_allocated_gib"],
                    new != prior,
                    arm,
                    False,
                ):
                    raise ValueError("Published P1 checkpoint failed replay or safety audit")
                receipt = path / "report.json"
                checkpoint = evaluation.checkpoint_record(
                    online.REPO, receipt, file_sha(receipt), new
                )
                prior = new
        complete = len(rows) == BATCHES and not any(row["failures"] for row in rows)
        summary[arm] = {
            "complete": complete,
            "batches": len(rows),
            "last_report_sha256": last_pin,
            "updates": rows[-1]["updates"] if rows else 0,
            "failures": [reason for row in rows for reason in row["failures"]],
            "archived_first_batch_parity": rows[0]["archived_first_batch_parity"] if rows else None,
            "totals": {
                key: sum(row["stats"][key] for row in rows)
                for key in (
                    "draws",
                    "exact",
                    "exact_e2",
                    "parsed",
                    "capped",
                    "tokens",
                    "active_tokens",
                    "mixed_groups",
                    "mixed_training_groups",
                    "changed_labels",
                    "groups_with_content_contrast",
                )
            },
        }
        if complete:
            # A uniform final batch leaves the previously verified state at the fixed boundary.
            policies[arm] = checkpoint or dict(policies["base"])
    return policies, summary


def all_fits_pass(summary):
    return (
        set(summary) == set(ARMS)
        and all(
            row["complete"] and row["batches"] == BATCHES and not row["failures"]
            for row in summary.values()
        )
        and (summary["shuffled"]["archived_first_batch_parity"] or {}).get("passed") is True
    )


def read_evaluation_plan(pin):
    plan = campaign.read_plan("p1-eval", pin)
    upstream = plan["upstream"]
    fit = read_plan(upstream["fit_plan_sha256"])
    endpoints = evidence._read(ROOT / "endpoints.json", upstream["endpoints_sha256"])
    if (
        endpoints["plan_sha256"] != upstream["fit_plan_sha256"]
        or not all_fits_pass(endpoints["arms"])
        or endpoints["policies"] != plan["policies"]
        or set(plan["policies"]) != {"base", "grpo-seed1", *ARMS}
        or plan["policies"]["grpo-seed1"] != fit["seed1"]["checkpoint"]
        or plan["contrasts"] != campaign.P1_CONTRASTS
        or plan["panel"] != fit["panel"]
        or any(upstream[name] != fit[name] for name in ("p0_plan_sha256", "p0_score_sha256"))
    ):
        raise ValueError("P1 evaluation requires both complete, verified fit endpoints")
    return plan


def run_evaluation(pin):
    plan = read_evaluation_plan(pin)
    folder = campaign.ROOT / "p1-eval"
    with evidence._locked(folder / "controller"):
        if not (folder / "scores.json").exists():
            codes = campaign.jobs(
                plan,
                folder,
                [
                    (
                        f"p1-eval-gpu{gpu}",
                        gpu,
                        "tools.rlaif.p1_replication_train",
                        ["eval-worker", "--sha256", pin, "--gpu", str(gpu)],
                    )
                    for gpu in (0, 1)
                ],
            )
            if any(codes.values()):
                raise RuntimeError("P1 evaluation requires both complete shards")
        evaluation.score(folder, plan, pin)
        score_pin = file_sha(folder / "scores.json")
        campaign.status(f"Verified [P1 score receipt](p1-eval/scores.json) `{score_pin}`.")


def run(pin):
    plan = read_plan(pin)
    with evidence._locked(ROOT / "controller"):
        codes = campaign.jobs(
            plan,
            ROOT,
            [
                (
                    arm,
                    gpu,
                    "tools.rlaif.p1_replication_train",
                    ["worker", "--sha256", pin, "--arm", arm, "--gpu", str(gpu)],
                )
                for arm, gpu in PLACEMENT.items()
            ],
        )
        if any(codes.values()):
            raise RuntimeError("A fit worker failed before publishing its terminal evidence")
        policies, summary = audited_endpoints(plan, pin)
        audit = {"plan_sha256": pin, "arms": summary, "policies": policies}
        evidence._confirm(ROOT / "endpoints.json", audit)
        campaign.status("Published [P1 endpoint audit](p1-fit/endpoints.json).")
        if not all_fits_pass(summary) or set(policies) != {"base", "grpo-seed1", *ARMS}:
            campaign.status("P1 evaluation withheld because both fits must pass the full audit.")
            return
        folder = campaign.ROOT / "p1-eval"
        eval_plan = {
            "version": "p1-replication-v1",
            "stage": "p1-eval",
            "replication_protocol_sha256": campaign.protocol_pin(),
            "upstream": {
                "p0_plan_sha256": plan["p0_plan_sha256"],
                "p0_score_sha256": plan["p0_score_sha256"],
                "fit_plan_sha256": pin,
                "endpoints_sha256": file_sha(ROOT / "endpoints.json"),
            },
            **{
                key: plan[key]
                for key in ("sampler", "split", "reserve", "devices", "worker_environment", "panel")
            },
            "policies": policies,
            "contrasts": campaign.P1_CONTRASTS,
            "sources": plan["sources"],
        }
        evidence._confirm(folder / "plan.json", eval_plan)
        eval_pin = file_sha(folder / "plan.json")
    campaign.status(f"Froze [P1 evaluation plan](p1-eval/plan.json) `{eval_pin}`.")
    run_evaluation(eval_pin)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="mode", required=True)
    frozen = modes.add_parser("freeze")
    frozen.add_argument("--p0-plan", required=True)
    frozen.add_argument("--p0-score", required=True)
    for mode in ("run", "worker", "eval-worker"):
        cmd = modes.add_parser(mode)
        cmd.add_argument("--sha256", required=True)
        if mode in ("worker", "eval-worker"):
            cmd.add_argument("--gpu", required=True, choices=(0, 1), type=int)
        if mode == "worker":
            cmd.add_argument("--arm", choices=ARMS, required=True)
    args = cli.parse_args()
    if args.mode == "freeze":
        print(freeze(args.p0_plan, args.p0_score))
    elif args.mode == "run":
        run(args.sha256)
    elif args.mode == "eval-worker":
        plan = read_evaluation_plan(args.sha256)
        evaluation.capture(campaign.ROOT / "p1-eval", plan, args.sha256, args.gpu)
    else:
        train(read_plan(args.sha256), args.sha256, args.arm, args.gpu)


if __name__ == "__main__":
    main()
