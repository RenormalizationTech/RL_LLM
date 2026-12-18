"""Fresh, problem-paired evaluation of the final common P1 training boundary."""

from __future__ import annotations

import json
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.rlaif.p1_online import ARMS, EVAL_BLOCK, archive, reports, restore
from tools.rlaif.p1_online_train import OnlineTrainer
from tools.student_rl14b.contracts import file_sha

POLICIES = ("base", *ARMS)
METRICS = ("exact", "exact_e2")
BLOCK = EVAL_BLOCK


def bind(out, plan, pin):
    histories = {arm: reports(out / "matched" / arm, plan, pin, "matched", arm)[0] for arm in ARMS}
    safe = {arm: [row for row in rows if not row["failures"]] for arm, rows in histories.items()}
    common = min(map(len, safe.values()))
    if common == 0:
        raise ValueError("No safe common matched training boundary")
    records = {"base": {"adapter_sha256": plan["initial_adapter"], "updates": 0}}
    for arm in ARMS:
        index = next((i for i in reversed(range(common)) if safe[arm][i]["checkpoint"]), None)
        if index is None:
            raise ValueError(f"{arm} has no verified matched update")
        path = out / "matched" / arm / f"batch-{index + 1:02d}" / "report.json"
        records[arm] = {
            **safe[arm][index]["checkpoint"],
            "updates": safe[arm][index]["updates"],
            "report": str(path.relative_to(out)),
            "report_sha256": file_sha(path),
        }
    folder = out / "eval"
    with evidence._locked(folder):
        evidence._confirm(
            folder / "binding.json",
            {
                "plan_sha256": pin,
                "common_training_batches": common,
                "policies": records,
                "attempts_per_arm": {arm: len(rows) for arm, rows in histories.items()},
            },
        )
    return file_sha(folder / "binding.json")


def capture(out, plan, pin, binding_pin, policy, gpu):
    info = plan["evaluation"]
    binding = evidence._read(out / "eval/binding.json", binding_pin)
    if binding["plan_sha256"] != pin:
        raise ValueError("Evaluation plan changed")
    public = evidence._read(out / "public.json", info["public_sha256"])
    fixed, _, _, engine, scale, pilot, _, _, _ = archive()
    bench, _ = fixed.benchmark()
    folder = out / "eval" / policy
    with evidence._locked(folder), pilot.devices.reserve_device(gpu):
        receipt = folder / "complete.json"
        if receipt.exists():
            read_policy(out, info, binding_pin, policy)
            return
        runtime = tempfile.mkdtemp(prefix="runtime-", dir=folder)
        _, model, tokenizer, initial = engine.linear._runtime(
            folder / runtime / "model", gpu, trainable=policy != "base"
        )
        if initial != plan["initial_adapter"]:
            raise ValueError("Unexpected fresh evaluation base")
        record = binding["policies"][policy]
        if policy != "base":
            report = out / record["report"]
            verified = evidence._read(report, record["report_sha256"])
            if any(verified["checkpoint"][key] != record[key] for key in verified["checkpoint"]):
                raise ValueError("Evaluation checkpoint binding changed")
            trainer = OnlineTrainer(model, plan["sampler"], policy, plan["optimizer"]["adamw"])
            restore(report.parent / "checkpoint", trainer, verified["checkpoint"])
            del trainer
        model.eval()
        panel = SimpleNamespace(stage=info["stage"], plan={"panel_seed": info["seed"]})
        schedule = [(row, draw) for row in public for draw in range(info["draws"])]
        if info["tail_seeds"] != [
            bench.sample_seed(panel, "tail", row["case_id"], draw) for row, draw in schedule
        ]:
            raise ValueError("Frozen evaluation tail seeds changed")
        pins = {}
        max_block_seconds = 240.0
        for offset in range(0, len(schedule), BLOCK):
            if info["prefix_seeds"][offset // BLOCK] != bench.sample_seed(panel, "prefix", offset):
                raise ValueError("Frozen evaluation prefix seed changed")
            path = folder / f"block-{offset:02d}.json"
            batch = schedule[offset : offset + BLOCK]
            if path.exists():
                payload = evidence._read(path)
                if payload["binding_sha256"] != binding_pin or payload["policy"] != policy:
                    raise ValueError("Stored evaluation block has a different binding")
                bench.validate_rows(payload["rows"], batch, panel, plan["sampler"], tokenizer)
            else:
                if time.time() + max_block_seconds * 1.25 > plan["deadline"]:
                    print(f"{policy} evaluation stopped at safe deadline boundary", flush=True)
                    return
                started = time.monotonic()
                rows = bench.capture_block(
                    panel, offset, batch, plan["sampler"], scale, torch, model, tokenizer
                )
                bench.validate_rows(rows, batch, panel, plan["sampler"], tokenizer)
                elapsed = time.monotonic() - started
                max_block_seconds = max(elapsed, max_block_seconds)
                evidence._save(
                    path,
                    {
                        "binding_sha256": binding_pin,
                        "policy": policy,
                        "rows": rows,
                        "seconds": elapsed,
                    },
                )
                print(
                    f"{policy} evaluation block {offset // BLOCK + 1} complete in {elapsed:.1f}s",
                    flush=True,
                )
            pins[path.name] = file_sha(path)
        evidence._save(receipt, {"binding_sha256": binding_pin, "policy": policy, "blocks": pins})
        read_policy(out, info, binding_pin, policy)


def read_policy(out, info, binding_pin, policy):
    folder = out / "eval" / policy
    body = evidence._read(folder / "complete.json")
    files = {
        f"block-{offset:02d}.json" for offset in range(0, info["cases"] * info["draws"], BLOCK)
    }
    if (
        body["binding_sha256"] != binding_pin
        or body["policy"] != policy
        or set(body["blocks"]) != files
    ):
        raise ValueError("Incomplete or mismatched evaluation capture")
    rows = []
    for name in sorted(files):
        block = evidence._read(folder / name, body["blocks"][name])
        if block["binding_sha256"] != binding_pin or block["policy"] != policy:
            raise ValueError("Evaluation block binding changed")
        rows.extend(block["rows"])
    return rows


def paired_statistics(by_policy, case_ids, draws, replicates, seed):
    """Keep each problem's paired draws together across the three fixed policies."""
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(case_ids), size=(replicates, len(case_ids)))
    result = {}
    expected = [(case, draw) for case in case_ids for draw in range(draws)]
    for policy in POLICIES:
        if [(row["case_id"], row["sample"]) for row in by_policy[policy]] != expected:
            raise ValueError(f"Evaluation pairing or draw order changed for {policy}")
    for metric in METRICS:
        values = {
            name: np.array([row[metric] for row in by_policy[name]], dtype=float)
            .reshape(len(case_ids), draws)
            .mean(axis=1)
            for name in POLICIES
        }
        result[metric] = {}
        for lhs, rhs in (("ppo", "grpo"), ("ppo", "base"), ("grpo", "base")):
            delta = values[lhs] - values[rhs]
            quantiles = np.quantile(delta[indices].mean(axis=1), (0.025, 0.975))
            result[metric][f"{lhs}_minus_{rhs}"] = {
                "points": float(delta.mean() * 100),
                "ci95_points": (quantiles * 100).tolist(),
            }
    return result


def score(out, plan, pin, binding_pin):
    info = plan["evaluation"]
    binding = evidence._read(out / "eval/binding.json", binding_pin)
    if binding["plan_sha256"] != pin:
        raise ValueError("Evaluation plan changed")
    public = evidence._read(out / "public.json", info["public_sha256"])
    keys = evidence._read(out / "oracle.json", info["oracle_sha256"])
    excluded = set(evidence._read(out / "excluded-groups.json", info["excluded_sha256"]))
    fixed, _, _, _, _, pilot, _, _, _ = archive()
    teacher = pilot.teacher
    truth = {}
    for row in public:
        case = row["case_id"]
        problem = teacher.P1Problem.model_validate_json(row["prompt"].splitlines()[1])
        answer = teacher.energy_reference(problem).coefficients
        if (
            case in excluded
            or teacher.leakage_group_id(problem) != case
            or row["prompt"] != pilot.public_prompt(problem)
            or not teacher.check_energy_series(problem, answer).accepted
            or pilot.series_final(answer) != pilot.canonical(keys[case])
        ):
            raise ValueError("Independent fresh oracle failed verification")
        truth[case] = answer
    by_policy = {}
    for policy in POLICIES:
        by_policy[policy] = [
            {**row, **fixed.grade(row["text"], row["truncated"], truth[row["case_id"]])}
            for row in read_policy(out, info, binding_pin, policy)
        ]
    comparison = paired_statistics(
        by_policy, list(truth), info["draws"], info["bootstrap_replicates"], info["bootstrap_seed"]
    )
    result = {
        "plan_sha256": pin,
        "binding_sha256": binding_pin,
        "panel_cases": len(truth),
        "draws_per_case": info["draws"],
        "primary": "PPO minus GRPO full exact, exploratory one-seed comparison",
        "counts": {
            policy: {
                metric: sum(row[metric] for row in rows)
                for metric in (*METRICS, "usable", "truncated", "forced_close", "tokens")
            }
            for policy, rows in by_policy.items()
        },
        "paired": comparison,
        "evaluation_receipts": {
            policy: file_sha(out / "eval" / policy / "complete.json") for policy in POLICIES
        },
    }
    evidence._confirm(out / "eval/scores.json", result)
    print(json.dumps(result), flush=True)
    return result
