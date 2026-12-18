"""Pinned panels, sharded fixed3072 decoding, and audited paired scoring."""

from __future__ import annotations

import json
import tempfile
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file

from cmt_verifier.rational import CandidateInvalid, parse_completion
from tools.rlaif import p1_online as online
from tools.student_rl14b import state
from tools.student_rl14b.contracts import digest, file_sha

evidence = online.evidence
BLOCK, CASES, DRAWS, REPS = 8, 128, 2, 10_000
ARCHIVE = online.ROOT / "run-02-continuation"
ARCHIVE_PIN = "5fe5a92675f719ee11acd204b1252717dfb71a69ba936dab649a115e485a1b27"
ARCHIVE_BINDING = "ed9e9947be8f01ba53d71cd576cb4e6a9b3ba098aa92d879432a510f06872e49"
METRICS = ("exact", "exact_e2")
PANELS = {
    "p0": (26121701, 26121711),
    "p1-eval": (26121702, 26121712),
}


def shard_offsets(draws: int, gpu: int) -> range:
    if gpu not in (0, 1) or draws % (2 * BLOCK):
        raise ValueError("Expected two equal shards of whole decoder blocks")
    return range(gpu * BLOCK, draws, 2 * BLOCK)


def archived_inputs():
    parent = online.read_plan(ARCHIVE, ARCHIVE_PIN)
    binding = evidence._read(ARCHIVE / "eval/binding.json", ARCHIVE_BINDING)
    if (
        binding["plan_sha256"] != ARCHIVE_PIN
        or binding["common_training_batches"] != 12
        or binding["attempts_per_arm"] != {"ppo": 12, "grpo": 12}
    ):
        raise ValueError("P0 requires the fixed, completed online training boundary")
    info = parent["evaluation"]
    historical = evidence._read(ARCHIVE / "excluded-groups.json", info["excluded_sha256"])
    prior = evidence._read(ARCHIVE / "public.json", info["public_sha256"])
    seen = {row["case_id"] for row in prior}
    if len(historical) != len(set(historical)) or len(historical) != 6713:
        raise ValueError("Expected exactly 6,713 historical exclusion groups")
    if len(prior) != len(seen) or len(seen) != 32 or seen.intersection(historical):
        raise ValueError("Expected 32 disjoint online evaluation groups")
    return parent, binding, set(historical) | seen


def checkpoint_record(root, report_file, report_pin, expected_adapter):
    report = evidence._read(report_file, report_pin)
    pin = report["checkpoint"]
    folder = report_file.parent / "checkpoint"
    manifest = evidence._read(folder / "manifest.json", pin["manifest_sha256"])
    if (
        report["failures"]
        or pin["adapter_sha256"] != expected_adapter
        or manifest["adapter_sha256"] != expected_adapter
        or pin["optimizer_sha256"] != manifest["optimizer_sha256"]
        or pin["position"] != manifest["position"]
        or pin["position"]["next_update"] != report["updates"]
        or set(manifest["files_sha256"])
        != {"adapter.safetensors", "optimizer.pt", "rng.safetensors", "rng.json"}
    ):
        raise ValueError("Checkpoint receipt, position or identity changed")
    for name, expected in manifest["files_sha256"].items():
        member = folder / name
        if member.resolve() != member or file_sha(member) != expected:
            raise ValueError(f"Checkpoint member changed at {member}")
    critic = pin["critic_sha256"]
    if critic is not None and file_sha(folder / "critic.safetensors") != critic:
        raise ValueError("Critic member changed")
    if state.tensor_hash(load_file(folder / "adapter.safetensors")) != expected_adapter:
        raise ValueError("Checkpoint adapter tensor identity changed")
    return {
        "report": str(report_file.relative_to(root)),
        "report_sha256": report_pin,
        "adapter_sha256": expected_adapter,
        "updates": report["updates"],
    }


def p0_policies(parent, binding):
    records = binding["policies"]
    base = {"adapter_sha256": parent["initial_adapter"], "updates": 0}
    if records["base"] != base:
        raise ValueError("Unexpected archived base adapter")
    policies = {"base": base}
    for policy in ("ppo", "grpo"):
        record = records[policy]
        report_path = ARCHIVE / record["report"]
        report = evidence._read(report_path, record["report_sha256"])
        histories, pin = online.reports(
            ARCHIVE / "matched" / policy, parent, ARCHIVE_PIN, "matched", policy
        )
        if (
            len(histories) != 12
            or pin != record["report_sha256"]
            or report != histories[-1]
            or report["updates"] != 12
            or any(row["failures"] for row in histories)
            or any(record[key] != value for key, value in report["checkpoint"].items())
        ):
            raise ValueError("Archived checkpoint is outside the fixed final boundary")
        policies[policy] = checkpoint_record(
            online.REPO, report_path, pin, record["adapter_sha256"]
        )
    return policies


def make_panel(root, stage, excluded):
    """Bind candidate stream and exclusions before generating the fresh panel."""
    fixed, _, _, _, _, pilot, keys, _, _ = online.archive()
    bench, _ = fixed.benchmark()
    seed, bootstrap_seed = PANELS[stage]
    name = f"p1-replication-{stage}"
    if not keys.keys() <= excluded:
        raise ValueError("Exclusions omit training leakage groups")
    inventory = sorted(excluded)
    evidence._confirm(root / "excluded-groups.json", inventory)
    recipe = {
        "stage": name,
        "seed": seed,
        "cases": CASES,
        "excluded_count": len(inventory),
        "excluded_sha256": digest(inventory),
        "scenario": "archived ordinary energy perturbation generator",
    }
    evidence._confirm(root / "panel-recipe.json", recipe)
    public, oracle = bench.fresh_cases(pilot, set(inventory), name, CASES, seed)
    verify_panel(public, oracle, inventory, CASES)
    evidence._confirm(root / "public.json", public)
    evidence._confirm(root / "oracle.json", oracle)
    panel = SimpleNamespace(stage=name, plan={"panel_seed": seed})
    schedule = [(row, draw) for row in public for draw in range(DRAWS)]
    return {
        **recipe,
        "draws": DRAWS,
        "block": BLOCK,
        "replicates": REPS,
        "bootstrap_seed": bootstrap_seed,
        "recipe_sha256": file_sha(root / "panel-recipe.json"),
        "public_sha256": digest(public),
        "oracle_sha256": digest(oracle),
        "prefix_seeds": [
            bench.sample_seed(panel, "prefix", off) for off in range(0, len(schedule), BLOCK)
        ],
        "tail_seeds": [
            bench.sample_seed(panel, "tail", row["case_id"], draw) for row, draw in schedule
        ],
    }


def verify_panel(public, oracle, excluded, count):
    cases = {row["case_id"] for row in public}
    if len(public) != count or len(cases) != count or cases != set(oracle) or cases & set(excluded):
        raise ValueError("Panel has duplicate, excluded or unkeyed cases")


def read_panel(root, info):
    public = evidence._read(root / "public.json", info["public_sha256"])
    oracle = evidence._read(root / "oracle.json", info["oracle_sha256"])
    excluded = evidence._read(root / "excluded-groups.json", info["excluded_sha256"])
    evidence._read(root / "panel-recipe.json", info["recipe_sha256"])
    if len(excluded) != info["excluded_count"] or excluded != sorted(set(excluded)):
        raise ValueError("Frozen exclusion inventory changed")
    verify_panel(public, oracle, excluded, info["cases"])
    return public, oracle


def swap_policy(model, record, initial_tensors):
    if "report" not in record:
        tensors = initial_tensors
    else:
        report = online.REPO / record["report"]
        verified = checkpoint_record(
            online.REPO, report, record["report_sha256"], record["adapter_sha256"]
        )
        if verified != record:
            raise ValueError("Frozen evaluation adapter record changed")
        tensors = load_file(report.parent / "checkpoint/adapter.safetensors")
    params = dict(model.named_parameters())
    if set(tensors) != set(initial_tensors) or any(
        tensors[name].dtype != params[name].dtype or tensors[name].shape != params[name].shape
        for name in tensors
    ):
        raise ValueError("Evaluation adapter inventory or precision differs")
    with torch.no_grad():
        for name, tensor in tensors.items():
            params[name].copy_(tensor)
    if state.adapter_hash(model) != record["adapter_sha256"]:
        raise ValueError("Evaluation adapter failed exact load")


def read_block(folder, offset, plan_pin, policy, expected_sha=None):
    block = evidence._read(folder / f"block-{offset:03d}.json", expected_sha)
    if (block["plan_sha256"], block["policy"], block["offset"], block["gpu"]) != (
        plan_pin,
        policy,
        offset,
        (offset // BLOCK) % 2,
    ):
        raise ValueError("Evaluation block placement or identity changed")
    return block


def capture(root, plan, pin, gpu):
    online.check_worker(plan, gpu)
    info = plan["panel"]
    fixed, _, _, engine, scale, pilot, _, _, _ = online.archive()
    bench, _ = fixed.benchmark()
    public = evidence._read(root / "public.json", info["public_sha256"])
    panel = SimpleNamespace(stage=info["stage"], plan={"panel_seed": info["seed"]})
    schedule = [(row, draw) for row in public for draw in range(info["draws"])]
    offsets = shard_offsets(len(schedule), gpu)
    folder = root / f"gpu-{gpu}"
    with evidence._locked(folder), pilot.devices.reserve_device(gpu):
        if (folder / "complete.json").exists():
            read_shard(root, plan, pin, gpu)
            return
        runtime = Path(tempfile.mkdtemp(prefix="runtime-", dir=folder)) / "model"
        _, model, tokenizer, initial = engine.linear._runtime(runtime, gpu, False)
        if initial != plan["policies"]["base"]["adapter_sha256"]:
            raise ValueError("Unexpected frozen base")
        initial_tensors = state.adapter_tensors(model)
        model.eval()
        pins = {}
        for policy, record in plan["policies"].items():
            swap_policy(model, record, initial_tensors)
            dest = folder / policy
            dest.mkdir(mode=0o700, exist_ok=True)
            pins[policy] = {}
            for offset in offsets:
                batch = schedule[offset : offset + BLOCK]
                prefix_seed = bench.sample_seed(panel, "prefix", offset)
                if (
                    prefix_seed != info["prefix_seeds"][offset // BLOCK]
                    or [
                        bench.sample_seed(panel, "tail", row["case_id"], draw)
                        for row, draw in batch
                    ]
                    != info["tail_seeds"][offset : offset + BLOCK]
                ):
                    raise ValueError("Frozen decoder seeds changed")
                name = f"block-{offset:03d}.json"
                path = dest / name
                if path.exists():
                    prior = read_block(dest, offset, pin, policy)
                    if prior["adapter_sha256"] != record["adapter_sha256"]:
                        raise ValueError("Stored block uses another adapter")
                    bench.validate_rows(prior["rows"], batch, panel, plan["sampler"], tokenizer)
                else:
                    started = time.monotonic()
                    rows = bench.capture_block(
                        panel, offset, batch, plan["sampler"], scale, torch, model, tokenizer
                    )
                    bench.validate_rows(rows, batch, panel, plan["sampler"], tokenizer)
                    elapsed = time.monotonic() - started
                    evidence._save(
                        path,
                        {
                            "plan_sha256": pin,
                            "policy": policy,
                            "offset": offset,
                            "gpu": gpu,
                            "adapter_sha256": record["adapter_sha256"],
                            "prefix_seed": prefix_seed,
                            "rows": rows,
                            "seconds": elapsed,
                        },
                    )
                    print(
                        f"GPU {gpu} {policy} block {offset // BLOCK + 1} in {elapsed:.1f}s",
                        flush=True,
                    )
                pins[policy][name] = file_sha(path)
        evidence._save(folder / "complete.json", {"plan_sha256": pin, "gpu": gpu, "blocks": pins})


def read_shard(root, plan, pin, gpu):
    folder = root / f"gpu-{gpu}"
    receipt = evidence._read(folder / "complete.json")
    offsets = tuple(shard_offsets(plan["panel"]["cases"] * plan["panel"]["draws"], gpu))
    blocks = receipt["blocks"]
    expected = {f"block-{off:03d}.json" for off in offsets}
    if (
        receipt["plan_sha256"] != pin
        or receipt["gpu"] != gpu
        or set(blocks) != set(plan["policies"])
        or any(set(files) != expected for files in blocks.values())
    ):
        raise ValueError("Incomplete evaluation work")
    by_policy = {}
    for policy, record in plan["policies"].items():
        by_policy[policy] = {}
        for off in offsets:
            block = read_block(
                folder / policy, off, pin, policy, blocks[policy][f"block-{off:03d}.json"]
            )
            if (
                block["adapter_sha256"] != record["adapter_sha256"]
                or block["prefix_seed"] != plan["panel"]["prefix_seeds"][off // BLOCK]
                or [row["tail_seed"] for row in block["rows"]]
                != plan["panel"]["tail_seeds"][off : off + BLOCK]
            ):
                raise ValueError("Frozen block decoder or adapter changed")
            by_policy[policy][off] = block["rows"]
    return by_policy


def ordered_rows(root, plan, pin, public):
    shards = [read_shard(root, plan, pin, gpu) for gpu in (0, 1)]
    schedule = [(row["case_id"], draw) for row in public for draw in range(plan["panel"]["draws"])]
    result = {}
    for policy in plan["policies"]:
        ordered = {**shards[0][policy], **shards[1][policy]}
        result[policy] = [row for off in sorted(ordered) for row in ordered[off]]
        if [(row["case_id"], row["sample"]) for row in result[policy]] != schedule:
            raise ValueError("Decoder schedule or pairing changed")
    return result


def truth_table(public, oracle):
    _, _, _, _, _, pilot, _, _, _ = online.archive()
    teacher = pilot.teacher
    truth = {}
    for row in public:
        case = row["case_id"]
        problem = teacher.P1Problem.model_validate_json(row["prompt"].splitlines()[1])
        answer = teacher.energy_reference(problem).coefficients
        if (
            teacher.leakage_group_id(problem) != case
            or row["prompt"] != pilot.public_prompt(problem)
            or not teacher.check_energy_series(problem, answer).accepted
            or pilot.series_final(answer) != pilot.canonical(oracle[case])
        ):
            raise ValueError("An independent oracle or leakage-group check failed")
        truth[case] = answer
    return truth


def independent_grade(row, expected):
    candidate = None
    text = row["text"]
    if not row["truncated"] and text.rstrip().endswith("</final>"):
        try:
            result = parse_completion(text.encode(), False)
            candidate = tuple(Fraction(x.numerator, x.denominator) for x in result)
        except CandidateInvalid:
            pass
    return {
        "usable": candidate is not None,
        "exact": candidate == expected,
        "exact_e2": candidate is not None and candidate[2] == expected[2],
    }


def pair_intervals(rows, contrasts, info):
    shape = (info["cases"], info["draws"])
    indices = np.random.default_rng(info["bootstrap_seed"]).integers(
        0, shape[0], size=(info["replicates"], shape[0])
    )
    result = {metric: {} for metric in (*METRICS, "mutual_exact")}
    for lhs, rhs in contrasts:
        name = f"{lhs}_minus_{rhs}"
        for metric in METRICS:
            a, b = (
                np.array([r[metric] for r in rows[arm]], dtype=float).reshape(shape)
                for arm in (lhs, rhs)
            )
            d = (a - b).mean(1)
            result[metric][name] = {
                "points": float(100 * d.mean()),
                "ci95_points": (100 * np.quantile(d[indices].mean(1), [0.025, 0.975])).tolist(),
            }
        common = np.array(
            [a["usable"] and b["usable"] for a, b in zip(rows[lhs], rows[rhs], strict=True)],
            dtype=bool,
        )
        numerator = (
            (
                np.array(
                    [a["exact"] - b["exact"] for a, b in zip(rows[lhs], rows[rhs], strict=True)],
                    dtype=float,
                )
                * common
            )
            .reshape(shape)
            .sum(1)
        )
        denom = common.reshape(shape).sum(1)
        draws = int(denom.sum())
        sampled_denom = denom[indices].sum(1)
        finite = sampled_denom > 0
        samples = 100 * numerator[indices].sum(1)[finite] / sampled_denom[finite]
        result["mutual_exact"][name] = {
            "draws": draws,
            "lhs_exact": sum(
                int(r["exact"]) for r, ok in zip(rows[lhs], common, strict=True) if ok
            ),
            "rhs_exact": sum(
                int(r["exact"]) for r, ok in zip(rows[rhs], common, strict=True) if ok
            ),
            "points": float(100 * numerator.sum() / draws) if draws else None,
            "ci95_points": np.percentile(samples, [2.5, 97.5]).tolist() if len(samples) else None,
            "defined_replicates": len(samples),
        }
    return result


def audit_intervals(rows, contrasts, info, estimates):
    """Recompute the paired differences using per-problem integer counts."""
    n, draws = info["cases"], info["draws"]
    samples = np.random.default_rng(info["bootstrap_seed"]).integers(
        0, n, size=(info["replicates"], n)
    )
    for lhs, rhs in contrasts:
        name = f"{lhs}_minus_{rhs}"
        for metric in METRICS:
            delta = [
                sum(
                    rows[lhs][i * draws + j][metric] - rows[rhs][i * draws + j][metric]
                    for j in range(draws)
                )
                for i in range(n)
            ]
            points = 100 * sum(delta) / (n * draws)
            distribution = np.take(delta, samples).sum(axis=1) * 100 / (n * draws)
            estimate = estimates[metric][name]
            if not (
                np.isclose(points, estimate["points"])
                and np.allclose(np.percentile(distribution, (2.5, 97.5)), estimate["ci95_points"])
            ):
                raise ValueError("Independent paired bootstrap audit failed")
        paired = list(zip(rows[lhs], rows[rhs], strict=True))
        eligible = [(a["exact"], b["exact"]) for a, b in paired if a["usable"] and b["usable"]]
        denominators, differences = [], []
        for i in range(n):
            common = [
                (a["exact"], b["exact"])
                for a, b in paired[i * draws : (i + 1) * draws]
                if a["usable"] and b["usable"]
            ]
            denominators.append(len(common))
            differences.append(sum(a - b for a, b in common))
        est = estimates["mutual_exact"][name]
        if eligible:
            d = np.take(denominators, samples).sum(1)
            kept = d > 0
            dist = 100 * np.take(differences, samples).sum(1)[kept] / d[kept]
            if not (
                len(eligible) == est["draws"]
                and [sum(x) for x in zip(*eligible, strict=True)]
                == [est["lhs_exact"], est["rhs_exact"]]
                and np.isclose(100 * sum(differences) / len(eligible), est["points"])
                and np.allclose(np.percentile(dist, (2.5, 97.5)), est["ci95_points"])
                and len(dist) == est["defined_replicates"]
            ):
                raise ValueError("Independent mutually usable audit failed")
        elif est["draws"] != 0 or est["points"] is not None or est["ci95_points"] is not None:
            raise ValueError("Undefined mutually usable comparison changed")


def score(root, plan, pin):
    path = root / "scores.json"
    if path.exists():
        result = evidence._read(path)
        if result["plan_sha256"] != pin or result["shards"] != shard_pins(root):
            raise ValueError("Published score lineage changed")
        return result
    public, oracle = read_panel(root, plan["panel"])
    all_rows = ordered_rows(root, plan, pin, public)
    truth = truth_table(public, oracle)
    fixed, *_ = online.archive()
    fractions = {case: tuple(Fraction(value) for value in key) for case, key in oracle.items()}
    graded = {}
    for policy, rows in all_rows.items():
        graded[policy] = []
        for row in rows:
            case = row["case_id"]
            grade = fixed.grade(row["text"], row["truncated"], truth[case])
            second = independent_grade(row, fractions[case])
            if any(grade[name] != value for name, value in second.items()):
                raise ValueError("Independent answer audit failed")
            graded[policy].append({**row, **grade})
    contrasts = plan["contrasts"]
    paired = pair_intervals(graded, contrasts, plan["panel"])
    audit_intervals(graded, contrasts, plan["panel"], paired)
    counts = {
        policy: {
            "draws": len(rows),
            **{
                metric: sum(r[metric] for r in rows)
                for metric in (*METRICS, "usable", "truncated", "tokens")
            },
        }
        for policy, rows in graded.items()
    }
    result = {
        "plan_sha256": pin,
        "counts": counts,
        "paired": paired,
        "shards": shard_pins(root),
        "audited": True,
    }
    if plan["stage"] == "p0":
        result["advance"] = gate_passed(paired)
    evidence._save(path, result)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    return result


def shard_pins(root):
    return [file_sha(root / f"gpu-{gpu}/complete.json") for gpu in (0, 1)]


def gate_passed(paired):
    return paired["exact"]["grpo_minus_base"]["ci95_points"][0] > 0
