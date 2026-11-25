"""Run repeated, paired P1 inference with exact shared token prefixes."""

import argparse
import itertools
import math
import os
from collections import Counter
from pathlib import Path

from cmt_rl.dataset_keys import eligibility, leakage_group_id
from cmt_rl.dataset_pool import generate_candidate
from cmt_rl.dataset_protocol import Counts, FamilyCounts, PoolCaps, PoolConfig
from cmt_verifier.p1_contracts import P1Problem
from tools import sft_p1_reserved_policy as policy
from tools.eval_sft_p1_rank import _read_pinned, _write
from tools.sft_14b_smoke import _base, _digest, _runtime, _snapshot
from tools.sft_p1_diversity import _render
from tools.sft_p1_rank import _validation_loss

PILOT = Path("artifacts/sft-p1-reserved-policy-v1")
PILOT_PIN = "da580ff49076746b1dc881eb19365cd58b4d3ad462d9c2343717ccfbe64db1c7"
DATA_SEED = 180890973
SALT = "p1-reserved-answer-reliability-v1"
SEEDS = ((12090713, 50305889), (35081693, 41043949))


def freeze(root, snapshot):
    from transformers import AutoTokenizer

    old_budget = _read_pinned(policy.PREVIOUS / "protocol.json", policy.PREVIOUS_SHA)
    pilot = _read_pinned(PILOT / "protocol.json", PILOT_PIN)
    seen = policy._excluded()
    for previous, manifest in ((policy.PREVIOUS, old_budget), (PILOT, pilot)):
        seen.update(
            row["group_id"]
            for row in _read_pinned(
                previous / "prompts.json", manifest["files_sha256"]["prompts.json"]
            )
        )
    tokenizer = AutoTokenizer.from_pretrained(
        _snapshot(snapshot), local_files_only=True, trust_remote_code=False
    )
    empty = Counts(train=0, ml_development=0, parameter_test=0, structural_test=0)
    config = PoolConfig(
        seed=DATA_SEED,
        salt=SALT,
        pool_caps=PoolCaps(p1=1000, sw=0, normal_order=0),
        counts=FamilyCounts(p1=empty, sw=empty, normal_order=empty),
        exclusion_registry_sha256=policy.LEGACY_SHA,
    )
    counts = Counter()
    prompts, refs = [], []
    for index in range(config.pool_caps.p1):
        record = generate_candidate((config, "p1", index))
        if record is None or not isinstance(record.problem, P1Problem):
            continue
        predicate = eligibility(record.problem)
        if predicate not in policy.ORDINARY or counts[predicate] == policy.QUOTA:
            continue
        group = leakage_group_id(record.problem)
        if group in seen:
            continue
        seen.add(group)
        counts[predicate] += 1
        identity, prompt, _, final = _render(tokenizer, (group, record.problem))
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        prompts.append(dict(**identity, predicate=predicate, prompt_ids=ids))
        refs.append(dict(**identity, coefficients=[v.model_dump() for v in final]))
        if len(prompts) == policy.ITEMS:
            break
    if counts != Counter(dict.fromkeys(policy.ORDINARY, policy.QUOTA)):
        raise ValueError("Fresh P1 quota shortfall")
    root.mkdir(mode=0o700)
    _write(root / "prompts.json", prompts)
    _write(root / "references.json", refs)
    _write(
        root / "protocol.json",
        {
            "pilot_protocol_sha256": PILOT_PIN,
            "model_revision": policy.REVISION,
            "groups": policy.ITEMS,
            "per_stratum": policy.QUOTA,
            "draws_per_group": len(SEEDS),
            "data_seed": DATA_SEED,
            "salt": SALT,
            "draw_seeds_prefix_then_tail": SEEDS,
            "sampler": policy.SAMPLER,
            "eos": policy.EOS_IDS,
            "cap": policy.CAP,
            "reservation_including_inserted_tokens": policy.RESERVE,
            "primary": "paired exact E2 on all draws; invalid and capped count as failures",
            "interval": "exact enumerated stratified group bootstrap percentiles, descriptive only",
            "expected_base_validation_nll": pilot["expected_base_validation_nll"],
            "files_sha256": {n: _digest(root / n) for n in ("prompts.json", "references.json")},
            "source_sha256": {
                n: _digest(Path(n))
                for n in (*policy.SOURCES, "tools/sft_p1_inference_reliability.py")
            },
        },
    )
    print(_digest(root / "protocol.json"))


def run(args, protocol):
    from transformers import AutoTokenizer

    policy._check_device(args.gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("Incorrect CUDA mapping")
    output = args.root / f"draw-{args.draw}"
    output.mkdir(mode=0o700)

    torch, runtime = _runtime()
    snapshot = _snapshot(args.snapshot)
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    (open_id,) = tokenizer.encode("<think>", add_special_tokens=False)
    (close_id,) = tokenizer.encode("</think>", add_special_tokens=False)
    close = tokenizer.encode("</think>\n\n", add_special_tokens=False)
    if (
        len(close) != 2
        or close[0] != close_id
        or (tokenizer.eos_token_id, tokenizer.pad_token_id) != policy.EOS_IDS
    ):
        raise ValueError("Unexpected Qwen3 control token IDs")
    model = _base(torch, snapshot).eval()
    _, validation, _ = policy._manifests()
    delta = (
        _validation_loss(torch, model, validation.rows)["mean_nll"]
        - (protocol["expected_base_validation_nll"])
    )
    if not math.isfinite(delta) or abs(delta) > 1e-5:
        raise ValueError("Fresh base validation-loss parity failed")

    data = policy.rows(args.root, protocol)
    prompt_ids = [p["prompt_ids"] for p, _ in data]
    prefix_seed, tail_seed = SEEDS[args.draw]
    split = policy.CAP - policy.RESERVE
    prefixes = policy.generate(torch, model, prompt_ids, limit=split, seed=prefix_seed)
    states = [policy.branch(seq, open_id, close_id) for seq in prefixes]
    _write(
        output / "prefixes.json",
        {
            "ids": prefixes,
            "states": states,
            "close": close,
        },
    )
    print(f"draw {args.draw}: shared prefixes {dict(Counter(states))}", flush=True)
    seqs = {arm: [list(seq) for seq in prefixes] for arm in policy.ARMS}
    for use_reservation in (True, False):
        indices = [
            i
            for i, state in enumerate(states)
            if state != "completed" and (state == "thinking_open") == use_reservation
        ]
        if not indices:
            continue
        if any(len(prefixes[i]) != split for i in indices):
            raise ValueError("Ongoing prefix did not reach the split")
        contexts = [prompt_ids[i] + prefixes[i] for i in indices]
        native = policy.generate(torch, model, contexts, limit=policy.RESERVE, seed=tail_seed)
        reserved = (
            policy.generate(
                torch,
                model,
                [ctx + close for ctx in contexts],
                limit=policy.RESERVE - len(close),
                seed=tail_seed,
            )
            if use_reservation
            else native
        )
        for i, left, right in zip(indices, native, reserved, strict=True):
            seqs["native"][i].extend(left)
            seqs["reserved"][i].extend((close if use_reservation else []) + right)
    _write(output / "sequences.json", seqs)
    for arm, outputs in seqs.items():
        scored = []
        for i, ((p, r), output_ids) in enumerate(zip(data, outputs, strict=True)):
            if output_ids[: len(prefixes[i])] != prefixes[i] or len(output_ids) > policy.CAP:
                raise ValueError("Generated branch violated prefix or cap")
            row = policy.grade_completion(tokenizer, p, r, output_ids)
            row["prefix_state"] = states[i]
            scored.append(row)
        _write(output / f"{arm}.json", scored)
    _write(
        output / "report.json",
        {
            "protocol_sha256": args.protocol_sha256,
            "draw": args.draw,
            "runtime": runtime,
            "validation_nll_delta": delta,
            "files_sha256": {
                n: _digest(output / n)
                for n in ("prefixes.json", "sequences.json", "native.json", "reserved.json")
            },
        },
    )


def _statistics(rows):
    return {
        "exact_e2": sum(r["coefficients_exact"][2] for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
        "invalid_completed": sum(r["grade"] == "invalid" and not r["truncated"] for r in rows),
        "draws": len(rows),
    }


def reduce(root, protocol, pin):
    data = policy.rows(root, protocol)
    groups = [
        {
            "group_id": p["group_id"],
            "predicate": p["predicate"],
            "draws": {a: [] for a in policy.ARMS},
        }
        for p, _ in data
    ]
    for draw in range(len(SEEDS)):
        output = root / f"draw-{draw}"
        report = _read_pinned(output / "report.json", _digest(output / "report.json"))
        if report["protocol_sha256"] != pin or report["draw"] != draw:
            raise ValueError("Draw report differs from frozen protocol")
        for arm in policy.ARMS:
            name = f"{arm}.json"
            for group, row in zip(
                groups, _read_pinned(output / name, report["files_sha256"][name]), strict=True
            ):
                if (group["group_id"], group["predicate"]) != (row["group_id"], row["predicate"]):
                    raise ValueError("Scored draw differs from frozen data")
                group["draws"][arm].append(row)
    summary = {}
    by_stratum = {arm: {} for arm in policy.ARMS}
    for arm in policy.ARMS:
        for stratum in policy.ORDINARY:
            by_stratum[arm][stratum] = _statistics(
                [r for g in groups if g["predicate"] == stratum for r in g["draws"][arm]]
            )
        summary[arm] = _statistics([r for g in groups for r in g["draws"][arm]])
    pairs = Counter(
        (left["coefficients_exact"][2], right["coefficients_exact"][2])
        for g in groups
        for left, right in zip(g["draws"]["native"], g["draws"]["reserved"], strict=True)
    )
    per_group = [
        {
            "group_id": g["group_id"],
            "predicate": g["predicate"],
            **{a: _statistics(g["draws"][a]) for a in policy.ARMS},
        }
        for g in groups
    ]
    stratum_samples = []
    for stratum in policy.ORDINARY:
        deltas = [
            g["reserved"]["exact_e2"] - g["native"]["exact_e2"]
            for g in per_group
            if g["predicate"] == stratum
        ]
        stratum_samples.append(
            [sum(pair) for pair in itertools.product(deltas, repeat=len(deltas))]
        )
    bootstrap = sorted(
        sum(sums) / (policy.ITEMS * len(SEEDS)) for sums in itertools.product(*stratum_samples)
    )
    n = len(bootstrap)
    result = {
        "arms": summary,
        "strata": by_stratum,
        "groups": per_group,
        "paired_counts": {
            "both_exact": pairs[True, True],
            "reserved_only_exact": pairs[False, True],
            "native_only_exact": pairs[True, False],
            "neither_exact": pairs[False, False],
        },
        "exact_e2_difference": (summary["reserved"]["exact_e2"] - summary["native"]["exact_e2"])
        / (policy.ITEMS * len(SEEDS)),
        "descriptive_95_percent_stratified_group_bootstrap": [
            bootstrap[math.ceil(0.025 * n) - 1],
            bootstrap[math.ceil(0.975 * n) - 1],
        ],
    }
    _write(root / "aggregate.json", result)
    print(result["arms"])
    print(result["paired_counts"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "reduce"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--gpu")
    parser.add_argument("--draw", choices=range(len(SEEDS)), type=int)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.root, args.snapshot)
    else:
        protocol = _read_pinned(args.root / "protocol.json", args.protocol_sha256)
        if any(_digest(Path(n)) != sha for n, sha in protocol["source_sha256"].items()):
            raise ValueError("Frozen source changed")
        if args.stage == "run":
            if args.draw is None:
                parser.error("--draw is required for run")
            run(args, protocol)
        else:
            reduce(args.root, protocol, args.protocol_sha256)


if __name__ == "__main__":
    main()
