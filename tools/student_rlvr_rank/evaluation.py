"""Three frozen holdout arms with group-level paired inference after receipt verification."""

import random
from collections import Counter
from dataclasses import asdict

from tools.student_rl14b import state
from tools.student_rl14b.contracts import file_sha
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr_holdout import evaluation as reserve
from tools.student_rollout_screen import protocol as io
from tools.student_rollout_screen.runner import grade

from . import selection as s
from .training import keys


def pins(path, stage, adapter):
    return dict(
        stage=stage,
        grant_sha256=file_sha(path),
        protocol_sha256=file_sha(path.parent / "protocol.json"),
        adapter_sha256=adapter,
    )


def run_shard(out, common, gpu, groups, packets, settings, model, draw, memory):
    slots = keys(groups, gpu)
    p.require(
        len(slots) == s.HOLDOUT * s.HOLDOUT_DRAWS // 2
        and state.adapter_hash(model) == common["adapter_sha256"],
        "exact holdout shard",
    )
    model.eval()
    model.gradient_checkpointing_disable()
    hashes = {}
    for i, key in enumerate(slots):
        eid, _, seed, tail = key
        prompt = tuple(packets[eid]["prompt_ids"])
        item = reserve.generate(prompt, seed, tail, 4096, draw)
        reserve.checked(item, prompt, 4096, settings)
        path = out / f"draw-{i:03d}.json"
        p.save(path, dict(key=list(key), draw=asdict(item)))
        hashes[path.name] = file_sha(path)
        if (i + 1) % s.HOLDOUT_DRAWS == 0:
            memory(f"generated-{i + 1:03d}")
            print(f"{common['stage']} GPU {gpu} {i + 1}/{len(slots)}", flush=True)
    p.require(state.adapter_hash(model) == common["adapter_sha256"], "frozen holdout adapter")
    p.save(
        out / "complete.json",
        dict(**common, gpu_uuid=io.GPU_UUIDS[gpu], draws=hashes, optimizer_steps=0, backwards=0),
    )


def capture(folder, stage):
    out = folder / stage
    return dict(
        grant=file_sha(folder / f"{stage}.approved.json"),
        exit=file_sha(out / "launcher-exit.json"),
        completions={
            uuid: file_sha(out / f"gpu{i}/complete.json") for i, uuid in enumerate(io.GPU_UUIDS)
        },
    )


def verify(folder, common, evidence, groups, packets, settings):
    stage = common["stage"]
    out = folder / stage
    p.require(
        set(evidence) == {"grant", "exit", "completions"}
        and set(evidence["completions"]) == set(io.GPU_UUIDS),
        "exact evaluation receipt pins",
    )
    receipt = io.read(io.pin(out / "launcher-exit.json", evidence["exit"]))
    p.require(
        receipt == dict(**common, returncodes=dict.fromkeys(io.GPU_UUIDS, 0), hard_timeout=[]),
        "both holdout workers exited cleanly",
    )
    merged = {}
    for gpu, uuid in enumerate(io.GPU_UUIDS):
        shard = out / f"gpu{gpu}"
        result = io.read(io.pin(shard / "complete.json", evidence["completions"][uuid]))
        slots = keys(groups, gpu)
        names = [f"draw-{i:03d}.json" for i in range(len(slots))]
        p.require(
            result
            == dict(**common, gpu_uuid=uuid, draws=result["draws"], optimizer_steps=0, backwards=0)
            and set(result["draws"]) == set(names) == {f.name for f in shard.glob("draw-*.json")},
            "exact completed holdout inventory",
        )
        for key, name in zip(slots, names, strict=True):
            row = io.read(io.pin(shard / name, result["draws"][name]))
            p.require(
                set(row) == {"key", "draw"}
                and tuple(row["key"]) == key
                and set(row["draw"]) == {"prefix", "tail"},
                "exact holdout slot and seeds",
            )
            eid, i, *_ = key
            item = reserve.Draw(tuple(row["draw"]["prefix"]), tuple(row["draw"]["tail"]))
            p.require((eid, i) not in merged, "unique holdout slot")
            merged[eid, i] = reserve.checked(
                item, tuple(packets[eid]["prompt_ids"]), 4096, settings
            )
    p.require(len(merged) == s.HOLDOUT * s.HOLDOUT_DRAWS, "all holdout draws verified")
    return merged


def sign_flip(deltas):
    counts = Counter({0: 1})
    for d in deltas:
        next_counts = Counter()
        for k, n in counts.items():
            next_counts[k + d] += n
            next_counts[k - d] += n
        counts = next_counts
    observed = abs(sum(deltas))
    return sum(n for k, n in counts.items() if abs(k) >= observed) / (2 ** len(deltas))


def bootstrap(deltas, configuration):
    rnd = random.Random(configuration["bootstrap_seed"])
    n = len(deltas)
    draws = sorted(
        sum(rnd.choices(deltas, k=n)) / (n * s.HOLDOUT_DRAWS)
        for _ in range(configuration["bootstrap_draws"])
    )

    def quantile(q):
        index = q * (len(draws) - 1)
        i = int(index)
        return draws[i] + (index - i) * (draws[min(i + 1, len(draws) - 1)] - draws[i])

    tail = (1 - configuration["interval"]) / 2
    return [quantile(tail), quantile(1 - tail)]


def reduce(groups, scored, inference):
    keys_by_group = [[(g["example_id"], i) for i in range(s.HOLDOUT_DRAWS)] for g in groups]
    arms = {}
    for arm, rows in scored.items():
        arms[arm] = dict(
            **{
                k: sum(row[k] for row in rows.values())
                for k in ("correct", "parsed", "completed", "truncated", "forced_close", "length")
            },
            draws=len(rows),
        )
    pairs = {}
    for before, after in (
        ("eval-a56", "eval-r8"),
        ("eval-a56", "eval-r32"),
        ("eval-r8", "eval-r32"),
    ):
        table = [
            [scored[after][k]["correct"] - scored[before][k]["correct"] for k in group]
            for group in keys_by_group
        ]
        deltas = [sum(values) for values in table]
        pairs[f"{after.removeprefix('eval-')}_minus_{before.removeprefix('eval-')}"] = dict(
            group_deltas=deltas,
            net=sum(deltas),
            gains=sum(row.count(1) for row in table),
            losses=sum(row.count(-1) for row in table),
            exact_rate_difference=sum(deltas) / (len(deltas) * s.HOLDOUT_DRAWS),
            paired_group_ci=bootstrap(deltas, inference),
            sign_flip_p=sign_flip(deltas),
        )
    largest = 0.0
    for i, row in enumerate(sorted(pairs.values(), key=lambda row: row["sign_flip_p"])):
        largest = max(largest, min(1.0, (len(pairs) - i) * row["sign_flip_p"]))
        row["holm_p"] = largest
    return dict(
        status="complete_descriptive_rank_comparison",
        groups=len(groups),
        draws_per_problem=s.HOLDOUT_DRAWS,
        arms=arms,
        paired=pairs,
        inference=inference,
    )


def score(merged, groups, selected_refs, tokenizer, settings, inference):
    p.require(
        set(merged) == set(s.EVAL_G)
        and all(draws.keys() == merged[s.EVAL_G[0]].keys() for draws in merged.values()),
        "all three arms have identical matched slots",
    )
    group_map = {g["example_id"]: g for g in groups}
    refs = selected_refs()
    p.require(set(refs) == set(group_map), "exact selected holdout references")
    scored = {}
    for arm, rows in merged.items():
        scored[arm] = {
            (eid, i): dict(
                grade(refs[eid], group_map[eid], i, seq, arm, tokenizer, settings),
                forced_close=forced,
            )
            for (eid, i), (seq, forced) in rows.items()
        }
    return reduce(groups, scored, inference)
