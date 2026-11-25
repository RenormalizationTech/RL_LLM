"""Freeze the two-family headroom screen and independent SFT comparison splits."""

import argparse
import random
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from cmt_rl.dataset_keys import active_words, eligibility, inversions, leakage_group_id
from cmt_rl.dataset_pool import generate_candidate
from cmt_rl.dataset_protocol import Counts, FamilyCounts, PoolCaps, PoolConfig
from cmt_rl.normal_order_worked_solution import render_normal_order_training_example
from cmt_rl.sft_tokens import tokenize_example
from cmt_rl.sw_worked_solution import render_sw_training_example
from tools.audit_sft_physics_steps import audit_normal_order_steps, audit_sw_steps
from tools.eval_sft_p1_rank import _read_pinned, _write
from tools.sft_14b_smoke import REVISION, _digest, _snapshot
from tools.sft_p1_exposure import LEGACY, LEGACY_SHA

SEED = 9281362
STRATA = {"sw": ("sw_d3", "sw_d4"), "normal_order": ("normal_inv1", "normal_inv2")}
QUOTAS = {"screen": 4, "train": 16, "validation": 2, "test": 4}


def stratum(family, problem):
    if family == "sw":
        if eligibility(problem) == "sw_ordinary":
            return f"sw_d{problem.dimension}"
    else:
        level = max(map(inversions, active_words(problem)), default=0)
        if level in (1, 2):
            return f"normal_inv{level}"
    return None


def build(root, snapshot):
    tokenizer = AutoTokenizer.from_pretrained(_snapshot(snapshot), local_files_only=True)
    legacy = _read_pinned(LEGACY, LEGACY_SHA)
    seen = {
        row["leakage_group_id"]
        for row in legacy["assignments"] + legacy["exclusion_registry"]["groups"]
    }
    initial_count = len(seen)
    empty = Counts(train=0, ml_development=0, parameter_test=0, structural_test=0)
    config = PoolConfig(
        seed=SEED,
        salt="sft-two-family-screen-v1",
        pool_caps=PoolCaps(p1=0, sw=1000, normal_order=1000),
        counts=FamilyCounts(p1=empty, sw=empty, normal_order=empty),
        exclusion_registry_sha256=LEGACY_SHA,
    )
    root.mkdir(mode=0o700)
    files = {}
    sizes = {}

    def save(name, value):
        _write(root / name, value)
        files[name] = _digest(root / name)

    indices = dict.fromkeys(STRATA, 0)
    for split, quota in QUOTAS.items():
        records = []
        for family, strata in STRATA.items():
            counts = Counter()
            while min(counts[key] for key in strata) < quota:
                index = indices[family]
                if index >= getattr(config.pool_caps, family):
                    raise ValueError(f"Insufficient unique groups for {family}/{split}")
                indices[family] += 1
                candidate = generate_candidate((config, family, index))
                if candidate is None:
                    continue
                problem = candidate.problem
                label = stratum(family, problem)
                if label not in strata or counts[label] >= quota:
                    continue
                group = leakage_group_id(problem)
                if group in seen:
                    continue
                seen.add(group)
                if family == "sw":
                    example = render_sw_training_example(problem)
                    audit_sw_steps(problem, example.worked_answer)
                else:
                    example = render_normal_order_training_example(problem)
                    audit_normal_order_steps(problem, example.worked_answer)
                tokens = tokenize_example(
                    tokenizer,
                    prompt=example.prompt,
                    worked_answer=example.worked_answer,
                    max_tokens=4096,
                )
                row = dict(
                    family=family,
                    predicate=label,
                    group_id=group,
                    problem=problem.model_dump(mode="json"),
                    prompt=example.prompt,
                )
                target = dict(
                    item_id=problem.problem_id,
                    group_id=group,
                    input_ids=tokens.input_ids,
                    labels=tokens.labels,
                )
                records.append((row, target))
                counts[label] += 1
        random.Random(f"{SEED}-{split}").shuffle(records)
        sizes[split] = dict(Counter(row["predicate"] for row, _ in records))
        save(f"{split}.json", [row for row, _ in records])
        if split != "screen":
            partition = "train" if split == "train" else "validation"
            save(
                f"{split}-tokens.json",
                dict(
                    schema_version=1,
                    partition=partition,
                    tokenizer_revision=REVISION,
                    examples=[target for _, target in records],
                ),
            )
    _write(
        root / "protocol.json",
        dict(
            seed=SEED,
            legacy_sha256=LEGACY_SHA,
            legacy_excluded_groups=initial_count,
            strata_counts=sizes,
            files_sha256=files,
            revision=REVISION,
            screen_gate="Run one balanced mixed adapter if either family scores <=6/8 exact.",
            training="64 updates, rank 8, alpha 16, one pass, fixed final step, LR 1e-4",
            inference="reserved, 4096 total, close at 3840, one draw per group",
            primary="unassisted full-final exact counts by family on independent test",
            secondary="teacher-forced paired worked-answer NLL per independent test group",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    args = parser.parse_args()
    build(args.root, args.snapshot)
