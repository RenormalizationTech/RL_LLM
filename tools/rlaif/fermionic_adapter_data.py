"""Freeze the physics campaign splits and release complete AI-key audits for training."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tools.rlaif import fermionic_overnight_teacher as teacher
from tools.rlaif.answer_key_campaign import REPO, PublicTask, digest_file, read, write
from tools.rlaif.fermionic_iterative_teacher import MIN_KEYS, PROBLEMS
from tools.rlaif.fermionic_student_smoke import admitted
from tools.rlaif.fermionic_tasks import (
    PER_TIER,
    PRELIMINARY_SUBMITTED,
    TIERS,
    FermionicCase,
    Word,
    confirmation_cases,
    generate_cases,
    input_pair_identity,
    render_problem,
    seen_physics_cases,
)
from tools.student_rl14b.contracts import digest

VERSION = "fermionic-adapter-24-v1"
SMOKE = REPO / "artifacts/rlaif-fermionic-overnight-backstop-v1"
SMOKE_AUDIT = REPO / "results/reviews/rlaif_fermionic_overnight_backstop_v1.json"
PRIOR_SEEDS = (
    197763001,
    892533501,
    553902921,
    166150731,
    782912407,
    655819074,
    881663209,
    996321080,
    653129741,
)
TRAIN_SEEDS = (761559027, 649128219)
RESERVE_SEED = 381862811
HOLDOUT_SEED = 719403953
HOLDOUT_COUNT = 48
SEEDS = {
    "training_order_seed": 811623009,
    "training_generation_seed": 818474102,
    "holdout_generation_seed": 877601492,
    "statistics_seed": 299543827,
}
SETTINGS = {
    "max_updates": 24,
    "training_epochs": 2,
    "groups_per_update": 4,
    "rollouts_per_group": 4,
    "minimum_parseable_per_update": 12,
    "minimum_correctness_mixed_per_update": 1,
    "max_post_update_kl": 0.1,
    "lora_rank": 8,
    "lora_alpha": 16,
    "holdout_count": HOLDOUT_COUNT,
    "holdout_draws": 8,
}
CONTINGENCY = {
    "required_passing_new_cohorts": 2,
    "reserve_seed": RESERVE_SEED,
    "reserve_condition": (
        "Use the reserve once, only when one of the two primary cohorts passes and "
        "the other misses coverage with complete evidence, zero wrong keys, "
        "and zero wrong-sign probe accepts. Exclude every key from the failed cohort."
    ),
    "integrity_failure": "Stop on a wrong key, wrong probe accept, or incomplete evidence.",
}


def old_cases() -> tuple[tuple[FermionicCase, ...], tuple[FermionicCase, ...]]:
    initial = generate_cases(TIERS, PER_TIER, 995722801)
    preliminary, _ = confirmation_cases(initial)
    prior = tuple(seen_physics_cases())
    for seed in PRIOR_SEEDS:
        smoke = tuple(
            generate_cases(
                (4,),
                PROBLEMS,
                seed,
                prior=prior,
                structural=True,
                zero_positions=frozenset(),
            )
        )
        prior += smoke
    original, _ = teacher.load_public(SMOKE)
    if [render_problem(c.terms, c.target, stop_after_final=True) for c in smoke] != [
        task.prompt for task in original
    ]:
        raise ValueError("The training history does not reconstruct the smoke cohort")
    return prior + tuple(preliminary[PRELIMINARY_SUBMITTED:]), smoke


def input_pairs(cases: tuple[FermionicCase, ...]) -> frozenset[tuple[Word, ...]]:
    return frozenset(input_pair_identity(tuple(case.terms)) for case in cases)


def split() -> tuple[
    tuple[FermionicCase, ...],
    tuple[FermionicCase, ...],
    list[tuple[tuple[FermionicCase, ...], list[FermionicCase]]],
]:
    prior, smoke = old_cases()
    holdout = tuple(
        generate_cases(
            (4,),
            HOLDOUT_COUNT,
            HOLDOUT_SEED,
            prior=prior,
            structural=True,
            zero_positions=frozenset(),
            reserved_input_pairs=input_pairs(smoke),
            unique_input_pairs=True,
        )
    )
    held_pairs = input_pairs(holdout)
    if len(held_pairs) != HOLDOUT_COUNT or held_pairs & input_pairs(smoke):
        raise ValueError("The holdout input pairs overlap earlier training")
    occupied = prior + holdout
    cohorts = []
    for seed in TRAIN_SEEDS:
        new = generate_cases(
            (4,),
            PROBLEMS,
            seed,
            prior=occupied,
            structural=True,
            zero_positions=frozenset(),
            reserved_input_pairs=held_pairs,
        )
        if held_pairs & input_pairs(tuple(new)):
            raise ValueError("A training candidate is structurally related to the holdout")
        cohorts.append((occupied, new))
        occupied += tuple(new)
    return prior, holdout, cohorts


def prepare(root: Path) -> None:
    admitted(SMOKE, SMOKE_AUDIT)
    prior, holdout, cohorts = split()
    root.mkdir(mode=0o700)
    write(root / "sampling.json", SEEDS)
    write(root / "coverage-contingency.json", CONTINGENCY)
    held = root / "holdout"
    held.mkdir(mode=0o700)
    tasks = []
    refs = {}
    for case in holdout:
        prompt = render_problem(case.terms, case.target, stop_after_final=True)
        task = PublicTask(digest([VERSION, "holdout", prompt])[:20], prompt)
        tasks.append(asdict(task))
        refs[task.case_id] = str(case.answer)
    write(held / "public.json", tasks)
    write(held / "reference.json", refs)

    shards = {}
    for i, (excluded, new) in enumerate(cohorts, 1):
        name = f"teacher-{i:02d}"
        teacher.freeze_cohort(root / name, teacher.STACKED_CHECK, new, prior=excluded)
        shards[name] = digest_file(root / name / "protocol.json")
    write(
        root / "plan.json",
        {
            "version": VERSION,
            **SETTINGS,
            "holdout_public_sha256": digest_file(held / "public.json"),
            "holdout_reference_sha256": digest_file(held / "reference.json"),
            "existing_teacher_audit_sha256": digest_file(SMOKE_AUDIT),
            "new_teacher_protocols": shards,
            "teacher_rule": teacher.STACKED_CHECK,
            "teacher_release": "Both entire new cohorts must pass the existing exact audit.",
            "prior_weighted_cases_excluded": len(prior),
            "holdout_disjointness": (
                "Distinct weighted normal forms modulo scale and mode relabeling from all prior "
                "and new training candidates. Distinct unweighted word pairs modulo mode "
                "relabeling, summand order and Hermitian conjugation from all campaign training."
            ),
            "mixed_batch_rule": (
                "One or more groups contain both an exact and a parseable wrong completion. "
                "At least 12 of 16 completions in the batch must parse."
            ),
            "primary_endpoint": "Paired mean per-problem held-out exact accuracy change.",
            "secondary_endpoints": ["parseability", "exact accuracy among parsed completions"],
        },
    )
    print(f"Froze {len(tasks)} holdout problems and {len(cohorts)} teacher cohorts", flush=True)


def write_or_confirm(path: Path, value: Any) -> None:
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen output differs from planned content at {path}")
    else:
        write(path, value)


def frozen_plan(root: Path) -> dict[str, Any]:
    plan: dict[str, Any] = read(root / "plan.json")
    sampling = root / "sampling.json"
    held = root / "holdout"
    if (
        plan["version"] != VERSION
        or any(plan[name] != value for name, value in SETTINGS.items())
        or read(sampling) != SEEDS
        or read(root / "coverage-contingency.json") != CONTINGENCY
        or plan["holdout_public_sha256"] != digest_file(held / "public.json")
        or plan["holdout_reference_sha256"] != digest_file(held / "reference.json")
        or plan["existing_teacher_audit_sha256"] != digest_file(SMOKE_AUDIT)
        or set(plan["new_teacher_protocols"]) != {"teacher-01", "teacher-02"}
    ):
        raise ValueError("The frozen campaign inputs changed")
    return plan


def coverage_status(shard: Path) -> str:
    audit = read(shard / "audit.json")
    checks = audit["checks"]
    if (
        audit["version"] != teacher.VERSION
        or audit["protocol_sha256"] != digest_file(shard / "protocol.json")
        or not checks["complete_receipts"]
        or not checks["zero_wrong_keys"]
        or not checks["zero_wrong_probe_accepts"]
        or audit["wrong"] != 0
        or audit["probe_outcomes"].get("accept", 0) != 0
    ):
        raise ValueError(f"Teacher integrity failure for {shard.name}")
    if audit["passed"]:
        return "passed"
    if checks["minimum_correct_keys"] and checks["minimum_explicit_probe_rejections"]:
        raise ValueError(f"Inconsistent teacher admission outcome for {shard.name}")
    return "coverage_shortfall"


def primary_status(root: Path, plan: dict[str, Any]) -> dict[str, str]:
    status = {}
    for name, bound in plan["new_teacher_protocols"].items():
        shard = root / name
        if digest_file(shard / "protocol.json") != bound:
            raise ValueError("A teacher cohort changed")
        status[name] = coverage_status(shard)
    return status


def prepare_reserve(root: Path) -> None:
    plan = frozen_plan(root)
    status = primary_status(root, plan)
    if list(status.values()).count("passed") != 1:
        raise ValueError("The frozen coverage contingency does not allow a reserve cohort")
    prior, holdout, cohorts = split()
    occupied = prior + holdout + tuple(case for _, cohort in cohorts for case in cohort)
    reserve = generate_cases(
        (4,),
        PROBLEMS,
        RESERVE_SEED,
        prior=occupied,
        structural=True,
        zero_positions=frozenset(),
        reserved_input_pairs=input_pairs(holdout),
    )
    if input_pairs(holdout) & input_pairs(tuple(reserve)):
        raise ValueError("A reserve candidate is structurally related to the holdout")
    shard = root / "teacher-reserve"
    teacher.freeze_cohort(shard, teacher.STACKED_CHECK, reserve, prior=occupied)
    write(
        root / "reserve.json",
        {
            "protocol_sha256": digest_file(shard / "protocol.json"),
            "primary_audits": {name: digest_file(root / name / "audit.json") for name in status},
        },
    )


def release(root: Path) -> None:
    plan = frozen_plan(root)
    status = primary_status(root, plan)
    collections = [(SMOKE, SMOKE_AUDIT)] + [
        (root / name, root / name / "audit.json")
        for name, state in status.items()
        if state == "passed"
    ]
    if len(collections) == 2:
        shard = root / "teacher-reserve"
        recorded = read(root / "reserve.json")
        if (
            recorded["protocol_sha256"] != digest_file(shard / "protocol.json")
            or recorded["primary_audits"]
            != {name: digest_file(root / name / "audit.json") for name in status}
            or coverage_status(shard) != "passed"
        ):
            raise ValueError("The frozen reserve failed qualifying for keys")
        collections.append((shard, shard / "audit.json"))
    if len(collections) != 3:
        raise ValueError("The campaign requires two whole passing new teacher cohorts")
    prompts = []
    keys: dict[str, Any] = {}
    audits = {}
    for shard, audit in collections:
        public, released = admitted(shard, audit)
        audit_sha = digest_file(audit)
        if set(released) & set(keys):
            raise ValueError("Campaign teacher keys are duplicated")
        for case_id, key in sorted(released.items()):
            prompts.append(asdict(public[case_id]))
            keys[case_id] = {**key, "teacher_audit_sha256": audit_sha}
        audits[shard.name] = {"sha256": audit_sha, "keys": len(released)}
    if len(keys) < 27 + 2 * MIN_KEYS:
        raise ValueError("Released teacher pool is below the frozen key count")
    training = root / "training"
    training.mkdir(mode=0o700, exist_ok=True)
    write_or_confirm(training / "public.json", prompts)
    write_or_confirm(training / "keys.json", keys)
    write_or_confirm(
        root / "protocol.json",
        {
            **plan,
            **SEEDS,
            "plan_sha256": digest_file(root / "plan.json"),
            "sampling_sha256": digest_file(root / "sampling.json"),
            "coverage_contingency_sha256": digest_file(root / "coverage-contingency.json"),
            "training_public_sha256": digest_file(training / "public.json"),
            "training_keys_sha256": digest_file(training / "keys.json"),
            "training_key_count": len(keys),
            "teacher_audits": audits,
        },
    )
    print(f"Released {len(keys)} AI-generated training keys", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "reserve", "release"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    elif args.action == "reserve":
        prepare_reserve(args.root)
    else:
        release(args.root)


if __name__ == "__main__":
    main()
