"""Compare distinct and repeated P1 worked solutions at matched optimizer updates."""

import argparse
from collections import Counter, defaultdict, deque
from pathlib import Path

from cmt_rl.dataset_keys import eligibility, leakage_group_id
from cmt_rl.dataset_pool import generate_candidate
from cmt_rl.dataset_protocol import Counts, FamilyCounts, PoolCaps, PoolConfig
from cmt_rl.p1_worked_solution import render_p1_training_example
from cmt_rl.sft_tokens import IGNORE_LABEL, tokenize_example
from cmt_verifier.p1_contracts import P1Problem, validate_series
from cmt_verifier.p1_oracle import check_energy_series
from cmt_verifier.rational import parse_completion
from tools.build_sft_p1_rank import LEGACY_SHA, MAX_TOKENS, ORDINARY, audit_channels
from tools.eval_sft_p1_arithmetic import compare, evaluate_adapter
from tools.eval_sft_p1_rank import _read_pinned, _write
from tools.sft_14b_smoke import REVISION, _digest, _snapshot, _summary
from tools.sft_p1_exposure import (
    DATA,
    LEGACY,
    PRIOR_DATA_SHA,
    RANK_ALLOCATION,
    RANK_ALLOCATION_SHA,
    _check_device,
    _manifests,
)
from tools.sft_p1_rank import _check_pair, _read_manifest, _train

EXPOSURE = Path("artifacts/sft-p1-exposure-v1")
EXPOSURE_SHA = "70fb53508ff5eee9d17df213817e59a0c36caadc293cb371de334d24a438166d"
REPEATED_REPORT = "738d9666aecb727e687a880500cd2fe98f9307e6fe907683cee4bf630afd3b5c"
ARMS = ("repeated", "distinct")
PER_STRATUM = 16
TEST_COUNT = len(ORDINARY) * PER_STRATUM
UPDATES = 192
SEED = 59039263
SALT = "p1-sft-diversity-v1"
SOURCES = (
    "tools/sft_p1_diversity.py",
    "tools/sft_p1_exposure.py",
    "tools/sft_p1_rank.py",
    "tools/sft_14b_smoke.py",
    "tools/eval_sft_p1_arithmetic.py",
    "tools/eval_sft_p1_rank.py",
    "tools/build_sft_p1_rank.py",
    "tools/check_sft_p1_arithmetic.py",
    "src/cmt_rl/dataset_pool.py",
    "src/cmt_rl/dataset_keys.py",
    "src/cmt_rl/p1_worked_solution.py",
    "src/cmt_rl/sft_tokens.py",
)


def _old():
    prior = _read_pinned(DATA / "COMPLETE.json", PRIOR_DATA_SHA)["files_sha256"]
    allocation = _read_pinned(DATA / "allocation.json", prior["allocation.json"])
    baseline = _read_pinned(DATA / "control-train-tokens.json", prior["control-train-tokens.json"])
    return allocation, baseline


def _fresh(allocation, exposure):
    legacy = _read_pinned(LEGACY, LEGACY_SHA)
    rank = _read_pinned(RANK_ALLOCATION, RANK_ALLOCATION_SHA)
    seen = {
        row["leakage_group_id"]
        for row in legacy["assignments"] + legacy["exclusion_registry"]["groups"]
    }
    seen.update(
        row["group_id"]
        for history in (rank, allocation)
        for rows in history["splits"].values()
        for row in rows
    )
    seen.update(
        row["group_id"]
        for row in _read_pinned(
            EXPOSURE / "test-prompts.json", exposure["files_sha256"]["test-prompts.json"]
        )
    )
    empty = Counts(train=0, ml_development=0, parameter_test=0, structural_test=0)
    config = PoolConfig(
        seed=SEED,
        salt=SALT,
        pool_caps=PoolCaps(p1=1000, sw=0, normal_order=0),
        counts=FamilyCounts(p1=empty, sw=empty, normal_order=empty),
        exclusion_registry_sha256=LEGACY_SHA,
    )
    found = defaultdict(deque)
    for index in range(config.pool_caps.p1):
        row = generate_candidate((config, "p1", index))
        if row is None or not isinstance(row.problem, P1Problem):
            continue
        predicate = eligibility(row.problem)
        if predicate not in ORDINARY or len(found[predicate]) == 3 * PER_STRATUM:
            continue
        group = leakage_group_id(row.problem)
        if group in seen:
            continue
        seen.add(group)
        found[predicate].append((group, row.problem))
        if sum(map(len, found.values())) == 3 * TEST_COUNT:
            return found
    raise ValueError("Fresh P1 diversity quota shortfall")


def _render(tokenizer, row):
    group, problem = row
    example = render_p1_training_example(problem)
    final = validate_series(parse_completion(example.worked_answer.encode(), False))
    if not check_energy_series(problem, final).accepted:
        raise ValueError("P1 diversity reference failed independent certification")
    audit_channels(problem, example.worked_answer, final[2].as_fraction())
    tokens = tokenize_example(
        tokenizer, prompt=example.prompt, worked_answer=example.worked_answer, max_tokens=MAX_TOKENS
    )
    identity = {"item_id": problem.problem_id, "group_id": group}
    return identity, example.prompt, tokens, final


def freeze(root, snapshot):
    from transformers import AutoTokenizer

    exposure = _read_pinned(EXPOSURE / "protocol.json", EXPOSURE_SHA)
    _read_pinned(EXPOSURE / "training/report.json", REPEATED_REPORT)
    allocation, baseline = _old()
    predicates = {row["item_id"]: row["predicate"] for row in allocation["splits"]["train"]}
    order = [predicates[row["item_id"]] for row in baseline["examples"]]
    if Counter(order) != Counter(dict.fromkeys(ORDINARY, PER_STRATUM)):
        raise ValueError("Unexpected original P1 stratum allocation")
    fresh = _fresh(allocation, exposure)
    if snapshot.name != REVISION:
        raise ValueError("Wrong Qwen revision")
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    examples = list(baseline["examples"])
    for predicate in order * 2:
        identity, _, tokens, _ = _render(tokenizer, fresh[predicate].popleft())
        examples.append(dict(**identity, input_ids=tokens.input_ids, labels=tokens.labels))
    prompts, references = [], []
    for predicate in order:
        identity, prompt, tokens, final = _render(tokenizer, fresh[predicate].popleft())
        boundary = next(i for i, label in enumerate(tokens.labels) if label != IGNORE_LABEL)
        prompts.append(
            dict(
                **identity,
                predicate=predicate,
                prompt=prompt,
                prompt_ids=tokens.input_ids[:boundary],
            )
        )
        references.append(
            dict(
                **identity,
                predicate=predicate,
                coefficients=[value.model_dump() for value in final],
            )
        )
    all_groups = {row["group_id"] for row in examples + prompts}
    if len(all_groups) != UPDATES + TEST_COUNT:
        raise ValueError("Unexpected overlap among distinct training and new test groups")
    root.mkdir(mode=0o700)
    _write(root / "train-tokens.json", {**baseline, "examples": examples})
    _write(root / "test-prompts.json", prompts)
    _write(root / "test-references.json", references)
    files = {
        name: _digest(root / name)
        for name in ("train-tokens.json", "test-prompts.json", "test-references.json")
    }
    train = _read_manifest(
        root / "train-tokens.json", files["train-tokens.json"], partition="train"
    )
    repeated, validation, _ = _manifests()
    _check_pair(train, validation)
    if train.rows[: len(repeated.rows)] != repeated.rows:
        raise ValueError("The first 64 distinct-arm updates must exactly match the repeated arm")
    _write(
        root / "protocol.json",
        {
            "exposure_protocol_sha256": EXPOSURE_SHA,
            "repeated_report_sha256": REPEATED_REPORT,
            "training": exposure["training"]
            | {
                "order": "same first 64 examples, then fresh groups in the same stratum order",
                "updates_per_arm": UPDATES,
            },
            "generation": exposure["generation"],
            "primary": exposure["primary"],
            "test_groups": TEST_COUNT,
            "test_per_ordinary_stratum": PER_STRATUM,
            "validation_sha256": validation.sha256,
            "generation_seed": SEED,
            "generation_salt": SALT,
            "supervised_token_exposures": {
                "repeated": 3 * _summary(repeated.rows)["supervised_tokens"],
                "distinct": _summary(train.rows)["supervised_tokens"],
            },
            "files_sha256": files,
            "source_sha256": {name: _digest(Path(name)) for name in SOURCES},
        },
    )
    print(f"Frozen {UPDATES} distinct training and {TEST_COUNT} fresh test groups")
    print(_digest(root / "protocol.json"))


def _test(root, protocol):
    prompts, references = (
        _read_pinned(root / name, protocol["files_sha256"][name])
        for name in ("test-prompts.json", "test-references.json")
    )
    pairs = list(zip(prompts, references, strict=True))
    if (
        len(pairs) != TEST_COUNT
        or len({p["item_id"] for p, _ in pairs}) != TEST_COUNT
        or len({p["group_id"] for p, _ in pairs}) != TEST_COUNT
        or any(any(p[k] != r[k] for k in ("item_id", "group_id", "predicate")) for p, r in pairs)
    ):
        raise ValueError("Frozen test identities differ")
    return pairs


def _verify_adapter(path, report, train, validation, passes):
    if (
        len(train.rows) * passes != UPDATES
        or report["passes"] != passes
        or report["updates"] != UPDATES
        or report["model_revision"] != REVISION
        or report["lora"]["r"] != 8
        or report["selection"] != "fixed_final_step"
        or report["train"]["sha256"] != train.sha256
        or report["validation"]["sha256"] != validation.sha256
        or any(_digest(path / name) != pin for name, pin in report["adapter_files"].items())
    ):
        raise ValueError(f"Diversity adapter differs from its frozen recipe: {path}")


def execute(args):
    root = args.root
    protocol = _read_pinned(root / "protocol.json", args.protocol_sha256)
    if any(_digest(Path(name)) != pin for name, pin in protocol["source_sha256"].items()):
        raise ValueError("Frozen P1 diversity source changed")
    repeated, validation, validation_path = _manifests()
    if validation.sha256 != protocol["validation_sha256"]:
        raise ValueError("Validation data differs from frozen protocol")
    train = _read_manifest(
        root / "train-tokens.json", protocol["files_sha256"]["train-tokens.json"], partition="train"
    )
    if train.rows[: len(repeated.rows)] != repeated.rows:
        raise ValueError("First training block differs between arms")
    _check_pair(train, validation)
    old_path = EXPOSURE / "training/adapter"
    old_report = _read_pinned(old_path.parent / "report.json", REPEATED_REPORT)
    _verify_adapter(old_path, old_report, repeated, validation, 3)
    new_path = root / "training/adapter"
    report_file = new_path.parent / "report.json"
    selection_file = root / "selection.json"
    if args.stage == "train":
        _check_device(args.gpu)
        _train(_snapshot(args.snapshot), new_path.parent, train, validation, rank=8)
        _write(
            selection_file,
            {
                "protocol_sha256": args.protocol_sha256,
                "distinct_report_sha256": _digest(report_file),
                "repeated_report_sha256": REPEATED_REPORT,
            },
        )
        return
    selection_sha256 = _digest(selection_file)
    selection = _read_pinned(selection_file, selection_sha256)
    if selection["protocol_sha256"] != args.protocol_sha256 or (
        selection["repeated_report_sha256"] != REPEATED_REPORT
    ):
        raise ValueError("Diversity checkpoint selection differs from protocol")
    new_report = _read_pinned(report_file, selection["distinct_report_sha256"])
    _verify_adapter(new_path, new_report, train, validation, 1)
    for name in (
        "base_sha256",
        "runtime",
        "seed",
        "batch_size",
        "optimizer",
        "learning_rate",
        "weight_decay",
        "gradient_checkpointing",
        "training_objective",
        "lora",
    ):
        if old_report[name] != new_report[name]:
            raise ValueError(f"Mismatch between diversity arms: {name}")
    if args.stage in ARMS:
        _check_device(args.gpu)
        records = {"repeated": (old_path, old_report), "distinct": (new_path, new_report)}
        path, report = records[args.stage]
        args.output = root / args.stage
        args.style = "control"
        args.dataset_sha256 = args.protocol_sha256
        args.selection_sha256 = selection_sha256
        evaluate_adapter(
            args,
            path,
            report,
            validation_path,
            validation.sha256,
            lambda: _test(root, protocol),
            label=args.stage,
        )
        return
    expected = [(p["item_id"], p["group_id"]) for p, _ in _test(root, protocol)]
    rows = []
    for arm in ARMS:
        path = root / arm / "rows.json"
        evaluated = _read_pinned(path, _digest(path))
        if [(r["item_id"], r["group_id"]) for r in evaluated] != expected:
            raise ValueError(f"Result differs from frozen test order: {path}")
        rows.append(evaluated)
    result = compare(*rows, items=TEST_COUNT)
    result["repeated_correct"] = result.pop("control_correct")
    result["distinct_correct"] = result.pop("arithmetic_correct")
    _write(root / "paired.json", result)
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train", *ARMS, "compare"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--gpu")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.root, args.snapshot)
    else:
        execute(args)


if __name__ == "__main__":
    main()
