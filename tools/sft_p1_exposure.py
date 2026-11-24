"""Freeze, train, and evaluate a one-versus-three-pass unassisted P1 SFT study."""

import argparse
import json
import subprocess
from collections import defaultdict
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
from tools.eval_sft_p1_arithmetic import BATCH_SIZE, MAX_NEW_TOKENS, compare, evaluate_adapter
from tools.eval_sft_p1_rank import _read_pinned, _write
from tools.sft_14b_smoke import LR, REVISION, SEED, TARGETS, _digest, _snapshot
from tools.sft_p1_rank import _check_pair, _read_manifest, _train

DATA = Path("artifacts/sft-p1-arithmetic-data-v1")
PRIOR_DATA_SHA = "d4b66b744f5285fa2ae4c7ddcca5a2f15cb7c5d8af01ca44331a6cb063e31341"
RANK_ALLOCATION = Path("artifacts/sft-p1-rank-data-v1/allocation.json")
RANK_ALLOCATION_SHA = "58ff4f40a8987c60d838bca0660f818b41544912ea81e04803fca55767663114"
LEGACY = Path("artifacts/t6b/production-v1/content_manifest.json")
ONE_PASS = Path("artifacts/sft-p1-arithmetic-control-train-v1")
ONE_PASS_REPORT = "0b5fe6ca865792375b63548bf0bc5a015aafd946c8ca3d50d7d618c3b99b3b87"
ARM_PASSES = {"one_pass": 1, "three_passes": 3}
TEST_PER_STRATUM = 12
TRAIN_ITEMS = 64
TEST_ITEMS = len(ORDINARY) * TEST_PER_STRATUM
CORPUS_SEED = 22945135
SALT = "p1-sft-exposure-v1"
SOURCES = (
    "tools/sft_p1_exposure.py",
    "tools/sft_p1_rank.py",
    "tools/eval_sft_p1_arithmetic.py",
    "tools/sft_14b_smoke.py",
    "tools/build_sft_p1_rank.py",
    "tools/check_sft_p1_arithmetic.py",
    "tools/eval_sft_p1_rank.py",
    "src/cmt_rl/dataset_keys.py",
    "src/cmt_rl/dataset_pool.py",
    "src/cmt_rl/p1_worked_solution.py",
    "src/cmt_rl/sft_tokens.py",
)


def _manifests():
    prior = _read_pinned(DATA / "COMPLETE.json", PRIOR_DATA_SHA)["files_sha256"]
    train_file = DATA / "control-train-tokens.json"
    validation_file = DATA / "control-validation-tokens.json"
    train = _read_manifest(train_file, prior[train_file.name], partition="train")
    validation = _read_manifest(
        validation_file, prior[validation_file.name], partition="validation"
    )
    _check_pair(train, validation)
    if len(train.rows) != TRAIN_ITEMS or len(validation.rows) != 12:
        raise ValueError("Unexpected P1 exposure input counts")
    return train, validation, validation_file


def _fresh_problems():
    legacy = _read_pinned(LEGACY, LEGACY_SHA)
    prior = _read_pinned(DATA / "COMPLETE.json", PRIOR_DATA_SHA)["files_sha256"]
    allocations = (
        _read_pinned(RANK_ALLOCATION, RANK_ALLOCATION_SHA),
        _read_pinned(DATA / "allocation.json", prior["allocation.json"]),
    )
    seen = {
        r["leakage_group_id"]
        for r in legacy["assignments"] + legacy["exclusion_registry"]["groups"]
    }
    seen.update(
        row["group_id"]
        for allocation in allocations
        for rows in allocation["splits"].values()
        for row in rows
    )
    empty = Counts(train=0, ml_development=0, parameter_test=0, structural_test=0)
    config = PoolConfig(
        seed=CORPUS_SEED,
        salt=SALT,
        pool_caps=PoolCaps(p1=1000, sw=0, normal_order=0),
        counts=FamilyCounts(p1=empty, sw=empty, normal_order=empty),
        exclusion_registry_sha256=LEGACY_SHA,
    )
    found = defaultdict(int)
    for index in range(config.pool_caps.p1):
        row = generate_candidate((config, "p1", index))
        if row is None or not isinstance(row.problem, P1Problem):
            continue
        predicate = eligibility(row.problem)
        if predicate not in ORDINARY or found[predicate] == TEST_PER_STRATUM:
            continue
        group = leakage_group_id(row.problem)
        if group in seen:
            continue
        seen.add(group)
        found[predicate] += 1
        yield group, predicate, row.problem
        if sum(found.values()) == TEST_ITEMS:
            return
    raise ValueError("Fresh P1 exposure test quota shortfall")


def freeze(root, snapshot):
    from transformers import AutoTokenizer

    train, validation, _ = _manifests()
    _read_pinned(ONE_PASS / "report.json", ONE_PASS_REPORT)
    if snapshot.name != REVISION:
        raise ValueError("Wrong Qwen revision")
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, trust_remote_code=False, local_files_only=True
    )
    prompts, references = [], []
    for group, predicate, problem in _fresh_problems():
        example = render_p1_training_example(problem)
        expected = validate_series(parse_completion(example.worked_answer.encode(), False))
        if not check_energy_series(problem, expected).accepted:
            raise ValueError("Fresh P1 reference failed independent physics certification")
        audit_channels(problem, example.worked_answer, expected[2].as_fraction())
        tokens = tokenize_example(
            tokenizer,
            prompt=example.prompt,
            worked_answer=example.worked_answer,
            max_tokens=MAX_TOKENS,
        )
        boundary = next(i for i, label in enumerate(tokens.labels) if label != IGNORE_LABEL)
        identity = dict(item_id=problem.problem_id, group_id=group, predicate=predicate)
        prompts.append(
            dict(**identity, prompt=example.prompt, prompt_ids=tokens.input_ids[:boundary])
        )
        references.append(dict(**identity, coefficients=[value.model_dump() for value in expected]))
    root.mkdir(mode=0o700)
    _write(root / "test-prompts.json", prompts)
    _write(root / "test-references.json", references)
    _write(
        root / "protocol.json",
        {
            "model": "Qwen/Qwen3-14B",
            "revision": REVISION,
            "train_sha256": train.sha256,
            "validation_sha256": validation.sha256,
            "train_groups": len(train.rows),
            "validation_groups": len(validation.rows),
            "prior_dataset_sha256": PRIOR_DATA_SHA,
            "legacy_sha256": LEGACY_SHA,
            "rank_allocation_sha256": RANK_ALLOCATION_SHA,
            "one_pass_report_sha256": ONE_PASS_REPORT,
            "arms": ARM_PASSES,
            "test_groups": TEST_ITEMS,
            "test_per_ordinary_stratum": TEST_PER_STRATUM,
            "corpus_seed": CORPUS_SEED,
            "corpus_salt": SALT,
            "training": {
                "rank": 8,
                "alpha": 16,
                "targets": TARGETS,
                "seed": SEED,
                "learning_rate": LR,
                "batch_size": 1,
                "weight_decay": 0,
                "optimizer": "AdamW",
                "order": "repeat unchanged manifest order; continuous optimizer state",
                "selection": "fixed_final_step",
            },
            "generation": {
                "greedy": True,
                "thinking": False,
                "batch_size": BATCH_SIZE,
                "max_new_tokens": MAX_NEW_TOKENS,
            },
            "primary": "paired exact E2 from the model final; invalid and truncated count as wrong",
            "files_sha256": {
                name: _digest(root / name) for name in ("test-prompts.json", "test-references.json")
            },
            "source_sha256": {name: _digest(Path(name)) for name in SOURCES},
        },
    )
    print(f"Frozen {TEST_ITEMS} fresh P1 test groups")
    print(_digest(root / "protocol.json"))


def _test(root, protocol):
    rows = list(
        zip(
            *(
                _read_pinned(root / name, protocol["files_sha256"][name])
                for name in ("test-prompts.json", "test-references.json")
            ),
            strict=True,
        )
    )
    keys = ("item_id", "group_id", "predicate")
    if (
        len(rows) != TEST_ITEMS
        or len({p["item_id"] for p, _ in rows}) != TEST_ITEMS
        or len({p["group_id"] for p, _ in rows}) != TEST_ITEMS
        or any(any(p[key] != r[key] for key in keys) for p, r in rows)
    ):
        raise ValueError("Frozen test identity mismatch")
    return rows


def _check_device(gpu):
    memory = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    apps = subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    if not memory.isdigit() or int(memory) < 44000 or apps:
        raise RuntimeError(f"Project GPU unavailable with {memory} MiB free and active PIDs {apps}")


def _validate_arms(protocol, records):
    recipe = protocol["training"]
    base_digests = set()
    for label, (report, adapter) in records.items():
        passes = ARM_PASSES[label]
        if (
            report["model_revision"] != REVISION
            or report["passes"] != passes
            or report["updates"] != TRAIN_ITEMS * passes
            or report["train"]["sha256"] != protocol["train_sha256"]
            or report["validation"]["sha256"] != protocol["validation_sha256"]
            or report["lora"]["r"] != recipe["rank"]
            or report["lora"]["lora_alpha"] != recipe["alpha"]
            or report["lora"]["target_modules"] != recipe["targets"]
            or any(
                report[key] != recipe[key]
                for key in (
                    "batch_size",
                    "seed",
                    "learning_rate",
                    "weight_decay",
                    "optimizer",
                    "selection",
                )
            )
        ):
            raise ValueError(f"Adapter training report differs from protocol: {label}")
        if any(_digest(adapter / name) != pin for name, pin in report["adapter_files"].items()):
            raise ValueError(f"Adapter files failed verification: {label}")
        base_digests.add(report["base_sha256"])
    if len(base_digests) != 1:
        raise ValueError("Exposure arms were not trained from the same base")


def execute(args):
    root = args.root
    protocol = _read_pinned(root / "protocol.json", args.protocol_sha256)
    if any(_digest(Path(name)) != pin for name, pin in protocol["source_sha256"].items()):
        raise ValueError("Frozen study sources changed")
    train, validation, validation_file = _manifests()
    one = _read_pinned(ONE_PASS / "report.json", ONE_PASS_REPORT)
    if args.stage == "train":
        _validate_arms(protocol, {"one_pass": (one, ONE_PASS / "adapter")})
        _check_device(args.gpu)
        result = _train(
            _snapshot(args.snapshot), root / "training", train, validation, rank=8, passes=3
        )
        _validate_arms(
            protocol,
            {
                "one_pass": (one, ONE_PASS / "adapter"),
                "three_passes": (result, root / "training" / "adapter"),
            },
        )
        _write(
            root / "selection.json",
            {
                "protocol_sha256": args.protocol_sha256,
                "arms": {
                    "one_pass": ONE_PASS_REPORT,
                    "three_passes": _digest(root / "training" / "report.json"),
                },
            },
        )
        return
    selection_file = root / "selection.json"
    args.selection_sha256 = _digest(selection_file)
    selection = _read_pinned(selection_file, args.selection_sha256)
    if (
        selection["protocol_sha256"] != args.protocol_sha256
        or selection["arms"]["one_pass"] != ONE_PASS_REPORT
    ):
        raise ValueError("Frozen selection differs from exposure protocol")
    three = _read_pinned(root / "training" / "report.json", selection["arms"]["three_passes"])
    records = {
        "one_pass": (one, ONE_PASS / "adapter"),
        "three_passes": (three, root / "training" / "adapter"),
    }
    _validate_arms(protocol, records)
    if args.stage in ARM_PASSES:
        _check_device(args.gpu)
        report, path = records[args.stage]
        args.output = root / args.stage
        args.style = "control"
        args.dataset_sha256 = args.protocol_sha256
        evaluate_adapter(
            args,
            path,
            report,
            validation_file,
            validation.sha256,
            lambda: _test(root, protocol),
            label=args.stage,
        )
        return
    evaluated = ((root / label / "rows.json") for label in ARM_PASSES)
    test_identities = [(p["item_id"], p["group_id"]) for p, _ in _test(root, protocol)]
    rows = []
    for path in evaluated:
        arm = json.loads(path.read_bytes())
        if [(row["item_id"], row["group_id"]) for row in arm] != test_identities:
            raise ValueError(f"Result differs from frozen test order: {path}")
        rows.append(arm)
    paired = compare(*rows, items=TEST_ITEMS)
    paired["one_pass_correct"] = paired.pop("control_correct")
    paired["three_passes_correct"] = paired.pop("arithmetic_correct")
    _write(root / "paired.json", paired)
    print(json.dumps(paired, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "train", *ARM_PASSES, "compare"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--gpu")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.root, args.snapshot)
    else:
        execute(args)


if __name__ == "__main__":
    main()
