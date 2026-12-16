"""Cross-fit a causal frozen-base value head on the two fixed-budget training logs."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.student_rl14b.contracts import digest, file_sha
from tools.student_rl14b.runtime import INITIAL

ROOT = Path(__file__).resolve().parents[2] / "artifacts/rlaif-p1-qualification-v1/ensemble-v1"
SOURCE = ROOT / "grpo-fixed3072-v1"
OUT = ROOT / "ppo-value-v1"
POINTS = [0, 704, 1408, 2112, 2816]
SEED = 25121510
FOLDS = 6
RIDGE = 1.0
PLAN = "837165f01016ca617631059e684579ef1b7a0de9f7c0f3d637f5bc90f1672de5"


def examples(seed):
    for attempt in range(1, 25):
        folder = SOURCE / "fit" / seed / f"attempt-{attempt:02d}"
        receipt = evidence._read(folder / "receipt.json")
        rollout = evidence._read(folder / "rollout-receipt.json", receipt["rollout_receipt_sha256"])
        labels = evidence._read(folder / "key-scores.json", receipt["key_scores_sha256"])
        for index, label in enumerate(labels["records"]):
            name = f"draw-{index:02d}.json"
            row = evidence._read(folder / name, rollout["files_sha256"][name])
            slot = row["slot"]
            prefix = row["sampled_prefix"]
            if not (
                label["case_id"] == slot["problem_id"]
                and label["slot_id"] == slot["slot_id"]
                and label["draw"] == slot["sample"] == index % 4
                and len(prefix) == POINTS[-1]
                and row["inserted_tokens"] == [151668, 271]
                and slot["completion_ids"] == prefix + row["inserted_tokens"] + row["sampled_tail"]
                and label["reward"] == int(label["exact"])
            ):
                raise ValueError(f"Inconsistent training draw {folder}/{name}")
            meta = dict(
                case=label["case_id"],
                seed=seed,
                draw=index % 4,
                reward=label["reward"],
                source=rollout["files_sha256"][name],
            )
            yield meta, slot["prompt_ids"], prefix


def freeze():
    evidence._read(SOURCE / "plan.json", PLAN)
    inventory = [m for seed in ("seed-1", "seed-2") for m, _, _ in examples(seed)]
    cases = sorted({m["case"] for m in inventory})
    random.Random(SEED).shuffle(cases)
    if len(cases) != 96 or len(inventory) != 768:
        raise ValueError("Expected both complete 96-case training schedules")
    for group in range(0, len(inventory), 4):
        block = inventory[group : group + 4]
        if len({(m["case"], m["seed"]) for m in block}) != 1:
            raise ValueError("Broken group")
    for seed in ("seed-1", "seed-2"):
        if Counter(m["case"] for m in inventory if m["seed"] == seed) != dict.fromkeys(cases, 4):
            raise ValueError("Unbalanced case inventory")
    plan = dict(
        source=PLAN,
        script=file_sha(Path(__file__)),
        model=INITIAL,
        points=POINTS,
        inventory=digest(inventory),
        folds=[cases[i::FOLDS] for i in range(FOLDS)],
        ridge=RIDGE,
        seed=SEED,
        bootstrap=10000,
        primary="Mean squared error over all five causal positions, out of fold by case",
        gate=(
            "Require lower MSE than both fold constant and other-three-draw mean with upper "
            "paired 95% bounds below zero for both differences before recommending a live smoke."
        ),
    )
    OUT.mkdir(exist_ok=True)
    evidence._confirm(OUT / "plan.json", plan)
    return plan


def extract(gpu, plan):
    from tools.rlaif import linear_rlaif_train as runtime
    from tools.rlaif import totto_qualification as devices

    runtime._gpu(gpu)
    seed = f"seed-{gpu + 1}"
    target = OUT / seed
    with evidence._locked(target), devices.reserve_device(gpu):
        directory = target / f"runtime-{len(list(target.glob('runtime-*'))):03d}"
        torch, model, _, initial = runtime._runtime(directory, gpu, False)
        if initial != INITIAL:
            raise ValueError("Unexpected frozen adapter")
        model.eval()
        with torch.inference_mode(), model.disable_adapter():
            for index, (meta, prompt, prefix) in enumerate(examples(seed)):
                path = target / f"{index:03d}.npy"
                pin = digest([plan, meta])
                record = path.with_suffix(".json")
                if record.exists():
                    evidence._confirm(record, dict(input=pin, features=file_sha(path)))
                    continue
                tokens = torch.tensor([prompt + prefix], device="cuda:0")
                hidden = (
                    model.get_base_model()
                    .model(
                        input_ids=tokens,
                        attention_mask=torch.ones_like(tokens),
                        use_cache=False,
                        return_dict=True,
                    )
                    .last_hidden_state
                )
                values = hidden[0, [len(prompt) - 1 + t for t in POINTS]].float().cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite hidden state")
                np.save(path, values)
                evidence._confirm(record, dict(input=pin, features=file_sha(path)))
                if (index + 1) % 32 == 0:
                    print(seed, index + 1, flush=True)


def predict(kernel, targets, training, test):
    # Dual ridge with a free intercept. Center using only the training rows.
    gram = kernel[np.ix_(training, training)]
    mean = gram.mean(axis=0)
    gram -= mean[:, None] + mean[None, :] - mean.mean()
    gram.flat[:: len(gram) + 1] += RIDGE
    y = targets[training]
    coefficients = np.linalg.solve(gram, y - y.mean())
    cross = kernel[np.ix_(test, training)]
    cross -= cross.mean(axis=1, keepdims=True) + mean - mean.mean()
    return np.clip(y.mean() + cross @ coefficients, 0, 1)


def score(plan):
    features, records = [], []
    for seed in ("seed-1", "seed-2"):
        for i, (meta, _, _) in enumerate(examples(seed)):
            path = OUT / seed / f"{i:03d}.npy"
            if evidence._read(path.with_suffix(".json")) != dict(
                input=digest([plan, meta]), features=file_sha(path)
            ):
                raise ValueError("Hidden state or draw changed")
            features.append(np.load(path, allow_pickle=False))
            records.append(meta)
    x = np.asarray(features, dtype=np.float64).reshape(len(records) * len(POINTS), -1)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    kernel = x @ x.T
    cases = np.array([m["case"] for m in records])
    y = np.array([m["reward"] for m in records], dtype=float)
    other = (y.reshape(-1, 4).sum(axis=1).repeat(4) - y) / 3
    targets = y.repeat(len(POINTS))
    value = np.full_like(targets, np.nan)
    constant = np.full_like(targets, np.nan)
    for fold in plan["folds"]:
        test = np.isin(cases, fold).repeat(len(POINTS))
        value[test] = predict(kernel, targets, ~test, test)
        constant[test] = targets[~test].mean()
    if not np.isfinite(value).all():
        raise ValueError("Incomplete cross-validation")
    mse = ((value - targets) ** 2).reshape(len(y), -1)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, 96, size=(plan["bootstrap"], 96))
    comparisons = {}
    for name, predicted in (
        ("fold_constant", constant),
        ("other_three", other.repeat(len(POINTS))),
    ):
        loss = ((predicted - targets) ** 2).reshape(len(y), -1).mean(axis=1)
        change = mse.mean(axis=1) - loss
        paired = np.array([change[cases == c].mean() for c in np.unique(cases)])
        interval = np.quantile(paired[indices].mean(axis=1), [0.025, 0.975])
        comparisons[name] = dict(
            mse=float(loss.mean()), delta=float(change.mean()), ci95=interval.tolist()
        )
    report = dict(
        plan_sha256=digest(plan),
        cases=96,
        draws=len(records),
        exact=int(y.sum()),
        value_mse=float(mse.mean()),
        by_position=dict(zip(map(str, POINTS), mse.mean(axis=0).tolist(), strict=True)),
        comparisons=comparisons,
        smoke_supported=all(v["ci95"][1] < 0 for v in comparisons.values()),
    )
    evidence._confirm(OUT / "report.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "extract", "score"])
    parser.add_argument("--gpu", type=int, choices=[0, 1])
    args = parser.parse_args()
    if args.action == "freeze":
        print(digest(freeze()))
    else:
        frozen = evidence._read(OUT / "plan.json")
        if frozen != freeze():
            raise ValueError("Frozen plan changed")
        if args.action == "score":
            score(frozen)
        elif args.gpu is not None:
            extract(args.gpu, frozen)
        else:
            parser.error("extract requires --gpu")
