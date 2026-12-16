"""Offline rank-8 DPO for pinned linear-repair preferences and matched evaluation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.rlaif import linear_rlaif_train as linear
from tools.rlaif import totto_correction_dpo_train as dpo
from tools.rlaif import totto_qualification as qualification
from tools.student_feasibility import runtime_14b_r3 as native
from tools.student_rl14b import state, update
from tools.student_rl14b.contracts import digest, file_sha
from tools.student_rollout_screen import pairing

VERSION = "linear-rlaif-dpo-v1"
PAIRS_PER_STEP = 4
DEFAULT_STEPS = 96
MAX_STEPS = 240
Record = dict[str, Any]


@dataclass(frozen=True)
class Plan:
    pairs: tuple[dpo.Pair, ...]
    schedule: tuple[str, ...]
    flips: frozenset[str]


def _budget(steps: int, inventory: int, repeat_pairs: bool) -> int:
    if not 1 <= steps <= MAX_STEPS:
        raise ValueError("Expected 1–240 DPO updates")
    needed = steps * PAIRS_PER_STEP
    if inventory < PAIRS_PER_STEP or (inventory < needed and not repeat_pairs):
        raise ValueError(
            f"Need {needed} distinct pairs, have {inventory}; "
            "use a smaller budget or explicitly allow repeated pairs"
        )
    unique = min(needed, inventory)
    return unique - unique % PAIRS_PER_STEP


def _completion(tokenizer: Any, text: str, prefill_vector: bool) -> tuple[int, ...]:
    if prefill_vector:
        if not text.startswith("["):
            raise ValueError("Prefilled preference responses must begin with the literal '['")
        text = text[1:]
    return dpo._response_ids(tokenizer, text)


def build_plan(
    rows: list[Record],
    tokenizer: Any,
    *,
    steps: int,
    seed: int,
    prefill_vector: bool = True,
    repeat_pairs: bool = False,
) -> Plan:
    """Freeze shared tokens and pair order. A control label stays fixed across epochs."""
    count = _budget(steps, len(rows), repeat_pairs)
    ordered = sorted(rows, key=lambda row: digest([VERSION, seed, "select", dpo._pair_id(row)]))
    pairs = []
    for row in ordered[:count]:
        prompt = linear._prompt_ids(tokenizer, row["prompt"], prefill_vector=prefill_vector)
        if len(prompt) > dpo.PROMPT_CAP:
            raise ValueError("Prompt exceeds the pinned T14 DPO bound")
        chosen = _completion(tokenizer, row["chosen"], prefill_vector)
        rejected = _completion(tokenizer, row["rejected"], prefill_vector)
        if chosen == rejected:
            raise ValueError("A selected pair has identical completion tokens")
        pairs.append(dpo.Pair(dpo._pair_id(row), row["case_id"], prompt, chosen, rejected))
    flips = frozenset(dpo._shuffled_labels(pairs, seed))
    schedule: list[str] = []
    target = steps * PAIRS_PER_STEP
    epoch = 0
    while len(schedule) < target:
        ids = sorted(
            (pair.pair_id for pair in pairs),
            key=lambda key: digest([VERSION, seed, "epoch", epoch, key]),
        )
        remaining = target - len(schedule)
        if remaining < len(ids):
            # A partial epoch still has exactly half flipped exposures.
            left, right = remaining // 2, remaining // 2
            tail = []
            for key in ids:
                if key in flips and left:
                    tail.append(key)
                    left -= 1
                elif key not in flips and right:
                    tail.append(key)
                    right -= 1
            ids = tail
        schedule.extend(ids)
        epoch += 1
    if len(schedule) != target or 2 * sum(key in flips for key in schedule) != target:
        raise ValueError("Matched schedule must have exactly half flipped exposures")
    return Plan(tuple(pairs), tuple(schedule), flips)


def _fit(args: argparse.Namespace, plan: Plan, model: Any, initial_sha: str) -> Record:
    out = args.output
    plan_path = out / "plan.json"
    evidence._save(
        plan_path,
        {
            "version": VERSION,
            "input_sha256": args.input_sha256,
            "seed": args.seed,
            "steps": args.steps,
            "pairs_per_step": PAIRS_PER_STEP,
            "prefill_vector": args.prefill_vector,
            "repeat_pairs": args.repeat_pairs,
            "stratification": "chosen response length shorter/equal/longer than rejected",
            "response_cap_including_eos": dpo.CAP,
            "pairs": [
                {
                    **asdict(pair),
                    "stratum": pair.stratum,
                    "control_flip": pair.pair_id in plan.flips,
                }
                for pair in plan.pairs
            ],
            "schedule": list(plan.schedule),
        },
    )
    plan_sha = file_sha(plan_path)
    torch.manual_seed(args.seed)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    if getattr(model.config, "attention_dropout", 0) or any(
        layer.p > 0 for layer in model.modules() if isinstance(layer, nn.Dropout)
    ):
        raise ValueError("Fixed-reference DPO requires zero dropout")
    dpo.kernel.validate_head(model.get_output_embeddings(), cuda=True)
    parameters = update.parameters(model)
    sums, ref_rows = dpo._reference(model, list(plan.pairs), initial_sha)
    ref_path = out / "reference.json"
    evidence._save(
        ref_path,
        {
            "parent_adapter_sha256": initial_sha,
            "plan_sha256": plan_sha,
            "temperature": 1.0,
            "response_only_including_eos": True,
            "pairs": ref_rows,
        },
    )
    opt = update.optimizer(model)
    manifest = out / "manifest.json"
    training = {
        "experiment": VERSION,
        "arm": args.arm,
        "seed": args.seed,
        "steps": args.steps,
        "pairs_per_step": PAIRS_PER_STEP,
        "unique_pairs": len(plan.pairs),
        "pair_exposures": len(plan.schedule),
        "training_case_ids": sorted({pair.case_id for pair in plan.pairs}),
        "prefill_vector": args.prefill_vector,
        "input_sha256": args.input_sha256,
        "plan_sha256": plan_sha,
        "reference_sha256": file_sha(ref_path),
        "beta": dpo.BETA,
        "lr": opt.param_groups[0]["lr"],
    }
    evidence._save(
        manifest,
        {
            **training,
            "source_sha256": file_sha(Path(__file__)),
            "dpo_helpers_sha256": file_sha(Path(dpo.__file__)),
            "linear_source_sha256": file_sha(Path(linear.__file__)),
            "version": VERSION,
            "initial_adapter_sha256": initial_sha,
            "rank": dpo.RANK,
            "gpu_uuid": qualification.GPU_UUIDS[args.gpu],
        },
    )
    pairs = {pair.pair_id: pair for pair in plan.pairs}
    traces = {}
    for index in range(args.steps):
        opt.zero_grad(set_to_none=True)
        batch = plan.schedule[index * PAIRS_PER_STEP : (index + 1) * PAIRS_PER_STEP]
        values = [
            dpo._backward_pair(
                model,
                pairs[key],
                sums[key],
                args.arm == "shuffled" and key in plan.flips,
                PAIRS_PER_STEP,
            )
            for key in batch
        ]
        if any(
            p.grad is None or p.grad.dtype != p.dtype or not bool(torch.isfinite(p.grad).all())
            for p in parameters
        ):
            raise ArithmeticError("Missing or invalid LoRA gradients")
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
        opt.step()
        update.parameters(model)
        linear._optimizer_position(opt, index + 1)
        if any(
            not bool(torch.isfinite(item[key]).all())
            for item in opt.state.values()
            for key in ("exp_avg", "exp_avg_sq")
        ):
            raise ArithmeticError("Invalid AdamW moments")
        trace = out / f"step-{index + 1:03d}.json"
        metrics = {
            key: sum(row[key] for row in values) / PAIRS_PER_STEP
            for key in ("loss", "margin", "effective_margin")
        }
        evidence._save(
            trace,
            {
                "step": index + 1,
                **metrics,
                "preclip_norm": norm,
                "pairs": values,
            },
        )
        traces[trace.name] = file_sha(trace)
        print(f"{args.arm}: step {index + 1}/{args.steps}, loss {metrics['loss']:.6f}", flush=True)
    opt.zero_grad(set_to_none=True)
    checkpoint = out / "checkpoint"
    manifest_sha = file_sha(manifest)
    pin = dpo.save_checkpoint(
        checkpoint, model, initial_sha, {**training, "run_manifest_sha256": manifest_sha}
    )
    adapter_sha = dpo.load_checkpoint(checkpoint, pin, model, initial_sha)
    receipt = {
        "status": "complete",
        "arm": args.arm,
        "optimizer_steps": args.steps,
        "unique_pairs": len(plan.pairs),
        "pairs_total": len(plan.schedule),
        "actual_flips": len(plan.schedule) // 2 if args.arm == "shuffled" else 0,
        "run_manifest_sha256": manifest_sha,
        "checkpoint": "checkpoint",
        "checkpoint_manifest_sha256": pin,
        "adapter_sha256": adapter_sha,
        "optimizer_sha256": state.optimizer_hash(opt),
        "traces": traces,
    }
    evidence._save(out / "receipt.json", receipt)
    return receipt


def train(args: argparse.Namespace) -> None:
    rows = dpo._rows(args.input, args.input_sha256, train=True)
    _budget(args.steps, len(rows), args.repeat_pairs)
    linear._gpu(args.gpu)
    with qualification.reserve_device(args.gpu):
        args.output.mkdir(mode=0o700, parents=True)
        _, model, tokenizer, initial = linear._runtime(args.output / "runtime", args.gpu, True)
        plan = build_plan(
            rows,
            tokenizer,
            steps=args.steps,
            seed=args.seed,
            prefill_vector=args.prefill_vector,
            repeat_pairs=args.repeat_pairs,
        )
        _fit(args, plan, model, initial)


def _checkpoint(args: argparse.Namespace, rows: list[Record]) -> Record | None:
    if args.checkpoint is None:
        return None
    manifest = dpo._checkpoint(args.checkpoint, args.checkpoint_sha256)
    training = manifest["training"]
    if training.get("experiment") != VERSION or training.get("arm") not in dpo.ARMS:
        raise ValueError("Expected a linear DPO checkpoint")
    if training["prefill_vector"] is not args.prefill_vector:
        raise ValueError("Generation and checkpoint must use the same vector prefill mode")
    if {row["case_id"] for row in rows} & set(training["training_case_ids"]):
        raise ValueError("Evaluation contains cases used by the checkpoint")
    return manifest


def generate(args: argparse.Namespace) -> None:
    rows = linear._public(args.input, args.input_sha256)
    checkpoint = _checkpoint(args, rows)
    gpu = linear._gpu(args.gpu)
    with qualification.reserve_device(args.gpu):
        args.output.mkdir(mode=0o700, parents=True)
        runtime_torch, model, tokenizer, initial = linear._runtime(
            args.output / "runtime", args.gpu, False
        )
        identity = initial
        if checkpoint is not None:
            identity = dpo.load_checkpoint(args.checkpoint, args.checkpoint_sha256, model, initial)
        model.eval()
        draw = pairing.hf_draw(runtime_torch, model, lambda: None)
        settings = dict(native.generation_settings("T14"), max_new_tokens=args.cap)
        manifest = args.output / "manifest.json"
        evidence._save(
            manifest,
            {
                "version": VERSION,
                "source_sha256": file_sha(Path(__file__)),
                "input_sha256": args.input_sha256,
                "checkpoint_sha256": args.checkpoint_sha256 or "base",
                "arm": checkpoint["training"]["arm"] if checkpoint else "base",
                "initial_adapter_sha256": initial,
                "adapter_sha256": identity,
                "eval_seed": args.seed,
                "seed_namespace": linear.VERSION + ":eval",
                "prefill_vector": args.prefill_vector,
                "gpu_uuid": gpu,
                "draws": args.draws,
                "cap": args.cap,
                "sampler": settings,
                "prompt_template": "qualification-nonthinking",
            },
        )
        artifacts = {}
        for index, row in enumerate(rows):
            prompt = linear._prompt_ids(
                tokenizer, row["prompt"], prefill_vector=args.prefill_vector
            )
            captures = [
                linear._draw_receipt(
                    tokenizer,
                    draw,
                    prompt,
                    args.cap,
                    linear.eval_seed(args.seed, row["case_id"], j),
                    prefill_vector=args.prefill_vector,
                )
                for j in range(args.draws)
            ]
            path = args.output / f"{index:04d}.json"
            evidence._save(
                path,
                {
                    "case_id": row["case_id"],
                    "band": row["band"],
                    "adapter": identity,
                    "draws": captures,
                },
            )
            artifacts[path.name] = file_sha(path)
        evidence._save(
            args.output / "receipt.json",
            {
                "status": "complete",
                "manifest_sha256": file_sha(manifest),
                "cases": len(rows),
                "draws_per_case": args.draws,
                "files_sha256": artifacts,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "generate"):
        mode = commands.add_parser(name)
        mode.add_argument("input", type=Path)
        mode.add_argument("output", type=Path)
        mode.add_argument("--input-sha256", required=True)
        mode.add_argument("--gpu", type=int, choices=range(len(qualification.GPU_UUIDS)), default=0)
        mode.add_argument("--seed", type=int, default=linear.DEFAULT_SEED)
        mode.add_argument("--prefill-vector", action=argparse.BooleanOptionalAction, default=True)
        if name == "train":
            mode.add_argument("--arm", choices=dpo.ARMS, required=True)
            mode.add_argument("--steps", type=int, default=DEFAULT_STEPS)
            mode.add_argument(
                "--pairs-per-step", type=int, choices=(PAIRS_PER_STEP,), default=PAIRS_PER_STEP
            )
            mode.add_argument("--repeat-pairs", action="store_true")
        else:
            mode.add_argument("--draws", type=int, choices=(1, 2, 4), default=2)
            mode.add_argument("--cap", type=int, default=linear.DEFAULT_CAP)
            mode.add_argument("--checkpoint", type=Path)
            mode.add_argument("--checkpoint-sha256")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be in [0, 2**32)")
    args.output = args.output.resolve()
    if args.command == "train":
        train(args)
    else:
        if not 1 <= args.cap <= pairing.CAP:
            parser.error("Generation cap is outside the native bounds")
        if (args.checkpoint is None) != (args.checkpoint_sha256 is None):
            parser.error(
                "Supply the adapter checkpoint directory and its manifest SHA-256 together"
            )
        if args.checkpoint is not None:
            args.checkpoint = args.checkpoint.resolve(strict=True)
        generate(args)


if __name__ == "__main__":
    main()
