"""Bounded rank-8 DPO and matched public generation for ToTTo correction."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load as load_tensors
from safetensors.torch import save as save_tensors
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.rlaif import totto_qualification as qualification
from tools.student_feasibility import gpu_kernel_14b as kernel
from tools.student_feasibility import runtime_14b_r3 as native
from tools.student_rl14b import state, update
from tools.student_rl14b.contracts import digest, file_sha
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as runtime_profile

VERSION = "totto-correction-dpo-v1"
EVAL_NAMESPACE = VERSION + "-matched-evaluation"
ARMS = ("dpo", "shuffled")
RANK = 8
BETA = 0.1
DEFAULT_SEED = 8027
MAX_STEPS = 24
MAX_PAIRS_PER_STEP = 4
PROMPT_CAP = 4096
CAP = qualification.STUDENT_CAP
HEAD_CHUNK = 32
CHECKPOINT_MANIFEST = "manifest.json"
ADAPTER_FILE = "adapter.safetensors"
Record = dict[str, Any]


@dataclass(frozen=True)
class Pair:
    pair_id: str
    case_id: str
    prompt_ids: tuple[int, ...]
    chosen_ids: tuple[int, ...]
    rejected_ids: tuple[int, ...]

    @property
    def stratum(self) -> str:
        delta = len(self.chosen_ids) - len(self.rejected_ids)
        return "shorter" if delta < 0 else "longer" if delta > 0 else "equal"


def _read_pinned(path: Path, pin: str) -> Any:
    if not evidence._digest(pin):
        raise ValueError("Expected an explicit lowercase SHA-256")
    return evidence._read(path.resolve(strict=True), pin)


def _rows(input_path: Path, pin: str, *, train: bool) -> list[Record]:
    rows = _read_pinned(input_path, pin)
    required = (
        {"case_id", "prompt", "chosen", "rejected"} if train else {"case_id", "prompt", "band"}
    )
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty pinned JSON list")
    prompts: dict[str, str] = {}
    pairs = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != required:
            raise ValueError(f"Expected rows with fields {', '.join(sorted(required))}")
        text_fields = required - {"band"}
        if any(not isinstance(row[key], str) or not row[key].strip() for key in text_fields):
            raise ValueError("Expected nonempty string inputs")
        case_id, prompt = row["case_id"], row["prompt"]
        if case_id in prompts and (not train or prompts[case_id] != prompt):
            raise ValueError("Duplicate evaluation case or conflicting prompts for a training case")
        prompts[case_id] = prompt
        if train:
            pair = (case_id, *sorted((row["chosen"], row["rejected"])))
            if row["chosen"] == row["rejected"] or pair in pairs:
                raise ValueError("Identical responses or duplicate preference pair")
            pairs.add(pair)
        elif type(row["band"]) is not int:
            raise ValueError("Expected an integer evaluation band")
    return rows


def _prompt_ids(tokenizer: Any, prompt: str) -> tuple[int, ...]:
    ids = tuple(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    if not 0 < len(ids) <= PROMPT_CAP or any(
        type(t) is not int or not 0 <= t < 151936 for t in ids
    ):
        raise ValueError("Prompt tokens fall outside the pinned T14 context contract")
    return ids


def _response_ids(tokenizer: Any, text: str) -> tuple[int, ...]:
    content = tuple(tokenizer.encode(text, add_special_tokens=False))
    eos = tokenizer.eos_token_id
    if eos not in pairing.EOS or not content:
        raise ValueError("Expected nonempty response and the native T14 EOS")
    ids = (*content, eos)
    pairing.checked(ids, CAP)
    return ids


def _pair_id(row: Record) -> str:
    return digest([row["case_id"], row["prompt"], row["chosen"], row["rejected"]])


def _plan(
    rows: list[Record], tokenizer: Any, seed: int, steps: int, pairs_per_step: int
) -> tuple[list[Pair], set[str]]:
    count = steps * pairs_per_step
    if not 1 <= steps <= MAX_STEPS or not 1 <= pairs_per_step <= MAX_PAIRS_PER_STEP or count % 2:
        raise ValueError("Use up to 24 steps, 1–4 pairs per step, and an even total pair count")
    if len(rows) < count:
        raise ValueError(f"Need {count} distinct pairs for the requested budget; have {len(rows)}")
    ordered = sorted(rows, key=lambda row: digest([VERSION, seed, "order", _pair_id(row)]))
    pairs = []
    for row in ordered[:count]:
        chosen = _response_ids(tokenizer, row["chosen"])
        rejected = _response_ids(tokenizer, row["rejected"])
        if chosen == rejected:
            raise ValueError("A selected pair tokenizes to identical responses")
        pairs.append(
            Pair(
                _pair_id(row),
                row["case_id"],
                _prompt_ids(tokenizer, row["prompt"]),
                chosen,
                rejected,
            )
        )
    return pairs, _shuffled_labels(pairs, seed)


def _shuffled_labels(pairs: list[Pair], seed: int) -> set[str]:
    """Flip half overall, within one of half in each token-length ordering stratum."""
    if len(pairs) % 2:
        raise ValueError("An even pair count is required for the matched control")
    strata = {
        name: [p for p in pairs if p.stratum == name] for name in ("shorter", "equal", "longer")
    }
    odd = sorted(
        (name for name, members in strata.items() if len(members) % 2),
        key=lambda name: digest([VERSION, seed, "odd-stratum", name]),
    )
    round_up = set(odd[: len(odd) // 2])
    flipped = set()
    for name, members in strata.items():
        ranked = sorted(
            members, key=lambda pair: digest([VERSION, seed, "flip", name, pair.pair_id])
        )
        quota = len(members) // 2 + int(name in round_up)
        flipped.update(pair.pair_id for pair in ranked[:quota])
    if len(flipped) * 2 != len(pairs):
        raise ValueError("Control label plan does not flip exactly half")
    return flipped


def _selected_logps(head: nn.Linear, hidden: Tensor, targets: Tensor) -> Tensor:
    logits = head(hidden)
    if not bool(torch.isfinite(logits).all()):
        raise ArithmeticError("Nonfinite output head")
    work = logits if logits.dtype == torch.float64 else logits.float()
    return work.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)


def _score_response(
    model: Any, prompt: tuple[int, ...], response: tuple[int, ...], *, gradient: bool
) -> Tensor:
    device = next(model.parameters()).device
    ids = torch.tensor([prompt + response], dtype=torch.long, device=device)
    targets = ids[0, len(prompt) :]
    head = model.get_output_embeddings()
    hidden = kernel.aligned_hidden(model, ids, torch.ones_like(ids), len(prompt))[0]
    if len(hidden) != len(targets):
        raise ValueError("Response next-token alignment failed")
    logps = []
    for index in range(0, len(targets), HEAD_CHUNK):
        end = index + HEAD_CHUNK
        inputs = (head, hidden[index:end], targets[index:end])
        if gradient:
            # Vocabulary tensors are recomputed one chunk at a time in the backward pass.
            selected = checkpoint(_selected_logps, *inputs, use_reentrant=False)
        else:
            selected = _selected_logps(*inputs)
        logps.append(selected)
    result = torch.cat(logps)
    if not bool(torch.isfinite(result).all()):
        raise ArithmeticError("Nonfinite response log probabilities")
    return result


def dpo_loss(
    policy_chosen: Tensor,
    policy_rejected: Tensor,
    reference_chosen: Tensor,
    reference_rejected: Tensor,
    *,
    flipped: bool = False,
) -> tuple[Tensor, Tensor]:
    """Return standard DPO loss and the margin in original-label orientation."""
    margin = (policy_chosen - policy_rejected) - (reference_chosen - reference_rejected)
    signed = -margin if flipped else margin
    return -torch.nn.functional.logsigmoid(BETA * signed), margin


def _backward_pair(
    model: Any, pair: Pair, reference: tuple[float, float], flipped: bool, divisor: int
) -> Record:
    chosen = _score_response(model, pair.prompt_ids, pair.chosen_ids, gradient=True)
    rejected = _score_response(model, pair.prompt_ids, pair.rejected_ids, gradient=True)
    policy = torch.stack((chosen.sum(), rejected.sum()))
    ref = policy.new_tensor(reference)
    loss, margin = dpo_loss(policy[0], policy[1], ref[0], ref[1], flipped=flipped)
    if not bool(torch.isfinite(loss)):
        raise ArithmeticError("Nonfinite DPO objective")
    (loss / divisor).backward()
    return {
        "pair_id": pair.pair_id,
        "flipped": flipped,
        "policy_sums": policy.detach().cpu().tolist(),
        "reference_sums": list(reference),
        "loss": float(loss.detach()),
        "margin": float(margin.detach()),
        "effective_margin": float((-margin if flipped else margin).detach()),
    }


def _reference(
    model: Any, pairs: list[Pair], initial_sha: str
) -> tuple[dict[str, tuple[float, float]], dict[str, Record]]:
    if state.adapter_hash(model) != initial_sha:
        raise ValueError("Reference must start from the exact frozen initial adapter")
    sums, rows = {}, {}
    with torch.no_grad():
        for pair in pairs:
            chosen = _score_response(model, pair.prompt_ids, pair.chosen_ids, gradient=False)
            rejected = _score_response(model, pair.prompt_ids, pair.rejected_ids, gradient=False)
            sums[pair.pair_id] = float(chosen.sum()), float(rejected.sum())
            rows[pair.pair_id] = {
                "chosen_token_logps": chosen.cpu().tolist(),
                "rejected_token_logps": rejected.cpu().tolist(),
                "sums": list(sums[pair.pair_id]),
            }
    if state.adapter_hash(model) != initial_sha:
        raise ValueError("Reference scoring changed the initial adapter")
    return sums, rows


def save_checkpoint(path: Path, model: nn.Module, initial_sha: str, training: Record) -> str:
    path.mkdir(mode=0o700)
    tensors = state.adapter_tensors(model)
    if not tensors or not all(bool(torch.isfinite(tensor).all()) for tensor in tensors.values()):
        raise ValueError("Missing or invalid LoRA checkpoint tensors")
    payload = save_tensors(tensors)
    evidence._publish(path / ADAPTER_FILE, payload)
    manifest = {
        "version": VERSION,
        "rank": RANK,
        "parent_adapter_sha256": initial_sha,
        "adapter_sha256": state.tensor_hash(tensors),
        "adapter_file_sha256": evidence.sha256(payload),
        "training": training,
    }
    evidence._save(path / CHECKPOINT_MANIFEST, manifest)
    return file_sha(path / CHECKPOINT_MANIFEST)


def _checkpoint(path: Path, sha256: str) -> Record:
    manifest = _read_pinned(path / CHECKPOINT_MANIFEST, sha256)
    if manifest["version"] != VERSION or manifest["rank"] != RANK:
        raise ValueError("Unsupported DPO checkpoint")
    return manifest


def load_checkpoint(path: Path, sha256: str, model: nn.Module, initial_sha: str) -> str:
    """Restore only verified LoRA tensors to a loaded pinned inference model."""
    manifest = _checkpoint(path, sha256)
    if manifest["parent_adapter_sha256"] != initial_sha:
        raise ValueError("Checkpoint belongs to a different initial adapter")
    raw = (path / ADAPTER_FILE).read_bytes()
    if evidence.sha256(raw) != manifest["adapter_file_sha256"]:
        raise ValueError("Checkpoint adapter file SHA-256 mismatch")
    tensors = load_tensors(raw)
    expected = {n: p for n, p in model.named_parameters() if "lora_" in n}
    if (
        tensors.keys() != expected.keys()
        or state.tensor_hash(tensors) != manifest["adapter_sha256"]
        or any(
            t.shape != expected[name].shape
            or t.dtype != expected[name].dtype
            or not bool(torch.isfinite(t).all())
            for name, t in tensors.items()
        )
    ):
        raise ValueError("Checkpoint adapter tensor inventory, type, or hash mismatch")
    with torch.no_grad():
        for name, tensor in tensors.items():
            expected[name].copy_(tensor)
    if state.adapter_hash(model) != manifest["adapter_sha256"]:
        raise ValueError("Checkpoint reload failed exact adapter verification")
    return manifest["adapter_sha256"]


def _runtime(out: Path, gpu: int, trainable: bool) -> tuple[Any, Any, Any, str]:
    from tools.student_rlvr_rank import runtime

    launch = out / "runtime"
    launch.mkdir()
    snapshot = qualification.local.REPO / runtime_profile.parent()["snapshot"]
    return runtime.load(launch, gpu, snapshot, RANK, trainable)


def _train(
    args: argparse.Namespace, rows: list[Record], model: Any, tokenizer: Any, initial_sha: str
) -> None:
    out = args.output
    pairs, flipped = _plan(rows, tokenizer, args.seed, args.steps, args.pairs_per_step)
    plan_path = out / "plan.json"
    evidence._save(
        plan_path,
        {
            "version": VERSION,
            "input_sha256": args.input_sha256,
            "seed": args.seed,
            "steps": args.steps,
            "pairs_per_step": args.pairs_per_step,
            "prompt_template": "qualification-nonthinking",
            "response_cap_including_eos": CAP,
            "stratification": "chosen response length shorter/equal/longer than rejected",
            "pairs": [
                {
                    **asdict(pair),
                    "stratum": pair.stratum,
                    "control_flip": pair.pair_id in flipped,
                }
                for pair in pairs
            ],
        },
    )
    torch.manual_seed(args.seed)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    if getattr(model.config, "attention_dropout", 0) or any(
        layer.p > 0 for layer in model.modules() if isinstance(layer, nn.Dropout)
    ):
        raise ValueError("Deterministic policy/reference scoring requires zero dropout")
    kernel.validate_head(model.get_output_embeddings(), cuda=True)
    parameters = update.parameters(model)
    sums, ref_rows = _reference(model, pairs, initial_sha)
    ref_path = out / "reference.json"
    evidence._save(
        ref_path,
        {
            "parent_adapter_sha256": initial_sha,
            "plan_sha256": file_sha(plan_path),
            "temperature": 1.0,
            "response_only_including_eos": True,
            "pairs": ref_rows,
        },
    )
    opt = update.optimizer(model)
    manifest_path = out / "manifest.json"
    training = {
        "arm": args.arm,
        "input_sha256": args.input_sha256,
        "plan_sha256": file_sha(plan_path),
        "reference_sha256": file_sha(ref_path),
        "training_case_ids": sorted({pair.case_id for pair in pairs}),
        "seed": args.seed,
        "steps": args.steps,
        "pairs_per_step": args.pairs_per_step,
        "beta": BETA,
        "lr": opt.param_groups[0]["lr"],
    }
    evidence._save(
        manifest_path,
        {
            "version": VERSION,
            "source_sha256": file_sha(Path(__file__)),
            "rank": RANK,
            "gpu_uuid": qualification.GPU_UUIDS[args.gpu],
            "initial_adapter_sha256": initial_sha,
            **training,
        },
    )
    traces = {}
    for index in range(args.steps):
        opt.zero_grad(set_to_none=True)
        batch = pairs[index * args.pairs_per_step : (index + 1) * args.pairs_per_step]
        stats = [
            _backward_pair(
                model,
                pair,
                sums[pair.pair_id],
                args.arm == "shuffled" and pair.pair_id in flipped,
                len(batch),
            )
            for pair in batch
        ]
        if any(
            p.grad is None or p.grad.dtype != p.dtype or not bool(torch.isfinite(p.grad).all())
            for p in parameters
        ):
            raise ArithmeticError("Missing or nonfinite LoRA gradients")
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
        if not math.isfinite(norm):
            raise ArithmeticError("Nonfinite gradient norm")
        opt.step()
        update.parameters(model)
        if set(opt.state) != set(parameters) or any(
            item["step"].item() != index + 1 for item in opt.state.values()
        ):
            raise ValueError("AdamW state does not match the bounded step budget")
        if any(
            not bool(torch.isfinite(item[key]).all())
            for item in opt.state.values()
            for key in ("exp_avg", "exp_avg_sq")
        ):
            raise ArithmeticError("Nonfinite AdamW moments")
        trace = out / f"step-{index + 1:02d}.json"
        summary = {
            "step": index + 1,
            "loss": sum(row["loss"] for row in stats) / len(stats),
            "margin": sum(row["margin"] for row in stats) / len(stats),
            "effective_margin": sum(row["effective_margin"] for row in stats) / len(stats),
            "preclip_norm": norm,
            "pairs": stats,
        }
        evidence._save(trace, summary)
        traces[trace.name] = file_sha(trace)
        print(f"{args.arm}: step {index + 1}/{args.steps}, loss {summary['loss']:.6f}", flush=True)
    opt.zero_grad(set_to_none=True)
    checkpoint = out / "checkpoint"
    checkpoint_sha = save_checkpoint(
        checkpoint, model, initial_sha, {**training, "run_manifest_sha256": file_sha(manifest_path)}
    )
    adapter_sha = load_checkpoint(checkpoint, checkpoint_sha, model, initial_sha)
    evidence._save(
        out / "receipt.json",
        {
            "status": "complete",
            "arm": args.arm,
            "optimizer_steps": args.steps,
            "pairs_total": len(pairs),
            "actual_flips": len(flipped) if args.arm == "shuffled" else 0,
            "run_manifest_sha256": file_sha(manifest_path),
            "checkpoint": "checkpoint",
            "checkpoint_manifest_sha256": checkpoint_sha,
            "adapter_sha256": adapter_sha,
            "optimizer_sha256": state.optimizer_hash(opt),
            "traces": traces,
        },
    )


def draw_seed(master: int, case_id: str, sample: int) -> int:
    return int(digest([EVAL_NAMESPACE, master, case_id, sample])[:8], 16)


def _capture_case(
    row: Record, tokenizer: Any, draw: Any, *, seed: int, draws: int, settings: Record, adapter: str
) -> Record:
    prompt = _prompt_ids(tokenizer, row["prompt"])
    cap = settings["max_new_tokens"]
    captures = []
    for sample in range(draws):
        derived = draw_seed(seed, row["case_id"], sample)
        ids = draw(prompt, cap, derived)
        pairing.checked(ids, cap)
        status = native.completion_ids(list(ids), settings)
        candidate = tokenizer.decode(
            status["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).strip()
        captures.append(
            {
                "candidate": candidate,
                "tokens": list(ids),
                "truncated": status["truncated"],
                "seed": derived,
            }
        )
    return {"case_id": row["case_id"], "band": row["band"], "adapter": adapter, "draws": captures}


def _generate(
    args: argparse.Namespace,
    rows: list[Record],
    runtime_torch: Any,
    model: Any,
    tokenizer: Any,
    initial_sha: str,
) -> None:
    adapter_sha = initial_sha
    if args.checkpoint is not None:
        adapter_sha = load_checkpoint(args.checkpoint, args.checkpoint_sha256, model, initial_sha)
    settings = dict(native.generation_settings("T14"), max_new_tokens=args.cap)
    manifest = args.output / "manifest.json"
    evidence._save(
        manifest,
        {
            "version": VERSION,
            "input_sha256": args.input_sha256,
            "checkpoint_sha256": args.checkpoint_sha256 or "base",
            "adapter_sha256": adapter_sha,
            "initial_adapter_sha256": initial_sha,
            "eval_seed": args.seed,
            "seed_namespace": EVAL_NAMESPACE,
            "draws": args.draws,
            "cap": args.cap,
            "sampler": settings,
            "prompt_template": "qualification-nonthinking",
            "gpu_uuid": qualification.GPU_UUIDS[args.gpu],
            "source_sha256": file_sha(Path(__file__)),
        },
    )
    model.eval()
    draw = pairing.hf_draw(runtime_torch, model, lambda: None)
    hashes = {}
    for index, row in enumerate(rows):
        path = args.output / f"{index:04d}.json"
        capture = _capture_case(
            row,
            tokenizer,
            draw,
            seed=args.seed,
            draws=args.draws,
            settings=settings,
            adapter=adapter_sha,
        )
        evidence._save(path, capture)
        hashes[path.name] = file_sha(path)
        if (index + 1) % 16 == 0 or index + 1 == len(rows):
            print(f"Captured {index + 1}/{len(rows)} evaluation cases", flush=True)
    evidence._save(
        args.output / "receipt.json",
        {
            "status": "complete",
            "manifest_sha256": file_sha(manifest),
            "cases": len(rows),
            "draws_per_case": args.draws,
            "files_sha256": hashes,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "generate"):
        stage = sub.add_parser(name)
        stage.add_argument("input", type=Path)
        stage.add_argument("output", type=Path)
        stage.add_argument("--input-sha256", required=True)
        stage.add_argument(
            "--gpu", type=int, choices=range(len(qualification.GPU_UUIDS)), default=0
        )
        stage.add_argument("--seed", type=int, default=DEFAULT_SEED)
        if name == "train":
            stage.add_argument("--arm", choices=ARMS, required=True)
            stage.add_argument("--steps", type=int, default=MAX_STEPS)
            stage.add_argument("--pairs-per-step", type=int, default=MAX_PAIRS_PER_STEP)
        else:
            stage.add_argument("--draws", type=int, choices=(1, 2, 4), default=2)
            stage.add_argument(
                "--cap", type=int, choices=range(1, CAP + 1), default=CAP, metavar="N"
            )
            stage.add_argument("--checkpoint", type=Path)
            stage.add_argument("--checkpoint-sha256")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("Seed must be in [0, 2**32)")
    train = args.command == "train"
    rows = _rows(args.input, args.input_sha256, train=train)
    if train:
        if (
            not 1 <= args.steps <= MAX_STEPS
            or not 1 <= args.pairs_per_step <= MAX_PAIRS_PER_STEP
            or args.steps * args.pairs_per_step % 2
            or args.steps * args.pairs_per_step > len(rows)
        ):
            parser.error("Invalid step/pair budget for the pinned input; use an even total")
    else:
        if (args.checkpoint is None) != (args.checkpoint_sha256 is None):
            parser.error("Supply both checkpoint directory and checkpoint manifest SHA-256")
        if args.checkpoint is not None:
            args.checkpoint = args.checkpoint.resolve(strict=True)
            checkpoint = _checkpoint(args.checkpoint, args.checkpoint_sha256)
            if {row["case_id"] for row in rows} & set(checkpoint["training"]["training_case_ids"]):
                raise ValueError("Evaluation contains cases used by the checkpoint")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != qualification.GPU_UUIDS[args.gpu]:
        raise ValueError("Expose only the requested physical GPU by its pinned UUID")
    args.output = args.output.resolve()
    with qualification.reserve_device(args.gpu):
        args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
        runtime_torch, model, tokenizer, initial = _runtime(args.output, args.gpu, train)
        if train:
            _train(args, rows, model, tokenizer, initial)
        else:
            _generate(args, rows, runtime_torch, model, tokenizer, initial)


if __name__ == "__main__":
    main()
