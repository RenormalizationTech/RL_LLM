"""Reserved-answer evaluation of pinned Qwen3-14B on SW and normal ordering."""

import argparse
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from cmt_verifier import CompletionInput, MatrixSeriesRequest, OperatorRequest, verify_series
from cmt_verifier.operator_contracts import OperatorProblem
from cmt_verifier.operator_oracle import check_operator_polynomial
from cmt_verifier.operators import (
    operator_grading_request,
    operator_public_prompt,
    operator_reference,
)
from cmt_verifier.schrieffer_wolff import sw_grading_request, sw_public_prompt, sw_reference
from cmt_verifier.sw_contracts import SWProblem
from cmt_verifier.sw_oracle import check_sw_series
from tools import sft_p1_reserved_policy as policy
from tools.eval_sft_p1_rank import _read_pinned, _write
from tools.sft_14b_smoke import REVISION, _base, _digest, _runtime, _snapshot

BATCH = 4
PREFIX_SEED = 325110
TAIL_SEED = 325810
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
ROW_FIELDS = {"family", "group_id", "predicate", "problem", "prompt"}


@dataclass(frozen=True)
class Row:
    family: Literal["sw", "normal_order"]
    group_id: str
    predicate: str
    prompt: str
    request: MatrixSeriesRequest | OperatorRequest


@dataclass(frozen=True)
class Sample:
    prefix: list[int]
    state: str
    inserted: tuple[int, ...] = ()
    tail: tuple[int, ...] = ()

    def tokens(self) -> list[int]:
        return [*self.prefix, *self.inserted, *self.tail]


def prepare_row(raw: Any) -> Row:
    """Bind exact grading privately and require the canonical public prompt."""
    if not isinstance(raw, dict) or raw.keys() != ROW_FIELDS:
        raise ValueError("Unexpected evaluation row fields")
    family, group, predicate = raw["family"], raw["group_id"], raw["predicate"]
    if not isinstance(group, str) or not isinstance(predicate, str) or not predicate.strip():
        raise ValueError("Invalid evaluation group or predicate")
    if not isinstance(raw["problem"], dict):
        raise ValueError("Expected a typed public problem object")
    payload = json.dumps(raw["problem"], allow_nan=False)
    request: MatrixSeriesRequest | OperatorRequest
    if family == "sw":
        problem = SWProblem.model_validate_json(payload)
        prompt = sw_public_prompt(problem)
        if raw["prompt"] != prompt:
            raise ValueError("SW prompt differs from the canonical public prompt")
        reference = sw_reference(problem)
        if not check_sw_series(problem, reference.coefficients).accepted:
            raise ValueError("SW reference failed independent BCH certification")
        ident = problem.problem_id
        request = sw_grading_request(
            problem, reference, request_id=ident, group_id=group, sample_id=ident
        )
        return Row("sw", group, predicate, prompt, request)
    if family == "normal_order":
        operator = OperatorProblem.model_validate_json(payload)
        if operator.task != "normal_order":
            raise ValueError("Only normal-order operator problems are supported")
        prompt = operator_public_prompt(operator)
        if raw["prompt"] != prompt:
            raise ValueError("Normal-order prompt differs from the canonical public prompt")
        operator_ref = operator_reference(operator)
        if not check_operator_polynomial(operator, operator_ref.terms).accepted:
            raise ValueError("Operator reference failed independent ladder certification")
        ident = operator.problem_id
        request = operator_grading_request(
            operator, operator_ref, request_id=ident, group_id=group, sample_id=ident
        )
        return Row("normal_order", group, predicate, prompt, request)
    raise ValueError("Expected family sw or normal_order")


def _thinking_open(ids: list[int], open_id: int, close_id: int) -> bool:
    last = next((token for token in reversed(ids) if token in (open_id, close_id)), None)
    return last == open_id


def _check_generation(ids: list[int], limit: int) -> None:
    if len(ids) > limit or (len(ids) < limit and not any(t in policy.EOS_IDS for t in ids)):
        raise RuntimeError("Generation violates its token budget or ended early without EOS")


def generate_batch(
    torch: Any,
    model: Any,
    prompts: list[list[int]],
    *,
    start: int,
    open_id: int,
    close: list[int],
) -> list[Sample]:
    split = policy.CAP - policy.RESERVE
    prefixes = policy.generate(torch, model, prompts, limit=split, seed=PREFIX_SEED + start)
    samples = []
    for prompt, ids in zip(prompts, prefixes, strict=True):
        _check_generation(ids, split)
        state = policy.branch(ids, open_id, close[0])
        if state == "thinking_unmarked" and _thinking_open(prompt, open_id, close[0]):
            state = "thinking_open"
        samples.append(Sample(ids, state))

    # Use the historical separate tail calls for streams with and without injection.
    for inject in (True, False):
        indices = [
            i
            for i, sample in enumerate(samples)
            if sample.state != "completed" and (sample.state == "thinking_open") == inject
        ]
        if not indices:
            continue
        inserted = tuple(close) if inject else ()
        limit = policy.RESERVE - len(inserted)
        contexts = [prompts[i] + samples[i].prefix + list(inserted) for i in indices]
        tails = policy.generate(torch, model, contexts, limit=limit, seed=TAIL_SEED + start)
        for i, ids in zip(indices, tails, strict=True):
            _check_generation(ids, limit)
            samples[i] = Sample(samples[i].prefix, samples[i].state, inserted, tuple(ids))
    return samples


def grade_completion(
    tokenizer: Any,
    row: Row,
    sample: Sample,
    *,
    open_id: int,
    close_id: int,
    prompt_thinking_open: bool = False,
) -> tuple[dict[str, Any], str]:
    """Grade the visible suffix after thinking and preserve worker status."""
    ids = sample.tokens()
    if len(ids) > policy.CAP:
        raise ValueError("Completion exceeds the reserved-answer cap")
    stop = next((i for i, token in enumerate(ids) if token in policy.EOS_IDS), len(ids))
    capped = stop == len(ids)
    if capped and len(ids) != policy.CAP:
        raise ValueError("A completion without EOS must reach the cap")

    visible_start = 0
    thinking = prompt_thinking_open
    for index, token in enumerate(ids[:stop]):
        if token == open_id:
            thinking = True
        elif token == close_id:
            thinking = False
            visible_start = index + 1
    raw = b""
    if not capped and not thinking:
        raw = tokenizer.decode(
            ids[visible_start:stop], skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).encode()
    grade = verify_series(row.request, CompletionInput(raw=raw, truncated=capped))
    return {
        "group_id": row.group_id,
        "family": row.family,
        "predicate": row.predicate,
        "exact": grade.status == "correct" and not capped,
        "capped": capped,
        "status": grade.status,
        "injected_close": bool(sample.inserted),
    }, (
        "thinking_unclosed"
        if thinking and grade.status == "invalid" and not capped
        else grade.reason
    )


def _write_private(path: Path, evidence: object) -> None:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
        json.dump(evidence, stream, separators=(",", ":"))
        stream.write("\n")


def run(args: argparse.Namespace) -> None:
    raw = _read_pinned(args.manifest, args.manifest_sha256)
    if not isinstance(raw, list) or not raw:
        raise ValueError("Expected a nonempty evaluation manifest list")
    data = [prepare_row(row) for row in raw]
    snapshot = _snapshot(args.snapshot)
    if GPU_UUID.fullmatch(args.gpu) is None:
        raise ValueError("--gpu must be a GPU UUID")
    if os.environ.get("CUDA_VISIBLE_DEVICES", args.gpu) != args.gpu:
        raise ValueError("CUDA_VISIBLE_DEVICES differs from --gpu")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    adapter = args.adapter.resolve(strict=True) if args.adapter else None
    adapter_pins = (
        {
            name: _digest(adapter / name)
            for name in ("adapter_config.json", "adapter_model.safetensors")
        }
        if adapter
        else None
    )
    args.output.mkdir(mode=0o700)
    policy._check_device(args.gpu)
    torch, runtime = _runtime()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    (open_id,) = tokenizer.encode("<think>", add_special_tokens=False)
    (close_id,) = tokenizer.encode("</think>", add_special_tokens=False)
    close = tokenizer.encode("</think>\n\n", add_special_tokens=False)
    if (
        len(close) != 2
        or close[0] != close_id
        or tokenizer.decode(close, skip_special_tokens=False) != "</think>\n\n"
        or (tokenizer.eos_token_id, tokenizer.pad_token_id) != policy.EOS_IDS
    ):
        raise ValueError("Unexpected Qwen3 control tokens")
    model = _base(torch, snapshot)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False)
    model.eval()

    results, evidence = [], []
    for start in range(0, len(data), BATCH):
        batch = data[start : start + BATCH]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": row.prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            for row in batch
        ]
        samples = generate_batch(torch, model, prompts, start=start, open_id=open_id, close=close)
        for row, prompt, sample in zip(batch, prompts, samples, strict=True):
            scored, reason = grade_completion(
                tokenizer,
                row,
                sample,
                open_id=open_id,
                close_id=close_id,
                prompt_thinking_open=_thinking_open(prompt, open_id, close_id),
            )
            results.append(scored)
            evidence.append(
                {
                    "group_id": row.group_id,
                    "family": row.family,
                    "prompt_ids": prompt,
                    "prefix_ids": sample.prefix,
                    "prefix_state": sample.state,
                    "inserted_ids": sample.inserted,
                    "tail_ids": sample.tail,
                    "reason": reason,
                }
            )
    _write_private(
        args.output / "token-evidence.json",
        {
            "manifest_sha256": args.manifest_sha256,
            "model_revision": REVISION,
            "adapter_sha256": adapter_pins,
            "runtime": runtime,
            "gpu_uuid": args.gpu,
            "batch_size": BATCH,
            "prefix_seed_base": PREFIX_SEED,
            "tail_seed_base": TAIL_SEED,
            "cap": policy.CAP,
            "reserve": policy.RESERVE,
            "sampler": policy.SAMPLER,
            "rows": evidence,
        },
    )
    _write(args.output / "rows.json", results)
    print(dict(Counter((row["family"], row["status"], row["capped"]) for row in results)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", required=True, help="UUID of the single selected CUDA device")
    parser.add_argument("--adapter", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
