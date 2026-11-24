"""Score a frozen P1 partition for one Qwen3-14B rank-study arm."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from cmt_verifier import CompletionInput, verify_series
from cmt_verifier.contracts import SeriesRequest
from cmt_verifier.p1_contracts import validate_series
from tools.sft_14b_smoke import REVISION, _base, _parse_example, _runtime, _snapshot

MAX_NEW_TOKENS = 1024
BATCH = 4
HELDOUT_BATCH = 12
LAYER_COUNTS = {"validation": 24, "parameter_test": 48, "structural_test": 40}


def _read_pinned(path: Path, pin: str) -> Any:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f"Dataset SHA-256 mismatch for {path.name}")
    return json.loads(raw)


def _write(path: Path, data: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, indent=2)
        stream.write("\n")


def dataset_rows(root: Path, layer: str, manifest_sha: str) -> tuple[Any, ...]:
    manifest = _read_pinned(root / "COMPLETE.json", manifest_sha)
    names = [f"{layer}-{kind}.json" for kind in ("prompts", "references", "tokens")]
    public, private, token_manifest = (
        _read_pinned(root / name, manifest["files_sha256"][name]) for name in names
    )
    if token_manifest["tokenizer_revision"] != REVISION or token_manifest["partition"] != layer:
        raise ValueError("Incorrect P1 token artifact profile")
    aligned = tuple(zip(public, private, token_manifest["examples"], strict=True))
    if len(aligned) != LAYER_COUNTS[layer]:
        raise ValueError("Incorrect P1 evaluation denominator")
    for prompt, ref, tokens in aligned:
        identity = (prompt["item_id"], prompt["group_id"])
        if any((record["item_id"], record["group_id"]) != identity for record in (ref, tokens)):
            raise ValueError("P1 prompt, reference and token IDs disagree")
    if len({prompt["group_id"] for prompt, *_ in aligned}) != len(aligned):
        raise ValueError("Repeated P1 evaluation group")
    return aligned


def holdout_guard(
    selection: Path, selection_pin: str, manifest_pin: str, adapter: Path | None
) -> float:
    record = _read_pinned(selection, selection_pin)
    if record["dataset_sha256"] != manifest_pin or set(record["ranks"]) != {"8", "32"}:
        raise ValueError("Heldout evaluation requires a frozen selection for both ranks")
    base_losses: list[float] = []
    adapter_loss = None
    for rank, arm in record["ranks"].items():
        path = Path(arm["path"])
        report = _read_pinned(path.parent / "report.json", arm["training_report_sha256"])
        if (
            report["lora"]["r"] != int(rank)
            or report["passes"] != 1
            or report["selection"] != "fixed_final_step"
            or report["updates"] != 96
            or report["adapter_files"] != arm["files_sha256"]
        ):
            raise ValueError("Selected adapter does not match its frozen final-step report")
        for file, expected in arm["files_sha256"].items():
            if hashlib.sha256((path / file).read_bytes()).hexdigest() != expected:
                raise ValueError("Selected adapter hash mismatch")
        base_losses.append(float(report["validation"]["before"]["mean_nll"]))
        if adapter is not None and adapter.resolve() == path.resolve():
            adapter_loss = float(report["validation"]["after"]["mean_nll"])
    if abs(base_losses[0] - base_losses[1]) > 1e-5:
        raise ValueError("The matched arms disagree on fresh base validation loss")
    if adapter is None:
        return base_losses[0]
    if adapter_loss is None:
        raise ValueError("Adapter is outside the frozen heldout selection")
    return adapter_loss


def evaluate(args: argparse.Namespace) -> None:
    expected_loss = None
    if args.layer != "validation":
        if args.selection is None or args.selection_sha256 is None:
            raise ValueError("Provide the frozen two-rank selection before heldout evaluation")
        expected_loss = holdout_guard(
            args.selection, args.selection_sha256, args.dataset_sha256, args.adapter
        )
    if args.output.exists():
        raise ValueError("Evaluation output directory already exists")
    torch, runtime = _runtime()
    from peft import PeftModel
    from transformers import AutoTokenizer

    snapshot = _snapshot(args.snapshot)
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    tokenizer.padding_side = "left"
    model = _base(torch, snapshot)
    if args.adapter is not None:
        model = PeftModel.from_pretrained(
            model, args.adapter, local_files_only=True, is_trainable=False
        )
    model.eval()
    reload_delta = None
    if expected_loss is not None:
        from tools.sft_p1_rank import _read_manifest, _validation_loss

        manifest = _read_pinned(args.dataset / "COMPLETE.json", args.dataset_sha256)
        validation = _read_manifest(
            args.dataset / "validation-tokens.json",
            manifest["files_sha256"]["validation-tokens.json"],
            partition="validation",
        )
        reloaded_nll = _validation_loss(torch, model, validation.rows)["mean_nll"]
        reload_delta = float(reloaded_nll) - expected_loss
        if abs(reload_delta) > 1e-5:
            raise ValueError(
                f"Reloaded validation NLL disagrees with the training report: {reload_delta}"
            )
    rows = dataset_rows(args.dataset, args.layer, args.dataset_sha256)
    args.output.mkdir(mode=0o700)
    results = []
    backend = torch.nn.attention.SDPBackend.MATH
    generation_backends = (
        [backend]
        if args.layer == "validation"
        else [
            torch.nn.attention.SDPBackend.FLASH_ATTENTION,
            torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
        ]
    )
    batch = BATCH if args.layer == "validation" else HELDOUT_BATCH
    for offset in range(0, len(rows), batch):
        chunk = rows[offset : offset + batch]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": public["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for public, _, _ in chunk
        ]
        inputs = tokenizer(prompts, add_special_tokens=False, return_tensors="pt", padding=True).to(
            "cuda:0"
        )
        for idx, (_, _, tokens) in enumerate(chunk):
            row = _parse_example(tokens)
            unpadded = inputs.input_ids[idx][inputs.attention_mask[idx].bool()].tolist()
            if unpadded != list(row.input_ids[: row.prompt_tokens]):
                raise ValueError("Evaluation prompt differs from the training template")

        with torch.inference_mode(), torch.nn.attention.sdpa_kernel(generation_backends):
            generated = (
                model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=MAX_NEW_TOKENS,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )[:, inputs.input_ids.shape[1] :]
                .cpu()
                .tolist()
            )
        for (public, ref, tokens), continuation in zip(chunk, generated, strict=True):
            row = _parse_example(tokens)
            eos = tokenizer.eos_token_id
            stopped = eos in continuation
            suffix = continuation[: continuation.index(eos)] if stopped else continuation
            text = tokenizer.decode(
                suffix, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            request = SeriesRequest(
                request_id=row.item_id,
                problem_id=row.item_id,
                group_id=row.group_id,
                sample_id=row.item_id,
                reference=validate_series_json(ref["coefficients"]),
            )
            grade = verify_series(
                request, CompletionInput(raw=text.encode(), truncated=not stopped)
            )
            if grade.status in {"unknown", "timeout", "error"}:
                raise RuntimeError(f"P1 verifier unavailable for {row.item_id}: {grade.reason}")
            ids = torch.tensor([row.input_ids], device="cuda:0")
            labels = torch.tensor([row.labels], device="cuda:0")
            with torch.inference_mode(), torch.nn.attention.sdpa_kernel(backend):
                nll = model(input_ids=ids, labels=labels, use_cache=False).loss
            if not torch.isfinite(nll).item():
                raise RuntimeError("Non-finite held-out P1 loss")
            results.append(
                {
                    "item_id": row.item_id,
                    "group_id": row.group_id,
                    "predicate": public["predicate"],
                    "grade": grade.status,
                    "reason": grade.reason,
                    "truncated": not stopped,
                    "generated_tokens": len(suffix),
                    "nll": float(nll.item()),
                    "completion": text,
                }
            )
        print(f"{args.layer}: {len(results)}/{len(rows)} evaluated", flush=True)
    _write(args.output / "rows.json", results)
    grades = Counter(row["grade"] for row in results)
    report = {
        "adapter": str(args.adapter) if args.adapter else "base",
        "split": args.layer,
        "dataset_sha256": args.dataset_sha256,
        "items": len(results),
        "grades": dict(grades),
        "truncated": sum(row["truncated"] for row in results),
        "mean_per_item_supervised_nll": sum(row["nll"] for row in results) / len(results),
        "max_new_tokens": MAX_NEW_TOKENS,
        "batch": batch,
        "runtime": runtime,
        "generation_backends": [item.name for item in generation_backends],
        "reloaded_validation_nll_delta": reload_delta,
    }
    _write(args.output / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


def validate_series_json(payload: Any) -> Any:
    from cmt_verifier.contracts import Rational

    return validate_series(tuple(Rational.model_validate(entry) for entry in payload))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer", choices=LAYER_COUNTS, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
