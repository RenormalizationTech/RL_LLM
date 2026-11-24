"""Evaluate the frozen trace-style comparison on the same fresh P1 prompts."""

import argparse
import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cmt_rl.sft_eval import Judgment, Outcome, summarize_paired
from cmt_verifier import CompletionInput, verify_series
from cmt_verifier.contracts import SeriesRequest
from cmt_verifier.p1_contracts import P1Problem, validate_series
from cmt_verifier.rational import parse_completion
from tools.check_sft_p1_arithmetic import score_channels
from tools.eval_sft_p1_rank import _read_pinned, _write, validate_series_json
from tools.sft_14b_smoke import _base, _runtime, _snapshot
from tools.sft_p1_rank import _read_manifest, _validation_loss

BATCH_SIZE = 8
MAX_NEW_TOKENS = 768
STYLES = ("control", "arithmetic")


def _dataset(args: argparse.Namespace) -> tuple[dict[str, Any], list[tuple[Any, Any]]]:
    manifest = _read_pinned(args.dataset / "COMPLETE.json", args.dataset_sha256)
    files = manifest["files_sha256"]
    rows = list(
        zip(
            *(
                _read_pinned(args.dataset / name, files[name])
                for name in ("test-prompts.json", "test-references.json")
            ),
            strict=True,
        )
    )
    if len(rows) != 32 or len({row[0]["group_id"] for row in rows}) != 32:
        raise ValueError("Targeted P1 test denominator or group identity mismatch")
    if any((p["item_id"], p["group_id"]) != (r["item_id"], r["group_id"]) for p, r in rows):
        raise ValueError("Targeted P1 prompt and reference identities disagree")
    return manifest, rows


def _selected(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    record = _read_pinned(args.selection, args.selection_sha256)
    if record["dataset_sha256"] != args.dataset_sha256 or set(record["arms"]) != set(STYLES):
        raise ValueError("Both final trace-style adapters must be frozen before evaluation")
    logs = {}
    manifest = _read_pinned(args.dataset / "COMPLETE.json", args.dataset_sha256)
    for style, entry in record["arms"].items():
        path = Path(entry["path"])
        report = _read_pinned(path.parent / "report.json", entry["training_sha256"])
        logs[style] = (path, report)
        if report["updates"] != 64 or report["lora"]["r"] != 8 or report["passes"] != 1:
            raise ValueError("The adapter does not match the frozen targeted P1 recipe")
        for partition in ("train", "validation"):
            pin = manifest["files_sha256"][f"{style}-{partition}-tokens.json"]
            if report[partition]["sha256"] != pin:
                raise ValueError("Targeted P1 training used a different corpus")
        if report["selection"] != "fixed_final_step":
            raise ValueError("Expected the final adapter from each arm")
        for name, pin in report["adapter_files"].items():
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != pin:
                raise ValueError("Targeted P1 adapter digest mismatch")
    if logs["control"][1]["base_sha256"] != logs["arithmetic"][1]["base_sha256"]:
        raise ValueError("Base weights differ between the trace arms")
    return logs[args.style]


def evaluate(args: argparse.Namespace) -> None:
    path, training = _selected(args)
    manifest = _read_pinned(args.dataset / "COMPLETE.json", args.dataset_sha256)
    validation_name = f"{args.style}-validation-tokens.json"
    evaluate_adapter(
        args,
        path,
        training,
        args.dataset / validation_name,
        manifest["files_sha256"][validation_name],
        lambda: _dataset(args)[1],
        label=args.style,
    )


def evaluate_adapter(
    args: argparse.Namespace,
    path: Path,
    training: dict[str, Any],
    validation_path: Path,
    validation_sha256: str,
    load_test: Callable[[], list[tuple[Any, Any]]],
    *,
    label: str,
) -> None:
    if args.output.exists():
        raise ValueError("Targeted P1 output directory already exists")
    torch, runtime = _runtime()
    from peft import PeftModel
    from transformers import AutoTokenizer

    snapshot = _snapshot(args.snapshot)
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    model = PeftModel.from_pretrained(
        _base(torch, snapshot), path, local_files_only=True, is_trainable=False
    )
    model.eval()
    validation = _read_manifest(
        validation_path,
        validation_sha256,
        partition="validation",
    )
    loss = _validation_loss(torch, model, validation.rows)["mean_nll"]
    reload_delta = float(loss) - training["validation"]["after"]["mean_nll"]
    if not math.isfinite(reload_delta) or abs(reload_delta) > 1e-5:
        raise ValueError("Fresh targeted P1 adapter failed validation-loss parity")
    data = load_test()
    args.output.mkdir(mode=0o700)
    results = []
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id
    backends = [
        torch.nn.attention.SDPBackend.FLASH_ATTENTION,
        torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
    ]
    for start in range(0, len(data), BATCH_SIZE):
        batch = data[start : start + BATCH_SIZE]
        prompts = [row[0]["prompt_ids"] for row in batch]
        width = max(map(len, prompts))
        ids = torch.tensor([[pad] * (width - len(row)) + row for row in prompts], device="cuda:0")
        mask = torch.tensor(
            [[0] * (width - len(row)) + [1] * len(row) for row in prompts], device="cuda:0"
        )
        with torch.inference_mode(), torch.nn.attention.sdpa_kernel(backends):
            completions = (
                model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    do_sample=False,
                    max_new_tokens=MAX_NEW_TOKENS,
                    use_cache=True,
                    pad_token_id=pad,
                    eos_token_id=eos,
                )[:, width:]
                .cpu()
                .tolist()
            )
        for (p, ref), output in zip(batch, completions, strict=True):
            stop = eos in output
            tokens = output[: output.index(eos)] if stop else output
            completion = tokenizer.decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            expected = validate_series_json(ref["coefficients"])
            request = SeriesRequest(
                request_id=p["item_id"],
                problem_id=p["item_id"],
                group_id=p["group_id"],
                sample_id=p["item_id"],
                reference=expected,
            )
            raw = completion.encode()
            grade = verify_series(request, CompletionInput(raw=raw, truncated=not stop))
            if grade.status in {"unknown", "timeout", "error"}:
                raise RuntimeError(f"Targeted P1 verifier unavailable: {grade.reason}")
            coeff_exact = [False, False, False]
            if grade.status in {"correct", "incorrect"}:
                actual = validate_series(parse_completion(raw, False))
                coeff_exact = [a == b for a, b in zip(actual, expected, strict=True)]
            problem = P1Problem.model_validate_json(p["prompt"].splitlines()[1])
            results.append(
                {
                    "item_id": p["item_id"],
                    "group_id": p["group_id"],
                    "predicate": p["predicate"],
                    "grade": grade.status,
                    "reason": grade.reason,
                    "truncated": not stop,
                    "coefficients_exact": coeff_exact,
                    "generated_tokens": len(tokens),
                    "channels": score_channels(problem, completion, args.style),
                    "completion": completion,
                }
            )
        print(f"{label}: {len(results)}/{len(data)} evaluated", flush=True)
    _write(args.output / "rows.json", results)
    channels = Counter()
    for row in results:
        channels.update(row["channels"])
    report = {
        "style": label,
        "items": len(results),
        "grades": dict(Counter(r["grade"] for r in results)),
        "e2_correct": sum(r["coefficients_exact"][2] for r in results),
        "channels": dict(channels),
        "truncated": sum(r["truncated"] for r in results),
        "reload_nll_delta": reload_delta,
        "dataset_sha256": args.dataset_sha256,
        "selection_sha256": args.selection_sha256,
        "max_new_tokens": MAX_NEW_TOKENS,
        "batch_size": BATCH_SIZE,
        "runtime": runtime,
    }
    _write(args.output / "report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


def compare(
    control: list[dict[str, Any]], alternative: list[dict[str, Any]], *, items: int = 32
) -> dict[str, Any]:
    expected = {row["item_id"]: row["group_id"] for row in control}
    if len(expected) != items or len(set(expected.values())) != items:
        raise ValueError("Targeted P1 result denominator or uniqueness mismatch")

    def judgments(rows: list[dict[str, Any]]) -> list[Judgment]:
        outcomes = []
        for row in rows:
            outcome: Outcome
            if row["truncated"]:
                outcome = "truncated"
            elif row["grade"] == "invalid":
                outcome = "malformed"
            else:
                outcome = "correct" if row["coefficients_exact"][2] else "incorrect"
            outcomes.append(Judgment(row["item_id"], row["group_id"], outcome))
        return outcomes

    summary = summarize_paired(judgments(control), judgments(alternative), expected_groups=expected)
    discordant = summary.resolved_gains + summary.resolved_losses
    tail = sum(
        math.comb(discordant, k)
        for k in range(min(summary.resolved_gains, summary.resolved_losses) + 1)
    )
    return {
        "endpoint": "exact second-order energy coefficient, all frozen items in denominator",
        "items": summary.items,
        "control_correct": summary.before["correct"],
        "arithmetic_correct": summary.after["correct"],
        "paired_gains": summary.resolved_gains,
        "paired_losses": summary.resolved_losses,
        "exact_e2_difference": summary.accuracy_difference_bounds[0],
        "exact_mcnemar_two_sided_p": min(1.0, 2 * tail / (2**discordant)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--style", choices=STYLES, required=True)
    for name in ("snapshot", "dataset", "selection", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--selection-sha256", required=True)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
