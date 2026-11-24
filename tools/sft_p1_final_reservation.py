"""Continue a bounded set of capped P1 traces after inserting the native thinking close."""

import argparse
import os
from collections import Counter
from pathlib import Path

from tools.eval_sft_p1_rank import _read_pinned, _write
from tools.sft_14b_smoke import _base, _digest, _runtime, _snapshot
from tools.sft_p1_exposure import _check_device
from tools.sft_p1_thinking_budget import (
    ARMS,
    BATCH,
    CAP,
    DIVERSITY,
    EOS_IDS,
    SAMPLER,
    _adapter_report,
    _rows,
    grade_completion,
)

RESERVE = 256
SEED = 215194835


def selected_cases(root, protocol):
    data = _rows(root, protocol)
    choices = {}
    for arm in ARMS:
        arm_dir = root / arm
        report_path = arm_dir / "report.json"
        report = _read_pinned(report_path, _digest(report_path))
        rows = _read_pinned(arm_dir / "rows.json", report["rows_sha256"])
        selected = []
        for (prompt, ref), row in zip(data, rows, strict=True):
            if (prompt["item_id"], prompt["group_id"]) != (row["item_id"], row["group_id"]):
                raise ValueError("Diagnostic row differs from frozen source")
            if row["truncated"] and not row["has_thinking_close"]:
                selected.append((prompt, ref, row))
        choices[arm] = selected
    return choices


def run(args, cases):
    from transformers import AutoTokenizer

    _check_device(args.gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("Wrong CUDA mapping")
    torch, runtime = _runtime()
    snapshot = _snapshot(args.snapshot)
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    closure = tokenizer.encode("</think>\n\n", add_special_tokens=False)
    pad = tokenizer.pad_token_id
    if tokenizer.decode(closure, skip_special_tokens=False) != "</think>\n\n" or pad != EOS_IDS[1]:
        raise ValueError("Thinking closure or pad differs from native format")
    model = _base(torch, snapshot)
    adapter = DIVERSITY / "training/adapter"
    if args.arm == "sft":
        from peft import PeftModel

        _adapter_report(adapter)
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False)
    model.eval()
    prefixes, prefix_lengths = [], []
    for prompt, _, row in cases:
        ids = tokenizer.encode(row["completion"], add_special_tokens=False)
        prefix = ids[: CAP - RESERVE]
        prefixes.append([*prompt["prompt_ids"], *prefix, *closure])
        prefix_lengths.append((len(ids), prefix))
    backends = [
        torch.nn.attention.SDPBackend.FLASH_ATTENTION,
        torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
    ]
    tails = []
    for offset in range(0, len(prefixes), BATCH):
        batch = prefixes[offset : offset + BATCH]
        width = max(map(len, batch))
        inputs = torch.tensor([[pad] * (width - len(r)) + r for r in batch], device="cuda:0")
        mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in batch], device="cuda:0")
        with torch.inference_mode(), torch.nn.attention.sdpa_kernel(backends):
            torch.manual_seed(SEED + offset)
            output_ids = model.generate(
                input_ids=inputs,
                attention_mask=mask,
                max_new_tokens=RESERVE - len(closure),
                use_cache=True,
                pad_token_id=pad,
                eos_token_id=list(EOS_IDS),
                **SAMPLER,
            )[:, width:]
            tails.extend(output_ids.cpu().tolist())
        print(f"{args.arm}: {len(tails)}/{len(prefixes)} diagnostic continuations", flush=True)
    rows = []
    for (prompt, ref, original), (text_len, prefix), tail in zip(
        cases, prefix_lengths, tails, strict=True
    ):
        full = [*prefix, *closure, *tail]
        if len(full) > CAP or any(token in EOS_IDS for token in prefix):
            raise ValueError(
                "Diagnostic continuation violates the cap or the source token boundary"
            )
        row = grade_completion(tokenizer, prompt, ref, full)
        row["retokenized_source_length"] = text_len
        row["retained_source_tokens"] = len(prefix)
        row["source_generated_tokens"] = original["generated_tokens"]
        row["injected_close_tokens"] = len(closure)
        rows.append(row)
    output = args.root / "final-reservation"
    _write(output / f"{args.arm}-rows.json", rows)
    _write(
        output / f"{args.arm}-report.json",
        {
            "arm": args.arm,
            "items": len(rows),
            "seed": SEED,
            "maximum_generated_region_tokens": CAP,
            "reserved_region_tokens_including_native_close": RESERVE,
            "scope": "Post hoc continuation from retokenized text. Original token IDs unavailable.",
            "grades": dict(Counter(r["grade"] for r in rows)),
            "exact_e2": sum(r["coefficients_exact"][2] for r in rows),
            "truncated": sum(r["truncated"] for r in rows),
            "protocol_sha256": args.protocol_sha256,
            "runtime": runtime,
            "rows_sha256": _digest(output / f"{args.arm}-rows.json"),
        },
    )
    print(f"{args.arm}: {len(rows)} reserved-final diagnostics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    protocol = _read_pinned(args.root / "protocol.json", args.protocol_sha256)
    cases = selected_cases(args.root, protocol)[args.arm]
    if not cases:
        print(f"{args.arm}: no capped reasoning cases")
        return
    (args.root / "final-reservation").mkdir(mode=0o700, exist_ok=True)
    run(args, cases)


if __name__ == "__main__":
    main()
