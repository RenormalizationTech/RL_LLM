"""Replay exact grading from local token evidence and emit aggregate study results."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer

from cmt_verifier import CompletionInput, verify_series
from tools.eval_sft_p1_rank import _read_pinned, _write
from tools.sft_14b_smoke import _digest, _snapshot
from tools.sft_multifamily_eval import (
    Sample,
    _thinking_open,
    grade_completion,
    prepare_row,
)
from tools.sft_p1_reserved_policy import CAP, EOS_IDS, RESERVE, SAMPLER, branch


def report(root, snapshot, protocol_sha, output):
    pins = {}

    def read(name, expected=None):
        path = root / name
        pins[name] = _digest(path)
        return _read_pinned(path, expected or pins[name])

    protocol = read("protocol.json", protocol_sha)
    files = protocol["files_sha256"]
    for name, pin in files.items():
        if _digest(root / name) != pin:
            raise ValueError(f"Changed frozen file {name}")
    tokenizer = AutoTokenizer.from_pretrained(_snapshot(snapshot), local_files_only=True)
    (open_id,) = tokenizer.encode("<think>", add_special_tokens=False)
    close = tokenizer.encode("</think>\n\n", add_special_tokens=False)

    def replay(run, split, adapter=None):
        data = read(f"{split}.json", files[f"{split}.json"])
        if len(data) != 16 or len({r["group_id"] for r in data}) != 16:
            raise ValueError("Expected 16 distinct evaluation groups")
        evidence = read(f"{run}/token-evidence.json")
        scores = read(f"{run}/rows.json")
        if (
            evidence["manifest_sha256"] != files[f"{split}.json"]
            or evidence["model_revision"] != protocol["revision"]
            or evidence["adapter_sha256"] != adapter
            or evidence["sampler"] != SAMPLER
        ):
            raise ValueError("Run identity mismatch")
        for raw, saved, result in zip(data, evidence["rows"], scores, strict=True):
            row = prepare_row(raw)
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": row.prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            sample = Sample(
                saved["prefix_ids"],
                saved["prefix_state"],
                tuple(saved["inserted_ids"]),
                tuple(saved["tail_ids"]),
            )
            state = branch(sample.prefix, open_id, close[0])
            thinking = _thinking_open(prompt, open_id, close[0])
            if state == "thinking_unmarked" and thinking:
                state = "thinking_open"
            insert = close if state == "thinking_open" else []
            if (
                row.group_id != saved["group_id"]
                or prompt != saved["prompt_ids"]
                or state != sample.state
                or list(sample.inserted) != insert
                or len(sample.prefix) > CAP - RESERVE
                or (state != "completed" and len(sample.prefix) != CAP - RESERVE)
                or (state == "completed" and sample.tail)
            ):
                raise ValueError("Invalid reserved continuation evidence")
            actual, reason = grade_completion(
                tokenizer,
                row,
                sample,
                open_id=open_id,
                close_id=close[0],
                prompt_thinking_open=thinking,
            )
            if (
                actual != result
                or reason != saved["reason"]
                or actual["status"] in ("error", "timeout", "unknown")
            ):
                raise ValueError("Unavailable or irreproducible grade")
            sequence = sample.tokens()
            end = next((i for i, tok in enumerate(sequence) if tok in EOS_IDS), len(sequence))
            end_thinking = next((i for i, tok in enumerate(sequence[:end]) if tok == close[0]), end)
            result.update(prefix_state=state, tokens_before_first_close=end_thinking, reason=reason)
            if row.family == "sw" and actual["status"] in ("correct", "incorrect"):
                start = max(
                    (i + 1 for i, t in enumerate(sequence[:end]) if t == close[0]), default=0
                )
                visible = tokenizer.decode(
                    sequence[start:end],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                grade = verify_series(
                    row.request, CompletionInput(raw=visible.encode(), truncated=False)
                )
                if grade.status != actual["status"] or not grade.coefficient_checks:
                    raise ValueError("SW component regrade disagrees with full-final score")
                result["order_exact"] = [
                    all(grade.coefficient_checks[i : i + 4]) for i in (0, 4, 8)
                ]
        return {r["group_id"]: r for r in scores}

    def counts(rows):
        totals = dict(
            groups=len(rows),
            exact=sum(r["exact"] for r in rows),
            capped=sum(r["capped"] for r in rows),
            injected=sum(r["injected_close"] for r in rows),
            status=dict(Counter(r["status"] for r in rows)),
            reasons=dict(Counter(r["reason"] for r in rows)),
            prefix_states=dict(Counter(r["prefix_state"] for r in rows)),
            mean_tokens_before_first_close=mean(r["tokens_before_first_close"] for r in rows),
        )

        if rows[0]["family"] == "sw":
            totals["exact_matrix_by_order_all_groups"] = [
                sum(r.get("order_exact", [False] * 3)[i] for r in rows) for i in range(3)
            ]
        return totals

    screen = replay("screen-base", "screen")
    families = ("normal_order", "sw")
    overview = {f: counts([r for r in screen.values() if r["family"] == f]) for f in families}
    result = dict(screen=overview, protocol_sha256=protocol_sha, files_sha256=pins)
    if min(v["exact"] for v in overview.values()) <= 6:
        training = read("training/report.json")
        if (
            training["train"]["sha256"] != files["train-tokens.json"]
            or training["validation"]["sha256"] != files["validation-tokens.json"]
            or training["updates"] != 64
            or training["lora"]["r"] != 8
        ):
            raise ValueError("Training differs from frozen recipe")
        base = replay("test-base", "test")
        sft = replay("test-sft", "test", training["adapter_files"])
        loss = read("test-loss.json")
        if set(base) != set(sft) or any(set(loss[arm]) != set(base) for arm in ("base", "sft")):
            raise ValueError("Unpaired groups")
        result["training"] = {
            k: training[k]
            for k in ("updates", "trainable_parameters", "adapter_files", "validation")
        }
        result["independent_test"] = {}
        for family in families:
            ids = [g for g, r in base.items() if r["family"] == family]
            result["independent_test"][family] = dict(
                base=counts([base[g] for g in ids]),
                sft=counts([sft[g] for g in ids]),
                gains=sum(sft[g]["exact"] and not base[g]["exact"] for g in ids),
                losses=sum(base[g]["exact"] and not sft[g]["exact"] for g in ids),
                paired_status_counts=dict(
                    Counter(base[g]["status"] + "_to_" + sft[g]["status"] for g in ids)
                ),
                mean_paired_nll_delta=mean(loss["sft"][g] - loss["base"][g] for g in ids),
            )
    result["source_sha256"] = {
        name: _digest(Path(name))
        for name in (
            "tools/build_sft_multifamily.py",
            "tools/sft_multifamily_eval.py",
            "tools/sft_multifamily_comparison.py",
            "tools/report_sft_multifamily.py",
            "tools/sft_p1_reserved_policy.py",
            "tools/sft_p1_rank.py",
            "tools/sft_14b_smoke.py",
        )
    }
    _write(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "snapshot", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    report(args.root, args.snapshot, args.protocol_sha256, args.output)
