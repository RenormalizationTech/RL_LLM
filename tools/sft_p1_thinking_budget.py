"""Run an unassisted, matched 4,096-token P1 comparison of base and SFT."""

import argparse
import math
import os
from collections import Counter
from pathlib import Path

from cmt_rl.dataset_keys import eligibility, leakage_group_id
from cmt_rl.dataset_pool import generate_candidate
from cmt_rl.dataset_protocol import Counts, FamilyCounts, PoolCaps, PoolConfig
from cmt_verifier import CompletionInput, verify_series
from cmt_verifier.contracts import SeriesRequest
from cmt_verifier.p1_contracts import P1Problem, validate_series
from cmt_verifier.rational import parse_completion
from tools.build_sft_p1_rank import LEGACY_SHA, ORDINARY
from tools.eval_sft_p1_arithmetic import compare
from tools.eval_sft_p1_rank import _read_pinned, _write, validate_series_json
from tools.sft_14b_smoke import REVISION, _base, _digest, _runtime, _snapshot
from tools.sft_p1_diversity import EXPOSURE, EXPOSURE_SHA, _old, _render
from tools.sft_p1_exposure import (
    LEGACY,
    RANK_ALLOCATION,
    RANK_ALLOCATION_SHA,
    _check_device,
    _manifests,
)
from tools.sft_p1_rank import _validation_loss

DIVERSITY = Path("artifacts/sft-p1-diversity-v1")
DIVERSITY_SHA = "c68d1fed409664ca5c623461e4af06cc4e504d59b729c98d8568adc99fc24137"
ADAPTER_REPORT = "31858f624177a25cd9b23d3664854d4b14ccd05271b7858996c7a005679fc336"
THINKING = Path("artifacts/sft-p1-thinking-v1")
THINKING_SHA = "28a46700da6d689deb72bfb37fbc96660c869af4c814f89a3f25111e0caeff69"
ARMS = ("base", "sft")
CAP = 4096
BATCH = 8
QUOTA = 4
ITEMS = len(ORDINARY) * QUOTA
SEED = 397615436
SAMPLING_SEED = 12056147
SALT = "p1-unassisted-thinking-4096-v1"
EOS_IDS = (151645, 151643)
SAMPLER = {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20}
SOURCES = (
    "tools/sft_p1_thinking_budget.py",
    "tools/eval_sft_p1_arithmetic.py",
    "tools/eval_sft_p1_rank.py",
    "tools/sft_14b_smoke.py",
    "tools/sft_p1_rank.py",
    "tools/sft_p1_diversity.py",
    "tools/sft_p1_exposure.py",
    "tools/build_sft_p1_rank.py",
    "src/cmt_rl/dataset_pool.py",
    "src/cmt_rl/dataset_keys.py",
    "src/cmt_rl/p1_worked_solution.py",
    "src/cmt_verifier/rational.py",
    "src/cmt_verifier/worker.py",
)


def _excluded() -> set[str]:
    allocation, _ = _old()
    rank = _read_pinned(RANK_ALLOCATION, RANK_ALLOCATION_SHA)
    legacy = _read_pinned(LEGACY, LEGACY_SHA)
    seen = {
        row["leakage_group_id"]
        for row in legacy["assignments"] + legacy["exclusion_registry"]["groups"]
    }
    for inventory in (allocation, rank):
        seen.update(row["group_id"] for split in inventory["splits"].values() for row in split)
    for root, pin, names in (
        (EXPOSURE, EXPOSURE_SHA, ("test-prompts.json",)),
        (DIVERSITY, DIVERSITY_SHA, ("test-prompts.json", "train-tokens.json")),
        (THINKING, THINKING_SHA, ("thinking-prompts.json",)),
    ):
        study = _read_pinned(root / "protocol.json", pin)
        for name in names:
            data = _read_pinned(root / name, study["files_sha256"][name])
            rows = data["examples"] if name == "train-tokens.json" else data
            seen.update(row["group_id"] for row in rows)
    return seen


def freeze(root, snapshot):
    from transformers import AutoTokenizer

    adapter = DIVERSITY / "training/adapter"
    _adapter_report(adapter)
    tokenizer = AutoTokenizer.from_pretrained(
        _snapshot(snapshot), local_files_only=True, trust_remote_code=False
    )
    seen = _excluded()
    empty = Counts(train=0, ml_development=0, parameter_test=0, structural_test=0)
    config = PoolConfig(
        seed=SEED,
        salt=SALT,
        pool_caps=PoolCaps(p1=1000, sw=0, normal_order=0),
        counts=FamilyCounts(p1=empty, sw=empty, normal_order=empty),
        exclusion_registry_sha256=LEGACY_SHA,
    )
    counts = Counter()
    prompts, refs = [], []
    for index in range(config.pool_caps.p1):
        row = generate_candidate((config, "p1", index))
        if row is None or not isinstance(row.problem, P1Problem):
            continue
        predicate = eligibility(row.problem)
        if predicate not in ORDINARY or counts[predicate] == QUOTA:
            continue
        group = leakage_group_id(row.problem)
        if group in seen:
            continue
        seen.add(group)
        counts[predicate] += 1
        identity, prompt, _, final = _render(tokenizer, (group, row.problem))
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        prompts.append(dict(**identity, predicate=predicate, prompt=prompt, prompt_ids=ids))
        refs.append(dict(**identity, coefficients=[v.model_dump() for v in final]))
        if len(refs) == ITEMS:
            break
    if len(refs) != ITEMS or counts != Counter(dict.fromkeys(ORDINARY, QUOTA)):
        raise ValueError("Fresh test quota shortfall")
    root.mkdir(mode=0o700)
    _write(root / "prompts.json", prompts)
    _write(root / "references.json", refs)
    _write(
        root / "protocol.json",
        {
            "model_revision": REVISION,
            "adapter_training_sha256": ADAPTER_REPORT,
            "seed": SEED,
            "salt": SALT,
            "items": ITEMS,
            "per_ordinary_stratum": QUOTA,
            "generate": {
                "thinking": True,
                "max_new_tokens": CAP,
                "batch_size": BATCH,
                "eos_ids": EOS_IDS,
                "sampling_seed_by_batch": [
                    SAMPLING_SEED + start for start in range(0, ITEMS, BATCH)
                ],
                **SAMPLER,
            },
            "primary": "exact E2 in the model final on all groups, including truncated and invalid",
            "exclusion_protocol_sha256": [EXPOSURE_SHA, DIVERSITY_SHA, THINKING_SHA],
            "files_sha256": {n: _digest(root / n) for n in ("prompts.json", "references.json")},
            "source_sha256": {n: _digest(Path(n)) for n in SOURCES},
        },
    )
    print(_digest(root / "protocol.json"))


def _adapter_report(adapter):
    report = _read_pinned(adapter.parent / "report.json", ADAPTER_REPORT)
    if report["model_revision"] != REVISION or any(
        _digest(adapter / name) != pin for name, pin in report["adapter_files"].items()
    ):
        raise ValueError("Adapter differs from frozen distinct checkpoint")
    return report


def _rows(root, protocol):
    prompts, refs = (
        _read_pinned(root / n, protocol["files_sha256"][n])
        for n in ("prompts.json", "references.json")
    )
    rows = list(zip(prompts, refs, strict=True))
    if (
        len(rows) != ITEMS
        or len({p["group_id"] for p, _ in rows}) != ITEMS
        or any((p["item_id"], p["group_id"]) != (r["item_id"], r["group_id"]) for p, r in rows)
    ):
        raise ValueError("Frozen test identity mismatch")
    return rows


def _repeated_span(tokens, width=50):
    """Flag any exact span appearing at least three times without overlapping."""
    seen = {}
    for i in range(len(tokens) - width + 1):
        key = tuple(tokens[i : i + width])
        count, previous = seen.get(key, (0, -width))
        if i - previous >= width:
            if count == 2:
                return True
            seen[key] = (count + 1, i)
    return False


def grade_completion(tokenizer, prompt, ref, output):
    stop_index = next((i for i, token in enumerate(output) if token in EOS_IDS), len(output))
    stopped = stop_index < len(output)
    tokens = output[:stop_index]
    completion = tokenizer.decode(
        tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    expected = validate_series_json(ref["coefficients"])
    ident = prompt["item_id"]
    request = SeriesRequest(
        request_id=ident,
        problem_id=ident,
        group_id=prompt["group_id"],
        sample_id=ident,
        reference=expected,
    )
    raw = completion.encode()
    grade = verify_series(request, CompletionInput(raw=raw, truncated=not stopped))
    if grade.status not in {"correct", "incorrect", "invalid"}:
        raise RuntimeError(f"Verifier unavailable on {ident}: {grade.status} {grade.reason}")
    exact = [False] * 3
    if grade.status in {"correct", "incorrect"}:
        actual = validate_series(parse_completion(raw, False))
        exact = [a == b for a, b in zip(actual, expected, strict=True)]
    return {
        "item_id": ident,
        "group_id": prompt["group_id"],
        "predicate": prompt["predicate"],
        "grade": grade.status,
        "reason": grade.reason,
        "truncated": not stopped,
        "coefficients_exact": exact,
        "generated_tokens": len(tokens),
        "repeat_50_tokens_three_times": not stopped and _repeated_span(tokens),
        "has_thinking_close": "</think>" in completion,
        "has_final_close": "</final>" in completion,
        "completion": completion,
    }


def run(args, protocol):
    _check_device(args.gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("CUDA mapping does not match reserved project device")
    output_dir = args.root / args.stage
    output_dir.mkdir(mode=0o700)
    torch, runtime = _runtime()
    from transformers import AutoTokenizer

    snapshot = _snapshot(args.snapshot)
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    model = _base(torch, snapshot)
    adapter = DIVERSITY / "training/adapter"
    report = _adapter_report(adapter)
    expected_nll = report["validation"]["before"]["mean_nll"]
    if args.stage == "sft":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False)
        expected_nll = report["validation"]["after"]["mean_nll"]
    model.eval()
    _, val, _ = _manifests()
    nll = _validation_loss(torch, model, val.rows)["mean_nll"]
    delta = nll - expected_nll
    if not math.isfinite(delta) or abs(delta) > 1e-5:
        raise ValueError(f"{args.stage} failed validation-loss parity: {delta}")
    rows = _rows(args.root, protocol)
    results = []
    pad = tokenizer.pad_token_id
    if tokenizer.eos_token_id != EOS_IDS[0] or pad != EOS_IDS[1]:
        raise ValueError("Tokenizer EOS or pad differs from frozen profile")
    backends = [
        torch.nn.attention.SDPBackend.FLASH_ATTENTION,
        torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
    ]
    for start in range(0, ITEMS, BATCH):
        batch = rows[start : start + BATCH]
        prompts = [p["prompt_ids"] for p, _ in batch]
        width = max(map(len, prompts))
        ids = torch.tensor([[pad] * (width - len(row)) + row for row in prompts], device="cuda:0")
        mask = torch.tensor(
            [[0] * (width - len(row)) + [1] * len(row) for row in prompts], device="cuda:0"
        )
        with torch.inference_mode(), torch.nn.attention.sdpa_kernel(backends):
            torch.manual_seed(SAMPLING_SEED + start)
            tokens = (
                model.generate(
                    input_ids=ids,
                    attention_mask=mask,
                    max_new_tokens=CAP,
                    **SAMPLER,
                    use_cache=True,
                    pad_token_id=pad,
                    eos_token_id=list(EOS_IDS),
                )[:, width:]
                .cpu()
                .tolist()
            )
        scored = [
            grade_completion(tokenizer, p, r, seq)
            for (p, r), seq in zip(batch, tokens, strict=True)
        ]
        _write(output_dir / f"batch-{start:04d}.json", scored)
        results.extend(scored)
        print(f"{args.stage}: {len(results)}/{ITEMS} evaluated", flush=True)
    _write(output_dir / "rows.json", results)
    _write(
        output_dir / "report.json",
        {
            "arm": args.stage,
            "protocol_sha256": args.protocol_sha256,
            "validation_nll_delta": delta,
            "runtime": runtime,
            "grades": dict(Counter(r["grade"] for r in results)),
            "truncated": sum(r["truncated"] for r in results),
            "exact_e2": sum(r["coefficients_exact"][2] for r in results),
            "rows_sha256": _digest(output_dir / "rows.json"),
        },
    )


def reduce(root, protocol, pin):
    identity = [(p["item_id"], p["group_id"]) for p, _ in _rows(root, protocol)]
    arms = []
    for label in ARMS:
        path = root / label
        report_path = path / "report.json"
        ref = _read_pinned(report_path, _digest(report_path))
        rows = _read_pinned(path / "rows.json", ref["rows_sha256"])
        if (
            ref["arm"] != label
            or ref["protocol_sha256"] != pin
            or [(r["item_id"], r["group_id"]) for r in rows] != identity
        ):
            raise ValueError("Result is not bound to the frozen study")
        arms.append(rows)
    summary = compare(*arms, items=ITEMS)
    summary["base_correct"] = summary.pop("control_correct")
    summary["sft_correct"] = summary.pop("arithmetic_correct")
    _write(root / "paired.json", summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", *ARMS, "compare"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--gpu")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.root, args.snapshot)
        return
    protocol = _read_pinned(args.root / "protocol.json", args.protocol_sha256)
    if any(_digest(Path(n)) != digest for n, digest in protocol["source_sha256"].items()):
        raise ValueError("Frozen study source changed")
    if args.stage == "compare":
        reduce(args.root, protocol, args.protocol_sha256)
    else:
        run(args, protocol)


if __name__ == "__main__":
    main()
