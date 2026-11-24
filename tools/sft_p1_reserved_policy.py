"""Prospective paired native versus reserved-answer decoding on fresh P1 groups."""

import argparse
import math
import os
from collections import Counter
from pathlib import Path

from cmt_rl.dataset_keys import eligibility, leakage_group_id
from cmt_rl.dataset_pool import generate_candidate
from cmt_rl.dataset_protocol import Counts, FamilyCounts, PoolCaps, PoolConfig
from cmt_verifier.p1_contracts import P1Problem
from tools.build_sft_p1_rank import LEGACY_SHA, ORDINARY
from tools.eval_sft_p1_arithmetic import compare
from tools.eval_sft_p1_rank import _read_pinned, _write
from tools.sft_14b_smoke import REVISION, _base, _digest, _runtime, _snapshot
from tools.sft_p1_diversity import _render
from tools.sft_p1_exposure import _check_device, _manifests
from tools.sft_p1_final_reservation import RESERVE
from tools.sft_p1_rank import _validation_loss
from tools.sft_p1_thinking_budget import (
    CAP,
    DIVERSITY,
    EOS_IDS,
    SAMPLER,
    _adapter_report,
    _excluded,
    grade_completion,
)

PREVIOUS = Path("artifacts/sft-p1-thinking-4096-v1")
PREVIOUS_SHA = "f8ee0f6f90a7fa5569dd571d5124f1a23694a38436aae73f83f745a90ac29cb4"
SEED = 21067361
SALT = "p1-reserved-answer-policy-v1"
PREFIX_SEED = 48326883
TAIL_SEED = 67023965
QUOTA = 2
ITEMS = len(ORDINARY) * QUOTA
ARMS = ("native", "reserved")
SOURCES = (
    "tools/sft_p1_reserved_policy.py",
    "tools/sft_p1_thinking_budget.py",
    "tools/sft_p1_final_reservation.py",
    "tools/sft_p1_diversity.py",
    "tools/sft_p1_exposure.py",
    "tools/build_sft_p1_rank.py",
    "tools/eval_sft_p1_arithmetic.py",
    "tools/eval_sft_p1_rank.py",
    "tools/sft_14b_smoke.py",
    "tools/sft_p1_rank.py",
    "src/cmt_rl/dataset_pool.py",
    "src/cmt_rl/dataset_keys.py",
    "src/cmt_rl/p1_worked_solution.py",
    "src/cmt_verifier/worker.py",
    "src/cmt_verifier/rational.py",
)


def freeze(root, snapshot):
    from transformers import AutoTokenizer

    previous = _read_pinned(PREVIOUS / "protocol.json", PREVIOUS_SHA)
    old_prompts = _read_pinned(PREVIOUS / "prompts.json", previous["files_sha256"]["prompts.json"])
    seen = _excluded() | {row["group_id"] for row in old_prompts}
    tokenizer = AutoTokenizer.from_pretrained(
        _snapshot(snapshot), local_files_only=True, trust_remote_code=False
    )
    empty = Counts(train=0, ml_development=0, parameter_test=0, structural_test=0)
    config = PoolConfig(
        seed=SEED,
        salt=SALT,
        pool_caps=PoolCaps(p1=1000, sw=0, normal_order=0),
        counts=FamilyCounts(p1=empty, sw=empty, normal_order=empty),
        exclusion_registry_sha256=LEGACY_SHA,
    )
    counts = Counter()
    prompts, references = [], []
    for index in range(config.pool_caps.p1):
        record = generate_candidate((config, "p1", index))
        if record is None or not isinstance(record.problem, P1Problem):
            continue
        predicate = eligibility(record.problem)
        if predicate not in ORDINARY or counts[predicate] == QUOTA:
            continue
        group = leakage_group_id(record.problem)
        if group in seen:
            continue
        seen.add(group)
        counts[predicate] += 1
        identity, prompt, _, final = _render(tokenizer, (group, record.problem))
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        prompts.append(dict(**identity, predicate=predicate, prompt=prompt, prompt_ids=ids))
        references.append(dict(**identity, coefficients=[v.model_dump() for v in final]))
        if len(prompts) == ITEMS:
            break
    if counts != Counter(dict.fromkeys(ORDINARY, QUOTA)):
        raise ValueError("Fresh reserved-policy test quota shortfall")
    adapter_report = _adapter_report(DIVERSITY / "training/adapter")
    root.mkdir(mode=0o700)
    _write(root / "prompts.json", prompts)
    _write(root / "references.json", references)
    _write(
        root / "protocol.json",
        {
            "model": "unadapted Qwen3-14B",
            "revision": REVISION,
            "data_seed": SEED,
            "data_salt": SALT,
            "items": ITEMS,
            "pairs": list(ARMS),
            "per_ordinary_stratum": QUOTA,
            "previous_screen_sha256": PREVIOUS_SHA,
            "shared_prefix_tokens": CAP - RESERVE,
            "total_generated_region_cap": CAP,
            "reserved_region_tokens_including_native_close": RESERVE,
            "prefix_seed": PREFIX_SEED,
            "tail_seed": TAIL_SEED,
            "sampler": SAMPLER,
            "eos": EOS_IDS,
            "expected_base_validation_nll": adapter_report["validation"]["before"]["mean_nll"],
            "intervention": "Insert the native close only if reasoning is open at the split.",
            "tail_method": "Re-prefill exact token IDs and reset the same seed for both branches.",
            "endpoint": "Paired exact E2 on fresh groups, including invalid or capped outputs.",
            "files_sha256": {
                name: _digest(root / name) for name in ("prompts.json", "references.json")
            },
            "source_sha256": {name: _digest(Path(name)) for name in SOURCES},
        },
    )
    print(_digest(root / "protocol.json"))


def rows(root, protocol):
    prompts, refs = (
        _read_pinned(root / name, protocol["files_sha256"][name])
        for name in ("prompts.json", "references.json")
    )
    paired = list(zip(prompts, refs, strict=True))
    if (
        len(paired) != ITEMS
        or len({p["group_id"] for p, _ in paired}) != ITEMS
        or Counter(p["predicate"] for p, _ in paired) != Counter(dict.fromkeys(ORDINARY, QUOTA))
        or any((p["item_id"], p["group_id"]) != (r["item_id"], r["group_id"]) for p, r in paired)
    ):
        raise ValueError("Frozen P1 test groups do not match")
    return paired


def branch(prefix, open_id, close_id):
    """Classify the generation state at the shared branch point by exact token IDs."""
    if any(token in EOS_IDS for token in prefix):
        return "completed"
    for token in reversed(prefix):
        if token == close_id:
            return "thinking_closed"
        if token == open_id:
            return "thinking_open"
    return "thinking_unmarked"


def generate(torch, model, prefixes, *, limit, seed):
    pad = EOS_IDS[1]
    width = max(map(len, prefixes))
    ids = torch.tensor([[pad] * (width - len(r)) + r for r in prefixes], device="cuda:0")
    mask = torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in prefixes], device="cuda:0")
    backends = [
        torch.nn.attention.SDPBackend.FLASH_ATTENTION,
        torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
    ]
    with torch.inference_mode(), torch.nn.attention.sdpa_kernel(backends):
        torch.manual_seed(seed)
        output = model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=limit,
            use_cache=True,
            pad_token_id=pad,
            eos_token_id=list(EOS_IDS),
            **SAMPLER,
        )
    return output[:, width:].cpu().tolist()


def run(args, protocol):
    _check_device(args.gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("Incorrect CUDA mapping")
    from transformers import AutoTokenizer

    torch, runtime = _runtime()
    snapshot = _snapshot(args.snapshot)
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    (open_id,) = tokenizer.encode("<think>", add_special_tokens=False)
    (close_id,) = tokenizer.encode("</think>", add_special_tokens=False)
    close = tokenizer.encode("</think>\n\n", add_special_tokens=False)
    if (
        len(close) != 2
        or close[0] != close_id
        or tuple((tokenizer.eos_token_id, tokenizer.pad_token_id)) != EOS_IDS
    ):
        raise ValueError("Unexpected template control tokens")
    model = _base(torch, snapshot).eval()
    _, val, _ = _manifests()
    nll = _validation_loss(torch, model, val.rows)["mean_nll"]
    delta = nll - protocol["expected_base_validation_nll"]
    if not math.isfinite(delta) or abs(delta) > 1e-5:
        raise ValueError("Base failed frozen validation-loss parity")
    output = args.root / "samples"
    output.mkdir(mode=0o700)
    data = rows(args.root, protocol)
    prompt_ids = [p["prompt_ids"] for p, _ in data]
    prefix_file = output / "shared-prefixes.json"
    prefixes = generate(torch, model, prompt_ids, limit=CAP - RESERVE, seed=PREFIX_SEED)
    branches = [branch(seq, open_id, close_id) for seq in prefixes]
    _write(prefix_file, {"token_ids": prefixes, "branch": branches, "close_token_ids": close})
    print(f"Shared prefixes complete: {dict(Counter(branches))}", flush=True)
    values = {arm: [list(seq) for seq in prefixes] for arm in ARMS}
    for eligible in (True, False):
        batch = [
            i
            for i, state in enumerate(branches)
            if state != "completed" and (state == "thinking_open") == eligible
        ]
        if not batch:
            continue
        if any(len(prefixes[i]) != CAP - RESERVE for i in batch):
            raise ValueError("Active thinking prefix ended early without EOS")
        contexts = [prompt_ids[i] + prefixes[i] for i in batch]
        native = generate(torch, model, contexts, limit=RESERVE, seed=TAIL_SEED)
        reserved = (
            generate(
                torch,
                model,
                [r + close for r in contexts],
                limit=RESERVE - len(close),
                seed=TAIL_SEED,
            )
            if eligible
            else native
        )
        for i, left, right in zip(batch, native, reserved, strict=True):
            values["native"][i].extend(left)
            values["reserved"][i].extend((close if eligible else []) + right)
    _write(output / "continuation-token-ids.json", values)
    for arm in ARMS:
        result = []
        for i, ((p, r), seq) in enumerate(zip(data, values[arm], strict=True)):
            if seq[: len(prefixes[i])] != prefixes[i] or len(seq) > CAP:
                raise ValueError("Branch did not preserve the prefix and cap")
            grade = grade_completion(tokenizer, p, r, seq)
            grade["prefix_state"] = branches[i]
            grade["injected_close"] = arm == "reserved" and branches[i] == "thinking_open"
            result.append(grade)
        _write(output / f"{arm}-rows.json", result)
    _write(
        output / "report.json",
        {
            "protocol_sha256": args.protocol_sha256,
            "runtime": runtime,
            "validation_nll_delta": delta,
            "branch_counts": dict(Counter(branches)),
            "files_sha256": {
                n: _digest(output / n)
                for n in (
                    "shared-prefixes.json",
                    "continuation-token-ids.json",
                    "native-rows.json",
                    "reserved-rows.json",
                )
            },
        },
    )


def reduce(root, protocol, pin):
    folder = root / "samples"
    report_path = folder / "report.json"
    report = _read_pinned(report_path, _digest(report_path))
    if report["protocol_sha256"] != pin:
        raise ValueError("Result differs from frozen protocol")
    data = rows(root, protocol)
    paired_rows = []
    for arm in ARMS:
        name = f"{arm}-rows.json"
        scored = _read_pinned(folder / name, report["files_sha256"][name])
        if [(row["item_id"], row["group_id"]) for row in scored] != [
            (p["item_id"], p["group_id"]) for p, _ in data
        ]:
            raise ValueError("Result does not cover every frozen item in order")
        paired_rows.append(scored)
    summary = compare(*paired_rows, items=ITEMS)
    summary["native_correct"] = summary.pop("control_correct")
    summary["reserved_correct"] = summary.pop("arithmetic_correct")
    summary["truncated"] = {
        arm: sum(r["truncated"] for r in scored)
        for arm, scored in zip(ARMS, paired_rows, strict=True)
    }
    result_pairs = Counter(
        (left["coefficients_exact"][2], right["coefficients_exact"][2])
        for left, right in zip(*paired_rows, strict=True)
    )
    summary["paired_counts"] = {
        "both_exact": result_pairs[True, True],
        "reserved_only_exact": result_pairs[False, True],
        "native_only_exact": result_pairs[True, False],
        "neither_exact": result_pairs[False, False],
    }
    _write(root / "paired.json", summary)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run", "compare"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--gpu")
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.root, args.snapshot)
        return
    protocol = _read_pinned(args.root / "protocol.json", args.protocol_sha256)
    if any(_digest(Path(n)) != expected for n, expected in protocol["source_sha256"].items()):
        raise ValueError("Frozen reserved-policy source changed")
    if args.stage == "run":
        run(args, protocol)
    else:
        reduce(args.root, protocol, args.protocol_sha256)


if __name__ == "__main__":
    main()
