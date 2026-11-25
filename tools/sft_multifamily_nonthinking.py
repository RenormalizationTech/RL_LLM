"""Freeze fresh ordinary problems, run the two frozen arms and replay exact scores."""

import argparse
import os
import random
from collections import Counter
from pathlib import Path

from cmt_rl.dataset_keys import leakage_group_id
from cmt_rl.dataset_pool import generate_candidate
from cmt_rl.dataset_protocol import Counts, FamilyCounts, PoolCaps, PoolConfig
from cmt_verifier import CompletionInput, verify_series
from cmt_verifier.operators import operator_public_prompt
from cmt_verifier.schrieffer_wolff import sw_public_prompt
from tools.build_sft_multifamily import LEGACY, LEGACY_SHA, STRATA, stratum
from tools.eval_sft_p1_rank import _read_pinned, _write
from tools.sft_14b_smoke import REVISION, _base, _digest, _runtime, _snapshot
from tools.sft_multifamily_eval import BATCH, _check_generation, prepare_row
from tools.sft_p1_reserved_policy import CAP, EOS_IDS, SAMPLER, _check_device, generate

PRIOR = Path("artifacts/sft-multifamily-v1")
RECEIPT = Path("results/reviews/student14b_SFT_multifamily_pilot_v1.json")
RECEIPT_SHA = "145799b065da9322ff5db1e5e44b23c7c501d757878473331f0bca611244876c"
DATA_SEED = 9281363
DRAW_SEED = 325111


def freeze(root):
    prior = _read_pinned(RECEIPT, RECEIPT_SHA)
    protocol = _read_pinned(PRIOR / "protocol.json", prior["protocol_sha256"])
    legacy = _read_pinned(LEGACY, LEGACY_SHA)
    seen = {
        r["leakage_group_id"]
        for r in legacy["assignments"] + legacy["exclusion_registry"]["groups"]
    }
    for split in ("screen", "train", "validation", "test"):
        name = f"{split}.json"
        seen.update(
            r["group_id"] for r in _read_pinned(PRIOR / name, protocol["files_sha256"][name])
        )
    excluded = len(seen)
    empty = Counts(train=0, ml_development=0, parameter_test=0, structural_test=0)
    config = PoolConfig(
        seed=DATA_SEED,
        salt="sft-nonthinking-closeout-v1",
        pool_caps=PoolCaps(p1=0, sw=1000, normal_order=1000),
        counts=FamilyCounts(p1=empty, sw=empty, normal_order=empty),
        exclusion_registry_sha256=LEGACY_SHA,
    )
    rows = []
    for family, labels in STRATA.items():
        counts = Counter()
        for i in range(getattr(config.pool_caps, family)):
            candidate = generate_candidate((config, family, i))
            if candidate is None:
                continue
            p = candidate.problem
            key = stratum(family, p)
            group = leakage_group_id(p)
            if key not in labels or counts[key] == 8 or group in seen:
                continue
            seen.add(group)
            counts[key] += 1
            prompt = sw_public_prompt(p) if family == "sw" else operator_public_prompt(p)
            row = dict(
                group_id=group,
                predicate=key,
                family=family,
                prompt=prompt,
                problem=p.model_dump(mode="json"),
            )
            prepare_row(row)
            rows.append(row)
            if sum(counts.values()) == 16:
                break
        if sum(counts.values()) != 16:
            raise ValueError("Insufficient fresh groups")
    random.Random(DATA_SEED).shuffle(rows)
    root.mkdir(mode=0o700)
    _write(root / "groups.json", rows)
    _write(
        root / "protocol.json",
        dict(
            groups_sha256=_digest(root / "groups.json"),
            excluded_groups=excluded,
            previous_receipt_sha256=RECEIPT_SHA,
            model_revision=REVISION,
            adapter_files=prior["training"]["adapter_files"],
            data_seed=DATA_SEED,
            draw_seed=DRAW_SEED,
            batch=BATCH,
            sampler=SAMPLER,
            cap=CAP,
            thinking=False,
            arms=["base", "sft"],
            primary=(
                "paired whole-final exact by family; SW exact matrices by order over all groups"
            ),
        ),
    )


def prompt_ids(tokenizer, row):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": row.prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not tokenizer.decode(ids).endswith("<think>\n\n</think>\n\n"):
        raise ValueError("Expected the closed non-thinking template")
    return ids


def run(root, rows, protocol, tokenizer, snapshot, gpu, arm):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to the project GPU UUID")
    _check_device(gpu)
    torch, runtime = _runtime()
    model = _base(torch, snapshot)
    if arm == "sft":
        from peft import PeftModel

        adapter = PRIOR / "training/adapter"
        if any(_digest(adapter / n) != pin for n, pin in protocol["adapter_files"].items()):
            raise ValueError("Adapter differs from the frozen checkpoint")
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
    model.eval()
    out = root / arm
    out.mkdir(mode=0o700)
    for start in range(0, len(rows), BATCH):
        batch = rows[start : start + BATCH]
        prompts = [prompt_ids(tokenizer, r) for r in batch]
        tokens = generate(torch, model, prompts, limit=CAP, seed=DRAW_SEED + start)
        evidence = []
        for row, prompt, seq in zip(batch, prompts, tokens, strict=True):
            _check_generation(seq, CAP)
            evidence.append(dict(group_id=row.group_id, prompt_ids=prompt, output_ids=seq))
        _write(out / f"{start}.json", evidence)
        print(f"{arm}: {start + len(batch)}/{len(rows)}", flush=True)
    _write(
        out / "run.json",
        dict(
            arm=arm,
            protocol_sha256=_digest(root / "protocol.json"),
            gpu=gpu,
            runtime=runtime,
            batches={f"{s}.json": _digest(out / f"{s}.json") for s in range(0, len(rows), BATCH)},
        ),
    )


def reduce(root, rows, protocol, tokenizer, output):
    open_id, close_id = tokenizer.convert_tokens_to_ids(["<think>", "</think>"])
    arms = {}
    pins = {}
    for arm in protocol["arms"]:
        out = root / arm
        pins[arm] = _digest(out / "run.json")
        run_info = _read_pinned(out / "run.json", pins[arm])
        if run_info["arm"] != arm or run_info["protocol_sha256"] != _digest(root / "protocol.json"):
            raise ValueError("Wrong arm or protocol")
        values = []
        for start in range(0, len(rows), BATCH):
            name = f"{start}.json"
            batch = _read_pinned(out / name, run_info["batches"][name])
            for row, data in zip(rows[start : start + BATCH], batch, strict=True):
                if (
                    row.group_id != data["group_id"]
                    or prompt_ids(tokenizer, row) != data["prompt_ids"]
                ):
                    raise ValueError("Evidence misalignment")
                ids = data["output_ids"]
                _check_generation(ids, CAP)
                stop = next((i for i, t in enumerate(ids) if t in EOS_IDS), len(ids))
                capped = stop == len(ids)
                # If the model reopens thinking, only its visible final suffix is eligible.
                last_open = max((i for i, t in enumerate(ids[:stop]) if t == open_id), default=-1)
                last_close = max((i for i, t in enumerate(ids[:stop]) if t == close_id), default=-1)
                start_visible = stop if last_open > last_close else last_close + 1
                raw = tokenizer.decode(
                    ids[start_visible:stop],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                grade = verify_series(
                    row.request, CompletionInput(raw=raw.encode(), truncated=capped)
                )
                if grade.status not in ("correct", "invalid", "incorrect"):
                    raise ValueError(f"Unavailable grade {grade.status}")
                values.append((grade, capped))
        arms[arm] = values
    results = {}
    for family in STRATA:
        group_indices = [i for i, r in enumerate(rows) if r.family == family]
        summary = {}
        for arm, scores in arms.items():
            subset = [scores[i] for i in group_indices]
            summary[arm] = dict(
                groups=len(subset),
                statuses=dict(Counter(g.status for g, _ in subset)),
                exact=sum(g.status == "correct" for g, _ in subset),
                capped=sum(cap for _, cap in subset),
            )
            if family == "sw":
                summary[arm]["fully_exact_matrix_by_order"] = [
                    sum(
                        bool(g.coefficient_checks) and all(g.coefficient_checks[j : j + 4])
                        for g, _ in subset
                    )
                    for j in (0, 4, 8)
                ]
        summary["paired_transitions"] = dict(
            Counter(
                arms["base"][i][0].status + "_to_" + arms["sft"][i][0].status for i in group_indices
            )
        )
        results[family] = summary
    _write(
        output,
        dict(
            protocol=protocol,
            protocol_sha256=_digest(root / "protocol.json"),
            runner_sha256=_digest(Path(__file__)),
            run_sha256=pins,
            results=results,
        ),
    )


if __name__ == "__main__":
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("freeze", "base", "sft", "report"):
        stage = stages.add_parser(name)
        stage.add_argument("--root", required=True, type=Path)
        if name != "freeze":
            stage.add_argument("--snapshot", required=True, type=Path)
            stage.add_argument("--protocol-sha256", required=True)
        if name in ("base", "sft"):
            stage.add_argument("--gpu", required=True)
        if name == "report":
            stage.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze(args.root)
    else:
        protocol = _read_pinned(args.root / "protocol.json", args.protocol_sha256)
        data = _read_pinned(args.root / "groups.json", protocol["groups_sha256"])
        rows = [prepare_row(r) for r in data]
        snapshot = _snapshot(args.snapshot)
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        if args.stage == "report":
            reduce(args.root, rows, protocol, tokenizer, args.output)
        else:
            run(args.root, rows, protocol, tokenizer, snapshot, args.gpu, args.stage)
