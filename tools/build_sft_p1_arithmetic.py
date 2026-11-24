"""Build a fresh matched P1 corpus with two supervised trace styles."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from cmt_rl.dataset_keys import eligibility, leakage_group_id
from cmt_rl.dataset_pool import generate_candidate
from cmt_rl.dataset_protocol import Counts, FamilyCounts, PoolCaps, PoolConfig
from cmt_rl.p1_worked_solution import render_p1_training_example
from cmt_rl.sft_tokens import IGNORE_LABEL, tokenize_example
from cmt_verifier.p1_contracts import P1Problem, validate_series
from cmt_verifier.p1_oracle import check_energy_series
from cmt_verifier.rational import parse_completion
from tools.build_sft_p1_rank import (
    LEGACY_SHA,
    MAX_TOKENS,
    ORDINARY,
    REVISION,
    _write,
    audit_channels,
)

SEED = 418673019
SALT = "p1-sft-arithmetic-study-v1"
PREVIOUS_ALLOCATION_SHA = "58ff4f40a8987c60d838bca0660f818b41544912ea81e04803fca55767663114"
COUNTS = {"train": 16, "validation": 3, "test": 8}
STYLES = ("control", "arithmetic")


def _read(path: Path, pin: str) -> Any:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f"P1 exclusion pin mismatch for {path.name}")
    return json.loads(raw)


def select(legacy: Path, previous: Path) -> dict[str, list[tuple[str, str, P1Problem]]]:
    history = _read(legacy, LEGACY_SHA)
    old = _read(previous, PREVIOUS_ALLOCATION_SHA)
    seen = {
        row["leakage_group_id"]
        for row in history["assignments"] + history["exclusion_registry"]["groups"]
    } | {row["group_id"] for rows in old["splits"].values() for row in rows}
    empty = Counts(train=0, ml_development=0, parameter_test=0, structural_test=0)
    config = PoolConfig(
        seed=SEED,
        salt=SALT,
        pool_caps=PoolCaps(p1=1000, sw=0, normal_order=0),
        counts=FamilyCounts(p1=empty, sw=empty, normal_order=empty),
        exclusion_registry_sha256=LEGACY_SHA,
    )
    candidates: dict[str, list[tuple[str, str, P1Problem]]] = defaultdict(list)
    for index in range(config.pool_caps.p1):
        row = generate_candidate((config, "p1", index))
        if row is None or not isinstance(row.problem, P1Problem):
            continue
        pred = eligibility(row.problem)
        if pred is None or pred not in ORDINARY:
            continue
        group = leakage_group_id(row.problem)
        if group not in seen:
            candidates[pred].append((group, pred, row.problem))
            seen.add(group)
    for rows in candidates.values():
        rows.sort(key=lambda row: hashlib.sha256(f"{SALT}:candidate:{row[0]}".encode()).digest())
    result = {}
    offset = 0
    for split, count in COUNTS.items():
        rows = [row for pred in ORDINARY for row in candidates[pred][offset : offset + count]]
        if len(rows) != count * len(ORDINARY):
            raise ValueError(f"Fresh P1 arithmetic quota shortfall in {split}")
        result[split] = sorted(
            rows, key=lambda row: hashlib.sha256(f"{SALT}:{split}:{row[0]}".encode()).digest()
        )
        offset += count
    return result


def build(legacy: Path, previous: Path, snapshot: Path, out: Path) -> dict[str, Any]:
    from transformers import AutoTokenizer

    from cmt_rl.p1_arithmetic_worked_solution import render_p1_arithmetic_training_example
    from tools.check_sft_p1_arithmetic import audit_p1_arithmetic_trace, score_channels

    if snapshot.name != REVISION:
        raise ValueError("Expected the pinned Qwen3 tokenizer")
    selected = select(legacy, previous)
    out.mkdir(mode=0o700)
    files = {
        "allocation.json": _write(
            out / "allocation.json",
            {
                "seed": SEED,
                "salt": SALT,
                "per_stratum_quotas": COUNTS,
                "legacy_sha256": LEGACY_SHA,
                "previous_allocation_sha256": PREVIOUS_ALLOCATION_SHA,
                "splits": {
                    name: [
                        {"item_id": p.problem_id, "group_id": g, "predicate": pred}
                        for g, pred, p in rows
                    ]
                    for name, rows in selected.items()
                },
            },
        ),
    }
    token_totals: dict[str, dict[str, int]] = {}
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    for split, rows in selected.items():
        styles: dict[str, list[dict[str, Any]]] = {name: [] for name in STYLES}
        token_totals[split] = dict.fromkeys(STYLES, 0)
        public, private = [], []
        for g, pred, problem in rows:
            control = render_p1_training_example(problem)
            alternative = render_p1_arithmetic_training_example(problem)
            e0 = validate_series(parse_completion(control.worked_answer.encode(), False))
            e1 = validate_series(parse_completion(alternative.worked_answer.encode(), False))
            if (
                control.prompt != alternative.prompt
                or e0 != e1
                or not check_energy_series(problem, e0).accepted
            ):
                raise ValueError("Matched P1 trace styles disagree on source problem or final")
            audit_channels(problem, control.worked_answer, e0[2].as_fraction())
            audit_p1_arithmetic_trace(problem, alternative.worked_answer, e1)
            identity = {"item_id": problem.problem_id, "group_id": g}
            prefix_ids = None
            for style, example in zip(STYLES, (control, alternative), strict=True):
                channel_score = score_channels(problem, example.worked_answer, style)
                if set(channel_score.values()) != {problem.dimension - 1}:
                    raise ValueError("A targeted trace reference failed joint channel scoring")
                tokens = tokenize_example(
                    tokenizer,
                    prompt=example.prompt,
                    worked_answer=example.worked_answer,
                    max_tokens=MAX_TOKENS,
                )
                prefix_count = next(
                    i for i, label in enumerate(tokens.labels) if label != IGNORE_LABEL
                )
                prefix = tokens.input_ids[:prefix_count]
                if prefix_ids is not None and prefix != prefix_ids:
                    raise ValueError("Matched P1 prompt tokens differ")
                prefix_ids = prefix
                token_totals[split][style] += len(tokens.labels) - prefix_count
                if split != "test":
                    styles[style].append(
                        dict(**identity, input_ids=tokens.input_ids, labels=tokens.labels)
                    )
            if split == "test":
                public.append(
                    dict(**identity, predicate=pred, prompt=control.prompt, prompt_ids=prefix_ids)
                )
                private.append(dict(**identity, coefficients=[value.model_dump() for value in e0]))
        if split == "test":
            files["test-prompts.json"] = _write(out / "test-prompts.json", public)
            files["test-references.json"] = _write(out / "test-references.json", private)
        else:
            for style, records in styles.items():
                name = f"{style}-{split}-tokens.json"
                files[name] = _write(
                    out / name,
                    dict(
                        schema_version=1,
                        partition=split,
                        tokenizer_revision=REVISION,
                        examples=records,
                    ),
                )
    report = dict(
        files_sha256=files,
        counts={p: len(v) for p, v in selected.items()},
        supervised_tokens=token_totals,
    )
    _write(out / "COMPLETE.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("legacy", "previous", "snapshot", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.legacy, args.previous, args.snapshot, args.output), indent=2))


if __name__ == "__main__":
    main()
