"""Freeze and materialize the fresh P1 corpus for the matched Qwen3 SFT pilot."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from cmt_rl.dataset_keys import eligibility, leakage_group_id
from cmt_rl.dataset_pool import generate_candidate
from cmt_rl.dataset_protocol import Counts, FamilyCounts, PoolCaps, PoolConfig
from cmt_rl.p1_worked_solution import render_p1_training_example
from cmt_rl.sft_tokens import tokenize_example
from cmt_verifier.p1_contracts import P1Problem, validate_series
from cmt_verifier.p1_oracle import check_energy_series
from cmt_verifier.rational import parse_completion

SEED = 67291343
SALT = "p1-sft-rank-pilot-v1"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
MAX_TOKENS = 4096
LEGACY_SHA = "bd58dc2e2a271e0c793062cd0f585700eeed3032a3b7f7b24ec6ebe4f89cd7ab"
ORDINARY = ("p1_d2", "p1_d3_extreme", "p1_d3_interior", "p1_d4_extreme")
STRUCTURAL = ("p1_cancellation", "p1_d4_interior")
QUOTAS = {
    "train": dict.fromkeys(ORDINARY, 24),
    "validation": dict.fromkeys(ORDINARY, 6),
    "parameter_test": dict.fromkeys(ORDINARY, 12),
    "structural_test": dict.fromkeys(STRUCTURAL, 20),
}
_F = r"(-?\d{1,20}(?:/\d{1,20})?)"
_CHANNEL = re.compile(
    rf"m = (\d) \(([^\n]*?)\): gap_m = \({_F}\) - \({_F}\) = {_F}; "
    rf"\|V\[(\d),(\d)\]\|\^2 = \({_F}\)\^2 \+ \({_F}\)\^2 = {_F}; "
    rf"term = \({_F}\)/\({_F}\) = {_F}\."
)


def audit_channels(problem: P1Problem, answer: str, expected_e2: Fraction) -> None:
    """Check that each printed intermediate agrees with the trusted input."""
    n = problem.target
    seen: dict[int, Fraction] = {}
    for line in answer.splitlines():
        if not line.startswith("m = "):
            continue
        match = _CHANNEL.fullmatch(line)
        if match is None:
            raise ValueError("Malformed P1 worked channel")
        m, i, j = int(match[1]), int(match[6]), int(match[7])
        if m >= problem.dimension or m == n or m in seen or (i, j) != (n, m):
            raise ValueError("Wrong or repeated P1 channel")
        e0, em, gap = map(Fraction, match.group(3, 4, 5))
        real, imag, norm, numerator, denominator, term = map(Fraction, match.groups()[7:])
        h0 = problem.h0_diagonal
        coupling = problem.v[n][m]
        if (
            match[2] != problem.basis[m]
            or (e0, em) != (h0[n].as_fraction(), h0[m].as_fraction())
            or (real, imag) != (coupling.real.as_fraction(), coupling.imag.as_fraction())
            or gap != denominator
            or gap != e0 - em
            or norm != numerator
            or norm != real * real + imag * imag
            or term * gap != norm
            or any(
                str(Fraction(value)) != value
                for value in (*match.group(3, 4, 5), *match.groups()[7:])
            )
        ):
            raise ValueError("Incorrect displayed P1 arithmetic")
        seen[m] = term
    if seen.keys() != set(range(problem.dimension)) - {n} or sum(seen.values()) != expected_e2:
        raise ValueError("Incomplete or inconsistent P1 channel sum")
    terms = " + ".join(f"({seen[m]})" for m in sorted(seen))
    summary = f"Summing the signed contributions, e2 = {terms} = {expected_e2}."
    if answer.splitlines().count(summary) != 1:
        raise ValueError("Incorrect displayed P1 sum")


def _write(path: Path, obj: object) -> str:
    raw = (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


def select(legacy: Path) -> tuple[dict[str, list[tuple[str, str, P1Problem]]], dict[str, int]]:
    raw = legacy.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LEGACY_SHA:
        raise ValueError("Legacy manifest does not match the accepted exclusion pin")
    history = json.loads(raw)
    seen = {
        row["leakage_group_id"]
        for row in history["assignments"] + history["exclusion_registry"]["groups"]
    }
    legacy_keys = len(seen)
    empty = Counts(train=0, ml_development=0, parameter_test=0, structural_test=0)
    config = PoolConfig(
        seed=SEED,
        salt=SALT,
        pool_caps=PoolCaps(p1=1000, sw=0, normal_order=0),
        counts=FamilyCounts(p1=empty, sw=empty, normal_order=empty),
        exclusion_registry_sha256=LEGACY_SHA,
    )
    pools: dict[str, list[tuple[str, str, P1Problem]]] = defaultdict(list)
    stats: Counter[str] = Counter()
    for index in range(config.pool_caps.p1):
        candidate = generate_candidate((config, "p1", index))
        if candidate is None or not isinstance(candidate.problem, P1Problem):
            stats["no_candidate"] += 1
            continue
        problem = candidate.problem
        predicate = eligibility(problem)
        if predicate not in (*ORDINARY, *STRUCTURAL):
            stats["ineligible"] += 1
            continue
        key = leakage_group_id(problem)
        if key in seen:
            stats["overlapping_group"] += 1
            continue
        seen.add(key)
        pools[predicate].append((key, predicate, problem))
    for pool in pools.values():
        pool.sort(key=lambda row: hashlib.sha256(f"{SALT}:assign:{row[0]}".encode()).digest())

    selected: dict[str, list[tuple[str, str, P1Problem]]] = {}
    offset: Counter[str] = Counter()
    for partition, quotas in QUOTAS.items():
        rows = []
        for predicate, count in quotas.items():
            start = offset[predicate]
            rows.extend(pools[predicate][start : start + count])
            offset[predicate] += count
        if len(rows) != sum(quotas.values()):
            sizes = {key: len(pools[key]) for key in (*ORDINARY, *STRUCTURAL)}
            raise ValueError(f"Frozen P1 quota shortfall for {partition}; candidate sizes {sizes}")
        selected[partition] = sorted(
            rows,
            key=lambda row: hashlib.sha256(f"{SALT}:{partition}:order:{row[0]}".encode()).digest(),
        )
    return selected, {"legacy_keys": legacy_keys, **stats}


def build(legacy: Path, snapshot: Path, out: Path) -> dict[str, Any]:
    from transformers import AutoTokenizer

    if snapshot.name != REVISION:
        raise ValueError("Expected the pinned Qwen3-14B tokenizer snapshot")
    selected, stats = select(legacy)
    out.mkdir(mode=0o700)
    allocation_sha = _write(
        out / "allocation.json",
        {
            "seed": SEED,
            "salt": SALT,
            "quotas": QUOTAS,
            "legacy_manifest_sha256": LEGACY_SHA,
            "splits": {
                name: [
                    {"item_id": p.problem_id, "group_id": key, "predicate": pred}
                    for key, pred, p in rows
                ]
                for name, rows in selected.items()
            },
        },
    )
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    files: dict[str, str] = {}
    lengths: dict[str, tuple[int, int]] = {}
    for partition, rows in selected.items():
        public = []
        references = []
        tokenized = []
        sizes = []
        for key, predicate, problem in rows:
            example = render_p1_training_example(problem)
            final = validate_series(parse_completion(example.worked_answer.encode(), False))
            if not check_energy_series(problem, final).accepted:
                raise ValueError("The actual rendered final did not pass the P1 oracle")
            e0, e1, e2 = (value.as_fraction() for value in final)
            audit_channels(problem, example.worked_answer, e2)
            if e0 != problem.h0_diagonal[problem.target].as_fraction() or e1 != (
                problem.v[problem.target][problem.target].real.as_fraction()
            ):
                raise ValueError("Incorrect P1 target coefficients")
            n = problem.target
            expected_initial = (
                f"The target n = {n} ({problem.basis[n]}) has unperturbed energy e0 = {e0}.",
                f"At first order, the target projection gives e1 = V[{n},{n}] = {e1}.",
            )
            if any(
                example.worked_answer.splitlines().count(line) != 1 for line in expected_initial
            ):
                raise ValueError("Incorrect displayed zeroth- or first-order coefficient")
            identity = {"item_id": problem.problem_id, "group_id": key}
            data = tokenize_example(
                tokenizer,
                prompt=example.prompt,
                worked_answer=example.worked_answer,
                max_tokens=MAX_TOKENS,
            )
            sizes.append(len(data.input_ids))
            tokenized.append(dict(**identity, input_ids=data.input_ids, labels=data.labels))
            if partition != "train":
                public.append(dict(**identity, predicate=predicate, prompt=example.prompt))
                references.append(dict(**identity, coefficients=[v.model_dump() for v in final]))
        lengths[partition] = (min(sizes), max(sizes))
        if tokenized:
            name = f"{partition}-tokens.json"
            files[name] = _write(
                out / name,
                dict(
                    schema_version=1,
                    partition=partition,
                    tokenizer_revision=REVISION,
                    examples=tokenized,
                ),
            )
        if public:
            for suffix, payload in (("prompts", public), ("references", references)):
                name = f"{partition}-{suffix}.json"
                files[name] = _write(out / name, payload)
    report = dict(
        allocation_sha256=allocation_sha,
        files_sha256=files,
        counts={part: len(rows) for part, rows in selected.items()},
        token_length_ranges=lengths,
        candidate_accounting=stats,
    )
    _write(out / "COMPLETE.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-manifest", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.legacy_manifest, args.snapshot, args.output), indent=2, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
