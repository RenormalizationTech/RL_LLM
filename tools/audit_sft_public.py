"""Inventory pinned public SFT sources and flag prompt pairs for grouping review."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from typing import NamedTuple

CM_SOURCE_SHA = "84104d21c93769d8f7af152874d31439ce2c7ce427349edcd8c811970d7ed526"
CMT_SOURCE_SHA = "52d029110dc8d315b3af5be3cff7e526f564365f0f8f4ae24dd4c93e539955b4"
PROMPT_TOKEN = re.compile(r"\\[a-z]+|\w+|[^\w\s]", re.UNICODE)
LATEX_FORMAT = re.compile(r"\\(?:left|right)\b|\\[,;!:]")


@dataclass(frozen=True)
class Prompt:
    item_id: int
    tokens: tuple[str, ...]
    trigrams: frozenset[tuple[str, ...]]

    @classmethod
    def from_text(cls, item_id: int, text: str, *, normalize_latex: bool = False) -> "Prompt":
        normalized = unicodedata.normalize("NFKC", text).casefold()
        if normalize_latex:
            normalized = LATEX_FORMAT.sub("", normalized)
            normalized = normalized.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
        tokens = tuple(
            "<number>" if normalize_latex and token.isdecimal() else token
            for token in PROMPT_TOKEN.findall(normalized)
        )
        if not tokens:
            raise ValueError(f"Empty normalized prompt for item {item_id}")
        trigrams = frozenset(zip(tokens, tokens[1:], tokens[2:], strict=False))
        return cls(item_id, tokens, trigrams)


class Pair(NamedTuple):
    left_id: int
    right_id: int
    normalized_exact: bool
    shared_trigrams: int
    jaccard: float
    containment: float


def candidate_pair(left: Prompt, right: Prompt, *, looser: bool = False) -> Pair | None:
    exact = left.tokens == right.tokens
    shared = len(left.trigrams & right.trigrams)
    union = len(left.trigrams) + len(right.trigrams) - shared
    smaller = min(len(left.trigrams), len(right.trigrams))
    # The sensitivity pass lowers both thresholds while keeping the minimum shared evidence.
    jaccard_percent, containment_percent = (20, 35) if looser else (25, 50)
    misses_jaccard = 100 * shared < jaccard_percent * union
    misses_containment = 100 * shared < containment_percent * smaller
    if not exact and (shared < 12 or (misses_jaccard and misses_containment)):
        return None
    return Pair(
        left.item_id,
        right.item_id,
        exact,
        shared,
        round(shared / union, 6) if union else 0.0,
        round(shared / smaller, 6) if smaller else 0.0,
    )


def read_pinned(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Source SHA-256 mismatch for {path.name}")
    return raw


def connected_groups(ids: list[int], pairs: list[Pair], selected: set[int]) -> list[list[int]]:
    parents = {item_id: item_id for item_id in ids}

    def root(item_id: int) -> int:
        while item_id != parents[item_id]:
            parents[item_id] = parents[parents[item_id]]
            item_id = parents[item_id]
        return item_id

    for pair in pairs:
        first, second = sorted((root(pair.left_id), root(pair.right_id)))
        parents[second] = first

    groups: dict[int, list[int]] = defaultdict(list)
    for item_id in sorted(selected):
        groups[root(item_id)].append(item_id)
    return sorted(groups.values())


def audit_sources(candidate_raw: bytes, benchmark_raw: bytes) -> dict[str, object]:
    candidate_rows = json.loads(candidate_raw)
    benchmark_rows = [json.loads(line) for line in benchmark_raw.splitlines()]
    cm_rows = sorted(candidate_rows, key=lambda row: row["id"])
    cmt_rows = sorted(benchmark_rows, key=lambda row: row["index"])
    if len(cm_rows) != 520 or len({row["id"] for row in cm_rows}) != len(cm_rows):
        raise ValueError("Unexpected size or duplicate IDs in CMPhysBench source")
    if len(cmt_rows) != 50 or len({row["index"] for row in cmt_rows}) != len(cmt_rows):
        raise ValueError("Unexpected size or duplicate IDs in CMT-Benchmark source")

    worked = {row["id"] for row in cm_rows if row["answer"].strip()}
    finals = {
        row["id"]
        for row in cm_rows
        if row["final_answer"] and all(value.strip() for value in row["final_answer"])
    }
    labeled_ids = worked & finals
    labeled = [row for row in cm_rows if row["id"] in labeled_ids]
    candidates = [Prompt.from_text(row["id"], row["question"]) for row in cm_rows]
    external = [Prompt.from_text(row["index"], row["prompt"]) for row in cmt_rows]
    sensitivity_candidates = [
        Prompt.from_text(row["id"], row["question"], normalize_latex=True) for row in cm_rows
    ]
    sensitivity_external = [
        Prompt.from_text(row["index"], row["prompt"], normalize_latex=True) for row in cmt_rows
    ]

    within_pairs = [
        pair
        for left, right in combinations(candidates, 2)
        if (pair := candidate_pair(left, right)) is not None
    ]
    within_keys = {(pair.left_id, pair.right_id) for pair in within_pairs}
    within_sensitivity = [
        pair
        for left, right in combinations(sensitivity_candidates, 2)
        if (left.item_id, right.item_id) not in within_keys
        and (pair := candidate_pair(left, right)) is not None
    ]
    provisional_groups = connected_groups(
        [prompt.item_id for prompt in candidates], within_pairs + within_sensitivity, labeled_ids
    )
    return {
        "schema_version": 4,
        "comparison": {
            "normalization": "NFKC, casefold, LaTeX commands/words/punctuation, set trigrams",
            "candidate_rule": (
                "normalized exact, or shared >= 12 and (Jaccard >= .25 or containment >= .50)"
            ),
            "cross_sensitivity_rule": (
                "also normalize LaTeX sizing and spacing and mask integer tokens; normalized "
                "exact, or shared >= 12 and (Jaccard >= .20 or containment >= .35)"
            ),
            "within_sensitivity_rule": (
                "same thresholds as the main pass with LaTeX normalization and integer masking"
            ),
            "scope": "all 520 CMPhysBench prompts, including unlabeled links, and all CMT prompts",
            "interpretation": (
                "Candidates require review. Absence of a flag cannot establish non-overlap."
            ),
        },
        "source_sha256": {
            "CMPhysBench.json": hashlib.sha256(candidate_raw).hexdigest(),
            "cmt_data.jsonl": hashlib.sha256(benchmark_raw).hexdigest(),
        },
        "cmphysbench": {
            "rows": len(cm_rows),
            "worked_answers": len(worked),
            "final_answers": len(finals),
            "labeled_intersection": len(labeled),
            "labeled_by_type": dict(Counter(row["answer_type"] for row in labeled)),
            "labeled_by_topic": dict(Counter(row["topic"] for row in labeled)),
            "labeled_by_final_arity": dict(Counter(len(row["final_answer"]) for row in labeled)),
            "source_fields": sorted({key for row in cm_rows for key in row}),
        },
        "cmt_benchmark_rows": len(cmt_rows),
        "within_candidates": [pair._asdict() for pair in within_pairs],
        "within_sensitivity_additions": [pair._asdict() for pair in within_sensitivity],
        "within_labeled_pair_count": sum(
            pair.left_id in labeled_ids and pair.right_id in labeled_ids for pair in within_pairs
        ),
        "provisional_labeled_groups": provisional_groups,
        "cross_candidates": [
            {key: value for key, value in pair._asdict().items() if key != "right_id"}
            for left, right in product(candidates, external)
            if (pair := candidate_pair(left, right)) is not None
        ],
        "cross_sensitivity_candidates": [
            {key: value for key, value in pair._asdict().items() if key != "right_id"}
            for left, right in product(sensitivity_candidates, sensitivity_external)
            if (pair := candidate_pair(left, right, looser=True)) is not None
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_sources(
        read_pinned(args.source_dir / "CMPhysBench.json", CM_SOURCE_SHA),
        read_pinned(args.source_dir / "cmt_data.jsonl", CMT_SOURCE_SHA),
    )
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
