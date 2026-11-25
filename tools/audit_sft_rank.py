"""Screen CMPhysBench references before rank-study allocation, without releasing text."""

import argparse
import hashlib
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

from tools.audit_sft_public import CM_SOURCE_SHA, Prompt, candidate_pair, read_pinned

CONTEXT_MARKERS = {
    "prior_problem": re.compile(
        r"\b(?:previous|preceding|earlier|last)\s+(?:problem|exercise|example|question|section)\b"
        r"|\b(?:from|using|as in)\s+part\s*\(?[a-d]\)?\b",
        re.IGNORECASE,
    ),
    "visual_reference": re.compile(
        r"\b(?:see|shown in|illustrated in|depicted in|refer to)\s+(?:the\s+)?"
        r"(?:fig(?:ure)?\b|table\b|diagram\b|plot\b)"
        r"|\b(?:figure|diagram|plot|table)\s+(?:below|above|on the right|on the left)\b",
        re.IGNORECASE,
    ),
    "external_formula": re.compile(
        r"\b(?:given in|as in|using|from)\s+(?:the\s+)?(?:eq(?:uation)?\.?|formula)\s*\(\d",
        re.IGNORECASE,
    ),
}


def context_flags(text: str) -> list[str]:
    return [name for name, pattern in CONTEXT_MARKERS.items() if pattern.search(text)]


def related_reference_pairs(rows: list[dict[str, Any]]) -> list[dict[str, object]]:
    """Find supplemental near-neighbors using the same lexical screen on worked text."""
    worked = {
        row["id"]: Prompt.from_text(row["id"], row["answer"], normalize_latex=True) for row in rows
    }
    signals = []
    for left_id, right_id in combinations(sorted(worked), 2):
        match = candidate_pair(worked[left_id], worked[right_id])
        if match is not None:
            signals.append(match._asdict())
    return signals


def audit(raw: bytes) -> dict[str, object]:
    rows = [
        row for row in json.loads(raw) if row["answer"].strip() and len(row["final_answer"]) == 1
    ]
    if len(rows) != 100 or len({row["id"] for row in rows}) != 100:
        raise ValueError("Unexpected labeled CMPhysBench source shape")
    rows.sort(key=lambda row: row["id"])
    flags = []
    for row in rows:
        prompt = context_flags(row["question"])
        worked = context_flags(row["answer"])
        if prompt or worked:
            flags.append({"id": row["id"], "prompt": prompt, "worked_answer": worked})
    return {
        "schema_version": 1,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "scope": "Pre-allocation reference triage. No partition labels, reference text or grades.",
        "labeled_rows": len(rows),
        "prompt_context_flag_counts": dict(
            Counter(flag for row in flags for flag in row["prompt"])
        ),
        "worked_context_flag_counts": dict(
            Counter(flag for row in flags for flag in row["worked_answer"])
        ),
        "context_candidates": flags,
        "worked_answer_pair_candidates": related_reference_pairs(rows),
        "confirmed_train_relationships": [[51, 52], [90, 91]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cmphysbench", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(read_pinned(args.cmphysbench, CM_SOURCE_SHA))
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
