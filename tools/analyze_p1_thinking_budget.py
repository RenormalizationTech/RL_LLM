"""Summarize failure stages for the frozen Qwen3 P1 thinking-budget screen."""

import argparse
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

from tools.eval_sft_p1_rank import _read_pinned, _write, validate_series_json
from tools.sft_14b_smoke import _digest
from tools.sft_p1_thinking_budget import ARMS, _rows

SLASH_FRACTION = re.compile(r"(?<![\d./])(-?\d{1,20})\s*/\s*(\d{1,20})(?![\d./])")
LATEX_FRACTION = re.compile(r"(-?)\s*\\(?:d|t)?frac\{(-?\d{1,20})\}\{(\d{1,20})\}")


def failure_bin(row):
    if row["truncated"]:
        if row["has_thinking_close"]:
            return "capped_after_thinking"
        if row["repeat_50_tokens_three_times"]:
            return "capped_in_thinking_with_exact_repeat"
        return "capped_in_thinking_without_exact_repeat"
    if row["grade"] == "invalid":
        return "completed_invalid"
    if not row["coefficients_exact"][2]:
        return "completed_inexact_e2"
    return "completed_exact_e2"


def has_matching_fraction(completion, e2):
    """Flag exact fraction literals in thinking, without attributing their role."""
    thinking = completion.split("</think>", 1)[0].split("<final>", 1)[0]
    for n, d in SLASH_FRACTION.findall(thinking):
        if int(d) and Fraction(int(n), int(d)) == e2:
            return True
    for sign, n, d in LATEX_FRACTION.findall(thinking):
        if int(d) and Fraction((-1 if sign else 1) * int(n), int(d)) == e2:
            return True
    return False


def analyze(root, protocol_sha256):
    protocol = _read_pinned(root / "protocol.json", protocol_sha256)
    data = _rows(root, protocol)
    stats = {}
    for arm in ARMS:
        path = root / arm
        report_path = path / "report.json"
        report = _read_pinned(report_path, _digest(report_path))
        if report["protocol_sha256"] != protocol_sha256:
            raise ValueError("Arm report differs from diagnostic input")
        rows = _read_pinned(path / "rows.json", report["rows_sha256"])
        classes, appearances, strata = Counter(), Counter(), {}
        for (p, r), row in zip(data, rows, strict=True):
            if (p["item_id"], p["group_id"]) != (row["item_id"], row["group_id"]):
                raise ValueError("Diagnostic item differs from frozen input")
            kind = failure_bin(row)
            classes[kind] += 1
            strata.setdefault(p["predicate"], Counter())[kind] += 1
            e2 = validate_series_json(r["coefficients"])[2].as_fraction()
            appearances[kind] += has_matching_fraction(row["completion"], e2)
        if report["exact_e2"] != classes["completed_exact_e2"]:
            raise ValueError("Diagnostic changed the primary denominator")
        stats[arm] = {
            "outcome_counts": dict(classes),
            "matching_exact_fraction_literal_in_thinking": dict(appearances),
            "per_stratum_outcome_counts": {k: dict(v) for k, v in strata.items()},
            "generated_tokens_median": median(row["generated_tokens"] for row in rows),
            "truncated_with_finished_final_tag": sum(
                row["truncated"] and row["has_final_close"] for row in rows
            ),
        }
    _write(root / "diagnostic.json", stats)
    print(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    analyze(args.root, args.protocol_sha256)


if __name__ == "__main__":
    main()
