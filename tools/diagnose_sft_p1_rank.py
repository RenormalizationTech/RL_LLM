"""Summarize numeric errors in saved P1 outputs without releasing problem text."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

from cmt_verifier.p1_contracts import P1Problem, validate_series
from cmt_verifier.rational import parse_completion
from tools.build_sft_p1_rank import _CHANNEL
from tools.eval_sft_p1_rank import validate_series_json


def diagnose(
    problems: dict[str, P1Problem], refs: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    coefficients: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    first_error: Counter[str] = Counter()
    arithmetic: Counter[str] = Counter()
    if len(rows) != len(problems) or {r["item_id"] for r in rows} != problems.keys():
        raise ValueError("Incomplete P1 diagnostic dataset")
    for row in rows:
        reasons[row["reason"]] += 1
        if row["grade"] not in {"correct", "incorrect"}:
            continue
        item = row["item_id"]
        expected = refs[item]
        model = validate_series(parse_completion(row["completion"].encode(), False))
        coefficients["valid_finals"] += 1
        for index, (left, right) in enumerate(zip(model, expected, strict=True)):
            coefficients[f"e{index}_correct"] += left == right
        p = problems[item]
        n = p.target
        seen: dict[int, Fraction] = {}
        for line in row["completion"].splitlines():
            match = _CHANNEL.fullmatch(line)
            if match is None:
                continue
            m = int(match[1])
            if m in seen or m >= p.dimension or m == n or (int(match[6]), int(match[7])) != (n, m):
                arithmetic["extra_or_misindexed_lines"] += 1
                continue
            e0, em, gap = map(Fraction, match.group(3, 4, 5))
            real, imag, norm, numer, denom, term = map(Fraction, match.groups()[7:])
            target, neighbor = (p.h0_diagonal[i].as_fraction() for i in (n, m))
            v = p.v[n][m]
            source_real, source_imag = v.real.as_fraction(), v.imag.as_fraction()
            source_gap = target - neighbor
            source_norm = source_real**2 + source_imag**2
            checks = (
                ("energy_inputs", (e0, em) != (target, neighbor)),
                ("gap_arithmetic", gap != source_gap),
                ("coupling_inputs", (real, imag) != (source_real, source_imag)),
                ("missing_imaginary_square", imag != 0 and norm == real**2),
                ("norm_arithmetic", norm != source_norm),
                ("quotient_inputs", (numer, denom) != (norm, gap)),
                ("quotient_arithmetic", term * denom != numer),
            )
            first_error[next((name for name, failed in checks if failed), "none")] += 1
            arithmetic["recognized_channels"] += 1
            arithmetic["correct_contributions"] += term * source_gap == source_norm
            arithmetic["correct_printed_quotients"] += bool(denom) and term * denom == numer
            seen[m] = term
        missing = p.dimension - 1 - len(seen)
        first_error["missing_or_unrecognized_channel"] += missing
        if not missing:
            arithmetic["fully_recognized_traces"] += 1
            arithmetic["final_e2_matches_printed_terms"] += model[2].as_fraction() == sum(
                seen.values()
            )
    return {
        "items": len(rows),
        "coefficients": dict(coefficients),
        "grade_reasons": dict(reasons),
        "first_detected_channel_error": dict(first_error),
        "arithmetic": dict(arithmetic),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--evaluation-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    def read(path: Path) -> Any:
        return json.loads(path.read_bytes())

    result = {}
    for layer in ("parameter_test", "structural_test"):
        prompts = read(args.dataset / f"{layer}-prompts.json")
        problems = {
            row["item_id"]: P1Problem.model_validate_json(row["prompt"].splitlines()[1])
            for row in prompts
        }
        references = {
            row["item_id"]: validate_series_json(row["coefficients"])
            for row in read(args.dataset / f"{layer}-references.json")
        }
        result[layer] = {
            arm: diagnose(
                problems, references, read(args.evaluation_root / f"{arm}-{layer}/rows.json")
            )
            for arm in ("base", "rank8", "rank32")
        }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
