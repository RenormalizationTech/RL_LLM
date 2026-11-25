"""Report paired accuracy and supervised loss for the frozen P1 rank experiment."""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from cmt_rl.sft_eval import Judgment, Outcome, summarize_paired


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _grade(row: dict[str, Any]) -> Outcome:
    if row["truncated"]:
        return "truncated"
    match row["grade"]:
        case "correct":
            return "correct"
        case "incorrect":
            return "incorrect"
        case "invalid":
            return "malformed"
        case _:
            raise ValueError("Unknown grade or incomplete evaluation")


def compare(
    left: list[dict[str, Any]], right: list[dict[str, Any]], expected: dict[str, str]
) -> dict[str, Any]:
    a = [Judgment(row["item_id"], row["group_id"], _grade(row)) for row in left]
    b = [Judgment(row["item_id"], row["group_id"], _grade(row)) for row in right]
    paired = summarize_paired(a, b, expected_groups=expected)
    if paired.groups != paired.items:
        raise ValueError("This P1 pilot requires one example per leakage group")
    indexed_left = {row["item_id"]: row["nll"] for row in left}
    indexed_right = {row["item_id"]: row["nll"] for row in right}
    if not all(math.isfinite(x) for x in (*indexed_left.values(), *indexed_right.values())):
        raise ValueError("Non-finite loss in rank report")
    delta = np.asarray([indexed_right[key] - indexed_left[key] for key in sorted(expected)])
    rng = np.random.default_rng(20261123)
    draws = rng.integers(0, len(delta), size=(10000, len(delta)))
    interval = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist()
    gains, losses = paired.resolved_gains, paired.resolved_losses
    discordant = gains + losses
    p_value = min(
        1.0,
        2 * sum(math.comb(discordant, i) for i in range(min(gains, losses) + 1)) / 2**discordant,
    )
    return {
        "items": paired.items,
        "before": paired.before,
        "after": paired.after,
        "correct_gains": gains,
        "correct_losses": losses,
        "accuracy_difference": (gains - losses) / paired.items,
        "mcnemar_exact_p_descriptive": p_value,
        "supervised_nll_difference": float(delta.mean()),
        "supervised_nll_bootstrap_95_percent": interval,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    allocation = _read(args.dataset / "allocation.json")["splits"]
    result = {}
    for layer in ("parameter_test", "structural_test"):
        expected = {row["item_id"]: row["group_id"] for row in allocation[layer]}
        arms = {
            arm: _read(args.evaluation_root / f"{arm}-{layer}" / "rows.json")
            for arm in ("base", "rank8", "rank32")
        }
        result[layer] = {
            f"{right}_vs_{left}": compare(arms[left], arms[right], expected)
            for left, right in (("base", "rank8"), ("base", "rank32"), ("rank8", "rank32"))
        }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
