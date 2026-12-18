"""Regrade the complete six-policy panel and independently replay its bootstrap."""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np

from tools.rlaif import p1_controls as controls
from tools.rlaif import p1_replication_eval as evaluation
from tools.student_rl14b.contracts import file_sha

evidence = controls.evidence


def audit(root, plan, pin, score):
    if score["plan_sha256"] != pin or score["shards"] != evaluation.shard_pins(root):
        raise ValueError("Score receipt lineage changed")
    public, keys = evaluation.read_panel(root, plan["panel"])
    exact = {case: tuple(map(Fraction, key)) for case, key in keys.items()}
    draws = evaluation.ordered_rows(root, plan, pin, public)
    observed = {}
    for policy, rows in draws.items():
        grades = [evaluation.independent_grade(row, exact[row["case_id"]]) for row in rows]
        counts = {
            "draws": len(rows),
            **{name: sum(row[name] for row in grades) for name in ("exact", "exact_e2", "usable")},
            **{name: sum(row[name] for row in rows) for name in ("truncated", "tokens")},
        }
        if counts != score["counts"][policy]:
            raise ValueError(f"Independent counts disagreed for {policy}")
        observed[policy] = grades
    info = plan["panel"]
    shape = info["cases"], info["draws"]
    samples = np.random.default_rng(info["bootstrap_seed"]).integers(
        0, shape[0], size=(info["replicates"], shape[0])
    )
    for lhs, rhs in plan["contrasts"]:
        pair = f"{lhs}_minus_{rhs}"
        pairs = list(zip(observed[lhs], observed[rhs], strict=True))
        for metric in ("exact", "exact_e2", "mutual_exact"):
            keep = np.array([a["usable"] and b["usable"] for a, b in pairs], dtype=bool)
            if metric != "mutual_exact":
                keep[:] = True
            field = "exact" if metric == "mutual_exact" else metric
            a = np.array([int(left[field]) for left, _ in pairs])
            b = np.array([int(right[field]) for _, right in pairs])
            sumdiff = ((a - b) * keep).reshape(shape).sum(1)
            denominators = keep.reshape(shape).sum(1)
            obs = score["paired"][metric][pair]
            if metric == "mutual_exact" and (
                int(keep.sum()),
                int(a[keep].sum()),
                int(b[keep].sum()),
            ) != (obs["draws"], obs["lhs_exact"], obs["rhs_exact"]):
                raise ValueError(f"Independent mutually usable counts disagreed for {pair}")
            if not denominators.sum():
                if obs["points"] is not None or obs["ci95_points"] is not None:
                    raise ValueError(f"Unexpected defined conditional estimate for {pair}")
                continue
            sampled_denom = denominators[samples].sum(1)
            defined = sampled_denom > 0
            simulated = 100 * sumdiff[samples].sum(1)[defined] / sampled_denom[defined]
            if not (
                np.isclose(obs["points"], 100 * sumdiff.sum() / denominators.sum())
                and np.allclose(obs["ci95_points"], np.percentile(simulated, [2.5, 97.5]))
            ):
                raise ValueError(f"Independent bootstrap disagreed for {metric} {pair}")
    if (
        set(draws) != controls.OLD_POLICIES | set(controls.control.ARMS)
        or sum(r["draws"] for r in score["counts"].values()) != 1536
    ):
        raise ValueError("Expected all 1,536 draws across six policies")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    root = controls.ROOT / "evaluation"
    plan = controls.read_eval(args.sha256)
    with evidence._locked(root / "controller"):
        # Read both complete receipts before invoking any grading.
        for gpu in (0, 1):
            evaluation.read_shard(root, plan, args.sha256, gpu)
        score = evaluation.score(root, plan, args.sha256)
        audit(root, plan, args.sha256, score)
        receipt = {
            "plan_sha256": args.sha256,
            "score_sha256": file_sha(root / "scores.json"),
            "auditor_sha256": file_sha(Path(__file__)),
            "draws": 1536,
            "contrasts": len(plan["contrasts"]),
            "passed": True,
        }
        evidence._confirm(root / "independent-audit.json", receipt)
        print("Independently verified all 1,536 draws, counts and paired intervals.")


if __name__ == "__main__":
    main()
