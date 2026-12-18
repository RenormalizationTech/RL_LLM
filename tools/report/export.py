"""Refresh public aggregate tables from local score receipts. Run from repo root."""

import csv
import hashlib
import json
from pathlib import Path

ONLINE = "ppo-overnight-20261216/run-02-continuation"
PANELS = {
    "Online": ONLINE + "/eval",
    "Validation": "p1-replication-v1/p0",
    "Follow-up": "p1-exploratory-v1/evaluation",
    "Controls": "p1-controls-v1/evaluation",
}


def receipt(name):
    raw = (Path("artifacts") / name).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def main():
    with Path("docs/figures/results.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["panel", "policy", "exact", "draws", "usable", "capped", "receipt_sha256"])
        for panel, folder in PANELS.items():
            data, sha = receipt(folder + "/scores.json")
            for policy, row in data["counts"].items():
                label = {"grpo": "grpo-seed1", "shuffled": "within-usable"}.get(policy, policy)
                out.writerow(
                    [
                        panel,
                        label,
                        row["exact"],
                        row.get("draws", 64),
                        row["usable"],
                        row["truncated"],
                        sha,
                    ]
                )
        for folder, policies in [
            ("p1-deployment-v1", ["base", "grpo-seed1", "within-usable"]),
            ("p1-format-native-v1", ["format-only"]),
        ]:
            data, sha = receipt(folder + "/scores.json")
            for policy in policies:
                row = data["results"][policy]
                for mode in ("reserved", "unreserved"):
                    out.writerow(
                        [
                            mode,
                            policy,
                            *[
                                row["counts"]["exact"][mode],
                                2 * row["problems"],
                                row["counts"]["usable"][mode],
                                row["counts"]["capped"][mode],
                            ],
                            sha,
                        ]
                    )
    with Path("docs/figures/contrasts.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["panel", "contrast", "points", "low", "high", "receipt_sha256"])
        for panel, folder in PANELS.items():
            data, sha = receipt(folder + "/scores.json")
            for key, row in data["paired"]["exact"].items():
                out.writerow([panel, key, row["points"], *row["ci95_points"], sha])
    with Path("docs/figures/training.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["arm", "batch", "mixed_groups", "reference_kl", "receipt_sha256"])
        for arm in ("ppo", "grpo"):
            for batch in range(1, 13):
                row, sha = receipt(f"{ONLINE}/matched/{arm}/batch-{batch:02}/report.json")
                out.writerow(
                    [
                        arm,
                        batch,
                        row["stats"]["mixed_groups"],
                        row["diagnostics"]["post"]["kl_mean"],
                        sha,
                    ]
                )


if __name__ == "__main__":
    main()
