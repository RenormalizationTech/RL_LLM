"""Strict paired32 reduction. No fitting, thresholds, selection, or baseline replay."""

from __future__ import annotations

from collections import Counter
from typing import Any

from tools.student_rl14b.contracts import Meta


def expected_slots(dev: tuple[Meta, ...]) -> dict[tuple[str, int], tuple[Meta, int]]:
    if len(dev) != 8 or Counter(r.family for r in dev) != {"p1": 3, "sw": 3, "normal_order": 2}:
        raise ValueError("exact8/3-3-2 dev groups")
    if len({r.example_id for r in dev}) != 8 or len({r.leakage_group_id for r in dev}) != 8:
        raise ValueError("unique8 consumed groups")
    if any(
        r.partition != "ml_development"
        or r.development_role != "model_selection"
        or len(r.seeds) != 4
        for r in dev
    ):
        raise ValueError("exact model_selection role and original4 seeds")
    return {(r.example_id, i): (r, seed) for r in dev for i, seed in enumerate(r.seeds)}


def validate_rows(
    rows: list[dict[str, Any]], dev: tuple[Meta, ...]
) -> dict[tuple[str, int], dict[str, Any]]:
    expected = expected_slots(dev)
    out = {}
    for row in rows:
        if type(row["sample_index"]) is not int or type(row["seed"]) is not int:
            raise ValueError("integer sample/seed identity")
        key = (row["example_id"], row["sample_index"])
        if key not in expected or key in out:
            raise ValueError("foreign/duplicate paired slot")
        meta, seed = expected[key]
        if (row["family"], row["seed"], row["config_id"]) != (meta.family, seed, "T14"):
            raise ValueError("family/seed/profile join")
        if type(row["truncated"]) is not bool or row["verifier_status"] not in (
            "correct",
            "incorrect",
            "invalid",
            "unknown",
            "timeout",
            "error",
        ):
            raise ValueError("typed outcome/truncation")
        out[key] = row
    return out


def _summary(rows: list[dict[str, Any]], scheduled: int) -> dict[str, Any]:
    counts = Counter(r["verifier_status"] for r in rows)
    valid = counts["correct"] + counts["incorrect"]
    return dict(
        scheduled=scheduled,
        observed=len(rows),
        resolved=valid + counts["invalid"],
        unavailable=counts["unknown"] + counts["timeout"] + counts["error"],
        valid=valid,
        correct=counts["correct"],
        invalid=counts["invalid"],
        truncated=sum(r["truncated"] for r in rows),
        invalid_nontruncated=sum(
            r["verifier_status"] == "invalid" and not r["truncated"] for r in rows
        ),
        correct_given_all=counts["correct"] / scheduled
        if len(rows) == scheduled and not any(counts[s] for s in ("unknown", "timeout", "error"))
        else None,
        correct_given_valid=counts["correct"] / valid if valid else None,
    )


def reduce_pairs(
    dev: tuple[Meta, ...], baseline: list[dict[str, Any]], adapter: list[dict[str, Any]]
) -> dict[str, Any]:
    expected = expected_slots(dev)
    base = validate_rows(baseline, dev)
    new = validate_rows(adapter, dev)
    resolved = ("correct", "incorrect", "invalid")
    complete = set(base) == set(new) == set(expected) and all(
        r["verifier_status"] in resolved for r in (*base.values(), *new.values())
    )
    groups = {}
    pairs = []
    for family, n in [("all", 32), ("p1", 12), ("sw", 12), ("normal_order", 8)]:
        br = [r for r in base.values() if family == "all" or r["family"] == family]
        nr = [r for r in new.values() if family == "all" or r["family"] == family]
        groups[family] = dict(
            baseline=_summary(br, n), adapter=_summary(nr, n), paired_transitions=None
        )
    if complete:
        for key, (meta, seed) in expected.items():
            b, a = base[key], new[key]
            bc = b["verifier_status"] == "correct"
            ac = a["verifier_status"] == "correct"
            bv = b["verifier_status"] in ("correct", "incorrect")
            av = a["verifier_status"] in ("correct", "incorrect")
            pairs.append(
                dict(
                    example_id=key[0],
                    sample_index=key[1],
                    family=meta.family,
                    seed=seed,
                    baseline_status=b["verifier_status"],
                    adapter_status=a["verifier_status"],
                    baseline_truncated=b["truncated"],
                    adapter_truncated=a["truncated"],
                    correct_delta=int(ac) - int(bc),
                    validity_delta=int(av) - int(bv),
                    truncation_delta=int(a["truncated"]) - int(b["truncated"]),
                )
            )
        for family in groups:
            rows = [r for r in pairs if family == "all" or r["family"] == family]
            groups[family]["paired_transitions"] = dict(
                correct_gains=sum(r["correct_delta"] == 1 for r in rows),
                correct_losses=sum(r["correct_delta"] == -1 for r in rows),
                validity_gains=sum(r["validity_delta"] == 1 for r in rows),
                validity_losses=sum(r["validity_delta"] == -1 for r in rows),
                truncations_fixed=sum(r["truncation_delta"] == -1 for r in rows),
                truncations_introduced=sum(r["truncation_delta"] == 1 for r in rows),
            )
    return dict(
        status="descriptive_complete" if complete else "incomplete_infrastructure",
        expected_pairs=32,
        complete_pairs=len(pairs) if complete else None,
        resolved_paired_slots=sum(
            k in base
            and k in new
            and base[k]["verifier_status"] in resolved
            and new[k]["verifier_status"] in resolved
            for k in expected
        ),
        families=groups,
        pairs=pairs,
        descriptive_only=True,
        statistical_improvement_claim=False,
        qualification_claim=False,
        baseline_regenerated=False,
        checkpoint_selection=False,
    )
