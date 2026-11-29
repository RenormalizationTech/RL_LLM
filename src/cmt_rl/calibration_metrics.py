"""Bounded offline calibration summaries; never a judge qualification decision."""

from collections import Counter
from math import sqrt
from typing import Any

import numpy as np

from cmt_rl.calibration_contracts import FAMILIES, CalibrationCase, CalibrationInput

BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261124


def wilson(successes: int, total: int) -> tuple[float, float] | None:
    """Two-sided 95% Wilson interval; no interval for an empty denominator."""
    if type(successes) is not int or type(total) is not int or not 0 <= successes <= total:
        raise ValueError("Expected integer 0 <= successes <= total")
    if total == 0:
        return None
    z = 1.959963984540054
    p = successes / total
    d = 1 + z * z / total
    mid = (p + z * z / (2 * total)) / d
    half = z * sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def _rate(successes: int, total: int, observed: int) -> dict[str, Any]:
    return {
        "successes": successes,
        "scheduled": total,
        "observed": observed,
        "rate": successes / total if total else None,
        "wilson95": wilson(successes, total) if observed == total else None,
    }


def _grades(cases: list[CalibrationCase], ticks: dict[str, int | None]) -> dict[str, Any]:
    confusion = [[0] * 5 for _ in range(5)]
    error = exact = valid = 0
    for c in cases:
        t = ticks[c.case_id]
        if t is not None:
            valid += 1
            confusion[c.expected_ticks][t] += 1
            exact += t == c.expected_ticks
            error += abs(t - c.expected_ticks)
    return {
        **_rate(exact, len(cases), valid),
        "confusion": confusion,
        "absolute_tick_error": error,
        "mae": error / (4 * len(cases)) if valid == len(cases) else None,
        "observed_mae": error / (4 * valid) if valid else None,
    }


def calibration_report(value: CalibrationInput) -> dict[str, Any]:
    """Revalidate all supplied proofs; reduce only. No persistence or external calls."""
    data = CalibrationInput.model_validate(value)
    cases = {c.case_id: c for c in data.cases}
    records = {o.record.observation_id: o for o in data.outcomes}
    originals: dict[str, int | None] = {}
    repeats: dict[str, int | None] = {}
    rows: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    provenance: Counter[str] = Counter()
    for s in data.plan.schedule:
        oid = data.plan.observation_id(s.order)
        outcome = records.get(oid)
        t = None if outcome is None else outcome.score.score_ticks
        state = "missing" if outcome is None else outcome.record.state
        reason = "missing" if outcome is None else outcome.record.reason
        reasons[reason] += 1
        if outcome is not None:
            provenance[outcome.record.provenance] += 1
        (originals if s.replicate_index == 0 else repeats)[s.case_id] = t
        c = cases[s.case_id]
        rows.append(
            {
                "observation_id": oid,
                "case_id": c.case_id,
                "group_id": c.group_id,
                "family": c.family,
                "replicate_index": s.replicate_index,
                "state": state,
                "reason": reason,
                "ticks": t,
                "provenance": None if outcome is None else outcome.record.provenance,
            }
        )
    valid = sum(r["ticks"] is not None for r in rows)
    complete = valid == 260
    base = [c for c in data.cases if c.slot != "panel"]
    panel = [c for c in data.cases if c.slot == "panel"]

    def binary(items: list[CalibrationCase]) -> dict[str, Any]:
        observed = sum(originals[c.case_id] is not None for c in items)
        successes = sum(
            originals[c.case_id] is not None
            and (originals[c.case_id] == 4) == (c.expected_ticks == 4)
            for c in items
        )
        return _rate(successes, len(items), observed)

    primary = binary(base)
    classes = {
        "correct_recall": binary([c for c in base if c.expected_ticks == 4]),
        "incorrect_rejection": binary([c for c in base if c.expected_ticks != 4]),
    }
    family_binary = {f: binary([c for c in base if c.family == f]) for f in FAMILIES}
    binary_confusion = [[0, 0], [0, 0]]
    for c in base:
        t = originals[c.case_id]
        if t is not None:
            binary_confusion[int(c.expected_ticks == 4)][int(t == 4)] += 1
    grades = _grades(list(data.cases), originals)
    panel_grades = _grades(panel, originals)
    panel_parts = {
        f"{f}:{t}": _grades([c for c in panel if (c.family, c.expected_ticks) == (f, t)], originals)
        for f, t in (("p1", 3), ("sw", 1), ("sw", 2))
    }
    critical_rows = [r for r in rows if cases[r["case_id"]].critical]
    critical_failures = [r["observation_id"] for r in critical_rows if r["ticks"] != 0]
    critical_by_class = {}
    for component in (
        "mandatory",
        "secondary",
        "essential",
        "required_zero",
        "alternative",
        "mixed",
        "unspecified",
    ):
        members = [
            r
            for r in critical_rows
            if (cases[r["case_id"]].altered_component_class or "unspecified") == component
        ]
        fulfilled = sum(r["ticks"] == 0 for r in members)
        critical_by_class[component] = {
            **_rate(fulfilled, len(members), sum(r["ticks"] is not None for r in members)),
            "fulfilled": fulfilled,
        }
    partial_failures = [
        r["observation_id"]
        for r in rows
        if 0 < cases[r["case_id"]].expected_ticks < 4 and r["ticks"] == 4
    ]
    groups: dict[str, dict[str, CalibrationCase]] = {}
    for c in base:
        groups.setdefault(c.group_id, {})[c.slot] = c
    equivalent_rows = []
    severity_rows = []
    for gid in sorted(groups):
        g = groups[gid]
        e, q, k, n = (
            originals[g[s].case_id] for s in ("exact", "equivalent", "critical", "control")
        )
        observed = all(t is not None for t in (e, q))
        eq = e == q == 4
        equivalent_rows.append(
            {
                "group_id": gid,
                "family": g["exact"].family,
                "subtype": g["equivalent"].equivalence,
                "success": eq,
                "observed": observed,
            }
        )
        severity_rows.append(
            {
                "group_id": gid,
                "success": eq and k == 0 and n is not None and n < 4,
                "observed": observed and k is not None and n is not None,
            }
        )

    def pair_rate(items: list[dict[str, Any]], key: str = "success") -> dict[str, Any]:
        return _rate(sum(r[key] for r in items), len(items), sum(r["observed"] for r in items))

    equivalence = pair_rate(equivalent_rows)
    eq_family = {f: pair_rate([r for r in equivalent_rows if r["family"] == f]) for f in FAMILIES}
    eq_subtype = {
        s: pair_rate([r for r in equivalent_rows if r["subtype"] == s])
        for s in ("algebraic", "serialization")
    }
    eq_cross = {
        f: {
            s: pair_rate([r for r in equivalent_rows if r["family"] == f and r["subtype"] == s])
            for s in ("algebraic", "serialization")
        }
        for f in FAMILIES
    }
    repeat_rows: list[dict[str, Any]] = []
    for cid in sorted(repeats):
        a, b = originals[cid], repeats[cid]
        observed = a is not None and b is not None
        repeat_rows.append(
            {
                "case_id": cid,
                "group_id": cases[cid].group_id,
                "family": cases[cid].family,
                "original_ticks": a,
                "repeat_ticks": b,
                "observed": observed,
                "success": observed and a == b,
                "binary_flip": observed and (a == 4) != (b == 4),
                "tick_difference": b - a if a is not None and b is not None else None,
            }
        )
    stability = pair_rate(repeat_rows)
    repeat_family = {f: pair_rate([r for r in repeat_rows if r["family"] == f]) for f in FAMILIES}
    flips = sum(r["binary_flip"] for r in repeat_rows)
    severity = pair_rate(severity_rows)
    panel_order_failures = []
    for c in panel:
        g = groups[c.group_id]
        p, e, q, k = (originals[x.case_id] for x in (c, g["exact"], g["equivalent"], g["critical"]))
        if not (e == q == 4 and k == 0 and p is not None and 0 < p < 4):
            panel_order_failures.append(c.case_id)
    # Integer arithmetic implements all observed thresholds without rate rounding.
    gates = {
        "response_validity": complete,
        "primary_binary": primary["successes"] >= 190
        and all(r["successes"] >= 95 for r in classes.values())
        and all(20 * r["successes"] >= 19 * r["scheduled"] for r in family_binary.values()),
        "critical_exact_zero": not critical_failures,
        "graded_panel": panel_grades["successes"] >= 19
        and panel_parts["p1:3"]["successes"] >= 9
        and all(panel_parts[k]["successes"] == 5 for k in ("sw:1", "sw:2"))
        and panel_grades["absolute_tick_error"] <= 4
        and not partial_failures,
        "all_case_grades": grades["successes"] >= 209 and grades["absolute_tick_error"] <= 44,
        "equivalence": equivalence["successes"] >= 48,
        "repeatability": stability["successes"] >= 38
        and flips == 0
        and not any(r["ticks"] != 0 for r in critical_rows if r["replicate_index"] == 1),
        "severity_order": severity["successes"] >= 48 and not panel_order_failures,
    }
    gates = {name: complete and passed for name, passed in gates.items()}
    report: dict[str, Any] = {
        "protocol": "ph3-offline-calibration-report-v1",
        "role": data.role,
        "status": "software_summary_only",
        "judge_qualified": False,
        "gates_satisfied": all(gates.values()),
        "gates": gates,
        "counts": {
            "scheduled": 260,
            "valid": valid,
            "unavailable": sum(r["state"] == "unavailable" for r in rows),
            "missing": sum(r["state"] == "missing" for r in rows),
        },
        "reasons": dict(reasons),
        "provenance": dict(provenance),
        "observations": rows,
        "primary_binary": primary,
        "classes": classes,
        "family_binary": family_binary,
        "binary_confusion": binary_confusion,
        "panel": panel_grades,
        "panel_parts": panel_parts,
        "all_cases": grades,
        "critical": _rate(
            len(critical_rows) - len(critical_failures),
            len(critical_rows),
            sum(r["ticks"] is not None for r in critical_rows),
        ),
        "critical_failures": critical_failures,
        "critical_by_component_class": critical_by_class,
        "partial_score1_failures": partial_failures,
        "equivalence": equivalence,
        "equivalence_family": eq_family,
        "equivalence_subtype": eq_subtype,
        "equivalence_family_subtype": eq_cross,
        "equivalence_groups": equivalent_rows,
        "repeatability": stability,
        "repeat_family": repeat_family,
        "repeat_pairs": repeat_rows,
        "binary_flips": flips,
        "severity": severity,
        "severity_groups": severity_rows,
        "panel_order_failures": panel_order_failures,
        "uncertainty_interpretation": {
            "wilson": "Nominal case-level intervals; correlated within-group variants mean "
            "these intervals are not correlation-adjusted.",
            "calibration_bootstrap": "Unstratified descriptive whole-group bootstrap; distinct "
            "from prospective PH4 family-stratified policy evaluation.",
            "gates": "Observed thresholds are separate from uncertainty intervals.",
        },
    }
    report["bootstrap"] = (
        _bootstrap(data, originals, report)
        if complete
        else {"status": "blocked_incomplete", "intervals": {}}
    )
    return report


def _bootstrap(
    data: CalibrationInput, ticks: dict[str, int | None], report: dict[str, Any]
) -> dict[str, Any]:
    """Resample complete groups, including panels and scheduled repeats together."""
    gids = sorted({c.group_id for c in data.cases})
    index = {g: i for i, g in enumerate(gids)}
    names = (
        "primary_binary",
        "panel_exact",
        "panel_mae",
        "all_exact",
        "all_mae",
        "critical_zero",
        "equivalence",
        "repeatability",
        "severity",
    )
    numerators = np.zeros((50, len(names)), dtype=np.float64)
    denominators = np.zeros_like(numerators)

    def add(gid: str, name: str, n: float, d: int = 1) -> None:
        i, j = index[gid], names.index(name)
        numerators[i, j] += n
        denominators[i, j] += d

    for c in data.cases:
        t = ticks[c.case_id]
        assert t is not None
        exact = int(t == c.expected_ticks)
        add(c.group_id, "all_exact", exact)
        add(c.group_id, "all_mae", abs(t - c.expected_ticks) / 4)
        if c.slot == "panel":
            add(c.group_id, "panel_exact", exact)
            add(c.group_id, "panel_mae", abs(t - c.expected_ticks) / 4)
        else:
            add(c.group_id, "primary_binary", int((t == 4) == (c.expected_ticks == 4)))
    by_case = {c.case_id: c for c in data.cases}
    for row in report["observations"]:
        if by_case[row["case_id"]].critical:
            add(row["group_id"], "critical_zero", int(row["ticks"] == 0))
    for metric, rows in (
        ("equivalence", report["equivalence_groups"]),
        ("repeatability", report["repeat_pairs"]),
        ("severity", report["severity_groups"]),
    ):
        for row in rows:
            add(row["group_id"], metric, int(row["success"]))
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = rng.integers(0, 50, size=(BOOTSTRAP_RESAMPLES, 50))
    n = numerators[draws].sum(axis=1)
    d = denominators[draws].sum(axis=1)
    intervals = {}
    for j, name in enumerate(names):
        mask = d[:, j] > 0
        values = n[mask, j] / d[mask, j]
        bounds = np.quantile(values, (0.025, 0.975), method="linear").tolist()
        intervals[name] = {
            "lower": bounds[0],
            "upper": bounds[1],
            "defined_resamples": int(mask.sum()),
            "undefined_resamples": int((~mask).sum()),
        }
    return {
        "status": "complete",
        "resamples": BOOTSTRAP_RESAMPLES,
        "seed": BOOTSTRAP_SEED,
        "prng": "numpy.random.Generator(PCG64)",
        "numpy_version": np.__version__,
        "method": "percentile; linear quantiles .025/.975; 50 whole groups; sorted IDs",
        "warning": "All-success samples can yield degenerate bootstrap intervals; observed gates "
        "are not confidence-bound guarantees or general physics validity.",
        "intervals": intervals,
    }
