"""Artificial metadata and score bytes only; no fixture or judge execution."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cmt_rl.calibration_contracts import (
    FAMILIES,
    CalibrationCase,
    CalibrationInput,
    CalibrationOutcome,
)
from cmt_rl.calibration_metrics import calibration_report, wilson
from cmt_rl.judge_observation_contracts import (
    ObservationPlan,
    RecordedObservation,
    ScheduledObservation,
)
from cmt_rl.judge_scores import parse_score_response


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def synthetic() -> CalibrationInput:
    cases = []
    for family, count in zip(FAMILIES, (20, 20, 10), strict=True):
        for i in range(count):
            group = f"{family}-{i:02}"
            slots = [("exact", 4), ("equivalent", 4), ("critical", 0), ("control", 0)]
            if family == "p1" and i < 10:
                slots.append(("panel", 3))
            if family == "sw" and i < 10:
                slots.append(("panel", 1 if i < 5 else 2))
            for slot, t in slots:
                cases.append(
                    CalibrationCase(
                        case_id=f"{group}-{slot}",
                        group_id=group,
                        role="judge_rubric_tuning",
                        family=family,
                        slot=slot,  # type: ignore[arg-type]
                        expected_ticks=t,
                        critical=slot == "critical",
                        equivalence=("algebraic" if i < 5 else "serialization")
                        if slot == "equivalent"
                        else None,
                        # Same bytes across groups are legitimate; distinct within each group.
                        candidate_sha256=digest(f"{slot}:{t}"),
                    )
                )
    schedule = [
        ScheduledObservation(
            case_id=c.case_id, replicate_index=0, request_fingerprint=digest(c.case_id), order=i
        )
        for i, c in enumerate(cases)
    ]
    for c in cases:
        count = 2 if c.family == "normal_order" else 4
        if int(c.group_id.rsplit("-", 1)[1]) < count and c.slot != "panel":
            schedule.append(
                ScheduledObservation(
                    case_id=c.case_id,
                    replicate_index=1,
                    request_fingerprint=digest(c.case_id),
                    order=len(schedule),
                )
            )
    plan = ObservationPlan(plan_key="synthetic-only", schedule=tuple(schedule), max_submissions=260)
    data = CalibrationInput(role="judge_rubric_tuning", cases=tuple(cases), plan=plan)
    return fill(data)


def fill(
    data: CalibrationInput,
    changes: Mapping[tuple[str, int], int | None] | None = None,
    provenance: str = "new_terminal",
) -> CalibrationInput:
    labels = {c.case_id: c.expected_ticks for c in data.cases}
    outcomes = []
    for s in data.plan.schedule:
        ticks = (changes or {}).get((s.case_id, s.replicate_index), labels[s.case_id])
        score = parse_score_response(
            b"{}" if ticks is None else json.dumps({"score": ticks / 4}).encode()
        )
        record = RecordedObservation(
            plan_digest=data.plan.digest,
            observation_id=data.plan.observation_id(s.order),
            state="valid" if ticks is not None else "unavailable",
            reason="validated" if ticks is not None else "invalid_response",
            score_ticks=score.score_ticks,
            attempt_id=f"attempt-{s.order}",
            delivery_id=digest(f"delivery-{s.order}"),
            proof_sha256=digest(f"proof-{s.order}"),
            provenance=provenance,  # type: ignore[arg-type]
        )
        outcomes.append(CalibrationOutcome(record=record, score=score))
    return CalibrationInput.model_validate(data.model_copy(update={"outcomes": tuple(outcomes)}))


@pytest.fixture(scope="module")
def role() -> CalibrationInput:
    return synthetic()


def test_full_role_and_pinned_uncertainty(role: CalibrationInput) -> None:
    r = calibration_report(role)
    assert r["gates_satisfied"] and not r["judge_qualified"]
    assert r["counts"] == {"scheduled": 260, "valid": 260, "unavailable": 0, "missing": 0}
    assert [
        r[k]["scheduled"] for k in ("primary_binary", "panel", "all_cases", "repeatability")
    ] == [200, 20, 220, 40]
    assert r["binary_confusion"] == [[100, 0], [0, 100]]
    assert r["panel"]["mae"] == 0 and r["all_cases"]["mae"] == 0
    b = r["bootstrap"]
    assert (b["resamples"], b["seed"]) == (10000, 20261124)
    assert "PCG64" in b["prng"] and "degenerate" in b["warning"]
    assert b == calibration_report(role)["bootstrap"]
    assert b["intervals"]["primary_binary"]["lower"] == 1
    json.dumps(r, allow_nan=False)


def test_wilson_hand_checks() -> None:
    assert wilson(190, 200) == pytest.approx((0.91042185, 0.97261735), abs=0.000001)
    assert wilson(95, 100) == pytest.approx((0.88824953, 0.97845632), abs=0.000001)
    assert wilson(0, 0) is None
    assert wilson(0, 10)[0] == pytest.approx(0)  # type: ignore[index]
    assert wilson(10, 10)[1] == pytest.approx(1)  # type: ignore[index]
    for n, d in ((True, 1), (-1, 1), (2, 1)):
        with pytest.raises(ValueError):
            wilson(n, d)


def test_unavailable_and_missing_preserve_denominators(role: CalibrationInput) -> None:
    broken = fill(role, {("p1-00-exact", 0): None})
    r = calibration_report(broken)
    assert not any(r["gates"].values())
    assert r["counts"]["unavailable"] == 1
    assert r["primary_binary"]["scheduled"] == 200
    assert r["primary_binary"]["observed"] == 199
    assert r["primary_binary"]["wilson95"] is None
    assert r["all_cases"]["mae"] is None and r["all_cases"]["observed_mae"] == 0
    assert r["bootstrap"]["status"] == "blocked_incomplete"
    assert r["observations"][0]["ticks"] is None
    missing = role.model_copy(update={"outcomes": role.outcomes[1:]})
    assert calibration_report(missing)["counts"]["missing"] == 1


def test_primary_family_and_class_boundaries(role: CalibrationInput) -> None:
    # Five wrong normal answers still leave overall agreement at 97.5%, but fail family gate.
    changes = {(f"normal_order-{i:02}-control", 0): 4 for i in range(5)}
    r = calibration_report(fill(role, changes))
    assert r["primary_binary"]["successes"] == 195
    assert r["classes"]["incorrect_rejection"]["successes"] == 95
    assert not r["gates"]["primary_binary"]
    changes = {(f"p1-{i:02}-control", 0): 4 for i in range(4)}
    changes[("sw-00-control", 0)] = 4
    assert calibration_report(fill(role, changes))["gates"]["primary_binary"]
    changes[("sw-01-control", 0)] = 4
    assert not calibration_report(fill(role, changes))["gates"]["primary_binary"]


def test_critical_repeat_is_separate_obligation(role: CalibrationInput) -> None:
    r = calibration_report(fill(role, {("p1-00-critical", 1): 1}))
    assert r["primary_binary"]["successes"] == 200
    assert not r["gates"]["critical_exact_zero"] and not r["gates"]["repeatability"]
    assert r["critical"]["scheduled"] == 60
    assert len(r["critical_failures"]) == 1 and r["binary_flips"] == 0


def test_panel_boundaries_mae_and_partial_score1(role: CalibrationInput) -> None:
    r = calibration_report(fill(role, {("p1-00-panel", 0): 2}))
    assert r["panel"]["successes"] == 19 and r["panel"]["mae"] == 0.0125
    assert r["panel"]["confusion"][3][2] == 1
    assert r["gates"]["graded_panel"]
    r = calibration_report(fill(role, {("sw-00-panel", 0): 2}))
    assert not r["gates"]["graded_panel"]  # strict 5/5 subpanel
    r = calibration_report(fill(role, {("p1-00-panel", 0): 4}))
    assert not r["gates"]["graded_panel"] and r["partial_score1_failures"]
    assert not r["gates"]["severity_order"]
    r = calibration_report(fill(role, {(f"p1-{i:02}-panel", 0): 2 for i in range(2)}))
    assert not r["gates"]["graded_panel"]


def test_all_case_mae_and_exact_are_independent(role: CalibrationInput) -> None:
    changes = {(f"p1-{i:02}-control", 0): 3 for i in range(11)}
    r = calibration_report(fill(role, changes))
    assert r["all_cases"]["successes"] == 209
    assert r["all_cases"]["absolute_tick_error"] == 33 and r["gates"]["all_case_grades"]
    changes[("p1-11-control", 0)] = 3
    assert not calibration_report(fill(role, changes))["gates"]["all_case_grades"]
    changes = {(f"p1-{i:02}-control", 0): 4 for i in range(11)}
    r = calibration_report(fill(role, changes))
    assert r["all_cases"]["absolute_tick_error"] == 44 and r["gates"]["all_case_grades"]


def test_equivalence_severity_and_repeat_boundaries(role: CalibrationInput) -> None:
    changes = {(f"p1-{i:02}-equivalent", 0): 3 for i in (10, 11)}
    r = calibration_report(fill(role, changes))
    assert r["gates"]["equivalence"] and r["gates"]["severity_order"]
    assert r["equivalence_subtype"]["serialization"]["successes"] == 33
    changes[("p1-12-equivalent", 0)] = 3
    r = calibration_report(fill(role, changes))
    assert not r["gates"]["equivalence"] and not r["gates"]["severity_order"]
    changes = {(f"p1-{i:02}-control", 1): 1 for i in (0, 1)}
    assert calibration_report(fill(role, changes))["gates"]["repeatability"]
    changes[("p1-02-control", 1)] = 1
    assert not calibration_report(fill(role, changes))["gates"]["repeatability"]
    r = calibration_report(fill(role, {("p1-00-exact", 1): 3}))
    assert r["repeatability"]["successes"] == 39
    assert r["binary_flips"] == 1 and not r["gates"]["repeatability"]


@pytest.mark.parametrize("provenance", ["historical", "recovered"])
def test_retrieval_reuses_same_original_evidence(role: CalibrationInput, provenance: str) -> None:
    r = calibration_report(fill(role, provenance=provenance))
    assert r["gates_satisfied"] and r["counts"]["valid"] == 260
    assert r["provenance"] == {provenance: 260}


@pytest.mark.parametrize("mutation", ["duplicate", "attempt", "foreign", "score", "cache"])
def test_evidence_binding_rejects(role: CalibrationInput, mutation: str) -> None:
    outcomes = list(role.outcomes)
    if mutation == "duplicate":
        outcomes[1] = outcomes[0]
    elif mutation == "attempt":
        outcomes[1] = outcomes[1].model_copy(
            update={"record": outcomes[1].record.model_copy(update={"attempt_id": "attempt-0"})}
        )
    elif mutation == "foreign":
        outcomes[0] = outcomes[0].model_copy(
            update={"record": outcomes[0].record.model_copy(update={"plan_digest": "0" * 64})}
        )
    elif mutation == "score":
        outcomes[0] = outcomes[0].model_copy(update={"score": parse_score_response(b'{"score":0}')})
    else:
        outcomes[0] = outcomes[0].model_copy(update={"source": "training_cache"})
    with pytest.raises(ValidationError):
        calibration_report(role.model_copy(update={"outcomes": tuple(outcomes)}))


@pytest.mark.parametrize("mutation", ["role", "family", "id", "hash", "anchor", "subtype"])
def test_inventory_rejects(role: CalibrationInput, mutation: str) -> None:
    cases = list(role.cases)
    changes: dict[str, Any] = {
        "role": {"role": "judge_acceptance"},
        "family": {"family": "sw"},
        "id": {"case_id": cases[1].case_id},
        "hash": {"candidate_sha256": cases[1].candidate_sha256},
        "anchor": {"expected_ticks": 1},
        "subtype": {"equivalence": "algebraic"},
    }
    cases[0] = cases[0].model_copy(update=changes[mutation])
    with pytest.raises(ValidationError):
        calibration_report(role.model_copy(update={"cases": tuple(cases)}))


@pytest.mark.parametrize("mutation", ["fingerprint", "replicate", "budget", "partial_group"])
def test_schedule_rejects(role: CalibrationInput, mutation: str) -> None:
    schedule = list(role.plan.schedule)
    changes: dict[str, Any] = {}
    if mutation == "fingerprint":
        changes = {"request_fingerprint": "0" * 64}
    elif mutation == "replicate":
        changes = {"replicate_index": 2}
    elif mutation == "partial_group":
        changes = {"case_id": "p1-19-control", "request_fingerprint": digest("p1-19-control")}
    schedule[-1] = schedule[-1].model_copy(update=changes)
    plan = role.plan.model_copy(
        update={
            "schedule": tuple(schedule),
            "max_submissions": 259 if mutation == "budget" else 260,
        }
    )
    with pytest.raises(ValidationError):
        calibration_report(role.model_copy(update={"plan": plan}))


def test_cluster_bootstrap_keeps_group_variants_together(role: CalibrationInput) -> None:
    # One whole group fails binary classification: resampled rate is 1 - K/50,
    # rather than sampling four independent Bernoulli cases.
    changes = {
        (f"p1-19-{s}", 0): t
        for s, t in (("exact", 0), ("equivalent", 0), ("critical", 4), ("control", 4))
    }
    r = calibration_report(fill(role, changes))
    b = r["bootstrap"]["intervals"]["primary_binary"]
    assert b["lower"] == pytest.approx(0.94) and b["upper"] == 1
    assert b["defined_resamples"] == 10000


def test_import_without_training_provider_sql_or_fixture_modules() -> None:
    spec = importlib.util.find_spec("cmt_rl")
    assert spec is not None and spec.origin is not None
    src = str(Path(spec.origin).parent.parent)
    script = """
import importlib.abc
import sys
sys.path.insert(0, sys.argv[1])
blocked = {'torch', 'transformers', 'trl', 'peft', 'accelerate', 'openai', 'anthropic',
           'sqlite3', 'cmt_rl.judge_transport', 'cmt_rl.judge_observations',
           'cmt_rl.fixture_adapter', 'cmt_rl.private_truth_worker'}
class Reject(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in blocked or fullname.split('.')[0] in blocked:
            raise AssertionError('Forbidden import: ' + fullname)
sys.meta_path.insert(0, Reject())
from cmt_rl.calibration_metrics import wilson
assert wilson(1, 1) is not None
"""
    p = subprocess.run(
        [sys.executable, "-I", "-c", script, src], capture_output=True, text=True, check=False
    )
    assert p.returncode == 0, p.stderr


def test_primary_190_and_189_exact_boundaries(role: CalibrationInput) -> None:
    # Ten errors split 5/5 across classes and 4/4/2 across families.
    changes = {
        (f"{family}-{i:02}-{slot}", 0): ticks
        for family, indices in (("p1", (10, 11)), ("sw", (10, 11)), ("normal_order", (5,)))
        for i in indices
        for slot, ticks in (("exact", 0), ("control", 4))
    }
    r = calibration_report(fill(role, changes))
    assert r["primary_binary"]["successes"] == 190
    assert [m["successes"] for m in r["classes"].values()] == [95, 95]
    assert [r["family_binary"][f]["successes"] for f in FAMILIES] == [76, 76, 38]
    assert r["gates"]["primary_binary"]
    changes[("p1-12-control", 0)] = 4
    r = calibration_report(fill(role, changes))
    assert r["primary_binary"]["successes"] == 189
    assert [m["successes"] for m in r["classes"].values()] == [95, 94]
    assert [r["family_binary"][f]["successes"] for f in FAMILIES] == [75, 76, 38]
    assert not r["gates"]["primary_binary"]


def test_base_partial_cannot_score_one(role: CalibrationInput) -> None:
    cases = tuple(
        c.model_copy(update={"expected_ticks": 3}) if c.case_id == "p1-19-control" else c
        for c in role.cases
    )
    partial_role = role.model_copy(update={"cases": cases})
    r = calibration_report(fill(partial_role, {("p1-19-control", 0): 4}))
    assert len(r["partial_score1_failures"]) == 1
    assert not r["gates"]["graded_panel"]
    assert r["panel"]["successes"] == 20
    assert r["severity"]["successes"] == 49
    assert r["gates"][
        "severity_order"
    ]  # Base severity permits two failures; partial gate does not.


def test_synthetic_acceptance_role(role: CalibrationInput) -> None:
    cases = tuple(c.model_copy(update={"role": "judge_acceptance"}) for c in role.cases)
    acceptance = role.model_copy(update={"role": "judge_acceptance", "cases": cases})
    r = calibration_report(acceptance)
    assert r["role"] == "judge_acceptance" and r["gates_satisfied"]
    assert r["status"] == "software_summary_only" and not r["judge_qualified"]


def test_critical_component_breakdown_keeps_repeats_and_missing(role: CalibrationInput) -> None:
    assigned = {
        "p1-00-critical": "essential",
        "sw-00-critical": "mandatory",
        "normal_order-00-critical": "required_zero",
    }
    cases = tuple(
        c.model_copy(update={"altered_component_class": assigned[c.case_id]})
        if c.case_id in assigned
        else c
        for c in role.cases
    )
    labelled = role.model_copy(update={"cases": cases})
    data = fill(labelled, {("p1-00-critical", 1): 1, ("sw-00-critical", 0): None})
    # Drop the required-zero repeat to exercise a missing scheduled outcome too.
    oid = next(
        data.plan.observation_id(s.order)
        for s in data.plan.schedule
        if s.case_id == "normal_order-00-critical" and s.replicate_index == 1
    )
    data = data.model_copy(
        update={"outcomes": tuple(o for o in data.outcomes if o.record.observation_id != oid)}
    )
    r = calibration_report(data)
    parts = r["critical_by_component_class"]
    for component, observed in (("essential", 2), ("mandatory", 1), ("required_zero", 1)):
        assert parts[component]["scheduled"] == 2
        assert parts[component]["observed"] == observed
        assert parts[component]["fulfilled"] == 1
        assert parts[component]["rate"] == 0.5
    assert parts["unspecified"]["scheduled"] == 54
    assert parts["unspecified"]["fulfilled"] == 54
    assert parts["mixed"]["scheduled"] == 0 and parts["mixed"]["rate"] is None
    assert sum(p["scheduled"] for p in parts.values()) == r["critical"]["scheduled"]
    assert sum(p["fulfilled"] for p in parts.values()) == r["critical"]["successes"]
    assert not r["gates_satisfied"]


@pytest.mark.parametrize("identifier", ["delivery_id", "proof_sha256"])
def test_repeat_cannot_reuse_original_delivery_or_terminal_proof(
    role: CalibrationInput, identifier: str
) -> None:
    original_order = next(
        s.order for s in role.plan.schedule if s.case_id == "p1-00-exact" and s.replicate_index == 0
    )
    repeat_order = next(
        s.order for s in role.plan.schedule if s.case_id == "p1-00-exact" and s.replicate_index == 1
    )
    outcomes = list(role.outcomes)
    original, repeat = outcomes[original_order], outcomes[repeat_order]
    # Identical raw score bytes are legitimate; individual terminal identities are not shared.
    assert original.score.raw_sha256 == repeat.score.raw_sha256
    assert original.record.attempt_id != repeat.record.attempt_id
    assert original.record.observation_id != repeat.record.observation_id
    outcomes[repeat_order] = repeat.model_copy(
        update={
            "record": repeat.record.model_copy(
                update={identifier: getattr(original.record, identifier)}
            )
        }
    )
    with pytest.raises(ValidationError, match="Reused delivery|Reused terminal proof"):
        calibration_report(role.model_copy(update={"outcomes": tuple(outcomes)}))
