"""Observation schema/contracts only; no model, dataset generation or production data."""

import json
import sqlite3
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from cmt_rl.judge_cache_contracts import CacheIntegrityError
from cmt_rl.judge_contracts import sha256
from cmt_rl.judge_observation_contracts import (
    ClockEvidence,
    ObservationIntegrityError,
    ObservationPlan,
    ObservationPolicy,
    ScheduledObservation,
    StopEvidence,
)
from cmt_rl.judge_observation_store import DDL, ObservationStore
from cmt_rl.judge_store import JudgeStore


def definition() -> ObservationPlan:
    return ObservationPlan(
        plan_key="software",
        schedule=(
            ScheduledObservation(
                case_id="case", replicate_index=0, request_fingerprint=sha256(b"pure"), order=0
            ),
        ),
        max_submissions=1,
    )


@pytest.mark.parametrize(
    "update",
    [
        {"schema_version": True},
        {"schema_version": 1.0},
        {"max_submissions": True},
        {"max_submissions": 1.0},
    ],
)
def test_plan_strict_versions_and_budget(update):  # type: ignore[no-untyped-def]
    with pytest.raises(ValidationError):
        ObservationPlan.model_validate(dict(definition().model_dump(), **update))


@pytest.mark.parametrize(
    "update",
    [
        {"retries": True},
        {"retries": 1},
        {"max_attempts": True},
        {"max_attempts": 2},
        {"ambiguity_mode": "bounded_duplicate"},
        {"ambiguity_mode": "idempotent_replay"},
    ],
)
def test_no_retry_or_false_idempotency(update):  # type: ignore[no-untyped-def]
    with pytest.raises(ValidationError):
        ObservationPolicy.model_validate(update)


def test_strict_schedule_and_json_duplicates() -> None:
    plan = definition()
    with pytest.raises(ValueError):
        ObservationPlan.from_json('{"plan_key":"a","plan_key":"b"}')
    with pytest.raises(ValueError):
        ObservationPlan.from_json('{"plan_key":"a","plan_k\\u0065y":"b"}')
    with pytest.raises(ValueError):
        ObservationPlan.from_json('{"max_submissions":NaN}')
    for schedule in [
        (plan.schedule[0], plan.schedule[0]),
        (plan.schedule[0].model_copy(update={"order": 1}),),
    ]:
        with pytest.raises(ValidationError):
            ObservationPlan(schedule=schedule, plan_key="a", max_submissions=1)
    with pytest.raises(ValidationError):
        ObservationPlan.model_validate(
            plan.model_copy(
                update={
                    "schedule": (plan.schedule[0].model_copy(update={"replicate_index": True}),)
                }
            )
        )
    assert ObservationPlan.from_json(plan.model_dump_json()) == plan


def test_stop_strict_kind_reason_and_clock_rules() -> None:
    bad_clock = ClockEvidence(wall_ns=1, monotonic_ns=1, healthy=False)
    value = dict(
        plan_digest=sha256(b"plan"),
        stop_kind="plan",
        attempt_id=None,
        reason="clock",
        occurrence_id="occurrence",
        diagnostic_code="clock_discontinuity",
        clock=bad_clock,
    )
    assert StopEvidence.model_validate(value).attempt_id is None
    for update in [
        {"attempt_id": "fake"},
        {"reason": "uncertain", "diagnostic_code": "uncertain_intent"},
        {"stop_kind": "attempt"},
        {"clock": bad_clock.model_copy(update={"healthy": True})},
        {"reason": "clock", "diagnostic_code": "uncertain_delivery"},
        {"schema_version": True},
    ]:
        with pytest.raises(ValidationError):
            StopEvidence.model_validate(dict(value, **update))


def test_separate_schema_no_migration_and_pragmas(tmp_path: Path) -> None:
    p = tmp_path / "obs.db"
    s = ObservationStore.create(p)
    assert [
        s.execute("PRAGMA " + k).fetchone()[0]
        for k in ["journal_mode", "synchronous", "foreign_keys"]
    ] == ["wal", 2, 1]
    with pytest.raises(FileExistsError):
        ObservationStore.create(p)
    with pytest.raises(CacheIntegrityError) as exc:
        JudgeStore.open(p)
    assert isinstance(exc.value, ValueError)
    s.close()
    training = JudgeStore.create(tmp_path / "training.db")
    training.close()
    with pytest.raises(ObservationIntegrityError):
        ObservationStore.open(tmp_path / "training.db")
    r = ObservationStore.open_read_only(p)
    assert r.execute("PRAGMA query_only").fetchone()[0] == 1
    with pytest.raises(sqlite3.OperationalError):
        r.execute("DELETE FROM plans")
    r.close()
    assert (
        list(DDL) == json.loads(Path("artifacts/t8a2/g3/design.json").read_text())["SQLite"]["ddl"]
    )


def test_busy_rollback_and_foreign_keys(tmp_path: Path) -> None:
    p = tmp_path / "obs.db"
    a = ObservationStore.create(p)
    b = ObservationStore.open(p, operation_timeout_ns=30_000_000)
    with a.transaction():
        start = time.monotonic()
        with pytest.raises(sqlite3.OperationalError):
            with b.transaction():
                pass
        assert time.monotonic() - start < 1
    with pytest.raises(sqlite3.IntegrityError):
        a.execute("INSERT INTO observation_charges VALUES(?,?,?,?)", ("attempt", "obs", "plan", 1))
    assert not a.connection.in_transaction
    a.close()
    b.close()
