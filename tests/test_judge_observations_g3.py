"""Fresh observations: existing excluded public inputs, pure contracts and mock outcomes."""

import json
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import cast

import pytest
from pydantic import ValidationError

from cmt_rl import judge_observations as module
from cmt_rl.judge_cache import JudgeCache
from cmt_rl.judge_cache_contracts import ParentBinding, RetryPolicy
from cmt_rl.judge_contracts import JudgeContractError, TransportOutcome, freeze_json, sha256
from cmt_rl.judge_observation_contracts import (
    CacheOnlyOperation,
    ClockEvidence,
    ObservationInput,
    ObservationIntegrityError,
    ObservationPlan,
    ScheduledObservation,
    StopEvidence,
)
from cmt_rl.judge_observation_store import DDL, ObservationStore
from cmt_rl.judge_observations import Observations, _Permit
from cmt_rl.judge_request import FormatNotReady, prepare_judge_request
from cmt_rl.judge_store import JudgeStore
from cmt_rl.judge_transport import MockReply, ScriptedMockTransport
from cmt_verifier.format_worker import validate_format
from tests.g1_helpers import original, snapshot, spec, tasks


class FakeClock:
    def __init__(self) -> None:
        self.wall = 1_800_000_000_000_000_000
        self.mono = 1_000_000_000

    def time_ns(self) -> int:
        return self.wall

    def monotonic_ns(self) -> int:
        return self.mono

    def advance(self, n: int) -> None:
        self.wall += n
        self.mono += n


@pytest.fixture(scope="module")
def task():  # type: ignore[no-untyped-def]
    return tasks()[0]


def enroll(service, task, n=2, key="software", budget=None):  # type: ignore[no-untyped-def]
    o = original(task)
    expected = snapshot(o)
    sp = spec()
    request = prepare_judge_request(o, expected, sp)
    plan = ObservationPlan(
        plan_key=key,
        schedule=tuple(
            ScheduledObservation(
                case_id="case", replicate_index=i, request_fingerprint=request.fingerprint, order=i
            )
            for i in range(n)
        ),
        max_submissions=n if budget is None else budget,
    )
    inputs = tuple(ObservationInput(original=o, expected=expected, spec=sp) for _ in range(n))
    registered = service.register_plan(plan, inputs)
    return registered, o, expected, inputs


@pytest.fixture
def setup(tmp_path, task):  # type: ignore[no-untyped-def]
    clock = FakeClock()
    store = ObservationStore.create(tmp_path / "obs.db", clock=clock)
    service = Observations(store)
    plan, o, expected, inputs = enroll(service, task)
    yield service, clock, plan, o, expected, inputs
    service.close()


def packet(service, plan, o, expected, i=0):  # type: ignore[no-untyped-def]
    p = service._load(plan, plan.definition.observation_id(i), o, expected)
    assert p is not None
    return p


def reserve(service, plan, o, expected, i=0):  # type: ignore[no-untyped-def]
    p = packet(service, plan, o, expected, i)
    permit = service._reserve(p, service.store.deadline())
    assert isinstance(permit, _Permit)
    return permit


def resolve(service, plan, o, expected, transport, i=0, mode="execute"):  # type: ignore[no-untyped-def]
    return service.resolve(
        plan, plan.definition.observation_id(i), o, expected, mode=mode, transport=transport
    )


def counts(service):  # type: ignore[no-untyped-def]
    return {
        t: service.store.execute("SELECT count(*) FROM " + t).fetchone()[0]
        for t in (
            "observation_attempts",
            "observation_charges",
            "observation_claims",
            "observation_deliveries",
            "observation_terminals",
            "plan_stops",
        )
    }


def test_three_fresh_identical_seeded_training_cache_malformed_middle_resume_zero(
    setup, task, tmp_path, monkeypatch
):  # type: ignore[no-untyped-def]
    service, _, _, _, _, _ = setup
    plan, o, expected, _ = enroll(service, task, n=3, key="three")
    training_store = JudgeStore.create(tmp_path / "training.db")
    cache = JudgeCache(training_store)
    parent = cache.register_parent(
        ParentBinding(
            lineage_id="training",
            parent_checkpoint_sha256=sha256(b"cp"),
            expected_next_step=1,
            policy_snapshot_sha256=o.identity.policy_snapshot_sha256,
            batch_snapshot_sha256=o.identity.batch_sha256,
            execution_config_sha256=sha256(b"cfg"),
        ),
        RetryPolicy(),
        1,
    )
    assert (
        cache.resolve(
            o,
            expected,
            spec(),
            parent,
            mode="execute",
            transport=ScriptedMockTransport((MockReply(),)),
        ).score_ticks
        == 4
    )
    before = training_store.connection.total_changes

    def no_cache(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("G3 must not touch training cache")

    monkeypatch.setattr(JudgeCache, "resolve", no_cache)
    monkeypatch.setattr(JudgeCache, "lookup", no_cache)
    mock = ScriptedMockTransport(
        (
            MockReply(raw_response=b'{"score":0}'),
            MockReply(raw_response=b"bad JSON"),
            MockReply(raw_response=b'{"score":0.75}'),
        )
    )
    outcomes = [resolve(service, plan, o, expected, mock, i) for i in range(3)]
    assert [r.state for r in outcomes] == ["valid", "unavailable", "valid"]
    assert [r.score_ticks for r in outcomes] == [0, None, 3]
    assert all(r.provenance == "new_terminal" for r in outcomes)
    assert len(mock.calls) == 3
    assert {call.attempt.observation_id for call in mock.calls} == {
        plan.definition.observation_id(i) for i in range(3)
    }
    assert all(
        call.attempt.mode == "calibration" and call.attempt.attempt_number == 1
        for call in mock.calls
    )
    for i in range(3):
        old = resolve(service, plan, o, expected, mock, i)
        assert old.provenance == "historical" and old.score_ticks == outcomes[i].score_ticks
    assert len(mock.calls) == 3 and training_store.connection.total_changes == before
    status = service.status(plan.plan_digest)
    assert (
        status.charged,
        status.terminal_valid,
        status.terminal_unavailable,
        status.pending,
        status.stopped,
    ) == (3, 2, 1, 0, False)
    training_store.close()


@pytest.mark.parametrize("kind", ["clock", "integrity"])
def test_d1_pre_attempt_plan_stop_persists_no_charges(setup, tmp_path, kind):  # type: ignore[no-untyped-def]
    service, clock, plan, o, expected, _ = setup
    if kind == "clock":
        clock.wall += 2_000_000_000
    else:
        service.store.execute("DROP TRIGGER observation_requests_no_update")
        service.store.execute("UPDATE observation_requests SET wire_bytes=?", (b"changed",))
        service.store.execute(
            next(s for s in DDL if s.startswith("CREATE TRIGGER observation_requests_no_update"))
        )
    mock = ScriptedMockTransport(())
    assert resolve(service, plan, o, expected, mock).reason == "plan_stopped"
    c = counts(service)
    assert c["observation_attempts"] == c["observation_charges"] == c["observation_claims"] == 0
    row = service.store.execute("SELECT * FROM plan_stops").fetchone()
    assert row["stop_kind"] == "plan" and row["attempt_id"] is None and row["reason"] == kind
    assert row["evidence_sha"] == sha256(row["evidence_bytes"])
    reopened = Observations(ObservationStore.open(tmp_path / "obs.db", clock=FakeClock()))
    try:
        assert resolve(reopened, plan, o, expected, mock).reason == "plan_stopped"
    finally:
        reopened.close()
    assert mock.calls == ()


def test_d1_stop_optional_attempt_strict_identity_and_idempotency(setup, task):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, _ = setup
    bad_clock = ClockEvidence(wall_ns=1, monotonic_ns=1, healthy=False)
    evidence = StopEvidence(
        plan_digest=plan.plan_digest,
        stop_kind="plan",
        attempt_id=None,
        reason="clock",
        occurrence_id="occurrence",
        diagnostic_code="clock_discontinuity",
        clock=bad_clock,
    )
    with service.store.transaction():
        assert service._stop(evidence) == evidence.stop_id
        assert service._stop(evidence) == evidence.stop_id
    assert counts(service)["plan_stops"] == 1 and counts(service)["observation_attempts"] == 0
    other, oo, ee, _ = enroll(service, task, key="other")
    p = reserve(service, other, oo, ee)
    unknown = evidence.model_copy(
        update={
            "stop_kind": "attempt",
            "attempt_id": p.context.attempt_id,
            "reason": "uncertain",
            "diagnostic_code": "uncertain_intent",
        }
    )
    with pytest.raises(ObservationIntegrityError), service.store.transaction():
        service._stop(unknown)
    with pytest.raises(ValidationError):
        StopEvidence.model_validate(unknown.model_copy(update={"attempt_id": None}))
    with pytest.raises(sqlite3.IntegrityError), service.store.transaction():
        service.store.execute(
            "INSERT INTO plan_stops VALUES(?,?,?,?,?,?,?,?)",
            (
                "a" * 64,
                plan.plan_digest,
                "attempt",
                p.context.attempt_id,
                "uncertain",
                b"{}",
                "b" * 64,
                b"{}",
            ),
        )


def test_global_readonly_override_hit_miss_inflight_and_missing_file(setup, tmp_path):  # type: ignore[no-untyped-def]
    service, clock, plan, o, expected, _ = setup
    mock = ScriptedMockTransport((MockReply(raw_response=b'{"score":0}'),))
    assert resolve(service, plan, o, expected, mock).score_ticks == 0
    reader = Observations.open(tmp_path / "obs.db", global_cache_only=True, clock=clock)
    try:
        before = reader.store.connection.total_changes
        reader.store.connection.set_authorizer(
            lambda action, *_: (
                sqlite3.SQLITE_DENY
                if action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE)
                else sqlite3.SQLITE_OK
            )
        )
        assert resolve(reader, plan, o, expected, ScriptedMockTransport(())).score_ticks == 0
        assert resolve(reader, plan, o, expected, ScriptedMockTransport(()), 1).reason == "missing"
        with pytest.raises(CacheOnlyOperation):
            reader.register_plan(plan.definition, ())
        with pytest.raises(CacheOnlyOperation):
            reader.recover(plan)
        assert reader.store.connection.total_changes == before
    finally:
        reader.close()
    p = reserve(service, plan, o, expected, 1)
    clock.advance(p.context.lease_expires_unix_ns - clock.wall + 1)
    before = service.store.connection.total_changes
    assert (
        resolve(service, plan, o, expected, ScriptedMockTransport(()), 1, mode="cache_only").reason
        == "inflight"
    )
    assert service.store.connection.total_changes == before and counts(service)["plan_stops"] == 0
    missing = tmp_path / "missing.db"
    absent = Observations.open(missing, global_cache_only=True)
    try:
        assert resolve(absent, plan, o, expected, ScriptedMockTransport(())).reason == "missing"
        with pytest.raises(CacheOnlyOperation):
            absent.recover(plan)
        assert not missing.exists()
    finally:
        absent.close()


def test_unknown_intent_recovery_unavailable_stop_next_late_cannot_replace(setup):  # type: ignore[no-untyped-def]
    service, clock, plan, o, expected, _ = setup
    p = reserve(service, plan, o, expected)
    assert service._dispatch(p)
    late = ScriptedMockTransport((MockReply(),)).send(p.packet.request, p.context)
    clock.advance(p.context.lease_expires_unix_ns - clock.wall + 1)
    report = service.recover(plan)
    assert report.recovered_observation_ids == (p.packet.observation_id,) and report.stop_ids
    historical = resolve(service, plan, o, expected, ScriptedMockTransport(()))
    assert historical.state == "unavailable" and historical.reason == "uncertain"
    assert historical.provenance == "historical" and historical.score_ticks is None
    assert (
        resolve(service, plan, o, expected, ScriptedMockTransport(()), 1).reason == "plan_stopped"
    )
    result = service._commit_delivery(p, late, service.store.stamp())
    assert (
        result.state == "unavailable"
        and result.reason == "uncertain"
        and result.provenance == "historical"
    )
    assert (
        counts(service)["observation_deliveries"] == 1
        and counts(service)["observation_attempts"] == 1
    )
    assert service.recover(plan).recovered_observation_ids == ()


def test_order_budget_and_original_bindings(setup, task):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, _ = setup
    mock = ScriptedMockTransport((MockReply(),))
    assert resolve(service, plan, o, expected, mock, 1).reason == "order_blocked" and not mock.calls
    other, oo, ee, _ = enroll(service, task, n=2, key="limited", budget=1)
    assert resolve(service, other, oo, ee, mock).state == "valid"
    assert (
        resolve(service, other, oo, ee, mock, 1).reason == "budget_exhausted"
        and len(mock.calls) == 1
    )
    foreign = original(o.task, b"foreign original")
    with pytest.raises(JudgeContractError):
        resolve(service, plan, foreign, expected, mock)
    with pytest.raises(JudgeContractError):
        resolve(service, plan, foreign, snapshot(foreign), mock)
    assert not service.status(plan.plan_digest).stopped


@pytest.mark.parametrize("n", range(1, 5))
def test_atomic_reservation_rollback_every_write(setup, monkeypatch, n):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, _ = setup
    p = packet(service, plan, o, expected)
    execute = service.store.execute
    writes = 0

    def faulty(sql, values=()):  # type: ignore[no-untyped-def]
        nonlocal writes
        result = execute(sql, values)
        if sql.startswith(("INSERT", "UPDATE")):
            writes += 1
            if writes == n:
                raise sqlite3.OperationalError("injected reserve rollback")
        return result

    monkeypatch.setattr(service.store, "execute", faulty)
    with pytest.raises(sqlite3.OperationalError):
        service._reserve(p, service.store.deadline())
    assert all(v == 0 for v in counts(service).values())
    monkeypatch.setattr(service.store, "execute", execute)
    assert isinstance(service._reserve(p, service.store.deadline()), _Permit)


@pytest.mark.parametrize("n", range(1, 6))
def test_atomic_terminal_rollback_every_success_write(setup, monkeypatch, n):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, _ = setup
    p = reserve(service, plan, o, expected)
    assert service._dispatch(p)
    out = ScriptedMockTransport((MockReply(),)).send(p.packet.request, p.context)
    d = service._capture(p, out, service.store.stamp())
    execute = service.store.execute
    writes = 0

    def faulty(sql, values=()):  # type: ignore[no-untyped-def]
        nonlocal writes
        result = execute(sql, values)
        if sql.startswith(("INSERT", "UPDATE")):
            writes += 1
            if writes == n:
                raise sqlite3.OperationalError("injected commit rollback")
        return result

    monkeypatch.setattr(service.store, "execute", faulty)
    with pytest.raises(sqlite3.OperationalError):
        service._write_delivery(p, d)
    assert (
        counts(service)["observation_deliveries"] == counts(service)["observation_terminals"] == 0
    )
    assert counts(service)["observation_charges"] == 1
    monkeypatch.setattr(service.store, "execute", execute)
    assert service._write_delivery(p, d)


@pytest.mark.parametrize("late_commit", [False, True])
def test_late_deadline_before_lease_and_no_double_dispatch(setup, late_commit):  # type: ignore[no-untyped-def]
    service, clock, plan, o, expected, _ = setup
    p = reserve(service, plan, o, expected)
    with pytest.raises(ObservationIntegrityError):
        service._dispatch(replace(p))
    assert service._dispatch(p)
    with pytest.raises(ObservationIntegrityError):
        service._dispatch(p)
    out = ScriptedMockTransport((MockReply(),)).send(p.packet.request, p.context)
    received = service.store.stamp()
    if late_commit:
        d = service._capture(p, out, received)
    clock.advance(p.context.attempt_deadline_unix_ns - clock.wall + 1)
    assert clock.wall < p.context.lease_expires_unix_ns
    if late_commit:
        service._write_delivery(p, d)
        result = service._read_terminal(p.packet)
    else:
        result = service._commit_delivery(p, out, service.store.stamp())
    assert (
        result.state == "unavailable" and result.reason == "deadline" and result.score_ticks is None
    )


@pytest.mark.parametrize("same_observation", [True, False])
def test_two_connections_atomic_next_observation_race(setup, tmp_path, same_observation):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, _ = setup
    packets = [packet(service, plan, o, expected, i) for i in (0, 0 if same_observation else 1)]
    barrier = threading.Barrier(2)

    def contender(p):  # type: ignore[no-untyped-def]
        s = ObservationStore.open(tmp_path / "obs.db")
        fresh = Observations(s)
        try:
            barrier.wait(timeout=10)
            return isinstance(fresh._reserve(p, s.deadline()), _Permit)
        finally:
            fresh.close()

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(contender, packets))
    assert sum(results) == 1 and counts(service)["observation_charges"] == 1


PROCESS_RACE = r"""
import sys,os
from pathlib import Path
from cmt_rl.judge_observation_contracts import PlanRegistration
from cmt_rl.judge_contracts import OriginalSlotSnapshot
from cmt_rl.judge_observations import Observations
from cmt_rl.judge_transport import ScriptedMockTransport,MockReply
plan=PlanRegistration.from_json(Path(sys.argv[2]).read_text())
expected=OriginalSlotSnapshot.from_json(Path(sys.argv[3]).read_text())
service=Observations.open(Path(sys.argv[1]))
class LogMock(ScriptedMockTransport):
 def send(self,request,context):
  fd=os.open(sys.argv[5],os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
  os.write(fd,b'send\n');os.close(fd)
  return super().send(request,context)
print('READY',flush=True);assert sys.stdin.readline().strip()=='GO'
result=service.resolve(plan,plan.definition.observation_id(int(sys.argv[4])),expected.original(),expected,mode='execute',transport=LogMock((MockReply(raw_response=b'{"score":0}'),)))
print(result.model_dump_json(),flush=True);service.close()
"""


@pytest.mark.parametrize("same_observation", [True, False])
def test_fresh_process_race_one_send_budget_and_order(setup, tmp_path, task, same_observation):  # type: ignore[no-untyped-def]
    service, _, _, _, _, _ = setup
    plan, o, expected, _ = enroll(service, task, key="process-race", budget=1)
    pp = tmp_path / "plan.json"
    pp.write_text(plan.model_dump_json())
    ep = tmp_path / "original.json"
    ep.write_text(expected.model_dump_json())
    children = []
    try:
        for i in (0, 0 if same_observation else 1):
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-c",
                        PROCESS_RACE,
                        str(tmp_path / "obs.db"),
                        str(pp),
                        str(ep),
                        str(i),
                        str(tmp_path / "sends"),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        for child in children:
            assert child.stdout.readline().strip() == "READY"
        for child in children:
            child.stdin.write("GO\n")
            child.stdin.flush()
        for child in children:
            out, err = child.communicate(timeout=30)
            assert child.returncode == 0, err
            assert json.loads(out)["state"] in ("valid", "pending")
        assert (tmp_path / "sends").read_bytes() == b"send\n"
        assert service.status(plan.plan_digest).charged == 1
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.communicate()


PROCESS_CRASH = r"""
import sys,os
from pathlib import Path
from cmt_rl.judge_observation_contracts import PlanRegistration
from cmt_rl.judge_contracts import OriginalSlotSnapshot,TransportOutcome,sha256
from cmt_rl.judge_observations import Observations,_Permit
from cmt_rl.judge_transport import ScriptedMockTransport,MockReply
plan=PlanRegistration.from_json(Path(sys.argv[2]).read_text())
expected=OriginalSlotSnapshot.from_json(Path(sys.argv[3]).read_text())
service=Observations.open(Path(sys.argv[1]));s=service.store;stage=sys.argv[4]
p=service._load(plan,plan.definition.observation_id(0),expected.original(),expected)
execute=s.execute
if stage=='reservation_rollback':
 def fault(sql,values=()):
  result=execute(sql,values)
  if sql.startswith('INSERT INTO observation_charges'):os._exit(71)
  return result
 s.execute=fault
permit=service._reserve(p,s.deadline());assert isinstance(permit,_Permit)
if stage=='intent':os._exit(71)
assert service._dispatch(permit)
if stage=='dispatch':os._exit(71)
if stage=='stop_rollback':
 out=TransportOutcome(attempt=permit.context,state='unavailable',reason='unknown_execution',execution='uncertain',raw_response_sha256=sha256(b''))
else:out=ScriptedMockTransport((MockReply(raw_response=b'{"score":0}'),)).send(p.request,permit.context)
if stage=='returned':os._exit(71)
if stage in ('terminal_rollback','stop_rollback'):
 def fault(sql,values=()):
  result=execute(sql,values)
  target='INSERT INTO plan_stops'
  if stage=='terminal_rollback': target='INSERT INTO observation_terminals'
  if sql.startswith(target):os._exit(71)
  return result
 s.execute=fault
assert service._commit_delivery(permit,out,s.stamp()).state=='valid'
os._exit(71)
"""


@pytest.mark.parametrize(
    "stage",
    [
        "reservation_rollback",
        "intent",
        "dispatch",
        "returned",
        "terminal_rollback",
        "stop_rollback",
        "success",
    ],
)
def test_fresh_process_crash_recovery_no_resubmit(setup, tmp_path, stage):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, _ = setup
    pp = tmp_path / "plan.json"
    pp.write_text(plan.model_dump_json())
    ep = tmp_path / "original.json"
    ep.write_text(expected.model_dump_json())
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            PROCESS_CRASH,
            str(tmp_path / "obs.db"),
            str(pp),
            str(ep),
            stage,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 71, result.stderr
    mock = ScriptedMockTransport(())
    if stage == "reservation_rollback":
        assert counts(service)["observation_charges"] == 0
        assert resolve(service, plan, o, expected, mock, mode="cache_only").reason == "missing"
    elif stage == "success":
        old = resolve(service, plan, o, expected, mock)
        assert old.state == "valid" and old.score_ticks == 0 and old.provenance == "historical"
        assert service.recover(plan).recovered_observation_ids == ()
    else:
        report = service.recover(plan)
        assert report.recovered_observation_ids == (plan.definition.observation_id(0),)
        assert resolve(service, plan, o, expected, mock).state == "unavailable"
        assert resolve(service, plan, o, expected, mock, 1).reason == "plan_stopped"
        assert counts(service)["observation_deliveries"] == 0
        assert service.status(plan.plan_digest).charged == 1
    assert mock.calls == ()


@pytest.mark.parametrize(
    "failure", ["format", "envelope", "serialization", "bare_ticks", "foreign_context", "execution"]
)
def test_every_returned_delivery_retained_no_false_valid(setup, monkeypatch, failure):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, _ = setup
    p = reserve(service, plan, o, expected)
    assert service._dispatch(p)
    out = ScriptedMockTransport((MockReply(raw_response=b'{"score":0}'),)).send(
        p.packet.request, p.context
    )
    if failure == "format":
        invalid = validate_format(o.format_request, original(o.task, b"bad final").completion)

        def broken(*a, **kw):  # type: ignore[no-untyped-def]
            raise FormatNotReady(invalid)

        monkeypatch.setattr(module, "score_transport_outcome", broken)
    elif failure == "envelope":
        out = out.model_copy(update={"usage_json": freeze_json({"padding": "x" * 200000})})
    elif failure == "serialization":

        def broken(*a, **kw):  # type: ignore[no-untyped-def]
            raise ValueError("injected serializer failure")

        monkeypatch.setattr(TransportOutcome, "model_dump_json", broken)
    elif failure == "bare_ticks":
        out = cast(TransportOutcome, 4)
    elif failure == "foreign_context":
        out = out.model_copy(
            update={"attempt": out.attempt.model_copy(update={"observation_id": "foreign"})}
        )
    elif failure == "execution":
        out = out.model_copy(update={"execution": "uncertain"})
    result = service._commit_delivery(p, out, service.store.stamp())
    assert result.state == "unavailable" and result.score_ticks is None
    row = service.store.execute("SELECT * FROM observation_deliveries").fetchone()
    assert row["score_ticks"] is None
    if failure != "bare_ticks":
        assert row["raw_bytes"] == b'{"score":0}'
    assert row["raw_sha"] == sha256(row["raw_bytes"])
    if failure == "envelope":
        assert json.loads(row["record_bytes"])["envelope_status"] == "oversize"
    if failure == "serialization":
        assert json.loads(row["record_bytes"])["envelope_status"] == "serialization_failed"
    diagnostic = service.read_observation(plan.plan_digest, p.packet.observation_id)
    assert (
        bytes.fromhex(json.loads(diagnostic.deliveries_json[0])["raw_bytes"]["hex"])
        == row["raw_bytes"]
    )


@pytest.mark.parametrize("size", [60000, 65536])
def test_exact_raw_envelope_diagnostics_reopen(setup, tmp_path, size):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, _ = setup
    p = reserve(service, plan, o, expected)
    assert service._dispatch(p)
    out = ScriptedMockTransport((MockReply(raw_response=b"x" * size),)).send(
        p.packet.request, p.context
    )
    serialized = out.model_dump_json().encode()
    result = service._commit_delivery(p, out, service.store.stamp())
    assert result.state == "unavailable"
    opened = Observations.open(tmp_path / "obs.db", global_cache_only=True)
    try:
        evidence = json.loads(
            opened.read_observation(plan.plan_digest, p.packet.observation_id).deliveries_json[0]
        )
        assert bytes.fromhex(evidence["raw_bytes"]["hex"]) == out.raw_response
        assert bytes.fromhex(evidence["record_bytes"]["hex"]) == serialized
        assert (
            evidence["raw_sha"] == sha256(out.raw_response)
            and evidence["capture_scope"] == "complete"
        )
        historical = resolve(opened, plan, o, expected, ScriptedMockTransport(()))
        assert historical.state == "unavailable" and historical.provenance == "historical"
    finally:
        opened.close()


@pytest.mark.parametrize("target", [262144, 262145])
def test_exact_replay_admission_boundary(setup, tmp_path, target):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, _ = setup
    p = reserve(service, plan, o, expected)
    assert service._dispatch(p)
    out = ScriptedMockTransport((MockReply(),)).send(p.packet.request, p.context)
    found = None
    for width in range(1, 5):
        lo, hi = 0, 200000
        while lo <= hi:
            n = (lo + hi) // 2
            trial = out.model_copy(
                update={
                    "provider_request_id": "p" * width,
                    "usage_json": freeze_json({"padding": "x" * n}),
                }
            )
            size = len(trial.model_dump_json().encode())
            if size == target:
                found = trial
                break
            if size < target:
                lo = n + 1
            else:
                hi = n - 1
        if found is not None:
            break
    assert found is not None
    result = service._commit_delivery(p, found, service.store.stamp())
    assert result.state == ("valid" if target == 262144 else "unavailable")
    opened = Observations.open(tmp_path / "obs.db", global_cache_only=True)
    try:
        replay = resolve(opened, plan, o, expected, ScriptedMockTransport(()))
        assert replay.state == result.state and replay.provenance == "historical"
        row = json.loads(
            opened.read_observation(plan.plan_digest, p.packet.observation_id).deliveries_json[0]
        )
        record = bytes.fromhex(row["record_bytes"]["hex"])
        if target == 262144:
            assert record == found.model_dump_json().encode()
        else:
            assert json.loads(record)["serialized_bytes"] == 262145
    finally:
        opened.close()


def test_validator_scorer_transport_outside_sqlite_writer(setup, tmp_path, monkeypatch, task):  # type: ignore[no-untyped-def]
    service, _, _, _, _, _ = setup
    calls = []

    def guard(function):  # type: ignore[no-untyped-def]
        def wrapped(*a, **kw):  # type: ignore[no-untyped-def]
            assert not service.store.connection.in_transaction
            independent = ObservationStore.open(tmp_path / "obs.db")
            with independent.transaction():
                pass
            independent.close()
            calls.append(function.__name__)
            return function(*a, **kw)

        return wrapped

    for name in ["prepare_judge_request", "validate_prepared_request", "score_transport_outcome"]:
        monkeypatch.setattr(module, name, guard(getattr(module, name)))
    from cmt_rl import judge_binding

    monkeypatch.setattr(judge_binding, "validate_format", guard(judge_binding.validate_format))
    plan, o, expected, _ = enroll(service, task, key="guarded")

    class GuardMock(ScriptedMockTransport):
        def send(self, request, context):  # type: ignore[no-untyped-def]
            assert not service.store.connection.in_transaction
            calls.append("transport")
            return super().send(request, context)

    assert resolve(service, plan, o, expected, GuardMock((MockReply(),))).state == "valid"
    assert {
        "prepare_judge_request",
        "validate_prepared_request",
        "score_transport_outcome",
        "validate_format",
        "transport",
    } <= set(calls)


@pytest.mark.parametrize("n", range(1, 6))
def test_unknown_recovery_atomic_stop_terminal_rollback(setup, monkeypatch, n):  # type: ignore[no-untyped-def]
    service, clock, plan, o, expected, _ = setup
    p = reserve(service, plan, o, expected)
    clock.advance(p.context.lease_expires_unix_ns - clock.wall + 1)
    execute = service.store.execute
    writes = 0

    def faulty(sql, values=()):  # type: ignore[no-untyped-def]
        nonlocal writes
        result = execute(sql, values)
        if sql.startswith(("INSERT", "UPDATE")):
            writes += 1
            if writes == n:
                raise sqlite3.OperationalError("stop/terminal atomic rollback")
        return result

    monkeypatch.setattr(service.store, "execute", faulty)
    with pytest.raises(sqlite3.OperationalError):
        service.recover(plan)
    assert counts(service)["observation_charges"] == 1
    assert counts(service)["plan_stops"] == counts(service)["observation_terminals"] == 0
    monkeypatch.setattr(service.store, "execute", execute)
    assert service.recover(plan).recovered_observation_ids == (p.packet.observation_id,)


def test_plan_level_stop_rollback_no_synthetic_attempt(setup, monkeypatch):  # type: ignore[no-untyped-def]
    service, clock, plan, o, expected, _ = setup
    clock.wall += 2_000_000_000
    execute = service.store.execute

    def fail_stop(sql, values=()):  # type: ignore[no-untyped-def]
        result = execute(sql, values)
        if sql.startswith("INSERT INTO plan_stops"):
            raise sqlite3.OperationalError("failed halt commit")
        return result

    monkeypatch.setattr(service.store, "execute", fail_stop)
    assert resolve(service, plan, o, expected, ScriptedMockTransport(())).reason == "storage"
    assert all(v == 0 for v in counts(service).values())
    monkeypatch.setattr(service.store, "execute", execute)
    assert resolve(service, plan, o, expected, ScriptedMockTransport(())).reason == "plan_stopped"
    assert counts(service)["plan_stops"] == 1 and counts(service)["observation_attempts"] == 0


def test_all_populated_tables_immutable_claim_reset_rejected(setup):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, _ = setup
    assert (
        resolve(service, plan, o, expected, ScriptedMockTransport((MockReply(),))).state == "valid"
    )
    unknown = MockReply(state="unavailable", reason="unknown_execution", execution="uncertain")
    assert (
        resolve(service, plan, o, expected, ScriptedMockTransport((unknown,)), 1).state
        == "unavailable"
    )
    for table in [
        "observation_meta",
        "plans",
        "observation_requests",
        "planned_observations",
        "observation_attempts",
        "observation_charges",
        "observation_events",
        "observation_deliveries",
        "observation_terminals",
        "plan_stops",
    ]:
        assert service.store.execute("SELECT count(*) FROM " + table).fetchone()[0] > 0
        col = service.store.execute("PRAGMA table_info(" + table + ")").fetchone()["name"]
        for sql in ["DELETE FROM " + table, "UPDATE " + table + " SET " + col + "=" + col]:
            with pytest.raises(sqlite3.IntegrityError):
                service.store.execute(sql)
    for sql in [
        "DELETE FROM observation_claims",
        "UPDATE observation_claims SET fence=2",
        "UPDATE observation_claims SET token='other'",
        "UPDATE observation_claims SET state='active'",
    ]:
        with pytest.raises(sqlite3.IntegrityError):
            service.store.execute(sql)


def test_maximum_admitted_completion_replays_exactly(setup, task, tmp_path):  # type: ignore[no-untyped-def]
    from tests.g1_helpers import candidate

    service, _, _, _, _, _ = setup
    base = candidate(task)
    raw = b"x" * (32768 - len(base)) + base
    o = original(task, raw)
    expected = snapshot(o)
    sp = spec()
    prepared = prepare_judge_request(o, expected, sp)
    definition = ObservationPlan(
        plan_key="maxraw",
        schedule=(
            ScheduledObservation(
                case_id="max", replicate_index=0, request_fingerprint=prepared.fingerprint, order=0
            ),
        ),
        max_submissions=1,
    )
    plan = service.register_plan(
        definition, (ObservationInput(original=o, expected=expected, spec=sp),)
    )
    assert len(o.completion.raw) == 32768
    assert (
        resolve(
            service,
            plan,
            o,
            expected,
            ScriptedMockTransport((MockReply(raw_response=b'{"score":0}'),)),
        ).score_ticks
        == 0
    )
    reopened = Observations.open(tmp_path / "obs.db", global_cache_only=True)
    try:
        result = resolve(reopened, plan, o, expected, ScriptedMockTransport(()))
        assert result.score_ticks == 0 and result.provenance == "historical"
    finally:
        reopened.close()


@pytest.mark.parametrize("method", ["time_ns", "monotonic_ns"])
def test_invalid_clock_samples_no_fabricated_timestamps_or_attempts(setup, monkeypatch, method):  # type: ignore[no-untyped-def]
    service, clock, plan, o, expected, _ = setup
    monkeypatch.setattr(clock, method, lambda: True)
    assert resolve(service, plan, o, expected, ScriptedMockTransport(())).reason == "plan_stopped"
    row = service.store.execute("SELECT clock_bytes FROM plan_stops").fetchone()
    evidence = ClockEvidence.from_json(row[0])
    assert not evidence.healthy
    assert (evidence.wall_ns if method == "time_ns" else evidence.monotonic_ns) is None
    assert counts(service)["observation_attempts"] == counts(service)["observation_charges"] == 0


def test_clock_stop_binds_existing_attempt_without_replacement(setup):  # type: ignore[no-untyped-def]
    service, clock, plan, o, expected, _ = setup
    p = reserve(service, plan, o, expected)
    clock.wall += 2_000_000_000
    service.recover(plan)
    row = service.store.execute("SELECT stop_kind,attempt_id,reason FROM plan_stops").fetchone()
    assert tuple(row) == ("attempt", p.context.attempt_id, "clock")
    assert (
        counts(service)["observation_charges"] == 1 and counts(service)["observation_attempts"] == 1
    )
    assert resolve(service, plan, o, expected, ScriptedMockTransport(())).reason == "plan_stopped"


def test_registration_idempotent_immutable_and_all_inputs_before_publish(setup, task):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, inputs = setup
    before = service.store.connection.total_changes
    assert service.register_plan(plan.definition, inputs) == plan
    assert service.store.connection.total_changes == before
    changed = plan.definition.model_copy(update={"max_submissions": 1})
    with pytest.raises(ObservationIntegrityError):
        service.register_plan(changed, inputs)
    foreign = original(task, b"changed original")
    new = plan.definition.model_copy(update={"plan_key": "invalid-new"})
    with pytest.raises(JudgeContractError):
        service.register_plan(new, (inputs[0], inputs[1].model_copy(update={"original": foreign})))
    assert (
        service.store.execute("SELECT 1 FROM plans WHERE plan_key=?", ("invalid-new",)).fetchone()
        is None
    )
    with pytest.raises(ObservationIntegrityError):
        service.register_plan(plan.definition, list(inputs))


def test_replay_corruption_fail_closed_no_healing(setup):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, _ = setup
    assert (
        resolve(service, plan, o, expected, ScriptedMockTransport((MockReply(),))).state == "valid"
    )
    service.store.execute("DROP TRIGGER observation_terminals_no_update")
    service.store.execute("UPDATE observation_terminals SET proof_bytes=?", (b"{}",))
    service.store.execute(
        next(s for s in DDL if s.startswith("CREATE TRIGGER observation_terminals_no_update"))
    )
    before = service.store.connection.total_changes
    with pytest.raises(ObservationIntegrityError):
        resolve(service, plan, o, expected, ScriptedMockTransport(()), mode="cache_only")
    assert service.store.connection.total_changes == before


@pytest.mark.parametrize("body", [b"", b'{"score":1}'])
@pytest.mark.parametrize("truncated", [True, False])
def test_science_p1_length_known_complete_unavailable_reopen_no_resend_next_original(
    setup, tmp_path, body, truncated
):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, _ = setup
    mock = ScriptedMockTransport(
        (
            MockReply(raw_response=body, finish_reason="length", truncated=truncated),
            MockReply(raw_response=b'{"score":0}'),
        )
    )
    first = resolve(service, plan, o, expected, mock)
    assert (
        first.state == "unavailable"
        and first.score_ticks is None
        and first.provenance == "new_terminal"
    )
    assert counts(service)["plan_stops"] == 0 and counts(service)["observation_charges"] == 1
    row = service.store.execute("SELECT * FROM observation_deliveries").fetchone()
    assert row["raw_bytes"] == body and row["score_ticks"] is None
    saved = TransportOutcome.from_json(row["record_bytes"])
    assert saved.finish_reason == "length" and saved.truncated == truncated
    reopened = Observations.open(tmp_path / "obs.db")
    try:
        historical = resolve(reopened, plan, o, expected, ScriptedMockTransport(()))
        assert historical.state == "unavailable" and historical.score_ticks is None
        assert historical.provenance == "historical"
        second = resolve(reopened, plan, o, expected, mock, 1)
        assert second.state == "valid" and second.score_ticks == 0
        assert reopened.status(plan.plan_digest).charged == 2
        assert not reopened.status(plan.plan_digest).stopped
        assert resolve(reopened, plan, o, expected, ScriptedMockTransport(())).score_ticks is None
    finally:
        reopened.close()
    assert len(mock.calls) == 2


@pytest.mark.parametrize(
    "change",
    [
        {"capture_complete": False},
        {"attest_identity": False},
        {"execution": "uncertain"},
        {"finish_reason": "unreviewed_finish"},
    ],
)
def test_science_p1_unknown_incomplete_foreign_length_still_stops(setup, change):  # type: ignore[no-untyped-def]
    service, _, plan, o, expected, _ = setup
    reply = MockReply.model_validate(
        dict(raw_response=b"", finish_reason="length", truncated=True, **change)
        if "finish_reason" not in change
        else dict(raw_response=b"", truncated=True, **change)
    )
    mock = ScriptedMockTransport((reply,))
    first = resolve(service, plan, o, expected, mock)
    assert first.state == "unavailable" and first.score_ticks is None
    assert (
        resolve(service, plan, o, expected, ScriptedMockTransport(()), 1).reason == "plan_stopped"
    )
    assert counts(service)["plan_stops"] == 1 and len(mock.calls) == 1
