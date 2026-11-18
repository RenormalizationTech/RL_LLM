"""G2 transaction/recovery tests; only already-excluded tasks or pure protocol data."""

import json
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import cast

import pytest

from cmt_rl import judge_cache as module
from cmt_rl.judge_cache import JudgeCache, _Permit
from cmt_rl.judge_cache_contracts import (
    CacheIntegrityError,
    CacheReady,
    ParentBinding,
    RetryPolicy,
)
from cmt_rl.judge_contracts import JudgeContractError, TransportOutcome, sha256
from cmt_rl.judge_request import FormatNotReady
from cmt_rl.judge_store import JudgeStore
from cmt_rl.judge_transport import MockReply, ScriptedMockTransport, TransportCapabilities
from cmt_verifier.format_worker import validate_format
from tests.g1_helpers import candidate, original, snapshot, spec, tasks


class FakeClock:
    def __init__(self) -> None:
        self.wall = 1_800_000_000_000_000_000
        self.mono = 1_000_000_000

    def time_ns(self) -> int:
        return self.wall

    def monotonic_ns(self) -> int:
        return self.mono

    def advance(self, ns: int) -> None:
        self.wall += ns
        self.mono += ns


@pytest.fixture(scope="module")
def task():  # type: ignore[no-untyped-def]
    return tasks()[0]


@pytest.fixture
def setup(tmp_path, task):  # type: ignore[no-untyped-def]
    clock = FakeClock()
    store = JudgeStore.create(tmp_path / "db", clock=clock)
    cache = JudgeCache(store)
    o = original(task)
    binding = ParentBinding(
        lineage_id="lineage",
        parent_checkpoint_sha256=sha256(b"checkpoint"),
        expected_next_step=1,
        policy_snapshot_sha256=o.identity.policy_snapshot_sha256,
        batch_snapshot_sha256=o.identity.batch_sha256,
        execution_config_sha256=sha256(b"execution"),
    )
    parent = cache.register_parent(binding, RetryPolicy(), 10)
    yield cache, clock, o, parent
    store.close()


def packet(cache, o, parent):  # type: ignore[no-untyped-def]
    return cache._prepare(o, snapshot(o), spec(), parent)


def reserve(cache, o, parent):  # type: ignore[no-untyped-def]
    permit = cache._reserve(packet(cache, o, parent), cache.store.deadline())
    assert isinstance(permit, _Permit)
    return permit


def counts(cache):  # type: ignore[no-untyped-def]
    return {
        t: cache.store.execute("SELECT count(*) FROM " + t).fetchone()[0]
        for t in ["requests", "resolutions", "attempts", "charges", "outcomes", "cache_successes"]
    }


def change_parent(cache, o, parent, **policy):  # type: ignore[no-untyped-def]
    b = parent.binding.model_copy(update={"lineage_id": parent.binding.lineage_id + "x"})
    return cache.register_parent(b, RetryPolicy(**policy), 10)


@pytest.mark.parametrize("score,ticks", [("0", 0), ("0.25", 1), ("0.5", 2), ("0.75", 3), ("1", 4)])
def test_ready_anchors_cache_and_zero_not_miss(setup, score, ticks):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    mock = ScriptedMockTransport((MockReply(raw_response=('{"score":' + score + "}").encode()),))
    r = cache.resolve(o, snapshot(o), spec(), parent, mode="execute", transport=mock)
    assert isinstance(r, CacheReady) and r.score_ticks == ticks
    r2 = cache.resolve(o, snapshot(o), spec(), parent, mode="execute", transport=mock)
    assert isinstance(r2, CacheReady) and r2.score_ticks == ticks and r2.source == "cache"
    assert len(mock.calls) == 1 and counts(cache)["charges"] == 1


def test_same_final_other_prefix_and_slot_share_resolution_budget(setup):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = reserve(cache, o, parent)
    other = original(o.task, candidate(o.task, prefix=b"Other prefix \xe2\x98\x83"), token="other")
    other = other.model_copy(
        update={
            "identity": other.identity.model_copy(
                update={
                    "policy_snapshot_sha256": o.identity.policy_snapshot_sha256,
                    "batch_sha256": o.identity.batch_sha256,
                }
            )
        }
    )
    q = packet(cache, other, parent)
    assert q.fingerprint == p.packet.fingerprint and q.resolution_id == p.packet.resolution_id
    assert q.resolution_binding == p.packet.resolution_binding
    assert cache._reserve(q, cache.store.deadline()).reason == "inflight"
    assert counts(cache)["resolutions"] == 1 and counts(cache)["charges"] == 1
    with pytest.raises(JudgeContractError):
        cache.resolve(other, snapshot(o), spec(), parent, mode="cache_only")
    assert counts(cache)["charges"] == 1


def test_cache_only_hit_miss_inflight_no_application_writes(setup, tmp_path):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup

    class NoSend:
        capabilities = TransportCapabilities()

        def send(self, *args):  # type: ignore[no-untyped-def]
            raise AssertionError("No cache-only transport")

    before = cache.store.connection.total_changes
    assert (
        cache.resolve(o, snapshot(o), spec(), parent, mode="cache_only", transport=NoSend()).reason
        == "miss"
    )
    assert cache.store.connection.total_changes == before
    permit = reserve(cache, o, parent)
    before = cache.store.connection.total_changes
    assert cache.lookup(o, snapshot(o), spec()).reason == "inflight"
    assert cache.store.connection.total_changes == before
    missing = tmp_path / "missing.db"
    assert (
        JudgeCache.lookup_path(missing, o, snapshot(o), spec()).reason == "miss"
        and not missing.exists()
    )
    assert cache._dispatch(permit)
    out = ScriptedMockTransport((MockReply(),)).send(permit.packet.request, permit.context)
    assert cache._commit_delivery(permit, out, cache.store.stamp()).state == "ready"
    before = cache.store.connection.total_changes
    cache.store.connection.set_authorizer(
        lambda action, *_: (
            sqlite3.SQLITE_DENY
            if action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE)
            else sqlite3.SQLITE_OK
        )
    )
    assert (
        cache.resolve(
            o, snapshot(o), spec(), parent, mode="cache_only", transport=NoSend()
        ).score_ticks
        == 4
    )
    assert cache.store.connection.total_changes == before
    cache.store.connection.set_authorizer(None)


def test_default_unknown_recovery_restart_and_new_parent_stop(setup, tmp_path):  # type: ignore[no-untyped-def]
    cache, clock, o, parent = setup
    p = reserve(cache, o, parent)
    clock.advance(66_000_000_000)
    assert cache.recover(parent).uncertain_attempt_ids == (p.context.attempt_id,)
    assert cache.recover(parent).uncertain_attempt_ids == (p.context.attempt_id,)
    other = change_parent(
        cache, o, parent, ambiguity_mode="bounded_duplicate", max_ambiguous_duplicates=3
    )
    assert cache._reserve(packet(cache, o, other), cache.store.deadline()).reason == "uncertain"
    store = JudgeStore.open(tmp_path / "db", clock=clock)
    try:
        fresh = JudgeCache(store)
        assert (
            fresh.resolve(
                o, snapshot(o), spec(), parent, mode="execute", transport=ScriptedMockTransport(())
            ).reason
            == "uncertain"
        )
        assert counts(fresh)["attempts"] == 1 and counts(fresh)["charges"] == 1
    finally:
        store.close()


def test_opted_in_b_wins_and_late_a_cannot_close_b(setup):  # type: ignore[no-untyped-def]
    cache, clock, o, base = setup
    parent = change_parent(
        cache,
        o,
        base,
        max_attempts=3,
        ambiguity_mode="bounded_duplicate",
        max_ambiguous_duplicates=1,
    )
    a = reserve(cache, o, parent)
    assert cache._dispatch(a)
    late = ScriptedMockTransport((MockReply(raw_response=b'{"score":0}'),)).send(
        a.packet.request, a.context
    )
    clock.advance(66_000_000_000)
    b = reserve(cache, o, parent)
    assert b.context.fence_epoch == 2 and cache._dispatch(b)
    late_result = cache._commit_delivery(a, late, cache.store.stamp())
    assert late_result.state == "unavailable"
    assert cache.store.execute("SELECT attempt_id,state FROM claims").fetchone()[:] == (
        b.context.attempt_id,
        "active",
    )
    win = ScriptedMockTransport((MockReply(raw_response=b'{"score":0.75}'),)).send(
        b.packet.request, b.context
    )
    assert cache._commit_delivery(b, win, cache.store.stamp()).score_ticks == 3
    assert cache.lookup(o, snapshot(o), spec()).score_ticks == 3
    assert counts(cache)["outcomes"] == 2 and counts(cache)["charges"] == 2


def test_ambiguity_cap_cannot_branch_or_reset_with_new_parent(setup):  # type: ignore[no-untyped-def]
    cache, clock, o, base = setup
    a_parent = change_parent(
        cache,
        o,
        base,
        max_attempts=4,
        ambiguity_mode="bounded_duplicate",
        max_ambiguous_duplicates=1,
    )
    a = reserve(cache, o, a_parent)
    clock.advance(66_000_000_000)
    b_parent = change_parent(
        cache,
        o,
        a_parent,
        max_attempts=4,
        ambiguity_mode="bounded_duplicate",
        max_ambiguous_duplicates=9,
    )
    b = reserve(cache, o, b_parent)
    clock.advance(66_000_000_000)
    c_parent = change_parent(
        cache,
        o,
        b_parent,
        max_attempts=4,
        ambiguity_mode="bounded_duplicate",
        max_ambiguous_duplicates=9,
    )
    assert cache._reserve(packet(cache, o, c_parent), cache.store.deadline()).reason == "uncertain"
    assert counts(cache)["charges"] == 2
    row = cache.store.execute(
        "SELECT ambiguous_root_id,ambiguous_depth FROM attempts WHERE attempt_id=?",
        (b.context.attempt_id,),
    ).fetchone()
    assert tuple(row) == (a.context.attempt_id, 1)


@pytest.mark.parametrize("commit_late", [False, True])
def test_attempt_deadline_before_unexpired_lease_rejects(setup, commit_late):  # type: ignore[no-untyped-def]
    cache, clock, o, parent = setup
    p = reserve(cache, o, parent)
    assert cache._dispatch(p)
    response = ScriptedMockTransport((MockReply(),)).send(p.packet.request, p.context)
    received = cache.store.stamp()
    if commit_late:
        delivery = cache._capture(p, response, received)
        clock.advance(p.context.attempt_deadline_unix_ns - clock.wall + 1_000_000_000)
        r = cache._write_delivery(p, delivery)
    else:
        clock.advance(p.context.attempt_deadline_unix_ns - clock.wall + 1_000_000_000)
        r = cache._commit_delivery(p, response, cache.store.stamp())
    assert clock.wall < p.context.lease_expires_unix_ns
    assert r.state == "unavailable" and counts(cache)["cache_successes"] == 0
    assert counts(cache)["outcomes"] == 1


@pytest.mark.parametrize("n", range(1, 7))
def test_reservation_rollback_at_every_write(setup, monkeypatch, n):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = packet(cache, o, parent)
    execute = cache.store.execute
    writes = 0

    def fault(sql, values=()):  # type: ignore[no-untyped-def]
        nonlocal writes
        result = execute(sql, values)
        if sql.startswith(("INSERT", "UPDATE")):
            writes += 1
            if writes == n:
                raise sqlite3.OperationalError("injected write fault")
        return result

    monkeypatch.setattr(cache.store, "execute", fault)
    with pytest.raises(sqlite3.OperationalError):
        cache._reserve(p, cache.store.deadline())
    assert counts(cache) == dict.fromkeys(counts(cache), 0)
    monkeypatch.setattr(cache.store, "execute", execute)
    assert isinstance(cache._reserve(p, cache.store.deadline()), _Permit)


@pytest.mark.parametrize("n", range(1, 6))
def test_commit_rollback_all_writes_preserves_intent(setup, monkeypatch, n):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = reserve(cache, o, parent)
    assert cache._dispatch(p)
    response = ScriptedMockTransport((MockReply(),)).send(p.packet.request, p.context)
    delivery = cache._capture(p, response, cache.store.stamp())
    execute = cache.store.execute
    writes = 0

    def fault(sql, values=()):  # type: ignore[no-untyped-def]
        nonlocal writes
        result = execute(sql, values)
        if sql.startswith(("INSERT", "UPDATE")):
            writes += 1
            if writes == n:
                raise sqlite3.OperationalError("commit fault")
        return result

    monkeypatch.setattr(cache.store, "execute", fault)
    # outcome, failure classification, success, accepted event, claim close
    with pytest.raises(sqlite3.OperationalError):
        cache._write_delivery(p, delivery)
    assert counts(cache)["outcomes"] == 0 and counts(cache)["charges"] == 1
    monkeypatch.setattr(cache.store, "execute", execute)
    assert cache._write_delivery(p, delivery).state == "ready"
    assert cache.lookup(o, snapshot(o), spec()).state == "ready"


@pytest.mark.parametrize("failure", ["format", "scorer", "forged", "large", "bare_ticks"])
def test_delivery_preserved_even_on_revalidation_failure(setup, monkeypatch, failure):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = reserve(cache, o, parent)
    assert cache._dispatch(p)
    response = ScriptedMockTransport((MockReply(raw_response=b'{"score":0}'),)).send(
        p.packet.request, p.context
    )
    if failure == "forged":
        response = response.model_copy(
            update={"score_content": b'{"score":1}', "score_content_sha256": sha256(b'{"score":1}')}
        )
    if failure == "large":
        response = response.model_copy(update={"raw_response": b"x" * 70000})
    if failure == "bare_ticks":
        response = cast(TransportOutcome, 4)
    if failure in ("format", "scorer"):
        invalid = validate_format(o.format_request, original(o.task, b"invalid").completion)

        def broken(*args, **kwargs):  # type: ignore[no-untyped-def]
            raise FormatNotReady(invalid)

        monkeypatch.setattr(module, "score_transport_outcome", broken)
    result = cache._commit_delivery(p, response, cache.store.stamp())
    assert result.state == "unavailable" and counts(cache)["outcomes"] == 1
    row = cache.store.execute("SELECT * FROM outcomes").fetchone()
    if failure not in ("large", "bare_ticks"):
        assert row["raw_bytes"] == b'{"score":0}'
    if failure == "large":
        assert (
            len(row["raw_bytes"]) == 65536
            and row["capture_scope"] == "prefix"
            and row["total_bytes"] == 70000
        )
    assert row["raw_sha"] == sha256(row["raw_bytes"]) and row["score_ticks"] is None


def test_no_g1_or_transport_under_writer_and_slow_validator_allows_other_writer(
    setup, monkeypatch, tmp_path
):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    real_prepare = module.prepare_judge_request
    real_validate = module.validate_prepared_request
    real_score = module.score_transport_outcome
    calls = []

    def guard(f):  # type: ignore[no-untyped-def]
        def wrapped(*a, **kw):  # type: ignore[no-untyped-def]
            assert not cache.store.connection.in_transaction
            calls.append(f.__name__)
            other = JudgeStore.open(tmp_path / "db")
            with other.transaction():
                pass
            other.close()
            return f(*a, **kw)

        return wrapped

    monkeypatch.setattr(module, "prepare_judge_request", guard(real_prepare))
    monkeypatch.setattr(module, "validate_prepared_request", guard(real_validate))
    monkeypatch.setattr(module, "score_transport_outcome", guard(real_score))

    class Guarded(ScriptedMockTransport):
        def send(self, request, context):  # type: ignore[no-untyped-def]
            assert not cache.store.connection.in_transaction
            calls.append("transport")
            return super().send(request, context)

    r = cache.resolve(
        o, snapshot(o), spec(), parent, mode="execute", transport=Guarded((MockReply(),))
    )
    assert r.state == "ready" and set(calls) == {
        "prepare_judge_request",
        "validate_prepared_request",
        "score_transport_outcome",
        "transport",
    }


@pytest.mark.parametrize("same_request", [True, False])
def test_two_connections_race_last_budget_unit(setup, tmp_path, same_request):  # type: ignore[no-untyped-def]
    cache, _, o, base = setup
    parent = cache.register_parent(
        base.binding.model_copy(update={"lineage_id": "race"}), RetryPolicy(), 1
    )
    o2 = o if same_request else original(o.task, candidate(o.task, spelling="1/3"))
    # Prepare immutable packets before racing SQLite acquisition, no worker under the lock.
    p1 = packet(cache, o, parent)
    p2 = packet(cache, o2, parent)
    barrier = threading.Barrier(2)

    def contender(p):  # type: ignore[no-untyped-def]
        s = JudgeStore.open(tmp_path / "db")
        try:
            c = JudgeCache(s)
            barrier.wait(timeout=10)
            r = c._reserve(p, s.deadline())
            return isinstance(r, _Permit)
        finally:
            s.close()

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(contender, [p1, p2]))
    assert sum(results) == 1 and counts(cache)["charges"] == 1


PROCESS_RACE = r"""
import json,sys,os
from pathlib import Path
from cmt_rl.judge_store import JudgeStore
from cmt_rl.judge_cache import JudgeCache
from cmt_rl.judge_cache_contracts import ParentRegistration
from cmt_rl.judge_request import PreparedJudgeRequest
from cmt_rl.judge_transport import ScriptedMockTransport,MockReply
p=PreparedJudgeRequest.from_json(Path(sys.argv[2]).read_text())
parent=ParentRegistration.from_json(Path(sys.argv[3]).read_text())
s=JudgeStore.open(Path(sys.argv[1]));c=JudgeCache(s)
class LogMock(ScriptedMockTransport):
 def send(self,request,context):
  fd=os.open(sys.argv[4],os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
  os.write(fd,b'send\n');os.close(fd)
  return super().send(request,context)
print('READY',flush=True)
assert sys.stdin.readline().strip()=='GO'
r=c.resolve(p.original_snapshot.original(),p.original_snapshot,p.spec,parent,mode='execute',transport=LogMock((MockReply(),)))
print(r.model_dump_json(),flush=True);s.close()
"""


@pytest.mark.parametrize("same_request", [True, False])
def test_fresh_process_races_send_once(setup, tmp_path, same_request):  # type: ignore[no-untyped-def]
    cache, _, o, base = setup
    parent = cache.register_parent(
        base.binding.model_copy(update={"lineage_id": "process-race"}), RetryPolicy(), 1
    )
    p1 = packet(cache, o, parent)
    o2 = o if same_request else original(o.task, candidate(o.task, spelling="1/3"))
    p2 = packet(cache, o2, parent)
    parent_path = tmp_path / "parent.json"
    parent_path.write_text(parent.model_dump_json())
    children = []
    try:
        for i, p in enumerate([p1, p2]):
            packet_path = tmp_path / f"packet{i}.json"
            packet_path.write_bytes(p.prepared_json)
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    PROCESS_RACE,
                    str(tmp_path / "db"),
                    str(packet_path),
                    str(parent_path),
                    str(tmp_path / "sends"),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            children.append(child)
        for child in children:
            assert child.stdout.readline().strip() == "READY"
        for child in children:
            child.stdin.write("GO\n")
            child.stdin.flush()
        for child in children:
            out, err = child.communicate(timeout=30)
            assert child.returncode == 0, err
            assert json.loads(out)["state"] in ("ready", "unavailable")
        assert (tmp_path / "sends").read_bytes() == b"send\n" and counts(cache)["charges"] == 1
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.communicate()


PROCESS_CRASH = r"""
import sys,os
from pathlib import Path
from cmt_rl.judge_store import JudgeStore
from cmt_rl.judge_cache import JudgeCache,_Permit
from cmt_rl.judge_cache_contracts import ParentRegistration
from cmt_rl.judge_request import PreparedJudgeRequest
from cmt_rl.judge_transport import ScriptedMockTransport,MockReply
prepared=PreparedJudgeRequest.from_json(Path(sys.argv[2]).read_text())
parent=ParentRegistration.from_json(Path(sys.argv[3]).read_text())
stage=sys.argv[4]
s=JudgeStore.open(Path(sys.argv[1]));c=JudgeCache(s)
p=c._prepare(prepared.original_snapshot.original(),prepared.original_snapshot,prepared.spec,parent)
real=s.execute
def crash_reservation(sql,values=()):
 result=real(sql,values)
 if sql.startswith('INSERT INTO charges'): os._exit(71)
 return result
if stage=='reservation_rollback': s.execute=crash_reservation
permit=c._reserve(p,s.deadline());assert isinstance(permit,_Permit)
if stage=='intent': os._exit(71)
assert c._dispatch(permit)
if stage=='dispatch': os._exit(71)
out=ScriptedMockTransport((MockReply(),)).send(p.request,permit.context)
if stage=='returned': os._exit(71)
def crash_commit(sql,values=()):
 result=real(sql,values)
 if sql.startswith('INSERT INTO cache_successes'): os._exit(71)
 return result
if stage=='commit_rollback': s.execute=crash_commit
assert c._commit_delivery(permit,out,s.stamp()).state=='ready'
os._exit(71)
"""


@pytest.mark.parametrize(
    "stage",
    ["intent", "dispatch", "returned", "commit_rollback", "success", "reservation_rollback"],
)
def test_real_process_crash_and_original_resume(setup, tmp_path, stage):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    prepared = packet(cache, o, parent)
    pp = tmp_path / "prepared.json"
    pp.write_bytes(prepared.prepared_json)
    rp = tmp_path / "parent.json"
    rp.write_text(parent.model_dump_json())
    result = subprocess.run(
        [sys.executable, "-I", "-c", PROCESS_CRASH, str(tmp_path / "db"), str(pp), str(rp), stage],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 71, result.stderr
    mock = ScriptedMockTransport(())
    if stage == "reservation_rollback":
        assert counts(cache)["charges"] == 0 and counts(cache)["requests"] == 0
        assert cache.lookup(o, snapshot(o), spec()).reason == "miss"
    elif stage == "success":
        resumed = cache.resolve(o, snapshot(o), spec(), parent, mode="execute", transport=mock)
        assert resumed.state == "ready" and resumed.source == "cache" and resumed.score_ticks == 4
        assert counts(cache)["outcomes"] == 1
    else:
        resumed = cache.resolve(o, snapshot(o), spec(), parent, mode="execute", transport=mock)
        assert resumed.reason == "uncertain" and counts(cache)["charges"] == 1
        assert counts(cache)["outcomes"] == 0
    assert mock.calls == ()


@pytest.mark.parametrize(
    "field,value",
    [
        ("execution", "uncertain"),
        ("execution", "not_executed"),
        ("observed_model_digest", "a" * 64),
        ("runtime_attestation_digest", "b" * 64),
        ("content_codec", "unreviewed-envelope"),
        ("raw_response_sha256", "0" * 64),
    ],
)
def test_bad_returned_bindings_never_cache(setup, field, value):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = reserve(cache, o, parent)
    assert cache._dispatch(p)
    good = ScriptedMockTransport((MockReply(),)).send(p.packet.request, p.context)
    r = cache._commit_delivery(p, good.model_copy(update={field: value}), cache.store.stamp())
    assert r.state == "unavailable" and r.score_ticks is None
    assert counts(cache)["outcomes"] == 1 and counts(cache)["cache_successes"] == 0


def test_foreign_outcome_and_strict_score_attacks_keep_raw(setup):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = reserve(cache, o, parent)
    assert cache._dispatch(p)
    good = ScriptedMockTransport((MockReply(),)).send(p.packet.request, p.context)
    bad = good.model_copy(
        update={"attempt": good.attempt.model_copy(update={"lease_token": "foreign"})}
    )
    assert cache._commit_delivery(p, bad, cache.store.stamp()).state == "unavailable"
    for lexeme in ["0.750000000000000000001", "1e-9999", "true", '"1"']:
        raw = ('{"score":' + lexeme + "}").encode()
        out = good.model_copy(
            update={
                "raw_response": raw,
                "raw_response_sha256": sha256(raw),
                "score_content": raw,
                "score_content_sha256": sha256(raw),
                "reported_total_bytes": len(raw),
            }
        )
        assert cache._commit_delivery(p, out, cache.store.stamp()).score_ticks is None
    assert counts(cache)["outcomes"] == 5 and counts(cache)["cache_successes"] == 0


def test_completed_failure_retry_bounded_and_budget_not_refunded(setup):  # type: ignore[no-untyped-def]
    cache, _, o, base = setup
    parent = change_parent(
        cache, o, base, max_attempts=2, retryable_failures=("completed_rejected",)
    )
    mock = ScriptedMockTransport(
        (MockReply(raw_response=b"not json"), MockReply(raw_response=b'{"score":0}'))
    )
    assert (
        cache.resolve(o, snapshot(o), spec(), parent, mode="execute", transport=mock).state
        == "unavailable"
    )
    ready = cache.resolve(o, snapshot(o), spec(), parent, mode="execute", transport=mock)
    assert ready.state == "ready" and ready.score_ticks == 0 and len(mock.calls) == 2
    assert counts(cache)["charges"] == 2
    # Even a live known-not-sent reservation costs its budget unit permanently.
    another = original(o.task, candidate(o.task, spelling="1/7"))
    limited = cache.register_parent(
        base.binding.model_copy(update={"lineage_id": "one"}),
        RetryPolicy(max_attempts=3, retryable_failures=("known_not_sent",)),
        1,
    )
    p = reserve(cache, another, limited)
    cache._event(
        p.context.attempt_id,
        "local-no-send",
        "known_not_sent",
        cache.store.stamp().wall,
        module.freeze_json({"failure": "known_not_sent"}),
    )
    cache.store.execute(
        "UPDATE claims SET state='closed' WHERE attempt_id=?", (p.context.attempt_id,)
    )
    assert (
        cache._reserve(packet(cache, another, limited), cache.store.deadline()).reason
        == "budget_exhausted"
    )


def test_all_populated_immutable_tables_and_claim_reset_fail(setup):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    assert (
        cache.resolve(
            o,
            snapshot(o),
            spec(),
            parent,
            mode="execute",
            transport=ScriptedMockTransport((MockReply(),)),
        ).state
        == "ready"
    )
    for table in [
        "store_meta",
        "requests",
        "parents",
        "resolutions",
        "attempts",
        "charges",
        "attempt_events",
        "outcomes",
        "cache_successes",
    ]:
        assert cache.store.execute("SELECT count(*) FROM " + table).fetchone()[0] > 0
        column = cache.store.execute("PRAGMA table_info(" + table + ")").fetchone()["name"]
        for sql in ["UPDATE " + table + " SET " + column + "=" + column, "DELETE FROM " + table]:
            with pytest.raises(sqlite3.IntegrityError):
                cache.store.execute(sql)
    for sql in [
        "DELETE FROM claims",
        "UPDATE claims SET fence=0",
        "UPDATE claims SET token='other'",
        "UPDATE claims SET state='active'",
    ]:
        with pytest.raises(sqlite3.IntegrityError):
            cache.store.execute(sql)


def test_cached_proof_corruption_and_parent_policy_mismatch_fail_closed(setup):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    assert (
        cache.resolve(
            o,
            snapshot(o),
            spec(),
            parent,
            mode="execute",
            transport=ScriptedMockTransport((MockReply(),)),
        ).state
        == "ready"
    )
    changed = parent.model_copy(update={"policy": RetryPolicy(max_attempts=2)})
    with pytest.raises(CacheIntegrityError):
        cache.resolve(
            o, snapshot(o), spec(), changed, mode="execute", transport=ScriptedMockTransport(())
        )
    # Simulate corrupt storage, restore trigger so schema itself remains supported.
    from cmt_rl.judge_store import DDL

    cache.store.execute("DROP TRIGGER cache_successes_no_update")
    cache.store.execute("UPDATE cache_successes SET proof_bytes=?", (b"{}",))
    cache.store.execute(
        next(sql for sql in DDL if sql.startswith("CREATE TRIGGER cache_successes_no_update"))
    )
    with pytest.raises(CacheIntegrityError):
        cache.lookup(o, snapshot(o), spec())


def test_outcome_evidence_idempotence_usage_unknown_and_no_score_injection(setup):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = reserve(cache, o, parent)
    assert cache._dispatch(p)
    raw = ScriptedMockTransport((MockReply(),)).send(p.packet.request, p.context)
    d = cache._capture(p, raw, cache.store.stamp())
    assert cache._write_delivery(p, d).state == "ready"
    cache._write_delivery(p, d)
    assert counts(cache)["outcomes"] == 1
    assert (
        cache.store.execute("SELECT usage_bytes FROM outcomes").fetchone()[0]
        == b'{"input_tokens":null,"output_tokens":null}'
    )
    with pytest.raises(CacheIntegrityError):
        cache._write_delivery(p, replace(d, raw=b"other"))
    from cmt_rl.judge_scores import parse_score_response

    for bare in (4, parse_score_response(b'{"score":1}')):
        assert cache._commit_delivery(p, bare, cache.store.stamp()).state == "unavailable"
    assert counts(cache)["cache_successes"] == 1  # original success immutable


def test_clock_jump_blocks_acceptance_and_next_send(setup):  # type: ignore[no-untyped-def]
    cache, clock, o, parent = setup
    p = reserve(cache, o, parent)
    assert cache._dispatch(p)
    raw = ScriptedMockTransport((MockReply(),)).send(p.packet.request, p.context)
    clock.wall += 2_000_000_000  # UTC jump without monotonic progress
    r = cache._commit_delivery(p, raw, cache.store.stamp())
    assert r.reason == "clock" and counts(cache)["outcomes"] == 1
    another = original(o.task, candidate(o.task, spelling="1/7"))
    assert cache._reserve(packet(cache, another, parent), cache.store.deadline()).reason == "clock"


def test_success_fanout_different_slots_keeps_one_budget(setup):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    mock = ScriptedMockTransport((MockReply(raw_response=b'{"score":0}'),))
    assert (
        cache.resolve(o, snapshot(o), spec(), parent, mode="execute", transport=mock).score_ticks
        == 0
    )
    other = original(o.task, candidate(o.task, prefix=b"Other raw prefix"), token="other")
    identity = other.identity.model_copy(
        update={
            "policy_snapshot_sha256": o.identity.policy_snapshot_sha256,
            "batch_sha256": o.identity.batch_sha256,
        }
    )
    other = other.model_copy(update={"identity": identity})
    ready = cache.resolve(other, snapshot(other), spec(), parent, mode="execute", transport=mock)
    assert ready.score_ticks == 0 and ready.source == "cache"
    assert (
        len(mock.calls) == 1 and counts(cache)["charges"] == 1 and counts(cache)["resolutions"] == 1
    )


def test_unknown_reason_cannot_become_known_not_sent_retry(setup):  # type: ignore[no-untyped-def]
    cache, clock, o, base = setup
    parent = change_parent(cache, o, base, max_attempts=3, retryable_failures=("known_not_sent",))
    mock = ScriptedMockTransport((MockReply(execution="not_executed"),))
    assert (
        cache.resolve(o, snapshot(o), spec(), parent, mode="execute", transport=mock).state
        == "unavailable"
    )
    clock.advance(66_000_000_000)
    assert (
        cache.resolve(o, snapshot(o), spec(), parent, mode="execute", transport=mock).reason
        == "uncertain"
    )
    assert counts(cache)["charges"] == 1 and len(mock.calls) == 1


def test_foreign_and_prefix_capture_preserve_usage_and_unknown_size(setup):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = reserve(cache, o, parent)
    assert cache._dispatch(p)
    mock = ScriptedMockTransport(
        (MockReply(capture_complete=False, usage_json=b'{"input_tokens":2,"output_tokens":null}'),)
    )
    out = mock.send(p.packet.request, p.context)
    assert cache._commit_delivery(p, out, cache.store.stamp()).state == "unavailable"
    row = cache.store.execute("SELECT * FROM outcomes").fetchone()
    assert row["capture_scope"] == "prefix" and row["total_bytes"] is None
    assert row["usage_bytes"] == b'{"input_tokens":2,"output_tokens":null}'
    assert row["raw_sha"] == sha256(out.raw_response)
    assert cache.read_attempt(p.context.attempt_id).outcomes_json


def test_live_permit_cannot_be_reused_or_reconstructed(setup):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = reserve(cache, o, parent)
    with pytest.raises(CacheIntegrityError):
        cache._dispatch(replace(p))
    assert cache._dispatch(p)
    with pytest.raises(CacheIntegrityError):
        cache._dispatch(p)
    assert not cache._permits


@pytest.mark.parametrize("raw_size", [60000, 65536])
def test_science_p2_exact_large_raw_envelope_diagnostics_reopen(setup, tmp_path, raw_size):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = reserve(cache, o, parent)
    assert cache._dispatch(p)
    out = ScriptedMockTransport((MockReply(raw_response=b"x" * raw_size),)).send(
        p.packet.request, p.context
    )
    envelope = out.model_dump_json().encode()
    assert len(envelope) <= 262144
    assert cache._commit_delivery(p, out, cache.store.stamp()).state == "unavailable"
    for c in [cache, JudgeCache(JudgeStore.open(tmp_path / "db"))]:
        try:
            diagnostic = json.loads(c.read_attempt(p.context.attempt_id).outcomes_json[0])
            assert bytes.fromhex(diagnostic["raw_bytes"]["hex"]) == out.raw_response
            assert bytes.fromhex(diagnostic["record_bytes"]["hex"]) == envelope
            assert diagnostic["raw_sha"] == sha256(out.raw_response)
            assert diagnostic["capture_scope"] == "complete"
            assert c.lookup(o, snapshot(o), spec()).state == "unavailable"
        finally:
            if c is not cache:
                c.store.close()


def test_science_p1_large_usage_cannot_commit_unreplayable_success(setup, tmp_path):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    from cmt_rl.judge_contracts import freeze_json

    usage = freeze_json({"padding": "x" * 200000})
    mock = ScriptedMockTransport((MockReply(usage_json=usage),))
    fresh = cache.resolve(o, snapshot(o), spec(), parent, mode="execute", transport=mock)
    assert fresh.state == "unavailable" and fresh.score_ticks is None
    assert counts(cache)["cache_successes"] == 0 and counts(cache)["outcomes"] == 1
    row = cache.store.execute("SELECT * FROM outcomes").fetchone()
    diagnostic = json.loads(row["record_bytes"])
    assert diagnostic["envelope_status"] == "oversize" and diagnostic["serialized_bytes"] > 262144
    assert row["raw_bytes"] == b'{"score":1}' and row["usage_bytes"] == usage
    assert row["score_ticks"] is None and row["validation_class"] == "invalid_contract"
    assert row["capture_scope"] == "complete" and row["raw_sha"] == sha256(row["raw_bytes"])
    opened = JudgeCache(JudgeStore.open(tmp_path / "db"))
    try:
        result = opened.lookup(o, snapshot(o), spec())
        assert result.state == "unavailable" and result.score_ticks is None
        evidence = json.loads(opened.read_attempt(row["attempt_id"]).outcomes_json[0])
        assert bytes.fromhex(evidence["raw_bytes"]["hex"]) == row["raw_bytes"]
        assert bytes.fromhex(evidence["record_bytes"]["hex"]) == row["record_bytes"]
        assert bytes.fromhex(evidence["usage_bytes"]["hex"]) == usage
    finally:
        opened.store.close()


def test_science_p1_serialization_failure_is_evidence_not_success(setup, monkeypatch):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = reserve(cache, o, parent)
    assert cache._dispatch(p)
    out = ScriptedMockTransport((MockReply(),)).send(p.packet.request, p.context)

    def bad_serialization(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise ValueError("injected serialization failure")

    monkeypatch.setattr(TransportOutcome, "model_dump_json", bad_serialization)
    result = cache._commit_delivery(p, out, cache.store.stamp())
    assert result.state == "unavailable" and counts(cache)["cache_successes"] == 0
    row = cache.store.execute("SELECT * FROM outcomes").fetchone()
    assert row["raw_bytes"] == out.raw_response and row["score_ticks"] is None
    assert json.loads(row["record_bytes"])["envelope_status"] == "serialization_failed"


def test_direct_malformed_raw_bytes_are_retained_without_scoring(setup):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = reserve(cache, o, parent)
    assert cache._dispatch(p)
    raw = b'{"score":1}'
    assert cache._commit_delivery(p, raw, cache.store.stamp()).state == "unavailable"
    row = cache.store.execute("SELECT * FROM outcomes").fetchone()
    assert row["raw_bytes"] == raw and row["raw_sha"] == sha256(raw) and row["score_ticks"] is None


@pytest.mark.parametrize("target", [262144, 262145])
def test_science_p1_exact_replay_envelope_boundary(setup, tmp_path, target):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = reserve(cache, o, parent)
    assert cache._dispatch(p)
    out = ScriptedMockTransport((MockReply(),)).send(p.packet.request, p.context)
    found = None
    for width in range(1, 5):
        low, high = 0, 200000
        while low <= high:
            mid = (low + high) // 2
            trial = out.model_copy(
                update={
                    "provider_request_id": "p" * width,
                    "usage_json": module.freeze_json({"padding": "x" * mid}),
                }
            )
            size = len(trial.model_dump_json().encode())
            if size == target:
                found = trial
                break
            if size < target:
                low = mid + 1
            else:
                high = mid - 1
        if found is not None:
            break
    assert found is not None
    encoded = found.model_dump_json().encode()
    assert len(encoded) == target
    result = cache._commit_delivery(p, found, cache.store.stamp())
    assert result.state == ("ready" if target == 262144 else "unavailable")
    if target == 262144:
        assert cache.store.execute("SELECT record_bytes FROM outcomes").fetchone()[0] == encoded
    opened = JudgeCache(JudgeStore.open(tmp_path / "db"))
    try:
        assert opened.lookup(o, snapshot(o), spec()).state == result.state
        evidence = json.loads(opened.read_attempt(p.context.attempt_id).outcomes_json[0])
        if target == 262144:
            assert bytes.fromhex(evidence["record_bytes"]["hex"]) == encoded
        else:
            diag = json.loads(bytes.fromhex(evidence["record_bytes"]["hex"]))
            assert (
                diag["serialized_sha256"] == sha256(encoded) and diag["serialized_bytes"] == target
            )
    finally:
        opened.store.close()


def test_replay_envelope_must_reproduce_captured_outcome(setup, monkeypatch):  # type: ignore[no-untyped-def]
    cache, _, o, parent = setup
    p = reserve(cache, o, parent)
    assert cache._dispatch(p)
    out = ScriptedMockTransport((MockReply(),)).send(p.packet.request, p.context)
    actual = TransportOutcome.model_dump_json
    raw = b'{"score":0}'
    foreign = out.model_copy(
        update={
            "raw_response": raw,
            "raw_response_sha256": sha256(raw),
            "score_content": raw,
            "score_content_sha256": sha256(raw),
        }
    )
    encoded = actual(foreign)
    monkeypatch.setattr(TransportOutcome, "model_dump_json", lambda *a, **kw: encoded)
    result = cache._commit_delivery(p, out, cache.store.stamp())
    assert result.state == "unavailable" and counts(cache)["cache_successes"] == 0
    row = cache.store.execute("SELECT * FROM outcomes").fetchone()
    assert row["raw_bytes"] == b'{"score":1}' and row["record_bytes"] == encoded.encode()
    assert row["score_ticks"] is None
