"""Full-batch barrier on excluded software tasks; mocks, no private labels or model."""

import json
import sqlite3
from pathlib import Path

import pytest

from cmt_rl import judge_backend
from cmt_rl.judge_cache import JudgeCache
from cmt_rl.judge_cache_contracts import CacheDeadlineError, ParentBinding, RetryPolicy
from cmt_rl.judge_contracts import sha256
from cmt_rl.judge_store import JudgeStore
from cmt_rl.judge_transport import MockReply, ScriptedMockTransport
from cmt_rl.reward_ledger import RewardLedger
from cmt_rl.reward_ledger_contracts import (
    CacheLocation,
    CacheOnlyOperation,
    PendingRewards,
    ReadyAssociation,
    RewardIntegrityError,
    model_bytes,
)
from cmt_rl.reward_ledger_store import DDL, RewardLedgerStore
from cmt_verifier.contracts import WorkerLimits
from cmt_verifier.format_worker import validate_format
from tests.g1_helpers import candidate, original, spec, tasks
from tests.g1_helpers import snapshot as original_snapshot
from tests.test_reward_batch_contracts_g4 import (
    snapshot as make_snapshot,
)


@pytest.fixture
def setup(tmp_path):  # type: ignore[no-untyped-def]
    path = tmp_path / "cache.db"
    cache = JudgeStore.create(path)
    cache.close()
    config = CacheLocation(namespace="software-cache", path=path)
    ledger = RewardLedger.create(tmp_path / "ledger.db", config)
    snapshot = make_snapshot()
    registration = ledger.register_snapshot(snapshot)
    yield ledger, snapshot, registration.expectation
    ledger.close()


def require(ledger, e, transport=None):  # type: ignore[no-untyped-def]
    return ledger.require_complete_rewards(
        e.update_id,
        e.policy_snapshot_sha256,
        e.batch_sha256,
        expected_snapshot_sha256=e.snapshot_sha256,
        expected_parent=e.parent,
        transport=transport,
    )


def replies(*values):  # type: ignore[no-untyped-def]
    return ScriptedMockTransport(
        tuple(MockReply(raw_response=('{"score":' + str(v) + "}").encode()) for v in values)
    )


def ready_rows(ledger):  # type: ignore[no-untyped-def]
    return tuple(
        tuple(r) for r in ledger.store.execute("SELECT * FROM ready_slots ORDER BY position")
    )


def table_counts(ledger):  # type: ignore[no-untyped-def]
    return {
        t: ledger.store.execute("SELECT count(*) FROM " + t).fetchone()[0]
        for t in ("updates", "snapshot_slots", "parent_links", "ready_slots", "sealed_vectors")
    }


def test_complete_original_vector_and_idempotent_resume(setup):  # type: ignore[no-untyped-def]
    ledger, s, e = setup
    mock = replies(1, 0, 0.5, 0.75)
    result = require(ledger, e, mock)
    assert result.trainer_floats() == (1, 0, 0.5, 0.75)
    assert result.content.slot_ids == tuple(x.original.identity.slot_id for x in s.slots)
    assert len(mock.calls) == 4 and result.content.slot_count == 4
    before = ready_rows(ledger)
    assert ledger.resume(e).content_bytes == result.content_bytes
    assert ready_rows(ledger) == before and len(mock.calls) == 4
    assert table_counts(ledger) == {
        "updates": 1,
        "snapshot_slots": 4,
        "parent_links": 1,
        "ready_slots": 4,
        "sealed_vectors": 1,
    }


def test_pending_has_no_partial_numbers_preserves_three_then_resumes(setup, monkeypatch):  # type: ignore[no-untyped-def]
    ledger, s, e = setup
    mock = replies(1, 0, 0.75, 0.5)
    actual = judge_backend.inspect_original
    blocked = True

    def controlled(slot, *, prior=None):  # type: ignore[no-untyped-def]
        if blocked and slot.original.identity.slot_id == "slot-2":
            return validate_format(
                slot.original.format_request,
                slot.original.completion,
                limits=WorkerLimits(
                    wall_seconds=0.000001, cpu_seconds=1, memory_bytes=128 * 1024**2
                ),
            )
        return actual(slot, prior=prior)

    monkeypatch.setattr(judge_backend, "inspect_original", controlled)
    with pytest.raises(PendingRewards) as caught:
        require(ledger, e, mock)
    pending = caught.value
    assert pending.diagnostics.ready_count == 3 and pending.diagnostics.unresolved_ids == (
        "slot-2",
    )
    assert (
        set(vars(pending)) == {"diagnostics"}
        and pending.__cause__ is None
        and pending.__context__ is None
    )
    encoded = pending.diagnostics.model_dump_json()
    assert (
        "ticks" not in encoded and "score" not in encoded and not hasattr(pending, "trainer_floats")
    )
    assert table_counts(ledger)["sealed_vectors"] == 0 and len(mock.calls) == 3
    before = {r[1]: r for r in ready_rows(ledger)}
    blocked = False
    result = require(ledger, e, mock)
    assert result.trainer_floats() == (1, 0, 0.5, 0.75) and len(mock.calls) == 4
    for row in ready_rows(ledger):
        if row[1] in before:
            assert row == before[row[1]]


def test_full_snapshot_committed_before_any_format_cache_or_judge(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    cache = JudgeStore.create(tmp_path / "cache.db")
    cache.close()
    ledger = RewardLedger.create(
        tmp_path / "ledger.db",
        CacheLocation(namespace="software-cache", path=tmp_path / "cache.db"),
    )
    snapshot = make_snapshot()
    seen = []

    def forbidden(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("No reward work before snapshot")

    with monkeypatch.context() as m:
        m.setattr(judge_backend, "inspect_original", forbidden)
        m.setattr(JudgeCache, "register_parent", forbidden)
        m.setattr(JudgeCache, "resolve", forbidden)
        registration = ledger.register_snapshot(snapshot)
    actual = judge_backend.inspect_original

    def checked(slot, *, prior=None):  # type: ignore[no-untyped-def]
        assert not ledger.store.connection.in_transaction
        assert table_counts(ledger)["updates"] == 1 and table_counts(ledger)["snapshot_slots"] == 4
        seen.append(slot.original.identity.slot_id)
        return actual(slot, prior=prior)

    monkeypatch.setattr(judge_backend, "inspect_original", checked)
    assert require(ledger, registration.expectation, replies(1, 1, 1, 1)).content.slot_count == 4
    assert seen
    ledger.close()


@pytest.mark.parametrize("n", range(1, 6))
def test_atomic_snapshot_registration_rollback_every_write(tmp_path, monkeypatch, n):  # type: ignore[no-untyped-def]
    ledger = RewardLedger.create(
        tmp_path / "ledger.db",
        CacheLocation(namespace="software-cache", path=tmp_path / "absent.db"),
    )
    snapshot = make_snapshot()
    execute = ledger.store.execute
    writes = 0

    def faulty(sql, values=()):  # type: ignore[no-untyped-def]
        nonlocal writes
        result = execute(sql, values)
        if sql.startswith("INSERT"):
            writes += 1
            if writes == n:
                raise sqlite3.OperationalError("snapshot rollback")
        return result

    monkeypatch.setattr(ledger.store, "execute", faulty)
    with pytest.raises(sqlite3.OperationalError):
        ledger.register_snapshot(snapshot)
    assert all(v == 0 for v in table_counts(ledger).values())
    assert not (tmp_path / "absent.db").exists()
    ledger.close()


@pytest.mark.parametrize("raws", [(b"bad", b"bad2"), (b"\xff", b"\x00"), (b"x" * 32769, b"bad")])
def test_invalid_policy_zero_never_opens_cache_or_transport(tmp_path, monkeypatch, raws):  # type: ignore[no-untyped-def]
    ledger = RewardLedger.create(
        tmp_path / "ledger.db",
        CacheLocation(namespace="software-cache", path=tmp_path / "absent.db"),
    )
    s = make_snapshot(2, raws=raws)
    e = ledger.register_snapshot(s).expectation

    def no_cache(*a, **kw):  # type: ignore[no-untyped-def]
        raise AssertionError("Invalid format bypasses all cache work")

    monkeypatch.setattr(ledger, "_cache", no_cache)
    result = require(ledger, e, ScriptedMockTransport(()))
    assert result.trainer_floats() == (0, 0) and table_counts(ledger)["parent_links"] == 0
    assert all(row[4] == "shared_format_policy" for row in ready_rows(ledger))
    if len(raws[0]) > 32768:
        validation = json.loads(
            ReadyAssociation.from_json(ready_rows(ledger)[0][-2]).format_validation_bytes
        )
        assert validation["receipt"]["completion_digest"] is None
    assert not (tmp_path / "absent.db").exists()
    ledger.close()


def test_duplicates_distinct_original_slots_one_request_charge(tmp_path):  # type: ignore[no-untyped-def]
    cache = JudgeStore.create(tmp_path / "cache.db")
    cache.close()
    ledger = RewardLedger.create(
        tmp_path / "ledger.db",
        CacheLocation(namespace="software-cache", path=tmp_path / "cache.db"),
    )
    task = tasks()[0]
    final = candidate(task, spelling="0")
    s = make_snapshot(2, raws=(b"first-prefix" + final, b"second-prefix" + final))
    e = ledger.register_snapshot(s).expectation
    mock = replies(0.75)
    assert require(ledger, e, mock).trainer_floats() == (0.75, 0.75) and len(mock.calls) == 1
    rows = ready_rows(ledger)
    assert rows[0][1] != rows[1][1] and rows[0][3] != rows[1][3] and rows[0][8] == rows[1][8]
    cache = JudgeStore.open_read_only(tmp_path / "cache.db")
    assert cache.execute("SELECT count(*) FROM charges").fetchone()[0] == 1
    cache.close()
    ledger.close()


def test_winning_other_parent_raw_ids_still_bind_current_slots(tmp_path):  # type: ignore[no-untyped-def]
    store = JudgeStore.create(tmp_path / "cache.db")
    cache = JudgeCache(store)
    task = tasks()[0]
    final = candidate(task, spelling="0")
    old = original(task, b"old prefix" + final, token="old")
    parent = cache.register_parent(
        ParentBinding(
            lineage_id="old-parent",
            parent_checkpoint_sha256=sha256(b"old-checkpoint"),
            expected_next_step=1,
            policy_snapshot_sha256=old.identity.policy_snapshot_sha256,
            batch_snapshot_sha256=old.identity.batch_sha256,
            execution_config_sha256=sha256(b"old-exec"),
        ),
        RetryPolicy(),
        1,
    )
    seeded = cache.resolve(
        old, original_snapshot(old), spec(), parent, mode="execute", transport=replies(0.75)
    )
    store.close()
    ledger = RewardLedger.create(
        tmp_path / "ledger.db",
        CacheLocation(namespace="software-cache", path=tmp_path / "cache.db"),
    )
    s = make_snapshot(2, raws=(b"current A" + final, b"current B" + final))
    e = ledger.register_snapshot(s).expectation
    result = require(ledger, e)
    assert result.trainer_floats() == (0.75, 0.75)
    for row in ready_rows(ledger):
        a = ReadyAssociation.from_json(row[-2])
        assert a.judge_success.attempt_id == seeded.attempt_id
        assert a.original_sha != sha256(original_snapshot(old).model_dump_json().encode())
    ledger.close()


@pytest.mark.parametrize("readonly", [False, True])
def test_science_p1_unopenable_cache_pending_no_numeric_context(setup, tmp_path, readonly):  # type: ignore[no-untyped-def]
    ledger, s, e = setup
    if readonly:
        require(ledger, e, replies(1, 0, 0.5, 0.75))
    bad = tmp_path / "directory.db"
    bad.mkdir()
    config = CacheLocation(namespace="software-cache", path=bad)
    current = RewardLedger.open(tmp_path / "ledger.db", config, global_cache_only=readonly)
    mock = ScriptedMockTransport(())
    before = ready_rows(current)
    with pytest.raises(PendingRewards) as caught:
        require(current, e, mock)
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert (
        set(vars(caught.value)) == {"diagnostics"}
        and "ticks" not in caught.value.diagnostics.model_dump_json()
    )
    assert ready_rows(current) == before and mock.calls == ()
    current.close()


def test_science_p1_g2_deadline_failure_pending(setup, monkeypatch):  # type: ignore[no-untyped-def]
    ledger, _, e = setup

    def deadline(*a, **kw):  # type: ignore[no-untyped-def]
        raise CacheDeadlineError("unavailable cache deadline")

    monkeypatch.setattr(ledger, "_cache", deadline)
    with pytest.raises(PendingRewards) as caught:
        require(ledger, e, ScriptedMockTransport(()))
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    assert table_counts(ledger)["sealed_vectors"] == 0


@pytest.mark.parametrize("readonly", [False, True])
def test_science_p2_sealed_missing_ready_corruption_before_any_availability(
    setup, tmp_path, readonly, monkeypatch
):  # type: ignore[no-untyped-def]
    ledger, _, e = setup
    require(ledger, e, replies(1, 0, 0.5, 0.75))
    ledger.store.execute("DROP TRIGGER ready_slots_no_delete")
    ledger.store.execute("DELETE FROM ready_slots WHERE slot_id=?", ("slot-2",))
    ledger.store.execute(
        next(s for s in DDL if s.startswith("CREATE TRIGGER ready_slots_no_delete"))
    )
    current = RewardLedger.open(
        tmp_path / "ledger.db", ledger.cache_config, global_cache_only=readonly
    )

    def unavailable(*a, **kw):  # type: ignore[no-untyped-def]
        raise AssertionError("Structure must reject before worker/cache availability")

    monkeypatch.setattr(current, "_cache", unavailable)
    monkeypatch.setattr(judge_backend, "revalidate_ready", unavailable)
    mock = ScriptedMockTransport(())
    with pytest.raises(RewardIntegrityError):
        require(current, e, mock)
    assert mock.calls == ()
    current.close()


def test_readonly_only_existing_seal_no_application_writes_or_missing_main(
    tmp_path, setup, monkeypatch
):  # type: ignore[no-untyped-def]
    ledger, s, e = setup
    seal = ledger._seal

    def stop_seal(*a, **kw):  # type: ignore[no-untyped-def]
        raise sqlite3.OperationalError("simulate crash before seal")

    monkeypatch.setattr(ledger, "_seal", stop_seal)
    mock = replies(1, 0, 0.5, 0.75)
    with pytest.raises(PendingRewards):
        require(ledger, e, mock)
    assert len(mock.calls) == 4 and table_counts(ledger)["ready_slots"] == 4
    assert table_counts(ledger)["sealed_vectors"] == 0
    before = ready_rows(ledger)
    ro = RewardLedger.open(tmp_path / "ledger.db", ledger.cache_config, global_cache_only=True)

    def no_work(*a, **kw):  # type: ignore[no-untyped-def]
        raise AssertionError("Readonly unsealed must not resolve/prove individual hits")

    with monkeypatch.context() as m:
        m.setattr(ro, "_cache", no_work)
        m.setattr(judge_backend, "inspect_original", no_work)
        changes = ro.store.connection.total_changes
        with pytest.raises(PendingRewards):
            require(ro, e, ScriptedMockTransport(()))
        assert ro.store.connection.total_changes == changes
        with pytest.raises(CacheOnlyOperation):
            ro.register_snapshot(s)
    ro.close()
    assert ready_rows(ledger) == before and table_counts(ledger)["sealed_vectors"] == 0
    monkeypatch.setattr(ledger, "_seal", seal)
    complete = require(ledger, e)
    ro = RewardLedger.open(tmp_path / "ledger.db", ledger.cache_config, global_cache_only=True)
    changes = ro.store.connection.total_changes
    assert require(ro, e).content_bytes == complete.content_bytes
    assert ro.store.connection.total_changes == changes
    ro.close()
    absent = tmp_path / "missing-ledger.db"
    missing_cache = tmp_path / "missing-cache.db"
    missing = RewardLedger.open(
        absent,
        CacheLocation(namespace="software-cache", path=missing_cache),
        global_cache_only=True,
    )
    with pytest.raises(PendingRewards):
        require(missing, e, ScriptedMockTransport(()))
    with pytest.raises(CacheOnlyOperation):
        missing.register_snapshot(s)
    with pytest.raises(CacheOnlyOperation):
        RewardLedger.create(absent, ledger.cache_config, global_cache_only=True)
    assert not absent.exists() and not missing_cache.exists()
    missing.close()
    no_proof = RewardLedger.open(
        tmp_path / "ledger.db",
        CacheLocation(namespace="software-cache", path=missing_cache),
        global_cache_only=True,
    )
    with pytest.raises(PendingRewards):
        require(no_proof, e)
    assert not missing_cache.exists() and ready_rows(no_proof) == before
    no_proof.close()


@pytest.mark.parametrize("phase", ["parent", "resolve", "lookup"])
def test_g2_storage_boundary_all_phases_no_numeric_cause(setup, monkeypatch, phase):  # type: ignore[no-untyped-def]
    from cmt_rl.judge_cache_contracts import CacheStorageError

    ledger, _, e = setup
    if phase == "lookup":
        require(ledger, e, replies(1, 0, 0.5, 0.75))
    name = {"parent": "register_parent", "resolve": "resolve", "lookup": "lookup"}[phase]

    def failure(*a, **kw):  # type: ignore[no-untyped-def]
        raise CacheStorageError("sensitive partial numbers must not become cause")

    monkeypatch.setattr(JudgeCache, name, failure)
    mock = ScriptedMockTransport(())
    before = ready_rows(ledger)
    with pytest.raises(PendingRewards) as caught:
        require(ledger, e, mock)
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    assert ready_rows(ledger) == before and not mock.calls


@pytest.mark.parametrize("attack", ["policy", "batch", "snapshot", "parent", "next_step"])
def test_wrong_resume_expectations_reject_before_format_judge(setup, monkeypatch, attack):  # type: ignore[no-untyped-def]
    ledger, _, e = setup
    if attack == "policy":
        e = e.model_copy(update={"policy_snapshot_sha256": "a" * 64})
    elif attack == "batch":
        e = e.model_copy(update={"batch_sha256": "a" * 64})
    elif attack == "snapshot":
        e = e.model_copy(update={"snapshot_sha256": "a" * 64})
    elif attack == "parent":
        e = e.model_copy(update={"parent": e.parent.model_copy(update={"lineage_id": "other"})})
    else:
        e = e.model_copy(update={"parent": e.parent.model_copy(update={"expected_next_step": 2})})

    def no_work(*a, **kw):  # type: ignore[no-untyped-def]
        raise AssertionError("Wrong expectation cannot format/judge")

    monkeypatch.setattr(judge_backend, "inspect_original", no_work)
    with pytest.raises(RewardIntegrityError):
        require(ledger, e, ScriptedMockTransport(()))
    assert table_counts(ledger)["ready_slots"] == 0


def test_unknown_execution_no_reroll_no_budget_reset(setup):  # type: ignore[no-untyped-def]
    ledger, s, e = setup
    mock = ScriptedMockTransport(
        (
            MockReply(state="unavailable", reason="unknown_execution", execution="uncertain"),
            MockReply(),
            MockReply(),
            MockReply(),
        )
    )
    with pytest.raises(PendingRewards):
        require(ledger, e, mock)
    before = ready_rows(ledger)
    calls = len(mock.calls)
    with pytest.raises(PendingRewards):
        ledger.resume(e, transport=mock)
    assert len(mock.calls) == calls and ready_rows(ledger) == before
    changed = s.model_copy(
        update={"header": s.header.model_copy(update={"run_metadata_json": b'{"run":"new"}'})}
    )
    with pytest.raises(RewardIntegrityError):
        ledger.register_snapshot(changed)
    cache = JudgeStore.open_read_only(ledger.cache_config.path)
    assert cache.execute("SELECT count(*) FROM parents").fetchone()[0] == 1
    assert cache.execute("SELECT count(*) FROM charges").fetchone()[0] == 4
    cache.close()


def test_workers_scorer_and_cache_outside_both_writers(setup, monkeypatch, tmp_path):  # type: ignore[no-untyped-def]
    ledger, _, e = setup
    from cmt_rl import judge_binding
    from cmt_rl import judge_cache as cache_module

    names = []

    def guard(function):  # type: ignore[no-untyped-def]
        def checked(*a, **kw):  # type: ignore[no-untyped-def]
            assert not ledger.store.connection.in_transaction
            for store in (
                RewardLedgerStore.open(tmp_path / "ledger.db"),
                JudgeStore.open(tmp_path / "cache.db"),
            ):
                with store.transaction():
                    pass
                store.close()
            names.append(function.__name__)
            return function(*a, **kw)

        return checked

    monkeypatch.setattr(judge_binding, "validate_format", guard(judge_binding.validate_format))
    monkeypatch.setattr(
        cache_module, "score_transport_outcome", guard(cache_module.score_transport_outcome)
    )
    for name in ("inspect_original", "resolve_judge", "revalidate_ready"):
        monkeypatch.setattr(judge_backend, name, guard(getattr(judge_backend, name)))
    assert require(ledger, e, replies(1, 0, 0.5, 0.75)).content.slot_count == 4
    assert {"validate_format", "score_transport_outcome", "resolve_judge"} <= set(names)


def test_populated_immutable_tables_and_orphan_fks(setup):  # type: ignore[no-untyped-def]
    ledger, _, e = setup
    # A nonnumeric event is stored before final successful resolution.
    with pytest.raises(PendingRewards):
        require(ledger, e)
    assert require(ledger, e, replies(1, 0, 0.5, 0.75)).content.slot_count == 4
    for table in (
        "reward_ledger_meta",
        "updates",
        "snapshot_slots",
        "parent_links",
        "slot_events",
        "ready_slots",
        "sealed_vectors",
    ):
        assert ledger.store.execute("SELECT count(*) FROM " + table).fetchone()[0] > 0
        field = ledger.store.execute("PRAGMA table_info(" + table + ")").fetchone()["name"]
        for sql in ("DELETE FROM " + table, "UPDATE " + table + " SET " + field + "=" + field):
            with pytest.raises(sqlite3.IntegrityError):
                ledger.store.execute(sql)
    with pytest.raises(sqlite3.IntegrityError):
        ledger.store.execute(
            "INSERT INTO slot_events(update_id,slot_id,kind,detail_bytes) VALUES(?,?,?,?)",
            ("missing", "slot", "format_unavailable", b"{}"),
        )
    assert (
        list(DDL) == json.loads(Path("artifacts/t8a2/g4/design.json").read_text())["SQLite"]["ddl"]
    )


@pytest.mark.parametrize("readonly", [False, True])
def test_zero_seal_missing_ready_is_structural_corruption(tmp_path, readonly, monkeypatch):  # type: ignore[no-untyped-def]
    ledger = RewardLedger.create(
        tmp_path / "ledger.db",
        CacheLocation(namespace="software-cache", path=tmp_path / "absent.db"),
    )
    s = make_snapshot(2, raws=(b"bad1", b"bad2"))
    e = ledger.register_snapshot(s).expectation
    assert require(ledger, e).trainer_floats() == (0, 0)
    ledger.store.execute("DROP TRIGGER ready_slots_no_delete")
    ledger.store.execute("DELETE FROM ready_slots WHERE position=1")
    ledger.store.execute(
        next(s for s in DDL if s.startswith("CREATE TRIGGER ready_slots_no_delete"))
    )
    current = RewardLedger.open(
        tmp_path / "ledger.db", ledger.cache_config, global_cache_only=readonly
    )

    def no_work(*a, **kw):  # type: ignore[no-untyped-def]
        raise AssertionError("No availability path before structure")

    monkeypatch.setattr(judge_backend, "revalidate_ready", no_work)
    with pytest.raises(RewardIntegrityError):
        require(current, e)
    current.close()
    ledger.close()


def test_concurrent_seal_cas_same_content(setup, tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    import threading
    from concurrent.futures import ThreadPoolExecutor

    ledger, _, e = setup
    method = ledger._seal

    def interrupted(*a, **kw):  # type: ignore[no-untyped-def]
        raise sqlite3.OperationalError("leave ready before seal")

    monkeypatch.setattr(ledger, "_seal", interrupted)
    with pytest.raises(PendingRewards):
        require(ledger, e, replies(1, 0, 0.5, 0.75))
    monkeypatch.setattr(ledger, "_seal", method)
    # Validate all proofs before racing just the atomic seal. A public gate may
    # legitimately report temporary worker/cache unavailability under contention;
    # that availability policy must not weaken the CAS transaction test.
    packet = ledger._load(e)
    rows = ledger._ready_rows(packet)
    cache = ledger._cache(write=False)
    errors = {}
    validated = ledger._validated_ready(packet, rows, cache, errors)
    cache.store.close()
    assert validated is not None and not errors
    barrier = threading.Barrier(2)

    def worker(_):  # type: ignore[no-untyped-def]
        current = RewardLedger.open(tmp_path / "ledger.db", ledger.cache_config)
        try:
            barrier.wait(timeout=30)
            return current._seal(packet, rows, validated).seal_id
        finally:
            current.close()

    with ThreadPoolExecutor(2) as pool:
        ids = list(pool.map(worker, range(2)))
    assert len(set(ids)) == 1 and table_counts(ledger)["sealed_vectors"] == 1


@pytest.mark.parametrize("n", [1])
def test_atomic_seal_rollback_and_recovery_no_transport(setup, monkeypatch, n):  # type: ignore[no-untyped-def]
    ledger, _, e = setup
    execute = ledger.store.execute

    def faulty(sql, values=()):  # type: ignore[no-untyped-def]
        result = execute(sql, values)
        if sql.startswith("INSERT INTO sealed_vectors"):
            raise sqlite3.OperationalError("seal rollback")
        return result

    monkeypatch.setattr(ledger.store, "execute", faulty)
    mock = replies(1, 0, 0.5, 0.75)
    with pytest.raises(PendingRewards):
        require(ledger, e, mock)
    assert table_counts(ledger)["ready_slots"] == 4 and table_counts(ledger)["sealed_vectors"] == 0
    monkeypatch.setattr(ledger.store, "execute", execute)
    assert require(ledger, e).trainer_floats() == (1, 0, 0.5, 0.75) and len(mock.calls) == 4


PROCESS_CRASH = r"""
import os,sys
from pathlib import Path
from cmt_rl.reward_ledger import RewardLedger
from cmt_rl.reward_ledger_contracts import CacheLocation,UpdateSnapshot,SnapshotExpectation
from cmt_rl.judge_transport import ScriptedMockTransport,MockReply
s=UpdateSnapshot.from_json(Path(sys.argv[3]).read_bytes())
e=SnapshotExpectation.from_snapshot(s)
ledger=RewardLedger.open(Path(sys.argv[1]),CacheLocation(namespace='software-cache',path=Path(sys.argv[2])))
stage=sys.argv[4];execute=ledger.store.execute
if stage=='snapshot_rollback':
 def fault(sql,values=()):
  result=execute(sql,values)
  if sql.startswith('INSERT INTO snapshot_slots') and values[1]==1:os._exit(71)
  return result
 ledger.store.execute=fault
ledger.register_snapshot(s)
if stage=='snapshot':os._exit(71)
if stage=='parent':
 def fault(*a,**kw):os._exit(71)
 ledger._link_parent=fault
if stage=='success':
 def fault(*a,**kw):os._exit(71)
 ledger._associate=fault
if stage=='association':
 actual=ledger._associate
 def fault(*a,**kw):
  result=actual(*a,**kw)
  if result:os._exit(71)
  return result
 ledger._associate=fault
if stage=='seal':
 def fault(sql,values=()):
  result=execute(sql,values)
  if sql.startswith('INSERT INTO sealed_vectors'):os._exit(71)
  return result
 ledger.store.execute=fault
if stage=='sealed':
 actual=ledger._seal
 def fault(*a,**kw):
  result=actual(*a,**kw);os._exit(71)
 ledger._seal=fault
class LogMock(ScriptedMockTransport):
 def send(self,request,context):
  fd=os.open(sys.argv[5],os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
  os.write(fd,b'send\n');os.close(fd)
  if stage=='intent':os._exit(71)
  return super().send(request,context)
replies=tuple(MockReply(raw_response=('{"score":'+str(v)+'}').encode()) for v in (1,0,.5,.75))
ledger.resume(e,transport=LogMock(replies));os._exit(71)
"""


@pytest.mark.parametrize(
    "stage",
    [
        "snapshot_rollback",
        "snapshot",
        "parent",
        "success",
        "association",
        "seal",
        "sealed",
        "intent",
    ],
)
def test_fresh_process_original_crossdb_crash_recovery(setup, tmp_path, stage):  # type: ignore[no-untyped-def]
    import subprocess
    import sys

    ledger, s, e = setup
    path = tmp_path / "child-ledger.db"
    child_ledger = RewardLedger.create(path, ledger.cache_config)
    child_ledger.close()
    source = tmp_path / "original.json"
    source.write_bytes(model_bytes(s))
    log = tmp_path / "sends"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            PROCESS_CRASH,
            str(path),
            str(ledger.cache_config.path),
            str(source),
            stage,
            str(log),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 71, result.stderr
    current = RewardLedger.open(path, ledger.cache_config)
    try:
        if stage == "snapshot_rollback":
            with pytest.raises(PendingRewards):
                require(current, e)
            assert table_counts(current)["updates"] == 0
            assert not log.exists()
            return
        assert current.load_original(e).snapshot_sha256 == s.snapshot_sha256
        if stage == "intent":
            mock = ScriptedMockTransport(())
            # No transport permission for the other unresolved originals. An empty
            # mock passed as transport would legitimately reserve their budgets
            # before failing locally; the original uncertain request still stops.
            with pytest.raises(PendingRewards):
                require(current, e)
            assert not mock.calls and table_counts(current)["sealed_vectors"] == 0
            cache = JudgeStore.open_read_only(ledger.cache_config.path)
            assert cache.execute("SELECT count(*) FROM charges").fetchone()[0] == 1
            cache.close()
            return
        remaining = (
            4
            if stage in ("snapshot", "parent")
            else 3
            if stage in ("success", "association")
            else 0
        )
        mock = replies(
            *((1, 0, 0.5, 0.75) if remaining == 4 else (0, 0.5, 0.75) if remaining == 3 else ())
        )
        before = ready_rows(current)
        final = require(current, e, mock)
        assert final.trainer_floats() == (1, 0, 0.5, 0.75) and len(mock.calls) == remaining
        assert final.content.slot_ids == tuple(slot.original.identity.slot_id for slot in s.slots)
        for old in before:
            assert old in ready_rows(current)
        cache = JudgeStore.open_read_only(ledger.cache_config.path)
        assert cache.execute("SELECT count(*) FROM parents").fetchone()[0] == 1
        assert cache.execute("SELECT count(*) FROM charges").fetchone()[0] == 4
        cache.close()
    finally:
        current.close()


PROCESS_SEAL = r"""
import sys
from pathlib import Path
from cmt_rl.reward_ledger import RewardLedger
from cmt_rl.reward_ledger_contracts import CacheLocation,SnapshotExpectation,PendingRewards
service=RewardLedger.open(Path(sys.argv[1]),CacheLocation(namespace='software-cache',path=Path(sys.argv[2])))
e=SnapshotExpectation.from_json(Path(sys.argv[3]).read_bytes())
actual=service._seal
print('READY',flush=True);assert sys.stdin.readline().strip()=='GO'
for attempt in range(3):
 try:
  result=service.resume(e);break
 except PendingRewards:
  if attempt==2:raise
print(result.seal_id,flush=True);service.close()
"""


def test_fresh_process_seal_race_idempotent(setup, tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    import subprocess
    import sys

    ledger, _, e = setup
    actual = ledger._seal

    def stop(*a, **kw):  # type: ignore[no-untyped-def]
        raise sqlite3.OperationalError("preserve full ready original before seal")

    monkeypatch.setattr(ledger, "_seal", stop)
    with pytest.raises(PendingRewards):
        require(ledger, e, replies(1, 0, 0.5, 0.75))
    monkeypatch.setattr(ledger, "_seal", actual)
    path = tmp_path / "expectation.json"
    path.write_bytes(model_bytes(e))
    children = []
    try:
        for _ in range(2):
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-c",
                        PROCESS_SEAL,
                        str(tmp_path / "ledger.db"),
                        str(ledger.cache_config.path),
                        str(path),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        for p in children:
            assert p.stdout.readline().strip() == "READY"
        for p in children:
            p.stdin.write("GO\n")
            p.stdin.flush()
        seals = []
        for p in children:
            out, err = p.communicate(timeout=60)
            assert p.returncode == 0, err
            seals.append(out.strip())
        assert len(set(seals)) == 1 and table_counts(ledger)["sealed_vectors"] == 1
    finally:
        for p in children:
            if p.poll() is None:
                p.kill()
            p.communicate()


def test_association_rollback_retains_cache_success_then_repairs_zero_resend(setup, monkeypatch):  # type: ignore[no-untyped-def]
    ledger, _, e = setup
    execute = ledger.store.execute

    def fail(sql, values=()):  # type: ignore[no-untyped-def]
        result = execute(sql, values)
        if sql.startswith("INSERT INTO ready_slots"):
            raise sqlite3.OperationalError("association rollback")
        return result

    monkeypatch.setattr(ledger.store, "execute", fail)
    mock = replies(1, 0, 0.5, 0.75)
    with pytest.raises(PendingRewards):
        require(ledger, e, mock)
    assert len(mock.calls) == 1 and table_counts(ledger)["ready_slots"] == 0
    monkeypatch.setattr(ledger.store, "execute", execute)
    remaining = replies(0, 0.5, 0.75)
    assert require(ledger, e, remaining).trainer_floats() == (1, 0, 0.5, 0.75)
    assert len(remaining.calls) == 3


def test_parent_link_rollback_does_not_reset_budget_or_parent(setup, monkeypatch):  # type: ignore[no-untyped-def]
    ledger, _, e = setup
    execute = ledger.store.execute

    def fail(sql, values=()):  # type: ignore[no-untyped-def]
        result = execute(sql, values)
        if sql.startswith("INSERT INTO parent_links"):
            raise sqlite3.OperationalError("parent link rollback")
        return result

    monkeypatch.setattr(ledger.store, "execute", fail)
    mock = replies(1, 0, 0.5, 0.75)
    with pytest.raises(PendingRewards):
        require(ledger, e, mock)
    assert len(mock.calls) == 0 and table_counts(ledger)["parent_links"] == 0
    cache = JudgeStore.open_read_only(ledger.cache_config.path)
    assert cache.execute("SELECT count(*) FROM parents").fetchone()[0] == 1
    assert cache.execute("SELECT count(*) FROM charges").fetchone()[0] == 0
    cache.close()
    monkeypatch.setattr(ledger.store, "execute", execute)
    assert require(ledger, e, mock).content.slot_count == 4 and len(mock.calls) == 4


def test_no_private_truth_fallback(setup, monkeypatch):  # type: ignore[no-untyped-def]
    import cmt_verifier.operator_oracle as operator
    import cmt_verifier.p1_oracle as p1
    import cmt_verifier.sw_oracle as sw

    ledger, _, e = setup

    def forbidden(*a, **kw):  # type: ignore[no-untyped-def]
        raise AssertionError("No private oracle route")

    for module in (p1, sw, operator):
        for name in tuple(vars(module)):
            if name.startswith(("certify", "verify", "derive")) and callable(getattr(module, name)):
                monkeypatch.setattr(module, name, forbidden)
    assert require(ledger, e, replies(0, 0.25, 0.5, 0.75)).trainer_floats() == (0, 0.25, 0.5, 0.75)
