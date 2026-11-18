"""Storage tests use only pure contracts and temporary SQLite files."""

import sqlite3
import time
from pathlib import Path

import pytest
from pydantic import ValidationError

from cmt_rl.judge_cache import JudgeCache
from cmt_rl.judge_cache_contracts import (
    CacheDeadlineError,
    CacheIntegrityError,
    CacheStorageError,
    ParentBinding,
    RetryPolicy,
)
from cmt_rl.judge_contracts import sha256
from cmt_rl.judge_store import DDL, JudgeStore


def binding() -> ParentBinding:
    return ParentBinding(
        lineage_id="test-lineage",
        parent_checkpoint_sha256=sha256(b"checkpoint"),
        expected_next_step=1,
        policy_snapshot_sha256=sha256(b"policy"),
        batch_snapshot_sha256=sha256(b"batch"),
        execution_config_sha256=sha256(b"config"),
    )


def test_schema_pragmas_readonly_and_exclusive_creation(tmp_path: Path) -> None:
    path = tmp_path / "cache.db"
    s = JudgeStore.create(path)
    for name, value in [("journal_mode", "wal"), ("synchronous", 2), ("foreign_keys", 1)]:
        assert s.execute("PRAGMA " + name).fetchone()[0] == value
    with pytest.raises(FileExistsError):
        JudgeStore.create(path)
    r = JudgeStore.open_read_only(path)
    assert r.execute("PRAGMA query_only").fetchone()[0] == 1
    with pytest.raises(sqlite3.OperationalError):
        r.execute("INSERT INTO store_meta VALUES(2,1,?)", ("x",))
    r.close()
    s.close()
    with pytest.raises(CacheStorageError):
        JudgeStore.open(tmp_path / "missing.db")
    assert not (tmp_path / "missing.db").exists()


@pytest.mark.parametrize(
    "table",
    [
        "store_meta",
        "requests",
        "parents",
        "resolutions",
        "attempts",
        "charges",
        "attempt_events",
        "outcomes",
        "cache_successes",
    ],
)
@pytest.mark.parametrize("verb", ["UPDATE", "DELETE"])
def test_immutable_tables_have_abort_triggers(table: str, verb: str, tmp_path: Path) -> None:
    s = JudgeStore.create(tmp_path / "db")
    trigger = s.execute(
        "SELECT sql FROM sqlite_master WHERE name=?", (table + "_no_" + verb.lower(),)
    ).fetchone()[0]
    assert f"BEFORE {verb} ON {table}" in trigger and "RAISE(ABORT" in trigger
    # Actual mutation of a populated immutable fact, not just a mirrored definition.
    cache = JudgeCache(s)
    cache.register_parent(binding(), RetryPolicy(), 1)
    with pytest.raises(sqlite3.IntegrityError):
        s.execute(
            "DELETE FROM parents" if verb == "DELETE" else "UPDATE parents SET max_submissions=2"
        )
    s.close()


def test_schema_modification_and_foreign_key_fail_closed(tmp_path: Path) -> None:
    path = tmp_path / "db"
    s = JudgeStore.create(path)
    with pytest.raises(sqlite3.IntegrityError):
        s.execute(
            "INSERT INTO claims VALUES(?,?,?,?,?,?,?)",
            ("f" * 64, 1, "token", "none", 1, 2, "active"),
        )
    s.execute("DROP TRIGGER outcomes_no_update")
    s.close()
    with pytest.raises(CacheIntegrityError):
        JudgeStore.open(path)


def test_parent_identity_mismatch_and_strict_budgets(tmp_path: Path) -> None:
    s = JudgeStore.create(tmp_path / "db")
    cache = JudgeCache(s)
    parent = cache.register_parent(binding(), RetryPolicy(), 1)
    assert cache.register_parent(binding(), RetryPolicy(), 1) == parent
    for changed in [
        binding().model_copy(update={"batch_snapshot_sha256": sha256(b"other")}),
        binding().model_copy(update={"execution_config_sha256": sha256(b"other")}),
    ]:
        with pytest.raises(CacheIntegrityError):
            cache.register_parent(changed, RetryPolicy(), 1)
    with pytest.raises(CacheIntegrityError):
        cache.register_parent(binding(), RetryPolicy(max_attempts=2), 1)
    for value in [True, 1.0, -1]:
        with pytest.raises(ValidationError):
            cache.register_parent(binding(), RetryPolicy(), value)
    for value in ["idempotent_replay", True]:
        with pytest.raises(ValidationError):
            RetryPolicy.model_validate({"ambiguity_mode": value})
    s.close()


def test_rollback_busy_and_nested_deadlines(tmp_path: Path) -> None:
    path = tmp_path / "db"
    a = JudgeStore.create(path)
    b = JudgeStore.open(path, operation_timeout_ns=30_000_000)
    with pytest.raises(RuntimeError), a.transaction():
        a.execute("INSERT INTO parents VALUES(?,?,?,?,?,?,?)", ("p", "l", "h", 0, b"{}", b"{}", 1))
        raise RuntimeError("injected")
    assert a.execute("SELECT count(*) FROM parents").fetchone()[0] == 0
    with a.transaction():
        before = time.monotonic()
        with pytest.raises(sqlite3.OperationalError):
            with b.transaction():
                pass
        assert time.monotonic() - before < 1
    with pytest.raises(CacheDeadlineError):
        with b.transaction(deadline=0):
            pass
    assert not a.connection.in_transaction and not b.connection.in_transaction
    with b.transaction():
        pass
    b.close()
    a.close()


def test_reviewed_ddl_is_used_unchanged() -> None:
    import json

    assert (
        list(DDL) == json.loads(Path("artifacts/t8a2/g2/design.json").read_text())["sqlite"]["ddl"]
    )
