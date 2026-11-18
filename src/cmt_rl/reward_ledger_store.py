"""Independent immutable batch ledger schema; no cache/worker/provider imports."""

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from cmt_rl.reward_ledger_contracts import (
    RewardDeadlineError,
    RewardIntegrityError,
    RewardStorageError,
)

DDL: tuple[str, ...] = (
    ("PRAGMA journal_mode=WAL;"),
    ("PRAGMA synchronous=FULL;"),
    ("PRAGMA foreign_keys=ON;"),
    (
        "CREATE TABLE reward_ledger_meta (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
        "schema_version INTEGER NOT NULL CHECK(schema_version=1), protocol TEXT NOT NULL "
        "CHECK(protocol='reward-batch-ledger-v1')) STRICT;"
    ),
    (
        "CREATE TABLE updates (update_id TEXT PRIMARY KEY, snapshot_sha TEXT NOT NULL UNIQUE "
        "CHECK(length(snapshot_sha)=64), lineage_id TEXT NOT NULL, parent_checkpoint_sha TEXT "
        "NOT NULL, next_step INTEGER NOT NULL CHECK(next_step>=0), policy_sha TEXT NOT NULL "
        "CHECK(length(policy_sha)=64), batch_sha TEXT NOT NULL CHECK(length(batch_sha)=64), "
        "snapshot_bytes BLOB NOT NULL CHECK(length(snapshot_bytes)<=268435456), header_bytes "
        "BLOB NOT NULL, limits_bytes BLOB NOT NULL, reward_policy_bytes BLOB NOT NULL, "
        "slot_count INTEGER NOT NULL CHECK(slot_count>0), group_size INTEGER NOT NULL "
        "CHECK(group_size>1), group_count INTEGER NOT NULL CHECK(group_count>0), "
        "CHECK(slot_count=group_size*group_count), "
        "UNIQUE(lineage_id,parent_checkpoint_sha,next_step)) STRICT;"
    ),
    (
        "CREATE TABLE snapshot_slots (update_id TEXT NOT NULL REFERENCES updates(update_id), "
        "position INTEGER NOT NULL CHECK(position>=0), slot_id TEXT NOT NULL, "
        "runtime_group_id TEXT NOT NULL, sample_id TEXT NOT NULL, request_id TEXT NOT NULL, "
        "problem_id TEXT NOT NULL, public_task_key TEXT NOT NULL "
        "CHECK(length(public_task_key)=64), prompt_bytes BLOB NOT NULL, answer_contract_bytes "
        "BLOB NOT NULL, original_sha TEXT NOT NULL CHECK(length(original_sha)=64), raw_sha "
        "TEXT NOT NULL CHECK(length(raw_sha)=64), raw_length INTEGER NOT NULL "
        "CHECK(raw_length>=0), truncated INTEGER NOT NULL CHECK(truncated IN (0,1)), "
        "original_bytes BLOB NOT NULL, slot_binding_sha TEXT NOT NULL "
        "CHECK(length(slot_binding_sha)=64), PRIMARY KEY(update_id,slot_id), "
        "UNIQUE(update_id,position), UNIQUE(update_id,sample_id), "
        "UNIQUE(update_id,request_id), UNIQUE(update_id,slot_id,position,original_sha)) "
        "STRICT;"
    ),
    (
        "CREATE TABLE parent_links (update_id TEXT PRIMARY KEY REFERENCES updates(update_id), "
        "snapshot_sha TEXT NOT NULL, cache_namespace TEXT NOT NULL, parent_id TEXT NOT NULL "
        "CHECK(length(parent_id)=64), registration_bytes BLOB NOT NULL, registration_sha TEXT "
        "NOT NULL CHECK(length(registration_sha)=64)) STRICT;"
    ),
    (
        "CREATE TABLE slot_events (event_id INTEGER PRIMARY KEY, update_id TEXT NOT NULL "
        "REFERENCES updates(update_id), slot_id TEXT, kind TEXT NOT NULL CHECK(kind IN "
        "('parent_pending','format_unavailable','judge_unavailable','proof_unavailable','assoc"
        "iation_pending')), detail_bytes BLOB NOT NULL, FOREIGN KEY(update_id,slot_id) "
        "REFERENCES snapshot_slots(update_id,slot_id)) STRICT;"
    ),
    (
        "CREATE TABLE ready_slots (update_id TEXT NOT NULL, slot_id TEXT NOT NULL, position "
        "INTEGER NOT NULL, original_sha TEXT NOT NULL, source TEXT NOT NULL CHECK(source IN "
        "('shared_format_policy','judge_cache')), score_ticks INTEGER NOT NULL "
        "CHECK(score_ticks BETWEEN 0 AND 4), format_receipt_bytes BLOB NOT NULL, "
        "format_receipt_sha TEXT NOT NULL CHECK(length(format_receipt_sha)=64), "
        "current_request_fp TEXT, judge_success_pointer BLOB, association_bytes BLOB NOT "
        "NULL, association_sha TEXT NOT NULL CHECK(length(association_sha)=64), PRIMARY "
        "KEY(update_id,slot_id), UNIQUE(update_id,position), "
        "CHECK((source='shared_format_policy' AND score_ticks=0 AND current_request_fp IS "
        "NULL AND judge_success_pointer IS NULL) OR (source='judge_cache' AND "
        "current_request_fp IS NOT NULL AND judge_success_pointer IS NOT NULL)), FOREIGN "
        "KEY(update_id,slot_id,position,original_sha) REFERENCES "
        "snapshot_slots(update_id,slot_id,position,original_sha)) STRICT;"
    ),
    (
        "CREATE TABLE sealed_vectors (update_id TEXT PRIMARY KEY REFERENCES "
        "updates(update_id), seal_id TEXT NOT NULL UNIQUE CHECK(length(seal_id)=64), "
        "content_bytes BLOB NOT NULL, content_sha TEXT NOT NULL "
        "CHECK(length(content_sha)=64), association_set_sha TEXT NOT NULL "
        "CHECK(length(association_set_sha)=64), sealed_at_ns INTEGER NOT NULL) STRICT;"
    ),
    ("CREATE INDEX slot_events_update ON slot_events(update_id,event_id);"),
    (
        "CREATE TRIGGER reward_ledger_meta_no_update BEFORE UPDATE ON reward_ledger_meta "
        "BEGIN SELECT RAISE(ABORT,'immutable reward_ledger_meta'); END;"
    ),
    (
        "CREATE TRIGGER reward_ledger_meta_no_delete BEFORE DELETE ON reward_ledger_meta "
        "BEGIN SELECT RAISE(ABORT,'immutable reward_ledger_meta'); END;"
    ),
    (
        "CREATE TRIGGER updates_no_update BEFORE UPDATE ON updates BEGIN SELECT "
        "RAISE(ABORT,'immutable updates'); END;"
    ),
    (
        "CREATE TRIGGER updates_no_delete BEFORE DELETE ON updates BEGIN SELECT "
        "RAISE(ABORT,'immutable updates'); END;"
    ),
    (
        "CREATE TRIGGER snapshot_slots_no_update BEFORE UPDATE ON snapshot_slots BEGIN SELECT "
        "RAISE(ABORT,'immutable snapshot_slots'); END;"
    ),
    (
        "CREATE TRIGGER snapshot_slots_no_delete BEFORE DELETE ON snapshot_slots BEGIN SELECT "
        "RAISE(ABORT,'immutable snapshot_slots'); END;"
    ),
    (
        "CREATE TRIGGER parent_links_no_update BEFORE UPDATE ON parent_links BEGIN SELECT "
        "RAISE(ABORT,'immutable parent_links'); END;"
    ),
    (
        "CREATE TRIGGER parent_links_no_delete BEFORE DELETE ON parent_links BEGIN SELECT "
        "RAISE(ABORT,'immutable parent_links'); END;"
    ),
    (
        "CREATE TRIGGER slot_events_no_update BEFORE UPDATE ON slot_events BEGIN SELECT "
        "RAISE(ABORT,'immutable slot_events'); END;"
    ),
    (
        "CREATE TRIGGER slot_events_no_delete BEFORE DELETE ON slot_events BEGIN SELECT "
        "RAISE(ABORT,'immutable slot_events'); END;"
    ),
    (
        "CREATE TRIGGER ready_slots_no_update BEFORE UPDATE ON ready_slots BEGIN SELECT "
        "RAISE(ABORT,'immutable ready_slots'); END;"
    ),
    (
        "CREATE TRIGGER ready_slots_no_delete BEFORE DELETE ON ready_slots BEGIN SELECT "
        "RAISE(ABORT,'immutable ready_slots'); END;"
    ),
    (
        "CREATE TRIGGER sealed_vectors_no_update BEFORE UPDATE ON sealed_vectors BEGIN SELECT "
        "RAISE(ABORT,'immutable sealed_vectors'); END;"
    ),
    (
        "CREATE TRIGGER sealed_vectors_no_delete BEFORE DELETE ON sealed_vectors BEGIN SELECT "
        "RAISE(ABORT,'immutable sealed_vectors'); END;"
    ),
)


class Clock(Protocol):
    def time_ns(self) -> int: ...
    def monotonic_ns(self) -> int: ...


class SystemClock:
    def time_ns(self) -> int:
        return time.time_ns()

    def monotonic_ns(self) -> int:
        return time.monotonic_ns()


@dataclass(frozen=True)
class Stamp:
    wall: int
    mono: int
    healthy: bool


class RewardLedgerStore:
    def __init__(
        self,
        connection: sqlite3.Connection,
        *,
        clock: Clock | None = None,
        operation_timeout_ns: int = 30_000_000_000,
        read_only: bool = False,
    ) -> None:
        if type(operation_timeout_ns) is not int or not 0 < operation_timeout_ns < 2**63:
            connection.close()
            raise ValueError("Operation timeout must be a bounded positive integer")
        self.connection = connection
        connection.row_factory = sqlite3.Row
        self.clock = clock or SystemClock()
        self.operation_timeout_ns = operation_timeout_ns
        self.read_only = read_only
        self._last: Stamp | None = None
        self._clock_healthy = True

    @classmethod
    def create(
        cls, path: Path, *, clock: Clock | None = None, operation_timeout_ns: int = 30_000_000_000
    ) -> "RewardLedgerStore":
        # Exclusive creation, not exists()+connect(), prevents concurrent clobbering.
        with path.open("xb"):
            pass
        store = cls._connect(path, False, clock, operation_timeout_ns)
        try:
            for pragma in DDL[:3]:
                store.connection.execute(pragma)
            with store.transaction():
                for statement in DDL[3:]:
                    store.connection.execute(statement)
                store.connection.execute(
                    "INSERT INTO reward_ledger_meta VALUES(1,1,'reward-batch-ledger-v1')"
                )
            store._verify()
            return store
        except BaseException:
            store.close()
            raise

    @classmethod
    def _connect(
        cls, path: Path, read_only: bool, clock: Clock | None, timeout: int
    ) -> "RewardLedgerStore":
        if sqlite3.sqlite_version_info < (3, 37):
            raise RewardStorageError("SQLite STRICT tables require SQLite>=3.37")
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(
                path.resolve().as_uri() + ("?mode=ro" if read_only else "?mode=rw"),
                uri=True,
                isolation_level=None,
                timeout=0,
            )
            store = cls(conn, clock=clock, operation_timeout_ns=timeout, read_only=read_only)
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA synchronous=FULL")
            if read_only:
                conn.execute("PRAGMA query_only=ON")
            return store
        except sqlite3.Error as exc:
            if conn is not None:
                conn.close()
            raise RewardStorageError("Cannot open reward ledger") from exc
        except BaseException:
            if conn is not None:
                conn.close()
            raise

    @classmethod
    def open(
        cls, path: Path, *, clock: Clock | None = None, operation_timeout_ns: int = 30_000_000_000
    ) -> "RewardLedgerStore":
        store = cls._connect(path, False, clock, operation_timeout_ns)
        try:
            store._verify()
            return store
        except BaseException:
            store.close()
            raise

    @classmethod
    def open_read_only(
        cls, path: Path, *, clock: Clock | None = None, operation_timeout_ns: int = 30_000_000_000
    ) -> "RewardLedgerStore":
        store = cls._connect(path, True, clock, operation_timeout_ns)
        try:
            store._verify()
            return store
        except BaseException:
            store.close()
            raise

    def _verify(self) -> None:
        c = self.connection
        for name, value in [("journal_mode", "wal"), ("synchronous", 2), ("foreign_keys", 1)]:
            if c.execute("PRAGMA " + name).fetchone()[0] != value:
                raise RewardIntegrityError("Incompatible SQLite pragma: " + name)
        expected = {s.removesuffix(";") for s in DDL[3:]}
        actual = {
            r[0]
            for r in c.execute(
                "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
            )
        }
        meta = (
            c.execute("SELECT * FROM reward_ledger_meta").fetchone() if actual == expected else None
        )
        if actual != expected or meta is None or tuple(meta) != (1, 1, "reward-batch-ledger-v1"):
            raise RewardIntegrityError("Unsupported or modified reward ledger schema")
        if c.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise RewardIntegrityError("Broken reward ledger foreign keys")

    def stamp(self) -> Stamp:
        wall, mono = self.clock.time_ns(), self.clock.monotonic_ns()
        if type(wall) is not int or type(mono) is not int or not 0 < wall < 2**63:
            self._clock_healthy = False
        last = self._last
        if last and (
            wall < last.wall
            or mono < last.mono
            or abs((wall - last.wall) - (mono - last.mono)) > 1_000_000_000
        ):
            self._clock_healthy = False
        stamp = Stamp(wall, mono, self._clock_healthy)
        self._last = stamp
        return stamp

    def deadline(self) -> int:
        return self.clock.monotonic_ns() + self.operation_timeout_ns

    def execute(self, sql: str, values: tuple[object, ...] = ()) -> sqlite3.Cursor:
        return self.connection.execute(sql, values)

    @contextmanager
    def transaction(self, deadline: int | None = None) -> Iterator[None]:
        if self.read_only or self.connection.in_transaction:
            raise RewardStorageError("Read-only or nested write transaction")
        until = self.deadline() if deadline is None else deadline
        remaining = until - self.clock.monotonic_ns()
        if remaining <= 0:
            raise RewardDeadlineError("Operation deadline expired")
        self.connection.execute(
            f"PRAGMA busy_timeout={max(1, min(remaining // 1_000_000, 2147483647))}"
        )
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            if self.clock.monotonic_ns() >= until:
                raise RewardDeadlineError("Operation deadline expired acquiring writer")
            yield
            if self.clock.monotonic_ns() >= until:
                raise RewardDeadlineError("Operation deadline expired before commit")
            self.connection.commit()
        except BaseException:
            if self.connection.in_transaction:
                self.connection.rollback()
            raise

    def close(self) -> None:
        self.connection.close()
