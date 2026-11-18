"""Local SQLite durability and bounded transactions; no judge/worker execution."""

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from cmt_rl.judge_cache_contracts import (
    CacheDeadlineError,
    CacheIntegrityError,
    CacheStorageError,
)

DDL: tuple[str, ...] = (
    ("PRAGMA journal_mode=WAL;"),
    ("PRAGMA synchronous=FULL;"),
    ("PRAGMA foreign_keys=ON;"),
    (
        "CREATE TABLE store_meta (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
        "schema_version INTEGER NOT NULL CHECK(schema_version=1), protocol TEXT NOT NULL "
        "CHECK(protocol='judge-cache-v1')) STRICT;"
    ),
    (
        "CREATE TABLE requests (fingerprint TEXT PRIMARY KEY CHECK(length(fingerprint)=64), "
        "fingerprint_bytes BLOB NOT NULL, wire_bytes BLOB NOT NULL, spec_bytes BLOB NOT NULL, "
        "codec TEXT NOT NULL CHECK(codec='direct-score-v1')) STRICT;"
    ),
    (
        "CREATE TABLE parents (parent_id TEXT PRIMARY KEY, lineage_id TEXT NOT NULL, "
        "checkpoint_sha TEXT NOT NULL, next_step INTEGER NOT NULL CHECK(next_step>=0), "
        "binding_bytes BLOB NOT NULL, policy_bytes BLOB NOT NULL, max_submissions INTEGER NOT "
        "NULL CHECK(max_submissions>=0), UNIQUE(lineage_id,checkpoint_sha,next_step)) STRICT;"
    ),
    (
        "CREATE TABLE resolutions (resolution_id TEXT PRIMARY KEY, parent_id TEXT NOT NULL "
        "REFERENCES parents(parent_id), request_fp TEXT NOT NULL REFERENCES "
        "requests(fingerprint), binding_bytes BLOB NOT NULL, policy_bytes BLOB NOT NULL, "
        "max_submissions INTEGER NOT NULL CHECK(max_submissions>=1), max_ambiguous_duplicates "
        "INTEGER NOT NULL CHECK(max_ambiguous_duplicates>=0), UNIQUE(parent_id,request_fp), "
        "UNIQUE(resolution_id,parent_id,request_fp)) STRICT;"
    ),
    (
        "CREATE TABLE attempts (attempt_id TEXT PRIMARY KEY, resolution_id TEXT NOT NULL, "
        "parent_id TEXT NOT NULL, request_fp TEXT NOT NULL, ordinal INTEGER NOT NULL "
        "CHECK(ordinal>=1), fence INTEGER NOT NULL CHECK(fence>=1), token TEXT NOT NULL, "
        "owner TEXT NOT NULL, reserved_ns INTEGER NOT NULL, deadline_ns INTEGER NOT NULL, "
        "lease_ns INTEGER NOT NULL, context_bytes BLOB NOT NULL, ambiguous_root_id TEXT "
        "REFERENCES attempts(attempt_id), ambiguous_depth INTEGER NOT NULL "
        "CHECK(ambiguous_depth>=0), CHECK(reserved_ns<deadline_ns AND deadline_ns<lease_ns), "
        "CHECK((ambiguous_root_id IS NULL AND ambiguous_depth=0) OR (ambiguous_root_id IS NOT "
        "NULL AND ambiguous_depth>=1)), UNIQUE(resolution_id,ordinal), "
        "UNIQUE(request_fp,fence), UNIQUE(attempt_id,request_fp), FOREIGN "
        "KEY(resolution_id,parent_id,request_fp) REFERENCES "
        "resolutions(resolution_id,parent_id,request_fp)) STRICT;"
    ),
    (
        "CREATE TABLE charges (attempt_id TEXT PRIMARY KEY REFERENCES attempts(attempt_id), "
        "parent_id TEXT NOT NULL REFERENCES parents(parent_id), resolution_id TEXT NOT NULL "
        "REFERENCES resolutions(resolution_id), submission_units INTEGER NOT NULL "
        "CHECK(submission_units=1), ambiguous_units INTEGER NOT NULL CHECK(ambiguous_units IN "
        "(0,1))) STRICT;"
    ),
    (
        "CREATE TABLE claims (request_fp TEXT PRIMARY KEY REFERENCES requests(fingerprint), "
        "fence INTEGER NOT NULL CHECK(fence>=1), token TEXT NOT NULL, attempt_id TEXT NOT "
        "NULL UNIQUE REFERENCES attempts(attempt_id), deadline_ns INTEGER NOT NULL, lease_ns "
        "INTEGER NOT NULL, state TEXT NOT NULL CHECK(state IN "
        "('active','closed','uncertain')), CHECK(deadline_ns<lease_ns)) STRICT;"
    ),
    (
        "CREATE TABLE attempt_events (event_id INTEGER PRIMARY KEY, attempt_id TEXT NOT NULL "
        "REFERENCES attempts(attempt_id), event_key TEXT NOT NULL, event_kind TEXT NOT NULL "
        "CHECK(event_kind IN "
        "('intent','dispatch','known_not_sent','uncertain','failed','late','accepted')), "
        "time_ns INTEGER NOT NULL, detail_bytes BLOB NOT NULL, UNIQUE(attempt_id,event_key)) "
        "STRICT;"
    ),
    ("CREATE UNIQUE INDEX one_dispatch ON attempt_events(attempt_id) WHERE event_kind='dispatch';"),
    (
        "CREATE TABLE outcomes (outcome_id TEXT PRIMARY KEY, attempt_id TEXT NOT NULL, "
        "request_fp TEXT NOT NULL, received_ns INTEGER NOT NULL, record_bytes BLOB NOT NULL "
        "CHECK(length(record_bytes)<=262144), raw_bytes BLOB NOT NULL "
        "CHECK(length(raw_bytes)<=65536), raw_sha TEXT NOT NULL CHECK(length(raw_sha)=64), "
        "capture_scope TEXT NOT NULL CHECK(capture_scope IN ('complete','prefix','unknown')), "
        "total_bytes INTEGER CHECK(total_bytes IS NULL OR total_bytes>=length(raw_bytes)), "
        "usage_bytes BLOB NOT NULL, validation_class TEXT NOT NULL CHECK(validation_class IN "
        "('score_valid','unavailable','invalid_contract')), score_ticks INTEGER "
        "CHECK(score_ticks IS NULL OR score_ticks BETWEEN 0 AND 4), "
        "CHECK((validation_class='score_valid' AND score_ticks IS NOT NULL) OR "
        "(validation_class!='score_valid' AND score_ticks IS NULL)), "
        "UNIQUE(outcome_id,request_fp,score_ticks), FOREIGN KEY(attempt_id,request_fp) "
        "REFERENCES attempts(attempt_id,request_fp)) STRICT;"
    ),
    (
        "CREATE TABLE cache_successes (request_fp TEXT PRIMARY KEY REFERENCES "
        "requests(fingerprint), outcome_id TEXT NOT NULL UNIQUE, score_ticks INTEGER NOT NULL "
        "CHECK(score_ticks BETWEEN 0 AND 4), committed_ns INTEGER NOT NULL, proof_bytes BLOB "
        "NOT NULL, FOREIGN KEY(outcome_id,request_fp,score_ticks) REFERENCES "
        "outcomes(outcome_id,request_fp,score_ticks)) STRICT;"
    ),
    ("CREATE INDEX charge_parent ON charges(parent_id);"),
    ("CREATE INDEX charge_resolution ON charges(resolution_id);"),
    ("CREATE INDEX outcome_attempt ON outcomes(attempt_id);"),
    (
        "CREATE TRIGGER store_meta_no_update BEFORE UPDATE ON store_meta BEGIN SELECT "
        "RAISE(ABORT,'immutable store_meta'); END;"
    ),
    (
        "CREATE TRIGGER store_meta_no_delete BEFORE DELETE ON store_meta BEGIN SELECT "
        "RAISE(ABORT,'immutable store_meta'); END;"
    ),
    (
        "CREATE TRIGGER requests_no_update BEFORE UPDATE ON requests BEGIN SELECT "
        "RAISE(ABORT,'immutable requests'); END;"
    ),
    (
        "CREATE TRIGGER requests_no_delete BEFORE DELETE ON requests BEGIN SELECT "
        "RAISE(ABORT,'immutable requests'); END;"
    ),
    (
        "CREATE TRIGGER parents_no_update BEFORE UPDATE ON parents BEGIN SELECT "
        "RAISE(ABORT,'immutable parents'); END;"
    ),
    (
        "CREATE TRIGGER parents_no_delete BEFORE DELETE ON parents BEGIN SELECT "
        "RAISE(ABORT,'immutable parents'); END;"
    ),
    (
        "CREATE TRIGGER resolutions_no_update BEFORE UPDATE ON resolutions BEGIN SELECT "
        "RAISE(ABORT,'immutable resolutions'); END;"
    ),
    (
        "CREATE TRIGGER resolutions_no_delete BEFORE DELETE ON resolutions BEGIN SELECT "
        "RAISE(ABORT,'immutable resolutions'); END;"
    ),
    (
        "CREATE TRIGGER attempts_no_update BEFORE UPDATE ON attempts BEGIN SELECT "
        "RAISE(ABORT,'immutable attempts'); END;"
    ),
    (
        "CREATE TRIGGER attempts_no_delete BEFORE DELETE ON attempts BEGIN SELECT "
        "RAISE(ABORT,'immutable attempts'); END;"
    ),
    (
        "CREATE TRIGGER charges_no_update BEFORE UPDATE ON charges BEGIN SELECT "
        "RAISE(ABORT,'immutable charges'); END;"
    ),
    (
        "CREATE TRIGGER charges_no_delete BEFORE DELETE ON charges BEGIN SELECT "
        "RAISE(ABORT,'immutable charges'); END;"
    ),
    (
        "CREATE TRIGGER attempt_events_no_update BEFORE UPDATE ON attempt_events BEGIN SELECT "
        "RAISE(ABORT,'immutable attempt_events'); END;"
    ),
    (
        "CREATE TRIGGER attempt_events_no_delete BEFORE DELETE ON attempt_events BEGIN SELECT "
        "RAISE(ABORT,'immutable attempt_events'); END;"
    ),
    (
        "CREATE TRIGGER outcomes_no_update BEFORE UPDATE ON outcomes BEGIN SELECT "
        "RAISE(ABORT,'immutable outcomes'); END;"
    ),
    (
        "CREATE TRIGGER outcomes_no_delete BEFORE DELETE ON outcomes BEGIN SELECT "
        "RAISE(ABORT,'immutable outcomes'); END;"
    ),
    (
        "CREATE TRIGGER cache_successes_no_update BEFORE UPDATE ON cache_successes BEGIN "
        "SELECT RAISE(ABORT,'immutable cache_successes'); END;"
    ),
    (
        "CREATE TRIGGER cache_successes_no_delete BEFORE DELETE ON cache_successes BEGIN "
        "SELECT RAISE(ABORT,'immutable cache_successes'); END;"
    ),
    (
        "CREATE TRIGGER claims_no_delete BEFORE DELETE ON claims BEGIN SELECT "
        "RAISE(ABORT,'claim epoch cannot reset'); END;"
    ),
    (
        "CREATE TRIGGER claims_transition BEFORE UPDATE ON claims WHEN "
        "NEW.request_fp!=OLD.request_fp OR NOT ((NEW.fence=OLD.fence AND NEW.token=OLD.token "
        "AND NEW.attempt_id=OLD.attempt_id AND NEW.deadline_ns=OLD.deadline_ns AND "
        "NEW.lease_ns=OLD.lease_ns AND OLD.state='active' AND NEW.state IN "
        "('closed','uncertain')) OR (NEW.fence=OLD.fence+1 AND NEW.token!=OLD.token AND "
        "NEW.attempt_id!=OLD.attempt_id AND NEW.state='active')) BEGIN SELECT "
        "RAISE(ABORT,'invalid claim transition'); END;"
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


class JudgeStore:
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
    ) -> "JudgeStore":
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
                store.connection.execute("INSERT INTO store_meta VALUES(1,1,'judge-cache-v1')")
            store._verify()
            return store
        except BaseException:
            store.close()
            raise

    @classmethod
    def _connect(
        cls, path: Path, read_only: bool, clock: Clock | None, timeout: int
    ) -> "JudgeStore":
        if sqlite3.sqlite_version_info < (3, 37):
            raise CacheStorageError("SQLite STRICT tables require SQLite>=3.37")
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
            raise CacheStorageError("Cannot open judge store") from exc
        except BaseException:
            if conn is not None:
                conn.close()
            raise

    @classmethod
    def open(
        cls, path: Path, *, clock: Clock | None = None, operation_timeout_ns: int = 30_000_000_000
    ) -> "JudgeStore":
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
    ) -> "JudgeStore":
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
                raise CacheIntegrityError("Incompatible SQLite pragma: " + name)
        expected = {s.removesuffix(";") for s in DDL[3:]}
        actual = {
            r[0]
            for r in c.execute(
                "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
            )
        }
        meta = c.execute("SELECT * FROM store_meta").fetchone() if actual == expected else None
        if actual != expected or meta is None or tuple(meta) != (1, 1, "judge-cache-v1"):
            raise CacheIntegrityError("Unsupported or modified judge store schema")
        if c.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise CacheIntegrityError("Broken judge store foreign keys")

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
            raise CacheStorageError("Read-only or nested write transaction")
        until = self.deadline() if deadline is None else deadline
        remaining = until - self.clock.monotonic_ns()
        if remaining <= 0:
            raise CacheDeadlineError("Operation deadline expired")
        self.connection.execute(
            f"PRAGMA busy_timeout={max(1, min(remaining // 1_000_000, 2147483647))}"
        )
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            if self.clock.monotonic_ns() >= until:
                raise CacheDeadlineError("Operation deadline expired acquiring writer")
            yield
            if self.clock.monotonic_ns() >= until:
                raise CacheDeadlineError("Operation deadline expired before commit")
            self.connection.commit()
        except BaseException:
            if self.connection.in_transaction:
                self.connection.rollback()
            raise

    def close(self) -> None:
        self.connection.close()
