"""Separate observation schema and bounded SQLite lifecycle; no G2 cache imports."""

import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

from cmt_rl.judge_observation_contracts import (
    ClockEvidence,
    ObservationDeadlineError,
    ObservationIntegrityError,
    ObservationStorageError,
)

DDL: tuple[str, ...] = (
    ("PRAGMA journal_mode=WAL;"),
    ("PRAGMA synchronous=FULL;"),
    ("PRAGMA foreign_keys=ON;"),
    (
        "CREATE TABLE observation_meta (singleton INTEGER PRIMARY KEY CHECK(singleton=1), "
        "schema_version INTEGER NOT NULL CHECK(schema_version=1), protocol TEXT NOT NULL "
        "CHECK(protocol='judge-observations-v1')) STRICT;"
    ),
    (
        "CREATE TABLE plans (plan_digest TEXT PRIMARY KEY CHECK(length(plan_digest)=64), "
        "plan_key TEXT NOT NULL UNIQUE, definition_bytes BLOB NOT NULL, policy_bytes BLOB NOT "
        "NULL, schedule_count INTEGER NOT NULL CHECK(schedule_count BETWEEN 1 AND 10000), "
        "max_submissions INTEGER NOT NULL CHECK(max_submissions>=0 AND "
        "max_submissions<=schedule_count)) STRICT;"
    ),
    (
        "CREATE TABLE observation_requests (fingerprint TEXT PRIMARY KEY "
        "CHECK(length(fingerprint)=64), fingerprint_bytes BLOB NOT NULL, wire_bytes BLOB NOT "
        "NULL, spec_bytes BLOB NOT NULL, codec TEXT NOT NULL CHECK(codec='direct-score-v1')) "
        "STRICT;"
    ),
    (
        "CREATE TABLE planned_observations (observation_id TEXT PRIMARY KEY "
        "CHECK(length(observation_id)=64), plan_digest TEXT NOT NULL REFERENCES "
        "plans(plan_digest), case_id TEXT NOT NULL, replicate_index INTEGER NOT NULL "
        "CHECK(replicate_index>=0), request_fp TEXT NOT NULL REFERENCES "
        "observation_requests(fingerprint), schedule_order INTEGER NOT NULL "
        "CHECK(schedule_order>=0), prepared_bytes BLOB NOT NULL "
        "CHECK(length(prepared_bytes)<=1048576), original_binding_bytes BLOB NOT NULL, "
        "UNIQUE(plan_digest,case_id,replicate_index), UNIQUE(plan_digest,schedule_order), "
        "UNIQUE(observation_id,plan_digest,request_fp)) STRICT;"
    ),
    (
        "CREATE TABLE observation_attempts (attempt_id TEXT PRIMARY KEY, observation_id TEXT "
        "NOT NULL UNIQUE, plan_digest TEXT NOT NULL, request_fp TEXT NOT NULL, fence INTEGER "
        "NOT NULL CHECK(fence=1), token TEXT NOT NULL, reserved_ns INTEGER NOT NULL, "
        "deadline_ns INTEGER NOT NULL, lease_ns INTEGER NOT NULL, context_bytes BLOB NOT "
        "NULL, CHECK(reserved_ns<deadline_ns AND deadline_ns<lease_ns), "
        "UNIQUE(attempt_id,observation_id,plan_digest), UNIQUE(attempt_id,plan_digest), "
        "FOREIGN KEY(observation_id,plan_digest,request_fp) REFERENCES "
        "planned_observations(observation_id,plan_digest,request_fp)) STRICT;"
    ),
    (
        "CREATE TABLE observation_charges (attempt_id TEXT PRIMARY KEY, observation_id TEXT "
        "NOT NULL UNIQUE, plan_digest TEXT NOT NULL REFERENCES plans(plan_digest), "
        "submission_units INTEGER NOT NULL CHECK(submission_units=1), FOREIGN "
        "KEY(attempt_id,observation_id,plan_digest) REFERENCES "
        "observation_attempts(attempt_id,observation_id,plan_digest)) STRICT;"
    ),
    (
        "CREATE TABLE observation_claims (observation_id TEXT PRIMARY KEY REFERENCES "
        "planned_observations(observation_id), attempt_id TEXT NOT NULL UNIQUE REFERENCES "
        "observation_attempts(attempt_id), fence INTEGER NOT NULL CHECK(fence=1), token TEXT "
        "NOT NULL, deadline_ns INTEGER NOT NULL, lease_ns INTEGER NOT NULL, state TEXT NOT "
        "NULL CHECK(state IN ('active','uncertain','closed')), CHECK(deadline_ns<lease_ns)) "
        "STRICT;"
    ),
    (
        "CREATE TABLE observation_events (event_id INTEGER PRIMARY KEY, attempt_id TEXT NOT "
        "NULL REFERENCES observation_attempts(attempt_id), event_key TEXT NOT NULL, kind TEXT "
        "NOT NULL CHECK(kind IN "
        "('intent','dispatch','known_not_sent','uncertain','delivered','late','terminal')), "
        "time_ns INTEGER NOT NULL, detail_bytes BLOB NOT NULL, UNIQUE(attempt_id,event_key)) "
        "STRICT;"
    ),
    (
        "CREATE UNIQUE INDEX observation_one_dispatch ON observation_events(attempt_id) WHERE "
        "kind='dispatch';"
    ),
    (
        "CREATE TABLE observation_deliveries (delivery_id TEXT PRIMARY KEY, attempt_id TEXT "
        "NOT NULL REFERENCES observation_attempts(attempt_id), received_ns INTEGER NOT NULL, "
        "record_bytes BLOB NOT NULL CHECK(length(record_bytes)<=262144), raw_bytes BLOB NOT "
        "NULL CHECK(length(raw_bytes)<=65536), raw_sha TEXT NOT NULL "
        "CHECK(length(raw_sha)=64), capture_scope TEXT NOT NULL CHECK(capture_scope IN "
        "('complete','prefix','unknown')), total_bytes INTEGER CHECK(total_bytes IS NULL OR "
        "total_bytes>=length(raw_bytes)), usage_bytes BLOB NOT NULL, validation_class TEXT "
        "NOT NULL CHECK(validation_class IN "
        "('score_valid','unavailable','invalid_contract')), score_ticks INTEGER "
        "CHECK(score_ticks IS NULL OR score_ticks BETWEEN 0 AND 4), "
        "CHECK((validation_class='score_valid' AND score_ticks IS NOT NULL) OR "
        "(validation_class!='score_valid' AND score_ticks IS NULL)), "
        "UNIQUE(delivery_id,attempt_id)) STRICT;"
    ),
    (
        "CREATE TABLE observation_terminals (observation_id TEXT PRIMARY KEY REFERENCES "
        "planned_observations(observation_id), attempt_id TEXT NOT NULL UNIQUE REFERENCES "
        "observation_attempts(attempt_id), delivery_id TEXT, state TEXT NOT NULL CHECK(state "
        "IN ('valid','unavailable')), reason TEXT NOT NULL CHECK(reason IN "
        "('validated','invalid_response','format_unavailable','transport','identity','deadline"
        "','clock','uncertain','known_not_sent')), score_ticks INTEGER CHECK(score_ticks IS "
        "NULL OR score_ticks BETWEEN 0 AND 4), committed_ns INTEGER NOT NULL, proof_bytes "
        "BLOB NOT NULL CHECK(length(proof_bytes)<=8388608), CHECK((state='valid' AND "
        "reason='validated' AND score_ticks IS NOT NULL AND delivery_id IS NOT NULL) OR "
        "(state='unavailable' AND reason!='validated' AND score_ticks IS NULL)), FOREIGN "
        "KEY(delivery_id,attempt_id) REFERENCES "
        "observation_deliveries(delivery_id,attempt_id)) STRICT;"
    ),
    (
        "CREATE TABLE plan_stops (stop_id TEXT PRIMARY KEY CHECK(length(stop_id)=64), "
        "plan_digest TEXT NOT NULL REFERENCES plans(plan_digest), stop_kind TEXT NOT NULL "
        "CHECK(stop_kind IN ('plan','attempt')), attempt_id TEXT UNIQUE, reason TEXT NOT NULL "
        "CHECK(reason IN ('uncertain','clock','integrity')), evidence_bytes BLOB NOT NULL, "
        "evidence_sha TEXT NOT NULL CHECK(length(evidence_sha)=64), clock_bytes BLOB NOT "
        "NULL, CHECK((stop_kind='plan' AND attempt_id IS NULL AND reason IN "
        "('clock','integrity')) OR (stop_kind='attempt' AND attempt_id IS NOT NULL AND reason "
        "IN ('uncertain','clock','integrity'))), FOREIGN KEY(attempt_id,plan_digest) "
        "REFERENCES observation_attempts(attempt_id,plan_digest)) STRICT;"
    ),
    ("CREATE INDEX observation_plan_charges ON observation_charges(plan_digest);"),
    ("CREATE INDEX observation_attempt_deliveries ON observation_deliveries(attempt_id);"),
    (
        "CREATE TRIGGER observation_meta_no_update BEFORE UPDATE ON observation_meta BEGIN "
        "SELECT RAISE(ABORT,'immutable observation_meta'); END;"
    ),
    (
        "CREATE TRIGGER observation_meta_no_delete BEFORE DELETE ON observation_meta BEGIN "
        "SELECT RAISE(ABORT,'immutable observation_meta'); END;"
    ),
    (
        "CREATE TRIGGER plans_no_update BEFORE UPDATE ON plans BEGIN SELECT "
        "RAISE(ABORT,'immutable plans'); END;"
    ),
    (
        "CREATE TRIGGER plans_no_delete BEFORE DELETE ON plans BEGIN SELECT "
        "RAISE(ABORT,'immutable plans'); END;"
    ),
    (
        "CREATE TRIGGER observation_requests_no_update BEFORE UPDATE ON observation_requests "
        "BEGIN SELECT RAISE(ABORT,'immutable observation_requests'); END;"
    ),
    (
        "CREATE TRIGGER observation_requests_no_delete BEFORE DELETE ON observation_requests "
        "BEGIN SELECT RAISE(ABORT,'immutable observation_requests'); END;"
    ),
    (
        "CREATE TRIGGER planned_observations_no_update BEFORE UPDATE ON planned_observations "
        "BEGIN SELECT RAISE(ABORT,'immutable planned_observations'); END;"
    ),
    (
        "CREATE TRIGGER planned_observations_no_delete BEFORE DELETE ON planned_observations "
        "BEGIN SELECT RAISE(ABORT,'immutable planned_observations'); END;"
    ),
    (
        "CREATE TRIGGER observation_attempts_no_update BEFORE UPDATE ON observation_attempts "
        "BEGIN SELECT RAISE(ABORT,'immutable observation_attempts'); END;"
    ),
    (
        "CREATE TRIGGER observation_attempts_no_delete BEFORE DELETE ON observation_attempts "
        "BEGIN SELECT RAISE(ABORT,'immutable observation_attempts'); END;"
    ),
    (
        "CREATE TRIGGER observation_charges_no_update BEFORE UPDATE ON observation_charges "
        "BEGIN SELECT RAISE(ABORT,'immutable observation_charges'); END;"
    ),
    (
        "CREATE TRIGGER observation_charges_no_delete BEFORE DELETE ON observation_charges "
        "BEGIN SELECT RAISE(ABORT,'immutable observation_charges'); END;"
    ),
    (
        "CREATE TRIGGER observation_events_no_update BEFORE UPDATE ON observation_events "
        "BEGIN SELECT RAISE(ABORT,'immutable observation_events'); END;"
    ),
    (
        "CREATE TRIGGER observation_events_no_delete BEFORE DELETE ON observation_events "
        "BEGIN SELECT RAISE(ABORT,'immutable observation_events'); END;"
    ),
    (
        "CREATE TRIGGER observation_deliveries_no_update BEFORE UPDATE ON "
        "observation_deliveries BEGIN SELECT RAISE(ABORT,'immutable observation_deliveries'); "
        "END;"
    ),
    (
        "CREATE TRIGGER observation_deliveries_no_delete BEFORE DELETE ON "
        "observation_deliveries BEGIN SELECT RAISE(ABORT,'immutable observation_deliveries'); "
        "END;"
    ),
    (
        "CREATE TRIGGER observation_terminals_no_update BEFORE UPDATE ON "
        "observation_terminals BEGIN SELECT RAISE(ABORT,'immutable observation_terminals'); "
        "END;"
    ),
    (
        "CREATE TRIGGER observation_terminals_no_delete BEFORE DELETE ON "
        "observation_terminals BEGIN SELECT RAISE(ABORT,'immutable observation_terminals'); "
        "END;"
    ),
    (
        "CREATE TRIGGER plan_stops_no_update BEFORE UPDATE ON plan_stops BEGIN SELECT "
        "RAISE(ABORT,'immutable plan_stops'); END;"
    ),
    (
        "CREATE TRIGGER plan_stops_no_delete BEFORE DELETE ON plan_stops BEGIN SELECT "
        "RAISE(ABORT,'immutable plan_stops'); END;"
    ),
    (
        "CREATE TRIGGER observation_claims_no_delete BEFORE DELETE ON observation_claims "
        "BEGIN SELECT RAISE(ABORT,'observation claim cannot reset'); END;"
    ),
    (
        "CREATE TRIGGER observation_claims_transition BEFORE UPDATE ON observation_claims "
        "WHEN NEW.observation_id!=OLD.observation_id OR NEW.attempt_id!=OLD.attempt_id OR "
        "NEW.fence!=OLD.fence OR NEW.token!=OLD.token OR NEW.deadline_ns!=OLD.deadline_ns OR "
        "NEW.lease_ns!=OLD.lease_ns OR NOT ((OLD.state='active' AND NEW.state IN "
        "('uncertain','closed')) OR (OLD.state='uncertain' AND NEW.state='closed')) BEGIN "
        "SELECT RAISE(ABORT,'invalid observation claim transition'); END;"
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


class ObservationStore:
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
        self._last: ClockEvidence | None = None
        self._clock_healthy = True

    @classmethod
    def create(
        cls, path: Path, *, clock: Clock | None = None, operation_timeout_ns: int = 30_000_000_000
    ) -> "ObservationStore":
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
                    "INSERT INTO observation_meta VALUES(1,1,'judge-observations-v1')"
                )
            store._verify()
            return store
        except BaseException:
            store.close()
            raise

    @classmethod
    def _connect(
        cls, path: Path, read_only: bool, clock: Clock | None, timeout: int
    ) -> "ObservationStore":
        if sqlite3.sqlite_version_info < (3, 37):
            raise ObservationStorageError("SQLite STRICT tables require SQLite>=3.37")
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
            raise ObservationStorageError("Cannot open observation store") from exc
        except BaseException:
            if conn is not None:
                conn.close()
            raise

    @classmethod
    def open(
        cls, path: Path, *, clock: Clock | None = None, operation_timeout_ns: int = 30_000_000_000
    ) -> "ObservationStore":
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
    ) -> "ObservationStore":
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
                raise ObservationIntegrityError("Incompatible SQLite pragma: " + name)
        expected = {s.removesuffix(";") for s in DDL[3:]}
        actual = {
            r[0]
            for r in c.execute(
                "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
            )
        }
        meta = (
            c.execute("SELECT * FROM observation_meta").fetchone() if actual == expected else None
        )
        if actual != expected or meta is None or tuple(meta) != (1, 1, "judge-observations-v1"):
            raise ObservationIntegrityError("Unsupported or modified observation store schema")
        if c.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ObservationIntegrityError("Broken observation store foreign keys")

    def stamp(self) -> ClockEvidence:
        def sampled(function: Callable[[], int]) -> int | None:
            try:
                value = function()
            except Exception:
                return None
            return value if type(value) is int and -(2**63) <= value < 2**63 else None

        wall, mono = sampled(self.clock.time_ns), sampled(self.clock.monotonic_ns)
        last = self._last
        if wall is None or mono is None or wall <= 0 or mono < 0:
            self._clock_healthy = False
        if (
            last
            and wall is not None
            and mono is not None
            and last.wall_ns is not None
            and last.monotonic_ns is not None
        ):
            if (
                wall < last.wall_ns
                or mono < last.monotonic_ns
                or abs((wall - last.wall_ns) - (mono - last.monotonic_ns)) > 1_000_000_000
            ):
                self._clock_healthy = False
        stamp = ClockEvidence(
            wall_ns=wall,
            monotonic_ns=mono,
            healthy=self._clock_healthy,
            previous_wall_ns=None if last is None else last.wall_ns,
            previous_monotonic_ns=None if last is None else last.monotonic_ns,
        )
        self._last = stamp
        return stamp

    def deadline(self) -> int:
        return time.monotonic_ns() + self.operation_timeout_ns

    def execute(self, sql: str, values: tuple[object, ...] = ()) -> sqlite3.Cursor:
        return self.connection.execute(sql, values)

    @contextmanager
    def transaction(self, deadline: int | None = None) -> Iterator[None]:
        if self.read_only or self.connection.in_transaction:
            raise ObservationStorageError("Read-only or nested write transaction")
        until = self.deadline() if deadline is None else deadline
        remaining = until - time.monotonic_ns()
        if remaining <= 0:
            raise ObservationDeadlineError("Operation deadline expired")
        self.connection.execute(
            f"PRAGMA busy_timeout={max(1, min(remaining // 1_000_000, 2147483647))}"
        )
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            if time.monotonic_ns() >= until:
                raise ObservationDeadlineError("Operation deadline expired acquiring writer")
            yield
            if time.monotonic_ns() >= until:
                raise ObservationDeadlineError("Operation deadline expired before commit")
            self.connection.commit()
        except BaseException:
            if self.connection.in_transaction:
                self.connection.rollback()
            raise

    def close(self) -> None:
        self.connection.close()
