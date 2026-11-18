"""One fresh submission per planned observation; no training-cache integration."""

import base64
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

from cmt_rl.judge_binding import bind_original
from cmt_rl.judge_contracts import (
    AttemptContext,
    JudgeContractError,
    OriginalSlotInput,
    OriginalSlotSnapshot,
    TransportOutcome,
    freeze_json,
    sha256,
)
from cmt_rl.judge_observation_contracts import (
    CacheOnlyOperation,
    ClockEvidence,
    ImmutableObservationEvidence,
    ObservationDeadlineError,
    ObservationInput,
    ObservationIntegrityError,
    ObservationKey,
    ObservationPending,
    ObservationPlan,
    ObservationResult,
    ObservationStorageError,
    PlanCounts,
    PlanRegistration,
    Reason,
    RecordedObservation,
    RecoveryReport,
    StopEvidence,
    evidence_bytes,
    evidence_object,
)
from cmt_rl.judge_observation_store import Clock, ObservationStore
from cmt_rl.judge_request import (
    FormatNotReady,
    PreparedJudgeRequest,
    prepare_judge_request,
    validate_prepared_request,
)
from cmt_rl.judge_transport import JudgeTransport, TransportCapabilities, score_transport_outcome


@dataclass(frozen=True)
class _Packet:
    plan: PlanRegistration
    plan_values: tuple[object, ...]
    observation_values: tuple[object, ...]
    request_values: tuple[object, ...]
    request: PreparedJudgeRequest

    @property
    def observation_id(self) -> str:
        return cast(str, self.observation_values[0])


@dataclass
class _Permit:
    packet: _Packet
    context: AttemptContext
    context_bytes: bytes
    issued: ClockEvidence
    operation_deadline: int
    pid: int
    consumed: bool = False


@dataclass(frozen=True)
class _Delivery:
    delivery_id: str
    record: bytes
    raw: bytes
    scope: str
    total: int | None
    usage: bytes
    validation: str
    ticks: int | None
    reason: Reason
    execution_known: bool
    received: ClockEvidence
    validated: ClockEvidence
    proof: bytes


def _pending(reason: str) -> ObservationPending:
    return ObservationPending.model_validate({"reason": reason})


def _plan_values(plan: PlanRegistration) -> tuple[object, ...]:
    d = plan.definition
    return (
        plan.plan_digest,
        d.plan_key,
        d.model_dump_json().encode(),
        d.policy.model_dump_json().encode(),
        len(d.schedule),
        d.max_submissions,
    )


def _observation_id(plan: PlanRegistration, order: int) -> str:
    item = plan.definition.schedule[order]
    return sha256(
        b"judge-observation-v1\0"
        + freeze_json(
            [
                plan.plan_digest,
                item.case_id,
                item.replicate_index,
                item.request_fingerprint,
                item.order,
            ]
        )
    )


def _packet(plan: PlanRegistration, order: int, request: PreparedJudgeRequest) -> _Packet:
    item = plan.definition.schedule[order]
    if item.request_fingerprint != request.fingerprint:
        raise ObservationIntegrityError("Scheduled fingerprint differs from original request")
    prepared = request.model_dump_json().encode()
    if len(prepared) > 1048576:
        raise ObservationIntegrityError("Prepared storage packet exceeds1MiB")
    return _Packet(
        plan,
        _plan_values(plan),
        (
            _observation_id(plan, order),
            plan.plan_digest,
            item.case_id,
            item.replicate_index,
            request.fingerprint,
            order,
            prepared,
            request.original_snapshot.model_dump_json().encode(),
        ),
        (
            request.fingerprint,
            request.fingerprint_bytes,
            request.wire_bytes,
            request.spec.model_dump_json().encode(),
            request.spec.response_codec_version,
        ),
        request,
    )


def _event_time(now: ClockEvidence) -> int:
    # Zero explicitly means unavailable UTC; event detail always includes ClockEvidence.
    return 0 if now.wall_ns is None else now.wall_ns


class Observations:
    def __init__(self, store: ObservationStore | None, *, global_cache_only: bool = False) -> None:
        if type(global_cache_only) is not bool:
            raise ValueError("Cache-only override must be strict bool")
        if store is None and not global_cache_only:
            raise ValueError("Writable observation service needs explicit store")
        self.store = store
        self._global_cache_only = global_cache_only
        self._permits: dict[str, _Permit] = {}
        self._permit_lock = threading.Lock()

    @property
    def global_cache_only(self) -> bool:
        return self._global_cache_only

    @classmethod
    def open(
        cls,
        path: Path,
        *,
        global_cache_only: bool = False,
        clock: Clock | None = None,
        operation_timeout_ns: int = 30_000_000_000,
    ) -> "Observations":
        if type(global_cache_only) is not bool:
            raise ValueError("Cache-only override must be strict bool")
        if global_cache_only and not path.exists():
            return cls(None, global_cache_only=True)
        factory = ObservationStore.open_read_only if global_cache_only else ObservationStore.open
        return cls(
            factory(path, clock=clock, operation_timeout_ns=operation_timeout_ns),
            global_cache_only=global_cache_only,
        )

    def _store(self, *, write: bool = False) -> ObservationStore:
        if write and (self.global_cache_only or self.store is None or self.store.read_only):
            raise CacheOnlyOperation("Cache-only forbids observation mutation")
        if self.store is None:
            raise ObservationStorageError("No observation database")
        return self.store

    def close(self) -> None:
        if self.store is not None:
            self.store.close()

    def _locate_plan(self, plan: PlanRegistration) -> sqlite3.Row:
        row = (
            self._store()
            .execute("SELECT * FROM plans WHERE plan_digest=?", (plan.plan_digest,))
            .fetchone()
        )
        if row is None or row["plan_key"] != plan.definition.plan_key:
            raise JudgeContractError("No uniquely identified expected plan")
        return cast(sqlite3.Row, row)

    def _check_plan(self, plan: PlanRegistration) -> None:
        if tuple(self._locate_plan(plan)) != _plan_values(plan):
            raise ObservationIntegrityError("Stored plan/policy differs from expected pin")

    def _check_packet(self, p: _Packet) -> None:
        row = (
            self._store()
            .execute("SELECT * FROM plans WHERE plan_digest=?", (p.plan_values[0],))
            .fetchone()
        )
        if row is None or tuple(row) != p.plan_values:
            raise ObservationIntegrityError("Stored plan/policy differs from immutable packet")
        s = self._store()
        for sql, values in [
            ("SELECT * FROM planned_observations WHERE observation_id=?", p.observation_values),
            ("SELECT * FROM observation_requests WHERE fingerprint=?", p.request_values),
        ]:
            row = s.execute(sql, (values[0],)).fetchone()
            if row is None or tuple(row) != values:
                raise ObservationIntegrityError("Stored observation/request binding mismatch")

    def _stop(self, evidence: StopEvidence) -> str:
        """Inside caller transaction; no synthetic attempts or charges."""
        s = self._store(write=True)
        evidence = StopEvidence.model_validate(evidence)
        if (
            s.execute("SELECT 1 FROM plans WHERE plan_digest=?", (evidence.plan_digest,)).fetchone()
            is None
        ):
            raise ObservationIntegrityError("Stop needs existing plan")
        if evidence.attempt_id is not None:
            row = s.execute(
                "SELECT plan_digest FROM observation_attempts WHERE attempt_id=?",
                (evidence.attempt_id,),
            ).fetchone()
            if row is None or row[0] != evidence.plan_digest:
                raise ObservationIntegrityError("Stop requires exact same-plan attempt")
            previous = s.execute(
                "SELECT * FROM plan_stops WHERE attempt_id=?", (evidence.attempt_id,)
            ).fetchone()
            if previous is not None:
                if (
                    previous["stop_id"] == evidence.stop_id
                    and previous["evidence_bytes"] != evidence.model_dump_json().encode()
                ):
                    raise ObservationIntegrityError("Conflicting stop evidence")
                return cast(str, previous["stop_id"])
        blob = evidence.model_dump_json().encode()
        values = (
            evidence.stop_id,
            evidence.plan_digest,
            evidence.stop_kind,
            evidence.attempt_id,
            evidence.reason,
            blob,
            sha256(blob),
            evidence.clock.model_dump_json().encode(),
        )
        old = s.execute("SELECT * FROM plan_stops WHERE stop_id=?", (evidence.stop_id,)).fetchone()
        if old is None:
            s.execute("INSERT INTO plan_stops VALUES(?,?,?,?,?,?,?,?)", values)
        elif tuple(old) != values:
            raise ObservationIntegrityError("Conflicting immutable stop")
        return evidence.stop_id

    def _new_stop(
        self,
        plan: PlanRegistration,
        now: ClockEvidence,
        reason: str,
        code: str,
        attempt_id: str | None = None,
    ) -> str:
        evidence = StopEvidence.model_validate(
            {
                "plan_digest": plan.plan_digest,
                "stop_kind": "plan" if attempt_id is None else "attempt",
                "attempt_id": attempt_id,
                "reason": reason,
                "diagnostic_code": code,
                "occurrence_id": uuid4().hex,
                "clock": now,
            }
        )
        return self._stop(evidence)

    def _stops(self, pin: str) -> tuple[str, ...]:
        rows = (
            self._store()
            .execute("SELECT * FROM plan_stops WHERE plan_digest=? ORDER BY stop_id", (pin,))
            .fetchall()
        )
        ids = []
        for row in rows:
            ev = StopEvidence.from_json(row["evidence_bytes"])
            if ev.plan_digest != pin or tuple(row) != (
                ev.stop_id,
                pin,
                ev.stop_kind,
                ev.attempt_id,
                ev.reason,
                ev.model_dump_json().encode(),
                sha256(row["evidence_bytes"]),
                ev.clock.model_dump_json().encode(),
            ):
                raise ObservationIntegrityError("Stored stop evidence/binding mismatch")
            if ev.attempt_id is not None:
                attempt = (
                    self._store()
                    .execute(
                        "SELECT plan_digest FROM observation_attempts WHERE attempt_id=?",
                        (ev.attempt_id,),
                    )
                    .fetchone()
                )
                if attempt is None or attempt[0] != pin:
                    raise ObservationIntegrityError("Foreign stop attempt")
            ids.append(ev.stop_id)
        return tuple(ids)

    def register_plan(
        self, definition: ObservationPlan, inputs: tuple[ObservationInput, ...]
    ) -> PlanRegistration:
        s = self._store(write=True)
        plan = PlanRegistration(definition=definition)
        if type(inputs) is not tuple or len(inputs) != len(plan.definition.schedule):
            raise ObservationIntegrityError("Full ordered input tuple required")
        s.stamp()  # establish clock baseline before preparation; no attempts exist
        packets = []
        for i, value in enumerate(inputs):
            value = ObservationInput.model_validate(value)
            request = prepare_judge_request(value.original, value.expected, value.spec)
            packets.append(_packet(plan, i, request))
        with s.transaction():
            row = s.execute(
                "SELECT * FROM plans WHERE plan_key=?", (definition.plan_key,)
            ).fetchone()
            if row is None:
                s.execute("INSERT INTO plans VALUES(?,?,?,?,?,?)", _plan_values(plan))
            elif tuple(row) != _plan_values(plan):
                raise ObservationIntegrityError("Plan key cannot be rebound")
            for packet in packets:
                for query, insert, values in [
                    (
                        "SELECT * FROM observation_requests WHERE fingerprint=?",
                        "INSERT INTO observation_requests VALUES(?,?,?,?,?)",
                        packet.request_values,
                    ),
                    (
                        "SELECT * FROM planned_observations WHERE observation_id=?",
                        "INSERT INTO planned_observations VALUES(?,?,?,?,?,?,?,?)",
                        packet.observation_values,
                    ),
                ]:
                    old = s.execute(query, (values[0],)).fetchone()
                    if old is None:
                        s.execute(insert, values)
                    elif tuple(old) != values:
                        raise ObservationIntegrityError("Immutable enrollment bytes changed")
            if not s.stamp().healthy:
                self._new_stop(plan, s.stamp(), "clock", "clock_discontinuity")
        return plan

    def _load(
        self,
        plan: PlanRegistration,
        observation_id: str,
        original: OriginalSlotInput,
        expected: OriginalSlotSnapshot,
    ) -> _Packet | None:
        bind_original(original, expected)
        ObservationKey(plan_digest=plan.plan_digest, observation_id=observation_id)
        self._check_plan(plan)
        row = (
            self._store()
            .execute("SELECT * FROM planned_observations WHERE observation_id=?", (observation_id,))
            .fetchone()
        )
        if row is None:
            return None
        if row["plan_digest"] != plan.plan_digest:
            raise JudgeContractError("Foreign observation plan")
        try:
            request = PreparedJudgeRequest.from_json(row["prepared_bytes"])
            if (
                row["original_binding_bytes"]
                != request.original_snapshot.model_dump_json().encode()
            ):
                raise ObservationIntegrityError("Stored original binding differs from packet")
            order = row["schedule_order"]
            if type(order) is not int or not 0 <= order < len(plan.definition.schedule):
                raise ValueError("Schedule order")
            packet = _packet(plan, order, request)
            self._check_packet(packet)
            if packet.observation_id != observation_id:
                raise ValueError("Observation identity")
        except (ValueError, IndexError) as exc:
            raise ObservationIntegrityError("Corrupt observation enrollment") from exc
        if request.original_snapshot != expected:
            raise JudgeContractError("Caller original differs from scheduled immutable input")
        return packet

    def _event(
        self,
        attempt_id: str,
        key: str,
        kind: str,
        now: ClockEvidence,
        detail: dict[str, object] | None = None,
    ) -> None:
        data = evidence_bytes({"clock": now.model_dump(mode="json"), "detail": detail or {}})
        s = self._store(write=True)
        old = s.execute(
            "SELECT kind,detail_bytes FROM observation_events WHERE attempt_id=? AND event_key=?",
            (attempt_id, key),
        ).fetchone()
        if old is not None:
            # Historical event clock is immutable; repeated operation may only reuse same semantics.
            if old[0] != kind or evidence_object(old[1])["detail"] != (detail or {}):
                raise ObservationIntegrityError("Conflicting immutable observation event")
            return
        s.execute(
            (
                "INSERT INTO observation_events(attempt_id,event_key,kind,time_ns,detail_bytes) "
                "VALUES(?,?,?,?,?)"
            ),
            (attempt_id, key, kind, _event_time(now), data),
        )

    def _attempt(self, p: _Packet) -> sqlite3.Row | None:
        return cast(
            sqlite3.Row | None,
            self._store()
            .execute(
                "SELECT * FROM observation_attempts WHERE observation_id=?", (p.observation_id,)
            )
            .fetchone(),
        )

    def _context(self, p: _Packet, row: sqlite3.Row) -> AttemptContext:
        c = AttemptContext.from_json(row["context_bytes"])
        if (
            c.mode != "calibration"
            or c.observation_id != p.observation_id
            or c.attempt_number != 1
            or c.fence_epoch != 1
            or c.idempotency_key is not None
            or c.request_fingerprint != p.request.fingerprint
            or c.logical_resolution_id
            != sha256(b"observation-resolution-v1\0" + p.observation_id.encode())
            or tuple(row)
            != (
                c.attempt_id,
                p.observation_id,
                p.plan.plan_digest,
                c.request_fingerprint,
                c.fence_epoch,
                c.lease_token,
                row["reserved_ns"],
                c.attempt_deadline_unix_ns,
                c.lease_expires_unix_ns,
                row["context_bytes"],
            )
        ):
            raise ObservationIntegrityError("Attempt correlation mismatch")
        charge = (
            self._store()
            .execute("SELECT * FROM observation_charges WHERE attempt_id=?", (c.attempt_id,))
            .fetchone()
        )
        if charge is None or tuple(charge) != (
            c.attempt_id,
            p.observation_id,
            p.plan.plan_digest,
            1,
        ):
            raise ObservationIntegrityError("Missing/foreign attempt charge")
        return c

    def _terminal(
        self,
        p: _Packet,
        c: AttemptContext,
        state: str,
        reason: Reason,
        now: ClockEvidence,
        *,
        delivery: _Delivery | None = None,
        score: int | None = None,
        source: str,
    ) -> None:
        s = self._store(write=True)
        proof = evidence_bytes(
            {
                "version": "observation-terminal-proof-v1",
                "plan_digest": p.plan.plan_digest,
                "observation_id": p.observation_id,
                "context_json": c.model_dump_json(),
                "state": state,
                "reason": reason,
                "score_ticks": score,
                "delivery_id": None if delivery is None else delivery.delivery_id,
                "delivery_proof": None if delivery is None else delivery.proof.decode(),
                "clock_json": now.model_dump_json(),
                "source": source,
            }
        )
        values = (
            p.observation_id,
            c.attempt_id,
            None if delivery is None else delivery.delivery_id,
            state,
            reason,
            score,
            _event_time(now),
            proof,
        )
        old = s.execute(
            "SELECT * FROM observation_terminals WHERE observation_id=?", (p.observation_id,)
        ).fetchone()
        if old is not None:
            if tuple(old) != values:
                raise ObservationIntegrityError("Terminal cannot be replaced")
            return
        s.execute("INSERT INTO observation_terminals VALUES(?,?,?,?,?,?,?,?)", values)
        self._event(c.attempt_id, "terminal", "terminal", now, {"proof_sha256": sha256(proof)})
        s.execute(
            (
                "UPDATE observation_claims SET state='closed' WHERE observation_id=? AND "
                "attempt_id=? AND state IN ('active','uncertain')"
            ),
            (p.observation_id, c.attempt_id),
        )

    def _recover_one(self, p: _Packet, row: sqlite3.Row, now: ClockEvidence) -> None:
        c = self._context(p, row)
        self._event(c.attempt_id, "uncertain", "uncertain", now)
        self._new_stop(p.plan, now, "uncertain", "uncertain_intent", c.attempt_id)
        self._terminal(p, c, "unavailable", "uncertain", now, source="unknown_recovery")

    def _reserve(self, p: _Packet, deadline: int) -> _Permit | ObservationPending | None:
        s = self._store(write=True)
        with s.transaction(deadline):
            self._locate_plan(p.plan)
            try:
                self._check_packet(p)
            except ObservationIntegrityError:
                self._new_stop(p.plan, s.stamp(), "integrity", "request_binding")
                return _pending("plan_stopped")
            if (
                s.execute(
                    "SELECT 1 FROM observation_terminals WHERE observation_id=?",
                    (p.observation_id,),
                ).fetchone()
                is not None
            ):
                return None
            if self._stops(p.plan.plan_digest):
                return _pending("plan_stopped")
            now = s.stamp()
            old = self._attempt(p)
            if not now.healthy:
                self._new_stop(
                    p.plan,
                    now,
                    "clock",
                    "clock_discontinuity",
                    None if old is None else old["attempt_id"],
                )
                return _pending("plan_stopped")
            assert now.wall_ns is not None and now.monotonic_ns is not None
            if old is not None:
                if now.wall_ns >= old["lease_ns"]:
                    self._recover_one(p, old, now)
                    return None
                return _pending("inflight")
            next_row = s.execute(
                (
                    "SELECT o.observation_id FROM planned_observations o LEFT JOIN "
                    "observation_terminals t USING(observation_id) WHERE o.plan_digest=? AND "
                    "t.observation_id IS NULL ORDER BY o.schedule_order LIMIT 1"
                ),
                (p.plan.plan_digest,),
            ).fetchone()
            if next_row is None or next_row[0] != p.observation_id:
                return _pending("order_blocked")
            used = s.execute(
                "SELECT count(*) FROM observation_charges WHERE plan_digest=?",
                (p.plan.plan_digest,),
            ).fetchone()[0]
            if used >= p.plan.definition.max_submissions:
                return _pending("budget_exhausted")
            remaining = deadline - time.monotonic_ns()
            if remaining <= 0:
                return _pending("deadline")
            end = now.wall_ns + min(p.plan.definition.policy.attempt_timeout_ns, remaining)
            lease = end + p.plan.definition.policy.cleanup_margin_ns
            if lease >= 2**63:
                self._new_stop(p.plan, now, "integrity", "request_binding")
                return _pending("plan_stopped")
            c = AttemptContext(
                attempt_id=uuid4().hex,
                request_fingerprint=p.request.fingerprint,
                logical_resolution_id=sha256(
                    b"observation-resolution-v1\0" + p.observation_id.encode()
                ),
                mode="calibration",
                observation_id=p.observation_id,
                fence_epoch=1,
                lease_token=uuid4().hex,
                attempt_number=1,
                attempt_deadline_unix_ns=end,
                lease_expires_unix_ns=lease,
            )
            cb = c.model_dump_json().encode()
            s.execute(
                "INSERT INTO observation_attempts VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    c.attempt_id,
                    p.observation_id,
                    p.plan.plan_digest,
                    p.request.fingerprint,
                    1,
                    c.lease_token,
                    now.wall_ns,
                    end,
                    lease,
                    cb,
                ),
            )
            s.execute(
                "INSERT INTO observation_charges VALUES(?,?,?,?)",
                (c.attempt_id, p.observation_id, p.plan.plan_digest, 1),
            )
            s.execute(
                "INSERT INTO observation_claims VALUES(?,?,?,?,?,?,?)",
                (p.observation_id, c.attempt_id, 1, c.lease_token, end, lease, "active"),
            )
            self._event(c.attempt_id, "intent", "intent", now)
            permit = _Permit(p, c, cb, now, deadline, os.getpid())
        self._permits[c.attempt_id] = permit
        return permit

    def _owns(self, p: _Packet, c: AttemptContext, now: ClockEvidence) -> bool:
        head = (
            self._store()
            .execute("SELECT * FROM observation_claims WHERE observation_id=?", (p.observation_id,))
            .fetchone()
        )
        return bool(
            head
            and now.healthy
            and now.wall_ns is not None
            and tuple(head)
            == (
                p.observation_id,
                c.attempt_id,
                1,
                c.lease_token,
                c.attempt_deadline_unix_ns,
                c.lease_expires_unix_ns,
                "active",
            )
            and now.wall_ns < c.attempt_deadline_unix_ns
            and now.wall_ns < c.lease_expires_unix_ns
        )

    def _local_not_sent(self, permit: _Permit, reason: Reason = "known_not_sent") -> None:
        p, c = permit.packet, permit.context
        s = self._store(write=True)
        with s.transaction():
            self._check_packet(p)
            row = self._attempt(p)
            if row is None or self._context(p, row) != c:
                raise ObservationIntegrityError("Foreign permit")
            if (
                s.execute(
                    "SELECT 1 FROM observation_terminals WHERE observation_id=?",
                    (p.observation_id,),
                ).fetchone()
                is not None
            ):
                return
            now = s.stamp()
            self._event(c.attempt_id, "not-sent", "known_not_sent", now)
            if not now.healthy:
                self._new_stop(p.plan, now, "clock", "clock_delivery", c.attempt_id)
                reason = "clock"
            self._terminal(p, c, "unavailable", reason, now, source="local_not_sent")

    def _dispatch(self, permit: _Permit) -> bool:
        with self._permit_lock:
            if (
                permit.pid != os.getpid()
                or permit.consumed
                or self._permits.get(permit.context.attempt_id) is not permit
            ):
                raise ObservationIntegrityError("Not a live single-use observation permit")
            permit.consumed = True
            del self._permits[permit.context.attempt_id]
        validate_prepared_request(permit.packet.request)
        p, c = permit.packet, permit.context
        s = self._store(write=True)
        allowed = False
        with s.transaction(permit.operation_deadline):
            self._check_packet(p)
            row = self._attempt(p)
            if row is None or self._context(p, row) != c:
                raise ObservationIntegrityError("Attempt changed")
            now = s.stamp()
            if (
                self._owns(p, c, now)
                and not self._stops(p.plan.plan_digest)
                and s.execute(
                    "SELECT 1 FROM observation_terminals WHERE observation_id=?",
                    (p.observation_id,),
                ).fetchone()
                is None
            ):
                self._event(c.attempt_id, "dispatch", "dispatch", now)
                allowed = True
        if not allowed:
            self._local_not_sent(permit)
        return allowed

    def _capture(self, permit: _Permit, returned: object, received: ClockEvidence) -> _Delivery:
        raw = b""
        total: int | None = None
        scope = "unknown"
        usage = b'{"input_tokens":null,"output_tokens":null}'
        record = b'{"envelope_status":"invalid_return_type"}'
        admitted = False
        if type(returned) is bytes:
            raw = returned[:65536]
            total = len(returned)
            scope = "complete" if len(raw) == total else "prefix"
        if isinstance(returned, TransportOutcome):
            if type(returned.raw_response) is bytes:
                raw = returned.raw_response[:65536]
                total = len(returned.raw_response) if len(returned.raw_response) > 65536 else None
                scope = "prefix" if total is not None else "unknown"
            try:
                encoded = returned.model_dump_json().encode()
                if len(encoded) <= 262144:
                    record = encoded
                    admitted = True
                else:
                    record = freeze_json(
                        {
                            "envelope_status": "oversize",
                            "serialized_bytes": len(encoded),
                            "serialized_sha256": sha256(encoded),
                            "prefix_bytes": 131072,
                            "prefix_base64": base64.b64encode(encoded[:131072]).decode(),
                        }
                    )
            except (ValueError, TypeError, UnicodeError):
                record = b'{"envelope_status":"serialization_failed"}'
        ticks: int | None = None
        known = False
        validation = "invalid_contract"
        reason: Reason = "invalid_response"
        try:
            outcome = TransportOutcome.model_validate(returned)
            raw = outcome.raw_response
            total = outcome.reported_total_bytes
            scope = "complete" if outcome.capture_complete else "prefix"
            usage = outcome.usage_json
            if outcome.attempt != permit.context:
                raise ObservationIntegrityError("Foreign delivered context")
            identity = (
                outcome.observed_model_digest == permit.packet.request.spec.model_digest
                and outcome.runtime_attestation_digest
                == permit.packet.request.spec.runtime_artifact_digest
            )
            # Reviewed output-cap termination proves completion, not score admissibility.
            # The frozen G1 scorer rejects length, and G3 independently prevents salvage.
            known = (
                outcome.execution == "not_executed"
                and not raw
                and outcome.reason in ("connection", "unsupported")
            ) or (
                outcome.execution == "executed"
                and outcome.state == "response"
                and identity
                and outcome.capture_complete
                and outcome.finish_reason in ("stop", "completed", "length")
            )
            if not admitted or TransportOutcome.from_json(record) != outcome:
                raise ObservationIntegrityError("Incomplete/nonmatching bounded replay envelope")
            validation = "unavailable"
            score = score_transport_outcome(permit.packet.request, permit.context, outcome)
            ticks = None if outcome.finish_reason == "length" else score.score_ticks
            if ticks is not None:
                validation = "score_valid"
                reason = "validated"
            elif not identity:
                reason = "identity"
            elif outcome.execution == "not_executed" and known:
                reason = "known_not_sent"
            elif not known:
                reason = "transport"
        except FormatNotReady:
            reason = "format_unavailable"
        except Exception:
            # Every delivery remains evidence; no broad exception-to-zero conversion.
            ticks = None
        validated = self._store().stamp()
        did = uuid4().hex + uuid4().hex
        proof = evidence_bytes(
            {
                "version": "observation-delivery-proof-v1",
                "prepared_sha256": sha256(cast(bytes, permit.packet.observation_values[6])),
                "context_sha256": sha256(permit.context_bytes),
                "delivery_id": did,
                "record_sha256": sha256(record),
                "raw_sha256": sha256(raw),
                "usage_sha256": sha256(usage),
                "execution_known": known,
                "issued_clock": permit.issued.model_dump(mode="json"),
                "received_clock": received.model_dump(mode="json"),
                "validated_clock": validated.model_dump(mode="json"),
            }
        )
        return _Delivery(
            did,
            record,
            raw,
            scope,
            total,
            usage,
            validation,
            ticks,
            reason,
            known,
            received,
            validated,
            proof,
        )

    def _write_delivery(self, permit: _Permit, d: _Delivery) -> bool:
        s = self._store(write=True)
        p, c = permit.packet, permit.context
        with s.transaction():
            self._check_packet(p)
            row = self._attempt(p)
            if row is None or self._context(p, row) != c:
                raise ObservationIntegrityError("Delivered attempt changed")
            values = (
                d.delivery_id,
                c.attempt_id,
                _event_time(d.received),
                d.record,
                d.raw,
                sha256(d.raw),
                d.scope,
                d.total,
                d.usage,
                d.validation,
                d.ticks,
            )
            old = s.execute(
                "SELECT * FROM observation_deliveries WHERE delivery_id=?", (d.delivery_id,)
            ).fetchone()
            if old is None:
                s.execute(
                    "INSERT INTO observation_deliveries VALUES(?,?,?,?,?,?,?,?,?,?,?)", values
                )
            elif tuple(old) != values:
                raise ObservationIntegrityError("Conflicting immutable delivery")
            now = s.stamp()
            self._event(c.attempt_id, "delivered-" + d.delivery_id, "delivered", now)
            existing = s.execute(
                "SELECT * FROM observation_terminals WHERE observation_id=?", (p.observation_id,)
            ).fetchone()
            if existing is not None:
                self._event(c.attempt_id, "late-" + d.delivery_id, "late", now)
                return False
            clocks = [permit.issued, d.received, d.validated, now]
            healthy = all(
                t.healthy and t.wall_ns is not None and t.monotonic_ns is not None for t in clocks
            )
            timely = False
            if healthy:
                sw, rw, vw, cw = [cast(int, t.wall_ns) for t in clocks]
                sm, rm, vm, cm = [cast(int, t.monotonic_ns) for t in clocks]
                timely = (
                    sw <= rw <= vw <= cw < c.attempt_deadline_unix_ns < c.lease_expires_unix_ns
                    and 0 <= rm - sm <= vm - sm <= cm - sm < c.attempt_deadline_unix_ns - sw
                )
            dispatched = (
                s.execute(
                    "SELECT 1 FROM observation_events WHERE attempt_id=? AND kind='dispatch'",
                    (c.attempt_id,),
                ).fetchone()
                is not None
            )
            valid = (
                d.ticks is not None
                and d.execution_known
                and timely
                and self._owns(p, c, now)
                and dispatched
                and not self._stops(p.plan.plan_digest)
            )
            reason = d.reason if timely else ("deadline" if healthy else "clock")
            if not valid and reason == "validated":
                reason = "deadline"
            if not healthy:
                self._new_stop(p.plan, now, "clock", "clock_delivery", c.attempt_id)
            elif not d.execution_known:
                self._new_stop(p.plan, now, "uncertain", "uncertain_delivery", c.attempt_id)
            self._terminal(
                p,
                c,
                "valid" if valid else "unavailable",
                "validated" if valid else reason,
                now,
                delivery=d,
                score=d.ticks if valid else None,
                source="delivery",
            )
        return True

    def _commit_delivery(
        self, permit: _Permit, returned: object, received: ClockEvidence
    ) -> ObservationResult:
        d = self._capture(permit, returned, received)
        created = self._write_delivery(permit, d)
        result = self._read_terminal(permit.packet)
        if result is None:
            raise ObservationIntegrityError("Committed terminal missing")
        if created and isinstance(result, RecordedObservation):
            return result.model_copy(update={"provenance": "new_terminal"})
        return result

    def _read_terminal(self, p: _Packet) -> ObservationResult | None:
        s = self._store()
        self._check_packet(p)
        row = s.execute(
            "SELECT * FROM observation_terminals WHERE observation_id=?", (p.observation_id,)
        ).fetchone()
        if row is None:
            return None
        try:
            attempt = self._attempt(p)
            if attempt is None:
                raise ValueError("Missing terminal attempt")
            c = self._context(p, attempt)
            proof = evidence_object(row["proof_bytes"])
            expected_keys = {
                "version",
                "plan_digest",
                "observation_id",
                "context_json",
                "state",
                "reason",
                "score_ticks",
                "delivery_id",
                "delivery_proof",
                "clock_json",
                "source",
            }
            if (
                set(proof) != expected_keys
                or proof["version"] != "observation-terminal-proof-v1"
                or proof["plan_digest"] != p.plan.plan_digest
                or proof["observation_id"] != p.observation_id
                or proof["context_json"] != c.model_dump_json()
                or row["attempt_id"] != c.attempt_id
                or (proof["state"], proof["reason"], proof["score_ticks"], proof["delivery_id"])
                != (row["state"], row["reason"], row["score_ticks"], row["delivery_id"])
            ):
                raise ValueError("Terminal proof binding")
            clock = ClockEvidence.from_json(cast(str, proof["clock_json"]))
            if row["committed_ns"] != _event_time(clock):
                raise ValueError("Terminal timestamp")
            self._stops(p.plan.plan_digest)
            delivery = None
            base = None
            if row["delivery_id"] is not None:
                delivery = s.execute(
                    "SELECT * FROM observation_deliveries WHERE delivery_id=?",
                    (row["delivery_id"],),
                ).fetchone()
                if delivery is None or delivery["attempt_id"] != c.attempt_id:
                    raise ValueError("Delivery FK")
                base = evidence_object(cast(str, proof["delivery_proof"]).encode())
                if (
                    base.get("version") != "observation-delivery-proof-v1"
                    or base.get("prepared_sha256") != sha256(cast(bytes, p.observation_values[6]))
                    or base.get("context_sha256") != sha256(attempt["context_bytes"])
                    or base.get("delivery_id") != row["delivery_id"]
                    or base.get("record_sha256") != sha256(delivery["record_bytes"])
                    or base.get("raw_sha256") != sha256(delivery["raw_bytes"])
                    or delivery["raw_sha"] != sha256(delivery["raw_bytes"])
                    or base.get("usage_sha256") != sha256(delivery["usage_bytes"])
                ):
                    raise ValueError("Delivered bytes/hash/proof mismatch")
            elif proof["delivery_proof"] is not None:
                raise ValueError("Unexpected delivery proof")
            if row["state"] == "valid":
                if delivery is None or base is None:
                    raise ValueError("No valid replay")
                outcome = TransportOutcome.from_json(delivery["record_bytes"])
                score = score_transport_outcome(p.request, c, outcome)
                if (
                    score.score_ticks is None
                    or score.score_ticks != row["score_ticks"]
                    or delivery["score_ticks"] != score.score_ticks
                    or delivery["validation_class"] != "score_valid"
                    or outcome.raw_response != delivery["raw_bytes"]
                    or outcome.usage_json != delivery["usage_bytes"]
                    or outcome.reported_total_bytes != delivery["total_bytes"]
                    or delivery["capture_scope"] != "complete"
                ):
                    raise ValueError("Replay score mismatch")
                clocks = [
                    ClockEvidence.model_validate(base[k])
                    for k in ("issued_clock", "received_clock", "validated_clock")
                ] + [clock]
                if not all(
                    t.healthy and t.wall_ns is not None and t.monotonic_ns is not None
                    for t in clocks
                ):
                    raise ValueError("Invalid valid-terminal clocks")
                sw, rw, vw, cw = [cast(int, t.wall_ns) for t in clocks]
                sm, rm, vm, cm = [cast(int, t.monotonic_ns) for t in clocks]
                if not (
                    sw == attempt["reserved_ns"]
                    and sw <= rw <= vw <= cw < c.attempt_deadline_unix_ns < c.lease_expires_unix_ns
                    and 0 <= rm - sm <= vm - sm <= cm - sm < c.attempt_deadline_unix_ns - sw
                    and delivery["received_ns"] == rw
                ):
                    raise ValueError("Terminal outside attempt deadline")
            if row["reason"] in ("uncertain", "clock"):
                stop = s.execute(
                    "SELECT 1 FROM plan_stops WHERE plan_digest=? AND attempt_id=?",
                    (p.plan.plan_digest, c.attempt_id),
                ).fetchone()
                if stop is None:
                    raise ValueError("Unavailable recovery/clock missing same-attempt stop")
            event = s.execute(
                "SELECT detail_bytes FROM observation_events WHERE attempt_id=? AND kind=?",
                (c.attempt_id, "terminal"),
            ).fetchone()
            if event is None or evidence_object(event[0])["detail"] != {
                "proof_sha256": sha256(row["proof_bytes"])
            }:
                raise ValueError("Missing terminal event")
            return RecordedObservation(
                plan_digest=p.plan.plan_digest,
                observation_id=p.observation_id,
                state=row["state"],
                reason=row["reason"],
                score_ticks=row["score_ticks"],
                attempt_id=c.attempt_id,
                delivery_id=row["delivery_id"],
                proof_sha256=sha256(row["proof_bytes"]),
                provenance="historical",
            )
        except FormatNotReady as exc:
            if exc.validation.status == "unavailable":
                return _pending("local_format_unavailable")
            raise ObservationIntegrityError(
                "Stored valid terminal contradicts fresh format"
            ) from exc
        except (ValueError, TypeError, KeyError, JudgeContractError) as exc:
            raise ObservationIntegrityError("Invalid immutable observation terminal proof") from exc

    def lookup(
        self,
        plan_pin: str,
        observation_id: str,
        original: OriginalSlotInput,
        expected: OriginalSlotSnapshot,
    ) -> ObservationResult:
        bind_original(original, expected)
        ObservationKey(plan_digest=plan_pin, observation_id=observation_id)
        if self.store is None:
            return _pending("missing")
        row = self.store.execute(
            "SELECT definition_bytes FROM plans WHERE plan_digest=?", (plan_pin,)
        ).fetchone()
        if row is None:
            return _pending("missing")
        plan = PlanRegistration(definition=ObservationPlan.from_json(row[0]))
        if plan.plan_digest != plan_pin:
            raise ObservationIntegrityError("Wrong plan content pin")
        packet = self._load(plan, observation_id, original, expected)
        if packet is None:
            return _pending("missing")
        terminal = self._read_terminal(packet)
        if terminal is not None:
            return terminal
        if self._stops(plan_pin):
            return _pending("plan_stopped")
        return _pending("inflight" if self._attempt(packet) is not None else "missing")

    @classmethod
    def lookup_path(
        cls,
        path: Path,
        plan_pin: str,
        observation_id: str,
        original: OriginalSlotInput,
        expected: OriginalSlotSnapshot,
    ) -> ObservationResult:
        service = cls.open(path, global_cache_only=True)
        try:
            return service.lookup(plan_pin, observation_id, original, expected)
        finally:
            service.close()

    def resolve(
        self,
        plan: PlanRegistration,
        observation_id: str,
        original: OriginalSlotInput,
        expected: OriginalSlotSnapshot,
        *,
        mode: Literal["execute", "cache_only"],
        transport: JudgeTransport | None = None,
    ) -> ObservationResult:
        plan = PlanRegistration.model_validate(plan)
        bind_original(original, expected)
        if self.global_cache_only or mode == "cache_only":
            return self.lookup(plan.plan_digest, observation_id, original, expected)
        if mode != "execute" or transport is None:
            raise JudgeContractError("Explicit transport required")
        s = self._store(write=True)
        deadline = s.deadline()
        try:
            p = self._load(plan, observation_id, original, expected)
        except ObservationIntegrityError:
            with s.transaction():
                self._locate_plan(plan)
                if not self._stops(plan.plan_digest):
                    self._new_stop(plan, s.stamp(), "integrity", "request_binding")
            return _pending("plan_stopped")
        if p is None:
            return _pending("missing")
        terminal = self._read_terminal(p)
        if terminal is not None:
            return terminal
        if self._stops(plan.plan_digest):
            return _pending("plan_stopped")
        capabilities = TransportCapabilities.model_validate(transport.capabilities)
        if (
            capabilities.transport_kind != p.request.spec.transport_kind
            or capabilities.reliable_idempotency
        ):
            raise JudgeContractError("Unverified transport capability/identity")
        try:
            validate_prepared_request(p.request)
        except FormatNotReady as exc:
            if exc.validation.status == "unavailable":
                return _pending("local_format_unavailable")
            with s.transaction():
                if not self._stops(plan.plan_digest):
                    self._new_stop(plan, s.stamp(), "integrity", "request_binding")
            return _pending("plan_stopped")
        try:
            permit = self._reserve(p, deadline)
            if isinstance(permit, ObservationPending):
                return permit
            if permit is None:
                result = self._read_terminal(p)
                if result is None:
                    raise ObservationIntegrityError("Terminal disappeared")
                return result
            try:
                allowed = self._dispatch(permit)
            except FormatNotReady:
                self._local_not_sent(permit, "format_unavailable")
                allowed = False
            now = s.stamp()
            if (
                not allowed
                or not self._owns(p, permit.context, now)
                or time.monotonic_ns() >= deadline
            ):
                self._local_not_sent(permit)
                result = self._read_terminal(p)
                return _pending("deadline") if result is None else result
            try:
                returned: object = transport.send(p.request, permit.context)
            except Exception:
                returned = TransportOutcome(
                    attempt=permit.context,
                    state="unavailable",
                    reason="unknown_execution",
                    raw_response_sha256=sha256(b""),
                    execution="uncertain",
                )
            return self._commit_delivery(permit, returned, s.stamp())
        except ObservationDeadlineError:
            return _pending("deadline")
        except sqlite3.Error:
            return _pending("storage")

    def recover(self, plan: PlanRegistration) -> RecoveryReport:
        s = self._store(write=True)
        plan = PlanRegistration.model_validate(plan)
        self._check_plan(plan)
        # Materialize/revalidate immutable packets OUTSIDE writer; no original substitutions.
        rows = s.execute(
            (
                "SELECT prepared_bytes,schedule_order FROM planned_observations WHERE "
                "plan_digest=? ORDER BY schedule_order"
            ),
            (plan.plan_digest,),
        ).fetchall()
        packets = [
            _packet(
                plan, row["schedule_order"], PreparedJudgeRequest.from_json(row["prepared_bytes"])
            )
            for row in rows
        ]
        recovered = []
        with s.transaction():
            self._check_plan(plan)
            now = s.stamp()
            if not now.healthy:
                bound = []
                for packet in packets:
                    active = self._attempt(packet)
                    terminal = s.execute(
                        "SELECT 1 FROM observation_terminals WHERE observation_id=?",
                        (packet.observation_id,),
                    ).fetchone()
                    if active is not None and terminal is None:
                        self._context(packet, active)
                        bound.append(active["attempt_id"])
                if bound:
                    for attempt_id in bound:
                        self._new_stop(plan, now, "clock", "clock_discontinuity", attempt_id)
                elif not self._stops(plan.plan_digest):
                    self._new_stop(plan, now, "clock", "clock_discontinuity")
            for p in packets:
                self._check_packet(p)
                row = self._attempt(p)
                if (
                    row is None
                    or s.execute(
                        "SELECT 1 FROM observation_terminals WHERE observation_id=?",
                        (p.observation_id,),
                    ).fetchone()
                ):
                    continue
                if now.wall_ns is not None and now.wall_ns >= row["lease_ns"]:
                    self._recover_one(p, row, now)
                    recovered.append(p.observation_id)
            stops = self._stops(plan.plan_digest)
        return RecoveryReport(
            plan_digest=plan.plan_digest, recovered_observation_ids=tuple(recovered), stop_ids=stops
        )

    def read_observation(self, plan_pin: str, observation_id: str) -> ImmutableObservationEvidence:
        ObservationKey(plan_digest=plan_pin, observation_id=observation_id)
        s = self._store()
        row = s.execute(
            "SELECT * FROM planned_observations WHERE observation_id=? AND plan_digest=?",
            (observation_id, plan_pin),
        ).fetchone()
        if row is None:
            raise JudgeContractError("Missing observation")

        def encode(record: sqlite3.Row) -> bytes:
            return evidence_bytes(
                {k: {"hex": v.hex()} if type(v) is bytes else v for k, v in dict(record).items()}
            )

        attempt = s.execute(
            "SELECT * FROM observation_attempts WHERE observation_id=?", (observation_id,)
        ).fetchone()
        terminal = s.execute(
            "SELECT * FROM observation_terminals WHERE observation_id=?", (observation_id,)
        ).fetchone()
        return ImmutableObservationEvidence(
            observation_json=encode(row),
            attempt_json=None if attempt is None else encode(attempt),
            terminal_json=None if terminal is None else encode(terminal),
            deliveries_json=tuple(
                encode(r)
                for r in s.execute(
                    (
                        "SELECT d.* FROM observation_deliveries d JOIN observation_attempts a "
                        "USING(attempt_id) WHERE a.observation_id=? ORDER BY delivery_id"
                    ),
                    (observation_id,),
                )
            ),
            events_json=tuple(
                encode(r)
                for r in s.execute(
                    (
                        "SELECT e.* FROM observation_events e JOIN observation_attempts a "
                        "USING(attempt_id) WHERE a.observation_id=? ORDER BY event_id"
                    ),
                    (observation_id,),
                )
            ),
            stops_json=tuple(
                encode(r)
                for r in s.execute(
                    "SELECT * FROM plan_stops WHERE plan_digest=? ORDER BY stop_id", (plan_pin,)
                )
            ),
        )

    def status(self, plan_pin: str) -> PlanCounts:
        s = self._store()
        row = s.execute(
            "SELECT schedule_count FROM plans WHERE plan_digest=?", (plan_pin,)
        ).fetchone()
        if row is None:
            raise JudgeContractError("Missing plan")
        charged = s.execute(
            "SELECT count(*) FROM observation_charges WHERE plan_digest=?", (plan_pin,)
        ).fetchone()[0]
        terminals = s.execute(
            (
                "SELECT t.state,count(*) n FROM observation_terminals t JOIN planned_observations "
                "o USING(observation_id) WHERE o.plan_digest=? GROUP BY t.state"
            ),
            (plan_pin,),
        ).fetchall()
        counts = {r["state"]: r["n"] for r in terminals}
        valid = counts.get("valid", 0)
        unavailable = counts.get("unavailable", 0)
        return PlanCounts(
            planned=row[0],
            charged=charged,
            terminal_valid=valid,
            terminal_unavailable=unavailable,
            pending=row[0] - valid - unavailable,
            stopped=bool(self._stops(plan_pin)),
        )
