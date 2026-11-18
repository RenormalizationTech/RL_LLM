"""Fenced single-request mock cache. No slots, calibration or live inference."""

import base64
import json
import os
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

from cmt_rl.judge_cache_contracts import (
    CacheDeadlineError,
    CacheIntegrityError,
    CacheReady,
    CacheResult,
    CacheUnavailable,
    ImmutableAttemptEvidence,
    ParentBinding,
    ParentRegistration,
    RecoveryReport,
    RetryPolicy,
)
from cmt_rl.judge_contracts import (
    AttemptContext,
    FrozenJudgeSpec,
    JudgeContractError,
    OriginalSlotInput,
    OriginalSlotSnapshot,
    TransportOutcome,
    canonical_object,
    decode_json,
    freeze_json,
    sha256,
)
from cmt_rl.judge_request import (
    FormatNotReady,
    PreparedJudgeRequest,
    prepare_judge_request,
    validate_prepared_request,
)
from cmt_rl.judge_store import JudgeStore, Stamp
from cmt_rl.judge_transport import JudgeTransport, score_transport_outcome


@dataclass(frozen=True)
class _Packet:
    request: PreparedJudgeRequest
    prepared_json: bytes
    fingerprint: str
    fingerprint_bytes: bytes
    wire: bytes
    spec: bytes
    parent: ParentRegistration
    parent_json: bytes
    binding: bytes
    policy: bytes
    resolution_id: str
    resolution_binding: bytes


@dataclass
class _Permit:
    packet: _Packet
    context: AttemptContext
    context_bytes: bytes
    pid: int
    issued: Stamp
    operation_deadline: int
    consumed: bool = False


@dataclass(frozen=True)
class _Delivery:
    outcome_id: str
    record: bytes
    raw: bytes
    raw_sha: str
    scope: str
    total: int | None
    usage: bytes
    validation: str
    ticks: int | None
    failure: str | None
    received: Stamp
    validated: Stamp
    proof: bytes


def _proof_bytes(value: dict[str, object]) -> bytes:
    # Proof embeds the bounded G1 packet, not just the small transport response.
    result = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    if len(result) > 8 * 1024 * 1024:
        raise CacheIntegrityError("Proof byte bound exceeded")
    return result


def _read_proof(raw: bytes) -> dict[str, object]:
    if len(raw) > 8 * 1024 * 1024:
        raise CacheIntegrityError("Stored proof byte bound exceeded")
    decoded = decode_json(raw)
    if not isinstance(decoded, dict) or _proof_bytes(decoded) != raw:
        raise CacheIntegrityError("Noncanonical cache proof")
    return decoded


def _id(domain: bytes, *values: str) -> str:
    return sha256(domain + freeze_json(list(values)))


def _unavailable(reason: str, fp: str | None = None) -> CacheUnavailable:
    return CacheUnavailable.model_validate({"reason": reason, "request_fingerprint": fp})


class JudgeCache:
    """One connection per owner/thread. No in-memory success or retry budget authority."""

    def __init__(self, store: JudgeStore) -> None:
        self.store = store
        self._permits: dict[str, _Permit] = {}
        self._permit_lock = threading.Lock()

    def register_parent(
        self,
        binding: ParentBinding,
        policy: RetryPolicy,
        max_submissions: int,
    ) -> ParentRegistration:
        parent = ParentRegistration(binding=binding, policy=policy, max_submissions=max_submissions)
        data = (
            parent.parent_id,
            binding.lineage_id,
            binding.parent_checkpoint_sha256,
            binding.expected_next_step,
            binding.model_dump_json().encode(),
            policy.model_dump_json().encode(),
            max_submissions,
        )
        with self.store.transaction():
            row = self.store.execute(
                "SELECT * FROM parents WHERE parent_id=?", (parent.parent_id,)
            ).fetchone()
            if row is None:
                self.store.execute("INSERT INTO parents VALUES(?,?,?,?,?,?,?)", data)
            elif tuple(row) != data:
                raise CacheIntegrityError("Parent binding/policy/budget mismatch")
        return parent

    def _prepare(
        self,
        original: OriginalSlotInput,
        expected: OriginalSlotSnapshot,
        spec: FrozenJudgeSpec,
        parent: ParentRegistration,
    ) -> _Packet:
        parent = ParentRegistration.model_validate(parent)
        request = prepare_judge_request(original, expected, spec)
        identity = request.original_snapshot.identity
        if (
            identity.policy_snapshot_sha256 != parent.binding.policy_snapshot_sha256
            or identity.batch_sha256 != parent.binding.batch_snapshot_sha256
        ):
            raise CacheIntegrityError("Original policy/batch differs from registered parent")
        if len(request.model_dump_json().encode()) > 1024 * 1024:
            raise CacheIntegrityError("Prepared storage packet exceeds 1MiB")
        # Shared resolution has NO original completion, slot, sample or raw identity.
        binding = freeze_json({"parent_id": parent.parent_id, "request": request.fingerprint})
        return _Packet(
            request,
            request.model_dump_json().encode(),
            request.fingerprint,
            request.fingerprint_bytes,
            request.wire_bytes,
            request.spec.model_dump_json().encode(),
            parent,
            parent.model_dump_json().encode(),
            parent.binding.model_dump_json().encode(),
            parent.policy.model_dump_json().encode(),
            _id(b"judge-resolution-v1\0", parent.parent_id, request.fingerprint),
            binding,
        )

    def _check_parent(self, p: _Packet) -> None:
        row = self.store.execute(
            "SELECT * FROM parents WHERE parent_id=?", (p.parent.parent_id,)
        ).fetchone()
        b = p.parent.binding
        if row is None or tuple(row) != (
            p.parent.parent_id,
            b.lineage_id,
            b.parent_checkpoint_sha256,
            b.expected_next_step,
            p.binding,
            p.policy,
            p.parent.max_submissions,
        ):
            raise CacheIntegrityError("Missing or changed parent registration")

    def _check_packet(self, p: _Packet, *, register: bool = False) -> None:
        self._check_parent(p)
        values = (
            p.fingerprint,
            p.fingerprint_bytes,
            p.wire,
            p.spec,
            p.request.spec.response_codec_version,
        )
        row = self.store.execute(
            "SELECT * FROM requests WHERE fingerprint=?", (p.fingerprint,)
        ).fetchone()
        if row is None and register:
            self.store.execute("INSERT INTO requests VALUES(?,?,?,?,?)", values)
        elif row is None or tuple(row) != values:
            raise CacheIntegrityError("Canonical request bytes differ from stored fingerprint")
        resolution = (
            p.resolution_id,
            p.parent.parent_id,
            p.fingerprint,
            p.resolution_binding,
            p.policy,
            p.parent.policy.max_attempts,
            p.parent.policy.max_ambiguous_duplicates,
        )
        row = self.store.execute(
            "SELECT * FROM resolutions WHERE resolution_id=?", (p.resolution_id,)
        ).fetchone()
        if row is None and register:
            self.store.execute("INSERT INTO resolutions VALUES(?,?,?,?,?,?,?)", resolution)
        elif row is None or tuple(row) != resolution:
            raise CacheIntegrityError("Resolution binding/policy mismatch")

    def _event(self, attempt_id: str, key: str, kind: str, now: int, detail: bytes = b"{}") -> None:
        row = self.store.execute(
            "SELECT event_kind,detail_bytes FROM attempt_events WHERE attempt_id=? AND event_key=?",
            (attempt_id, key),
        ).fetchone()
        if row is not None:
            if tuple(row) != (kind, detail):
                raise CacheIntegrityError("Conflicting immutable attempt event")
            return
        self.store.execute(
            "INSERT INTO attempt_events(attempt_id,event_key,event_kind,time_ns,detail_bytes) "
            "VALUES(?,?,?,?,?)",
            (attempt_id, key, kind, now, detail),
        )

    def _prior(self, fp: str) -> list[sqlite3.Row]:
        return self.store.execute(
            "SELECT a.*,r.policy_bytes FROM attempts a JOIN resolutions r "
            "ON a.resolution_id=r.resolution_id WHERE a.request_fp=? ORDER BY a.fence",
            (fp,),
        ).fetchall()

    def _failure(self, attempt_id: str) -> str | None:
        events = self.store.execute(
            "SELECT event_kind,detail_bytes FROM attempt_events WHERE attempt_id=? "
            "AND event_kind IN ('known_not_sent','failed','accepted') ORDER BY event_id",
            (attempt_id,),
        ).fetchall()
        if not events:
            return None
        if any(row["event_kind"] == "accepted" for row in events):
            return "accepted"
        classes = [canonical_object(row["detail_bytes"]).get("failure") for row in events]
        if "known_not_sent" in classes:
            return "known_not_sent"
        if "completed_rejected" in classes:
            return "completed_rejected"
        return None

    def _reserve(self, p: _Packet, deadline: int) -> _Permit | CacheUnavailable | None:
        s = self.store
        with s.transaction(deadline):
            now = s.stamp()
            if not now.healthy:
                return _unavailable("clock", p.fingerprint)
            self._check_packet(p, register=True)
            if (
                s.execute(
                    "SELECT 1 FROM cache_successes WHERE request_fp=?", (p.fingerprint,)
                ).fetchone()
                is not None
            ):
                return None  # caller validates immutable success OUTSIDE this transaction
            claim = s.execute(
                "SELECT * FROM claims WHERE request_fp=?", (p.fingerprint,)
            ).fetchone()
            if claim and claim["state"] == "active" and now.wall < claim["lease_ns"]:
                return _unavailable("inflight", p.fingerprint)
            prior = self._prior(p.fingerprint)
            unknown: list[sqlite3.Row] = []
            for old in prior:
                failure = self._failure(old["attempt_id"])
                if failure is None:
                    unknown.append(old)
                    self._event(old["attempt_id"], "uncertainty", "uncertain", now.wall)
                elif failure != "accepted":
                    old_policy = RetryPolicy.from_json(old["policy_bytes"])
                    if (
                        failure not in old_policy.retryable_failures
                        or failure not in p.parent.policy.retryable_failures
                    ):
                        return _unavailable("transport", p.fingerprint)
            if claim and claim["state"] == "active":
                s.execute(
                    "UPDATE claims SET state='uncertain' WHERE request_fp=? AND fence=?",
                    (p.fingerprint, claim["fence"]),
                )
            root: str | None = None
            depth = 0
            if unknown:
                first = unknown[0]
                root = first["ambiguous_root_id"] or first["attempt_id"]
                root_row = next((row for row in prior if row["attempt_id"] == root), None)
                if root_row is None:
                    raise CacheIntegrityError("Missing ambiguity root")
                policies = [p.parent.policy, RetryPolicy.from_json(root_row["policy_bytes"])]
                policies.extend(RetryPolicy.from_json(row["policy_bytes"]) for row in unknown)
                depth = (
                    1
                    + s.execute(
                        "SELECT count(*) FROM attempts WHERE ambiguous_root_id=?", (root,)
                    ).fetchone()[0]
                )
                if any(
                    pol.ambiguity_mode != "bounded_duplicate"
                    or depth > pol.max_ambiguous_duplicates
                    for pol in policies
                ):
                    return _unavailable("uncertain", p.fingerprint)
            used = s.execute(
                "SELECT count(*) FROM charges WHERE resolution_id=?", (p.resolution_id,)
            ).fetchone()[0]
            parent_used = s.execute(
                "SELECT count(*) FROM charges WHERE parent_id=?", (p.parent.parent_id,)
            ).fetchone()[0]
            if used >= p.parent.policy.max_attempts or parent_used >= p.parent.max_submissions:
                return _unavailable("budget_exhausted", p.fingerprint)
            remaining = deadline - now.mono
            if remaining <= 0:
                return _unavailable("deadline", p.fingerprint)
            end = now.wall + min(p.parent.policy.attempt_timeout_ns, remaining)
            lease = end + p.parent.policy.cleanup_margin_ns
            if lease >= 2**63:
                raise CacheIntegrityError("Timestamp overflow")
            context = AttemptContext(
                attempt_id=uuid4().hex,
                request_fingerprint=p.fingerprint,
                logical_resolution_id=p.resolution_id,
                fence_epoch=1 if claim is None else claim["fence"] + 1,
                lease_token=uuid4().hex,
                attempt_number=used + 1,
                attempt_deadline_unix_ns=end,
                lease_expires_unix_ns=lease,
            )
            cb = context.model_dump_json().encode()
            s.execute(
                "INSERT INTO attempts VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    context.attempt_id,
                    p.resolution_id,
                    p.parent.parent_id,
                    p.fingerprint,
                    used + 1,
                    context.fence_epoch,
                    context.lease_token,
                    str(os.getpid()),
                    now.wall,
                    end,
                    lease,
                    cb,
                    root,
                    depth,
                ),
            )
            s.execute(
                "INSERT INTO charges VALUES(?,?,?,?,?)",
                (context.attempt_id, p.parent.parent_id, p.resolution_id, 1, int(root is not None)),
            )
            self._event(
                context.attempt_id,
                "intent",
                "intent",
                now.wall,
                freeze_json({"ambiguous_root": root, "depth": depth}),
            )
            head = (context.fence_epoch, context.lease_token, context.attempt_id, end, lease)
            if claim is None:
                s.execute(
                    "INSERT INTO claims VALUES(?,?,?,?,?,?,?)", (p.fingerprint, *head, "active")
                )
            else:
                s.execute(
                    "UPDATE claims SET fence=?,token=?,attempt_id=?,deadline_ns=?,"
                    "lease_ns=?,state='active' WHERE request_fp=? AND fence=?",
                    (*head, p.fingerprint, claim["fence"]),
                )
            permit = _Permit(p, context, cb, os.getpid(), now, deadline)
        self._permits[context.attempt_id] = permit
        return permit

    def _check_attempt(self, permit: _Permit) -> sqlite3.Row:
        self._check_packet(permit.packet)
        row = self.store.execute(
            "SELECT * FROM attempts WHERE attempt_id=?", (permit.context.attempt_id,)
        ).fetchone()
        if row is None or row["context_bytes"] != permit.context_bytes:
            raise CacheIntegrityError("Changed immutable attempt context")
        c = permit.context
        if (
            row["request_fp"],
            row["resolution_id"],
            row["fence"],
            row["token"],
            row["deadline_ns"],
            row["lease_ns"],
        ) != (
            permit.packet.fingerprint,
            c.logical_resolution_id,
            c.fence_epoch,
            c.lease_token,
            c.attempt_deadline_unix_ns,
            c.lease_expires_unix_ns,
        ):
            raise CacheIntegrityError("Attempt columns contradict context")
        charge = self.store.execute(
            "SELECT * FROM charges WHERE attempt_id=?", (c.attempt_id,)
        ).fetchone()
        if charge is None or tuple(charge) != (
            c.attempt_id,
            permit.packet.parent.parent_id,
            c.logical_resolution_id,
            1,
            int(row["ambiguous_root_id"] is not None),
        ):
            raise CacheIntegrityError("Attempt charge linkage mismatch")
        return cast(sqlite3.Row, row)

    def _owns(self, permit: _Permit, now: Stamp) -> bool:
        head = self.store.execute(
            "SELECT * FROM claims WHERE request_fp=?", (permit.packet.fingerprint,)
        ).fetchone()
        c = permit.context
        return bool(
            head
            and now.healthy
            and (
                head["state"],
                head["fence"],
                head["token"],
                head["attempt_id"],
                head["deadline_ns"],
                head["lease_ns"],
            )
            == (
                "active",
                c.fence_epoch,
                c.lease_token,
                c.attempt_id,
                c.attempt_deadline_unix_ns,
                c.lease_expires_unix_ns,
            )
            and now.wall < c.attempt_deadline_unix_ns
            and now.wall < c.lease_expires_unix_ns
        )

    def _dispatch(self, permit: _Permit) -> bool:
        # Only the live reservation winner can consume a permit once, not its replay/copy.
        with self._permit_lock:
            if (
                permit.pid != os.getpid()
                or permit.consumed
                or self._permits.get(permit.context.attempt_id) is not permit
            ):
                raise CacheIntegrityError("Not a live single-use submission permit")
            permit.consumed = True
            del self._permits[permit.context.attempt_id]
        validate_prepared_request(permit.packet.request)  # never under writer lock
        with self.store.transaction(permit.operation_deadline):
            self._check_attempt(permit)
            now = self.store.stamp()
            if not self._owns(permit, now):
                self._event(
                    permit.context.attempt_id,
                    "not-sent",
                    "known_not_sent",
                    now.wall,
                    freeze_json({"failure": "known_not_sent"}),
                )
                return False
            self._event(permit.context.attempt_id, "dispatch", "dispatch", now.wall)
        return True

    def _capture(self, permit: _Permit, returned: object, received: Stamp) -> _Delivery:
        # Capture first. Fresh original/format/scorer failure must not discard raw evidence.
        raw = b""
        total: int | None = None
        scope = "unknown"
        usage = b'{"input_tokens":null,"output_tokens":null}'
        record = b'{"envelope_status":"invalid_return_type"}'
        replay_admitted = False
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
                    replay_admitted = True
                else:
                    record = freeze_json(
                        {
                            "envelope_status": "oversize",
                            "serialized_bytes": len(encoded),
                            "serialized_sha256": sha256(encoded),
                            "prefix_base64": base64.b64encode(encoded[:131072]).decode("ascii"),
                            "prefix_bytes": min(len(encoded), 131072),
                        }
                    )
            except (ValueError, TypeError, UnicodeError):
                record = b'{"envelope_status":"serialization_failed"}'
        ticks: int | None = None
        valid = "invalid_contract"
        failure: str | None = None
        outcome: TransportOutcome | None = None
        try:
            outcome = TransportOutcome.model_validate(returned)
            raw = outcome.raw_response
            total = outcome.reported_total_bytes
            scope = "complete" if outcome.capture_complete else "prefix"
            usage = outcome.usage_json
            if outcome.attempt != permit.context:
                raise CacheIntegrityError("Foreign delivered attempt")
            if not replay_admitted:
                raise CacheIntegrityError("No complete bounded replay envelope")
            if TransportOutcome.from_json(record) != outcome:
                raise CacheIntegrityError("Replay envelope differs from captured outcome")
            valid = "unavailable"
            if (
                outcome.execution == "not_executed"
                and not raw
                and outcome.reason in ("connection", "unsupported")
            ):
                failure = "known_not_sent"
            elif (
                outcome.execution == "executed"
                and outcome.state == "response"
                and outcome.observed_model_digest == permit.packet.request.spec.model_digest
                and outcome.runtime_attestation_digest
                == permit.packet.request.spec.runtime_artifact_digest
                and outcome.capture_complete
                and outcome.finish_reason in ("stop", "completed")
            ):
                failure = "completed_rejected"
            score = score_transport_outcome(permit.packet.request, permit.context, outcome)
            ticks = score.score_ticks
            if ticks is not None:
                valid = "score_valid"
        except Exception:
            # A returned delivery is evidence even if local validation fails.
            # This is unavailable, never candidate-invalid or a numerical fallback.
            ticks = None
        validated = self.store.stamp()
        oid = uuid4().hex + uuid4().hex
        proof = _proof_bytes(
            {
                "version": "judge-cache-proof-v1",
                "prepared_json": permit.packet.prepared_json.decode(),
                "context_json": permit.context_bytes.decode(),
                "outcome_id": oid,
                "received_wall": received.wall,
                "received_mono": received.mono,
                "reserved_wall": permit.issued.wall,
                "reserved_mono": permit.issued.mono,
                "validated_wall": validated.wall,
                "validated_mono": validated.mono,
            }
        )
        return _Delivery(
            oid,
            record,
            raw,
            sha256(raw),
            scope,
            total,
            usage,
            valid,
            ticks,
            failure,
            received,
            validated,
            proof,
        )

    def _write_delivery(self, permit: _Permit, delivery: _Delivery) -> CacheResult:
        # G1 validation already performed in _capture, never invoked in this transaction.
        s, p, c, d = self.store, permit.packet, permit.context, delivery
        values = (
            d.outcome_id,
            c.attempt_id,
            p.fingerprint,
            d.received.wall,
            d.record,
            d.raw,
            d.raw_sha,
            d.scope,
            d.total,
            d.usage,
            d.validation,
            d.ticks,
        )
        result: CacheResult = _unavailable("invalid_response", p.fingerprint)
        # Evidence recording gets its own bounded storage deadline even if call time expired.
        with s.transaction():
            self._check_attempt(permit)
            old = s.execute("SELECT * FROM outcomes WHERE outcome_id=?", (d.outcome_id,)).fetchone()
            if old is None:
                s.execute("INSERT INTO outcomes VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", values)
            elif tuple(old) != values:
                raise CacheIntegrityError("Conflicting immutable outcome bytes")
            now = s.stamp()
            elapsed = d.received.mono - permit.issued.mono
            timely = (
                d.received.healthy
                and d.validated.healthy
                and permit.issued.wall <= d.received.wall <= d.validated.wall <= now.wall
                and 0 <= elapsed < c.attempt_deadline_unix_ns - permit.issued.wall
                and d.received.mono <= d.validated.mono <= now.mono
                and now.mono - permit.issued.mono < c.attempt_deadline_unix_ns - permit.issued.wall
                and d.received.wall < c.attempt_deadline_unix_ns
                and d.validated.wall < c.attempt_deadline_unix_ns
            )
            if d.failure is not None:
                self._event(
                    c.attempt_id,
                    "failure-" + d.outcome_id,
                    "failed",
                    now.wall,
                    freeze_json({"failure": d.failure}),
                )
            existing = s.execute(
                "SELECT * FROM cache_successes WHERE request_fp=?", (p.fingerprint,)
            ).fetchone()
            dispatch = s.execute(
                "SELECT 1 FROM attempt_events WHERE attempt_id=? AND event_kind='dispatch'",
                (c.attempt_id,),
            ).fetchone()
            if (
                d.ticks is not None
                and timely
                and self._owns(permit, now)
                and dispatch
                and existing is None
            ):
                s.execute(
                    "INSERT INTO cache_successes VALUES(?,?,?,?,?)",
                    (p.fingerprint, d.outcome_id, d.ticks, now.wall, d.proof),
                )
                self._event(
                    c.attempt_id,
                    "accepted",
                    "accepted",
                    now.wall,
                    freeze_json({"outcome_id": d.outcome_id}),
                )
                s.execute(
                    "UPDATE claims SET state='closed' WHERE request_fp=? AND fence=?",
                    (p.fingerprint, c.fence_epoch),
                )
                result = CacheReady(
                    request_fingerprint=p.fingerprint,
                    score_ticks=d.ticks,
                    attempt_id=c.attempt_id,
                    outcome_id=d.outcome_id,
                    proof_sha256=sha256(d.proof),
                    source="fresh",
                )
            elif not timely or not self._owns(permit, now):
                self._event(c.attempt_id, "late-" + d.outcome_id, "late", now.wall)
                result = _unavailable("deadline" if now.healthy else "clock", p.fingerprint)
            elif existing is not None:
                result = _unavailable("inflight", p.fingerprint)
            else:
                state = "closed" if d.failure is not None else "uncertain"
                s.execute(
                    "UPDATE claims SET state=? WHERE request_fp=? AND fence=?",
                    (state, p.fingerprint, c.fence_epoch),
                )
        return result

    def _commit_delivery(self, permit: _Permit, returned: object, received: Stamp) -> CacheResult:
        return self._write_delivery(permit, self._capture(permit, returned, received))

    def _read_success(self, request: PreparedJudgeRequest) -> CacheResult | None:
        s = self.store
        row = s.execute(
            "SELECT * FROM cache_successes WHERE request_fp=?", (request.fingerprint,)
        ).fetchone()
        if row is None:
            return None
        try:
            record = s.execute(
                "SELECT * FROM requests WHERE fingerprint=?", (request.fingerprint,)
            ).fetchone()
            if record is None or tuple(record) != (
                request.fingerprint,
                request.fingerprint_bytes,
                request.wire_bytes,
                request.spec.model_dump_json().encode(),
                request.spec.response_codec_version,
            ):
                raise ValueError("Request fingerprint collision/corruption")
            proof = _read_proof(row["proof_bytes"])
            if set(proof) != {
                "version",
                "prepared_json",
                "context_json",
                "outcome_id",
                "received_wall",
                "received_mono",
                "reserved_wall",
                "reserved_mono",
                "validated_wall",
                "validated_mono",
            }:
                raise ValueError("Proof fields")
            if (
                proof["version"] != "judge-cache-proof-v1"
                or proof["outcome_id"] != row["outcome_id"]
            ):
                raise ValueError("Proof binding")
            prepared = PreparedJudgeRequest.from_json(cast(str, proof["prepared_json"]))
            context = AttemptContext.from_json(cast(str, proof["context_json"]))
            outcome_row = s.execute(
                "SELECT * FROM outcomes WHERE outcome_id=?", (row["outcome_id"],)
            ).fetchone()
            attempt = s.execute(
                "SELECT * FROM attempts WHERE attempt_id=?", (context.attempt_id,)
            ).fetchone()
            if outcome_row is None or attempt is None:
                raise ValueError("Missing success evidence")
            if (
                prepared.fingerprint_bytes != request.fingerprint_bytes
                or prepared.wire_bytes != request.wire_bytes
                or prepared.spec != request.spec
                or attempt["context_bytes"] != context.model_dump_json().encode()
                or context.request_fingerprint != request.fingerprint
                or outcome_row["request_fp"] != request.fingerprint
                or outcome_row["attempt_id"] != context.attempt_id
                or outcome_row["validation_class"] != "score_valid"
            ):
                raise ValueError("Changed success identity")
            resolution = s.execute(
                "SELECT * FROM resolutions WHERE resolution_id=?", (context.logical_resolution_id,)
            ).fetchone()
            if resolution is None:
                raise ValueError("Missing winning resolution")
            parent_row = s.execute(
                "SELECT * FROM parents WHERE parent_id=?", (resolution["parent_id"],)
            ).fetchone()
            if parent_row is None:
                raise ValueError("Missing winning parent")
            binding = ParentBinding.from_json(parent_row["binding_bytes"])
            policy = RetryPolicy.from_json(parent_row["policy_bytes"])
            identity = prepared.original_snapshot.identity
            if (
                parent_row["parent_id"] != binding.parent_id
                or context.logical_resolution_id
                != _id(b"judge-resolution-v1\0", binding.parent_id, request.fingerprint)
                or resolution["binding_bytes"]
                != freeze_json({"parent_id": binding.parent_id, "request": request.fingerprint})
                or resolution["policy_bytes"] != parent_row["policy_bytes"]
                or resolution["max_submissions"] != policy.max_attempts
                or identity.policy_snapshot_sha256 != binding.policy_snapshot_sha256
                or identity.batch_sha256 != binding.batch_snapshot_sha256
                or (attempt["fence"], attempt["token"], attempt["ordinal"])
                != (context.fence_epoch, context.lease_token, context.attempt_number)
            ):
                raise ValueError("Winning policy/budget identity mismatch")
            charge = s.execute(
                "SELECT * FROM charges WHERE attempt_id=?", (context.attempt_id,)
            ).fetchone()
            if charge is None or tuple(charge) != (
                context.attempt_id,
                binding.parent_id,
                context.logical_resolution_id,
                1,
                int(attempt["ambiguous_root_id"] is not None),
            ):
                raise ValueError("Missing or mismatched winning charge")
            outcome = TransportOutcome.from_json(outcome_row["record_bytes"])
            score = score_transport_outcome(prepared, context, outcome)
            if (
                score.score_ticks is None
                or score.score_ticks != row["score_ticks"]
                or score.score_ticks != outcome_row["score_ticks"]
                or outcome.raw_response != outcome_row["raw_bytes"]
                or sha256(outcome.raw_response) != outcome_row["raw_sha"]
                or outcome.usage_json != outcome_row["usage_bytes"]
                or outcome_row["capture_scope"] != "complete"
                or outcome.reported_total_bytes != outcome_row["total_bytes"]
            ):
                raise ValueError("Score provenance mismatch")
            rw, rm, vw, vm, sw, sm = [
                proof[k]
                for k in (
                    "received_wall",
                    "received_mono",
                    "validated_wall",
                    "validated_mono",
                    "reserved_wall",
                    "reserved_mono",
                )
            ]
            if any(type(t) is not int for t in (rw, rm, vw, vm, sw, sm)):
                raise ValueError("Noninteger timing")
            rw, rm, vw, vm, sw, sm = (cast(int, t) for t in (rw, rm, vw, vm, sw, sm))
            if not (
                sw
                <= rw
                <= vw
                <= row["committed_ns"]
                < context.attempt_deadline_unix_ns
                < context.lease_expires_unix_ns
                and 0 <= rm - sm <= vm - sm < context.attempt_deadline_unix_ns - sw
                and outcome_row["received_ns"] == rw
                and attempt["reserved_ns"] == sw
                and attempt["deadline_ns"] == context.attempt_deadline_unix_ns
                and attempt["lease_ns"] == context.lease_expires_unix_ns
            ):
                raise ValueError("Invalid acceptance deadline proof")
            accepted = s.execute(
                "SELECT detail_bytes FROM attempt_events WHERE attempt_id=? "
                "AND event_kind='accepted'",
                (context.attempt_id,),
            ).fetchone()
            if accepted is None or canonical_object(accepted[0]) != {
                "outcome_id": row["outcome_id"]
            }:
                raise ValueError("Missing acceptance event")
            return CacheReady(
                request_fingerprint=request.fingerprint,
                score_ticks=score.score_ticks,
                attempt_id=context.attempt_id,
                outcome_id=row["outcome_id"],
                proof_sha256=sha256(row["proof_bytes"]),
                source="cache",
            )
        except FormatNotReady as exc:
            if exc.validation.status == "unavailable":
                return _unavailable("format_unavailable", request.fingerprint)
            raise CacheIntegrityError("Stored final contradicts fresh format proof") from exc
        except (ValueError, TypeError, KeyError, JudgeContractError) as exc:
            raise CacheIntegrityError("Invalid immutable cached success proof") from exc

    def lookup(
        self, original: OriginalSlotInput, expected: OriginalSlotSnapshot, spec: FrozenJudgeSpec
    ) -> CacheResult:
        try:
            request = prepare_judge_request(original, expected, spec)
        except FormatNotReady as exc:
            return _unavailable(
                "format_invalid"
                if exc.validation.status == "format_invalid"
                else "format_unavailable"
            )
        ready = self._read_success(request)
        if ready is not None:
            return ready
        head = self.store.execute(
            "SELECT state FROM claims WHERE request_fp=?", (request.fingerprint,)
        ).fetchone()
        return _unavailable("inflight" if head else "miss", request.fingerprint)

    @classmethod
    def lookup_path(
        cls,
        path: Path,
        original: OriginalSlotInput,
        expected: OriginalSlotSnapshot,
        spec: FrozenJudgeSpec,
    ) -> CacheResult:
        if not path.exists():
            # Still enforce independent original binding/format for all outcomes.
            try:
                request = prepare_judge_request(original, expected, spec)
            except FormatNotReady as exc:
                return _unavailable(
                    "format_invalid"
                    if exc.validation.status == "format_invalid"
                    else "format_unavailable"
                )
            return _unavailable("miss", request.fingerprint)
        store = JudgeStore.open_read_only(path)
        try:
            return cls(store).lookup(original, expected, spec)
        finally:
            store.close()

    def resolve(
        self,
        original: OriginalSlotInput,
        expected: OriginalSlotSnapshot,
        spec: FrozenJudgeSpec,
        parent: ParentRegistration,
        *,
        mode: Literal["cache_only", "execute"],
        transport: JudgeTransport | None = None,
    ) -> CacheResult:
        if mode == "cache_only":
            return self.lookup(original, expected, spec)
        if mode != "execute" or transport is None:
            raise CacheIntegrityError("Execute requires an explicit transport")
        deadline = self.store.deadline()
        try:
            p = self._prepare(original, expected, spec, parent)
        except FormatNotReady as exc:
            return _unavailable(
                "format_invalid"
                if exc.validation.status == "format_invalid"
                else "format_unavailable"
            )
        capabilities = transport.capabilities
        if capabilities.reliable_idempotency or capabilities.transport_kind != spec.transport_kind:
            raise CacheIntegrityError("Unsupported transport capability/identity")
        self._check_parent(p)
        ready = self._read_success(p.request)
        if ready is not None:
            return ready
        try:
            reserved = self._reserve(p, deadline)
            if reserved is None:
                ready = self._read_success(p.request)
                if ready is None:
                    raise CacheIntegrityError("Immutable success disappeared")
                return ready
            if isinstance(reserved, CacheUnavailable):
                return reserved
            if not self._dispatch(reserved):
                return _unavailable("deadline", p.fingerprint)
            now = self.store.stamp()
            if (
                not now.healthy
                or now.wall >= reserved.context.attempt_deadline_unix_ns
                or now.mono >= deadline
            ):
                with self.store.transaction():
                    self._event(
                        reserved.context.attempt_id,
                        "not-sent",
                        "known_not_sent",
                        now.wall,
                        freeze_json({"failure": "known_not_sent"}),
                    )
                return _unavailable("deadline", p.fingerprint)
            # No network adapter in G2. A future adapter must enforce the supplied deadline.
            try:
                returned: object = transport.send(p.request, reserved.context)
            except Exception:
                # Exceptions give no nonexecution guarantee. Durable intent stays charged.
                returned = TransportOutcome(
                    attempt=reserved.context,
                    state="unavailable",
                    reason="unknown_execution",
                    raw_response_sha256=sha256(b""),
                    execution="uncertain",
                )
            received = self.store.stamp()
            return self._commit_delivery(reserved, returned, received)
        except CacheDeadlineError:
            return _unavailable("deadline", p.fingerprint)
        except sqlite3.Error:
            return _unavailable("storage", p.fingerprint)

    def recover(self, parent: ParentRegistration) -> RecoveryReport:
        parent = ParentRegistration.model_validate(parent)
        ids: list[str] = []
        with self.store.transaction():
            row = self.store.execute(
                "SELECT binding_bytes,policy_bytes,max_submissions FROM parents WHERE parent_id=?",
                (parent.parent_id,),
            ).fetchone()
            if row is None or tuple(row) != (
                parent.binding.model_dump_json().encode(),
                parent.policy.model_dump_json().encode(),
                parent.max_submissions,
            ):
                raise CacheIntegrityError("Recovery parent mismatch")
            now = self.store.stamp()
            rows = self.store.execute(
                "SELECT * FROM attempts WHERE parent_id=?", (parent.parent_id,)
            ).fetchall()
            for attempt in rows:
                if self._failure(attempt["attempt_id"]) is None and now.wall >= attempt["lease_ns"]:
                    ids.append(attempt["attempt_id"])
                    self._event(attempt["attempt_id"], "uncertainty", "uncertain", now.wall)
                    self.store.execute(
                        "UPDATE claims SET state='uncertain' WHERE attempt_id=? AND state='active'",
                        (attempt["attempt_id"],),
                    )
        return RecoveryReport(parent_id=parent.parent_id, uncertain_attempt_ids=tuple(ids))

    def read_attempt(self, attempt_id: str) -> ImmutableAttemptEvidence:
        row = self.store.execute(
            "SELECT * FROM attempts WHERE attempt_id=?", (attempt_id,)
        ).fetchone()
        if row is None:
            raise CacheIntegrityError("Unknown attempt")

        def encoded(record: sqlite3.Row) -> bytes:
            return _proof_bytes(
                {k: {"hex": v.hex()} if type(v) is bytes else v for k, v in dict(record).items()}
            )

        return ImmutableAttemptEvidence(
            attempt_json=encoded(row),
            events_json=tuple(
                encoded(r)
                for r in self.store.execute(
                    "SELECT * FROM attempt_events WHERE attempt_id=? ORDER BY event_id",
                    (attempt_id,),
                )
            ),
            outcomes_json=tuple(
                encoded(r)
                for r in self.store.execute(
                    "SELECT * FROM outcomes WHERE attempt_id=? ORDER BY outcome_id", (attempt_id,)
                )
            ),
        )
