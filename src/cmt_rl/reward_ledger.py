"""Full-original reward barrier: separate ledger and idempotent G2 associations."""

import hashlib
import sqlite3
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from cmt_rl import judge_backend
from cmt_rl.judge_cache import JudgeCache
from cmt_rl.judge_cache_contracts import CacheIntegrityError, CacheStorageError, ParentRegistration
from cmt_rl.judge_contracts import sha256
from cmt_rl.judge_store import JudgeStore
from cmt_rl.judge_transport import JudgeTransport
from cmt_rl.reward_ledger_contracts import (
    MAX_BYTES,
    CacheLocation,
    CacheOnlyOperation,
    CompleteRewardVector,
    ParentLineage,
    PendingRewards,
    ReadyAssociation,
    RewardDeadlineError,
    RewardIntegrityError,
    RewardStorageError,
    SlotDiagnostic,
    SnapshotExpectation,
    SnapshotRegistration,
    UpdateDiagnostics,
    UpdateSnapshot,
    VectorContent,
    canonical,
    model_bytes,
)
from cmt_rl.reward_ledger_store import RewardLedgerStore
from cmt_verifier.format_contracts import FormatValidation


@dataclass(frozen=True)
class _Packet:
    snapshot: UpdateSnapshot
    update_values: tuple[object, ...]
    slot_values: tuple[tuple[object, ...], ...]
    expectation: SnapshotExpectation


def _packet(s: UpdateSnapshot) -> _Packet:
    s = UpdateSnapshot.model_validate(s)
    body = model_bytes(s, s.limits.max_snapshot_bytes)
    h = s.header
    update = (
        h.update_id,
        s.snapshot_sha256,
        h.parent.lineage_id,
        h.parent.parent_checkpoint_sha256,
        h.parent.expected_next_step,
        h.policy_snapshot_sha256,
        s.batch_sha256,
        body,
        model_bytes(h),
        model_bytes(s.limits),
        model_bytes(h.reward_policy),
        len(s.slots),
        h.group_size,
        h.group_count,
    )
    slots = []
    for n, slot in enumerate(s.slots):
        i = slot.original.identity
        c = slot.conditioning
        slots.append(
            (
                h.update_id,
                n,
                i.slot_id,
                i.group_id,
                i.sample_id,
                i.request_id,
                i.problem_id,
                c.public_task_key,
                c.prompt_bytes,
                c.answer_contract_bytes,
                slot.original_sha,
                sha256(slot.original.completion.raw),
                len(slot.original.completion.raw),
                int(slot.original.completion.truncated),
                slot.expected.model_dump_json().encode(),
                slot.slot_binding_sha,
            )
        )
    return _Packet(s, update, tuple(slots), SnapshotExpectation.from_snapshot(s))


def _association_values(p: _Packet, index: int, a: ReadyAssociation) -> tuple[object, ...]:
    s = p.snapshot.slots[index]
    validation = FormatValidation.model_validate_json(a.format_validation_bytes)
    receipt = model_bytes(validation.receipt)
    body = model_bytes(a)
    return (
        p.expectation.update_id,
        s.original.identity.slot_id,
        index,
        s.original_sha,
        a.source,
        a.score_ticks,
        receipt,
        sha256(receipt),
        a.current_request_fp,
        None if a.judge_success is None else model_bytes(a.judge_success),
        body,
        sha256(b"reward-association-v1\0" + body),
    )


class RewardLedger:
    def __init__(
        self,
        store: RewardLedgerStore | None,
        cache_config: CacheLocation,
        *,
        global_cache_only: bool = False,
    ) -> None:
        if type(global_cache_only) is not bool:
            raise ValueError("Cache-only must be strict bool")
        if store is None and not global_cache_only:
            raise ValueError("Writable ledger requires store")
        self.store = store
        self.cache_config = CacheLocation.model_validate(cache_config)
        self._global_cache_only = global_cache_only

    @property
    def global_cache_only(self) -> bool:
        return self._global_cache_only

    @classmethod
    def create(
        cls, ledger_path: Path, cache_config: CacheLocation, *, global_cache_only: bool = False
    ) -> "RewardLedger":
        if type(global_cache_only) is not bool:
            raise ValueError("Cache-only must be strict bool")
        if global_cache_only:
            raise CacheOnlyOperation("Read-only cannot create a ledger")
        return cls(RewardLedgerStore.create(ledger_path), cache_config)

    @classmethod
    def open(
        cls, ledger_path: Path, cache_config: CacheLocation, *, global_cache_only: bool = False
    ) -> "RewardLedger":
        if type(global_cache_only) is not bool:
            raise ValueError("Cache-only must be strict bool")
        if global_cache_only and not ledger_path.exists():
            return cls(None, cache_config, global_cache_only=True)
        factory = RewardLedgerStore.open_read_only if global_cache_only else RewardLedgerStore.open
        return cls(factory(ledger_path), cache_config, global_cache_only=global_cache_only)

    def _store(self, *, write: bool = False) -> RewardLedgerStore:
        if write and (self.global_cache_only or self.store is None or self.store.read_only):
            raise CacheOnlyOperation("Read-only forbids ledger mutation")
        if self.store is None:
            raise RewardStorageError("Missing ledger")
        return self.store

    def close(self) -> None:
        if self.store is not None:
            self.store.close()

    def _namespace(self, p: _Packet) -> None:
        if p.snapshot.header.reward_policy.cache_namespace != self.cache_config.namespace:
            raise RewardIntegrityError("Logical cache namespace mismatch")

    def register_snapshot(
        self, snapshot: UpdateSnapshot, *, artifact_paths: Mapping[str, Path] | None = None
    ) -> SnapshotRegistration:
        store = self._store(write=True)
        p = _packet(snapshot)
        self._namespace(p)
        refs = p.snapshot.header.artifact_refs
        paths = {} if artifact_paths is None else dict(artifact_paths)
        if set(paths) != {r.role for r in refs}:
            raise RewardIntegrityError("Exact supplied artifact roles required")
        # Byte checks only, no tensor/RNG/model interpretation or callbacks.
        for ref in refs:
            digest = hashlib.sha256()
            size = 0
            with paths[ref.role].open("rb") as handle:
                while chunk := handle.read(min(1048576, ref.byte_count - size + 1)):
                    size += len(chunk)
                    if size > ref.byte_count:
                        raise RewardIntegrityError("Artifact byte bound")
                    digest.update(chunk)
            if size != ref.byte_count or digest.hexdigest() != ref.sha256:
                raise RewardIntegrityError("Artifact hash mismatch")
        with store.transaction():
            row = store.execute(
                "SELECT * FROM updates WHERE update_id=?", (p.expectation.update_id,)
            ).fetchone()
            if row is None:
                store.execute(
                    "INSERT INTO updates VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)", p.update_values
                )
                for values in p.slot_values:
                    store.execute(
                        "INSERT INTO snapshot_slots VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", values
                    )
            else:
                self._check_packet(p)
            self._check_packet(p)
        return SnapshotRegistration(expectation=p.expectation)

    def _check_packet(self, p: _Packet) -> None:
        store = self._store()
        row = store.execute(
            "SELECT * FROM updates WHERE update_id=?", (p.expectation.update_id,)
        ).fetchone()
        if row is None or tuple(row) != p.update_values:
            raise RewardIntegrityError("Immutable original update changed")
        rows = store.execute(
            "SELECT * FROM snapshot_slots WHERE update_id=? ORDER BY position",
            (p.expectation.update_id,),
        ).fetchall()
        if tuple(tuple(r) for r in rows) != p.slot_values:
            raise RewardIntegrityError("Original slot count/order/bytes changed")

    def _load(self, e: SnapshotExpectation) -> _Packet | None:
        e = SnapshotExpectation.model_validate(e)
        if self.store is None:
            return None
        row = self.store.execute(
            "SELECT length(snapshot_bytes) n FROM updates WHERE update_id=?", (e.update_id,)
        ).fetchone()
        if row is None:
            return None
        if not 0 < row["n"] <= MAX_BYTES:
            raise RewardIntegrityError("Stored snapshot byte bound")
        row = self.store.execute(
            "SELECT snapshot_bytes,limits_bytes FROM updates WHERE update_id=?", (e.update_id,)
        ).fetchone()
        from cmt_rl.reward_ledger_contracts import UpdateLimits

        limits = UpdateLimits.from_json(row["limits_bytes"])
        if len(row["snapshot_bytes"]) > limits.max_snapshot_bytes:
            raise RewardIntegrityError("Pinned snapshot limit")
        try:
            snapshot = UpdateSnapshot.from_json(row["snapshot_bytes"])
            p = _packet(snapshot)
            if p.expectation != e:
                raise RewardIntegrityError(
                    "Caller policy/batch/snapshot/lineage expectation mismatch"
                )
            self._namespace(p)
            self._check_packet(p)
            return p
        except (ValueError, TypeError) as exc:
            raise RewardIntegrityError("Invalid immutable original snapshot/expectation") from exc

    def load_original(self, expectation: SnapshotExpectation) -> UpdateSnapshot:
        p = self._load(expectation)
        if p is None:
            raise RewardIntegrityError("Missing original snapshot")
        return p.snapshot

    def _ready_rows(self, p: _Packet) -> tuple[sqlite3.Row, ...]:
        return tuple(
            self._store()
            .execute(
                "SELECT * FROM ready_slots WHERE update_id=? ORDER BY position",
                (p.expectation.update_id,),
            )
            .fetchall()
        )

    def _parse_ready(self, p: _Packet, row: sqlite3.Row) -> ReadyAssociation:
        try:
            pos = row["position"]
            if type(pos) is not int or not 0 <= pos < len(p.snapshot.slots):
                raise ValueError("Ready position")
            if len(row["association_bytes"]) > 8388608:
                raise ValueError("Association byte bound")
            a = ReadyAssociation.from_json(row["association_bytes"])
            if tuple(row) != _association_values(p, pos, a):
                raise ValueError("Ready row/proof/digest mismatch")
            if (
                a.original_sha != p.snapshot.slots[pos].original_sha
                or a.slot_binding_sha != p.snapshot.slots[pos].slot_binding_sha
            ):
                raise ValueError("Ready foreign original")
            return a
        except (ValueError, TypeError) as exc:
            raise RewardIntegrityError("Corrupt immutable ready association") from exc

    def _diagnostics(
        self, e: SnapshotExpectation, p: _Packet | None, overrides: Mapping[str, str] | None = None
    ) -> UpdateDiagnostics:
        if p is None:
            return UpdateDiagnostics(
                update_id=e.update_id,
                state="missing",
                total_slots=0,
                ready_count=0,
                unresolved_ids=(),
                slots=(),
            )
        ready = {r["slot_id"] for r in self._ready_rows(p)}
        overrides = overrides or {}
        diagnostics = []
        for slot in p.snapshot.slots:
            sid = slot.original.identity.slot_id
            reason = overrides.get(sid)
            diagnostics.append(
                SlotDiagnostic.model_validate(
                    {
                        "slot_id": sid,
                        "status": "ready" if sid in ready and reason is None else "unresolved",
                        "reason": reason or ("ready" if sid in ready else "unresolved"),
                    }
                )
            )
        unresolved = tuple(d.slot_id for d in diagnostics if d.status == "unresolved")
        sealed = (
            self._store()
            .execute("SELECT 1 FROM sealed_vectors WHERE update_id=?", (e.update_id,))
            .fetchone()
        )
        return UpdateDiagnostics(
            update_id=e.update_id,
            state="sealed" if sealed else "pending",
            total_slots=len(diagnostics),
            ready_count=len(diagnostics) - len(unresolved),
            unresolved_ids=unresolved,
            slots=tuple(diagnostics),
        )

    def status(self, expectation: SnapshotExpectation) -> UpdateDiagnostics:
        p = self._load(expectation)
        return self._diagnostics(expectation, p)

    def _event(self, p: _Packet, index: int, reason: str) -> None:
        store = self._store(write=True)
        with store.transaction():
            self._check_packet(p)
            store.execute(
                "INSERT INTO slot_events(update_id,slot_id,kind,detail_bytes) VALUES(?,?,?,?)",
                (
                    p.expectation.update_id,
                    p.snapshot.slots[index].original.identity.slot_id,
                    reason,
                    canonical({"reason": reason}),
                ),
            )

    def _cache(self, *, write: bool) -> JudgeCache | None:
        if not self.cache_config.path.exists():
            return None
        if write and self.global_cache_only:
            raise CacheOnlyOperation("Read-only cannot open writer cache")
        factory = JudgeStore.open if write else JudgeStore.open_read_only
        return JudgeCache(factory(self.cache_config.path))

    def _link_parent(self, p: _Packet, registration: ParentRegistration) -> None:
        registration = ParentRegistration.model_validate(registration)
        expected = p.snapshot.parent_registration()
        if registration != expected:
            raise RewardIntegrityError("Foreign parent registration")
        body = model_bytes(registration)
        values = (
            p.expectation.update_id,
            p.expectation.snapshot_sha256,
            self.cache_config.namespace,
            registration.parent_id,
            body,
            sha256(body),
        )
        with self._store(write=True).transaction():
            self._check_packet(p)
            row = (
                self._store()
                .execute("SELECT * FROM parent_links WHERE update_id=?", (p.expectation.update_id,))
                .fetchone()
            )
            if row is None:
                self._store().execute("INSERT INTO parent_links VALUES(?,?,?,?,?,?)", values)
            elif tuple(row) != values:
                raise RewardIntegrityError("Parent link cannot be replaced")

    def _check_parent_link(self, p: _Packet) -> None:
        parent = p.snapshot.parent_registration()
        body = model_bytes(parent)
        values = (
            p.expectation.update_id,
            p.expectation.snapshot_sha256,
            self.cache_config.namespace,
            parent.parent_id,
            body,
            sha256(body),
        )
        row = (
            self._store()
            .execute("SELECT * FROM parent_links WHERE update_id=?", (p.expectation.update_id,))
            .fetchone()
        )
        if row is None or tuple(row) != values:
            raise RewardIntegrityError("Missing/changed original G2 parent link")

    def _associate(
        self, p: _Packet, index: int, association: ReadyAssociation, cache: JudgeCache | None
    ) -> bool:
        # Revalidate internally before write; caller ticks/receipts are never acceptance authority.
        ready = judge_backend.revalidate_ready(
            p.snapshot.slots[index],
            association,
            p.snapshot.header.reward_policy.spec,
            cache,
            self.cache_config.namespace,
        )
        if isinstance(ready, judge_backend.Unavailable):
            return False
        values = _association_values(p, index, ready)
        with self._store(write=True).transaction():
            self._check_packet(p)
            if ready.source == "judge_cache":
                self._check_parent_link(p)
            row = (
                self._store()
                .execute(
                    "SELECT * FROM ready_slots WHERE update_id=? AND slot_id=?",
                    (values[0], values[1]),
                )
                .fetchone()
            )
            if row is None:
                self._store().execute(
                    "INSERT INTO ready_slots VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", values
                )
            elif tuple(row) != values:
                raise RewardIntegrityError("Ready association cannot be overwritten")
        return True

    def _validated_ready(
        self,
        p: _Packet,
        rows: tuple[sqlite3.Row, ...],
        cache: JudgeCache | None,
        errors: dict[str, str],
    ) -> tuple[ReadyAssociation, ...] | None:
        if len(rows) != len(p.snapshot.slots):
            return None
        values = []
        for index, row in enumerate(rows):
            if row["position"] != index:
                raise RewardIntegrityError("Ready order/cardinality mismatch")
            a = self._parse_ready(p, row)
            if a.source == "judge_cache":
                self._check_parent_link(p)
            result = judge_backend.revalidate_ready(
                p.snapshot.slots[index],
                a,
                p.snapshot.header.reward_policy.spec,
                cache,
                self.cache_config.namespace,
            )
            if isinstance(result, judge_backend.Unavailable):
                errors[row["slot_id"]] = "proof_unavailable"
            else:
                values.append(result)
        return tuple(values) if not errors else None

    def _seal(
        self, p: _Packet, rows: tuple[sqlite3.Row, ...], validated: tuple[ReadyAssociation, ...]
    ) -> CompleteRewardVector:
        if len(validated) != len(p.snapshot.slots) or len(rows) != len(validated):
            raise RewardIntegrityError("No partial seal")
        for index, (row, association) in enumerate(zip(rows, validated, strict=True)):
            if tuple(row) != _association_values(
                p, index, ReadyAssociation.model_validate(association)
            ):
                raise RewardIntegrityError("Validated ready packet differs from original rows")
        set_sha = sha256(
            b"reward-ready-set-v1\0"
            + canonical(
                [
                    {
                        "slot_id": r["slot_id"],
                        "position": r["position"],
                        "association_sha": r["association_sha"],
                    }
                    for r in rows
                ]
            )
        )
        content = VectorContent(
            expectation=p.expectation,
            slot_count=len(validated),
            group_size=p.snapshot.header.group_size,
            group_count=p.snapshot.header.group_count,
            slot_ids=tuple(s.original.identity.slot_id for s in p.snapshot.slots),
            ticks=tuple(a.score_ticks for a in validated),
            association_set_sha256=set_sha,
        )
        body = model_bytes(content)
        sealed = CompleteRewardVector(
            content_bytes=body,
            content_sha256=sha256(body),
            seal_id=sha256(b"reward-seal-v1\0" + body),
        )
        with self._store(write=True).transaction():
            self._check_packet(p)
            if tuple(tuple(r) for r in self._ready_rows(p)) != tuple(tuple(r) for r in rows):
                raise RewardIntegrityError("Ready state changed during seal validation")
            old = (
                self._store()
                .execute(
                    "SELECT * FROM sealed_vectors WHERE update_id=?", (p.expectation.update_id,)
                )
                .fetchone()
            )
            values = (p.expectation.update_id, sealed.seal_id, body, sealed.content_sha256, set_sha)
            if old is None:
                self._store().execute(
                    "INSERT INTO sealed_vectors VALUES(?,?,?,?,?,?)", (*values, time.time_ns())
                )
            elif tuple(old)[:5] != values:
                raise RewardIntegrityError("Conflicting immutable complete seal")
        return sealed

    def _sealed(
        self, p: _Packet, rows: tuple[sqlite3.Row, ...], validated: tuple[ReadyAssociation, ...]
    ) -> CompleteRewardVector:
        if len(rows) != len(p.snapshot.slots) or len(validated) != len(rows):
            raise RewardIntegrityError("Sealed update has incomplete ready association set")
        for index, (ready_row, association) in enumerate(zip(rows, validated, strict=True)):
            if ready_row["position"] != index or tuple(ready_row) != _association_values(
                p, index, association
            ):
                raise RewardIntegrityError("Sealed update ready order/identity/bytes mismatch")
        row = (
            self._store()
            .execute("SELECT * FROM sealed_vectors WHERE update_id=?", (p.expectation.update_id,))
            .fetchone()
        )
        if row is None:
            raise RewardIntegrityError("Missing preexisting seal")
        if len(row["content_bytes"]) > 8388608:
            raise RewardIntegrityError("Sealed content byte bound")
        try:
            result = CompleteRewardVector(
                content_bytes=row["content_bytes"],
                content_sha256=row["content_sha"],
                seal_id=row["seal_id"],
            )
            content = result.content
        except (ValueError, TypeError) as exc:
            raise RewardIntegrityError("Corrupt immutable sealed content") from exc
        set_sha = sha256(
            b"reward-ready-set-v1\0"
            + canonical(
                [
                    {
                        "slot_id": r["slot_id"],
                        "position": r["position"],
                        "association_sha": r["association_sha"],
                    }
                    for r in rows
                ]
            )
        )
        if (
            content.expectation != p.expectation
            or content.slot_ids != tuple(s.original.identity.slot_id for s in p.snapshot.slots)
            or content.slot_count != len(p.snapshot.slots)
            or content.group_size != p.snapshot.header.group_size
            or content.group_count != p.snapshot.header.group_count
            or content.ticks != tuple(a.score_ticks for a in validated)
            or content.association_set_sha256 != set_sha
            or row["association_set_sha"] != set_sha
        ):
            raise RewardIntegrityError("Seal differs from original full association set")
        return result

    def _drive(
        self, p: _Packet, transport: JudgeTransport | None, errors: dict[str, str]
    ) -> CompleteRewardVector | None:
        writer: JudgeCache | None = None
        reader: JudgeCache | None = None
        try:
            existing_seal = (
                self._store()
                .execute(
                    "SELECT 1 FROM sealed_vectors WHERE update_id=?", (p.expectation.update_id,)
                )
                .fetchone()
            )
            if existing_seal is not None:
                rows = self._ready_rows(p)
                # Structural corruption is not temporary proof unavailability. Check
                # complete cardinality/identities/content before ANY worker/cache path.
                parsed = tuple(self._parse_ready(p, row) for row in rows)
                self._sealed(p, rows, parsed)
                if any(a.source == "judge_cache" for a in parsed):
                    self._check_parent_link(p)
                if any(r["source"] == "judge_cache" for r in rows):
                    reader = self._cache(write=False)
                validated = self._validated_ready(p, rows, reader, errors)
                return None if validated is None else self._sealed(p, rows, validated)
            if self.global_cache_only:
                errors.update(
                    {s.original.identity.slot_id: "readonly_unsealed" for s in p.snapshot.slots}
                )
                return None
            self._store(write=True)
            for index, slot in enumerate(p.snapshot.slots):
                sid = slot.original.identity.slot_id
                row = (
                    self._store()
                    .execute(
                        "SELECT * FROM ready_slots WHERE update_id=? AND slot_id=?",
                        (p.expectation.update_id, sid),
                    )
                    .fetchone()
                )
                if row is not None:
                    a = self._parse_ready(p, row)
                    if a.source == "judge_cache" and reader is None:
                        reader = self._cache(write=False)
                    result = judge_backend.revalidate_ready(
                        slot,
                        a,
                        p.snapshot.header.reward_policy.spec,
                        reader,
                        self.cache_config.namespace,
                    )
                    if isinstance(result, judge_backend.Unavailable):
                        errors[sid] = "proof_unavailable"
                    continue
                validation = judge_backend.inspect_original(slot)
                if validation.status == "unavailable":
                    errors[sid] = "format_unavailable"
                    self._event(p, index, "format_unavailable")
                    continue
                if validation.status == "format_invalid":
                    ready = judge_backend.invalid_zero(slot, validation)
                else:
                    if writer is None:
                        writer = self._cache(write=True)
                    if writer is None:
                        errors[sid] = "parent_pending"
                        self._event(p, index, "parent_pending")
                        continue
                    registration = p.snapshot.parent_registration()
                    actual = writer.register_parent(
                        registration.binding, registration.policy, registration.max_submissions
                    )
                    self._link_parent(p, actual)
                    ready = judge_backend.resolve_judge(
                        slot,
                        validation,
                        p.snapshot.header.reward_policy.spec,
                        writer,
                        actual,
                        transport,
                        self.cache_config.namespace,
                    )
                if isinstance(ready, judge_backend.Unavailable):
                    reason = (
                        "format_unavailable"
                        if ready.reason == "format_unavailable"
                        else "judge_unavailable"
                    )
                    errors[sid] = reason
                    self._event(p, index, reason)
                    continue
                if not self._associate(p, index, ready, writer):
                    errors[sid] = "proof_unavailable"
                    self._event(p, index, "proof_unavailable")
            if errors:
                return None
            rows = self._ready_rows(p)
            cache: JudgeCache | None
            if writer is not None:
                cache = writer
            else:
                if reader is None and any(r["source"] == "judge_cache" for r in rows):
                    reader = self._cache(write=False)
                cache = reader
            validated = self._validated_ready(p, rows, cache, errors)
            if validated is None:
                return None
            return self._seal(p, rows, validated)
        finally:
            for handle in (writer, reader):
                if handle is not None:
                    handle.store.close()

    def require_complete_rewards(
        self,
        update_id: str,
        expected_policy_snapshot: str,
        expected_batch_digest: str,
        *,
        expected_snapshot_sha256: str,
        expected_parent: ParentLineage,
        transport: JudgeTransport | None = None,
    ) -> CompleteRewardVector:
        e = SnapshotExpectation(
            update_id=update_id,
            policy_snapshot_sha256=expected_policy_snapshot,
            batch_sha256=expected_batch_digest,
            snapshot_sha256=expected_snapshot_sha256,
            parent=expected_parent,
        )
        p = self._load(e)
        if p is None:
            raise PendingRewards(self._diagnostics(e, None)) from None
        errors: dict[str, str] = {}
        result = None
        try:
            result = self._drive(p, transport, errors)
        except CacheIntegrityError as exc:
            raise RewardIntegrityError("Invalid immutable cache proof") from exc
        except (sqlite3.Error, RewardDeadlineError, RewardStorageError, CacheStorageError):
            errors.update(
                {s.original.identity.slot_id: "proof_unavailable" for s in p.snapshot.slots}
            )
        if result is not None:
            return result
        # Construct outside an active exception handler; no partial numbers in context/args/fields.
        raise PendingRewards(self._diagnostics(e, p, errors)) from None

    def resume(
        self, expectation: SnapshotExpectation, *, transport: JudgeTransport | None = None
    ) -> CompleteRewardVector:
        e = SnapshotExpectation.model_validate(expectation)
        return self.require_complete_rewards(
            e.update_id,
            e.policy_snapshot_sha256,
            e.batch_sha256,
            expected_snapshot_sha256=e.snapshot_sha256,
            expected_parent=e.parent,
            transport=transport,
        )
