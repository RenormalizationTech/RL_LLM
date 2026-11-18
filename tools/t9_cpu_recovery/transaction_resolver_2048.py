"""Readonly custody snapshots and process-local one-use byte-selection permits."""

from __future__ import annotations

import errno
import fcntl
import importlib.metadata
import os
import stat
import sys
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from tools.t9_cpu_recovery import controller_contracts_2048 as c
from tools.t9_cpu_recovery import g4_readonly_proof_2048 as proof
from tools.t9_cpu_recovery.artifacts import STORE_RECORD
from tools.t9_cpu_recovery.contracts import (
    MANIFEST_NAMES,
    canonical,
    file_ref,
    leaf_refs,
    object_ref,
    sha,
    validate_manifest,
)
from tools.t9_cpu_recovery.transaction_contracts_2048 import (
    FrozenInspectionContext2048,
    GenerationIntentBytes2048,
    InspectionInventory2048,
    NodeBytes2048,
    owned_inventory,
    ref_tuple,
)
from tools.t9_cpu_recovery.transaction_inspect_2048 import inspect_transaction_bytes2048

Problem = proof.ProofProblem


class _Budget:
    def __init__(self, started: int) -> None:
        self.started = started
        self.lock_attempts = 0

    def tick(self) -> None:
        now = time.monotonic_ns()
        if not self.started <= now <= self.started + c.WALL_NS:
            raise Problem("UNAVAILABLE", "DEADLINE", "recheck")


def _fault(ok: bool, reason: str = "CUSTODY_MISMATCH") -> None:
    if not ok:
        raise Problem("INTEGRITY_ERROR", reason, "static")


def _identity(info: os.stat_result) -> c.FileIdentity:
    kind = (
        "regular"
        if stat.S_ISREG(info.st_mode)
        else "directory"
        if stat.S_ISDIR(info.st_mode)
        else "other"
    )
    _fault(kind != "other" and (kind != "regular" or info.st_nlink == 1))
    return c.FileIdentity(info.st_dev, info.st_ino, kind, info.st_nlink)


def _id(v: c.FileIdentity) -> tuple[int, int, str]:
    return v.device, v.inode, v.file_type


def _open_at(fd: int, name: str, *, directory: bool = False) -> int:
    try:
        return os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | (os.O_DIRECTORY if directory else 0), dir_fd=fd
        )
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise Problem("INTEGRITY_ERROR", "CUSTODY_MISMATCH", "static") from None
        raise


def _path(value: c.PathExpectation) -> int | None:
    p = c.owned_path(value)
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for index, ancestor in enumerate(p.ancestor_chain):
            if index:
                nxt = _open_at(fd, ancestor.absolute_path.rsplit("/", 1)[-1], directory=True)
                os.close(fd)
                fd = nxt
            _fault(_id(_identity(os.fstat(fd))) == _id(ancestor.identity))
        try:
            target = _open_at(
                fd,
                p.absolute_path.rsplit("/", 1)[-1],
                directory=p.identity is not None and p.identity.file_type == "directory",
            )
        except FileNotFoundError:
            if p.presence == "absent":
                return None
            raise Problem("INTEGRITY_ERROR", "CUSTODY_MISMATCH", "static") from None
        try:
            if p.presence == "absent":
                raise Problem("STALE_RESOLUTION", "INVENTORY_CHANGED", "recheck")
            _fault(p.identity is not None and _id(_identity(os.fstat(target))) == _id(p.identity))
            return target
        except BaseException:
            os.close(target)
            raise
    finally:
        os.close(fd)


def _fd(value: int | None) -> int:
    if value is None:
        raise Problem("INTEGRITY_ERROR", "CUSTODY_MISMATCH", "static")
    return value


def _read_fd(fd: int, limit: int) -> tuple[bytes, tuple[Any, ...]]:
    before = os.fstat(fd)
    ident = _identity(before)
    _fault(ident.file_type == "regular")
    if not 0 < before.st_size <= limit:
        raise Problem("UNAVAILABLE", "RESOURCE_LIMIT", "static")
    chunks = []
    total = 0
    while block := os.read(fd, min(65536, limit + 1 - total)):
        total += len(block)
        if total > limit:
            raise Problem("UNAVAILABLE", "RESOURCE_LIMIT", "static")
        chunks.append(block)
    after = os.fstat(fd)
    _fault(
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
        == (after.st_dev, after.st_ino, total, after.st_mtime_ns, after.st_ctime_ns)
    )
    raw = b"".join(chunks)
    return raw, (*_id(ident), sha(raw))


def _read_at(fd: int, name: str, limit: int) -> tuple[bytes, tuple[Any, ...]]:
    target = _open_at(fd, name)
    try:
        return _read_fd(target, limit)
    finally:
        os.close(target)


def _names(fd: int, maximum: int) -> list[str]:
    names = []
    with os.scandir(fd) as rows:
        for entry in rows:
            names.append(entry.name)
            if len(names) > maximum:
                raise Problem("UNAVAILABLE", "RESOURCE_LIMIT", "static")
    return sorted(names)


def _managed_guards(
    custody: c.CustodyContext, immutable_ids: set[tuple[int, int]] | None = None
) -> None:
    root = custody.managed_root.absolute_path
    for protected in (*custody.protected_roots, custody.store_root, custody.attempt.root):
        other = protected.absolute_path
        _fault(not (root == other or root.startswith(other + "/") or other.startswith(root + "/")))
    paths = [
        custody.managed_root,
        custody.runtime_root,
        custody.runtime_executable,
        custody.store_root,
        *custody.protected_roots,
    ]
    seen = set(immutable_ids or ())
    exe_key = (
        (custody.runtime_executable.identity.device, custody.runtime_executable.identity.inode)
        if custody.runtime_executable.identity
        else None
    )
    if exe_key:
        seen.add(exe_key)
    for path in paths:
        fd = _path(path)
        if fd is not None:
            os.close(fd)
    managed = _fd(_path(custody.managed_root))
    _fault(managed is not None)
    try:
        for db in custody.databases:
            main = _path(db.main)
            if main is not None:
                ident = _identity(os.fstat(main))
                os.close(main)
                key = (ident.device, ident.inode)
                _fault(key not in seen)
                seen.add(key)
            for sidecar in db.allowed_sidecars:
                try:
                    target = _open_at(managed, sidecar)
                except FileNotFoundError:
                    continue
                try:
                    ident = _identity(os.fstat(target))
                    _fault(ident.file_type == "regular" and (ident.device, ident.inode) not in seen)
                    seen.add((ident.device, ident.inode))
                finally:
                    os.close(target)
    finally:
        os.close(managed)


@dataclass(frozen=True, slots=True)
class _Snapshot:
    inventory: InspectionInventory2048
    stamps: tuple[tuple[str, tuple[Any, ...]], ...]


def _capture(
    custody: c.CustodyContext, budget: _Budget, previous: _Snapshot | None = None
) -> _Snapshot:
    try:
        return _capture_owned(custody, budget, previous)
    except c.ControllerContractError:
        raise Problem("INTEGRITY_ERROR", "STATIC_INTEGRITY", "static") from None
    except ValueError:
        raise Problem("INTEGRITY_ERROR", "STATIC_INTEGRITY", "static") from None


def _capture_owned(
    custody: c.CustodyContext, budget: _Budget, previous: _Snapshot | None
) -> _Snapshot:
    """No G4/core calls while shared filesystem lock is held."""
    budget.tick()
    _managed_guards(custody)
    root = _fd(_path(custody.store_root))
    try:
        lock = _fd(_path(custody.store_writer_lock))
    except BaseException:
        os.close(root)
        raise
    _fault(root is not None and lock is not None)
    stamps: dict[str, tuple[Any, ...]] = {}
    prior_stamps = {} if previous is None else dict(previous.stamps)
    records: list[tuple[str, str, bytes, dict[str, Any]]] = []
    total = 0
    locked = False

    def read(fd: int, name: str, key: str, limit: int = 16777216) -> bytes:
        nonlocal total
        budget.tick()
        raw, stamp = _read_at(fd, name, limit)
        if key in prior_stamps and prior_stamps[key] != stamp:
            if key.startswith("attempt/"):
                raise Problem("STALE_RESOLUTION", "INVENTORY_CHANGED", "recheck")
            raise Problem("INTEGRITY_ERROR", "CUSTODY_MISMATCH", "recheck")
        total += len(raw)
        if total > 16777216:
            raise Problem("UNAVAILABLE", "RESOURCE_LIMIT", "static")
        stamps[key] = stamp
        return raw

    try:
        while not locked:
            budget.tick()
            budget.lock_attempts += 1
            if budget.lock_attempts > 30001:
                raise Problem("UNAVAILABLE", "RESOURCE_LIMIT", "static")
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                locked = True
            except BlockingIOError:
                time.sleep(0.01)
        os.lseek(lock, 0, os.SEEK_SET)
        lock_raw, lock_stamp = _read_fd(lock, 1024)
        _fault(lock_raw == b"t9cpu-v2\n")
        stamps[".writer.lock"] = lock_stamp
        _fault(
            set(_names(root, 8)) == set(MANIFEST_NAMES) | {"STORE.json", ".writer.lock", ".staging"}
        )
        store = read(root, "STORE.json", "STORE.json", 1024)
        _fault(c.decode(store) == STORE_RECORD)
        for kind in (*MANIFEST_NAMES, ".staging"):
            directory = _open_at(root, kind, directory=True)
            try:
                stamps[kind + "/"] = _id(_identity(os.fstat(directory)))
                if kind == ".staging":
                    continue
                for oid in _names(directory, 64):
                    c.hash_value(oid)
                    if len(records) >= 64:
                        raise Problem("UNAVAILABLE", "RESOURCE_LIMIT", "static")
                    folder = _open_at(directory, oid, directory=True)
                    try:
                        stamps[kind + "/" + oid + "/"] = _id(_identity(os.fstat(folder)))
                        raw = read(
                            folder,
                            MANIFEST_NAMES[kind],
                            kind + "/" + oid + "/" + MANIFEST_NAMES[kind],
                            1048576,
                        )
                        reference = object_ref(kind, raw)
                        _fault(reference["object_id"] == oid, "STATIC_INTEGRITY")
                        records.append((kind, oid, raw, reference))
                    finally:
                        os.close(folder)
            finally:
                os.close(directory)
        # Every published manifest identity was checked before any manifest decoding.
        nodes = []
        for kind, oid, raw, reference in records:
            value = validate_manifest(kind, c.decode(raw))
            folder = _open_at(root, kind, directory=True)
            child = None
            try:
                child = _open_at(folder, oid, directory=True)
                expected = leaf_refs(kind, value)
                _fault(
                    set(_names(child, 17)) == set(expected) | {MANIFEST_NAMES[kind]},
                    "STATIC_INTEGRITY",
                )
                leaves = []
                for name in sorted(expected):
                    data = read(child, name, kind + "/" + oid + "/" + name)
                    _fault(file_ref(data) == expected[name], "STATIC_INTEGRITY")
                    leaves.append((name, data))
                nodes.append(NodeBytes2048(kind, ref_tuple(reference), raw, tuple(leaves)))
            finally:
                if child is not None:
                    os.close(child)
                os.close(folder)
        attempt = _path(custody.attempt.root)
        intent_raw = None
        rng_raw = None
        partials = []
        if attempt is not None:
            try:
                _fault(set(_names(attempt, 8)) == {x.basename for x in custody.attempt.leaves})
                for x in custody.attempt.leaves:
                    data = read(attempt, x.basename, "attempt/" + x.basename)
                    if x.role == "generation_intent":
                        intent_raw = data
                    elif x.role == "pre_generation_rng":
                        rng_raw = data
                    else:
                        c.check(x.partial_name is not None)
                        partials.append((str(x.partial_name), data))
            finally:
                os.close(attempt)
        inventory = InspectionInventory2048(
            tuple(sorted(nodes, key=lambda n: (n.kind, n.manifest_ref[2]))),
            None if intent_raw is None else GenerationIntentBytes2048(intent_raw, rng_raw),
            tuple(sorted(partials)),
        )
        _managed_guards(custody, {(s[0], s[1]) for s in stamps.values() if len(s) == 4})
        budget.tick()
        return _Snapshot(inventory, tuple(sorted(stamps.items())))
    finally:
        if locked:
            fcntl.flock(lock, fcntl.LOCK_UN)
        os.close(lock)
        os.close(root)


def _compare(before: _Snapshot, after: _Snapshot) -> None:
    a, b = dict(before.stamps), dict(after.stamps)
    for name in a.keys() & b.keys():
        if a[name] != b[name]:
            if name.startswith("attempt/"):
                raise Problem("STALE_RESOLUTION", "INVENTORY_CHANGED", "recheck")
            raise Problem("INTEGRITY_ERROR", "CUSTODY_MISMATCH", "recheck")
    if any(not name.startswith("attempt/") for name in a.keys() - b.keys()):
        raise Problem("INTEGRITY_ERROR", "CUSTODY_MISMATCH", "recheck")
    if a.keys() != b.keys():
        raise Problem("STALE_RESOLUTION", "INVENTORY_CHANGED", "recheck")


def _runtime(
    runtime: c.RuntimeInputCarrier, custody: c.CustodyContext, budget: _Budget
) -> set[tuple[int, int]]:
    """Cooperating pinned-process check; source copies alone are insufficient."""
    runtime = c.owned_runtime(runtime)
    v = c.decode(runtime.runtime_wire)
    actual = {x.name: x.value.raw for x in runtime.artifacts}
    runtime_ids: set[tuple[int, int]] = set()
    _fault(
        sys.implementation.name == "cpython" and sys.version.split()[0] == "3.13.3",
        "SOURCE_RUNTIME_MISMATCH",
    )
    _fault(str(Path(sys.prefix)) == custody.runtime_root.absolute_path, "SOURCE_RUNTIME_MISMATCH")
    _fault(
        str(Path(sys.executable).resolve()) == custody.runtime_executable.absolute_path,
        "SOURCE_RUNTIME_MISMATCH",
    )
    fd = _fd(_path(custody.runtime_executable))
    _fault(fd is not None)
    try:
        executable, _ = _read_fd(fd, c.MAX_RAW)
        _fault(executable == actual["python.executable"], "SOURCE_RUNTIME_MISMATCH")
    finally:
        os.close(fd)
    workspace = Path(__file__).absolute().parents[2]
    site = Path(custody.runtime_root.absolute_path) / "lib/python3.13/site-packages"
    for field, label, root in (
        ("core_source_pins", "core.source/", site),
        ("tool_source_pins", "tool.source/", workspace),
    ):
        for name, expected in v[field]:
            budget.tick()
            components = Path(name).parts[1:] if field == "core_source_pins" else Path(name).parts
            parent = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                for part in components[:-1]:
                    nxt = _open_at(parent, part, directory=True)
                    os.close(parent)
                    parent = nxt
                raw, stamp = _read_at(parent, components[-1], c.MAX_RAW)
                runtime_ids.add((stamp[0], stamp[1]))
                _fault(
                    sha(raw) == expected and raw == actual[label + name], "SOURCE_RUNTIME_MISMATCH"
                )
            finally:
                os.close(parent)
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] in ("cmt_rl", "cmt_verifier") and module is not None:
            origin = getattr(module, "__file__", None)
            _fault(
                type(origin) is str and Path(origin).is_relative_to(site),
                "SOURCE_RUNTIME_MISMATCH",
            )
            key = "src/" + str(Path(cast(str, origin)).relative_to(site))
            _fault(
                key in c.CORE58 and sha(Path(cast(str, origin)).read_bytes()) == c.CORE58[key],
                "SOURCE_RUNTIME_MISMATCH",
            )
    for dependency, version in c.DEPENDENCIES.items():
        dist = importlib.metadata.distribution(dependency)
        metadata = dist.read_text("METADATA")
        _fault(
            dist.version == version
            and type(metadata) is str
            and metadata.encode() == actual["dependency.record/" + dependency],
            "SOURCE_RUNTIME_MISMATCH",
        )
    budget.tick()
    return runtime_ids


@dataclass(frozen=True, slots=True)
class _Decision:
    record_raw: bytes
    works: tuple[proof.Work, ...]
    checkpoint: NodeBytes2048
    core: NodeBytes2048 | None
    snapshot: _Snapshot
    inventory_sha256: str


def _object(node: NodeBytes2048) -> dict[str, Any]:
    return dict(zip(("bytes", "sha256", "object_id"), node.manifest_ref, strict=True))


def _analyze(
    controller: c.ControllerInputCarrier,
    runtime: c.RuntimeInputCarrier,
    snap: _Snapshot,
    budget: _Budget,
) -> _Decision:
    cc = controller.record()
    inv = owned_inventory(snap.inventory)
    values = {(n.kind, n.manifest_ref[2]): c.decode(n.manifest_raw) for n in inv.published_nodes}
    nodes = {(n.kind, n.manifest_ref[2]): n for n in inv.published_nodes}
    tip = cc["expected_genesis_ref"]
    commits = []
    for _ in range(3):
        children = [
            (n, values[k])
            for k, n in nodes.items()
            if k[0] == "commit" and values[k]["parent_checkpoint"] == tip
        ]
        if not children:
            break
        _fault(len(children) == 1, "STATIC_INTEGRITY")
        commits.append(children[0])
        tip = children[0][1]["post_checkpoint"]
    _fault(len(commits) == sum(k[0] == "commit" for k in nodes), "STATIC_INTEGRITY")
    tipnode = nodes.get(("checkpoint", tip["object_id"]))
    if tipnode is None:
        raise Problem("INTEGRITY_ERROR", "STATIC_INTEGRITY", "static")
    step = len(commits)
    current = [
        (n, values[k])
        for k, n in nodes.items()
        if k[0] == "rollout_core"
        and values[k]["parent_checkpoint"] == tip
        and values[k]["update_id"] == cc["run_id"] + ".u" + str(step + 1)
    ]
    _fault(len(current) <= 1, "STATIC_INTEGRITY")
    generation = (
        None if inv.generation_intent is None else c.decode(inv.generation_intent.intent_raw)
    )
    focus = step + 1 if current or generation is not None else None
    _fault(focus is None or focus <= 3, "STATIC_INTEGRITY")
    context = FrozenInspectionContext2048(
        "t9cpu-t1a-inspection-context2048-v1",
        cc["run_id"],
        ref_tuple(cc["expected_genesis_ref"]),
        c.profile_from_wire(cc["profile_context"]),
        (controller.approved_input.approved,),
        (0, 0, 0),
        focus,
    )
    static, binding = inspect_transaction_bytes2048(context, inv)
    budget.tick()
    if static.status == "INTEGRITY_ERROR":
        raise Problem("INTEGRITY_ERROR", "STATIC_INTEGRITY", "static")
    if static.status == "UNAVAILABLE":
        raise Problem("UNAVAILABLE", "RESOURCE_LIMIT", "static")
    c.check(binding.inventory_sha256 is not None)
    record = dict(
        schema_version=1,
        protocol="t9cpu-t1b-resolution-view2048-v1",
        run_id=cc["run_id"],
        controller_sha256=c.digest("controller", cc),
        runtime_sha256=c.digest("runtime", c.decode(runtime.runtime_wire)),
        status="RESTORE_COMMITTED",
        reason="GENESIS_ONLY" if step == 0 else "ALL_REQUIRED_PROOFS",
        tip_checkpoint_ref=tip,
        tip_commit_ref=None if not commits else _object(commits[-1][0]),
        tip_logical_step=step,
        current_update_index=focus,
        current_core_ref=None if not current else _object(current[0][0]),
        prepared_ref=None,
        step_intent_ref=None,
        proof_receipt_sha256=None,
        byte_plan_available=False,
        failure=None,
        native_restore_authorized=False,
        training_authorized=False,
    )
    checkpoint = tipnode
    works = []
    core = None if not current else current[0][0]
    if static.status == "STOP_INCOMPLETE_GENERATION":
        record.update(status="STOP_INCOMPLETE_GENERATION", reason="NO_COMPLETE_CORE")
    elif current and static.status == "NEEDS_PREPARATION":
        record.update(status="NEEDS_G4_PREPARATION", reason="CURRENT_PREPARATION_MISSING")
    else:
        for _, value in commits:
            prep = nodes[("prepared_update", value["prepared_update"]["object_id"])]
            works.append(proof.reconstruct(controller, inv.published_nodes, prep, True))
        if current:
            if core is None:
                raise Problem("INTEGRITY_ERROR", "STATIC_INTEGRITY", "static")
            candidates = [
                n
                for k, n in nodes.items()
                if k[0] == "prepared_update" and values[k]["rollout_core"] == _object(core)
            ]
            _fault(len(candidates) == 1, "STATIC_INTEGRITY")
            work = proof.reconstruct(controller, inv.published_nodes, candidates[0], False)
            works.append(work)
            obligation = work.obligation()
            record.update(
                status="REPLAY_SAVED_ORIGINALS"
                if obligation["step_intent_ref"]
                else "NEEDS_STEP_INTENT",
                reason="ALL_REQUIRED_PROOFS"
                if obligation["step_intent_ref"]
                else "STEP_INTENT_MISSING",
                prepared_ref=obligation["prepared_update_ref"],
                step_intent_ref=obligation["step_intent_ref"],
            )
        elif step == 3:
            record.update(status="TERMINAL", reason="ALL_REQUIRED_PROOFS")
    return _Decision(
        canonical(record), tuple(works), checkpoint, core, snap, binding.inventory_sha256
    )


def _failure(
    controller_hash: str | None, runtime_hash: str | None, reason: str, stage: str
) -> c.ResolutionFailure:
    return c.ResolutionFailure.from_record(
        dict(
            schema_version=1,
            protocol="t9cpu-t1b-resolution-failure2048-v1",
            controller_sha256=controller_hash,
            runtime_sha256=runtime_hash,
            reason=reason,
            stage=stage,
            retryable=False,
        )
    )


def _failed_view(
    cc: dict[str, Any], runtime_hash: str, status: str, reason: str, stage: str
) -> c.ResolutionView:
    failure = _failure(c.digest("controller", cc), runtime_hash, reason, stage)
    return c.ResolutionView.from_record(
        dict(
            schema_version=1,
            protocol="t9cpu-t1b-resolution-view2048-v1",
            run_id=cc["run_id"],
            controller_sha256=c.digest("controller", cc),
            runtime_sha256=runtime_hash,
            status=status,
            reason=reason,
            tip_checkpoint_ref=None,
            tip_commit_ref=None,
            tip_logical_step=None,
            current_update_index=None,
            current_core_ref=None,
            prepared_ref=None,
            step_intent_ref=None,
            proof_receipt_sha256=None,
            byte_plan_available=False,
            failure=failure.to_wire(),
            native_restore_authorized=False,
            training_authorized=False,
        )
    )


class RestorePermit:
    """Identity only. No public data or decoder can recreate issuer registration."""

    __slots__ = ("__weakref__",)

    def __copy__(self) -> Any:
        raise c.PermitContractError("permit_unregistered")

    def __deepcopy__(self, memo: Any) -> Any:
        raise c.PermitContractError("permit_unregistered")

    def __reduce_ex__(self, protocol: Any) -> Any:
        raise c.PermitContractError("permit_unregistered")


@dataclass(frozen=True, slots=True)
class ResolutionResult:
    view: c.ResolutionView
    permit: RestorePermit | None


_ISSUER = object()
_OWNERS: weakref.WeakKeyDictionary[RestorePermit, Any] = weakref.WeakKeyDictionary()
_OWNERS_LOCK = threading.Lock()
_RESOLVERS: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()


class Resolver:
    """Fixed contexts, original deadline, at most two separated readonly proof phases."""

    def __init__(
        self,
        issuer: object,
        controller: c.ControllerInputCarrier,
        runtime: c.RuntimeInputCarrier,
        custody: c.CustodyContext,
        budget: _Budget,
    ) -> None:
        c.check(issuer is _ISSUER, "carrier_type")
        self._controller, self._runtime, self._custody = controller, runtime, custody
        self._budget = budget
        self._pid = os.getpid()
        self._mutex = threading.Lock()
        self._busy = False
        self._closed = False
        self._consumed = False
        self._permit: RestorePermit | None = None
        self._retired: RestorePermit | None = None
        self._cached: ResolutionResult | None = None
        self._decision: _Decision | None = None
        with _OWNERS_LOCK:
            _RESOLVERS[self] = self._pid

    def __copy__(self) -> Any:
        raise c.ControllerContractError("carrier_type") from None

    def __deepcopy__(self, memo: Any) -> Any:
        raise c.ControllerContractError("carrier_type") from None

    def __reduce_ex__(self, protocol: Any) -> Any:
        raise c.ControllerContractError("carrier_type") from None

    def __reduce__(self) -> Any:
        raise c.ControllerContractError("carrier_type") from None

    @classmethod
    def open(
        cls,
        *,
        controller_inputs: c.ControllerInputCarrier,
        runtime_inputs: c.RuntimeInputCarrier,
        custody: c.CustodyContext,
    ) -> Resolver | c.ResolutionFailure:
        c.check(cls is Resolver, "carrier_type")
        try:
            started = time.monotonic_ns()
        except Exception:
            return _failure(None, None, "INTERNAL_FAILURE", "open")
        controller = c.owned_controller(controller_inputs)
        runtime = c.owned_runtime(runtime_inputs)
        location = c.owned_custody(custody)
        cc, rr = c.decode(controller.controller_wire), c.decode(runtime.runtime_wire)
        c.check(
            c.digest("controller", cc) == location.controller_sha256
            and c.digest("runtime", rr) == location.runtime_sha256,
            "raw_identity",
        )
        budget = _Budget(started)
        try:
            budget.tick()
        except Problem:
            return _failure(location.controller_sha256, location.runtime_sha256, "DEADLINE", "open")
        return Resolver(_ISSUER, controller, runtime, location, budget)

    def _enter(self, *, consuming: bool = False, permit: Any = None, closing: bool = False) -> None:
        error = c.PermitContractError if consuming else c.ControllerContractError
        if type(self) is not Resolver:
            raise error("carrier_type") from None
        # Issuer-held identity is checked before reading ANY instance state. A copied
        # __dict__, PID, mutex or permit cannot copy this weak registration.
        if not _OWNERS_LOCK.acquire(blocking=False):
            raise error("resolver_busy") from None
        try:
            registered_pid = _RESOLVERS.get(self)
        finally:
            _OWNERS_LOCK.release()
        if registered_pid is None:
            raise error("carrier_type") from None
        if os.getpid() != registered_pid or self._pid != registered_pid:
            raise error("wrong_process") from None
        if not self._mutex.acquire(blocking=False):
            raise error("resolver_busy") from None
        try:
            if self._closed:
                if closing:
                    return
                raise error("resolver_closed")
            if self._consumed and not closing and not self._busy:
                raise error("resolver_consumed")
            if self._busy:
                raise error("resolver_busy")
            if consuming:
                if type(permit) is not RestorePermit:
                    raise c.PermitContractError("permit_type")
                # Always correlate the permit's private owner, even when a copied
                # or tampered field happens to contain the same permit object.
                with _OWNERS_LOCK:
                    owner_ref = _OWNERS.get(permit)
                    owner = None if owner_ref is None else owner_ref()
                if owner is not self:
                    if owner is not None:
                        raise c.PermitContractError("permit_foreign")
                    raise c.PermitContractError("permit_unregistered")
                if permit is self._retired:
                    raise c.PermitContractError("permit_retired")
                if permit is not self._permit:
                    raise c.PermitContractError("permit_unregistered")
                self._retired, self._permit = self._permit, None
                self._consumed = True
            if closing:
                self._closed = True
                self._retired, self._permit = self._permit, None
                self._decision = None
                self._cached = None
            else:
                self._busy = True
        finally:
            self._mutex.release()

    def _leave(self) -> None:
        with self._mutex:
            self._busy = False

    def _own(self) -> None:
        self._controller = c.owned_controller(self._controller)
        self._runtime = c.owned_runtime(self._runtime)
        self._custody = c.owned_custody(self._custody)

    def _run(
        self, phase: str
    ) -> tuple[c.ResolutionView, _Decision, dict[str, Any] | None, proof.PhaseResult]:
        try:
            self._budget.tick()
            self._own()
            runtime_ids = _runtime(self._runtime, self._custody, self._budget)
            before = _capture(
                self._custody,
                self._budget,
                None if self._decision is None else self._decision.snapshot,
            )
            if phase == "consume":
                previous = self._decision
                if previous is None:
                    raise Problem("INTEGRITY_ERROR", "STATIC_INTEGRITY", "consume")
                _compare(previous.snapshot, before)
        except Problem as exc:
            if phase == "consume":
                raise Problem(exc.status, exc.reason, "consume") from None
            raise
        decision = _analyze(self._controller, self._runtime, before, self._budget)
        runtime_ids = _runtime(self._runtime, self._custody, self._budget)
        value = c.decode(decision.record_raw)
        result = proof.PhaseResult(canonical([]), ())
        receipt = None
        if value["status"] not in ("STOP_INCOMPLETE_GENERATION", "NEEDS_G4_PREPARATION"):
            if decision.works:
                _managed_guards(
                    self._custody,
                    {(x[0], x[1]) for _, x in before.stamps if len(x) == 4} | runtime_ids,
                )
                try:
                    result = proof.check_phase(decision.works, self._custody, self._budget)
                except Problem as exc:
                    if exc.status != "WAIT_PROOF":
                        raise
                    result = proof.PhaseResult(canonical([]), (), exc.status, exc.reason)
                _managed_guards(
                    self._custody,
                    {(x[0], x[1]) for _, x in before.stamps if len(x) == 4} | runtime_ids,
                )
            if result.status is not None:
                value.update(status=result.status, reason=result.reason)
            else:
                receipt = dict(
                    schema_version=1,
                    protocol="t9cpu-t1b-proof-receipt2048-v1",
                    controller_sha256=value["controller_sha256"],
                    runtime_sha256=value["runtime_sha256"],
                    inventory_sha256=decision.inventory_sha256,
                    all_required_verified=True,
                    obligations_total=len(decision.works),
                    observation_phase=phase,
                    observations=json_array(result.observations_raw),
                    native_restore_authorized=False,
                    training_authorized=False,
                )
                c.ProofReceipt.from_record(receipt)
                value["proof_receipt_sha256"] = c.digest("receipt", receipt)
        _runtime(self._runtime, self._custody, self._budget)
        after = _capture(self._custody, self._budget, before)
        _compare(before, after)
        self._budget.tick()
        value["byte_plan_available"] = (
            value["status"] in ("RESTORE_COMMITTED", "REPLAY_SAVED_ORIGINALS")
            and receipt is not None
        )
        return c.ResolutionView.from_record(value), decision, receipt, result

    def resolve(self) -> ResolutionResult:
        if type(self) is not Resolver:
            raise c.ControllerContractError("carrier_type") from None
        Resolver._enter(self)
        try:
            try:
                self._budget.tick()
                if self._cached is not None:
                    return ResolutionResult(c.ResolutionView(self._cached.view.raw), self._permit)
                view, decision, _, _ = self._run("resolve")
                self._budget.tick()
                self._decision = decision
                if view.to_wire()["byte_plan_available"]:
                    self._permit = RestorePermit()
                    with _OWNERS_LOCK:
                        _OWNERS[self._permit] = weakref.ref(self)
                self._cached = ResolutionResult(view, self._permit)
            except Problem as exc:
                self._store_failure(exc)
            except c.ControllerContractError as exc:
                reason = "RESOURCE_LIMIT" if exc.args == ("resource_bound",) else "INTERNAL_FAILURE"
                self._store_failure(Problem("UNAVAILABLE", reason, "recheck"))
            except OSError:
                self._store_failure(Problem("UNAVAILABLE", "STORAGE_UNAVAILABLE", "recheck"))
            except Exception:
                self._store_failure(Problem("UNAVAILABLE", "INTERNAL_FAILURE", "recheck"))
            cached = self._cached
            if cached is None:
                raise c.ControllerContractError("context_schema")
            return ResolutionResult(c.ResolutionView(cached.view.raw), self._permit)
        finally:
            self._leave()

    def _store_failure(self, error: Problem) -> None:
        self._retired, self._permit = self._permit, None
        self._decision = None
        self._cached = ResolutionResult(
            _failed_view(
                c.decode(self._controller.controller_wire),
                c.digest("runtime", c.decode(self._runtime.runtime_wire)),
                error.status,
                error.reason,
                error.stage,
            ),
            None,
        )

    def consume(self, permit: RestorePermit) -> c.PrivateBytePlan | c.ResolutionFailure:
        if type(self) is not Resolver:
            raise c.PermitContractError("carrier_type") from None
        Resolver._enter(self, consuming=True, permit=permit)
        try:
            try:
                view, decision, receipt, result = self._run("consume")
                if not view.to_wire()["byte_plan_available"] or receipt is None:
                    reason = view.to_wire()["reason"]
                    return _failure(
                        self._custody.controller_sha256,
                        self._custody.runtime_sha256,
                        reason,
                        "proof",
                    )
                v = view.to_wire()
                replay = v["status"] == "REPLAY_SAVED_ORIGINALS"

                def leaves(node: NodeBytes2048 | None) -> list[dict[str, Any]]:
                    return (
                        []
                        if node is None
                        else [
                            dict(name=name, raw_ref=file_ref(raw), raw_hex=raw.hex())
                            for name, raw in node.leaves
                        ]
                    )

                vector = (
                    dict(result.vectors)[v["run_id"] + ".u" + str(v["current_update_index"])]
                    if replay
                    else None
                )
                record = dict(
                    schema_version=1,
                    protocol="t9cpu-t1b-private-byte-plan2048-v1",
                    action=v["status"],
                    controller_sha256=v["controller_sha256"],
                    runtime_sha256=v["runtime_sha256"],
                    inventory_sha256=decision.inventory_sha256,
                    parent_checkpoint_ref=_object(decision.checkpoint),
                    checkpoint_leaf_bytes=leaves(decision.checkpoint),
                    original_leaf_bytes=leaves(decision.core) if replay else [],
                    rollout_core_ref=v["current_core_ref"] if replay else None,
                    prepared_update_ref=v["prepared_ref"] if replay else None,
                    step_intent_ref=v["step_intent_ref"] if replay else None,
                    reward_vector_hex=None if vector is None else vector.hex(),
                    proof_receipt=receipt,
                )
                plan = c.PrivateBytePlan.from_record(record)
                self._budget.tick()
                return plan
            except Problem as exc:
                return _failure(
                    self._custody.controller_sha256,
                    self._custody.runtime_sha256,
                    exc.reason,
                    exc.stage,
                )
            except c.ControllerContractError as exc:
                reason = "RESOURCE_LIMIT" if exc.args == ("resource_bound",) else "INTERNAL_FAILURE"
                return _failure(
                    self._custody.controller_sha256, self._custody.runtime_sha256, reason, "consume"
                )
            except OSError:
                return _failure(
                    self._custody.controller_sha256,
                    self._custody.runtime_sha256,
                    "STORAGE_UNAVAILABLE",
                    "consume",
                )
            except Exception:
                return _failure(
                    self._custody.controller_sha256,
                    self._custody.runtime_sha256,
                    "INTERNAL_FAILURE",
                    "consume",
                )
        finally:
            self._decision = None
            self._cached = None
            self._leave()

    def close(self) -> None:
        if type(self) is not Resolver:
            raise c.ControllerContractError("carrier_type") from None
        Resolver._enter(self, closing=True)


def json_array(raw: bytes) -> list[Any]:
    # Actual observation list is internal output; no public unbounded decoder API.
    from tools.t9_cpu_recovery.contracts import parse

    value = parse(raw)
    c.check(type(value) is list)
    return value
