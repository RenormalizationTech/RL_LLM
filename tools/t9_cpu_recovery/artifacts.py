"""Immutable opaque bundles on an owned local filesystem, without model imports.

Cooperating writers use flock. Hostile external writes, network filesystems and
distributed durability are outside this contract. A stored byte hash does not
certify tensor semantics, a real reward proof or safe training consumption.
"""

import fcntl
import os
import secrets
import stat
from contextlib import contextmanager

from tools.stage_adapter_release import regular_handle, safe_path
from tools.t9_cpu_recovery.contracts import (
    JSON_BYTES,
    MANIFEST_NAMES,
    ContractError,
    canonical,
    external_refs,
    file_ref,
    leaf_refs,
    object_ref,
    parse,
    require,
    validate_manifest,
    validate_ref,
)

STORE_RECORD = {"schema_version": 2, "kind": "t9_cpu_opaque_store"}


def _owned_ref(ref):
    require(type(ref) is dict, "Reference dictionary required")
    result = ref.copy()
    validate_ref(result, object_ref=True)
    return result


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read(path, expected=None, limit=JSON_BYTES):
    try:
        with regular_handle(path) as stream:
            size = os.fstat(stream.fileno()).st_size
            require(0 < size <= limit, "File byte bound")
            raw = stream.read(limit + 1)
    except (OSError, ValueError) as exc:
        raise ContractError("Missing or inaccessible regular artifact") from exc
    require(0 < len(raw) <= limit, "File byte bound")
    if expected is not None:
        require(file_ref(raw) == expected, "Artifact byte identity mismatch")
    return raw


def _write(path, raw):
    with regular_handle(path, write=True) as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


class ArtifactStore:
    """No constructor creates paths; missing readonly stores remain missing."""

    def __init__(self, root, *, readonly=True):
        require(type(readonly) is bool, "Explicit readonly flag required")
        try:
            self.root = safe_path(root)
        except (ValueError, OSError) as exc:
            raise ContractError("Unsafe artifact root") from exc
        self.readonly = readonly
        require(self.root.is_dir(), "Existing store required")
        require(parse(_read(self.root / "STORE.json", limit=1024)) == STORE_RECORD, "Foreign store")
        self._check_root()

    @classmethod
    def create(cls, root):
        target = safe_path(root)
        require(
            not target.exists() and target.parent.is_dir(),
            "Fresh store with existing parent required",
        )
        target.mkdir()
        for kind in MANIFEST_NAMES:
            (target / kind).mkdir()
        (target / ".staging").mkdir()
        _write(target / ".writer.lock", b"t9cpu-v2\n")
        _write(target / "STORE.json", canonical(STORE_RECORD))
        for path in [
            *(target / k for k in MANIFEST_NAMES),
            target / ".staging",
            target,
            target.parent,
        ]:
            _sync_dir(path)
        return cls(target, readonly=False)

    def _check_root(self):
        require(
            {p.name for p in self.root.iterdir()}
            == {*MANIFEST_NAMES, ".staging", ".writer.lock", "STORE.json"},
            "Unexpected store entries",
        )
        for name in (*MANIFEST_NAMES, ".staging"):
            require(
                stat.S_ISDIR((self.root / name).lstat().st_mode), "Real artifact directory required"
            )
        for name in ("STORE.json", ".writer.lock"):
            require(stat.S_ISREG((self.root / name).lstat().st_mode), "Real store file required")

    @contextmanager
    def _writer(self):
        require(not self.readonly, "Readonly store cannot publish")
        self._check_root()
        with regular_handle(self.root / ".writer.lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def load(self, kind, ref):
        self._check_root()
        require(type(kind) is str and kind in MANIFEST_NAMES, "Unknown object kind")
        ref = _owned_ref(ref)
        folder = self.root / kind / ref["object_id"]
        return self._load_folder(kind, ref, folder)

    def _load_folder(self, kind, ref, folder):
        require(folder.is_dir() and not folder.is_symlink(), "Missing immutable object")
        manifest_path = folder / MANIFEST_NAMES[kind]
        raw = _read(manifest_path, {"bytes": ref["bytes"], "sha256": ref["sha256"]})
        require(object_ref(kind, raw) == ref, "Wrong domain or object identity")
        value = validate_manifest(kind, parse(raw))
        require(canonical(value) == raw, "Noncanonical manifest bytes")
        leaves = leaf_refs(kind, value)
        require(
            {p.name for p in folder.iterdir()} == {*leaves, MANIFEST_NAMES[kind]},
            "Unexpected bundle entries",
        )
        for name, expected in leaves.items():
            _read(folder / name, expected, expected["bytes"])
        return value

    def validate_graph(self, kind, ref):
        """Check every transitive identity and lineage, including externally supplied stores."""
        ref = _owned_ref(ref)
        visited, visiting = set(), set()

        def visit(target, reference, depth):
            require(depth <= 32 and len(visited) + len(visiting) < 64, "Artifact graph bound")
            validate_ref(reference, object_ref=True)
            key = (target, reference["object_id"])
            require(key not in visiting, "Artifact cycle")
            if key in visited:
                return
            value = self.load(target, reference)
            visiting.add(key)
            for child_kind, child_ref in external_refs(target, value):
                visit(child_kind, child_ref, depth + 1)
            self._validate_links(target, value)
            visiting.remove(key)
            visited.add(key)

        visit(kind, ref, 0)
        return self.load(kind, ref)

    def read_leaf(self, kind, ref, name):
        ref = _owned_ref(ref)
        value = self.load(kind, ref)
        leaves = leaf_refs(kind, value)
        require(type(name) is str and name in leaves, "Leaf filename not allowed")
        return _read(
            self.root / kind / ref["object_id"] / name, leaves[name], leaves[name]["bytes"]
        )

    def _validate_links(self, kind, value):
        for target, ref in external_refs(kind, value):
            linked = self.load(target, ref)
            require(linked["run_id"] == value["run_id"], "Foreign run link")
        if kind == "checkpoint":
            if value["produced_by"] is None:
                return
            producer = value["produced_by"]
            intent = self.load("step_intent", producer["step_intent"])
            prepared = self.load("prepared_update", producer["prepared_update"])
            parent = self.load("checkpoint", intent["parent_checkpoint"])
            require(
                intent["prepared_update"] == producer["prepared_update"],
                "Checkpoint producer mismatch",
            )
            require(
                producer["reward_vector_sha256"] == intent["reward_vector"]["sha256"],
                "Checkpoint reward mismatch",
            )
            require(
                value["logical_step"]
                == intent["logical_next_step"]
                == prepared["logical_next_step"],
                "Checkpoint step mismatch",
            )
            for key in ("frozen_base_tensor_sha256", "reference_tensor_sha256"):
                require(value[key] == parent[key], "Frozen tensor declaration changed")
            require(
                value["files"]["config.json"] == parent["files"]["config.json"],
                "Checkpoint config changed",
            )
            return
        parent = self.load("checkpoint", value["parent_checkpoint"])
        require(parent["logical_step"] < 3, "Completed update budget")
        if kind == "rollout_core":
            require(
                value["policy_snapshot_sha256"] == parent["policy_snapshot_sha256"],
                "Foreign rollout policy",
            )
            require(
                value["config_sha256"] == parent["files"]["config.json"]["sha256"],
                "Foreign rollout config",
            )
            return
        if kind == "prepared_update":
            core = self.load("rollout_core", value["rollout_core"])
            require(
                core["parent_checkpoint"] == value["parent_checkpoint"]
                and core["update_id"] == value["update_id"],
                "Prepared/core lineage mismatch",
            )
            require(
                core["policy_snapshot_sha256"]
                == value["policy_snapshot_sha256"]
                == parent["policy_snapshot_sha256"],
                "Prepared policy mismatch",
            )
            require(
                value["logical_next_step"] == parent["logical_step"] + 1, "Prepared step mismatch"
            )
            return
        prepared = self.load("prepared_update", value["prepared_update"])
        require(
            prepared["parent_checkpoint"] == value["parent_checkpoint"]
            and prepared["update_id"] == value["update_id"],
            "Intent/commit lineage mismatch",
        )
        if kind == "step_intent":
            require(
                value["logical_next_step"] == prepared["logical_next_step"], "Intent step mismatch"
            )
            return
        intent = self.load("step_intent", value["step_intent"])
        post = self.load("checkpoint", value["post_checkpoint"])
        require(
            intent["prepared_update"] == value["prepared_update"]
            and intent["parent_checkpoint"] == value["parent_checkpoint"],
            "Commit intent mismatch",
        )
        require(
            intent["update_id"] == value["update_id"]
            and value["rollout_core"] == prepared["rollout_core"],
            "Commit originals mismatch",
        )
        require(
            value["logical_step"]
            == parent["logical_step"] + 1
            == post["logical_step"]
            == intent["logical_next_step"],
            "Commit position mismatch",
        )
        require(value["reward_vector"] == intent["reward_vector"], "Commit reward mismatch")
        require(
            value["g4_snapshot_sha256"] == prepared["g4_snapshot"]["sha256"]
            and value["g4_expectation_sha256"] == prepared["g4_expectation"]["sha256"],
            "Commit snapshot mismatch",
        )
        require(
            value["committed_cursor_sha256"] == post["files"]["cursor.json"]["sha256"],
            "Commit cursor mismatch",
        )
        require(
            post["produced_by"]
            == {
                "prepared_update": value["prepared_update"],
                "step_intent": value["step_intent"],
                "reward_vector_sha256": value["reward_vector"]["sha256"],
            },
            "Commit post producer mismatch",
        )

    def publish(self, kind, manifest, files, *, fault=None):
        require(not self.readonly, "Readonly store cannot publish")
        require(type(files) is dict, "Payload dictionary required")
        files = files.copy()
        value = validate_manifest(kind, manifest)
        require(
            type(files) is dict and set(files) == set(leaf_refs(kind, value)),
            "Exact byte payload required",
        )
        for name, ref in leaf_refs(kind, value).items():
            require(
                type(files[name]) is bytes and file_ref(files[name]) == ref,
                "Payload byte identity mismatch",
            )
        raw = canonical(value)
        ref = object_ref(kind, raw)
        with self._writer():
            for target, linked_ref in external_refs(kind, value):
                self.validate_graph(target, linked_ref)
            self._validate_links(kind, value)
            if kind == "commit":
                self._check_commit_conflicts(value, ref)
            final = self.root / kind / ref["object_id"]
            if final.exists() or final.is_symlink():
                require(self.load(kind, ref) == value, "Existing object conflict")
                return ref
            stage = self.root / ".staging" / (kind + "-" + secrets.token_hex(16))
            stage.mkdir()
            for name in sorted(files):
                _write(stage / name, files[name])
            if fault is not None:
                fault("before_manifest")
            _write(stage / MANIFEST_NAMES[kind], raw)
            _sync_dir(stage)
            if fault is not None:
                fault("before_publish")
            require(self._load_folder(kind, ref, stage) == value, "Staged identity mismatch")
            os.rename(stage, final)
            _sync_dir(self.root / kind)
            _sync_dir(self.root / ".staging")
            if fault is not None:
                fault("after_publish")
            require(self.load(kind, ref) == value, "Post-publication identity mismatch")
        return ref

    def _commits(self):
        results = []
        for folder in sorted((self.root / "commit").iterdir()):
            require(folder.is_dir() and not folder.is_symlink(), "Unexpected commit entry")
            raw = _read(folder / MANIFEST_NAMES["commit"])
            ref = object_ref("commit", raw)
            require(folder.name == ref["object_id"], "Commit directory identity mismatch")
            results.append((ref, self.load("commit", ref)))
        return results

    def _check_commit_conflicts(self, value, ref):
        commits = self._commits()
        for other_ref, other in commits:
            require(other["run_id"] == value["run_id"], "One run per artifact store")
            if other_ref == ref:
                continue
            require(
                other["parent_checkpoint"] != value["parent_checkpoint"],
                "Conflicting committed child",
            )
            require(
                (other["run_id"], other["update_id"]) != (value["run_id"], value["update_id"]),
                "Conflicting committed update",
            )
        if not commits:
            require(value["logical_step"] == 1, "Missing committed predecessor")
            return
        first = [other for _, other in commits if other["logical_step"] == 1]
        require(len(first) == 1, "Committed genesis ambiguity")
        chain = self.inspect_chain(first[0]["parent_checkpoint"])
        if any(other_ref == ref for other_ref, _ in commits):
            return
        require(
            chain["checkpoint"] == value["parent_checkpoint"]
            and chain["logical_step"] + 1 == value["logical_step"],
            "Missing committed predecessor",
        )

    def inspect_chain(self, genesis):
        genesis = _owned_ref(genesis)
        parent = self.load("checkpoint", genesis)
        require(
            parent["logical_step"] == 0 and parent["produced_by"] is None,
            "Explicit genesis required",
        )
        commits, chain, current = self._commits(), [], genesis
        require(len(commits) <= 3, "Commit count bound")
        require(
            len({(v["run_id"], v["update_id"]) for _, v in commits}) == len(commits),
            "Repeated logical update identity",
        )
        remaining = list(commits)
        while remaining:
            next_items = [
                (ref, value) for ref, value in remaining if value["parent_checkpoint"] == current
            ]
            require(len(next_items) == 1, "Ambiguous or disconnected committed chain")
            ref, value = next_items[0]
            self.validate_graph("commit", ref)
            require(value["logical_step"] == len(chain) + 1, "Chain position mismatch")
            chain.append(ref)
            current = value["post_checkpoint"]
            remaining.remove((ref, value))
        return {
            "genesis": genesis,
            "commits": chain,
            "checkpoint": current,
            "logical_step": len(chain),
        }
