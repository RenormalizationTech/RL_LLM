"""Local opaque storage tests; dummy safetensors names never imply valid tensors."""

import copy
import hashlib
import multiprocessing
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest

from tests.test_t9_cpu_recovery_contracts import checkpoint
from tools.t9_cpu_recovery import contracts as c
from tools.t9_cpu_recovery.artifacts import ArtifactStore


def make_update(store, parent, update_id="update-1", commit=True):
    parent_value = store.load("checkpoint", parent)
    step = parent_value["logical_step"] + 1
    core_files = {name: b"opaque rollout fixture" for name in c.ROLLOUT_FILES}
    core = dict(
        schema_version=2,
        kind="rollout_core",
        run_id="software-only",
        update_id=update_id,
        parent_checkpoint=parent,
        policy_snapshot_sha256=parent_value["policy_snapshot_sha256"],
        config_sha256=parent_value["files"]["config.json"]["sha256"],
        tokenizer_sha256=c.sha(b"dummy-tokenizer"),
        source_sha256=c.sha(b"dummy-source"),
        generation_mode="scripted",
        K=1,
        G=4,
        files={name: c.file_ref(raw) for name, raw in core_files.items()},
    )
    core_ref = store.publish("rollout_core", core, core_files)
    prepared_files = {
        "g4-snapshot.json": b"NOT A REAL G4 SNAPSHOT",
        "g4-expectation.json": b"NOT A REAL G4 EXPECTATION",
    }
    prepared = dict(
        schema_version=2,
        kind="prepared_update",
        run_id="software-only",
        update_id=update_id,
        parent_checkpoint=parent,
        rollout_core=core_ref,
        g4_snapshot=c.file_ref(prepared_files["g4-snapshot.json"]),
        g4_expectation=c.file_ref(prepared_files["g4-expectation.json"]),
        batch_sha256=c.sha(b"dummy-batch"),
        policy_snapshot_sha256=parent_value["policy_snapshot_sha256"],
        logical_next_step=step,
    )
    prepared_ref = store.publish("prepared_update", prepared, prepared_files)
    reward_bytes = b"NOT A REAL G4 REWARD VECTOR"
    intent = dict(
        schema_version=2,
        kind="step_intent",
        run_id="software-only",
        update_id=update_id,
        parent_checkpoint=parent,
        prepared_update=prepared_ref,
        reward_vector=c.file_ref(reward_bytes),
        logical_next_step=step,
    )
    intent_ref = store.publish("step_intent", intent, {"reward-vector.json": reward_bytes})
    post, post_files = checkpoint(
        step,
        dict(
            prepared_update=prepared_ref,
            step_intent=intent_ref,
            reward_vector_sha256=c.sha(reward_bytes),
        ),
    )
    post_ref = store.publish("checkpoint", post, post_files)
    commit_value = dict(
        schema_version=2,
        kind="commit",
        run_id="software-only",
        update_id=update_id,
        parent_checkpoint=parent,
        post_checkpoint=post_ref,
        rollout_core=core_ref,
        prepared_update=prepared_ref,
        g4_snapshot_sha256=prepared["g4_snapshot"]["sha256"],
        g4_expectation_sha256=prepared["g4_expectation"]["sha256"],
        reward_vector=intent["reward_vector"],
        step_intent=intent_ref,
        logical_step=step,
        committed_cursor_sha256=post["files"]["cursor.json"]["sha256"],
    )
    commit_ref = store.publish("commit", commit_value, {}) if commit else None
    return post_ref, commit_value, commit_ref


def start(tmp_path):
    store = ArtifactStore.create(tmp_path / "store")
    value, files = checkpoint()
    return store, store.publish("checkpoint", value, files)


def tree(root):
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file()
    }


def test_opaque_chain_replay_and_readonly_no_mutation(tmp_path):
    store, genesis = start(tmp_path)
    parent = genesis
    for i in range(3):
        parent, _, _ = make_update(store, parent, "update-" + str(i + 1))
    before = tree(store.root)
    reader = ArtifactStore(store.root)
    chain = reader.inspect_chain(genesis)
    assert chain["checkpoint"] == parent and chain["logical_step"] == 3
    assert tree(store.root) == before
    with pytest.raises(c.ContractError):
        reader.publish("commit", {}, {})
    assert tree(store.root) == before


def test_missing_readonly_store_creates_nothing(tmp_path):
    with pytest.raises(c.ContractError):
        ArtifactStore(tmp_path / "missing")
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize("point", ["before_manifest", "before_publish", "after_publish"])
def test_publication_failure_has_clear_immutable_boundary(tmp_path, point):
    store = ArtifactStore.create(tmp_path / "store")
    value, files = checkpoint()
    ref = c.object_ref("checkpoint", c.canonical(value))

    def fail(name):
        if name == point:
            raise RuntimeError("Deterministic storage fault")

    with pytest.raises(RuntimeError):
        store.publish("checkpoint", value, files, fault=fail)
    if point == "after_publish":
        assert store.load("checkpoint", ref) == value
        before = tree(store.root)
        assert store.publish("checkpoint", value, files) == ref
        assert tree(store.root) == before
    else:
        with pytest.raises(c.ContractError):
            store.load("checkpoint", ref)
        assert list((store.root / ".staging").iterdir())
        assert not list((store.root / "checkpoint").iterdir())


def test_tampering_and_extra_entries_fail_closed(tmp_path):
    store, genesis = start(tmp_path)
    folder = store.root / "checkpoint" / genesis["object_id"]
    leaf = folder / "base.safetensors"
    original = leaf.read_bytes()
    leaf.write_bytes(b"MUTATED")
    with pytest.raises(c.ContractError):
        store.load("checkpoint", genesis)
    leaf.write_bytes(original)
    (folder / "unexpected").write_bytes(b"state")
    with pytest.raises(c.ContractError):
        store.load("checkpoint", genesis)


def test_symlink_leaf_and_kind_directory_rejected(tmp_path):
    store, genesis = start(tmp_path)
    folder = store.root / "checkpoint" / genesis["object_id"]
    leaf = folder / "cursor.json"
    leaf.unlink()
    leaf.symlink_to(folder / "config.json")
    with pytest.raises(c.ContractError):
        store.load("checkpoint", genesis)
    os.rename(store.root / "commit", store.root / "commit-old")
    (store.root / "commit").symlink_to(store.root / "commit-old", target_is_directory=True)
    with pytest.raises(c.ContractError):
        store.load("checkpoint", genesis)


def test_committed_update_conflicts_and_missing_predecessor(tmp_path):
    store, genesis = start(tmp_path)
    post, value, commit_ref = make_update(store, genesis)
    assert store.publish("commit", value, {}) == commit_ref
    changed = copy.deepcopy(value)
    changed["update_id"] = "foreign-update"
    with pytest.raises(c.ContractError):
        store.publish("commit", changed, {})
    alternate = copy.deepcopy(value)
    alternate["committed_cursor_sha256"] = c.sha(b"not-the-cursor")
    with pytest.raises(c.ContractError):
        store.publish("commit", alternate, {})
    assert store.inspect_chain(genesis)["checkpoint"] == post


def test_uncommitted_post_is_not_a_committed_parent(tmp_path):
    store, genesis = start(tmp_path)
    post, _, _ = make_update(store, genesis, commit=False)
    with pytest.raises(c.ContractError, match="predecessor"):
        make_update(store, post, "update-2")
    assert store.inspect_chain(genesis)["logical_step"] == 0


def test_wrong_payload_never_becomes_staged(tmp_path):
    store = ArtifactStore.create(tmp_path / "store")
    value, files = checkpoint()
    files["rng.json"] = b"changed"
    with pytest.raises(c.ContractError):
        store.publish("checkpoint", value, files)
    assert not list((store.root / ".staging").iterdir())


def test_transitive_identity_is_not_authenticated_by_local_hashes(tmp_path):
    store, genesis = start(tmp_path)
    _, commit_value, _ = make_update(store, genesis)
    core_ref = commit_value["rollout_core"]
    value = store.load("rollout_core", core_ref)
    leaves = {
        name: store.read_leaf("rollout_core", core_ref, name)
        for name in c.leaf_refs("rollout_core", value)
    }
    value["config_sha256"] = c.sha(b"foreign-but-well-formed-config")
    raw = c.canonical(value)
    forged = c.object_ref("rollout_core", raw)
    folder = store.root / "rollout_core" / forged["object_id"]
    folder.mkdir()
    for name, data in leaves.items():
        (folder / name).write_bytes(data)
    (folder / "rollout-core.json").write_bytes(raw)
    # A local blob/hash check alone is deliberately not lineage authority.
    assert store.load("rollout_core", forged) == value
    with pytest.raises(c.ContractError, match="config"):
        store.validate_graph("rollout_core", forged)


def _race_update(root, genesis, update_id, queue):
    try:
        store = ArtifactStore(root, readonly=False)
        make_update(store, genesis, update_id)
        queue.put("committed")
    except c.ContractError:
        queue.put("blocked")
    except BaseException as exc:
        queue.put(type(exc).__name__)


def test_two_processes_cannot_commit_two_children(tmp_path):
    store, genesis = start(tmp_path)
    ctx = multiprocessing.get_context("fork")
    queue = ctx.Queue()
    processes = [
        ctx.Process(target=_race_update, args=(str(store.root), genesis, uid, queue))
        for uid in ("race-a", "race-b")
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(15)
            assert process.exitcode == 0
        assert sorted(queue.get(timeout=2) for _ in processes) == ["blocked", "committed"]
        assert store.inspect_chain(genesis)["logical_step"] == 1
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
            process.join()
        queue.close()


@pytest.mark.parametrize(
    "mutation", ["payload_value", "payload_keys", "manifest", "nested_manifest"]
)
def test_caller_mutation_during_lock_wait_cannot_poison_final(tmp_path, monkeypatch, mutation):
    store = ArtifactStore.create(tmp_path / "store")
    value, files = checkpoint()
    original_value, original_files = copy.deepcopy(value), files.copy()
    entered, release = threading.Event(), threading.Event()
    original_writer = store._writer

    @contextmanager
    def gated_writer():
        entered.set()
        assert release.wait(5)
        with original_writer():
            yield

    monkeypatch.setattr(store, "_writer", gated_writer)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(store.publish, "checkpoint", value, files)
        try:
            assert entered.wait(5)
            if mutation == "payload_value":
                files["rng.json"] = b"CHANGED WHILE WAITING"
            elif mutation == "payload_keys":
                files["unexpected-private-file"] = b"DO NOT COPY"
            elif mutation == "manifest":
                value["unexpected"] = "late unvalidated field"
            else:
                value["files"]["rng.json"]["sha256"] = c.sha(b"foreign")
        finally:
            release.set()
        ref = future.result(timeout=5)
    assert store.load("checkpoint", ref) == original_value
    assert store.publish("checkpoint", original_value, original_files) == ref


def test_staged_corruption_is_rejected_before_final_rename(tmp_path):
    store = ArtifactStore.create(tmp_path / "store")
    value, files = checkpoint()

    def corrupt(point):
        if point == "before_publish":
            stage = next((store.root / ".staging").iterdir())
            (stage / "rng.json").write_bytes(b"CORRUPTED AFTER WRITE")

    with pytest.raises(c.ContractError):
        store.publish("checkpoint", value, files, fault=corrupt)
    assert not list((store.root / "checkpoint").iterdir())
    assert list((store.root / ".staging").iterdir())


def test_imported_chain_with_reused_update_id_rejected(tmp_path):
    store, genesis = start(tmp_path)
    post, _, _ = make_update(store, genesis, "reused-id")
    _, repeated, _ = make_update(store, post, "reused-id", commit=False)
    raw = c.canonical(repeated)
    ref = c.object_ref("commit", raw)
    folder = store.root / "commit" / ref["object_id"]
    folder.mkdir()
    (folder / "commit.json").write_bytes(raw)
    with pytest.raises(c.ContractError, match="Repeated logical update"):
        store.inspect_chain(genesis)
