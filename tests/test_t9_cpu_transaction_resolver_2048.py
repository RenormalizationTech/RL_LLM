"""Frozen19 semantic routing and one-use lifecycle, with ALL proof/runtime bodies mocked.

These abstract graph copies test routing, not StageC enrolled fixtures or G4 authority.
Temporary-FD custody tests are actual stdlib checks, with no database operations.
"""

import copy
import dataclasses
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.test_t9_cpu_controller_contracts_2048 import (
    ROOT,
    TEMPLATES,
    controller,
    install_live_guards,
    read_template,
)
from tests.test_t9_cpu_g4_readonly_proof_2048 import stage_a_work
from tests.test_t9_cpu_transaction_contracts_2048 import fixture
from tools.t9_cpu_recovery import controller_contracts_2048 as c
from tools.t9_cpu_recovery import g4_readonly_proof_2048 as proof
from tools.t9_cpu_recovery import transaction_resolver_2048 as t
from tools.t9_cpu_recovery.contracts import MANIFEST_NAMES, canonical, file_ref, object_ref
from tools.t9_cpu_recovery.transaction_contracts_2048 import (
    GenerationIntentBytes2048,
    InspectionInventory2048,
    NodeBytes2048,
    projection_sha256,
    ref_tuple,
)

CASE_IDS = tuple(p.stem for p in sorted(TEMPLATES.glob("T*.json")))


@pytest.fixture
def no_live(monkeypatch):
    hits = install_live_guards(monkeypatch)
    yield True
    assert hits == [], "forbidden real entrypoint attempted"


def expectation(path, present=True):
    path = Path(path)

    def ident(p):
        s = p.stat(follow_symlinks=False)
        return c.FileIdentity(
            s.st_dev, s.st_ino, "directory" if p.is_dir() else "regular", s.st_nlink
        )

    chain = tuple(c.AncestorIdentity(str(p), ident(p)) for p in reversed(path.parents))
    return c.PathExpectation(
        str(path),
        "present" if present else "absent",
        ident(path) if present else None,
        ident(path.parent),
        chain,
    )


def custody_fixture(tmp_path, cc):
    root = tmp_path / "owned"
    root.mkdir()
    for d in ["managed", "runtime", "store", "protected"]:
        (root / d).mkdir()
    (root / "runtime/python").write_bytes(b"unit file only, never an interpreter")
    for kind in (*MANIFEST_NAMES, ".staging"):
        (root / "store" / kind).mkdir()
    (root / "store/.writer.lock").write_bytes(b"t9cpu-v2\n")
    (root / "store/STORE.json").write_bytes(canonical(t.STORE_RECORD))
    dbs = []
    for role in ["ledger", "cache"]:
        path = root / "managed" / (role + ".sqlite")
        dbs.append(
            c.ManagedDatabaseLocation(
                role,
                expectation(path, False),
                tuple(path.name + x for x in ("-wal", "-shm", "-journal")),
            )
        )
    return c.CustodyContext(
        c.digest("controller", cc.record()),
        c.digest("runtime", {}),
        expectation(root / "managed"),
        expectation(root / "runtime"),
        expectation(root / "runtime/python"),
        expectation(root / "store"),
        expectation(root / "store/.writer.lock"),
        (expectation(root / "protected"), expectation(root / "store")),
        tuple(dbs),
        c.AttemptLocation(expectation(root / "attempt", False), ()),
    )


def abstract_graph(case):
    """Independent old24 raw leaves plus fixed semantic graph shape; not actual setup."""
    cc, stage_nodes, _ = stage_a_work(case["profile"])
    _, old, _ = fixture("P10_structural_terminal3")
    catalog = {"C0": stage_nodes[0]}
    old_nodes = {}
    for n in old.published_nodes:
        v = json.loads(n.manifest_raw)
        key = (
            ("C" + str(v["logical_step"]))
            if n.kind == "checkpoint"
            else {"rollout_core": "R", "prepared_update": "P", "step_intent": "I", "commit": "M"}[
                n.kind
            ]
            + v["update_id"][-1]
        )
        old_nodes[key] = n
    vector = (
        ROOT / "artifacts/t9-cpu-recovery/c1-native-trainer-v4/update1-G4-vector.json"
    ).read_bytes()
    for i in range(1, 4):
        for letter, kind in [
            ("R", "rollout_core"),
            ("P", "prepared_update"),
            ("I", "step_intent"),
            ("C", "checkpoint"),
            ("M", "commit"),
        ]:
            original = stage_nodes[1] if letter == "R" and i == 1 else old_nodes[letter + str(i)]
            value = json.loads(original.manifest_raw)
            if "parent_checkpoint" in value:
                value["parent_checkpoint"] = object_ref(
                    "checkpoint", catalog["C" + str(i - 1)].manifest_raw
                )
            for key, prefix in [
                ("rollout_core", "R"),
                ("prepared_update", "P"),
                ("step_intent", "I"),
                ("post_checkpoint", "C"),
            ]:
                if key in value:
                    value[key] = object_ref(
                        {
                            "R": "rollout_core",
                            "P": "prepared_update",
                            "I": "step_intent",
                            "C": "checkpoint",
                        }[prefix],
                        catalog[prefix + str(i)].manifest_raw,
                    )
            raw = canonical(value)
            catalog[letter + str(i)] = NodeBytes2048(
                kind, ref_tuple(object_ref(kind, raw)), raw, original.leaves
            )
    dag = case["source_recipe"]["DAG"]
    generation = (
        None
        if dag["active_intent"] is None
        else GenerationIntentBytes2048(
            canonical(
                dict(update_id="t1a-fixture-v1.u" + str(dag["active_intent"]["update_index"]))
            ),
            b"unit mock rng",
        )
    )
    partial = () if not dag["partials"] else (("completions.json", b"unit mock partial"),)
    selected = tuple(
        sorted((catalog[k] for k in dag["select_nodes"]), key=lambda n: (n.kind, n.manifest_ref[2]))
    )
    return cc, InspectionInventory2048(selected, generation, partial), catalog, vector


def install_case(monkeypatch, tmp_path, case_id):
    case = read_template(case_id)
    cc, inv, catalog, vector = abstract_graph(case)
    custody = custody_fixture(tmp_path, cc)
    runtime = object.__new__(c.RuntimeInputCarrier)
    object.__setattr__(runtime, "runtime_wire", b"{}")
    object.__setattr__(runtime, "artifacts", ())
    monkeypatch.setattr(c, "owned_runtime", lambda value: runtime)
    monkeypatch.setattr(t, "_runtime", Mock(return_value=set()))
    snap = t._Snapshot(inv, ())
    captures = Mock(return_value=snap)
    monkeypatch.setattr(t, "_capture", captures)
    monkeypatch.setattr(t, "_managed_guards", Mock())
    # Only independent pure inspector observations are modeled, never a resolver return.
    static_state = (
        "STOP_INCOMPLETE_GENERATION"
        if case_id.startswith(("TB01", "TB02"))
        else "NEEDS_PREPARATION"
        if case_id == "TB03_core_without_preparation"
        else "NEEDS_PROOF_T1B"
    )
    ih = projection_sha256("inventory", inv.to_wire())
    monkeypatch.setattr(
        t,
        "inspect_transaction_bytes2048",
        Mock(
            return_value=(
                SimpleNamespace(status=static_state),
                SimpleNamespace(inventory_sha256=ih),
            )
        ),
    )

    def reconstruct(controller, nodes, prepared, committed):
        if case_id == "TB04_forged_opaque_preparation":
            raise proof.ProofProblem("INTEGRITY_ERROR", "CANONICAL_MISMATCH", "reconstruction")
        v = json.loads(prepared.manifest_raw)
        i = v["logical_next_step"]
        intent = (
            catalog["I" + str(i)]
            if "I" + str(i) in case["source_recipe"]["DAG"]["select_nodes"]
            else None
        )
        o = dict(
            kind="committed" if committed else "current_prepared",
            update_index=i,
            update_id=v["update_id"],
            parent_checkpoint_ref=v["parent_checkpoint"],
            prepared_update_ref=object_ref("prepared_update", prepared.manifest_raw),
            rollout_core_ref=v["rollout_core"],
            snapshot_raw_ref=v["g4_snapshot"],
            expectation_raw_ref=v["g4_expectation"],
            step_intent_ref=None
            if intent is None
            else object_ref("step_intent", intent.manifest_raw),
            declared_vector_raw_ref=None if intent is None else file_ref(vector),
        )
        return proof.Work(canonical(o), object(), object(), None if intent is None else vector)

    monkeypatch.setattr(proof, "reconstruct", Mock(side_effect=reconstruct))

    def phase(works, custody, budget):
        if case_id in [
            "TB11_forged_earlier_vector_valid_final",
            "TB12_corrupt_sealed_cardinality",
            "TB14_corrupt_cached_winning_proof",
        ]:
            raise proof.ProofProblem("INTEGRITY_ERROR", "PROOF_INTEGRITY")
        if case_id == "TB05_absent_managed_ledger":
            return proof.PhaseResult(
                canonical([]), (), "NEEDS_G4_PREPARATION", "CURRENT_LEDGER_MISSING"
            )
        if case_id == "TB06_absent_update_existing_ledger":
            return proof.PhaseResult(
                canonical([]), (), "NEEDS_G4_PREPARATION", "CURRENT_UPDATE_MISSING"
            )
        if case_id in ["TB07_unsealed_current", "TB15_uncertain_unsealed_no_retry"]:
            return proof.PhaseResult(canonical([]), (), "WAIT_PROOF", "READONLY_UNSEALED")
        if case_id == "TB13_last_slot_format_unavailable_K2":
            raise proof.ProofProblem("WAIT_PROOF", "PROOF_UNAVAILABLE")
        return proof.PhaseResult(
            canonical(
                [
                    dict(
                        obligation=w.obligation(),
                        actual_vector_raw_ref=file_ref(vector),
                        state="sealed_verified",
                    )
                    for w in works
                ]
            ),
            tuple((w.obligation()["update_id"], vector) for w in works),
        )

    checker = Mock(side_effect=phase)
    monkeypatch.setattr(proof, "check_phase", checker)
    resolver = t.Resolver.open(controller_inputs=cc, runtime_inputs=runtime, custody=custody)
    assert type(resolver) is t.Resolver
    return resolver, case, checker, captures


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_all19_independent_semantic_classifications(case_id, tmp_path, monkeypatch, no_live):
    resolver, case, checker, _ = install_case(monkeypatch, tmp_path, case_id)
    result = resolver.resolve()
    v = result.view.to_wire()
    expected = case["view_template"]
    for k in [
        "status",
        "reason",
        "tip_logical_step",
        "current_update_index",
        "byte_plan_available",
        "failure",
        "native_restore_authorized",
        "training_authorized",
    ]:
        if k != "failure":
            assert v[k] == expected[k], (case_id, k)
        else:
            assert (v[k] is None) == (expected[k] is None)
    assert (result.permit is not None) == case["permit_expected"]
    assert checker.call_count == case["resolve_ceilings"]["proof_phase_max"]
    if result.permit:
        got = resolver.consume(result.permit)
        assert type(got) is c.PrivateBytePlan
        p = got.to_wire()
        gold = case["selected_private_byte_plan_template"]
        assert (
            p["action"] == gold["action"] and p["proof_receipt"]["observation_phase"] == "consume"
        )
        assert [x["name"] for x in p["checkpoint_leaf_bytes"]] == gold[
            "checkpoint_exact_leaf_names"
        ]
        assert [x["name"] for x in p["original_leaf_bytes"]] == gold["original_exact_leaf_names"]
        with pytest.raises(c.ControllerContractError, match="resolver_consumed"):
            resolver.resolve()
    resolver.close()
    resolver.close()


def test_cached_resolve_burn_replay_and_foreign_handles(tmp_path, monkeypatch, no_live):
    resolver, _, checker, _ = install_case(monkeypatch, tmp_path, "TB08_sealed_format_zeros")
    result = resolver.resolve()
    assert resolver.resolve().permit is result.permit
    assert checker.call_count == 1
    with pytest.raises(c.PermitContractError, match="permit_type"):
        resolver.consume({})
    fake = object.__new__(t.RestorePermit)
    with pytest.raises(c.PermitContractError, match="permit_unregistered"):
        resolver.consume(fake)
    other = t.Resolver(
        t._ISSUER,
        resolver._controller,
        resolver._runtime,
        resolver._custody,
        t._Budget(t.time.monotonic_ns()),
    )
    with pytest.raises(c.PermitContractError, match="permit_foreign"):
        other.consume(result.permit)
    for clone in [copy.copy, copy.deepcopy]:
        with pytest.raises(c.PermitContractError):
            clone(result.permit)
    assert type(resolver.consume(result.permit)) is c.PrivateBytePlan
    assert checker.call_count == 2
    with pytest.raises(c.PermitContractError, match="resolver_consumed"):
        resolver.consume(result.permit)
    resolver.close()
    with pytest.raises(c.ControllerContractError, match="resolver_closed"):
        resolver.resolve()


def test_cached_expiry_retires_without_second_phase(tmp_path, monkeypatch, no_live):
    resolver, _, checker, _ = install_case(monkeypatch, tmp_path, "TB08_sealed_format_zeros")
    result = resolver.resolve()
    resolver._budget.started -= c.WALL_NS + 1
    failed = resolver.resolve()
    assert failed.permit is None and failed.view.status == "UNAVAILABLE"
    assert failed.view.to_wire()["reason"] == "DEADLINE" and checker.call_count == 1
    with pytest.raises(c.PermitContractError, match="permit_retired"):
        resolver.consume(result.permit)


def test_failed_valid_consume_burns_before_deadline(tmp_path, monkeypatch, no_live):
    resolver, _, checker, _ = install_case(monkeypatch, tmp_path, "TB08_sealed_format_zeros")
    result = resolver.resolve()
    resolver._budget.started -= c.WALL_NS + 1
    failed = resolver.consume(result.permit)
    assert type(failed) is c.ResolutionFailure and failed.to_wire()["reason"] == "DEADLINE"
    assert checker.call_count == 1
    with pytest.raises(c.ControllerContractError, match="resolver_consumed"):
        resolver.resolve()


def test_close_busy_and_two_consumers_have_one_owner(tmp_path, monkeypatch, no_live):
    resolver, _, checker, _ = install_case(monkeypatch, tmp_path, "TB08_sealed_format_zeros")
    permit = resolver.resolve().permit
    entered = threading.Event()
    release = threading.Event()
    original = checker.side_effect

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    checker.side_effect = blocked
    result = []
    thread = threading.Thread(target=lambda: result.append(resolver.consume(permit)))
    thread.start()
    assert entered.wait(5)
    for fn in [resolver.resolve, resolver.close, lambda: resolver.consume(permit)]:
        with pytest.raises(c.ControllerContractError, match="resolver_busy"):
            fn()
    release.set()
    thread.join(5)
    assert not thread.is_alive()
    assert checker.call_count == 2 and type(result[0]) is c.PrivateBytePlan
    resolver.close()


def test_pid_and_public_view_alias_never_authorize(tmp_path, monkeypatch, no_live):
    resolver, _, checker, _ = install_case(monkeypatch, tmp_path, "TB08_sealed_format_zeros")
    result = resolver.resolve()
    object.__setattr__(result.view, "raw", b"bad")
    assert resolver.resolve().view.status == "REPLAY_SAVED_ORIGINALS"
    resolver._pid -= 1
    with pytest.raises(c.ControllerContractError, match="wrong_process"):
        resolver.resolve()
    assert checker.call_count == 1


def test_final_expiry_after_second_mock_proof_has_no_bytes(tmp_path, monkeypatch, no_live):
    resolver, _, checker, capture = install_case(monkeypatch, tmp_path, "TB08_sealed_format_zeros")
    result = resolver.resolve()
    original = checker.side_effect

    def late(*args):
        answer = original(*args)
        resolver._budget.started -= c.WALL_NS + 1
        return answer

    checker.side_effect = late
    answer = resolver.consume(result.permit)
    assert type(answer) is c.ResolutionFailure and answer.to_wire()["reason"] == "DEADLINE"
    assert checker.call_count == 2
    assert resolver._decision is None


def test_actual_private_tempdir_snapshot_and_symlink_rejection(tmp_path, no_live):
    cc = controller()
    custody = custody_fixture(tmp_path, cc)
    _, inv, _ = fixture("P00_genesis")
    root = Path(custody.store_root.absolute_path)
    for n in inv.published_nodes:
        directory = root / n.kind / n.manifest_ref[2]
        directory.mkdir()
        (directory / MANIFEST_NAMES[n.kind]).write_bytes(n.manifest_raw)
        for name, raw in n.leaves:
            (directory / name).write_bytes(raw)
    snap = t._capture(custody, t._Budget(t.time.monotonic_ns()))
    assert snap.inventory.to_wire() == inv.to_wire()
    target = root / "checkpoint" / inv.published_nodes[0].manifest_ref[2] / "config.json"
    raw = target.read_bytes()
    target.unlink()
    other = tmp_path / "same-content"
    other.write_bytes(raw)
    target.symlink_to(other)
    with pytest.raises(proof.ProofProblem) as got:
        t._capture(custody, t._Budget(t.time.monotonic_ns()))
    assert got.value.reason == "CUSTODY_MISMATCH"


def test_actual_missing_main_no_create_and_alias_guard(tmp_path, no_live):
    custody = custody_fixture(tmp_path, controller())
    t._managed_guards(custody)
    assert not Path(custody.databases[0].main.absolute_path).exists()
    Path(custody.databases[0].main.absolute_path).write_bytes(b"new")
    with pytest.raises(proof.ProofProblem) as got:
        t._managed_guards(custody)
    assert got.value.status == "STALE_RESOLUTION"


def test_setup_failure_closes_root_fd(tmp_path, monkeypatch, no_live):
    custody = custody_fixture(tmp_path, controller())
    original = t._path
    opened = []

    def fail(value):
        if value.absolute_path == custody.store_writer_lock.absolute_path:
            raise OSError("unit open failure")
        fd = original(value)
        if value.absolute_path == custody.store_root.absolute_path:
            opened.append(fd)
        return fd

    monkeypatch.setattr(t, "_managed_guards", lambda *args: None)
    monkeypatch.setattr(t, "_path", fail)
    with pytest.raises(OSError):
        t._capture(custody, t._Budget(t.time.monotonic_ns()))
    assert len(opened) == 1
    with pytest.raises(OSError):
        os.fstat(opened[0])


@pytest.mark.parametrize("mutation", ["missing", "replace", "symlink", "hardlink"])
def test_enrolled_main_identity_changes_fail_closed(tmp_path, mutation, no_live):
    custody = custody_fixture(tmp_path, controller())
    main = Path(custody.databases[0].main.absolute_path)
    main.write_bytes(b"unit main")
    location = dataclasses.replace(custody.databases[0], main=expectation(main))
    custody = dataclasses.replace(custody, databases=(location, custody.databases[1]))
    extra = tmp_path / "other"
    extra.write_bytes(b"unit main")
    if mutation == "missing":
        main.unlink()
    elif mutation == "replace":
        os.replace(extra, main)
    elif mutation == "symlink":
        main.unlink()
        main.symlink_to(extra)
    else:
        os.link(main, extra.parent / "hardlink")
    with pytest.raises(proof.ProofProblem) as got:
        t._managed_guards(custody)
    assert got.value.status == "INTEGRITY_ERROR" and got.value.reason == "CUSTODY_MISMATCH"


@pytest.mark.parametrize("kind", ["symlink", "directory", "hardlink"])
def test_sidecar_rejections_and_no_implicit_cleanup(tmp_path, kind, no_live):
    custody = custody_fixture(tmp_path, controller())
    side = Path(custody.managed_root.absolute_path) / custody.databases[0].allowed_sidecars[0]
    target = tmp_path / "protected-file"
    target.write_bytes(b"unit")
    if kind == "symlink":
        side.symlink_to(target)
    elif kind == "directory":
        side.mkdir()
    else:
        os.link(target, side)
    with pytest.raises(proof.ProofProblem) as got:
        t._managed_guards(custody)
    assert got.value.reason == "CUSTODY_MISMATCH" and os.path.lexists(side)


def test_legitimate_sidecars_are_allowed_and_retained(tmp_path, no_live):
    custody = custody_fixture(tmp_path, controller())
    main = Path(custody.managed_root.absolute_path)
    for name in custody.databases[0].allowed_sidecars:
        (main / name).write_bytes(b"unit sqlite auxiliary")
    t._managed_guards(custody)
    assert all((main / n).exists() for n in custody.databases[0].allowed_sidecars)


def test_managed_protected_overlap_rejected_before_core(tmp_path, no_live):
    custody = custody_fixture(tmp_path, controller())
    paths = tuple(
        sorted((*custody.protected_roots, custody.managed_root), key=lambda x: x.absolute_path)
    )
    custody = dataclasses.replace(custody, protected_roots=paths)
    with pytest.raises(proof.ProofProblem) as got:
        t._managed_guards(custody)
    assert got.value.reason == "CUSTODY_MISMATCH"


def test_immutable_same_bytes_new_inode_rejected(tmp_path, no_live):
    cc = controller()
    custody = custody_fixture(tmp_path, cc)
    _, inv, _ = fixture("P00_genesis")
    root = Path(custody.store_root.absolute_path)
    for n in inv.published_nodes:
        directory = root / n.kind / n.manifest_ref[2]
        directory.mkdir()
        (directory / MANIFEST_NAMES[n.kind]).write_bytes(n.manifest_raw)
        for name, raw in n.leaves:
            (directory / name).write_bytes(raw)
    budget = t._Budget(t.time.monotonic_ns())
    before = t._capture(custody, budget)
    path = root / "checkpoint" / inv.published_nodes[0].manifest_ref[2] / "config.json"
    replacement = tmp_path / "identical"
    replacement.write_bytes(path.read_bytes())
    os.replace(replacement, path)
    with pytest.raises(proof.ProofProblem) as got:
        t._capture(custody, budget, before)
    assert got.value.reason == "CUSTODY_MISMATCH"


def test_final_inventory_change_after_fresh_proof_burns(tmp_path, monkeypatch, no_live):
    resolver, _, checker, capture = install_case(monkeypatch, tmp_path, "TB08_sealed_format_zeros")
    result = resolver.resolve()
    snap = capture.return_value
    changed = dataclasses.replace(
        snap, stamps=(("new-published", (1, 2, "regular", "unit marker")),)
    )
    capture.side_effect = [snap, changed]
    answer = resolver.consume(result.permit)
    assert type(answer) is c.ResolutionFailure and answer.to_wire()["reason"] == "INVENTORY_CHANGED"
    assert checker.call_count == 2
    with pytest.raises(c.ControllerContractError, match="resolver_consumed"):
        resolver.resolve()


def test_storage_and_runtime_faults_are_not_numeric(tmp_path, monkeypatch, no_live):
    resolver, _, checker, capture = install_case(monkeypatch, tmp_path, "TB08_sealed_format_zeros")
    result = resolver.resolve()
    capture.side_effect = PermissionError("never echo private path")
    failure = resolver.consume(result.permit)
    assert failure.to_wire()["reason"] == "STORAGE_UNAVAILABLE"
    assert checker.call_count == 1 and b"private" not in failure.raw


def test_bare_foreign_self_never_reads_foreign_property(no_live):
    class Foreign:
        @property
        def _enter(self):
            raise AssertionError("foreign method property")

    for fn, args in [
        (t.Resolver.resolve, ()),
        (t.Resolver.consume, (object(),)),
        (t.Resolver.close, ()),
    ]:
        with pytest.raises(c.ControllerContractError, match="carrier_type"):
            fn(Foreign(), *args)


def test_snapshot_counter_and_lifetime_lock_budget(tmp_path, monkeypatch, no_live):
    custody = custody_fixture(tmp_path, controller())
    budget = t._Budget(t.time.monotonic_ns())
    budget.lock_attempts = 30001
    with pytest.raises(proof.ProofProblem) as got:
        t._capture(custody, budget)
    assert got.value.reason == "RESOURCE_LIMIT"


def test_close_and_stale_redaction_fields(no_live):
    cc = controller().record()
    v = t._failed_view(
        cc, c.digest("runtime", {}), "STALE_RESOLUTION", "INVENTORY_CHANGED", "recheck"
    ).to_wire()
    assert all(
        v[n] is None
        for n in [
            "tip_checkpoint_ref",
            "tip_commit_ref",
            "tip_logical_step",
            "current_core_ref",
            "current_update_index",
            "prepared_ref",
            "step_intent_ref",
            "proof_receipt_sha256",
        ]
    )


def test_exact_L12_and_postselection_L13_stages(tmp_path, monkeypatch, no_live):
    resolver, _, checker, _ = install_case(monkeypatch, tmp_path, "TB08_sealed_format_zeros")
    permit = resolver.resolve().permit
    build = c.PrivateBytePlan.from_record

    def final_expiry(record):
        plan = build(record)
        resolver._budget.started -= c.WALL_NS + 1
        return plan

    monkeypatch.setattr(c.PrivateBytePlan, "from_record", final_expiry)
    failure = resolver.consume(permit)
    assert type(failure) is c.ResolutionFailure
    assert failure.to_wire()["reason"] == "DEADLINE" and failure.to_wire()["stage"] == "recheck"
    assert resolver._decision is None and checker.call_count == 2


def test_initial_consume_expiry_uses_consume_stage(tmp_path, monkeypatch, no_live):
    resolver, _, checker, _ = install_case(monkeypatch, tmp_path, "TB08_sealed_format_zeros")
    permit = resolver.resolve().permit
    resolver._budget.started -= c.WALL_NS + 1
    failure = resolver.consume(permit)
    assert failure.to_wire()["stage"] == "consume" and failure.to_wire()["reason"] == "DEADLINE"
    assert checker.call_count == 1


def test_before_resolve_handle_and_same_inode_main_change(tmp_path, monkeypatch, no_live):
    resolver, _, checker, _ = install_case(monkeypatch, tmp_path, "TB08_sealed_format_zeros")
    with pytest.raises(c.PermitContractError, match="permit_unregistered"):
        resolver.consume(object.__new__(t.RestorePermit))
    assert checker.call_count == 0
    # Real FD guard allows mutable same-inode main contents; never means readiness.
    main = tmp_path / "mutable-main"
    main.write_bytes(b"one")
    location = expectation(main)
    fd = t._path(location)
    os.close(fd)
    main.write_bytes(b"different bytes same inode")
    fd = t._path(location)
    os.close(fd)


def test_resolver_identity_copy_pickle_and_shell_rejected_before_state(no_live):
    import pickle
    import weakref

    owner = t.Resolver(t._ISSUER, None, None, None, t._Budget(t.time.monotonic_ns()))
    permit = t.RestorePermit()
    owner._permit = permit
    with t._OWNERS_LOCK:
        t._OWNERS[permit] = weakref.ref(owner)
    for clone in (copy.copy, copy.deepcopy, pickle.dumps):
        with pytest.raises(c.ControllerContractError, match="^carrier_type$"):
            clone(owner)
        assert owner._permit is permit and not owner._consumed and not owner._busy

    for shell in (object.__new__(t.Resolver), object.__new__(t.Resolver)):
        shell.__dict__.update(owner.__dict__)
        # A shadowed instance method must not run before issuer registration.
        shell.__dict__["_enter"] = lambda **kwargs: pytest.fail("unregistered callback")
        for action in (
            lambda shell=shell: t.Resolver._enter(shell, consuming=True, permit=permit),
            shell.resolve,
            lambda shell=shell: shell.consume(permit),
            shell.close,
        ):
            with pytest.raises(c.ControllerContractError, match="^carrier_type$"):
                action()
            assert owner._permit is permit and not owner._consumed and not owner._busy
    # Rejected clones have not burned or locked the issuer's actual authority.
    owner._enter(consuming=True, permit=permit)
    assert owner._consumed and owner._permit is None and owner._retired is permit
    owner._leave()
    owner.close()


def test_registered_other_resolver_cannot_steal_same_field_permit(no_live):
    import weakref

    owner = t.Resolver(t._ISSUER, None, None, None, t._Budget(t.time.monotonic_ns()))
    other = t.Resolver(t._ISSUER, None, None, None, t._Budget(t.time.monotonic_ns()))
    permit = t.RestorePermit()
    owner._permit = other._permit = permit
    with t._OWNERS_LOCK:
        t._OWNERS[permit] = weakref.ref(owner)
    with pytest.raises(c.PermitContractError, match="^permit_foreign$"):
        other._enter(consuming=True, permit=permit)
    assert not other._consumed and not owner._consumed
    assert other._permit is owner._permit is permit
    owner._enter(consuming=True, permit=permit)
    assert owner._consumed and not other._consumed
    owner._leave()


def test_uninitialized_resolver_rejected_without_reading_missing_attributes(no_live):
    shell = object.__new__(t.Resolver)
    for action in (shell.resolve, lambda: shell.consume(object()), shell.close):
        with pytest.raises(c.ControllerContractError, match="^carrier_type$"):
            action()


def test_resolver_registration_does_not_keep_issuer_alive(no_live):
    import gc
    import weakref

    owner = t.Resolver(t._ISSUER, None, None, None, t._Budget(t.time.monotonic_ns()))
    reference = weakref.ref(owner)
    assert owner in t._RESOLVERS
    del owner
    gc.collect()
    assert reference() is None
