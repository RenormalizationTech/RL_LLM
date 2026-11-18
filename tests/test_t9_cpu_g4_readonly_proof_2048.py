"""Pure accepted serializer goldens and fixed fake-ledger routing; no live IO methods."""

import dataclasses
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.test_t9_cpu_controller_contracts_2048 import ROOT, controller, install_live_guards
from tools.t9_cpu_recovery import g4_readonly_proof_2048 as proof
from tools.t9_cpu_recovery.contracts import canonical, file_ref, object_ref
from tools.t9_cpu_recovery.transaction_contracts_2048 import NodeBytes2048, ref_tuple


@pytest.fixture
def no_live(monkeypatch):
    hits = install_live_guards(monkeypatch)
    yield True
    assert hits == [], "forbidden real entrypoint attempted"


def stage_a_work(profile="sampled-K1"):
    root = ROOT / "artifacts/t9-cpu-recovery/t1b-g4-stage-a-reference-v1"
    p = json.loads((root / profile / "input-provenance.json").read_bytes())

    def read(ref):
        raw = (root / ref["path"]).read_bytes()
        assert file_ref(raw) == {k: ref[k] for k in ("bytes", "sha256")}
        return raw

    nodes = []
    for kind, prefix in [("checkpoint", "parent"), ("rollout_core", "core")]:
        nodes.append(
            NodeBytes2048(
                kind,
                ref_tuple(p[prefix + "_object_ref"]),
                read(p[prefix + "_manifest"]),
                tuple(sorted((name, read(ref)) for name, ref in p[prefix + "_leaves"].items())),
            )
        )
    snapshot = (root / profile / "snapshot-model-bytes.json").read_bytes()
    expectation = (root / profile / "expectation-model-bytes.json").read_bytes()
    prep = canonical(
        dict(
            schema_version=2,
            kind="prepared_update",
            run_id="t1a-fixture-v1",
            update_id="t1a-fixture-v1.u1",
            parent_checkpoint=p["parent_object_ref"],
            rollout_core=p["core_object_ref"],
            g4_snapshot=file_ref(snapshot),
            g4_expectation=file_ref(expectation),
            batch_sha256=json.loads(expectation)["batch_sha256"],
            policy_snapshot_sha256=json.loads(expectation)["policy_snapshot_sha256"],
            logical_next_step=1,
        )
    )
    nodes.append(
        NodeBytes2048(
            "prepared_update",
            ref_tuple(object_ref("prepared_update", prep)),
            prep,
            (("g4-expectation.json", expectation), ("g4-snapshot.json", snapshot)),
        )
    )
    return controller(profile), tuple(nodes), nodes[-1]


@pytest.mark.parametrize("profile", ["sampled-K1", "sampled-K2", "scripted-K1", "scripted-K2"])
def test_independent_four_actual_serializer_golden(profile, no_live):
    from cmt_rl.reward_ledger_contracts import model_bytes

    cc, nodes, prepared = stage_a_work(profile)
    work = proof.reconstruct(cc, nodes, prepared, False)
    leaves = dict(prepared.leaves)
    assert model_bytes(work.snapshot) == leaves["g4-snapshot.json"]
    assert model_bytes(work.expectation) == leaves["g4-expectation.json"]
    assert len(work.snapshot.slots) == 4 * cc.record()["profile_context"]["K"]
    assert work.obligation()["step_intent_ref"] is None


def test_canonical_mismatch_precedes_ledger(no_live):
    cc, nodes, prepared = stage_a_work()
    changed = dataclasses.replace(
        prepared, leaves=(("g4-expectation.json", b"{}"), ("g4-snapshot.json", b"{}"))
    )
    with pytest.raises(proof.ProofProblem) as got:
        proof.reconstruct(cc, nodes, changed, False)
    assert (got.value.status, got.value.reason, got.value.stage) == (
        "INTEGRITY_ERROR",
        "CANONICAL_MISMATCH",
        "reconstruction",
    )


@pytest.mark.parametrize("state", ["missing", "pending", "sealed"])
def test_readonly_fixed_factory_method_routing(state, no_live, monkeypatch):
    import cmt_rl.reward_ledger as ledger_module
    from cmt_rl.reward_ledger_contracts import CompleteRewardVector

    cc, nodes, prepared = stage_a_work()
    work = proof.reconstruct(cc, nodes, prepared, False)
    vector = CompleteRewardVector.from_json(
        (
            ROOT / "artifacts/t9-cpu-recovery/c1-native-trainer-v4/update1-G4-vector.json"
        ).read_bytes()
    )
    fake = SimpleNamespace(
        store=object(),
        status=Mock(return_value=SimpleNamespace(state=state)),
        load_original=Mock(return_value=work.snapshot),
        resume=Mock(return_value=vector),
        close=Mock(),
    )
    opener = Mock(return_value=fake)
    monkeypatch.setattr(ledger_module.RewardLedger, "open", opener)
    custody = SimpleNamespace(
        databases=(
            SimpleNamespace(main=SimpleNamespace(absolute_path="/unit-untouched-ledger")),
            SimpleNamespace(main=SimpleNamespace(absolute_path="/unit-untouched-cache")),
        )
    )
    got = proof.check_phase((work,), custody, SimpleNamespace(tick=lambda: None))
    assert opener.call_args.kwargs["global_cache_only"] is True
    assert fake.close.call_count == 1
    assert fake.load_original.call_count == (state != "missing")
    assert fake.resume.call_count == (state == "sealed")
    if state == "sealed":
        assert got.status is None and len(got.vectors) == 1
        assert fake.resume.call_args.kwargs == {"transport": None}
    else:
        assert got.vectors == ()
        assert got.status == ("NEEDS_G4_PREPARATION" if state == "missing" else "WAIT_PROOF")


@pytest.mark.parametrize("where", ["status", "load_original", "resume"])
def test_integrity_is_not_wait_and_close_on_every_path(where, no_live, monkeypatch):
    import cmt_rl.reward_ledger as ledger_module
    from cmt_rl.reward_ledger_contracts import RewardIntegrityError

    cc, nodes, prepared = stage_a_work()
    work = proof.reconstruct(cc, nodes, prepared, False)
    fake = SimpleNamespace(
        store=object(),
        status=Mock(return_value=SimpleNamespace(state="sealed")),
        load_original=Mock(return_value=work.snapshot),
        resume=Mock(),
        close=Mock(),
    )
    getattr(fake, where).side_effect = RewardIntegrityError("private data never in result")
    monkeypatch.setattr(ledger_module.RewardLedger, "open", Mock(return_value=fake))
    custody = SimpleNamespace(
        databases=(
            SimpleNamespace(main=SimpleNamespace(absolute_path="/unit-ledger")),
            SimpleNamespace(main=SimpleNamespace(absolute_path="/unit-cache")),
        )
    )
    with pytest.raises(proof.ProofProblem) as got:
        proof.check_phase((work,), custody, SimpleNamespace(tick=lambda: None))
    assert got.value.reason == "PROOF_INTEGRITY" and str(got.value) == "PROOF_INTEGRITY"
    assert fake.close.call_count == 1


def test_failed_cleanup_does_not_mask_integrity(no_live, monkeypatch):
    import cmt_rl.reward_ledger as ledger_module
    from cmt_rl.reward_ledger_contracts import RewardIntegrityError

    cc, nodes, prepared = stage_a_work()
    work = proof.reconstruct(cc, nodes, prepared, False)
    fake = SimpleNamespace(
        store=object(),
        status=Mock(side_effect=RewardIntegrityError("private")),
        close=Mock(side_effect=OSError("close failure")),
    )
    monkeypatch.setattr(ledger_module.RewardLedger, "open", Mock(return_value=fake))
    custody = SimpleNamespace(
        databases=(
            SimpleNamespace(main=SimpleNamespace(absolute_path="/unit-ledger")),
            SimpleNamespace(main=SimpleNamespace(absolute_path="/unit-cache")),
        )
    )
    with pytest.raises(proof.ProofProblem) as got:
        proof.check_phase((work,), custody, SimpleNamespace(tick=lambda: None))
    assert got.value.reason == "PROOF_INTEGRITY"


def test_open_storage_error_is_unavailable(no_live, monkeypatch):
    import cmt_rl.reward_ledger as ledger_module
    from cmt_rl.reward_ledger_contracts import RewardStorageError

    cc, nodes, prepared = stage_a_work()
    work = proof.reconstruct(cc, nodes, prepared, False)
    monkeypatch.setattr(
        ledger_module.RewardLedger, "open", Mock(side_effect=RewardStorageError("private path"))
    )
    custody = SimpleNamespace(
        databases=(
            SimpleNamespace(main=SimpleNamespace(absolute_path="/unit-ledger")),
            SimpleNamespace(main=SimpleNamespace(absolute_path="/unit-cache")),
        )
    )
    with pytest.raises(proof.ProofProblem) as got:
        proof.check_phase((work,), custody, SimpleNamespace(tick=lambda: None))
    assert (got.value.status, got.value.reason) == ("WAIT_PROOF", "PROOF_UNAVAILABLE")


def test_pending_resume_has_no_vector(no_live, monkeypatch):
    import cmt_rl.reward_ledger as ledger_module
    from cmt_rl.reward_ledger_contracts import PendingRewards, UpdateDiagnostics

    cc, nodes, prepared = stage_a_work()
    work = proof.reconstruct(cc, nodes, prepared, False)
    pending = PendingRewards(
        UpdateDiagnostics(
            update_id=work.expectation.update_id,
            state="pending",
            total_slots=4,
            ready_count=0,
            unresolved_ids=(),
            slots=(),
        )
    )
    fake = SimpleNamespace(
        store=object(),
        status=Mock(return_value=SimpleNamespace(state="sealed")),
        load_original=Mock(return_value=work.snapshot),
        resume=Mock(side_effect=pending),
        close=Mock(),
    )
    monkeypatch.setattr(ledger_module.RewardLedger, "open", Mock(return_value=fake))
    custody = SimpleNamespace(
        databases=(
            SimpleNamespace(main=SimpleNamespace(absolute_path="/unit-ledger")),
            SimpleNamespace(main=SimpleNamespace(absolute_path="/unit-cache")),
        )
    )
    with pytest.raises(proof.ProofProblem) as got:
        proof.check_phase((work,), custody, SimpleNamespace(tick=lambda: None))
    assert (got.value.status, got.value.reason) == ("WAIT_PROOF", "PROOF_UNAVAILABLE")
    assert fake.close.call_count == 1
