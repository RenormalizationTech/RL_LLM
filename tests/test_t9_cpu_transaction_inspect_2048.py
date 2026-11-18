"""Full frozen24 views/bindings plus narrow trust, fault and bound regressions."""

import dataclasses
import hashlib
import json
import subprocess
import sys
from unittest.mock import patch

import pytest

from tests.test_t9_cpu_transaction_contracts_2048 import CASES, ROOT, fixture, read_ref
from tools.t9_cpu_recovery import transaction_inspect_2048 as inspector
from tools.t9_cpu_recovery.contracts import canonical, object_ref
from tools.t9_cpu_recovery.transaction_contracts_2048 import (
    InspectionContractError,
    InspectionInventory2048,
    projection_sha256,
    ref_tuple,
)


@pytest.mark.parametrize("case_id", CASES)
def test_independent_literal24_full_outputs(case_id):
    context, inventory, case = fixture(case_id)
    view, bindings = inspector.inspect_transaction_bytes2048(context, inventory)
    assert view.canonical_bytes() == read_ref(case["expected_view"])
    assert bindings.canonical_bytes() == read_ref(case["expected_bindings"])
    assert not view.G4_structure_verified and not view.G4_proof_verified
    assert not view.restore_authorized and not view.training_authorized


def assert_failure(view, bindings, reason, status="INTEGRITY_ERROR"):
    assert view.status == status and view.reason == reason
    assert not view.static_checks_complete and not view.complete_core
    wire = bindings.to_wire()
    assert not wire["visited_object_refs"]
    assert all(
        wire[n] is None
        for n in (
            "selected_tip_ref",
            "selected_commit_ref",
            "focus_core_ref",
            "focus_prepared_ref",
            "focus_intent_ref",
        )
    )
    assert bindings.view_sha256 == projection_sha256("view", view.to_wire())


def test_hash_first_all_manifest_and_checkpoint_leaves():
    context, inventory, _ = fixture("N00_corrupt_leaf")
    with patch.object(
        inspector, "validate_checkpoint_bytes2048", side_effect=AssertionError("decode")
    ):
        assert_failure(
            *inspector.inspect_transaction_bytes2048(context, inventory), "LEAF_IDENTITY"
        )
    context, inventory, _ = fixture()
    node = dataclasses.replace(inventory.published_nodes[0], manifest_raw=b"not json")
    changed = dataclasses.replace(
        inventory, published_nodes=(node,) + inventory.published_nodes[1:]
    )
    with patch.object(inspector, "validate_manifest", side_effect=AssertionError("parse")):
        assert_failure(*inspector.inspect_transaction_bytes2048(context, changed), "NODE_IDENTITY")


@pytest.mark.parametrize("raw", [None, b"", b"not parent rng"])
def test_intent_rng_missing_or_corrupt(raw):
    context, inventory, _ = fixture("P01_intent_only")
    changed = dataclasses.replace(
        inventory,
        generation_intent=dataclasses.replace(
            inventory.generation_intent, pre_generation_rng_raw=raw
        ),
    )
    assert_failure(*inspector.inspect_transaction_bytes2048(context, changed), "LEAF_IDENTITY")


def test_fake_vector_is_opaque_never_a_score():
    context, inventory, _ = fixture("P11_forged_opaque_vector")
    original = inspector._decode
    opaque = {
        raw
        for n in inventory.published_nodes
        for name, raw in n.leaves
        if name in ("reward-vector.json", "g4-snapshot.json", "g4-expectation.json")
    }

    def decode(raw, budget):
        assert raw not in opaque
        return original(raw, budget)

    with patch.object(inspector, "_decode", side_effect=decode):
        view, _ = inspector.inspect_transaction_bytes2048(context, inventory)
    assert view.status == "NEEDS_PROOF_T1B"
    assert view.G4_structure_verified is False


def test_oversize_is_cheap_unavailable_before_hash_or_decode():
    context, inventory, _ = fixture("P00_genesis")
    changed = dataclasses.replace(inventory, partial_artifacts=(("large", b"x" * 16777216),))
    with patch.object(inspector, "projection_sha256", wraps=projection_sha256) as hashes:
        view, bindings = inspector.inspect_transaction_bytes2048(context, changed)
    assert_failure(view, bindings, "BUDGET_EXHAUSTED", "UNAVAILABLE")
    assert bindings.context_sha256 is None and bindings.inventory_sha256 is None
    assert [call.args[0] for call in hashes.call_args_list] == ["view"]


def test_node_count_cap_before_any_manifest_parse():
    context, inventory, _ = fixture("P00_genesis")
    nodes = tuple(
        dataclasses.replace(inventory.published_nodes[0], manifest_ref=(1, "a" * 64, f"{i:064x}"))
        for i in range(65)
    )
    changed = InspectionInventory2048(nodes)
    with patch.object(inspector, "_decode", side_effect=AssertionError("parse")):
        assert_failure(
            *inspector.inspect_transaction_bytes2048(context, changed),
            "BUDGET_EXHAUSTED",
            "UNAVAILABLE",
        )


def test_cooperative_clock_and_operation_exhaustion_are_redacted():
    context, inventory, _ = fixture()
    with patch.object(inspector.time, "monotonic", side_effect=[0, 0, 11]):
        assert_failure(
            *inspector.inspect_transaction_bytes2048(context, inventory),
            "BUDGET_EXHAUSTED",
            "UNAVAILABLE",
        )
    original = inspector._Budget.tick

    def limited(self, count=1):
        self.operations = 1000000
        return original(self, count)

    with patch.object(inspector._Budget, "tick", limited):
        _, bindings = inspector.inspect_transaction_bytes2048(context, inventory)
    assert bindings.context_sha256 is None and bindings.inventory_sha256 is None


def test_consumption_rejects_forged_trusted_carrier():
    context, inventory, _ = fixture()
    object.__setattr__(context, "focus_update_index", True)
    with pytest.raises(InspectionContractError):
        inspector.inspect_transaction_bytes2048(context, inventory)


def test_schema_extra_field_and_canonical_rejection():
    context, inventory, _ = fixture()
    node = inventory.published_nodes[1]
    value = json.loads(node.manifest_raw)
    value["future_hash"] = "f" * 64
    raw = canonical(value)
    node = dataclasses.replace(
        node, manifest_raw=raw, manifest_ref=ref_tuple(object_ref(node.kind, raw))
    )
    nodes = tuple(
        sorted((inventory.published_nodes[0], node), key=lambda n: (n.kind, n.manifest_ref[2]))
    )
    changed = dataclasses.replace(inventory, published_nodes=nodes)
    assert_failure(*inspector.inspect_transaction_bytes2048(context, changed), "NODE_SCHEMA")


def test_import_and_operation_are_stdlib_byte_only():
    code = """
import builtins,sys
sys.path.insert(0, ROOT_LITERAL)
original = builtins.__import__
def guarded(name,*args,**kwargs):
    forbidden = ('cmt_rl','cmt_verifier','torch','numpy','sqlite3','subprocess','multiprocessing')
    if name.split('.')[0] in forbidden:
        raise AssertionError(name)
    return original(name,*args,**kwargs)
builtins.__import__ = guarded
from tools.t9_cpu_recovery.transaction_inspect_2048 import inspect_transaction_bytes2048
assert callable(inspect_transaction_bytes2048)
""".replace("ROOT_LITERAL", repr(str(ROOT)))
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code], capture_output=True, timeout=10
    )
    assert result.returncode == 0, result.stderr.decode()


def test_success_has_no_io_and_repeats_byte_identically():
    context, inventory, _ = fixture()
    with patch("builtins.open", side_effect=AssertionError("IO")):
        first = inspector.inspect_transaction_bytes2048(context, inventory)
        second = inspector.inspect_transaction_bytes2048(context, inventory)
    assert tuple(v.canonical_bytes() for v in first) == tuple(v.canonical_bytes() for v in second)
    assert hashlib.sha256(first[0].canonical_bytes()).digest()


def test_expiry_after_success_clears_all_selected_refs():
    context, inventory, _ = fixture()
    real_clock = inspector.time.monotonic
    finished = []
    original = inspector._Inspector.inspect

    def clock():
        return real_clock() + (11 if finished else 0)

    def finish_then_expire(self):
        result = original(self)
        finished.append(True)
        return result

    with (
        patch.object(inspector.time, "monotonic", side_effect=clock),
        patch.object(inspector._Inspector, "inspect", finish_then_expire),
    ):
        view, bindings = inspector.inspect_transaction_bytes2048(context, inventory)
    assert finished == [True]
    assert_failure(view, bindings, "BUDGET_EXHAUSTED", "UNAVAILABLE")
    assert bindings.context_sha256 is None and bindings.inventory_sha256 is None


def repin_leaf(inventory, filename, change):
    """Syntax-only mutation of an existing excluded byte fixture, no new problem."""
    nodes = []
    for node in inventory.published_nodes:
        leaves = dict(node.leaves)
        if filename in leaves:
            leaves[filename] = canonical(change(json.loads(leaves[filename])))
            manifest = json.loads(node.manifest_raw)
            manifest["files"][filename] = dict(
                bytes=len(leaves[filename]), sha256=hashlib.sha256(leaves[filename]).hexdigest()
            )
            raw = canonical(manifest)
            node = dataclasses.replace(
                node,
                manifest_raw=raw,
                manifest_ref=ref_tuple(object_ref(node.kind, raw)),
                leaves=tuple(sorted(leaves.items())),
            )
        nodes.append(node)
    return dataclasses.replace(
        inventory, published_nodes=tuple(sorted(nodes, key=lambda n: (n.kind, n.manifest_ref[2])))
    )


@pytest.mark.parametrize("version", [True, 1.0, 2, None])
def test_format_request_strict_version(version):
    context, inventory, _ = fixture()

    def change(value):
        value["slots"][0]["format_request"]["schema_version"] = version
        return value

    inventory = repin_leaf(inventory, "tasks.json", change)
    # Contract-like controls disallow floats lexically; all other wrong versions
    # are rejected in the exact known nested schema before original binding.
    assert_failure(*inspector.inspect_transaction_bytes2048(context, inventory), "NODE_SCHEMA")


def test_format_request_unknown_field_is_schema_failure():
    context, inventory, _ = fixture()

    def change(value):
        value["slots"][0]["format_request"]["future"] = True
        return value

    inventory = repin_leaf(inventory, "tasks.json", change)
    assert_failure(*inspector.inspect_transaction_bytes2048(context, inventory), "NODE_SCHEMA")


def test_reserved_cursor_cannot_advance_training_and_active_specials_count():
    context, inventory, _ = fixture()
    view, _ = inspector.inspect_transaction_bytes2048(context, inventory)
    assert view.focus_token_delta == 4 * 1618 + 2 + 4 + 8 + 1

    def change(value):
        value["post_rollout"]["trainer_global_step"] = 1
        return value

    inventory = repin_leaf(inventory, "sampler-boundaries.json", change)
    assert_failure(*inspector.inspect_transaction_bytes2048(context, inventory), "ORIGINAL_BINDING")


def test_depth_budget_is_unavailable_with_no_success_binding():
    context, inventory, _ = fixture()
    value = 0
    for _ in range(34):
        value = [value]
    nodes = list(inventory.published_nodes)
    node = nodes[-1]
    raw = canonical(value)
    nodes[-1] = dataclasses.replace(
        node, manifest_raw=raw, manifest_ref=ref_tuple(object_ref(node.kind, raw))
    )
    inventory = dataclasses.replace(
        inventory, published_nodes=tuple(sorted(nodes, key=lambda n: (n.kind, n.manifest_ref[2])))
    )
    view, bindings = inspector.inspect_transaction_bytes2048(context, inventory)
    assert_failure(view, bindings, "BUDGET_EXHAUSTED", "UNAVAILABLE")
    assert bindings.context_sha256 is None and bindings.inventory_sha256 is None


def test_pure_abstract_cycle_unit_cannot_bypass_actual_hash_first():
    context, inventory, _ = fixture("N04_cycle_like_identity")
    assert_failure(*inspector.inspect_transaction_bytes2048(context, inventory), "NODE_IDENTITY")
    # Exercise topology recursion alone with synthetic labels, never through the
    # public byte inspector and never presented as hash-consistent byte evidence.
    ref_a = dict(bytes=1, sha256="a" * 64, object_id="a" * 64)
    ref_b = dict(bytes=1, sha256="b" * 64, object_id="b" * 64)
    abstract = inspector._Inspector(context, InspectionInventory2048(()), inspector._Budget())
    abstract.nodes = {
        ("checkpoint", "a" * 64): type("N", (), {"manifest_ref": ref_tuple(ref_a)})(),
        ("checkpoint", "b" * 64): type("N", (), {"manifest_ref": ref_tuple(ref_b)})(),
    }
    abstract.values = {
        ("checkpoint", "a" * 64): dict(run_id=context.run_id),
        ("checkpoint", "b" * 64): dict(run_id=context.run_id),
    }

    def links(_kind, value):
        return [
            ("checkpoint", ref_b if value is abstract.values["checkpoint", "a" * 64] else ref_a)
        ]

    with (
        patch.object(inspector, "external_refs", side_effect=links),
        pytest.raises(inspector._Integrity, match="GRAPH_LINK"),
    ):
        abstract.graph()
