"""Independent frozen packets are loaded by tests only; product APIs never do IO."""

import dataclasses
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.t9_cpu_recovery.profile_2048 import FrozenProfile2048
from tools.t9_cpu_recovery.transaction_contracts_2048 import (
    LIMITS,
    ApprovedPublicInput2048,
    FrozenInspectionContext2048,
    GenerationIntentBytes2048,
    InspectionContractError,
    InspectionInventory2048,
    NodeBytes2048,
    StaticBindings2048,
    StaticView2048,
    canonical_record,
    owned_context,
    owned_inventory,
    projection_sha256,
    ref_tuple,
)

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "artifacts/t9-cpu-recovery/t1a-independent-reference-v1"
MANIFEST_SHA = "5033f8f5ba213f8b531ba144247acc011fbde403e8d560f0d4a6ad4b7429d314"
MANIFEST = json.loads((REFERENCE / "manifest.json").read_bytes())
CASES = tuple(entry["case_id"] for entry in MANIFEST["case_files"])


def read_ref(ref):
    raw = (REFERENCE / ref["path"]).read_bytes()
    assert len(raw) == ref["bytes"]
    assert hashlib.sha256(raw).hexdigest() == ref["sha256"]
    return raw


def fixture(case_id="P03_complete_core_B4"):
    entry = next(c for c in MANIFEST["case_files"] if c["case_id"] == case_id)
    case = json.loads(read_ref(entry))
    carrier = case["carrier"]
    wire = json.loads(read_ref(carrier["context_wire"]))
    p = wire["profile_context"]
    profile = FrozenProfile2048(
        p["protocol"],
        p["mode"],
        p["K"],
        tuple(sorted(p["source_sha256"].items())),
        tuple(sorted(p["runtime_sha256"].items())),
    )
    public = tuple(
        ApprovedPublicInput2048(
            *(
                read_ref(raw[name])
                for name in ("task_json_utf8", "prompt_utf8", "answer_contract_json_utf8")
            ),
            *(item[name] for name in ("example_id", "purpose", "partition", "development_role")),
        )
        for raw, item in zip(
            carrier["approved_public_raw"], wire["approved_public_inputs"], strict=True
        )
    )
    context = FrozenInspectionContext2048(
        wire["protocol"],
        wire["run_id"],
        ref_tuple(wire["expected_genesis_ref"]),
        profile,
        public,
        tuple(wire["selection_schedule"]),
        wire["focus_update_index"],
        tuple(sorted(wire["limits"].items())),
    )
    nodes = tuple(
        NodeBytes2048(
            n["kind"],
            ref_tuple(n["manifest_ref"]),
            read_ref(n["manifest_raw"]),
            tuple((leaf["name"], read_ref(leaf["raw"])) for leaf in n["leaves"]),
        )
        for n in carrier["published_nodes"]
    )
    intent = carrier["generation_intent"]
    intent = (
        None
        if intent is None
        else GenerationIntentBytes2048(
            read_ref(intent["intent_raw"]),
            None
            if intent["pre_generation_rng_raw"] is None
            else read_ref(intent["pre_generation_rng_raw"]),
        )
    )
    inventory = InspectionInventory2048(
        nodes, intent, tuple((v["name"], read_ref(v["raw"])) for v in carrier["partial_artifacts"])
    )
    return context, inventory, case


def test_frozen_manifest_and_inputs():
    assert hashlib.sha256((REFERENCE / "manifest.json").read_bytes()).hexdigest() == MANIFEST_SHA
    total = 0
    for ref in MANIFEST["case_files"] + MANIFEST["raw_files"]:
        total += len(read_ref(ref))
    assert total > 1000000
    for path, pin in MANIFEST["input_sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == pin


@pytest.mark.parametrize("case_id", CASES)
def test_exact_literal_wire_and_hash_inputs(case_id):
    context, inventory, case = fixture(case_id)
    assert context.to_wire() == json.loads(read_ref(case["carrier"]["context_wire"]))
    assert inventory.to_wire() == json.loads(read_ref(case["inventory_wire"]))
    expected = json.loads(read_ref(case["expected_bindings"]))
    assert projection_sha256("context", context.to_wire()) == expected["context_sha256"]
    assert projection_sha256("inventory", inventory.to_wire()) == expected["inventory_sha256"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("protocol", True),
        ("run_id", "../bad"),
        ("run_id", "a" * 65),
        ("focus_update_index", True),
        ("focus_update_index", 1.0),
        ("focus_update_index", 4),
        ("selection_schedule", [0, 0, 0]),
        ("selection_schedule", (False, 0, 0)),
        ("approved_public_inputs", []),
        ("expected_genesis_ref", (True, "a" * 64, "b" * 64)),
        ("limits", tuple((k, True if k == "graph_depth_max" else v) for k, v in LIMITS)),
    ],
)
def test_context_rejects_wrong_primitives(field, value):
    context, _, _ = fixture()
    with pytest.raises(InspectionContractError):
        dataclasses.replace(context, **{field: value})


@pytest.mark.parametrize("name", ["a/b", "a\\b", ".", "..", "a\0b", "", "x" * 161])
def test_flat_names(name):
    _, inventory, _ = fixture()
    with pytest.raises(InspectionContractError):
        dataclasses.replace(inventory.published_nodes[0], leaves=((name, b"x"),))


@pytest.mark.parametrize("raw", [bytearray(b"abc"), memoryview(b"abc"), "abc", None])
def test_exact_bytes_only(raw):
    _, inventory, _ = fixture()
    with pytest.raises(InspectionContractError):
        dataclasses.replace(inventory.published_nodes[0], manifest_raw=raw)


def test_carrier_duplicate_and_order_errors():
    _, inventory, _ = fixture()
    with pytest.raises(InspectionContractError):
        dataclasses.replace(inventory, published_nodes=inventory.published_nodes[::-1])
    with pytest.raises(InspectionContractError):
        InspectionInventory2048((inventory.published_nodes[0],) * 2)
    with pytest.raises(InspectionContractError):
        InspectionInventory2048((), partial_artifacts=(("x", b"a"), ("x", b"b")))
    with pytest.raises(InspectionContractError):
        dataclasses.replace(
            inventory.published_nodes[0], leaves=list(inventory.published_nodes[0].leaves)
        )


def test_nested_owned_profile_and_consumption_revalidation():
    context, inventory, _ = fixture()
    original = context.profile_context
    copied = owned_context(context)
    assert copied.profile_context is not original
    object.__setattr__(original, "K", True)
    assert copied.profile_context.K == 1
    with pytest.raises(InspectionContractError):
        owned_context(context)
    forged = dataclasses.replace(inventory)
    object.__setattr__(forged.published_nodes[0], "manifest_raw", bytearray(b"bad"))
    with pytest.raises(InspectionContractError):
        owned_inventory(forged)


@pytest.mark.parametrize(
    "raw",
    [b'{"x":1,"x":2}', b'{"x":1,"\\u0078":2}', b'{"x":true, "y":1}', b'{"x":NaN}', b'{"x":1.0}'],
)
def test_strict_known_json(raw):
    with pytest.raises((InspectionContractError, ValueError)):
        canonical_record(raw)


def test_results_do_not_mint_authority_and_serialization_rechecks():
    for name in (
        "G4_structure_verified",
        "G4_proof_verified",
        "restore_authorized",
        "training_authorized",
    ):
        with pytest.raises(InspectionContractError):
            StaticView2048("STATIC_TIP", "NO_ACTIVE_ORIGINAL", "none", **{name: True})
    view = StaticView2048("STATIC_TIP", "NO_ACTIVE_ORIGINAL", "none")
    object.__setattr__(view, "restore_authorized", True)
    with pytest.raises(InspectionContractError):
        view.canonical_bytes()
    bindings = StaticBindings2048(None, None, "a" * 64)
    object.__setattr__(bindings, "visited_object_refs", [])
    with pytest.raises(InspectionContractError):
        bindings.canonical_bytes()


def test_projection_is_fresh_and_never_calls_io():
    context, inventory, _ = fixture()
    with patch("builtins.open", side_effect=AssertionError("IO")):
        wire = context.to_wire()
        wire["profile_context"]["K"] = 2
        assert context.to_wire()["profile_context"]["K"] == 1
        assert inventory.to_wire()["published_nodes"]


@pytest.mark.parametrize(
    "field,raw",
    [
        ("task_json_utf8", b'{"x":1,"x":2}'),
        ("answer_contract_json_utf8", b'{"x":NaN}'),
        ("prompt_utf8", b"\xff"),
    ],
)
def test_trusted_public_bytes_are_canonical_owned_and_coherent(field, raw):
    context, _, _ = fixture()
    with pytest.raises(InspectionContractError):
        dataclasses.replace(context.approved_public_inputs[0], **{field: raw})


def test_profile_deep_mutation_rechecked_on_consumption():
    context, _, _ = fixture()
    object.__setattr__(context.profile_context, "source_pins", [("source.py", "a" * 64)])
    with pytest.raises(InspectionContractError):
        owned_context(context)
