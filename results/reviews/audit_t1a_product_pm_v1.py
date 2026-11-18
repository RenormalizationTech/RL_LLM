"""Independent literal reference execution under IO/import traps; no test/preparer imports."""
import ast
import builtins
import hashlib
import json
import os
import socket
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.t9_cpu_recovery.profile_2048 import FrozenProfile2048
from tools.t9_cpu_recovery.transaction_contracts_2048 import (
    ApprovedPublicInput2048, FrozenInspectionContext2048, GenerationIntentBytes2048,
    InspectionInventory2048, NodeBytes2048,
)
from tools.t9_cpu_recovery.transaction_inspect_2048 import inspect_transaction_bytes2048

base = ROOT / "artifacts/t9-cpu-recovery/t1a-independent-reference-v1"
manifest = json.loads((base / "manifest.json").read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(ref):
    raw = (base / ref["path"]).read_bytes()
    assert len(raw) == ref["bytes"] and sha(raw) == ref["sha256"]
    return raw


def objref(record):
    return record["bytes"], record["sha256"], record["object_id"]


loaded = []
for entry in manifest["case_files"]:
    case = json.loads(read(entry))
    carrier = case["carrier"]
    wire = json.loads(read(carrier["context_wire"]))
    profile = wire["profile_context"]
    context = FrozenInspectionContext2048(
        protocol=wire["protocol"], run_id=wire["run_id"],
        expected_genesis_ref=objref(wire["expected_genesis_ref"]),
        profile_context=FrozenProfile2048(
            profile["protocol"], profile["mode"], profile["K"],
            tuple(sorted(profile["source_sha256"].items())),
            tuple(sorted(profile["runtime_sha256"].items())),
        ),
        approved_public_inputs=tuple(ApprovedPublicInput2048(
            task_json_utf8=read(raw["task_json_utf8"]), prompt_utf8=read(raw["prompt_utf8"]),
            answer_contract_json_utf8=read(raw["answer_contract_json_utf8"]),
            example_id=meta["example_id"], purpose=meta["purpose"],
            partition=meta["partition"], development_role=meta["development_role"],
        ) for raw, meta in zip(carrier["approved_public_raw"], wire["approved_public_inputs"], strict=True)),
        selection_schedule=tuple(wire["selection_schedule"]),
        focus_update_index=wire["focus_update_index"], limits=tuple(sorted(wire["limits"].items())),
    )
    packet = carrier["generation_intent"]
    intent = None if packet is None else GenerationIntentBytes2048(
        read(packet["intent_raw"]),
        None if packet["pre_generation_rng_raw"] is None else read(packet["pre_generation_rng_raw"]),
    )
    inventory = InspectionInventory2048(
        tuple(NodeBytes2048(n["kind"], objref(n["manifest_ref"]), read(n["manifest_raw"]),
                            tuple((leaf["name"], read(leaf["raw"])) for leaf in n["leaves"]))
              for n in carrier["published_nodes"]),
        intent, tuple((leaf["name"], read(leaf["raw"])) for leaf in carrier["partial_artifacts"]),
    )
    loaded.append((case["case_id"], context, inventory,
                   read(case["expected_view"]), read(case["expected_bindings"])))

source_paths = [ROOT / "tools/t9_cpu_recovery" / name for name in (
    "transaction_contracts_2048.py", "transaction_inspect_2048.py")]
source_pins = {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in source_paths}
for path in source_paths:
    tree = ast.parse(path.read_bytes())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(n.name in {"struct", "time"} for n in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module == "dataclasses" or node.module.startswith("tools.t9_cpu_recovery.")


def forbidden(*args, **kwargs):
    raise AssertionError("Product attempted IO/process/native access")


original_import = builtins.__import__


def guarded_import(name, *args, **kwargs):
    assert name.split(".")[0] not in {
        "cmt_rl", "cmt_verifier", "torch", "numpy", "sqlite3", "subprocess", "multiprocessing",
    }, name
    return original_import(name, *args, **kwargs)


results = []
with (patch.object(builtins, "open", forbidden), patch.object(os, "open", forbidden),
      patch.object(Path, "read_bytes", forbidden), patch.object(subprocess, "Popen", forbidden),
      patch.object(sqlite3, "connect", forbidden), patch.object(socket, "socket", forbidden),
      patch.object(builtins, "__import__", guarded_import)):
    for cid, context, inventory, expected_view, expected_bindings in loaded:
        view, bindings = inspect_transaction_bytes2048(context, inventory)
        assert view.canonical_bytes() == expected_view, cid
        assert bindings.canonical_bytes() == expected_bindings, cid
        results.append({"case_id": cid, "status": view.status,
                        "view_sha256": sha(expected_view), "bindings_sha256": sha(expected_bindings)})

assert all(sha(p.read_bytes()) == source_pins[str(p.relative_to(ROOT))] for p in source_paths)
report = {"status": "passed", "cases": results, "literal_full_outputs": len(results),
          "IO_process_native_import_traps_active_during_all_inspections": True,
          "source_sha256": source_pins, "audit_sha256": sha(Path(__file__).read_bytes())}
out = ROOT / "results/reviews/t9_cpu_t1a_product_pm_audit_v1.json"
with out.open("x") as stream:
    stream.write(json.dumps(report, indent=2) + "\n")
print(json.dumps({"status": "passed", "literal_full_outputs": len(results), "source_sha256": source_pins}))
