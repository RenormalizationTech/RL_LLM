"""PM readback of frozen reference custody and literal graph selections; no product imports."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "results/reviews/t9_cpu_t1a_independent_reference_v1.json"
summary = json.loads(SUMMARY.read_bytes())
base = ROOT / summary["root"]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load(ref):
    raw = (base / ref["path"]).read_bytes()
    assert len(raw) == ref["bytes"] and sha(raw) == ref["sha256"]
    return raw


total = 0
for name, ref in summary["files"].items():
    raw = (base / name).read_bytes()
    assert len(raw) == ref["bytes"] and sha(raw) == ref["sha256"], name
    total += len(raw)
assert total == summary["aggregate_bytes"]
for name, digest in summary["input_sha256"].items():
    assert sha((ROOT / name).read_bytes()) == digest, name

manifest = json.loads((base / "manifest.json").read_bytes())
results = []
for entry in manifest["case_files"]:
    case = json.loads(load(entry))
    view = json.loads(load(case["expected_view"]))
    bindings = json.loads(load(case["expected_bindings"]))
    carrier = case["carrier"]
    nodes = carrier["published_nodes"]
    for flag in ("G4_structure_verified", "G4_proof_verified", "restore_authorized", "training_authorized"):
        assert view[flag] is False
    if case["case_id"].startswith("N"):
        assert view["status"] == "INTEGRITY_ERROR"
        assert bindings["visited_object_refs"] == []
    else:
        known = {(n["kind"], n["manifest_ref"]["object_id"]): n for n in nodes}
        assert bindings["visited_object_refs"] == [
            {"kind": n["kind"], "manifest_ref": n["manifest_ref"]} for n in nodes
        ]
        for n in nodes:
            raw = load(n["manifest_raw"])
            domain = ("rl-llm/t9cpu/" + n["kind"].replace("_", "-") + "/v2").encode() + b"\0"
            assert sha(domain + raw) == n["manifest_ref"]["object_id"]
        assert len(known) == len(nodes)
    results.append({"case_id": case["case_id"], "status": view["status"]})

report = {
    "status": "passed", "case_count": len(results), "files": len(summary["files"]),
    "aggregate_bytes": total, "input_pins": len(summary["input_sha256"]),
    "reference_summary_sha256": sha(SUMMARY.read_bytes()),
    "product_imports_or_native_or_SQL_calls": False, "cases": results,
}
out = ROOT / "results/reviews/t9_cpu_t1a_frozen_reference_pm_readback_v1.json"
with out.open("x") as stream:
    stream.write(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
