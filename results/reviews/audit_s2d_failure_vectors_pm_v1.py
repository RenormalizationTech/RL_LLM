"""PM finite routing/reference readback only; never invoke an adapter/solver/checker."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
summary_path = ROOT / "results/reviews/judge_fixture_s2d_engineering_failure_vectors_science_v2.json"
summary = json.loads(summary_path.read_bytes())
base = ROOT / summary["root"]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


total = 0
for name, ref in summary["files"].items():
    raw = (base / name).read_bytes()
    assert len(raw) == ref["bytes"] and sha(raw) == ref["sha256"]
    total += len(raw)
assert total == summary["aggregate_bytes"]
manifest = json.loads((base / "manifest.json").read_bytes())
expected_routes = {
    "typed_empty_operational_EarlyFailure": ("allocation_unavailable", 0, True, 0),
    "typed_empty_integrity_EarlyFailure": ("input_integrity_error", 0, True, 0),
    "empty_claimed_software_graph_feasible": ("input_integrity_error", 0, False, None),
    "empty_claimed_quota_infeasible": ("input_integrity_error", 0, False, None),
    "nonempty_operational_summary": ("allocation_unavailable", 1, True, 1),
    "checker_operational_stop": ("allocation_unavailable", 1, True, 1),
    "checker_explicit_rejection": ("input_integrity_error", 1, True, 1),
    "wrong_domain_ref_dominates_operational_metadata": ("input_integrity_error", 0, False, None),
}
assert len(manifest["mock_result_cases"]) == len(expected_routes)
for case in manifest["mock_result_cases"]:
    wanted = case["expected"]
    assert (wanted["outcome_state"], wanted["check_invocations"],
            wanted["proof_capture_complete"], wanted["observed_delivery_count"]) == expected_routes[case["case_id"]]
    assert wanted["solve_invocations"] == 1 and wanted["solver_call_started"] is True
    assert wanted["selection"] is None and wanted["retry"] is False
    assert wanted["additional_solve_or_check_invocations"] == 0
    assert wanted["handle_after"] == "CONSUMED_FAILURE"
    assert wanted["checker_call_started"] is bool(wanted["check_invocations"])
    for packet in case["mock_solver_return"]["packets"]:
        raw = (base / "raw" / (packet["raw_ref"]["sha256"] + ".bin")).read_bytes()
        assert len(raw) == packet["raw_ref"]["bytes"] and sha(raw) == packet["raw_ref"]["sha256"]
        actual_domain = sha(b"fixture-s2c-summary-v2\0" + raw)
        assert (actual_domain == packet["ref"]["sha256"]) is (
            case["case_id"] != "wrong_domain_ref_dominates_operational_metadata")
    if case["case_id"].startswith("typed_empty"):
        result = case["mock_solver_return"]
        assert result["packets"] == [] and result["input_sha256"] is None
        assert result["failure"]["state"] == result["state"] == wanted["outcome_state"]

assert len(manifest["source_pin_cases"]) == 5
for case in manifest["source_pin_cases"]:
    result = case["expected"]
    if case["case_id"] == "missing_required_source_keyword":
        assert result["exception"] == "TypeError"
    else:
        assert result["result_type"] == "PreparationFailure"
        assert result["stage"] == "preflight" and result["reason"] == "invalid_source_pin"
        assert result["state"] == "input_integrity_error"
        for name in ("joint_pool_sha256", "adapter_plan_sha256", "solver_input_ref",
                     "supplied_inventory_ref", "validation_ref"):
            assert result[name] is None
    assert result["validate_pool_calls"] == result["solve_calls"] == result["check_calls"] == 0

report = {"status": "passed", "mock_routing_cases": 8, "source_pin_cases": 5,
          "files": len(summary["files"]), "aggregate_bytes": total,
          "summary_sha256": sha(summary_path.read_bytes()),
          "product_adapter_or_solver_checker_calls": False,
          "PM_interpretation": [
              "Null count/null SolverObservation on invalid return means no validated result was admitted; original invalid mock tuple remains captured evidence. It is not an assertion about its raw tuple length.",
              "Complete delivery means all as-returned bounded raw packets captured, not mathematical proof completeness. Only accepted checker establishes semantic proof validity.",
              "All provided timings/counters/results are literal mocks, not executed performance or live authority.",
          ]}
out = ROOT / "results/reviews/judge_fixture_s2d_failure_vectors_pm_readback_v1.json"
with out.open("x") as stream:
    stream.write(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
