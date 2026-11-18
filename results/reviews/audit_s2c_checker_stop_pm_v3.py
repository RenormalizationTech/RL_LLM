"""Exact-cap fault probes against the isolated candidate3 public checker."""

import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cmt_rl.fixture_solver as solver
from cmt_rl.fixture_solver_contracts import PacketRef


def H(domain, raw):
    return hashlib.sha256(domain.encode() + b"\0" + raw).hexdigest()


def main():
    assert Path(sys.prefix).name == ".venv-judge-fixture-s2c-core-v3"
    assert Path(solver.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    base = Path("artifacts/judge-fixtures/s2c/zero-min-reference-v1")
    raw = (base / "input.canonical.json").read_bytes()
    expected = H("fixture-s2c-input-v2", raw)
    kinds = ("local", "family", "summary")
    packets = tuple((base / (kind + ".canonical.json")).read_bytes() for kind in kinds)
    refs = tuple(PacketRef(kind, len(packet), H("fixture-s2c-" + kind +
                 ("-proof-v2" if kind != "summary" else "-v2"), packet))
                 for kind, packet in zip(kinds, packets, strict=True))
    cases = (
        ("candidate_rows_validated", 8450, "input", False),
        ("graph_edge_preprocessing", 76800, "local_matching", True),
        ("feasibility_calls", 77200, "local_matching", True),
        ("matching_edge_visits", 88934400, "local_matching", True),
        ("DP_transition_tests", 83928, "family_dp", True),
        ("reconstruct_option_checks", 400, "reconstruct", True),
    )
    original = solver._Budget
    results = []
    for name, cap, stage, fully_validated in cases:
        assert dict(solver.COUNTER_LIMITS)[name] == cap

        def exhausted():
            budget = original()
            budget.counters[name] = cap
            return budget

        with patch.object(solver, "_Budget", exhausted):
            result = solver.check_abstract(raw, expected, packets, refs)
        assert result.state == "allocation_unavailable"
        assert result.failure is None and result.packet_refs == ()
        assert result.input_sha256 == (expected if fully_validated else None)
        assert result.operational_stop is not None
        assert result.operational_stop.reason == "operation_limit"
        assert result.operational_stop.stage == stage
        assert dict(result.execution.counters)[name] == cap
        results.append({"counter": name, "cap": cap, "stage": stage,
                        "verified_input": fully_validated, "outcome": result.state})
    good = solver.check_abstract(raw, expected, packets, refs)
    assert good.state == "software_graph_feasible" and good.operational_stop is None
    assert not any(m in sys.modules for m in ("torch", "numpy", "transformers", "trl", "peft"))
    report = {"schema_version": 1, "status": "passed", "cases": results,
              "unchanged_success_default_none": True, "native_model_imports": False,
              "scope": "Fault injection at fixed actual counters; no constants changed, retries or proof authority"}
    Path("results/reviews/judge_fixture_s2c_checker_stop_pm_v3.json").open("x").write(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps({"fault_cases": len(results), "success_control": True, "status": "passed"}))


if __name__ == "__main__":
    main()
