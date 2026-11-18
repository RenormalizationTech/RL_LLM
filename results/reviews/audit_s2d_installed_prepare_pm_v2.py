"""Installed CPU preparation audit; semantic solver/checker entrypoints are forbidden."""
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/judge-fixtures/s2d/pm-installed-audit-v2"
REVIEW = ROOT / "artifacts/judge-fixtures/s2d/implementation-v2/source-review-v2.json"
REFERENCE = ROOT / "artifacts/judge-fixtures/s2d/actual-independent-reference-v3"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def main():
    assert Path(sys.prefix).name == ".venv-judge-fixture-s2d-core-v2"
    review = json.loads(REVIEW.read_bytes())
    pins = review["all68_source_sha256"]
    site = Path(sys.prefix) / "lib/python3.13/site-packages"
    for name, digest in pins.items():
        assert sha((site / Path(name).relative_to("src")).read_bytes()) == digest
    OUT.mkdir(parents=True, exist_ok=False)
    from cmt_rl import fixture_adapter as adapter
    from cmt_rl import fixture_adapter_contracts as contracts
    from cmt_rl import fixture_catalog as catalog
    from cmt_rl import fixture_solver as solver
    from cmt_rl.fixture_catalog_contracts import SoftwareBinding
    from cmt_rl.private_rubric_contracts import PROBLEM_ADAPTER, RubricSpec, TruthIdentity, VerifiedTruth
    from cmt_rl.private_truth_worker import certify_proposed_truth

    assert Path(adapter.__file__).resolve() == site / "cmt_rl/fixture_adapter.py"
    calls = {"certifications": 0, "catalog_constructions_construct_phase": 0,
             "catalog_reconstructions_prepare_phase": 0, "validate_pool": 0,
             "actual_solve": 0, "actual_check": 0}
    phase = "construct"
    targets = {certify_proposed_truth.__code__: "certifications",
               catalog.validate_pool.__code__: "validate_pool",
               solver.solve_abstract.__code__: "actual_solve", solver.check_abstract.__code__: "actual_check"}

    def observe(frame, event, arg):
        if event == "call":
            if frame.f_code is catalog.build_software_catalog.__code__:
                key = "catalog_constructions_construct_phase" if phase == "construct" else "catalog_reconstructions_prepare_phase"
                calls[key] += 1
            elif frame.f_code in targets:
                calls[targets[frame.f_code]] += 1
        return observe

    def no_solver(*args, **kwargs):
        raise AssertionError("semantic solver/checker forbidden in source audit")

    def no_network(event, args):
        if event in ("socket.__new__", "socket.connect", "socket.getaddrinfo"):
            raise AssertionError("network forbidden in CPU preparation audit")

    sys.addaudithook(no_network)
    bindings_path = ROOT / "results/reviews/judge_fixture_s2b_software_bindings.json"
    bindings = json.loads(bindings_path.read_bytes())["bindings"]
    assert len(bindings) == 7
    spec = contracts.normative()
    rubric = RubricSpec()
    assert sha(rubric.model_dump_json().encode()) == "5f8f5b707f669f14fe64175270a718ecf51ffb71bf64b110b58cc22e4c0caa62"
    cases = []
    sys.setprofile(observe)
    try:
        with (patch.object(solver, "solve_abstract", no_solver), patch.object(solver, "check_abstract", no_solver)):
            for approved in bindings:
                binding = SoftwareBinding.model_validate(approved["binding"])
                problem = PROBLEM_ADAPTER.validate_json(approved["problem_json"])
                truth = certify_proposed_truth(problem, approved["proposed_final_json"].encode(),
                    TruthIdentity(case_id=binding.software_case_id, purpose="manual_software"))
                assert type(truth) is VerifiedTruth
                pools = []
                for slot in spec["SLOTS"]:
                    pool = catalog.build_software_catalog(problem, truth, binding, slot,
                        spec["pins"]["s2b_spec_sha256"], rubric=rubric)
                    assert pool.state == "complete"
                    pools.append(contracts.RawCatalogInput(slot, pool.model_dump_json().encode()))
                cases.append(contracts.SoftwareCaseInput(canonical(approved["binding"]),
                    approved["problem_json"].encode(), approved["proposed_final_json"].encode(),
                    truth.certificate.model_dump_json().encode(), truth, tuple(pools)))
            phase = "prepare"
            prepared = adapter.prepare_software_graph(tuple(reversed(cases)),
                expected_s2b_spec_sha256=spec["pins"]["s2b_spec_sha256"],
                expected_s2c_spec_sha256=spec["pins"]["s2c_spec_sha256"],
                expected_adapter_spec_sha256=contracts.SPEC_SHA256,
                expected_source_sha256=tuple(sorted(pins.items())), rubric=rubric)
            assert type(prepared) is adapter.PreparedSoftwareGraph
            assert prepared.joint_bytes == (REFERENCE / "joint.json").read_bytes()
            assert prepared.plan_bytes == (REFERENCE / "plan.json").read_bytes()
            assert prepared.input_bytes == (REFERENCE / "solver-input.json").read_bytes()
            evidence = prepared.evidence
            records = [json.loads(prepared.joint_bytes), json.loads(prepared.plan_bytes),
                       json.loads(prepared.execution_bytes)]
            refs_checked = 0

            def refs(value):
                nonlocal refs_checked
                if type(value) is dict:
                    if set(value) == {"bytes", "sha256"}:
                        raw = evidence.get(contracts.PositiveFileRef.model_validate(value))
                        assert len(raw) == value["bytes"] and sha(raw) == value["sha256"]
                        refs_checked += 1
                    else:
                        for child in value.values():
                            refs(child)
                elif type(value) is list:
                    for child in value:
                        refs(child)

            for record in records:
                refs(record)
            for reference, raw in evidence.items:
                assert reference.bytes == len(raw) and reference.sha256 == sha(raw)
                with (OUT / (reference.sha256 + ".bin")).open("xb") as stream:
                    stream.write(raw)
            pin = prepared.execution_sha256
            with patch.object(adapter, "require_authority", side_effect=ValueError("test authority refusal")):
                failure = adapter.solve_checked_software(prepared, expected_execution_sha256=pin)
            assert failure.state == "input_integrity_error" and failure.selection is None
            assert failure.failure.reason == "authority_invalid"
            obs = contracts.SolveObservation.model_validate_json(failure.evidence.get(failure.solve_observation_ref))
            assert not obs.solver_call_started and not obs.checker_call_started
            try:
                adapter.solve_checked_software(prepared, expected_execution_sha256=pin)
            except contracts.AdapterContractError:
                pass
            else:
                raise AssertionError("consumed handle accepted twice")
    finally:
        sys.setprofile(None)
    assert calls == {"certifications": 7, "catalog_constructions_construct_phase": 49,
                     "catalog_reconstructions_prepare_phase": 49, "validate_pool": 49,
                     "actual_solve": 0, "actual_check": 0}, calls
    for name, digest in pins.items():
        assert sha((site / Path(name).relative_to("src")).read_bytes()) == digest
    assert not any(name.split(".")[0] in {"torch", "transformers", "trl", "peft", "datasets"} for name in sys.modules)
    report = {"status": "passed", "calls": calls, "full_joint_plan_input_literal_match": True,
              "canonical_input_bytes": 359071, "new_record_raw_refs_resolved": refs_checked,
              "evidence_raw_files": len(evidence.items), "authority_failure_and_repeat_handle_fail_closed": True,
              "source_review_sha256": sha(REVIEW.read_bytes()), "audit_sha256": sha(Path(__file__).read_bytes()),
              "scope": "CPU source/installed preparation audit only. No semantic allocation, live judge, production data, native model or GPU."}
    with (OUT / "report.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
