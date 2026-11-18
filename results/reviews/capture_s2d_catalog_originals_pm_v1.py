"""Capture accepted S2b catalogs for independent S2d reference design, not live authority."""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/judge-fixtures/s2d/reference-catalog-originals-v1"
APPROVED = (
    "pm-nonzero_cubic", "pm-diagonal", "pm-degenerate_retained_general_vd",
    "pm-a2_adagger2", "pm-zero_cancellation", "pm-hp_plus", "pm-hp_minus",
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    assert Path(sys.prefix).name == ".venv-judge-fixture-s2b-core"
    handoff_path = ROOT / "artifacts/judge-fixtures/s2b/implementation/handoff.json"
    handoff = json.loads(handoff_path.read_bytes())
    for name, expected in handoff["all_packaged_source_sha256"].items():
        installed = Path(sys.prefix) / "lib/python3.13/site-packages" / Path(name).relative_to("src")
        assert sha(installed.read_bytes()) == expected, name
    from cmt_rl.fixture_catalog import build_software_catalog
    from cmt_rl.fixture_catalog_contracts import SoftwareBinding
    from cmt_rl.private_rubric_contracts import PROBLEM_ADAPTER, TruthIdentity, VerifiedTruth
    from cmt_rl.private_truth_worker import certify_proposed_truth

    binding_path = ROOT / "results/reviews/judge_fixture_s2b_software_bindings.json"
    spec_path = ROOT / "artifacts/judge-fixtures/s2/s2b-catalog-addendum-v2.json"
    bindings = json.loads(binding_path.read_bytes())["bindings"]
    spec = json.loads(spec_path.read_bytes())
    assert {b["binding"]["software_case_id"] for b in bindings} == set(APPROVED)
    assert len(bindings) == 7 and len(spec["normative"]["catalog_order"]) == 7
    OUT.mkdir(parents=True, exist_ok=False)
    total = 0
    files = {}
    start = time.monotonic()

    def save(name, raw):
        nonlocal total
        assert time.monotonic() - start < 170
        assert type(raw) is bytes and 0 < len(raw) <= 4 * 1024 * 1024
        assert len(files) < 64 and total + len(raw) <= 32 * 1024 * 1024
        path = OUT / name
        with path.open("xb") as stream:
            stream.write(raw)
        total += len(raw)
        files[name] = {"bytes": len(raw), "sha256": sha(raw)}
        return {"path": name, **files[name]}

    save("approved-bindings.json", binding_path.read_bytes())
    save("accepted-s2b-spec.json", spec_path.read_bytes())
    cases = []
    positions = 0
    for item in bindings:
        cid = item["binding"]["software_case_id"]
        problem = PROBLEM_ADAPTER.validate_json(item["problem_json"])
        truth = certify_proposed_truth(
            problem, item["proposed_final_json"].encode(),
            TruthIdentity(case_id=cid, purpose="manual_software"),
        )
        assert type(truth) is VerifiedTruth, cid
        cert = save(cid + "--certificate.json", truth.certificate.model_dump_json().encode())
        binding = SoftwareBinding.model_validate(item["binding"])
        catalogs = []
        for catalog in spec["normative"]["catalog_order"]:
            pool = build_software_catalog(problem, truth, binding, catalog, spec["normative_sha256"])
            raw_ref = save(cid + "--" + catalog + ".json", pool.model_dump_json().encode())
            catalogs.append({"catalog": catalog, "raw_ref": raw_ref, "state": pool.state,
                             "positions": len(pool.records), "pool_content_sha256": pool.pool_content_sha256,
                             "execution_sha256": pool.execution_sha256})
            positions += len(pool.records)
        cases.append({"case_id": cid, "certificate_raw_ref": cert, "catalogs": catalogs})
    assert len(cases) == 7 and sum(len(c["catalogs"]) for c in cases) == 49 and positions == 1183
    assert not any(n.split(".")[0] in {"torch", "transformers", "trl", "peft"} for n in sys.modules)
    report = {"schema_version": 1, "status": "captured_originals_for_independent_reference_only",
              "cases": cases, "positions": positions, "files": files, "aggregate_bytes": total,
              "elapsed_seconds": time.monotonic() - start,
              "source_sha256": sha(Path(__file__).read_bytes()),
              "input_sha256": {str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in (handoff_path, binding_path, spec_path)},
              "catalog_live_authority_survives_serialization": False,
              "S2d_source_or_solver_execution": False, "production_or_GPU_or_models": False,
              "limits": {"files_max": 64, "bytes_max": 33554432, "per_file_bytes_max": 4194304,
                         "cooperative_seconds_max": 170, "outer_timeout_seconds": 180},
              "scope": "Seven existing accepted manual cases only. Accepted S1 certifier and S2b constructor; no new physics, adapter or calibration. Serialized certificates/pools cannot mint live VerifiedTruth."}
    with (OUT / "manifest.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "cases": 7, "catalogs": 49,
                      "positions": positions, "bytes": total, "elapsed_seconds": report["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
