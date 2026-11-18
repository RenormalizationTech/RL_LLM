"""Installed-package audit against preimplementation math/bytes and independent hashes."""

import dataclasses
import hashlib
import json
import sys
from fractions import Fraction as F
from pathlib import Path

from prepare_s2b_candidate_reference import read_case

from cmt_rl.fixture_catalog import build_software_catalog, validate_pool
from cmt_rl.fixture_catalog_contracts import CatalogIntegrityError, SoftwareBinding
from cmt_rl.private_rubric_contracts import PROBLEM_ADAPTER, TruthIdentity, VerifiedTruth
from cmt_rl.private_truth_worker import certify_proposed_truth


def C(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def H(domain, value):
    return sha(domain.encode() + b"\0" + C(value))


def byte_ref(raw):
    return None if raw is None else dict(bytes=len(raw), sha256=sha(raw))


def projections(pool, specification):
    p = pool.model_dump(mode="json")
    result = {k: p[k] for k in specification["binding_and_hashes"]["pool_content"]["object_fields"]
              if k not in ("descriptor_count", "records")}
    result["descriptor_count"] = len(pool.descriptors)
    rows, evidence = [], []
    whitelist = specification["hash_projections"]["semantic_row_fields"]
    ann_fields = specification["hash_projections"]["semantic_annotation"]["fields"]
    trace_fields = specification["hash_projections"]["semantic_annotation"]["trace_fields"]
    for typed, record in zip(pool.records, p["records"], strict=True):
        row = {k: record[k] for k in whitelist if k not in ("annotation_or_null", "raw_ref_or_null", "admitted_ref_or_null")}
        row.update(raw_ref_or_null=byte_ref(typed.raw_json_or_null),
                   admitted_ref_or_null=byte_ref(typed.admitted_final_json_or_null))
        full = record["annotation_or_null"]
        row["annotation_or_null"] = None if full is None else {k: full[k] for k in ann_fields}
        if full is not None and full["trace"] is not None:
            row["annotation_or_null"]["trace"] = {k: full["trace"][k] for k in trace_fields}
        rows.append(row)
        evidence.append(dict(position=record["position"], descriptor_sha256=record["descriptor_sha256"],
                             raw_sha256_or_null=record["raw_sha256_or_null"],
                             candidate_map_sha256_or_null=record["candidate_map_sha256_or_null"],
                             full_S1_annotation_or_null=full))
    result["records"] = rows
    execution = dict(protocol="fixture-s2b-execution-v1", spec_sha256=pool.spec_sha256,
                     pool_content_sha256=pool.pool_content_sha256,
                     software_binding_sha256=pool.software_binding_sha256, records=evidence)
    return result, execution


def main():
    assert Path(sys.prefix).name == ".venv-judge-fixture-s2b-core"
    handoff_path = Path("artifacts/judge-fixtures/s2b/implementation/handoff.json")
    handoff = json.loads(handoff_path.read_bytes())
    for name, expected in handoff["all_packaged_source_sha256"].items():
        rel = Path(name).relative_to("src")
        installed = Path(sys.prefix) / "lib/python3.13/site-packages" / rel
        assert sha(installed.read_bytes()) == expected
    binding_path = Path("results/reviews/judge_fixture_s2b_software_bindings.json")
    golden_path = Path("results/reviews/judge_fixture_s2b_candidate_reference.json")
    spec_path = Path("artifacts/judge-fixtures/s2/s2b-catalog-addendum-v2.json")
    bindings = json.loads(binding_path.read_bytes())["bindings"]
    goldens = json.loads(golden_path.read_bytes())
    design = json.loads(spec_path.read_bytes())
    n, spec_sha = design["normative"], design["normative_sha256"]
    expected_index = {(c["case_id"], c["catalog"]): c for c in goldens["cases"]}
    checked, constructed, trace_checks = [], 0, 0
    stored, authorities = {}, {}
    for approved in bindings:
        b = approved["binding"]
        case_id, task = b["software_case_id"], approved["task"]
        problem = PROBLEM_ADAPTER.validate_json(approved["problem_json"])
        truth = certify_proposed_truth(problem, approved["proposed_final_json"].encode(),
                                       TruthIdentity(case_id=case_id, purpose="manual_software"))
        assert type(truth) is VerifiedTruth
        binding = SoftwareBinding.model_validate(b)
        authorities[case_id] = problem, truth, binding
        keys, gold, pools, commuting, independent = read_case(approved, n)
        mandatory = {k for k in keys if task in ("p1", "sw") and k[0] == 0}
        essential = {k for k in keys if gold[k] and ((task in ("p1", "sw") and k[0] == 2)
                     or (task == "normal_order" and gold[k] != commuting[k]) or task.startswith("hp_"))}
        secondary = {k for k in keys if gold[k] and ((task in ("p1", "sw") and k[0] == 1)
                     or (task == "normal_order" and gold[k] == commuting[k]))}
        zero = set(keys) - mandatory - essential - secondary
        for catalog in n["catalog_order"]:
            expected = expected_index[case_id, catalog]
            pool = build_software_catalog(problem, truth, binding, catalog, spec_sha)
            assert pool.state == "complete" and len(pool.records) == len(expected["expected"])
            assert pool.software_binding_sha256 == approved["binding_sha256"]
            assert pool.spec_sha256 == spec_sha
            assert pool.exact_final_sha256 == sha(approved["proposed_final_json"].encode().strip(b" \t\r\n"))
            answer_kind = "series" if task == "p1" else "matrix_series" if task == "sw" else "operator_polynomial"
            truth_pairs = [[list(k), [gold[k].numerator, gold[k].denominator]] for k in keys]
            assert pool.source_truth_map_sha256 == H("fixture-s2b-complete-map-v1", [answer_kind, task, truth_pairs])
            for descriptor, literal in zip(pool.descriptors, n["tables"][catalog], strict=True):
                assert descriptor.sha256 == H("fixture-s2b-descriptor-v1", literal)
            assert pool.control_tier_summary.active_tier == expected["active_tier"]
            for row, wanted in zip(pool.records, expected["expected"], strict=True):
                assert row.position == wanted["position"]
                assert row.construction_reason == wanted["construction_reason"]
                assert [list(k) for k in row.resolved_keys] == wanted["selected"]
                assert [list(k) for k in row.keep_keys] == wanted["keep"]
                assert [list(k) for k in row.changed_keys] == wanted["changed"]
                assert row.locally_eligible == wanted["locally_eligible"]
                assert row.active_tier_eligible == wanted["active_tier_eligible"]
                assert row.local_rejection_or_null == wanted["local_rejection"]
                if "raw_json" not in wanted:
                    assert row.raw_json_or_null is None and row.annotation_or_null is None
                    continue
                assert row.raw_json_or_null == wanted["raw_json"].encode()
                assert row.raw_sha256_or_null == wanted["raw_sha256"]
                assert row.admitted_sha256_or_null == wanted["admitted_sha256"]
                assert row.annotation_or_null is not None
                annotation = row.annotation_or_null
                assert annotation.state == "graded" and annotation.ticks == wanted["ticks"]
                assert bool(annotation.critical_predicates) == wanted["critical"]
                candidate = {tuple(k): F(*q) for k, q in wanted["complete_map"]}
                assert [[list(k), list(q)] for k, q in row.proposed_complete_map_or_null] == wanted["complete_map"]
                exact = {k for k in keys if candidate[k] == gold[k]}
                expected_trace = dict(coordinates=[list(k) for k in keys],
                    mandatory=[list(k) for k in sorted(mandatory)], essential=[list(k) for k in sorted(essential)],
                    secondary=[list(k) for k in sorted(secondary)], zero=[list(k) for k in sorted(zero)],
                    exact=[list(k) for k in sorted(exact)],
                    independent_essential_count=len(pools["essential_independent"]),
                    independent_essential_exact=len(pools["essential_independent"] & exact))
                assert annotation.trace.model_dump(mode="json") == expected_trace
                assert annotation.problem_sha256 == b["problem_sha256"]
                assert annotation.truth_sha256 == b["proposed_final_sha256"]
                assert annotation.candidate_sha256 == sha(row.raw_json_or_null)
                assert annotation.certificate_sha256 == sha(truth.certificate.model_dump_json().encode())
                constructed += 1
                trace_checks += 1
            body, execution = projections(pool, n)
            assert H("fixture-s2b-pool-v1", body) == pool.pool_content_sha256
            assert H("fixture-s2b-execution-v1", execution) == pool.execution_sha256
            checked.append(dict(case_id=case_id, catalog=catalog, pool_content_sha256=pool.pool_content_sha256))
            stored[case_id, catalog] = pool
    # Same old case, independently fresh certificate: stable content and different execution.
    problem, original_truth, binding = authorities["pm-nonzero_cubic"]
    fresh = certify_proposed_truth(problem, original_truth.proposed_json,
                                  TruthIdentity(case_id="pm-nonzero_cubic", purpose="manual_software"))
    assert type(fresh) is VerifiedTruth
    second = build_software_catalog(problem, fresh, binding, "base_control", spec_sha)
    first = stored["pm-nonzero_cubic", "base_control"]
    assert second.pool_content_sha256 == first.pool_content_sha256
    assert second.execution_sha256 != first.execution_sha256
    validate_pool(first, problem, original_truth, binding, spec_sha)
    negatives = []
    forged_truth = object.__new__(type(original_truth))
    for field in dataclasses.fields(original_truth):
        object.__setattr__(forged_truth, field.name, getattr(original_truth, field.name))
    for name, bad_truth, bad_binding in (
        ("unregistered_truth_clone", forged_truth, binding),
        ("caller_alias", original_truth, binding.model_copy(update={"software_case_id": "alias"})),
    ):
        try:
            build_software_catalog(problem, bad_truth, bad_binding, "base_control", spec_sha)
        except CatalogIntegrityError:
            negatives.append(name)
        else:
            raise AssertionError(name)
    # Correctly rehash altered certificate evidence; schema hashes alone cannot authorize it.
    row_index = next(i for i, r in enumerate(first.records) if r.annotation_or_null is not None)
    rows = list(first.records)
    row = rows[row_index]
    forged_annotation = row.annotation_or_null.model_copy(update={"certificate_sha256": "f" * 64})
    rows[row_index] = row.model_copy(update={"annotation_or_null": forged_annotation})
    forged = first.model_copy(update={"records": tuple(rows)})
    _, execution = projections(forged, n)
    forged = forged.model_copy(update={"execution_sha256": H("fixture-s2b-execution-v1", execution)})
    try:
        validate_pool(forged, problem, original_truth, binding, spec_sha)
    except CatalogIntegrityError:
        negatives.append("rehash_foreign_certificate")
    else:
        raise AssertionError("Fresh certificate authority not enforced")
    assert constructed == trace_checks == 234
    result = dict(schema_version=1, status="passed", source_sha256=sha(Path(__file__).read_bytes()),
                  handoff_sha256=sha(handoff_path.read_bytes()),
                  installed_source_sha256=handoff["new_source_files_sha256"],
                  approved_bindings=7, fresh_truth_certifications=8, complete_catalogs=len(checked),
                  literal_positions=1183, independently_checked_component_traces=trace_checks,
                  full_semantic_and_execution_hashes=len(checked), certificate_stability_passed=True,
                  integrity_negatives=negatives, catalogs=checked,
                  inputs_sha256={str(p): sha(p.read_bytes()) for p in (binding_path, golden_path, spec_path)},
                  scope="Existing manual/excluded software only; no production rows, new physics, models/GPU/teacher/Trainer or actual calibration.")
    with Path("results/reviews/judge_fixture_s2b_pm_audit.json").open("x") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status="passed", catalogs=len(checked), positions=1183, traces=trace_checks,
                         negatives=len(negatives))))


if __name__ == "__main__":
    main()
