"""Versioned design correction and literal hash-projection vectors; no product imports."""

import copy
import hashlib
import json
from pathlib import Path


def C(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def H(domain, value):
    return hashlib.sha256(domain.encode("ascii") + b"\0" + C(value)).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    previous = Path("artifacts/judge-fixtures/s2/s2b-catalog-addendum.json")
    reviewed = json.loads(previous.read_bytes())
    assert file_hash(previous) == "e37741ac1f47a344b8faf2d9908494e54859ada0609212fc9acb94dde884d5c9"
    design = copy.deepcopy(reviewed)
    n = design["normative"]
    n["hash_projections"] = {
        "spec_identity": {
            "domain": "fixture-s2b-spec-v1",
            "input": "Entire normative object, exactly the listed required top-level keys, no extras/omissions recursively. C as binding_and_hashes.C; H as binding_and_hashes.H. Contains specification declarations, never its computed digest.",
            "normative_top_level_whitelist": [],
            "excluded": "ALL outer addendum fields, including normative_sha256, input pins, activity/status/design history. Raw file SHA is independent plainSHA256(actual file bytes).",
        },
        "complete_map": "JSON list of [key,[n,d]], NOT Fraction/object serialization; key exactly three strict integers in full_keys order, n signed exact JSON integer, d positive exact JSON integer, gcd(abs(n),d)=1, zero exactly[0,1]. Every coordinate including zero required. SHA input [answer_kind,task,complete_map] under fixture-s2b-complete-map-v1. This explicit [n,d] rule replaces ambiguous earlier {n,d} prose for every projected map field.",
        "byte_ref": "null iff no bytes; else exact {bytes:strict positive int<=8192,sha256:lowercase64hex}. Each ref computed over exact immutable UTF8 bytes. In-memory raw_json/admitted_final_json may be bytes or a str strictUTF8 encoding that roundtrips exactly; project the actual byte length+SHA, never JSON repr/base64/normalized text. Admitted bound4096 remains. Raw/admitted byte fields and duplicate row rawlength/rawSHA are consumed/revalidated, not separately repeated in stable projection.",
        "semantic_row_fields": [
            "position", "descriptor_sha256", "construction_state", "construction_reason",
            "resolved_target_ticks", "resolved_keys", "keep_keys", "changed_keys",
            "proposed_complete_map_or_null", "raw_ref_or_null", "admission_state",
            "admitted_ref_or_null", "candidate_map_sha256_or_null",
            "annotation_or_null", "local_rejection_or_null", "locally_eligible", "active_tier_eligible",
        ],
        "semantic_row_rules": "All fields required, extras rejected. Direct stable scalars copied from same-named result fields; maps use complete_map representation; keys arrays of strict3ints, descriptor-selected order retained; raw/admitted refs derived as above. annotation_or_null uses ONLY semantic_annotation below. All arrays preserve reviewed order, no sorting away provenance. All state-dependent nulls/flags/reasons validated against existing construction/admission contracts. No certificate/execution/status/proof field can enter recursively.",
        "semantic_annotation": {
            "fields": n["row_contract"]["annotation_semantic_whitelist"],
            "trace_fields": n["row_contract"]["trace_whitelist"],
            "encoding": "Full exact S1 primitive semantic field values. Version/ticks/counts strict ints, flags strict bool, hashes strings, state strings. reasons/critical_predicates arrays of exact strings in original order; reachable_ticks array of exact ints; trace null iff S1ungraded, otherwise exact trace object with ordered arrays of three-int keys and strict two counts. No nested arbitrary object/default/extra. Apply unchanged S1 annotation validators before projection; projection itself is not authority.",
            "excluded_transitively": ["certificate_sha256", "TruthCertificate", "nonce", "request_sha256", "PID", "elapsed_time", "execution_record", "full_annotation_hash"],
            "stable_hashes": "rubric/problem/truth/candidate/source SHA bind fixed rubric/problem/proposed/candidate/source bytes, not certificate. Existing S1truth_sha256=sha256(proposed_json); source_sha256=fixed grader sources. If future API changes these dependencies, stop for new review rather than silently project a fresh-proof derivative.",
        },
        "pool_content": "Use exact existing pool_content.object_fields. records is ordered complete list of semantic_row projections above, NOT internal result/model_dump_json. control_tier_summary is exact {active_tier:partial|noncritical_zero|critical_fallback|none,partial_positions:[strict positions],noncritical_zero_positions:[strict positions],critical_fallback_positions:[strict positions]}; arrays include locally eligible positions of named tier in ascending literal order; exact/equivalent/critical/panels use none and emptyarrays. No selected candidate or proof hashes.",
        "execution_evidence": {
            "domain": "fixture-s2b-execution-v1",
            "fields": ["protocol", "spec_sha256", "pool_content_sha256", "software_binding_sha256", "records"],
            "record_fields": ["position", "descriptor_sha256", "raw_sha256_or_null", "candidate_map_sha256_or_null", "full_S1_annotation_or_null"],
            "encoding": "protocol fixture-s2b-execution-v1; exact hashes and ordered original positions. Full S1annotation JSON primitive model fields INCLUDE certificate_sha256, preserved separately as execution provenance only. H(domain,exact body) may change on fresh certification; never used by semantic pool digest or key/subset selection. Link via spec/pool/binding/position/descriptor/raw/map, no backwards execution hash in semantic projection.",
        },
    }
    n["hash_projections"]["spec_identity"]["normative_top_level_whitelist"] = sorted(n)
    design["design_revision"] = 2
    design["previous_reviewed_sha256"] = file_hash(previous)
    review = "results/reviews/judge_fixture_s2b_catalog_design_science_review.json"
    design["inputs_sha256"][str(previous)] = file_hash(previous)
    design["inputs_sha256"][review] = file_hash(review)
    design["corrections"] = {"S2B-D1": "Exact recursive semantic row/map/byte/annotation/tier projection; full fresh certificate evidence kept in separate acyclic execution body.",
                             "S2B-D2": "Explicit spec domain/NUL/C/entire normative required whitelist; outer digest excluded. Independent literal hash vectors below."}
    design["normative_sha256"] = H("fixture-s2b-spec-v1", n)
    target = Path("artifacts/judge-fixtures/s2/s2b-catalog-addendum-v2.json")
    with target.open("x") as handle:
        handle.write(json.dumps(design, indent=2, ensure_ascii=False) + "\n")
    canonical_path = Path("artifacts/judge-fixtures/s2/s2b-normative-v2.canonical.json")
    with canonical_path.open("xb") as handle:
        handle.write(C(n))

    # Literal synthetic P1-shaped byte/math projection only: no truth authority or new group.
    raw = b'{"kind":"series","coefficients":["0","1","-1/2"]}'
    raw_hash = hashlib.sha256(raw).hexdigest()
    complete_map = [[[0, 0, 0], [0, 1]], [[1, 0, 0], [1, 1]], [[2, 0, 0], [-1, 2]]]
    map_hash = H("fixture-s2b-complete-map-v1", ["series", "p1", complete_map])
    keys = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    trace = dict(coordinates=keys, mandatory=[keys[0]], essential=[keys[2]], secondary=[keys[1]],
                 zero=[], exact=keys, independent_essential_count=1, independent_essential_exact=1)
    annotation = dict(schema_version=1, rubric_sha256="a" * 64, problem_sha256="b" * 64,
                      truth_sha256=raw_hash, candidate_sha256=raw_hash, source_sha256="c" * 64,
                      state="graded", judge_eligible=True, ticks=4, trace=trace,
                      reasons=["all_exact"], critical_predicates=[], reachable_ticks=[0, 3, 4])
    descriptor_hash = H("fixture-s2b-descriptor-v1", n["tables"]["exact"][0])
    row = dict(position=0, descriptor_sha256=descriptor_hash, construction_state="constructed",
               construction_reason=None, resolved_target_ticks=4, resolved_keys=[], keep_keys=[],
               changed_keys=[], proposed_complete_map_or_null=complete_map,
               raw_ref_or_null=dict(bytes=len(raw), sha256=raw_hash), admission_state="graded",
               admitted_ref_or_null=dict(bytes=len(raw), sha256=raw_hash),
               candidate_map_sha256_or_null=map_hash, annotation_or_null=annotation,
               local_rejection_or_null=None, locally_eligible=True, active_tier_eligible=True)
    pool = dict(protocol=n["protocol"], table_version=n["table_version"],
                spec_sha256=design["normative_sha256"], software_binding_sha256="d" * 64,
                catalog_id="exact", source_truth_map_sha256=map_hash, exact_final_sha256=raw_hash,
                descriptor_count=1, records=[row], control_tier_summary=dict(active_tier="none",
                partial_positions=[], noncritical_zero_positions=[], critical_fallback_positions=[]))
    pool_hash = H("fixture-s2b-pool-v1", pool)
    executions = []
    for certificate in ("1" * 64, "2" * 64):
        full = dict(annotation, certificate_sha256=certificate)
        body = dict(protocol="fixture-s2b-execution-v1", spec_sha256=design["normative_sha256"],
                    pool_content_sha256=pool_hash, software_binding_sha256="d" * 64,
                    records=[dict(position=0, descriptor_sha256=descriptor_hash,
                    raw_sha256_or_null=raw_hash, candidate_map_sha256_or_null=map_hash,
                    full_S1_annotation_or_null=full)])
        executions.append(dict(body=body, execution_sha256=H("fixture-s2b-execution-v1", body)))
    mutations = []
    for field in ("resolved_target_ticks", "changed_keys", "candidate_map_sha256_or_null"):
        changed = copy.deepcopy(pool)
        changed["records"][0][field] = {"resolved_target_ticks": 3, "changed_keys": [[1, 0, 0]],
                                      "candidate_map_sha256_or_null": "e" * 64}[field]
        mutations.append(dict(field=field, mutated_sha256=H("fixture-s2b-pool-v1", changed)))
    result = dict(schema_version=1, scope="Synthetic projection identity only; dummy claims are not authorities/valid fixtures",
                  source_sha256=file_hash(__file__), design_sha256=file_hash(target),
                  spec_domain_ascii="fixture-s2b-spec-v1", delimiter_hex="00",
                  canonical_path=str(canonical_path), canonical_bytes=len(C(n)),
                  canonical_file_sha256=file_hash(canonical_path), normative_sha256=design["normative_sha256"],
                  semantic_pool_body=pool, expected_pool_sha256=pool_hash,
                  execution_vectors=executions, stable_field_mutations=mutations,
                  mutation_note="Hash sensitivity tests only; altered fields need not form a valid mathematical fixture",
                  production_rows=False, native_oracle_calls=0)
    with Path("results/reviews/judge_fixture_s2b_hash_reference.json").open("x") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(design=str(target), normative_sha256=design["normative_sha256"],
                          pool_sha256=pool_hash, canonical_bytes=len(C(n)))))


if __name__ == "__main__":
    main()
