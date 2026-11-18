"""Independent preimplementation metadata vector. No planner or row loader imports."""

import hashlib
import json
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def tagged(domain, value):
    return sha(domain.encode("ascii") + b"\0" + canonical(value))


def main():
    spec_path = Path("artifacts/judge-fixtures/s2/s2a-addendum.json")
    spec = json.loads(spec_path.read_bytes())
    path = Path("data/manifests/judge_role_inventory_v1.json")
    source = json.loads(path.read_bytes())
    policy = spec["frozen_inventory_policy"]
    assert sha(path.read_bytes()) == policy["raw_file_sha256"]
    assert tagged("fixture-role-inventory-v1", source) == policy["semantic_sha256"]
    fields = ("partition", "development_role", "example_id", "leakage_group_id", "family", "predicate")
    original = {role: {"role": role, "groups": [{k: row[k] for k in fields}
        for row in source["roles"][role]["groups"]]}
        for role in ("judge_rubric_tuning", "judge_acceptance")}
    pins = {
        "inventory_file_sha256": sha(path.read_bytes()),
        "inventory_semantic_sha256": policy["semantic_sha256"],
        "dataset_content_sha256": source["dataset_content_sha256"],
    }
    for key, filename in {
        "s1_acceptance_sha256": "results/reviews/judge_fixture_s1_acceptance.json",
        "s1_handoff_sha256": "artifacts/judge-fixtures/s1/implementation/handoff.json",
        "blueprint_sha256": "results/reviews/judge_calibration_blueprint.json",
        "s2_design_sha256": "artifacts/judge-fixtures/s2/design.json",
        "s2_pm_review_sha256": "results/reviews/judge_fixture_s2_pm_design_review.json",
        "s2_pm_requirements_sha256": "results/reviews/judge_fixture_s2_pm_requirements.json",
        "s2a_spec_sha256": str(spec_path),
    }.items():
        pins[key] = sha(Path(filename).read_bytes())
    requirements = dict(source_groups=50, source_family_counts=dict(p1=20, sw=20, normal_order=10),
        base_slots_per_group=4, base_cases=200, panel_cases=20, unique_cases=220,
        panel_group_quotas=dict(p1_ticks3_groups=10, sw_ticks1_groups=5, sw_ticks2_groups=5),
        minimum_algebraic_equivalents=dict(p1=5, sw=5, normal_order=5),
        repeat_group_counts=dict(p1=4, sw=4, normal_order=2), repeat_cases=40,
        scheduled_observations=260, candidate_catalogs=260, max_full_candidate_evaluations=8320,
        max_candidates_per_catalog=32, raw_nomination_storage_bytes=8192, admitted_final_json_bytes=4096)
    roles, repeated = {}, {}
    for role, original_role in original.items():
        groups = original_role["groups"]
        assert len(groups) == 50
        assert [g["example_id"] for g in groups] == sorted(g["example_id"] for g in groups)
        repeat_ids = set()
        for family, count in [("p1", 4), ("sw", 4), ("normal_order", 2)]:
            eligible = [g for g in groups if g["family"] == family]
            def priority(g):
                return (tagged("fixture-repeat-group-v1", dict(protocol="fixture-metadata-plan-v1",
                    role=role, family=family, leakage_group_id=g["leakage_group_id"])),
                    g["leakage_group_id"], g["example_id"])
            repeat_ids.update(g["leakage_group_id"] for g in sorted(eligible, key=priority)[:count])
        assert len(repeat_ids) == 10
        repeated[role] = sorted(repeat_ids)
        planned = []
        for g in groups:
            catalogs = ["exact", "equivalent", "critical", "base_control"]
            if g["family"] == "p1":
                catalogs += ["panel_p1_75"]
            elif g["family"] == "sw":
                catalogs += ["panel_sw_25", "panel_sw_50"]
            planned.append({**g, "assignment_sha256": tagged("fixture-inventory-assignment-v1", g),
                "requested_catalogs": catalogs, "repeat_base": g["leakage_group_id"] in repeat_ids})
        assignment = tagged("fixture-role-assignments-v1", original_role)
        assert assignment == policy["role_assignment_sha256"][role]
        roles[role] = dict(role=role, groups=planned, assignments_sha256=assignment,
                          requirements=requirements)
    body = dict(schema_version=1, protocol="fixture-metadata-plan-v1",
        purpose="role_fixture_metadata_plan_v1", visibility="private_planning_metadata",
        assessment_state="numerical_feasibility_unassessed", production_access_authorized=False,
        calibration_authorized=False, public_case_ids_state="not_minted", review_pins=pins,
        planner_sources=dict(version="fixture-metadata-planner-source-v1",
            attestation="caller_provided_provenance_not_authorization",
            fixture_plan_contracts_sha256="1" * 64, fixture_plan_sha256="2" * 64),
        inventory_assignments_sha256=tagged("fixture-all-assignments-v1", original),
        ordering_policy="inventory-example-id-ascending-v1", repeat_policy="sha256-role-family-group-v1",
        roles=roles)
    digest = tagged("fixture-metadata-plan-v1", body)
    plan = dict(body=body, plan_sha256=digest)
    first = roles["judge_rubric_tuning"]["groups"][0]
    assert first["assignment_sha256"] == spec["golden_metadata_vectors_PROPOSED"]["first_assignment_sha256"]
    result = dict(schema_version=1, scope="Preimplementation100IDmetadata only; no problem/reference rows",
        spec_sha256=sha(spec_path.read_bytes()), preparation_source_sha256=sha(Path(__file__).read_bytes()),
        expected_plan=plan, canonical_body_bytes=len(canonical(body)),
        canonical_body_sha256=sha(canonical(body)), canonical_full_plan_bytes=len(canonical(plan)),
        canonical_full_plan_sha256=sha(canonical(plan)), repeat_group_ids=repeated,
        production_rows=False, new_physics_groups=0,
        provenance_note="Two dummy source hashes are literal test claims, never actual source attestation/access authority")
    out = Path("results/reviews/judge_fixture_s2a_metadata_reference.json")
    with out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(dict(path=str(out), sha256=sha(out.read_bytes()), plan_sha256=digest,
                         canonical_plan_bytes=len(canonical(plan)))))


if __name__ == "__main__":
    main()
