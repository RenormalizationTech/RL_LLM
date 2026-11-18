"""Independent S2d projections from frozen old catalogs/math references; no product imports."""
import hashlib
import json
from fractions import Fraction
from pathlib import Path

from audit_component_rubric import grade
from prepare_s2b_candidate_reference import read_case

ROOT = Path(__file__).resolve().parents[2]
CATALOGS = ROOT / "artifacts/judge-fixtures/s2d/reference-catalog-originals-v1"
PUBLIC = ROOT / "artifacts/judge-fixtures/s2d/public-derivations-v1"
OUT = ROOT / "artifacts/judge-fixtures/s2d/actual-independent-reference-v3"
PROPOSAL = ROOT / "results/reviews/judge_fixture_s2d_exact_packet_addendum_v4.json"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def domain(name, value):
    return sha(name.encode() + b"\0" + canonical(value))


def file_ref(raw):
    return {"bytes": len(raw), "sha256": sha(raw)}


def read(base, ref):
    raw = (base / ref["path"]).read_bytes()
    assert file_ref(raw) == {k: ref[k] for k in ("bytes", "sha256")}
    return raw


def verify_capture(base):
    manifest = json.loads((base / "manifest.json").read_bytes())
    for name, ref in manifest["files"].items():
        assert file_ref((base / name).read_bytes()) == ref
    return manifest


def semantic_pool(pool, normative):
    contract = normative["binding_and_hashes"]["pool_content"]["object_fields"]
    body = {k: pool[k] for k in contract if k not in ("descriptor_count", "records")}
    body["descriptor_count"] = len(pool["descriptors"])
    projection = normative["hash_projections"]
    rows = []
    for row in pool["records"]:
        item = {k: row[k] for k in projection["semantic_row_fields"]
                if k not in ("annotation_or_null", "raw_ref_or_null", "admitted_ref_or_null")}
        for key, original in (("raw_ref_or_null", "raw_json_or_null"),
                              ("admitted_ref_or_null", "admitted_final_json_or_null")):
            item[key] = None if row[original] is None else file_ref(row[original].encode())
        ann = row["annotation_or_null"]
        item["annotation_or_null"] = None if ann is None else {
            k: ann[k] for k in projection["semantic_annotation"]["fields"]}
        if ann is not None and ann["trace"] is not None:
            item["annotation_or_null"]["trace"] = {
                k: ann["trace"][k] for k in projection["semantic_annotation"]["trace_fields"]}
        rows.append(item)
    body["records"] = rows
    return body


def main():
    proposal = json.loads(PROPOSAL.read_bytes())
    spec = proposal["normative_spec"]
    assert domain(spec["domains"]["adapter_spec"], spec) == proposal["adapter_spec_sha256"]
    captures = verify_capture(CATALOGS)
    public_capture = verify_capture(PUBLIC)
    bindings = json.loads((CATALOGS / "approved-bindings.json").read_bytes())["bindings"]
    old_spec = json.loads((CATALOGS / "accepted-s2b-spec.json").read_bytes())["normative"]
    gold_path = ROOT / "results/reviews/judge_fixture_s2b_candidate_reference.json"
    goldens = json.loads(gold_path.read_bytes())
    golden = {(c["case_id"], c["catalog"]): c for c in goldens["cases"]}
    original_index = {c["case_id"]: c for c in captures["cases"]}
    public_index = {c["case_id"]: c for c in public_capture["cases"]}
    assert len(bindings) == 7
    OUT.mkdir(parents=True, exist_ok=False)
    files, groups, primary, projections, row_audits = {}, [], [], [], []
    totals = {"positions": 0, "graded": 0, "critical": 0, "primary_positions": 0}
    rubric_hashes = set()

    def save(name, obj):
        raw = canonical(obj)
        assert len(raw) <= 4194304 and sum(r["bytes"] for r in files.values()) + len(raw) <= 8388608
        with (OUT / name).open("xb") as stream:
            stream.write(raw)
        files[name] = file_ref(raw)
        return {"path": name, **files[name]}

    for approved in bindings:
        cid, task = approved["binding"]["software_case_id"], approved["task"]
        captured = original_index[cid]
        public = public_index[cid]
        problem = json.loads(read(PUBLIC, public["public_problem_raw_ref"]))
        original_problem = json.loads(approved["problem_json"])
        physical = {k: v for k, v in problem.items() if k != "problem_id"}
        assert physical == {k: v for k, v in original_problem.items() if k != "problem_id"}
        assert problem["problem_id"] == sha(json.dumps(physical, sort_keys=True,
            separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode())
        physical_key = domain("reward-public-task-v1", physical)
        prompt = read(PUBLIC, public["prompt_raw_ref"])
        contract = canonical(json.loads(read(PUBLIC, public["answer_contract_raw_ref"])))
        problem_raw = canonical(problem)
        projection = dict(schema_version=1, protocol="fixture-s2d-software-task-v1",
                          purpose="software_catalog_adapter", role="software", task=task,
                          binding_sha256=approved["binding_sha256"], example_id=problem["problem_id"],
                          physical_key=physical_key, public_problem_json=problem_raw.decode(),
                          prompt=prompt.decode(), answer_contract_json=contract.decode())
        projections.append({"case_id": cid, "ref": save(cid + "--public-projection.json", projection)})
        keys, truth, pools, commuting, trace = read_case(approved, old_spec)
        truth_map = [[list(k), [truth[k].numerator, truth[k].denominator]] for k in keys]
        assert golden[cid, "exact"]["expected"][0]["complete_map"] == truth_map
        catalogs, candidates = [], []
        for catalog in captured["catalogs"]:
            name = catalog["catalog"]
            pool = json.loads(read(CATALOGS, catalog["raw_ref"]))
            assert pool["state"] == "complete" and pool["abort_reason"] is None
            assert pool["software_binding_sha256"] == approved["binding_sha256"]
            assert domain("fixture-s2b-pool-v1", semantic_pool(pool, old_spec)) == pool["pool_content_sha256"]
            catalogs.append({"catalog_id": name, "pool_content_sha256": pool["pool_content_sha256"]})
            expected = golden[cid, name]
            assert pool["control_tier_summary"]["active_tier"] == expected["active_tier"]
            assert len(pool["descriptors"]) == len(pool["records"]) == len(expected["expected"])
            for desc, row, wanted, literal in zip(pool["descriptors"], pool["records"],
                expected["expected"], old_spec["tables"][name], strict=True):
                totals["positions"] += 1
                expected_descriptor = json.loads(canonical(literal))
                expected_descriptor["admission_gate"].setdefault("algebraic", None)
                assert desc == expected_descriptor
                assert row["descriptor_sha256"] == domain("fixture-s2b-descriptor-v1", literal)
                for actual_key, wanted_key in (
                    ("position", "position"), ("construction_reason", "construction_reason"),
                    ("resolved_keys", "selected"), ("keep_keys", "keep"), ("changed_keys", "changed"),
                    ("locally_eligible", "locally_eligible"), ("active_tier_eligible", "active_tier_eligible"),
                    ("local_rejection_or_null", "local_rejection")):
                    assert row[actual_key] == wanted[wanted_key], (cid, name, actual_key)
                ann = row["annotation_or_null"]
                if "raw_json" not in wanted:
                    assert row["raw_json_or_null"] is None and ann is None
                    candidate = dict(state="unadmitted", admitted_final_json=None, candidate_map=None,
                        ticks=None, critical_predicates=[], algebraic=False, locally_eligible=False,
                        active_tier_eligible=False, rejection="construction_ineligible")
                    critical = []
                else:
                    totals["graded"] += 1
                    assert row["admission_state"] == "graded" and ann["state"] == "graded"
                    assert row["raw_json_or_null"] == wanted["raw_json"]
                    assert sha(row["raw_json_or_null"].encode()) == wanted["raw_sha256"]
                    assert sha(row["admitted_final_json_or_null"].encode()) == wanted["admitted_sha256"]
                    assert row["proposed_complete_map_or_null"] == wanted["complete_map"]
                    proposed = dict((tuple(k), Fraction(*pair)) for k, pair in wanted["complete_map"])
                    values = tuple(proposed[k] for k in keys)
                    ticks, reason = grade(trace, values)
                    assert ticks == wanted["ticks"] == ann["ticks"]
                    exact = {k for k in keys if proposed[k] == truth[k]}
                    critical = []
                    if proposed != truth:
                        if any(values[i] != trace.gold[i] for i in trace.mandatory):
                            critical.append("mandatory_identity")
                        if any(values[i] != values[j] for i, j in trace.symmetry):
                            critical.append("matrix_asymmetry")
                        if any(proposed[k] * truth[k] < 0 for k in keys if truth[k]):
                            critical.append("opposite_sign")
                        mandatory = {keys[i] for i in trace.mandatory}
                        essential = {k for k in keys if truth[k] and ((task in ("p1", "sw") and k[0] == 2)
                            or task == "normal_order" and truth[k] != commuting[k] or task.startswith("hp_"))}
                        secondary = {k for k in keys if truth[k] and ((task in ("p1", "sw") and k[0] == 1)
                            or task == "normal_order" and truth[k] == commuting[k])}
                        zero = set(keys) - mandatory - essential - secondary
                        if any(proposed[k] for k in zero):
                            critical.append("required_zero_or_spurious")
                        if values in trace.alternatives:
                            critical.append("differing_public_alternative")
                    critical.sort()
                    assert critical == sorted(ann["critical_predicates"])
                    assert bool(critical) == wanted["critical"]
                    assert not critical or ticks == 0 and "critical_error" in ann["reasons"]
                    totals["critical"] += bool(critical)
                    assert ann["trace"]["exact"] == [list(k) for k in sorted(exact)]
                    assert ann["problem_sha256"] == approved["binding"]["problem_sha256"]
                    assert ann["truth_sha256"] == approved["binding"]["proposed_final_sha256"]
                    assert ann["certificate_sha256"] == captured["certificate_raw_ref"]["sha256"]
                    rubric_hashes.add(ann["rubric_sha256"])
                    candidate = dict(state="graded", admitted_final_json=row["admitted_final_json_or_null"],
                        candidate_map=row["proposed_complete_map_or_null"], ticks=ticks,
                        critical_predicates=critical,
                        algebraic=name == "equivalent" and desc["admission_gate"]["algebraic"] is True,
                        locally_eligible=row["locally_eligible"], active_tier_eligible=row["active_tier_eligible"],
                        rejection=row["local_rejection_or_null"])
                candidate.update(catalog_id=name, position=row["position"], descriptor_sha256=row["descriptor_sha256"])
                candidates.append(candidate)
                row_audits.append({"case_id": cid, "catalog": name, "position": row["position"],
                    "critical_predicates": critical, "projected_candidate_sha256": sha(canonical(candidate))})
        commitment = dict(schema_version=1, protocol="fixture-s2d-software-group-v1",
            purpose="software_catalog_adapter", role="software", binding_sha256=approved["binding_sha256"],
            task=task, physical_key=physical_key, public_problem_ref=file_ref(problem_raw),
            prompt_ref=file_ref(prompt), answer_contract_ref=file_ref(contract), truth_map=truth_map,
            catalogs=catalogs)
        save(cid + "--group-commitment.json", commitment)
        groups.append(commitment)
        if task in spec["FAMILIES"]:
            assert len(candidates) == 169
            totals["primary_positions"] += len(candidates)
            primary.append(dict(group_id="swg-" + physical_key, example_id=problem["problem_id"],
                family=task, public_problem_json=problem_raw.decode(), prompt=prompt.decode(),
                answer_contract_json=contract.decode(), truth_map=truth_map,
                pool_sha256=domain(spec["domains"]["group"], commitment),
                control_tier=golden[cid, "base_control"]["active_tier"], candidates=candidates,
                _binding_sha256=approved["binding_sha256"]))
    assert totals == {"positions": 1183, "graded": 234, "critical": 118, "primary_positions": 845}
    assert len(rubric_hashes) == 1
    groups.sort(key=lambda g: g["binding_sha256"])
    primary.sort(key=lambda g: (spec["FAMILIES"].index(g["family"]), g["group_id"], g["example_id"]))
    assert len({g["group_id"] for g in primary}) == len(primary) == 5
    joint = dict(schema_version=1, protocol="fixture-s2d-software-joint-v1",
        purpose="software_catalog_adapter", role="software", adapter_spec_sha256=proposal["adapter_spec_sha256"],
        rubric_sha256=next(iter(rubric_hashes)), groups=groups,
        hp_related_bindings=sorted(g["binding_sha256"] for g in groups if g["task"].startswith("hp_")),
        **spec["pins"])
    joint_ref = save("joint.json", joint)
    joint_sha = domain(spec["domains"]["joint"], joint)
    plan = dict(schema_version=1, protocol="fixture-s2d-software-plan-v1", purpose="software_catalog_adapter",
        role="software", adapter_spec_sha256=proposal["adapter_spec_sha256"], joint_pool_sha256=joint_sha,
        primary_groups=[dict(binding_sha256=g["_binding_sha256"], group_id=g["group_id"],
            example_id=g["example_id"], family=g["family"], group_pool_sha256=g["pool_sha256"]) for g in primary],
        quotas=spec["quotas"])
    plan_ref = save("plan.json", plan)
    plan_sha = domain(spec["domains"]["plan"], plan)
    solver_input = dict(schema_version=1, protocol="fixture-s2c-solver-v2", purpose="abstract_software_graph",
        role="software", plan_sha256=plan_sha, solver_spec_sha256=spec["pins"]["s2c_spec_sha256"],
        nomination_spec_sha256=spec["pins"]["s2b_spec_sha256"], quotas=spec["quotas"],
        groups=[{k: v for k, v in g.items() if k != "_binding_sha256"} for g in primary])
    input_ref = save("solver-input.json", solver_input)
    save("row-projection-audit.json", row_audits)
    report = dict(schema_version=1, status="independent_actual_projection_reference_pending_review",
        files=files, aggregate_bytes=sum(r["bytes"] for r in files.values()), totals=totals,
        joint_ref=joint_ref, joint_sha256=joint_sha, plan_ref=plan_ref, plan_sha256=plan_sha,
        solver_input_ref=input_ref, solver_input_domain_sha256=domain("fixture-s2c-input-v2", solver_input),
        projections=projections, source_sha256=sha(Path(__file__).read_bytes()),
        input_sha256={str(p.relative_to(ROOT)): sha(p.read_bytes()) for p in (
            PROPOSAL, CATALOGS / "manifest.json", PUBLIC / "manifest.json", gold_path,
            Path(__file__).with_name("prepare_s2b_candidate_reference.py"),
            Path(__file__).with_name("audit_component_rubric.py"))},
        product_adapter_or_solver_or_checker_or_worker_calls=False, serialized_authority=False,
        scope="Seven accepted manual cases; HP retained only in joint, five primary groups. Projection/hash controls only; no allocation or live prepared handle.")
    with (OUT / "manifest.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "totals": totals, "bytes": report["aggregate_bytes"],
        "joint_sha256": joint_sha, "plan_sha256": plan_sha, "input_domain_sha256": report["solver_input_domain_sha256"]}))


if __name__ == "__main__":
    main()
