"""Independent exhaustive tiny-graph audit; no product solver/preparer imports."""

import hashlib
import itertools
import json
from pathlib import Path


def C(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def H(domain, v):
    return sha(domain.encode() + b"\0" + C(v))


def main():
    reference_path = Path("results/reviews/judge_fixture_s2c_abstract_reference.json")
    reference = json.loads(reference_path.read_bytes())
    spec_path = Path("results/reviews/judge_fixture_s2c_packet_spec_v2.json")
    spec = json.loads(spec_path.read_bytes())
    assert sha(spec_path.read_bytes()) == reference["solver_spec_sha256"]
    domains = spec["hash_domains"]
    slots = spec["primitives"]["Slot"]
    totals = dict(packets=0, profiles=0, frontier_layers=0)
    for case in reference["cases"]:
        packets = {}
        for kind, info in case["files"].items():
            raw = Path(info["path"]).read_bytes()
            body = json.loads(raw)
            assert C(body) == raw and len(raw) == info["bytes"]
            assert sha(raw) == info["raw_sha256"] and H(info["domain"], body) == info["packet_sha256"]
            packets[kind] = body
            totals["packets"] += 1
        input_, local, family, summary = (packets[k] for k in ("input", "local", "family", "summary"))
        assert input_["purpose"] == "abstract_software_graph" and input_["role"] == "software"
        assert input_["solver_spec_sha256"] == reference["solver_spec_sha256"]
        input_sha = H(domains["input"], input_)
        local_sha = H(domains["local"], local)
        assert local["input_sha256"] == family["input_sha256"] == summary["input_sha256"] == input_sha
        assert family["local_proof_sha256"] == summary["local_proof_sha256"] == local_sha

        def group_rank(g):
            return (H(domains["group_rank"], [input_["protocol"], input_["plan_sha256"], input_["role"],
                    g["family"], g["group_id"], g["example_id"]]), g["group_id"], g["example_id"])

        groups = sorted(input_["groups"], key=group_rank)
        assert all(g["family"] == "p1" for g in groups)
        assert [g["group_id"] for g in groups] == case["expected_group_order"] == family["group_order"]
        assert [g["group_id"] for g in local["groups"]] == family["group_order"]
        by_local = {g["group_id"]: g for g in local["groups"]}
        all_options = []
        for g in groups:
            def resource(c):
                return ("byte", c["admitted_final_json"].encode()) if c["catalog_id"] in ("exact", "equivalent") else ("map", C(c["candidate_map"]))

            def candidate_rank(c):
                raw = c["admitted_final_json"].encode()
                m = H(domains["map_resource"], c["candidate_map"])
                value = [input_["protocol"], input_["plan_sha256"], input_["role"], g["group_id"],
                         g["pool_sha256"], c["catalog_id"], c["position"], c["descriptor_sha256"], sha(raw), m]
                return (H(domains["candidate_rank"], value), slots.index(c["catalog_id"]), c["position"],
                        c["descriptor_sha256"], raw, C(c["candidate_map"]))

            candidates = {(c["catalog_id"], c["position"]): c for c in g["candidates"]}
            actual_profiles = by_local[g["group_id"]]["profiles"]
            assert [p["profile"] for p in actual_profiles] == [list(p) for p in itertools.product((0, 1), repeat=2)]
            options = []
            for actual in actual_profiles:
                profile = actual["profile"]
                required = slots[:4] + (["panel_p1_75"] if profile[0] else [])
                edges = []
                for slot in required:
                    eligible = [c for c in g["candidates"] if c["catalog_id"] == slot and c["state"] == "graded"
                                and c["locally_eligible"] and c["active_tier_eligible"]
                                and (slot != "equivalent" or int(c["algebraic"]) == profile[1])]
                    edges.append(sorted(eligible, key=candidate_rank))
                reported = [{"slot": slot, "candidate_refs": [dict(catalog_id=c["catalog_id"], position=c["position"]) for c in edge]}
                            for slot, edge in zip(required, edges, strict=True)]
                assert actual["slot_candidates"] == reported
                assignments = [comb for comb in itertools.product(*edges) if len({resource(c) for c in comb}) == len(required)]
                assert (actual["state"] == "feasible") == bool(assignments)
                totals["profiles"] += 1
                if not assignments:
                    hall = actual["hall"]
                    assert hall is not None and hall["slots"]
                    allowed = {"exact", "equivalent"} if "positive" in hall["resource_kind"] else set(required) - {"exact", "equivalent"}
                    assert set(hall["slots"]) <= allowed
                    neighborhood = {resource(c) for slot, edge in zip(required, edges, strict=True) if slot in hall["slots"] for c in edge}
                    assert len(neighborhood) < len(hall["slots"])
                    continue
                best = min(assignments, key=lambda comb: tuple(candidate_rank(c) for c in comb))
                chosen = [dict(slot=slot, candidate_ref=dict(catalog_id=c["catalog_id"], position=c["position"]))
                          for slot, c in zip(required, best, strict=True)]
                assert actual["chosen_rows"] == chosen and actual["hall"] is None
                witness = [dict(catalog_id=c["catalog_id"], position=c["position"], descriptor_sha256=c["descriptor_sha256"],
                                admitted_sha256=sha(c["admitted_final_json"].encode()),
                                map_resource_sha256=H(domains["map_resource"], c["candidate_map"])) for c in best]
                option_hash = H(domains["option_rank"], [input_["protocol"], input_["plan_sha256"], input_["role"],
                                g["group_id"], g["family"], profile, witness])
                option_key = (option_hash, tuple(profile), tuple(candidate_rank(c) for c in best))
                options.append(dict(profile=profile, key=option_key, chosen=chosen))
            all_options.append(sorted(options, key=lambda x: x["key"]))
            # Check stored matching references are valid/injective; full feasibility independently above.
            for p in actual_profiles:
                matching = [candidates[a["candidate_ref"]["catalog_id"], a["candidate_ref"]["position"]] for a in p["matching"]]
                assert len({resource(c) for c in matching}) == len(matching)
        quota = input_["quotas"][0]
        assert quota == family["quota"]
        target, minimum = quota["panel_p1_75"], quota["algebraic_minimum"]

        def states(option_sets):
            reached = set()
            for assignment in itertools.product(*option_sets):
                panels = sum(o["profile"][0] for o in assignment)
                alg = sum(o["profile"][1] for o in assignment)
                if panels <= target:
                    reached.add(panels * 6 + min(5, alg))
            return bytes(int(i in reached) for i in range(66)).hex()

        for i in range(len(groups) + 1):
            assert family["forward_layers"][i] == states(all_options[:i])
            assert family["suffix_layers"][i] == states(all_options[i:])
            totals["frontier_layers"] += 2
        feasible = [assignment for assignment in itertools.product(*all_options)
                    if sum(o["profile"][0] for o in assignment) == target
                    and sum(o["profile"][1] for o in assignment) >= minimum]
        best = min(feasible, key=lambda a: tuple(o["key"] for o in a))
        choices = [dict(group_id=g["group_id"], profile=o["profile"], option_rank_sha256=o["key"][0])
                   for g, o in zip(groups, best, strict=True)]
        assert family["chosen_options"] == choices
        assert family["actual_algebraic_count"] == sum(o["profile"][1] for o in best)
        assert summary["state"] == case["expected_state"] and summary["counts"] == case["expected_counts"]
    alias = reference["alias_negative"]
    raw = Path(alias["path"]).read_bytes()
    assert sha(raw) == alias["raw_sha256"]
    packet = json.loads(raw)
    assert H(domains["input"], packet) == alias["packet_sha256"]
    physical = []
    for g in packet["groups"]:
        body = json.loads(g["public_problem_json"])
        del body["problem_id"]
        physical.append((C(body), g["prompt"].encode(), g["answer_contract_json"].encode()))
    assert len(set(physical)) < len(physical)
    for row in reference["suffix_predicate_goldens"]:
        assert (min(5, row["prefix_alg"] + row["option_alg"] + row["suffix_alg"]) == 5) == row["qualifies"]
    result = dict(schema_version=1, status="passed", source_sha256=sha(Path(__file__).read_bytes()),
                  reference_sha256=sha(reference_path.read_bytes()), solver_spec_sha256=sha(spec_path.read_bytes()),
                  counts=totals, independent_method="Own stdlib Cartesian assignment/frontier enumeration, no product/preparer imports",
                  alias_and_saturation_checked=True, actual_role_or_new_physics=False,
                  limits="Only small frozen abstract P1 packet cases; future source boundary/adversarial family/full-solver checks still required.")
    with Path("results/reviews/judge_fixture_s2c_reference_pm_audit.json").open("x") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(status="passed", **totals)))


if __name__ == "__main__":
    main()
