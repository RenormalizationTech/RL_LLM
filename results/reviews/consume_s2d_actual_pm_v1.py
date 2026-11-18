"""Independent stdlib byte consumer; never imports or reruns the allocation product."""

import hashlib
import json
import math

CAP = 16777216
EXPECTED_CALLS = {
    "certifications": 7,
    "catalog_constructions_construct_phase": 49,
    "catalog_reconstructions_prepare_phase": 49,
    "validate_pool": 49,
    "private_grade": 468,
    "private_exchange": 7,
    "prepare": 1,
    "actual_solve": 1,
    "actual_check": 1,
    "consume": 2,
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def ref(raw):
    return {"bytes": len(raw), "sha256": sha(raw)}


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def decode(raw):
    require(type(raw) is bytes and 0 < len(raw) <= CAP, "JSON_bound")

    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate_JSON_key")
            result[key] = value
        return result

    def bad(_):
        raise ValueError("nonfinite_JSON")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)


def domain(name, raw):
    return sha(name.encode("ascii") + b"\0" + raw)


def validate(files, stdout, gate, gate_raw, identity):
    """Validate settled bytes with independently observed exit/identity handled by parent."""
    require(type(files) is dict and len(files) <= 256, "inventory_bound")
    require(sum(len(raw) for raw in files.values()) <= CAP - 131072, "output_bytes")
    required = {
        "invocation.json",
        "joint.json",
        "plan.json",
        "execution.json",
        "input.json",
        "outcome.json",
        "result.json",
        "COMPLETE",
    }
    require(required <= files.keys(), "publication_files")
    result = decode(files["result.json"])
    require(
        set(result)
        == {
            "schema_version",
            "protocol",
            "gate_ref",
            "output_identity",
            "artifact_refs",
            "source_sha256",
            "calls",
            "rlimits",
            "reuse_rejected",
            "elapsed_ns",
            "scope",
        },
        "result_fields",
    )
    require(
        result["schema_version"] == 1 and result["protocol"] == "fixture-s2d-actual-child-v1",
        "result_protocol",
    )
    require(result["gate_ref"] == ref(gate_raw), "gate_ref")
    require(result["output_identity"] == identity, "live_output_identity")
    require(result["source_sha256"] == gate["installed_source_sha256"], "actual_source_pins")
    artifact_refs = {
        name: ref(raw) for name, raw in files.items() if name not in ("result.json", "COMPLETE")
    }
    require(result["artifact_refs"] == artifact_refs, "exact_artifact_inventory")
    require(result["calls"] == EXPECTED_CALLS, "actual_entrypoint_counts")
    require(result["reuse_rejected"] is True, "reuse_not_rejected")
    require(
        type(result["elapsed_ns"]) is int and 0 < result["elapsed_ns"] <= 180000000000,
        "child_clock",
    )
    require(
        result["rlimits"]
        == {"CPU": [120, 120], "AS": [536870912, 536870912], "FSIZE": [16777216, 16777216]},
        "effective_rlimits",
    )
    require(result["scope"] == "software_fixture_only_no_training_or_GPU", "scope")
    marker = decode(files["COMPLETE"])
    expected_marker = {
        "protocol": "fixture-s2d-actual-complete-v1",
        "result_ref": ref(files["result.json"]),
    }
    require(marker == expected_marker and decode(stdout) == marker, "completion_marker_stdout")
    invocation = decode(files["invocation.json"])
    require(invocation["gate_ref"] == ref(gate_raw) and invocation["attempts"] == 1, "invocation")
    for name in ("joint", "plan", "input"):
        require(ref(files[name + ".json"]) == gate["reference_refs"][name], "frozen_" + name)
    blob_names = set()
    blobs = {}
    for name, raw in files.items():
        if name.startswith("blobs/"):
            require(name == "blobs/" + sha(raw) + ".bin" and raw, "content_addressed_blob")
            require(sha(raw) not in blobs, "duplicate_blob")
            blobs[sha(raw)] = raw
            blob_names.add(name)
    require(set(files) == required | blob_names, "unexpected_publication_file")

    def resolve(reference):
        require(type(reference) is dict and set(reference) == {"bytes", "sha256"}, "raw_ref_shape")
        raw = blobs.get(reference["sha256"])
        require(raw is not None and ref(raw) == reference, "unresolved_raw_ref")
        return raw

    resolved = 0

    def walk(value):
        nonlocal resolved
        if type(value) is dict:
            if set(value) == {"bytes", "sha256"}:
                resolve(value)
                resolved += 1
            else:
                for child in value.values():
                    walk(child)
        elif type(value) is list:
            for child in value:
                walk(child)

    joint, plan, execution, outcome = [
        decode(files[name + ".json"]) for name in ("joint", "plan", "execution", "outcome")
    ]
    for value in (joint, plan, execution, outcome):
        walk(value)
    inp = domain("fixture-s2c-input-v2", files["input.json"])
    joint_sha = domain("fixture-s2d-software-joint-v1", files["joint.json"])
    plan_sha = domain("fixture-s2d-software-plan-v1", files["plan.json"])
    execution_sha = domain("fixture-s2d-software-execution-v1", files["execution.json"])
    require(plan["joint_pool_sha256"] == joint_sha, "plan_joint_binding")
    require(
        execution["joint_pool_sha256"] == joint_sha
        and execution["adapter_plan_sha256"] == plan_sha,
        "execution_binding",
    )
    require(
        execution["source_sha256"] == gate["installed_source_sha256"], "execution_source_binding"
    )
    require(execution["solver_input_ref"] == ref(files["input.json"]), "execution_input_ref")
    require(
        outcome["joint_pool_sha256"] == joint_sha
        and outcome["adapter_plan_sha256"] == plan_sha
        and outcome["execution_sha256"] == execution_sha,
        "outcome_binding",
    )
    require(outcome["solver_input_ref"] == ref(files["input.json"]), "outcome_input_ref")
    state = outcome["state"]
    require(
        state in ("software_graph_feasible", "quota_infeasible"), "no_checked_allocation_result"
    )
    require(outcome["failure"] is None and outcome["checker_state"] == state, "checked_outcome")
    observation = decode(resolve(outcome["solve_observation_ref"]))
    walk(observation)
    require(
        observation["solver_call_started"] is True and observation["checker_call_started"] is True,
        "started_flags",
    )
    require(
        observation["input_ref"] == ref(files["input.json"])
        and observation["expected_input_domain_sha256"] == inp,
        "observation_input",
    )
    require(
        observation["proof_capture_complete"] is True
        and observation["observed_delivery_count"] == len(outcome["proof_refs"])
        and observation["delivered_proofs"] == outcome["proof_refs"],
        "complete_delivery",
    )
    for side in ("solver", "checker"):
        metadata = observation[side]
        require(
            type(metadata) is dict
            and metadata["state"] == state
            and metadata["verified_input_sha256"] == inp
            and metadata["early_failure_raw_ref"] is None,
            "actual_" + side + "_metadata",
        )
        require(
            metadata["hard_CPU_or_AS_isolation_proven"] is False, "no_semantic_hard_isolation_claim"
        )
        elapsed = float.fromhex(metadata["wall_seconds_hex"])
        require(math.isfinite(elapsed) and elapsed >= 0, "actual_elapsed")
    require(observation["checker"]["operational_stop"] is None, "no_checker_stop")
    proofs = []
    for packet in outcome["proof_refs"]:
        kind = packet["kind"]
        require(kind in ("local", "family", "summary"), "proof_kind")
        raw = resolve(packet["raw_ref"])
        require(
            packet["domain_sha256"]
            == domain(
                "fixture-s2c-"
                + (
                    "local-proof"
                    if kind == "local"
                    else "family-proof"
                    if kind == "family"
                    else "summary"
                )
                + "-v2",
                raw,
            ),
            "proof_domain",
        )
        proofs.append((kind, decode(raw)))
    require(0 < len(proofs) <= 5 and proofs[-1][0] == "summary", "summary_last")
    summary = proofs[-1][1]
    require(
        proofs[0][0] == "local" and all(kind == "family" for kind, _ in proofs[1:-1]), "proof_order"
    )
    require(
        summary["local_proof_sha256"] == outcome["proof_refs"][0]["domain_sha256"],
        "summary_local_proof_binding",
    )
    expected_families = []
    for i, (_, proof) in enumerate(proofs[1:-1], start=1):
        expected_families.append(
            {
                "family": proof["family"],
                "family_proof_sha256": outcome["proof_refs"][i]["domain_sha256"],
            }
        )
    require(summary["family_proofs"] == expected_families, "summary_family_proof_binding")
    require(all(proof["input_sha256"] == inp for _, proof in proofs), "all_proof_input_binding")
    require(summary["state"] == state and summary["input_sha256"] == inp, "summary_binding")
    if state == "quota_infeasible":
        require(
            outcome["selection"] is None and summary["selected_refs"] == [],
            "no_infeasible_selection",
        )
    else:
        selected = outcome["selection"]
        require(type(selected) is list and len(selected) == 23, "selected_count")
        graph = decode(files["input.json"])
        groups = {g["group_id"]: g for g in graph["groups"]}
        bindings = {g["group_id"]: g["binding_sha256"] for g in plan["primary_groups"]}
        require(len({(r["group_id"], r["slot"]) for r in selected}) == 23, "unique_selected_slots")
        reconstructed_summary = []
        for row in selected:
            group = groups[row["group_id"]]
            matches = [
                r
                for r in group["candidates"]
                if r["catalog_id"] == row["catalog_id"] and r["position"] == row["position"]
            ]
            require(len(matches) == 1, "selected_position")
            original = matches[0]
            require(
                original["state"] == "graded"
                and original["locally_eligible"]
                and original["active_tier_eligible"],
                "selected_eligible",
            )
            map_digest = domain("fixture-s2c-map-v2", canonical(original["candidate_map"]))
            require(row["full_map_resource_sha256"] == map_digest, "selected_full_map")
            reconstructed_summary.append(
                {
                    "group_id": row["group_id"],
                    "slot": row["slot"],
                    "candidate_ref": {
                        "catalog_id": row["catalog_id"],
                        "position": row["position"],
                        "descriptor_sha256": row["descriptor_sha256"],
                        "admitted_sha256": row["admitted_final_ref"]["sha256"],
                        "map_resource_sha256": map_digest,
                    },
                }
            )
            require(
                row["slot"] == row["catalog_id"]
                and row["binding_sha256"] == bindings[row["group_id"]],
                "selected_binding",
            )
            require(
                row["ticks"] == original["ticks"]
                and row["descriptor_sha256"] == original["descriptor_sha256"]
                and row["critical_predicates"] == original["critical_predicates"],
                "selected_original_metadata",
            )
            require(
                resolve(row["admitted_final_ref"])
                == original["admitted_final_json"].encode("utf-8"),
                "selected_original_bytes",
            )

        def key(row):
            return row["group_id"], row["slot"]

        require(
            sorted(reconstructed_summary, key=key) == sorted(summary["selected_refs"], key=key),
            "summary_selected_exact",
        )
        for gid, group in groups.items():
            chosen = [r for r in selected if r["group_id"] == gid]
            slots = {r["slot"] for r in chosen}
            required_slots = {"exact", "equivalent", "critical", "base_control"}
            allowed_slots = set(required_slots)
            if group["family"] == "p1":
                allowed_slots.add("panel_p1_75")
            elif group["family"] == "sw":
                required_slots.update(("panel_sw_25", "panel_sw_50"))
                allowed_slots.update(("panel_sw_25", "panel_sw_50"))
            require(required_slots <= slots <= allowed_slots, "fixed_selected_slots")
            require(
                len({r["admitted_final_ref"]["sha256"] for r in chosen}) == len(chosen),
                "selected_unique_bytes",
            )
            negative = [r for r in chosen if r["slot"] not in ("exact", "equivalent")]
            require(
                len({r["full_map_resource_sha256"] for r in negative}) == len(negative),
                "selected_unique_negative_maps",
            )
        require(sum(r["slot"] == "panel_p1_75" for r in selected) == 1, "fixed_P1_panel_quota")
    return {
        "status": "checked_software_allocation_bytes_accepted",
        "state": state,
        "resolved_raw_refs": resolved,
        "artifact_count": len(files),
        "semantic_checker_rerun": False,
        "GPU": False,
        "training": False,
    }
