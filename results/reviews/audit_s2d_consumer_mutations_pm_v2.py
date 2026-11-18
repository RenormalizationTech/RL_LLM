"""Rehashed mutation controls on a genuine completed output; no semantic calls or writes to it."""

import copy
import importlib.util
import json
from pathlib import Path

ROOT = Path("/home/angkunwu/Documents/RL_LLM")
CONSUMER = ROOT / "results/reviews/consume_s2d_actual_pm_v3.py"
OUTPUT = ROOT / "artifacts/judge-fixtures/s2d/actual-integration-v1"
GATE = ROOT / "results/reviews/judge_fixture_s2d_actual_execution_approval_v1.json"


def main():
    spec = importlib.util.spec_from_file_location("s2d_independent_consumer", CONSUMER)
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    original = {
        str(p.relative_to(OUTPUT)): p.read_bytes() for p in OUTPUT.rglob("*") if p.is_file()
    }
    gate_raw = GATE.read_bytes()
    gate = c.decode(gate_raw)
    identity = c.decode(original["result.json"])["output_identity"]
    stdout = original["COMPLETE"]
    positive = c.validate(original, stdout, gate, gate_raw, identity)
    cases = []
    for label, kind in [
        ("version_bool", "result"),
        ("version_float", "result"),
        ("solve_count_bool", "result"),
        ("solve_count_float", "result"),
        ("rlimit_float", "result"),
        ("artifact_bytes_float", "result"),
        ("identity_inode_float", "result"),
        ("observed_count_float", "observation"),
        ("outcome_ref_bytes_float", "outcome"),
        ("selected_position_alias", "outcome"),
        ("selected_ticks_float", "outcome"),
        ("selected_map_wrong", "outcome"),
        ("selected_raw_wrong", "outcome"),
        ("foreign_checker_input", "observation"),
    ]:
        files = dict(original)
        result = c.decode(files["result.json"])
        outcome = c.decode(files["outcome.json"])
        observation = c.decode(
            files["blobs/" + outcome["solve_observation_ref"]["sha256"] + ".bin"]
        )
        if label == "version_bool":
            result["schema_version"] = True
        elif label == "version_float":
            result["schema_version"] = 1.0
        elif label == "solve_count_bool":
            result["calls"]["actual_solve"] = True
        elif label == "solve_count_float":
            result["calls"]["actual_solve"] = 1.0
        elif label == "rlimit_float":
            result["rlimits"]["CPU"][0] = 120.0
        elif label == "artifact_bytes_float":
            result["artifact_refs"]["outcome.json"]["bytes"] = float(
                result["artifact_refs"]["outcome.json"]["bytes"]
            )
        elif label == "identity_inode_float":
            key = "ino" if "ino" in result["output_identity"] else "inode"
            result["output_identity"][key] = float(result["output_identity"][key])
        elif label == "observed_count_float":
            observation["observed_delivery_count"] = float(observation["observed_delivery_count"])
        elif label == "foreign_checker_input":
            observation["checker"]["verified_input_sha256"] = "f" * 64
        elif label == "outcome_ref_bytes_float":
            outcome["solver_input_ref"]["bytes"] = float(outcome["solver_input_ref"]["bytes"])
        elif label == "selected_position_alias":
            row = outcome["selection"][0]
            row["position"] = (
                bool(row["position"]) if row["position"] in (0, 1) else float(row["position"])
            )
        elif label == "selected_ticks_float":
            outcome["selection"][0]["ticks"] = float(outcome["selection"][0]["ticks"])
        elif label == "selected_map_wrong":
            outcome["selection"][0]["full_map_resource_sha256"] = "f" * 64
        elif label == "selected_raw_wrong":
            outcome["selection"][0]["admitted_final_ref"] = copy.deepcopy(
                outcome["selection"][1]["admitted_final_ref"]
            )
        if kind == "observation":
            raw = c.canonical(observation)
            files["blobs/" + c.sha(raw) + ".bin"] = raw
            outcome["solve_observation_ref"] = c.ref(raw)
        if kind in ("observation", "outcome"):
            files["outcome.json"] = c.canonical(outcome)
            result["artifact_refs"] = {
                name: c.ref(raw)
                for name, raw in files.items()
                if name not in ("result.json", "COMPLETE")
            }
        files["result.json"] = c.canonical(result)
        files["COMPLETE"] = c.canonical(
            {
                "protocol": "fixture-s2d-actual-complete-v1",
                "result_ref": c.ref(files["result.json"]),
            }
        )
        try:
            c.validate(files, files["COMPLETE"], gate, gate_raw, identity)
        except (ValueError, TypeError, KeyError) as exc:
            cases.append({"mutation": label, "rejected": True, "reason": str(exc)[:128]})
        else:
            raise AssertionError("mutation admitted: " + label)
    report = {
        "status": "passed_genuine_positive_and_rehashed_metadata_negatives",
        "positive": positive,
        "controls": cases,
        "original_output_modified": False,
        "semantic_solver_checker_calls": 0,
        "scope": "Independent source-bound byte consumer only",
    }
    path = ROOT / "results/reviews/judge_fixture_s2d_PM_consumer_mutations_v2.json"
    with path.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
