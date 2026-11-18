"""Installed solver comparison with independently audited preimplementation packets.

Not a calibration or custody adapter. Only frozen abstract software graphs are
used. Rehashed proof attacks test semantic validation past external hash gates.
"""

import copy
import hashlib
import json
from pathlib import Path
import sys

from cmt_rl.fixture_solver import check_abstract, solve_abstract
from cmt_rl.fixture_solver_contracts import PacketRef


def C(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


DOMAINS = {"input": "fixture-s2c-input-v2", "local": "fixture-s2c-local-proof-v2",
           "family": "fixture-s2c-family-proof-v2", "summary": "fixture-s2c-summary-v2"}


def H(kind, raw):
    return sha(DOMAINS[kind].encode() + b"\0" + raw)


def proofs(local, family, summary):
    """Rebind the complete acyclic proof chain after a semantic mutation."""
    local, family, summary = copy.deepcopy((local, family, summary))
    local_raw = C(local)
    local_hash = H("local", local_raw)
    family["local_proof_sha256"] = local_hash
    family_raw = C(family)
    summary["local_proof_sha256"] = local_hash
    summary["family_proofs"][0]["family_proof_sha256"] = H("family", family_raw)
    raws = (local_raw, family_raw, C(summary))
    refs = tuple(PacketRef(kind, len(raw), H(kind, raw))
                 for kind, raw in zip(("local", "family", "summary"), raws, strict=True))
    return raws, refs


def main():
    if Path(sys.prefix).name != ".venv-judge-fixture-s2c-core-v3":
        raise RuntimeError("Only new installed66-core environment is allowed")
    import cmt_rl.fixture_solver as installed
    if not Path(installed.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("Editable source shadow")
    handoff_path = Path("artifacts/judge-fixtures/s2c/implementation/handoff-v3.json")
    handoff = json.loads(handoff_path.read_bytes())
    for name, expected in handoff["all_packaged_source_sha256"].items():
        target = Path(sys.prefix) / "lib/python3.13/site-packages" / Path(name).relative_to("src")
        assert sha(target.read_bytes()) == expected
    reference = json.loads(Path("results/reviews/judge_fixture_s2c_abstract_reference.json").read_bytes())
    zero = json.loads(Path("results/reviews/judge_fixture_s2c_zero_min_reference.json").read_bytes())
    cases = reference["cases"] + [{"name": "zero_min", "files": zero["files"]}]
    checked, attacks = [], []
    for case in cases:
        raw = {kind: Path(info["path"]).read_bytes() for kind, info in case["files"].items()}
        for kind, value in raw.items():
            assert sha(value) == case["files"][kind]["raw_sha256"]
        expected = H("input", raw["input"])
        result = solve_abstract(raw["input"], expected)
        assert result.state == "software_graph_feasible" and result.failure is None
        assert len(result.packets) == 3
        assert tuple(p.raw for p in result.packets) == tuple(raw[k] for k in ("local", "family", "summary"))
        actual_refs = tuple(p.ref for p in result.packets)
        good = check_abstract(raw["input"], expected, tuple(p.raw for p in result.packets), actual_refs)
        assert good.state == "software_graph_feasible" and good.failure is None
        checked.append({"case": case["name"], "packets": 3, "counters": dict(result.execution.counters)})
        base = tuple(json.loads(raw[k]) for k in ("local", "family", "summary"))
        mutations = []
        local, family, summary = copy.deepcopy(base)
        family["forward_layers"][-1] = "00" * (len(family["forward_layers"][-1]) // 2)
        mutations.append(("false_empty_terminal", local, family, summary))
        local, family, summary = copy.deepcopy(base)
        family["suffix_layers"][0] = "00" * (len(family["suffix_layers"][0]) // 2)
        mutations.append(("false_empty_suffix", local, family, summary))
        local, family, summary = copy.deepcopy(base)
        family["actual_algebraic_count"] += 1
        mutations.append(("wrong_actual_unsaturated_count", local, family, summary))
        local, family, summary = copy.deepcopy(base)
        summary["selected_refs"] = summary["selected_refs"][:-1]
        mutations.append(("missing_original_slot", local, family, summary))
        local, family, summary = copy.deepcopy(base)
        local["groups"][0]["profiles"][0]["slot_candidates"][0]["candidate_refs"] = []
        mutations.append(("omitted_graph_edge", local, family, summary))
        for label, local, family, summary in mutations:
            raws, refs = proofs(local, family, summary)
            bad = check_abstract(raw["input"], expected, raws, refs)
            assert bad.state == "input_integrity_error", (case["name"], label, bad)
            attacks.append(case["name"] + ":" + label)
        for purpose, role in (("catalog_metadata", "software"),
                              ("abstract_software_graph", "judge_rubric_tuning"),
                              ("abstract_software_graph", "judge_acceptance")):
            body = json.loads(raw["input"])
            body.update(purpose=purpose, role=role)
            bad_raw = C(body)
            bad = solve_abstract(bad_raw, H("input", bad_raw))
            assert bad.state == "input_integrity_error" and not bad.packets
            attacks.append(case["name"] + ":scope:" + purpose + ":" + role)
    report = {"schema_version": 1, "scope": "Installed abstract solver only, no actual catalog or custody authority",
              "handoff_sha256": sha(handoff_path.read_bytes()), "checked": checked,
              "rehash_and_scope_attacks_rejected": attacks, "GPU_or_native_model_calls": 0,
              "hard_CPU_AS_isolation_proven": False}
    Path("results/reviews/judge_fixture_s2c_installed_pm_audit_v3.json").open("x").write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"cases": len(checked), "attacks": len(attacks), "status": "passed"}))


if __name__ == "__main__":
    main()
