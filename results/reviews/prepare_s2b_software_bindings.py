"""Freeze existing seven manually audited cases, without deriving/certifying truth."""

import hashlib
import json
from pathlib import Path

from audit_judge_fixture_s1 import problem_for
from cmt_rl.private_rubric_contracts import canonical, problem_bytes


def H(domain, value):
    return hashlib.sha256(domain.encode() + b"\0" + canonical(value)).hexdigest()


def main():
    source = Path("results/reviews/judge_fixture_s1_pm_cases.json")
    old = json.loads(source.read_bytes())
    corpus_paths = {
        "p1": Path("results/reviews/p1_reference_fixtures.json"),
        "sw": Path("results/reviews/sw_reference_fixtures.json"),
        "operator": Path("results/reviews/boson_reference_fixtures.json"),
    }
    seen, rows = set(), []
    for case in old["cases"]:
        key = (case["family"], case["anchor"]["id"])
        if key in seen:
            continue
        seen.add(key)
        corpus = corpus_paths[case["family"]]
        values = json.loads(corpus.read_bytes())
        anchor = next(r for r in values["fixtures"] if r["id"] == key[1])
        assert anchor == case["anchor"]
        problem = problem_for(case)
        raw_problem = problem_bytes(problem)
        proposed = case["proposed_truth_final"].encode("utf-8")
        binding = dict(schema_version=1, scope="software_fixture_only",
                       software_purpose="manual_software", software_case_id="pm-" + key[1],
                       corpus_file_sha256=hashlib.sha256(corpus.read_bytes()).hexdigest(),
                       corpus_case_name=key[1], problem_sha256=hashlib.sha256(raw_problem).hexdigest(),
                       proposed_final_sha256=hashlib.sha256(proposed).hexdigest())
        rows.append(dict(binding=binding, binding_sha256=H("fixture-s2b-case-binding-v1", binding),
                         corpus_path=str(corpus), problem_json=raw_problem.decode("utf-8"),
                         proposed_final_json=proposed.decode("utf-8"),
                         family=case["family"], task=getattr(problem, "task", case["family"])))
    assert len(rows) == 7
    report = dict(schema_version=1, decision="PM approved existing manual software binding allowlist only",
                  authority="Hashes and declared cases only; no VerifiedTruth/certificate or S3 row grant. Future harness must obtain fresh unchanged S1 process-local authority.",
                  preparation_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  inputs_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                 [source, Path("results/reviews/audit_judge_fixture_s1.py"),
                                  Path("results/reviews/judge_fixture_s1_acceptance.json"), *corpus_paths.values()]},
                  bindings=rows, new_physics_groups=0, production_rows=False,
                  certification_or_oracle_calls=0)
    destination = Path("results/reviews/judge_fixture_s2b_software_bindings.json")
    with destination.open("x") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(path=str(destination), cases=len(rows),
                          sha256=hashlib.sha256(destination.read_bytes()).hexdigest())))


if __name__ == "__main__":
    main()
