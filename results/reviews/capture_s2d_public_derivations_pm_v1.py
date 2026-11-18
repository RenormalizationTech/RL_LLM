"""Capture frozen existing public rendering APIs for the seven manual software cases."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/judge-fixtures/s2d/public-derivations-v1"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    assert Path(sys.prefix).name == ".venv-judge-fixture-s2b-core"
    handoff = json.loads((ROOT / "artifacts/judge-fixtures/s2b/implementation/handoff.json").read_bytes())
    for name, digest in handoff["all_packaged_source_sha256"].items():
        path = Path(sys.prefix) / "lib/python3.13/site-packages" / Path(name).relative_to("src")
        assert sha(path.read_bytes()) == digest
    from cmt_rl.dataset_build import render_public
    from cmt_rl.dataset_pool import opaque_problem
    from cmt_rl.private_rubric_contracts import PROBLEM_ADAPTER
    from cmt_rl.public_tasks import answer_contract_for

    source = ROOT / "results/reviews/judge_fixture_s2b_software_bindings.json"
    bindings = json.loads(source.read_bytes())["bindings"]
    assert len(bindings) == 7
    OUT.mkdir(parents=True, exist_ok=False)
    files, cases = {}, []

    def save(name, raw):
        assert 0 < len(raw) <= 65536
        with (OUT / name).open("xb") as stream:
            stream.write(raw)
        files[name] = {"bytes": len(raw), "sha256": sha(raw)}
        return {"path": name, **files[name]}

    for item in bindings:
        cid = item["binding"]["software_case_id"]
        original = PROBLEM_ADAPTER.validate_json(item["problem_json"])
        public = opaque_problem(original)
        prompt = render_public(public)
        contract = answer_contract_for(public)
        assert original.problem_id == json.loads(item["problem_json"])["problem_id"]
        cases.append({"case_id": cid, "example_id": public.problem_id,
                      "public_problem_raw_ref": save(cid + "--problem.json", public.model_dump_json().encode()),
                      "prompt_raw_ref": save(cid + "--prompt.txt", prompt.encode()),
                      "answer_contract_raw_ref": save(cid + "--contract.json", contract.model_dump_json().encode())})
    assert not any(name.split(".")[0] in {"torch", "transformers", "peft", "trl"} for name in sys.modules)
    report = {"status": "captured_existing_public_API_derivations_for_reference_only", "cases": cases,
              "files": files, "aggregate_bytes": sum(r["bytes"] for r in files.values()),
              "source_sha256": sha(Path(__file__).read_bytes()),
              "binding_input_sha256": sha(source.read_bytes()),
              "no_fake_dataset_PublicTask": True, "new_adapter_or_solver_or_certification": False,
              "production_data_or_native_or_GPU": False}
    with (OUT / "manifest.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "cases": len(cases), "files": len(files),
                      "bytes": report["aggregate_bytes"]}))


if __name__ == "__main__":
    main()
