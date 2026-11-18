"""Four existing accepted serializer roundtrips; no reward/SQL/worker/model work."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APPROVAL = ROOT / "results/reviews/t9_cpu_t1b_policy_serializer_readback_approval_v1.json"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def no_execution(event, args):
    if event in ("subprocess.Popen", "sqlite3.connect", "socket.__new__", "socket.connect"):
        raise AssertionError("execution forbidden in policy serializer readback")


def main():
    assert Path(sys.prefix).name == ".venv-judge-fixture-s1-core" and sys.dont_write_bytecode
    approval = json.loads(APPROVAL.read_bytes())
    handoff_path = ROOT / approval["core_handoff"]
    assert sha(handoff_path.read_bytes()) == approval["core_handoff_sha256"]
    handoff = json.loads(handoff_path.read_bytes())
    pins = handoff["all_packaged_source_sha256"]
    assert len(pins) == 58
    site = Path(sys.prefix) / "lib/python3.13/site-packages"

    def verify_sources():
        for name, digest in pins.items():
            assert sha((site / Path(name).relative_to("src")).read_bytes()) == digest

    verify_sources()
    sys.addaudithook(no_execution)
    from cmt_rl.judge_contracts import FrozenJudgeSpec
    from cmt_rl.judge_cache_contracts import RetryPolicy
    from cmt_rl.reward_ledger_contracts import RewardPolicy, model_bytes
    kinds = {"mock-judge-spec.json": FrozenJudgeSpec, "retry-policy.json": RetryPolicy,
             "reward-policy-K1.json": RewardPolicy, "reward-policy-K2.json": RewardPolicy}
    assert set(kinds) == set(approval["input_refs"])
    out = ROOT / approval["output_prefix"]
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for name, cls in kinds.items():
        ref = approval["input_refs"][name]
        expected = (ROOT / ref["path"]).read_bytes()
        assert len(expected) == ref["bytes"] and sha(expected) == ref["sha256"]
        value = cls.from_json(expected)
        actual = model_bytes(value)
        with (out / name).open("xb") as stream:
            stream.write(actual)
        results.append({"name": name, "bytes": len(actual), "sha256": sha(actual),
                        "matches_independent_expectation": actual == expected})
    verify_sources()
    report = {"status": "passed" if all(r["matches_independent_expectation"] for r in results) else "mismatch",
              "top_level_roundtrips": 4, "actual_outputs": results,
              "approval_sha256": sha(APPROVAL.read_bytes()), "script_sha256": sha(Path(__file__).read_bytes()),
              "accepted_core_sources_verified_before_and_after": 58,
              "SQL_subprocess_socket_audit_traps_active": True,
              "build_snapshot_reward_worker_provider_model_GPU_calls": 0}
    with (out / "report.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    assert report["status"] == "passed"


if __name__ == "__main__":
    main()
