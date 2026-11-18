"""One prospectively gated CPU original; exact supervision helper, independent byte consumer."""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/home/angkunwu/Documents/RL_LLM")
GATE = ROOT / "results/reviews/judge_fixture_s2d_actual_execution_approval_v2.json"
HELPER = ROOT / "results/reviews/s2d_outer_mechanism_pm_v1.py"
HELPER_SHA = "71f61794b9a1152f1e462d38005b112050faf042ab504c9eb43aaac03c439a2a"
CONSUMER = ROOT / "results/reviews/consume_s2d_actual_pm_v3.py"
CHILD = ROOT / "tools/judge_fixture_solver/child_software_adapter_v2.py"
OUTPUT = ROOT / "artifacts/judge-fixtures/s2d/actual-integration-v2"
AUDIT = ROOT / "artifacts/judge-fixtures/s2d/actual-integration-pm-v2"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-original", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.execute_original == args.check_only:
        raise ValueError("choose_check_or_execute")
    # The anchor precedes source/input/runtime preflight and remains fixed through cleanup.
    started = time.monotonic_ns()
    import hashlib

    if hashlib.sha256(HELPER.read_bytes()).hexdigest() != HELPER_SHA:
        raise ValueError("supervision_helper_pin")
    h = load(HELPER, "s2d_reviewed_supervision")

    def clock():
        h.require(0 <= time.monotonic_ns() - started <= h.WALL_NS, "whole_original_deadline")

    gate_raw = h.read(GATE, h.RESERVE)
    gate = h.decode(gate_raw, h.RESERVE)
    h.require(gate["status"] == "authorized_one_cpu_attempt", "execution_grant_required")
    h.require(type(gate["attempts"]) is int and gate["attempts"] == 1, "fixed_attempt")
    h.require(
        gate["output_path"] == str(OUTPUT) and gate["audit_path"] == str(AUDIT),
        "fixed_output_paths",
    )
    env_path = ROOT / ".venv-judge-fixture-s2d-core-v3"
    h.require(gate["env_path"] == str(env_path), "fixed_cpu_environment")
    expected_harness = {str(p.relative_to(ROOT)) for p in (Path(__file__), HELPER, CONSUMER, CHILD)}
    h.require(set(gate["source_sha256"]) == expected_harness, "exact_harness_sources")
    for name, digest in gate["source_sha256"].items():
        clock()
        h.require(h.sha(h.read(ROOT / name, h.CAP)) == digest, "harness_source_pin")
    for name, digest in gate["fixed_inputs_sha256"].items():
        clock()
        h.require(h.sha(h.read(ROOT / name, h.CAP)) == digest, "frozen_input_pin")
    site = env_path / "lib/python3.13/site-packages"
    h.require(len(gate["installed_source_sha256"]) == 68, "source_count")
    for name, digest in gate["installed_source_sha256"].items():
        clock()
        relative = Path(name).relative_to("src")
        h.require(h.sha(h.read(site / relative, h.CAP)) == digest, "installed_source_pin")
        h.require(h.sha(h.read(ROOT / name, h.CAP)) == digest, "workspace_source_pin")
    for key, leaf in (
        ("joint", "joint.json"),
        ("plan", "plan.json"),
        ("input", "solver-input.json"),
    ):
        raw = h.read(
            ROOT / "artifacts/judge-fixtures/s2d/actual-independent-reference-v3" / leaf, h.CAP
        )
        h.require(h.ref(raw) == gate["reference_refs"][key], "reference_pin")
    consumer = load(CONSUMER, "s2d_independent_byte_consumer")
    # Loading reviewed helpers must not import native/model/allocation product modules.
    h.require(
        not any(
            name.split(".")[0]
            in {
                "torch",
                "numpy",
                "cmt_rl",
                "cmt_verifier",
                "transformers",
                "trl",
                "peft",
                "datasets",
            }
            for name in sys.modules
        ),
        "parent_import_boundary",
    )
    clock()
    if args.check_only:
        print(json.dumps({"status": "preflight_only_no_launch", "gate_ref": h.ref(gate_raw)}))
        return
    h.require(not os.path.lexists(OUTPUT) and not os.path.lexists(AUDIT), "fresh_original_prefixes")
    audit = h.Owned(AUDIT, create=True)
    native = None
    try:
        command = [str(env_path / "bin/python"), "-I", "-B", str(CHILD), "--gate", str(GATE)]
        # Allow only a small explicit environment: no provider credentials or user Python paths.
        env = {
            key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "TZ") if key in os.environ
        }
        env.update(
            CUDA_VISIBLE_DEVICES="-1",
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            TOKENIZERS_PARALLELISM="false",
        )
        audit.write(
            "audit-invocation.json",
            h.encode(
                {
                    "protocol": "fixture-s2d-pm-original-v1",
                    "gate_ref": h.ref(gate_raw),
                    "command": command,
                    "attempts": 1,
                    "audit_identity": audit.identity,
                    "started_wall_ns": time.time_ns(),
                    "limits": {
                        "wall_ns": h.WALL_NS,
                        "combined_bytes": h.CAP,
                        "tree_entries": 256,
                        "tree_depth": 3,
                    },
                }
            ),
        )
        observation, stdout, native = h.capture(command, env, audit, OUTPUT, started)
        h.require(observation["parent_exit"] == 0, "actual_child_nonzero")
        clock()
        settled = native.snapshot(contents=True, clock=clock)
        validation = consumer.validate(settled, stdout, gate, gate_raw, native.identity)
        clock()
        # Retain same trusted live FD and independently verify exact settled bytes after audit.
        h.require(native.snapshot(contents=True, clock=clock) == settled, "publication_changed")
        h.require(
            audit.snapshot(contents=False) + native.snapshot(contents=False)
            <= h.CAP - 2 * h.RESERVE,
            "combined_evidence_budget",
        )
        outcome = {
            "protocol": "fixture-s2d-pm-actual-outcome-v1",
            "status": "accepted_pending_actual_outer_exit0",
            "gate_ref": h.ref(gate_raw),
            "validation": validation,
            "owned_output_identity": native.identity,
            "audit_identity": audit.identity,
            "actual_child_exit": observation["parent_exit"],
            "actual_child_elapsed_ns": observation["parent_elapsed_ns"],
            "file_refs": {name: h.ref(raw) for name, raw in sorted(settled.items())},
            "whole_elapsed_ns": time.monotonic_ns() - started,
            "full_child_launch_history_proven": False,
            "GPU": False,
        }
        receipt = audit.write("audit-outcome.json", h.encode(outcome))
        clock()
        print(
            h.encode(
                {
                    "status": "audit_completed",
                    "receipt_ref": receipt,
                    "whole_elapsed_ns": time.monotonic_ns() - started,
                }
            ).decode()
        )
        clock()
    except BaseException as exc:
        try:
            audit.write(
                "audit-failure.json",
                h.encode(
                    {
                        "status": "failed_original_preserved_no_retry",
                        "error_type": type(exc).__name__,
                        "reason": str(exc)[:1024],
                        "whole_elapsed_ns": time.monotonic_ns() - started,
                    }
                ),
            )
        except (OSError, ValueError):
            pass
        raise
    finally:
        if native is not None:
            native.close()
        audit.close()
        clock()


if __name__ == "__main__":
    main()
