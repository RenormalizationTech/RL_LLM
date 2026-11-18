"""Trusted outer monotonic observer; one supervised invocation, no retries."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/angkunwu/Documents/RL_LLM")
GATE = ROOT / "results/reviews/judge_fixture_s2d_actual_execution_approval_v1.json"
PARENT = ROOT / "results/reviews/run_s2d_actual_pm_v2.py"
RECEIPT = ROOT / "results/reviews/judge_fixture_s2d_actual_outer_observation_v1.json"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    started = time.monotonic_ns()
    gate_raw = GATE.read_bytes()
    gate = json.loads(gate_raw)
    own_name = str(Path(__file__).relative_to(ROOT))
    if gate["status"] != "authorized_one_cpu_attempt" or RECEIPT.exists():
        raise ValueError("fresh_authorized_original_required")
    if sha(Path(__file__).read_bytes()) != gate["fixed_inputs_sha256"][own_name]:
        raise ValueError("outer_capture_source_pin")
    if sha(PARENT.read_bytes()) != gate["source_sha256"][str(PARENT.relative_to(ROOT))]:
        raise ValueError("outer_parent_pin")
    command = [sys.executable, "-I", "-B", str(PARENT), "--execute-original"]
    # Streams are inherited by the trusted command tool; the parent retains bounded raw logs.
    process = subprocess.run(command, cwd=ROOT, timeout=179, check=False)
    elapsed = time.monotonic_ns() - started
    record = {
        "protocol": "fixture-s2d-actual-outer-observation-v1",
        "actual_parent_exit": process.returncode,
        "observed_parent_whole_elapsed_ns": elapsed,
        "gate_sha256": sha(gate_raw),
        "outer_source_sha256": sha(Path(__file__).read_bytes()),
        "command": command,
        "wall_budget_ns": 180000000000,
        "status": "parent_exited_zero" if process.returncode == 0 else "failed_original_preserved",
        "descendant_cleanup_proven_by_this_outer_observer": False,
    }
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(raw) > 65536:
        raise ValueError("receipt_bound")
    fd = os.open(RECEIPT, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(RECEIPT.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    if not 0 < time.monotonic_ns() - started <= 180000000000:
        raise ValueError("whole_outer_deadline")
    print(
        json.dumps(
            {
                "outer_record_sha256": sha(raw),
                "whole_elapsed_ns_after_receipt": time.monotonic_ns() - started,
                "actual_parent_exit": process.returncode,
            }
        )
    )
    if process.returncode:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
