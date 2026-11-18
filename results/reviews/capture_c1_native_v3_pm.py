"""Retain actual outer-wrapper streams, exit and wall time for the one v3 diagnostic."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/angkunwu/Documents/RL_LLM")
GATE = ROOT / "results/reviews/t9_cpu_c1_execution_approval_v3.json"
OUTPUT = ROOT / "artifacts/t9-cpu-recovery/c1-native-root-capture-v3"
WRAPPER = ROOT / "results/reviews/audit_c1_native_original_pm_v3.py"
COMMAND = [
    str(ROOT / ".venv-t9-cpu-recovery/bin/python"),
    "-I",
    "-B",
    str(WRAPPER),
    "--execute-original",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-one", action="store_true", required=True)
    parser.parse_args()
    raw = GATE.read_bytes()
    gate = json.loads(raw)
    for path in (Path(__file__).resolve(), WRAPPER):
        name = str(path.relative_to(ROOT))
        if gate["input_sha256"].get(name) != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("capture_source_pin_mismatch")
    start = time.monotonic_ns()
    OUTPUT.mkdir(exist_ok=False)
    invocation = {
        "command": COMMAND,
        "gate_sha256": hashlib.sha256(raw).hexdigest(),
        "attempts": 1,
        "retry": False,
    }
    with (OUTPUT / "invocation.json").open("x") as handle:
        json.dump(invocation, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    with (
        (OUTPUT / "outer.stdout").open("xb") as stdout,
        (OUTPUT / "outer.stderr").open("xb") as stderr,
    ):
        result = subprocess.run(
            COMMAND, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, check=False
        )
        elapsed = time.monotonic_ns() - start
        for handle in (stdout, stderr):
            handle.flush()
            os.fsync(handle.fileno())
    refs = {}
    for name in ("outer.stdout", "outer.stderr"):
        value = (OUTPUT / name).read_bytes()
        refs[name] = {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    # Source-reviewed wrapper bounds its own streams/time; this readback qualifies
    # only a successful actual exit within the conservative outer capture envelope.
    accepted = (
        result.returncode == 0
        and elapsed <= 180_000_000_000
        and all(v["bytes"] <= 65536 for v in refs.values())
    )
    observation = {
        "schema_version": 1,
        "actual_outer_exit": result.returncode,
        "whole_outer_elapsed_ns": elapsed,
        "streams": refs,
        "accepted_outer_exit_and_wall": accepted,
        "attempts": 1,
        "retry": False,
    }
    with (OUTPUT / "observation.json").open("x") as handle:
        json.dump(observation, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps(observation, sort_keys=True))
    return 0 if accepted else 1


if __name__ == "__main__":
    sys.exit(main())
