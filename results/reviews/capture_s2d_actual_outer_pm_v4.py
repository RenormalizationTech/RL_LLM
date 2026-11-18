"""Trusted outer monotonic observer and final owned inventory check; one invocation."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/angkunwu/Documents/RL_LLM")
GATE = ROOT / "results/reviews/judge_fixture_s2d_actual_execution_approval_v2.json"
PARENT = ROOT / "results/reviews/run_s2d_actual_pm_v4.py"
HELPER = ROOT / "results/reviews/s2d_outer_mechanism_pm_v1.py"
RECEIPT = ROOT / "results/reviews/judge_fixture_s2d_actual_outer_observation_v2.json"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def closed_layout(h, output, audit, output_files, audit_files):
    """Reject all unlisted entries, including directories omitted by file snapshots."""
    flat = {name for name in output_files if "/" not in name}
    expected_flat = {
        "invocation.json",
        "joint.json",
        "plan.json",
        "execution.json",
        "input.json",
        "outcome.json",
        "result.json",
        "COMPLETE",
    }
    h.require(flat == expected_flat, "closed_output_flat_files")
    h.require(set(os.listdir(output.fd)) == flat | {"blobs"}, "closed_output_root_entries")
    h.require(set(os.listdir(audit.fd)) == set(audit_files), "closed_audit_root_entries")
    expected_blobs = {
        name.removeprefix("blobs/") for name in output_files if name.startswith("blobs/")
    }
    h.require(all("/" not in name for name in expected_blobs), "flat_blob_entries")
    h.require(
        set(output_files) == flat | {"blobs/" + name for name in expected_blobs},
        "closed_output_file_paths",
    )
    blob_fd = os.open("blobs", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=output.fd)
    try:
        h.require(set(os.listdir(blob_fd)) == expected_blobs, "closed_blob_directory_entries")
    finally:
        os.close(blob_fd)
    # All allowed descendants are now counted: all files, blobs directory and external receipt.
    entries = len(audit_files) + len(output_files) + 2
    h.require(entries <= 256, "combined_final_tree_entries")
    return entries


def main():
    started = time.monotonic_ns()
    gate_raw = GATE.read_bytes()
    gate = json.loads(gate_raw)
    own_name = str(Path(__file__).relative_to(ROOT))
    if gate["status"] != "authorized_one_cpu_attempt" or os.path.lexists(RECEIPT):
        raise ValueError("fresh_authorized_original_required")
    if sha(Path(__file__).read_bytes()) != gate["fixed_inputs_sha256"][own_name]:
        raise ValueError("outer_capture_source_pin")
    for path in (PARENT, HELPER):
        if sha(path.read_bytes()) != gate["source_sha256"][str(path.relative_to(ROOT))]:
            raise ValueError("outer_reviewed_source_pin")
    spec = importlib.util.spec_from_file_location("outer_final_inventory", HELPER)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    command = [sys.executable, "-I", "-B", str(PARENT), "--execute-original"]
    remaining = (180000000000 - (time.monotonic_ns() - started)) / 1e9 - 1.0
    if remaining <= 0:
        raise ValueError("outer_preflight_deadline")
    # The pinned parent prints one bounded completion record; child streams have separate caps.
    process = subprocess.run(
        command, cwd=ROOT, timeout=remaining, check=False, stdout=subprocess.PIPE
    )
    if len(process.stdout) > 65536:
        raise ValueError("trusted_parent_status_bound")
    record = {
        "protocol": "fixture-s2d-actual-outer-observation-v1",
        "actual_parent_exit": process.returncode,
        "observed_parent_whole_elapsed_ns": time.monotonic_ns() - started,
        "gate_sha256": sha(gate_raw),
        "outer_source_sha256": sha(Path(__file__).read_bytes()),
        "command": command,
        "actual_parent_stdout_utf8": process.stdout.decode("ascii"),
        "wall_budget_ns": 180000000000,
        "status": "parent_exited_zero" if process.returncode == 0 else "failed_original_preserved",
        "descendant_cleanup_proven_by_this_outer_observer": False,
    }
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    h.require(len(raw) <= 65536, "receipt_bound")
    fd = os.open(RECEIPT, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
        receipt_identity = h.identity(os.fstat(stream.fileno()))
    directory = os.open(RECEIPT.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    if process.returncode:
        raise SystemExit(1)  # Recorded actual failed exit never qualifies for success.
    status = h.decode(process.stdout, 65536)
    output = h.Owned(Path(gate["output_path"]), create=False)
    audit = None
    receipt_fd = None
    try:
        audit = h.Owned(Path(gate["audit_path"]), create=False)
        receipt_fd = os.open(RECEIPT, os.O_RDONLY | os.O_NOFOLLOW)
        h.require(h.identity(os.fstat(receipt_fd)) == receipt_identity, "original_receipt_identity")
        h.require(h.read_fd(receipt_fd, 65536) == raw, "outer_receipt_readback")
        # Traverse AFTER outer receipt fsync; retain all root FDs through the final check.
        audit_files = audit.snapshot(contents=True)
        output_files = output.snapshot(contents=True)
        expected_audit = {
            "audit-invocation.json",
            "parent.stdout",
            "parent.stderr",
            "owned-output.json",
            "outer-observation.json",
            "outer-cleanup.json",
            "audit-outcome.json",
        }
        h.require(set(audit_files) == expected_audit, "closed_final_audit_inventory")
        outcome_raw = audit_files["audit-outcome.json"]
        h.require(h.ref(outcome_raw) == status["receipt_ref"], "trusted_parent_receipt_ref")
        outcome = h.decode(outcome_raw, 65536)
        h.require(audit.identity == outcome["audit_identity"], "original_audit_identity")
        h.require(output.identity == outcome["owned_output_identity"], "original_output_identity")
        h.require(
            {name: h.ref(value) for name, value in output_files.items()} == outcome["file_refs"],
            "final_closed_output_inventory",
        )
        total = (
            sum(map(len, audit_files.values())) + sum(map(len, output_files.values())) + len(raw)
        )
        h.require(total <= 16777216, "final_combined_bytes_including_outer_receipt")
        closed_layout(h, output, audit, output_files, audit_files)
        output.check()
        audit.check()
        h.require(0 < time.monotonic_ns() - started <= 180000000000, "whole_outer_deadline")
        print(
            json.dumps(
                {
                    "outer_record_sha256": sha(raw),
                    "whole_elapsed_ns_after_receipt": time.monotonic_ns() - started,
                    "final_aggregate_bytes": total,
                    "actual_parent_exit": process.returncode,
                }
            )
        )
    finally:
        if receipt_fd is not None:
            os.close(receipt_fd)
        if audit is not None:
            audit.close()
        output.close()
    h.require(0 < time.monotonic_ns() - started <= 180000000000, "whole_outer_shutdown_deadline")


if __name__ == "__main__":
    main()
