"""One authorized original per frozen abstract case, with external parent observations.

Requires the separately issued source/execution gates. This audit is not a role,
physics or training evaluator. It imports only pinned stdlib runner code.
"""

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path("/home/angkunwu/Documents/RL_LLM")
AUDIT = ROOT / "artifacts/judge-fixtures/s2c/operational-audit-v1"


def C(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def save(name, raw):
    if not 0 <= len(raw) <= 65536 or "/" in name:
        raise ValueError("audit_artifact_bound")
    with (AUDIT / name).open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    fd = os.open(AUDIT, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return dict(bytes=len(raw), sha256=sha(raw))


def main():
    gate_path = ROOT / "results/reviews/judge_fixture_s2c_operational_execution_approval.json"
    gate_raw = gate_path.read_bytes()
    gate = json.loads(gate_raw)
    own = str(Path(__file__).relative_to(ROOT))
    if gate["input_sha256"].get(own) != sha(Path(__file__).read_bytes()):
        raise RuntimeError("external_audit_source_not_authorized")
    parent_path = ROOT / "tools/judge_fixture_solver/run_abstract.py"
    parent_raw = parent_path.read_bytes()
    if gate["source_sha256"].get(str(parent_path.relative_to(ROOT))) != sha(parent_raw):
        raise RuntimeError("parent_source_not_authorized")
    lib = types.ModuleType("_pinned_solver_audit_support")
    lib.__file__ = str(parent_path)
    sys.modules[lib.__name__] = lib
    exec(compile(parent_raw, str(parent_path), "exec"), lib.__dict__)
    # Metadata-only guards pass before reserving this campaign.
    contexts = [lib.preflight(case) for case in lib.CASES]
    AUDIT.mkdir(exist_ok=False)
    campaign = []
    for context in contexts:
        case = context["case"]
        intent = dict(
            schema_version=1,
            protocol="fixture-s2c-external-audit-intent-v1",
            case=case,
            execution_gate_sha256=sha(gate_raw),
            attempts=1,
            source_sha256=gate["source_sha256"],
            started_wall_ns=time.time_ns(),
        )
        intent_ref = save(case + "-intent.json", C(intent))
        started = time.monotonic_ns()
        process = subprocess.Popen(
            [str(lib.ENV / "bin/python"), "-I", "-B", str(parent_path), "--case", case],
            cwd=ROOT,
            env=dict(lib.CPU_ENV),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate(timeout=5)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
        elapsed = time.monotonic_ns() - started
        # The pinned parent emits one bounded status, never solver proof payloads.
        if len(stdout) + len(stderr) > 65536:
            raise RuntimeError("external_parent_log_bound")
        stdout_ref = save(case + "-stdout.log", stdout)
        stderr_ref = save(case + "-stderr.log", stderr)
        observation = dict(
            schema_version=1,
            protocol="fixture-s2c-external-parent-observation-v1",
            case=case,
            intent_ref=intent_ref,
            parent_pid=process.pid,
            parent_exit=process.returncode,
            parent_elapsed_ns=elapsed,
            parent_timed_out=timed_out,
            actual_parent_reaped=process.poll() is not None,
            stdout_ref=stdout_ref,
            stderr_ref=stderr_ref,
            parent_death_child_cleanup_guaranteed=False,
        )
        observation_ref = save(case + "-parent-observation.json", C(observation))
        if timed_out or process.returncode != 0:
            raise RuntimeError("operational_original_stopped_without_retry:" + case)
        control_path, output_path = lib.BASE / (case + "-control"), lib.BASE / case
        control = lib.Directory.attach(control_path, lib.identity(control_path.lstat()))
        output = None
        try:
            invocation_raw = control.read("invocation.json", 65536)
            invocation = lib.decode(invocation_raw)
            output = lib.Directory.attach(output_path, invocation["output_identity"])
            outcome_raw = control.read("outcome.json", 65536)
            inventory = {
                scope + "/" + name: value
                for scope, directory in (("output", output), ("control", control))
                for name, value in directory.inventory().items()
                if scope + "/" + name != "control/outcome.json"
            }
            body = lib.validate_completed_publication(
                outcome_raw,
                stdout,
                process.returncode,
                elapsed,
                context,
                lib.ref(invocation_raw),
                invocation["output_identity"],
                inventory,
            )
            qualified = dict(
                schema_version=1,
                protocol="fixture-s2c-qualified-audit-v1",
                case=case,
                parent_observation_ref=observation_ref,
                outcome_ref=lib.ref(outcome_raw),
                classification=body["solver_state"],
                actual_file_inventory_verified=True,
                native_model_or_GPU_calls=0,
                scope="abstract software OS-limited operational probe only",
            )
            qualified_ref = save(case + "-qualified.json", C(qualified))
            campaign.append(dict(case=case, qualified_ref=qualified_ref))
        finally:
            if output is not None:
                output.close()
            control.close()
        total = sum(p.stat().st_size for p in AUDIT.iterdir())
        total += sum(
            p.stat().st_size for path in (output_path, control_path) for p in path.iterdir()
        )
        if total > 134217728:
            raise RuntimeError("external_audit_aggregate_bound")
    result = dict(
        schema_version=1,
        status="passed",
        cases=campaign,
        attempts_per_case=1,
        model_or_GPU_imports=False,
        no_production_roles=True,
    )
    save("campaign.json", C(result))
    print(C(dict(status="passed", cases=len(campaign))).decode())


if __name__ == "__main__":
    main()
