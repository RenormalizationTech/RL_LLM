"""One original supervised C0 child with deadline, bounded logs and retained failure."""

import hashlib
import json
import os
import selectors
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/angkunwu/Documents/RL_LLM")
BASE = ROOT / "artifacts/t9-cpu-recovery"
GATE = ROOT / "results/reviews/t9_cpu_c0_execution_approval.json"
CHILD = ROOT / "results/reviews/probe_t9_cpu_native_layouts_v3.py"
OUTPUT = BASE / "native-layouts-v1"
INVOCATION = BASE / "c0-invocation-v1.json"
LOG = BASE / "c0-native-layouts-v1.log"
REPORT = BASE / "c0-supervision-v1.json"


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    gate = json.loads(GATE.read_bytes())
    assert Path.cwd().resolve() == ROOT
    assert gate["decision"] == "approve_one_C0_CPU_native_layout_original"
    assert gate["supervisor_sha256"] == digest(Path(__file__))
    assert gate["source_sha256"] == digest(CHILD)
    assert gate["attempts"] == 1 and gate["wall_seconds"] == 180
    assert not OUTPUT.exists() and not LOG.exists() and not REPORT.exists()
    # Exclusive durable attempt reservation prevents retry even if child preflight fails.
    with INVOCATION.open("xb") as handle:
        handle.write(
            encoded({"gate_sha256": digest(GATE), "attempt": 1, "time_ns": time.time_ns()})
        )
        handle.flush()
        os.fsync(handle.fileno())
    started = time.monotonic()
    result = {"status": "supervisor_failure", "child_exit": None, "reason": None}
    process = None
    log_bytes = 0
    try:
        with LOG.open("xb") as log:
            process = subprocess.Popen(
                [str(ROOT / ".venv-t9-cpu-recovery/bin/python"), "-u", str(CHILD)],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            assert process.stdout is not None
            with selectors.DefaultSelector() as selector:
                os.set_blocking(process.stdout.fileno(), False)
                selector.register(process.stdout, selectors.EVENT_READ)
                while selector.get_map():
                    remaining = 180 - (time.monotonic() - started)
                    if remaining <= 0:
                        result["reason"] = "absolute_wall_limit"
                        break
                    for key, _ in selector.select(min(1.0, remaining)):
                        chunk = os.read(key.fileobj.fileno(), 4096)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        available = 32768 - log_bytes
                        kept = chunk[: max(0, available)]
                        log.write(kept)
                        log.flush()
                        log_bytes += len(kept)
                        if len(chunk) > available:
                            result["reason"] = "log_byte_limit"
                            break
                    if result["reason"]:
                        break
                if result["reason"]:
                    os.killpg(process.pid, signal.SIGKILL)
                # EOF alone does not imply child exit; retain the original deadline.
                try:
                    result["child_exit"] = process.wait(
                        timeout=max(0.001, 180 - (time.monotonic() - started))
                    )
                except subprocess.TimeoutExpired:
                    result["reason"] = "absolute_wall_limit"
                    os.killpg(process.pid, signal.SIGKILL)
                    result["child_exit"] = process.wait(timeout=5)
                process.stdout.close()
            result["status"] = (
                "passed"
                if result["child_exit"] == 0 and not result["reason"]
                else "failed_original_preserved"
            )
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        files = {}
        if OUTPUT.is_dir():
            for path in OUTPUT.iterdir():
                assert path.is_file() and not path.is_symlink()
                files[path.name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
        result.update(
            {
                "schema_version": 1,
                "elapsed_seconds": time.monotonic() - started,
                "gate_sha256": digest(GATE),
                "supervisor_sha256": digest(Path(__file__)),
                "log_bytes": log_bytes,
                "log_sha256": digest(LOG) if LOG.exists() else None,
                "inventory": files,
                "attempts": 1,
                "child_reaped": process is not None and process.poll() is not None,
            }
        )
        raw = encoded(result)
        assert len(raw) <= 16384
        total = (
            sum(row["bytes"] for row in files.values())
            + log_bytes
            + len(raw)
            + INVOCATION.stat().st_size
        )
        assert total <= 16 * 1024 * 1024
        with REPORT.open("xb") as handle:
            handle.write(raw)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "child_exit": result["child_exit"],
                    "elapsed_seconds": result["elapsed_seconds"],
                    "artifact_bytes": total,
                }
            ),
            flush=True,
        )
    assert result["status"] == "passed", result


if __name__ == "__main__":
    main()
