"""Harmless Linux resource-limit mechanisms; no core/model/GPU imports.

This is preflight evidence only, not acceptance of the future solver runner.
All limits change only in freshly owned subprocesses, never this parent.
"""

import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time


def launch(script):
    started = time.monotonic()
    process = subprocess.Popen([sys.executable, "-I", "-B", "-c", script],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               start_new_session=True)
    try:
        out, err = process.communicate(timeout=5)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=2)
    assert len(out) + len(err) < 4096
    return {"returncode": process.returncode, "stdout": out.decode(),
            "stderr": err.decode(), "elapsed_seconds": time.monotonic() - started,
            "owned_child_reaped": process.poll() is not None}


def main():
    assert sys.platform == "linux"
    kinds = (resource.RLIMIT_CPU, resource.RLIMIT_AS, resource.RLIMIT_FSIZE)
    parent_before = [resource.getrlimit(kind) for kind in kinds]
    exact = launch(
        "import resource,json;"
        "resource.setrlimit(resource.RLIMIT_CPU,(120,120));"
        "resource.setrlimit(resource.RLIMIT_AS,(536870912,536870912));"
        "resource.setrlimit(resource.RLIMIT_FSIZE,(16777216,16777216));"
        "print(json.dumps([resource.getrlimit(k)for k in "
        "(resource.RLIMIT_CPU,resource.RLIMIT_AS,resource.RLIMIT_FSIZE)]))"
    )
    assert exact["returncode"] == 0
    assert json.loads(exact["stdout"]) == [[120, 120], [536870912] * 2, [16777216] * 2]
    cpu = launch("import resource;resource.setrlimit(resource.RLIMIT_CPU,(1,1))\nwhile True: pass")
    assert cpu["returncode"] == -signal.SIGKILL
    memory = launch(
        "import resource;resource.setrlimit(resource.RLIMIT_AS,(67108864,67108864))\n"
        "try: x=bytearray(134217728)\n"
        "except MemoryError: print('expected_memory_limit')\n"
        "else: raise RuntimeError('allocation unexpectedly succeeded')"
    )
    assert memory["returncode"] == 0 and memory["stdout"] == "expected_memory_limit\n"
    with tempfile.TemporaryDirectory(prefix="solver-fsize-") as temporary:
        target = Path(temporary) / "bounded"
        file_limit = launch(
            "import resource,os,errno;resource.setrlimit(resource.RLIMIT_FSIZE,(1024,1024))\n"
            f"fd=os.open({str(target)!r},os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)\n"
            "try:\n os.write(fd,b'x'*2048)\n os.write(fd,b'x')\n"
            "except OSError as e:\n assert e.errno==errno.EFBIG\n print('expected_file_limit')\n"
            "else: raise RuntimeError('write unexpectedly succeeded')\n"
            "finally: os.close(fd)"
        )
        assert file_limit["returncode"] == 0 and file_limit["stdout"] == "expected_file_limit\n"
        assert target.stat().st_size == 1024
    assert [resource.getrlimit(kind) for kind in kinds] == parent_before
    result = {"schema_version": 1, "status": "passed", "parent_limits_unchanged": True,
              "exact_requested_child_limits": exact, "short_CPU_mechanism": cpu,
              "short_AS_mechanism": memory, "short_file_mechanism": file_limit,
              "scope": "Harmless mechanism probes only; no core/model/runner acceptance or aggregate OS disk quota proof"}
    Path("results/reviews/judge_fixture_s2c_os_limits_preflight_pm.json").open("x").write(
        json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": "passed", "owned_children_reaped": 4, "parent_unchanged": True}))


if __name__ == "__main__":
    main()
