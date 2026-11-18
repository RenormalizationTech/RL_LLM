"""Real child-process faults for the supervisor, without numerical/model imports."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest


@pytest.fixture
def supervised(tmp_path, monkeypatch):
    source = Path("results/reviews/run_t9_cpu_native_layouts.py").resolve()
    spec = importlib.util.spec_from_file_location("c0_supervision_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = tmp_path / "synthetic"
    root.mkdir()
    python = root / ".venv-t9-cpu-recovery/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    for name, value in {
        "ROOT": root,
        "BASE": root,
        "GATE": root / "gate.json",
        "CHILD": root / "child.py",
        "OUTPUT": root / "output",
        "INVOCATION": root / "invocation.json",
        "LOG": root / "log.txt",
        "REPORT": root / "supervision.json",
    }.items():
        monkeypatch.setattr(module, name, value)
    monkeypatch.chdir(root)

    def run(code):
        module.CHILD.write_text(code)
        module.GATE.write_text(
            json.dumps(
                {
                    "decision": "approve_one_C0_CPU_native_layout_original",
                    "supervisor_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "source_sha256": hashlib.sha256(module.CHILD.read_bytes()).hexdigest(),
                    "attempts": 1,
                    "wall_seconds": 180,
                }
            )
        )
        return module

    return run


def test_clean_child_records_reaped_and_refuses_repeat(supervised):
    module = supervised("print('synthetic success', flush=True)\n")
    module.main()
    result = json.loads(module.REPORT.read_bytes())
    assert result["status"] == "passed" and result["child_exit"] == 0
    assert result["child_reaped"] and result["log_bytes"] == len(b"synthetic success\n")
    files = {p.name: p.read_bytes() for p in module.ROOT.iterdir() if p.is_file()}
    with pytest.raises(AssertionError):
        module.main()
    assert files == {p.name: p.read_bytes() for p in module.ROOT.iterdir() if p.is_file()}


def test_child_failure_retains_original_log_and_exit(supervised):
    module = supervised("import sys\nprint('retained error', flush=True)\nsys.exit(7)\n")
    with pytest.raises(AssertionError):
        module.main()
    result = json.loads(module.REPORT.read_bytes())
    assert result["status"] == "failed_original_preserved"
    assert result["child_exit"] == 7 and result["child_reaped"]
    assert module.LOG.read_bytes() == b"retained error\n"


def test_log_overflow_kills_reaps_and_caps_saved_bytes(supervised):
    module = supervised(
        "import sys,time\nsys.stdout.write('x'*40000)\nsys.stdout.flush()\ntime.sleep(30)\n"
    )
    with pytest.raises(AssertionError):
        module.main()
    result = json.loads(module.REPORT.read_bytes())
    assert result["reason"] == "log_byte_limit" and result["child_reaped"]
    assert result["child_exit"] == -9 and module.LOG.stat().st_size == 32768


def test_deadline_branch_really_kills_and_reaps_child(supervised, monkeypatch):
    module = supervised("import time\ntime.sleep(30)\n")
    # Advance only the supervisor's observed clock; the child is an actual live process.
    calls = 0

    def elapsed():
        nonlocal calls
        calls += 1
        return 0.0 if calls == 1 else 181.0

    monkeypatch.setattr(module.time, "monotonic", elapsed)
    with pytest.raises(AssertionError):
        module.main()
    result = json.loads(module.REPORT.read_bytes())
    assert result["reason"] == "absolute_wall_limit" and result["child_reaped"]
    assert result["child_exit"] == -9
