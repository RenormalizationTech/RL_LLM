"""Exercise native probe failure helpers with stdlib stubs; no numerical imports."""

import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def probe(tmp_path, monkeypatch):
    source = Path("results/reviews/probe_t9_cpu_native_layouts_v3.py").resolve()
    spec = importlib.util.spec_from_file_location("c0_probe_failure_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "WORKSPACE", tmp_path)
    monkeypatch.setattr(module, "OUTPUT", tmp_path / "output")
    monkeypatch.chdir(tmp_path)
    return module


def test_failed_preflight_never_writes_to_existing_output(probe):
    probe.OUTPUT.mkdir()
    (probe.OUTPUT / "sentinel").write_bytes(b"earlier original")
    before = {p.name: p.read_bytes() for p in probe.OUTPUT.iterdir()}
    with pytest.raises(AssertionError):
        probe.preflight()
    probe.record_failure("preflight rejected")
    assert not probe.OUTPUT_OWNED
    assert before == {p.name: p.read_bytes() for p in probe.OUTPUT.iterdir()}


@pytest.mark.parametrize(
    "label,expected",
    [
        ("native_optimizer_group", {"params", "lr"}),
        ("native_scheduler", {"last_epoch", "_step_count"}),
        ("native_parameter_moments", {"step", "exp_avg", "exp_avg_sq"}),
    ],
)
@pytest.mark.parametrize("operation", ["extra", "missing"])
def test_native_key_failure_keeps_exact_observation(probe, label, expected, operation):
    probe.OUTPUT.mkdir()
    probe.OUTPUT_OWNED = True
    actual = dict.fromkeys(sorted(expected), None)
    if operation == "extra":
        actual["unexpected"] = None
    else:
        del actual[sorted(expected)[0]]
    observed = sorted(actual)
    with pytest.raises(AssertionError):
        probe.require_native_keys(label, actual, expected, step=2)
    # Mutating the caller's object after rejection cannot change retained diagnostic bytes.
    actual.clear()
    probe.record_failure("native key mismatch")
    report = json.loads((probe.OUTPUT / "failure.json").read_bytes())
    entry = json.loads(report["diagnostic_records_json"][0])
    assert entry["label"] == label and entry["observed_keys"] == observed
    assert entry["expected_keys"] == sorted(expected) and entry["step"] == 2


def test_owned_partial_failure_and_bounded_diagnostics(probe):
    probe.OUTPUT.mkdir()
    probe.OUTPUT_OWNED = True
    probe.save("partial.json", b"{}")
    probe.remember("owned_failure", state="preserved")
    probe.record_failure("retained error")
    failure = json.loads((probe.OUTPUT / "failure.json").read_bytes())
    assert failure["partial_files"] == ["partial.json"]
    assert json.loads(failure["diagnostic_records_json"][0])["state"] == "preserved"
    with pytest.raises(AssertionError):
        probe.remember("oversized", value="x" * 5000)
    assert len(probe.DIAGNOSTICS) == 1
