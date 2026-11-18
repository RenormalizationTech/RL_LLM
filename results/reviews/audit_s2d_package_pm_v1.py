"""Independent exact source/snapshot/wheel/installed-package readback."""
import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
review_path = ROOT / "artifacts/judge-fixtures/s2d/implementation-v1/source-review-v1.json"
review = json.loads(review_path.read_bytes())
wheel = ROOT / "artifacts/judge-fixtures/s2d/implementation-v1/dist/cmt_rl-0.1.0-py3-none-any.whl"
site = ROOT / ".venv-judge-fixture-s2d-core-v1/lib/python3.13/site-packages"
expected = review["all68_source_sha256"]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def name(value):
    return re.sub(r"[-_.]+", "-", value).lower()


for key in ("new_source_and_test_sha256", "source_snapshot_sha256", "inputs_sha256"):
    for path, digest in review[key].items():
        assert sha((ROOT / path).read_bytes()) == digest, (key, path)
with zipfile.ZipFile(wheel) as archive:
    files = archive.namelist()
    assert len(files) == len(set(files))
    assert {p for p in files if p.endswith(".py")} == {
        str(Path(p).relative_to("src")) for p in expected}
    for path, digest in expected.items():
        relative = str(Path(path).relative_to("src"))
        assert sha((ROOT / path).read_bytes()) == digest
        assert sha(archive.read(relative)) == digest
        assert sha((site / relative).read_bytes()) == digest
    for marker in ("cmt_rl/py.typed", "cmt_verifier/py.typed"):
        assert archive.read(marker) == (ROOT / "src" / marker).read_bytes() == (site / marker).read_bytes()
    for path in files:
        assert not Path(path).is_absolute() and ".." not in Path(path).parts

smoke = json.loads((ROOT / "artifacts/judge-fixtures/s2d/implementation-v1/installed-smoke.json").read_bytes())
distributions = {name(k): v for k, v in smoke["installed_distributions"]}
lock = ROOT / "requirements/core.lock"
locked = {name(k): v for k, v in re.findall(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)", lock.read_text(), re.MULTILINE)}
assert locked and all(distributions[k] == v for k, v in locked.items())
assert set(distributions) == set(locked) | {"cmt-rl", "pip"}
assert not set(distributions) & {"torch", "transformers", "trl", "peft", "datasets", "openai", "anthropic"}
report = {
    "status": "passed", "packaged_source_modules": len(expected), "wheel_entries": len(files),
    "new_sources_and_tests": 4, "snapshots": 4, "typing_markers": 2,
    "all_current_snapshot_wheel_installed_bytes_match": True, "baseline66_unchanged": True,
    "source_review_sha256": sha(review_path.read_bytes()), "wheel_sha256": sha(wheel.read_bytes()),
    "core_lock_sha256": sha(lock.read_bytes()), "installed_core_distributions": distributions,
    "audit_sha256": sha(Path(__file__).read_bytes()), "actual_solver_or_provider_GPU_calls": False,
    "harness_history": "Initial inline metadata check incorrectly rejected NumPy as a training extra. NumPy2.5.5 is explicitly in frozen core.lock. Corrected check matches every core dependency/version and permits only project distribution and pip in addition. No product or environment change.",
}
out = ROOT / "results/reviews/judge_fixture_s2d_PM_package_audit_v1.json"
with out.open("x") as stream:
    stream.write(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
