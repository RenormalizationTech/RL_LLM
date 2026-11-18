"""Fresh certificates use only the already excluded analytic fixture groups."""

import copy
import json
import os
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from cmt_rl import private_truth_worker as worker
from cmt_rl.private_fixture_transforms import serialize_map
from cmt_rl.private_rubric import grade_private
from cmt_rl.private_rubric_contracts import (
    TruthIdentity,
    TruthUnavailable,
    VerifiedTruth,
    canonical,
    digest,
)
from cmt_verifier.contracts import ContractError

IDENTITY = TruthIdentity(case_id="s1-existing", purpose="excluded_software")


def final_for(problem, values):
    return serialize_map(problem, dict(worker.complete_map(problem, values)))


@pytest.mark.parametrize("family", ["p1", "sw", "operator"])
def test_all_existing_anchors_fresh(family, p1_examples, sw_examples, operator_examples):
    examples = {"p1": p1_examples, "sw": sw_examples, "operator": operator_examples}[family]
    for problem, values in examples.values():
        raw = final_for(problem, values)
        truth = worker.certify_proposed_truth(problem, raw, IDENTITY)
        assert isinstance(truth, VerifiedTruth), truth
        worker.require_authority(problem, truth)
        assert truth.certificate.accepted
        assert len(truth.certificate.model_dump_json().encode()) + 4 <= 4092
        assert grade_private(problem, raw, truth).ticks == 4
        # Evidence reload is not authority; fresh certification is still required.
        with pytest.raises(ContractError):
            worker.require_authority(problem, truth.certificate)
        with pytest.raises(TypeError):
            VerifiedTruth()
        with pytest.raises((TypeError, FrozenInstanceError)):
            copy.copy(truth)
        with pytest.raises(FrozenInstanceError):
            truth.proposed_json = b"{}"


def test_failed_proposed_truth_never_zero(p1_examples):
    problem, values = next(iter(p1_examples.values()))
    raw = final_for(problem, values)
    value = json.loads(raw)
    value["coefficients"][0] = "999"
    result = worker.certify_proposed_truth(problem, canonical(value), IDENTITY)
    assert isinstance(result, TruthUnavailable) and result.reason == "oracle_rejected"
    assert not hasattr(result, "ticks")


def test_identity_source_nonce_and_map_binding(p1_examples, monkeypatch):
    problem, values = next(iter(p1_examples.values()))
    raw = final_for(problem, values)
    exchange = worker._exchange
    response = None

    def capture(request):
        nonlocal response
        response = exchange(request)
        return response

    monkeypatch.setattr(worker, "_exchange", capture)
    truth = worker.certify_proposed_truth(problem, raw, IDENTITY)
    assert isinstance(truth, VerifiedTruth)
    assert response is not None
    receipt = json.loads(response)
    for field in (
        "nonce",
        "request_sha256",
        "problem_sha256",
        "proposed_sha256",
        "identity_sha256",
        "source_sha256",
    ):
        changed = dict(receipt, **{field: "0" * 64})
        changed_bytes = canonical(changed)
        monkeypatch.setattr(worker, "_exchange", lambda request, data=changed_bytes: data)
        result = worker.certify_proposed_truth(problem, raw, IDENTITY)
        assert isinstance(result, TruthUnavailable) and result.reason == "bad_ipc"
    # Exact old evidence cannot certify a new request, even with identical physics.
    monkeypatch.setattr(worker, "_exchange", lambda request: response)
    assert isinstance(worker.certify_proposed_truth(problem, raw, IDENTITY), TruthUnavailable)
    other = list(p1_examples.values())[1][0]
    with pytest.raises(ContractError):
        worker.require_authority(other, truth)
    forged = object.__new__(VerifiedTruth)
    with pytest.raises(ContractError):
        worker.require_authority(problem, forged)
    object.__setattr__(truth, "proposed_json", b"{}")
    with pytest.raises(ContractError):
        worker.require_authority(problem, truth)


@pytest.mark.parametrize(
    "field,value",
    [
        ("check_count", 4),
        ("checks_passed", 4),
        ("method", "linear-solve-bch-v1"),
        ("accepted", 1),
        ("schema_version", True),
        ("schema_version", 1.0),
        ("extra", "bad"),
    ],
)
def test_malformed_certificate(p1_examples, monkeypatch, field, value):
    problem, values = next(iter(p1_examples.values()))
    exchange = worker._exchange

    def change(request):
        receipt = json.loads(exchange(request))
        receipt[field] = value
        return canonical(receipt)

    monkeypatch.setattr(worker, "_exchange", change)
    assert isinstance(
        worker.certify_proposed_truth(problem, final_for(problem, values), IDENTITY),
        TruthUnavailable,
    )


@pytest.mark.parametrize(
    "script,expected",
    [
        ("import os; os._exit(7)", "worker_died"),
        ("import os; os.write(1,b'x')", "bad_ipc"),
        ("import os; os.write(1,b'\\x00\\x00\\x10\\x00')", "bad_ipc"),
        ("import os; os.write(1,b'x'*5000)", "bad_ipc"),
        ("import time; time.sleep(5)", "timeout"),
        ("import os,time; os.write(1,b'\\x00\\x00'); time.sleep(5)", "timeout"),
    ],
)
def test_fault_worker_and_recovery(p1_examples, monkeypatch, script, expected):
    problem, values = next(iter(p1_examples.values()))
    raw = final_for(problem, values)
    command = worker._command
    monkeypatch.setattr(worker, "_command", lambda: [sys.executable, "-I", "-c", script])
    result = worker.certify_proposed_truth(problem, raw, IDENTITY)
    assert isinstance(result, TruthUnavailable) and result.reason == expected
    monkeypatch.setattr(worker, "_command", command)
    assert isinstance(worker.certify_proposed_truth(problem, raw, IDENTITY), VerifiedTruth)


def test_prelimit_no_worker(p1_examples, monkeypatch):
    problem, _ = next(iter(p1_examples.values()))
    monkeypatch.setattr(worker, "_exchange", lambda request: pytest.fail("oversize worker launch"))
    assert worker.certify_proposed_truth(problem, b" " * 8193, IDENTITY).reason == "bounds"


def test_authority_not_inherited_after_fork(p1_examples):
    problem, values = next(iter(p1_examples.values()))
    truth = worker.certify_proposed_truth(problem, final_for(problem, values), IDENTITY)
    assert isinstance(truth, VerifiedTruth)
    pid = os.fork()
    if not pid:
        try:
            worker.require_authority(problem, truth)
        except ContractError:
            os._exit(0)
        os._exit(1)
    assert os.waitpid(pid, 0)[1] == 0


def test_no_runtime_import_edge_to_private_modules():
    # Frozen runtime source cannot import new private-only modules, even lazily.
    pins = json.loads(Path("artifacts/t8a2/g4/handoff.json").read_text())[
        "all_packaged_source_sha256"
    ]
    assert len(pins) == 53
    for path, expected in pins.items():
        raw = Path(path).read_bytes()
        assert digest(raw) == expected
        assert b"private_rubric" not in raw and b"private_truth" not in raw
        assert b"private_fixture" not in raw


@pytest.mark.parametrize(
    "method,count",
    [
        ("characteristic-polynomial-v1", 5),
        ("linear-solve-bch-v1", 17),
        ("unnormalized-ladder-degree4-v1", 180),
    ],
)
def test_maximum_compact_certificate_frame(method, count):
    from cmt_rl.private_rubric_contracts import TruthCertificate

    receipt = TruthCertificate(
        nonce="f" * 64,
        request_sha256="f" * 64,
        problem_sha256="f" * 64,
        proposed_sha256="f" * 64,
        identity_sha256="f" * 64,
        source_sha256="f" * 64,
        method=method,
        result_sha256="f" * 64,
        check_count=count,
        checks_passed=count,
        accepted=True,
    )
    assert len(receipt.model_dump_json().encode()) <= worker.REPLY_BYTES
    assert len(receipt.model_dump_json().encode()) + 4 <= 4092


def test_setup_failure_is_unavailable_and_recovers(p1_examples, monkeypatch):
    problem, values = next(iter(p1_examples.values()))
    raw = final_for(problem, values)
    original = worker.subprocess.Popen
    fds = len(os.listdir("/proc/self/fd"))

    def fail(*args, **kwargs):
        raise OSError("simulated descriptor exhaustion")

    monkeypatch.setattr(worker.subprocess, "Popen", fail)
    for _ in range(3):
        assert worker.certify_proposed_truth(problem, raw, IDENTITY).reason == "worker_error"
    assert len(os.listdir("/proc/self/fd")) == fds
    monkeypatch.setattr(worker.subprocess, "Popen", original)
    assert isinstance(worker.certify_proposed_truth(problem, raw, IDENTITY), VerifiedTruth)


def test_child_limits_and_clean_startup_protocol():
    command = worker._command()
    assert command[1:] == ["-I", "-m", "cmt_rl._private_truth_worker_entry"]
    entry = Path("src/cmt_rl/_private_truth_worker_entry.py").read_text()
    assert entry.index("resource.setrlimit") < entry.index("from cmt_rl.private_truth_worker")
    assert "512 * 1024**2" in entry and "(2, 2)" in entry


def test_forged_problem_and_identity_are_trusted_errors(p1_examples):
    from pydantic import ValidationError

    problem, values = next(iter(p1_examples.values()))
    raw = final_for(problem, values)
    for changed in ({"target": True}, {"foreign": "injected"}):
        forged = problem.model_copy(update=changed)
        with pytest.raises(ValidationError):
            worker.certify_proposed_truth(forged, raw, IDENTITY)
    with pytest.raises(ValidationError):
        worker.certify_proposed_truth(
            problem, raw, IDENTITY.model_copy(update={"purpose": "production"})
        )
