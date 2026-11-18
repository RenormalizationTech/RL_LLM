import fcntl
import json
import os
import sys
from multiprocessing.connection import Connection
from pathlib import Path

import pytest
from pydantic import ValidationError

from cmt_rl.rewards import verifier_reward
from cmt_verifier import (
    CompletionInput,
    ContractError,
    MatrixSeriesRequest,
    SeriesRequest,
    WorkerLimits,
    verify_series,
    worker,
)
from cmt_verifier.contracts import (
    OPERATOR_KEYS,
    GradingRequest,
    OperatorRequest,
    OperatorTerm,
    Rational,
    VerificationResult,
    flatten_coefficients,
    make_result,
)
from cmt_verifier.operators import operator_final
from cmt_verifier.p1_contracts import exact
from cmt_verifier.schrieffer_wolff import matrix_series_final
from cmt_verifier.sw_contracts import validate_matrix_series


@pytest.fixture
def op_request() -> OperatorRequest:
    return OperatorRequest(
        request_id="operator",
        problem_id="p",
        group_id="g",
        sample_id="s",
        task="hp_plus",
        reference=(),
    )


@pytest.fixture
def matrix_request() -> MatrixSeriesRequest:
    zero = exact(0)
    return MatrixSeriesRequest(
        request_id="matrix",
        problem_id="p",
        group_id="g",
        sample_id="s",
        reference=validate_matrix_series(tuple(((zero, zero), (zero, zero)) for _ in range(3))),
    )


def _raw(terms: object) -> bytes:
    return (
        "<final>" + json.dumps({"kind": "operator_polynomial", "terms": terms}) + "</final>"
    ).encode()


@pytest.mark.parametrize("key", OPERATOR_KEYS)
def test_complete_map_checks_every_slot(
    op_request: OperatorRequest, key: tuple[int, int, int]
) -> None:
    eta, p, q = key
    candidate = (OperatorTerm(eta_power=eta, p=p, q=q, coefficient=exact(1)),)
    result = verify_series(op_request, CompletionInput(raw=operator_final(candidate).encode()))
    assert result.status == "incorrect" and len(result.coefficient_checks or ()) == 30
    assert result.coefficient_checks == tuple(other != key for other in OPERATOR_KEYS)


@pytest.mark.parametrize(
    "update",
    [
        {"eta_power": True},
        {"p": False},
        {"q": True},
        {"p": "1"},
        {"p": 1.0},
        {"eta_power": 2},
        {"eta_power": -1},
        {"p": -1},
        {"p": 5},
        {"p": 3, "q": 2},
        {"coefficient": 1},
        {"coefficient": True},
        {"coefficient": "1e0"},
        {"coefficient": "0**0"},
        {"extra": 0},
    ],
)
def test_operator_metadata_and_scalar_rejections(
    op_request: OperatorRequest, update: dict[str, object]
) -> None:
    term: dict[str, object] = {"eta_power": 0, "p": 0, "q": 0, "coefficient": "1"}
    term.update(update)
    result = verify_series(op_request, CompletionInput(raw=_raw([term])))
    assert result.status == "invalid" and verifier_reward(result).score == 0.0


def test_order_equivalence_zero_and_duplicates(op_request: OperatorRequest) -> None:
    reference = (
        OperatorTerm(eta_power=0, p=0, q=0, coefficient=exact(1)),
        OperatorTerm(eta_power=1, p=0, q=1, coefficient=exact(2)),
    )
    request = op_request.model_copy(update={"reference": reference})
    reordered = [
        {"eta_power": 1, "p": 0, "q": 1, "coefficient": "8/4"},
        {"eta_power": 0, "p": 0, "q": 0, "coefficient": "2/2"},
        {"eta_power": 0, "p": 4, "q": 0, "coefficient": "0/3"},
    ]
    assert verify_series(request, CompletionInput(raw=_raw(reordered))).status == "correct"
    zero = {"eta_power": 0, "p": 0, "q": 0, "coefficient": "0"}
    assert verify_series(op_request, CompletionInput(raw=_raw([zero]))).status == "correct"
    for terms in ([zero, zero], [zero] * 7):
        assert verify_series(op_request, CompletionInput(raw=_raw(terms))).status == "invalid"
    duplicate = _raw([zero]).replace(b'"p": 0', b'"p": 0,"\\u0070":0')
    assert verify_series(op_request, CompletionInput(raw=duplicate)).status == "invalid"
    incomplete = operator_final(()).encode() + b"<FiNa"
    assert verify_series(op_request, CompletionInput(raw=incomplete)).status == "invalid"
    assert (
        verify_series(
            op_request, CompletionInput(raw=operator_final(()).encode(), truncated=True)
        ).status
        == "invalid"
    )


def test_normal_eta_only_and_trusted_request(op_request: OperatorRequest) -> None:
    normal = op_request.model_copy(update={"task": "normal_order"})
    terms = [{"eta_power": 1, "p": 0, "q": 0, "coefficient": "1"}]
    assert verify_series(normal, CompletionInput(raw=_raw(terms))).status == "invalid"
    assert OperatorRequest.model_validate_json(op_request.model_dump_json()) == op_request
    bad = op_request.model_copy(
        update={"reference": (OperatorTerm(eta_power=0, p=0, q=0, coefficient=exact(0)),)}
    )
    with pytest.raises(ContractError):
        verify_series(bad, CompletionInput(raw=b""))
    with pytest.raises(ValidationError):
        make_result(op_request, "correct", "verified", coefficients=(), checks=())


def _command(mode: str, fd: int, limits: WorkerLimits) -> list[str]:
    return [
        sys.executable,
        "-I",
        str(Path(__file__).with_name("operator_fault_worker.py")),
        mode,
        str(fd),
    ]


@pytest.mark.parametrize(
    "mode", ["wrong_version", "normal_eta1", "stalled", "death", "partial", "oversize", "bad_json"]
)
def test_operator_faults_and_recovery(
    op_request: OperatorRequest, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    request = op_request.model_copy(update={"task": "normal_order"})
    good = CompletionInput(raw=operator_final(()).encode())
    with monkeypatch.context() as patch:
        patch.setattr(worker, "_worker_command", lambda fd, limits: _command(mode, fd, limits))
        result = verify_series(
            request, good, limits=WorkerLimits(wall_seconds=0.5 if mode == "stalled" else 3.0)
        )
    assert result.status == ("timeout" if mode == "stalled" else "error")
    if mode not in ("stalled", "death"):
        assert result.reason == "bad_ipc"
    assert result.request_digest == request.digest() and result.kind == "operator_polynomial"
    assert verifier_reward(result).state == "unavailable" and verifier_reward(result).score is None
    assert verify_series(request, good).status == "correct"


@pytest.mark.parametrize(
    "source,target",
    [
        (s, t)
        for s in ("series", "matrix_series", "operator_polynomial")
        for t in ("series", "matrix_series", "operator_polynomial")
        if s != t
    ],
)
def test_cross_kind_matching_digest_is_rejected(
    source: str,
    target: str,
    op_request: OperatorRequest,
    series_request: SeriesRequest,
    matrix_request: MatrixSeriesRequest,
    good_completion: CompletionInput,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: dict[str, GradingRequest] = {
        "series": series_request,
        "matrix_series": matrix_request,
        "operator_polynomial": op_request,
    }
    request = requests[source]
    if isinstance(request, OperatorRequest):
        raw = operator_final(request.reference).encode()
    elif isinstance(request, MatrixSeriesRequest):
        raw = matrix_series_final(request.reference).encode()
    else:
        raw = good_completion.raw
    with monkeypatch.context() as patch:
        patch.setattr(
            worker,
            "_worker_command",
            lambda fd, limits: _command("wrong_kind:" + target, fd, limits),
        )
        result = verify_series(request, CompletionInput(raw=raw))
    assert result.status == "error" and result.reason == "bad_ipc"
    assert verifier_reward(result).state == "unavailable"
    assert verify_series(request, CompletionInput(raw=raw)).status == "correct"


def test_operator_maximum_frame_and_overflow(
    op_request: OperatorRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    value = Rational(numerator=-(2**256 - 1), denominator=2**256 - 2)
    reference = tuple(
        OperatorTerm(eta_power=e, p=p, q=q, coefficient=value) for e, p, q in OPERATOR_KEYS[:6]
    )
    candidate = tuple(
        OperatorTerm(eta_power=e, p=p, q=q, coefficient=value) for e, p, q in OPERATOR_KEYS[6:12]
    )
    request = op_request.model_copy(
        update={
            "reference": reference,
            **{key: "X" * 64 for key in ("request_id", "problem_id", "group_id", "sample_id")},
        }
    )
    upper = make_result(
        request, "incorrect", "coefficient_mismatch", coefficients=candidate, checks=(False,) * 30
    )
    size = len(upper.model_dump_json().encode())
    expected_checks = tuple(
        a == b
        for a, b in zip(
            flatten_coefficients(candidate), flatten_coefficients(reference), strict=True
        )
    )
    expected = make_result(
        request, "incorrect", "coefficient_mismatch", coefficients=candidate, checks=expected_checks
    )
    read_fd, write_fd = os.pipe()
    try:
        pipe_buf, capacity = (
            os.fpathconf(write_fd, "PC_PIPE_BUF"),
            fcntl.fcntl(write_fd, fcntl.F_GETPIPE_SZ),
        )
        assert size + 4 <= min(pipe_buf, capacity) and size <= worker.MAX_IPC_BYTES
    finally:
        os.close(read_fd)
        os.close(write_fd)
    with monkeypatch.context() as patch:
        patch.setattr(worker, "_worker_command", lambda fd, limits: _command("max", fd, limits))
        received = verify_series(request, CompletionInput(raw=b""))
    assert received == expected and len(received.model_dump_json().encode()) <= size
    read_fd, write_fd = os.pipe()
    reader, writer = (
        Connection(read_fd, readable=True, writable=False),
        Connection(write_fd, readable=False, writable=True),
    )
    try:
        worker._send_result(writer, request, upper.model_copy(update={"request_id": "X" * 5000}))
        compact = VerificationResult.model_validate_json(reader.recv_bytes(worker.MAX_IPC_BYTES))
        assert compact.status == "error" and verifier_reward(compact).state == "unavailable"
        assert compact.request_digest == request.digest()
    finally:
        reader.close()
        writer.close()
    assert (
        verify_series(op_request, CompletionInput(raw=operator_final(()).encode())).status
        == "correct"
    )
    print(
        f"OPERATOR_IPC_PROOF upper_payload={size} upper_frame={size + 4} "
        f"actual_payload={len(received.model_dump_json().encode())} "
        f"PIPE_BUF={pipe_buf} capacity={capacity}"
    )
