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
    SeriesRequest,
    WorkerLimits,
    verify_series,
    worker,
)
from cmt_verifier.contracts import (
    MatrixSeriesRequest,
    Rational,
    VerificationResult,
    make_result,
)
from cmt_verifier.p1_contracts import exact
from cmt_verifier.schrieffer_wolff import matrix_series_final
from cmt_verifier.sw_contracts import validate_matrix_series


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


def test_matrix_contract_roundtrip_and_trusted_errors(matrix_request: MatrixSeriesRequest) -> None:
    assert (
        MatrixSeriesRequest.model_validate_json(matrix_request.model_dump_json()) == matrix_request
    )
    assert (
        matrix_request.digest()
        == MatrixSeriesRequest.model_validate_json(matrix_request.model_dump_json()).digest()
    )
    updates: tuple[dict[str, object], ...] = (
        {"reference": (exact(0), exact(0), exact(0))},
        {"order": True},
        {"reference": []},
        {"kind": "series"},
    )
    for update in updates:
        with pytest.raises(ContractError):
            verify_series(matrix_request.model_copy(update=update), CompletionInput(raw=b""))
    with pytest.raises(ValidationError):
        make_result(
            matrix_request,
            "correct",
            "verified",
            coefficients=(exact(0), exact(0), exact(0)),
            checks=(True,) * 3,
        )


@pytest.mark.parametrize(
    "coefficients",
    [
        ["0", "0", "0"],
        [],
        [[["0", "0"], ["0", "0"]]] * 2,
        [[["0", "0"], ["0", "0"]]] * 4,
        [[["0"], ["0", "0"]]] * 3,
        [[["0", "0", "0"], ["0", "0"]]] * 3,
        [[["0", False], ["0", "0"]]] * 3,
        [[["0", 0], ["0", "0"]]] * 3,
        [[["0", "0**0"], ["0", "0"]]] * 3,
        [[["0", "2**(1+1)"], ["0", "0"]]] * 3,
    ],
)
def test_matrix_shape_and_scalar_rejections(
    matrix_request: MatrixSeriesRequest, coefficients: object
) -> None:
    raw = (
        "<final>" + json.dumps({"kind": "matrix_series", "coefficients": coefficients}) + "</final>"
    ).encode()
    result = verify_series(matrix_request, CompletionInput(raw=raw))
    assert result.status == "invalid" and verifier_reward(result).score == 0.0


def test_matrix_escaped_duplicate_and_truncation(matrix_request: MatrixSeriesRequest) -> None:
    good = matrix_series_final(matrix_request.reference)
    duplicate = good.replace('"kind":', '"k\\u0069nd":"matrix_series","kind":')
    for completion in (
        CompletionInput(raw=duplicate.encode()),
        CompletionInput(raw=good.encode(), truncated=True),
    ):
        assert verify_series(matrix_request, completion).status == "invalid"


@pytest.mark.parametrize("cell", range(12))
def test_each_of_12_cells_is_graded(matrix_request: MatrixSeriesRequest, cell: int) -> None:
    matrices = [[list(row) for row in matrix] for matrix in matrix_request.reference]
    power, offset = divmod(cell, 4)
    row, column = divmod(offset, 2)
    matrices[power][row][column] = exact(1)
    candidate = validate_matrix_series(
        tuple(tuple(tuple(row) for row in matrix) for matrix in matrices)
    )
    result = verify_series(
        matrix_request, CompletionInput(raw=matrix_series_final(candidate).encode())
    )
    assert result.status == "incorrect"
    assert result.coefficient_checks == tuple(index != cell for index in range(12))


def _fault_command(mode: str, descriptor: int, limits: WorkerLimits) -> list[str]:
    return [
        sys.executable,
        "-I",
        str(Path(__file__).with_name("sw_fault_worker.py")),
        mode,
        str(descriptor),
    ]


@pytest.mark.parametrize(
    "mode", ["wrong_kind", "wrong_version", "stalled", "death", "partial", "oversize", "bad_json"]
)
def test_matrix_faults_and_recovery(
    monkeypatch: pytest.MonkeyPatch,
    matrix_request: MatrixSeriesRequest,
    mode: str,
) -> None:
    good = CompletionInput(raw=matrix_series_final(matrix_request.reference).encode())
    with monkeypatch.context() as patch:
        patch.setattr(
            worker,
            "_worker_command",
            lambda descriptor, limits: _fault_command(mode, descriptor, limits),
        )
        result = verify_series(
            matrix_request,
            good,
            limits=WorkerLimits(wall_seconds=0.5 if mode == "stalled" else 3.0),
        )
    assert result.status == ("timeout" if mode == "stalled" else "error")
    if mode not in ("stalled", "death"):
        assert result.reason == "bad_ipc"
    assert result.kind == "matrix_series" and result.request_digest == matrix_request.digest()
    assert verifier_reward(result).state == "unavailable" and verifier_reward(result).score is None
    assert verify_series(matrix_request, good).status == "correct"


def test_reverse_wrong_kind_and_recovery(
    monkeypatch: pytest.MonkeyPatch,
    series_request: SeriesRequest,
    good_completion: CompletionInput,
) -> None:
    with monkeypatch.context() as patch:
        patch.setattr(
            worker, "_worker_command", lambda fd, limits: _fault_command("wrong_kind", fd, limits)
        )
        result = verify_series(series_request, good_completion)
    assert result.status == "error" and result.reason == "bad_ipc"
    assert result.kind == "series" and verifier_reward(result).state == "unavailable"
    assert verify_series(series_request, good_completion).status == "correct"


def test_worst_case_frame_and_actual_service(
    monkeypatch: pytest.MonkeyPatch,
    matrix_request: MatrixSeriesRequest,
) -> None:
    request = matrix_request.model_copy(
        update={field: "X" * 64 for field in ("request_id", "problem_id", "group_id", "sample_id")}
    )
    value = Rational(numerator=-(2**256 - 1), denominator=2**256 - 2)
    matrices = validate_matrix_series(tuple(((value, value), (value, value)) for _ in range(3)))
    result = make_result(
        request, "incorrect", "coefficient_mismatch", coefficients=matrices, checks=(False,) * 12
    )
    size = len(result.model_dump_json().encode())
    read_fd, write_fd = os.pipe()
    try:
        capacity = fcntl.fcntl(write_fd, fcntl.F_GETPIPE_SZ)
        pipe_buf = os.fpathconf(write_fd, "PC_PIPE_BUF")
        assert size <= worker.MAX_IPC_BYTES == 4092
        assert size + 4 <= min(pipe_buf, capacity)
    finally:
        os.close(read_fd)
        os.close(write_fd)
    with monkeypatch.context() as patch:
        patch.setattr(
            worker, "_worker_command", lambda fd, limits: _fault_command("max", fd, limits)
        )
        received = verify_series(request, CompletionInput(raw=b""))
    assert received == result
    assert (
        verify_series(
            request, CompletionInput(raw=matrix_series_final(request.reference).encode())
        ).status
        == "correct"
    )
    print(
        f"MATRIX_IPC_PROOF payload={size} frame={size + 4} PIPE_BUF={pipe_buf} capacity={capacity}"
    )


def test_overflow_is_compact_unavailable(matrix_request: MatrixSeriesRequest) -> None:
    invalid = make_result(matrix_request, "invalid", "json").model_copy(
        update={"request_id": "X" * 5000}
    )
    read_fd, write_fd = os.pipe()
    reader, writer = (
        Connection(read_fd, readable=True, writable=False),
        Connection(write_fd, readable=False, writable=True),
    )
    try:
        worker._send_result(writer, matrix_request, invalid)
        payload = reader.recv_bytes(worker.MAX_IPC_BYTES)
        result = VerificationResult.model_validate_json(payload)
        assert len(payload) + 4 <= 4096
        assert result.status == "error" and result.request_digest == matrix_request.digest()
        assert verifier_reward(result).state == "unavailable"
    finally:
        reader.close()
        writer.close()
