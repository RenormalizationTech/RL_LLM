"""Clean-script malformed matrix protocol fixtures; no inherited main module."""

import json
import os
import struct
import sys
import time
from multiprocessing.connection import Connection
from typing import Literal

from cmt_verifier.contracts import (
    MatrixSeriesRequest,
    Rational,
    SeriesRequest,
    VerificationResult,
    make_result,
)
from cmt_verifier.sw_contracts import validate_matrix_series
from cmt_verifier.worker import MAX_IPC_BYTES, _send_result


def main() -> None:
    mode, fd = sys.argv[1], int(sys.argv[2])
    if mode == "stalled":
        os.write(fd, struct.pack("!i", 100) + b"x")
        time.sleep(60)
    if mode == "death":
        os._exit(17)
    channel = Connection(fd, readable=False, writable=True)
    if mode == "partial":
        os.write(fd, b"\x00\x00")
        return
    if mode in ("oversize", "bad_json"):
        channel.send_bytes(b"x" * (MAX_IPC_BYTES + 1) if mode == "oversize" else b"not json")
        return
    envelope = json.loads(sys.stdin.buffer.read())
    data = json.loads(envelope["request"])
    request = (
        MatrixSeriesRequest.model_validate_json(envelope["request"])
        if data.get("kind") == "matrix_series"
        else SeriesRequest.model_validate_json(envelope["request"])
    )
    if mode == "max":
        value = Rational(numerator=-(2**256 - 1), denominator=2**256 - 2)
        coefficients = validate_matrix_series(
            tuple(((value, value), (value, value)) for _ in range(3))
        )
        result = make_result(
            request,
            "incorrect",
            "coefficient_mismatch",
            coefficients=coefficients,
            checks=(False,) * 12,
        )
    elif mode == "wrong_kind":
        zero = Rational(numerator=0)
        kind: Literal["series", "matrix_series"] = (
            "series" if isinstance(request, MatrixSeriesRequest) else "matrix_series"
        )
        result = VerificationResult(
            request_id=request.request_id,
            problem_id=request.problem_id,
            group_id=request.group_id,
            sample_id=request.sample_id,
            request_digest=request.digest(),
            kind=kind,
            verifier_version="rational-series-v1"
            if kind == "series"
            else "rational-matrix-series-v1",
            status="correct",
            reason="verified",
            coefficient_checks=(True,) * (3 if kind == "series" else 12),
            coefficients=(zero, zero, zero)
            if kind == "series"
            else validate_matrix_series(tuple(((zero, zero), (zero, zero)) for _ in range(3))),
        )
    elif mode == "wrong_version":
        result = make_result(request, "invalid", "json").model_copy(
            update={"verifier_version": "rational-series-v1"}
        )
    else:
        raise ValueError("Unknown fault fixture")
    _send_result(channel, request, result)


if __name__ == "__main__":
    main()
