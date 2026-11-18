"""Standalone operator protocol faults, using a clean interpreter."""

import json
import os
import struct
import sys
import time
from multiprocessing.connection import Connection
from typing import cast

from cmt_verifier.contracts import (
    AnswerKind,
    GradingRequest,
    MatrixSeriesRequest,
    OperatorRequest,
    OperatorTerm,
    Rational,
    SeriesRequest,
    VerificationResult,
    flatten_coefficients,
    make_result,
    verifier_version,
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
    if mode == "partial":
        os.write(fd, b"\x00\x00")
        return
    channel = Connection(fd, readable=False, writable=True)
    if mode in ("oversize", "bad_json"):
        channel.send_bytes(b"x" * (MAX_IPC_BYTES + 1) if mode == "oversize" else b"not json")
        return
    envelope = json.loads(sys.stdin.buffer.read())
    data = json.loads(envelope["request"])
    request: GradingRequest
    if data.get("kind") == "operator_polynomial":
        request = OperatorRequest.model_validate_json(envelope["request"])
    elif data.get("kind") == "matrix_series":
        request = MatrixSeriesRequest.model_validate_json(envelope["request"])
    else:
        request = SeriesRequest.model_validate_json(envelope["request"])
    zero = Rational(numerator=0)
    if mode.startswith("wrong_kind:"):
        kind = cast(AnswerKind, mode.split(":", 1)[1])
        result = VerificationResult(
            request_id=request.request_id,
            problem_id=request.problem_id,
            group_id=request.group_id,
            sample_id=request.sample_id,
            request_digest=request.digest(),
            kind=kind,
            verifier_version=verifier_version(kind),
            status="correct",
            reason="verified",
            coefficient_checks=(True,)
            * {"series": 3, "matrix_series": 12, "operator_polynomial": 30}[kind],
            coefficients=(zero, zero, zero)
            if kind == "series"
            else validate_matrix_series(tuple(((zero, zero), (zero, zero)) for _ in range(3)))
            if kind == "matrix_series"
            else (),
        )
    elif mode == "wrong_version":
        result = make_result(request, "invalid", "json").model_copy(
            update={"verifier_version": "rational-series-v1"}
        )
    elif mode == "normal_eta1":
        result = make_result(
            request,
            "correct",
            "verified",
            coefficients=(OperatorTerm(eta_power=1, p=0, q=0, coefficient=Rational(numerator=1)),),
            checks=(True,) * 30,
        )
    elif mode == "max":
        from cmt_verifier.contracts import OPERATOR_KEYS

        value = Rational(numerator=-(2**256 - 1), denominator=2**256 - 2)
        terms = tuple(
            OperatorTerm(eta_power=e, p=p, q=q, coefficient=value)
            for e, p, q in OPERATOR_KEYS[6:12]
        )
        checks = tuple(
            a == b
            for a, b in zip(
                flatten_coefficients(terms), flatten_coefficients(request.reference), strict=True
            )
        )
        result = make_result(
            request, "incorrect", "coefficient_mismatch", coefficients=terms, checks=checks
        )
    else:
        raise ValueError("Unknown operator fault")
    _send_result(channel, request, result)


if __name__ == "__main__":
    main()
