"""Clean, disposable Linux interpreters with bounded JSON IPC (never pickle IPC).

Each result is at most 4092 bytes, below Linux PIPE_BUF with its four-byte frame. The parent
waits for worker exit before reading so incomplete/malformed IPC cannot block
the caller. A misbehaving writer that blocks is killed at the same deadline.
"""

import base64
import fcntl
import json
import os
import signal
import subprocess
import sys
from contextlib import suppress
from multiprocessing.connection import Connection
from time import monotonic

from pydantic import ValidationError

from cmt_verifier.contracts import (
    CompletionInput,
    ContractError,
    GradingRequest,
    MatrixSeriesRequest,
    OperatorRequest,
    SeriesRequest,
    VerificationResult,
    WorkerLimits,
    answer_kind,
    flatten_coefficients,
    make_result,
    validate_matrix_request,
    validate_operator_request,
    validate_request,
)
from cmt_verifier.rational import RAW_BYTES, CandidateInvalid, parse_completion

MAX_IPC_BYTES = 4092


def _worker_main(
    channel: Connection,
    request_json: str,
    raw: bytes,
    truncated: bool,
    limits: WorkerLimits,
) -> None:
    kind = json.loads(request_json).get("kind", "series")
    request: GradingRequest
    if kind == "operator_polynomial":
        request = OperatorRequest.model_validate_json(request_json)
    elif kind == "matrix_series":
        request = MatrixSeriesRequest.model_validate_json(request_json)
    else:
        request = SeriesRequest.model_validate_json(request_json)
    try:
        try:
            coefficients = parse_completion(
                raw,
                truncated,
                kind=answer_kind(request),
                max_eta=0
                if isinstance(request, OperatorRequest) and request.task == "normal_order"
                else 1,
            )
        except CandidateInvalid as exc:
            result = make_result(request, "invalid", exc.reason)
        else:
            checks = tuple(
                candidate == reference
                for candidate, reference in zip(
                    flatten_coefficients(coefficients),
                    flatten_coefficients(request.reference),
                    strict=True,
                )
            )
            result = make_result(
                request,
                "correct" if all(checks) else "incorrect",
                "verified" if all(checks) else "coefficient_mismatch",
                coefficients=coefficients,
                checks=checks,
            )
    except Exception:
        # Internal failures are unavailable. Never relabel them candidate-invalid.
        result = make_result(request, "error", "worker_error")
    _send_result(channel, request, result)


def _send_result(
    channel: Connection,
    request: GradingRequest,
    result: VerificationResult,
) -> None:
    """Bound output before writing; an internal overflow is unavailable, never zero."""
    try:
        payload = result.model_dump_json().encode("utf-8")
        if len(payload) > MAX_IPC_BYTES:
            payload = make_result(request, "error", "worker_error").model_dump_json().encode()
        channel.send_bytes(payload)
    finally:
        channel.close()


def _worker_command(writer_fd: int, limits: WorkerLimits) -> list[str]:
    return [
        sys.executable,
        "-I",
        "-m",
        "cmt_verifier._worker_entry",
        str(writer_fd),
        str(limits.cpu_seconds),
        str(limits.memory_bytes),
    ]


def verify_series(
    request: GradingRequest,
    completion: CompletionInput,
    *,
    limits: WorkerLimits | None = None,
) -> VerificationResult:
    """Grade exact coefficients without deriving them; preserve trusted identity.

    Trusted validation errors raise ContractError. Candidate violations produce
    invalid; deadline, process and protocol faults produce unavailable statuses.
    All candidate extraction/decoding/parsing happens in the disposable worker.
    """
    request = (
        validate_operator_request(request)
        if isinstance(request, OperatorRequest)
        else (
            validate_matrix_request(request)
            if isinstance(request, MatrixSeriesRequest)
            else validate_request(request)
        )
    )
    try:
        completion = CompletionInput.model_validate(completion)
        limits = WorkerLimits.model_validate(limits if limits is not None else WorkerLimits())
    except ValidationError as exc:
        raise ContractError("Invalid trusted completion envelope or worker limits") from exc
    if len(completion.raw) > RAW_BYTES:
        return make_result(request, "invalid", "raw_limit")
    if not sys.platform.startswith("linux"):
        raise ContractError("The bounded worker currently supports Linux only")
    reader_fd: int | None = None
    writer_fd: int | None = None
    reader: Connection | None = None
    process: subprocess.Popen[bytes] | None = None
    try:
        deadline = monotonic() + limits.wall_seconds
        reader_fd, writer_fd = os.pipe()
        if (
            os.fpathconf(writer_fd, "PC_PIPE_BUF") < MAX_IPC_BYTES + 4
            or fcntl.fcntl(writer_fd, fcntl.F_GETPIPE_SZ) < MAX_IPC_BYTES + 4
        ):
            return make_result(request, "error", "worker_error")
        reader = Connection(reader_fd, readable=True, writable=False)
        reader_fd = None  # Connection now owns this descriptor.
        process = subprocess.Popen(
            _worker_command(writer_fd, limits),
            pass_fds=(writer_fd,),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.close(writer_fd)
        writer_fd = None
        envelope = json.dumps(
            {
                "request": request.model_dump_json(),
                "raw_base64": base64.b64encode(completion.raw).decode("ascii"),
                "truncated": completion.truncated,
            }
        ).encode("utf-8")
        try:
            process.communicate(envelope, timeout=max(0.0, deadline - monotonic()))
        except subprocess.TimeoutExpired:
            return make_result(request, "timeout", "timeout")
        if process.returncode == -signal.SIGXCPU:
            return make_result(request, "timeout", "timeout")
        if process.returncode != 0:
            return make_result(request, "error", "worker_died")
        try:
            payload = reader.recv_bytes(MAX_IPC_BYTES)
        except EOFError:
            return make_result(request, "error", "worker_died")
        except OSError:
            return make_result(request, "error", "bad_ipc")
        try:
            result = VerificationResult.model_validate_json(payload)
        except ValidationError:
            return make_result(request, "error", "bad_ipc")
        expected_identity = (
            request.request_id,
            request.problem_id,
            request.group_id,
            request.sample_id,
        )
        actual_identity = (result.request_id, result.problem_id, result.group_id, result.sample_id)
        expected_kind = answer_kind(request)
        if (
            expected_identity != actual_identity
            or result.request_digest != request.digest()
            or result.kind != expected_kind
        ):
            return make_result(request, "error", "bad_ipc")
        if (
            isinstance(request, OperatorRequest)
            and request.task == "normal_order"
            and result.coefficients is not None
        ):
            from cmt_verifier.contracts import canonical_operator_terms

            try:
                canonical_operator_terms(result.coefficients, max_eta=0)
            except ContractError:
                return make_result(request, "error", "bad_ipc")
        return result
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return make_result(request, "error", "worker_error")
    finally:
        for descriptor in (reader_fd, writer_fd):
            if descriptor is not None:
                with suppress(OSError):
                    os.close(descriptor)
        if process is not None:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    process.kill()
            process.communicate()
        if reader is not None:
            reader.close()
