"""Reference-free format validation in clean, killable, bounded interpreters."""

import base64
import fcntl
import json
import os
import select
import signal
import struct
import subprocess
import sys
from contextlib import suppress
from multiprocessing.connection import Connection
from time import monotonic
from typing import cast

from pydantic import ValidationError

from cmt_verifier.contracts import CompletionInput, ContractError, WorkerLimits
from cmt_verifier.format_contracts import (
    FormatReason,
    FormatReceipt,
    FormatRequest,
    FormatValidation,
    completion_digest,
    make_receipt,
    validate_format_request,
)
from cmt_verifier.format_parse import parse_format_span
from cmt_verifier.rational import FINAL_BYTES, RAW_BYTES, CandidateInvalid

MAX_IPC_BYTES = 4092
MAX_ENVELOPE_BYTES = 64 * 1024


def _send(
    channel: Connection,
    request: FormatRequest,
    completion: CompletionInput,
    digest: str,
    receipt: FormatReceipt,
) -> None:
    try:
        payload = receipt.model_dump_json().encode()
        if len(payload) > MAX_IPC_BYTES:
            payload = (
                make_receipt(request, completion, digest, "unavailable", "worker_error")
                .model_dump_json()
                .encode()
            )
        if len(payload) > MAX_IPC_BYTES:
            raise RuntimeError("Compact unavailable reply exceeds frame cap")
        channel.send_bytes(payload)
    finally:
        channel.close()


def _worker_main(channel: Connection, request: FormatRequest, completion: CompletionInput) -> None:
    digest = completion_digest(completion)
    try:
        try:
            span = parse_format_span(completion.raw, completion.truncated, request.answer_contract)
        except CandidateInvalid as exc:
            receipt = make_receipt(
                request, completion, digest, "format_invalid", cast(FormatReason, exc.reason)
            )
        else:
            receipt = make_receipt(request, completion, digest, "valid", "format_valid", span=span)
    except Exception:
        receipt = make_receipt(request, completion, digest, "unavailable", "worker_error")
    _send(channel, request, completion, digest, receipt)


def _worker_command(fd: int, limits: WorkerLimits) -> list[str]:
    return [
        sys.executable,
        "-I",
        "-m",
        "cmt_verifier._format_worker_entry",
        str(fd),
        str(limits.cpu_seconds),
        str(limits.memory_bytes),
    ]


class _BadFrame(ValueError):
    pass


def _read_exact(fd: int, size: int, deadline: float) -> bytes:
    result = bytearray()
    while len(result) < size:
        remaining = deadline - monotonic()
        if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
            raise TimeoutError
        try:
            data = os.read(fd, size - len(result))
        except BlockingIOError:
            continue
        if not data:
            raise _BadFrame("Incomplete frame")
        result.extend(data)
    return bytes(result)


def _read_frame(fd: int, deadline: float) -> bytes:
    length = struct.unpack("!i", _read_exact(fd, 4, deadline))[0]
    if not 0 < length <= MAX_IPC_BYTES:
        raise _BadFrame("Unsupported/oversized frame")
    payload = _read_exact(fd, length, deadline)
    # Require one complete frame and EOF. A descendant holding the descriptor
    # cannot make this read unbounded; the same deadline governs it.
    remaining = deadline - monotonic()
    if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
        raise TimeoutError
    if os.read(fd, 1):
        raise _BadFrame("Trailing IPC bytes")
    return payload


def _span_bound_to_original(raw: bytes, receipt: FormatReceipt) -> bool:
    start, end = receipt.final_json_start, receipt.final_json_end
    if (
        start is None
        or end is None
        or not 0 <= start < end <= len(raw)
        or end - start > FINAL_BYTES
    ):
        return False
    # Check the reported JSON-byte boundaries without decoding/parsing candidate
    # text in the parent or deriving numerical answers.
    if raw[start : start + 1] != b"{" or raw[end - 1 : end] != b"}":
        return False
    if raw.count(b"<final>") != 1 or raw.count(b"</final>") != 1:
        return False
    opening = raw.find(b"<final>") + len(b"<final>")
    closing = raw.find(b"</final>")
    return (
        opening <= start < end <= closing
        and closing - opening <= FINAL_BYTES
        and not raw[opening:start].strip(b" \t\r\n")
        and not raw[end:closing].strip(b" \t\r\n")
    )


def validate_format(
    request: FormatRequest, completion: CompletionInput, *, limits: WorkerLimits | None = None
) -> FormatValidation:
    request = validate_format_request(request)
    try:
        completion = CompletionInput.model_validate(completion)
        limits = WorkerLimits.model_validate(limits if limits is not None else WorkerLimits())
    except ValidationError as exc:
        raise ContractError("Invalid trusted completion envelope or format-worker limits") from exc
    # Prelimit precedes any hashing/decoding/copying of candidate bytes.
    if len(completion.raw) > RAW_BYTES:
        return FormatValidation(
            receipt=make_receipt(request, completion, None, "format_invalid", "raw_limit")
        )
    digest = completion_digest(completion)

    def unavailable(reason: FormatReason) -> FormatValidation:
        return FormatValidation(
            receipt=make_receipt(request, completion, digest, "unavailable", reason)
        )

    if not sys.platform.startswith("linux"):
        raise ContractError("The bounded format worker currently supports Linux only")
    reader_fd: int | None = None
    writer_fd: int | None = None
    process: subprocess.Popen[bytes] | None = None
    try:
        deadline = monotonic() + limits.wall_seconds
        reader_fd, writer_fd = os.pipe()
        os.set_blocking(reader_fd, False)
        if (
            os.fpathconf(writer_fd, "PC_PIPE_BUF") < MAX_IPC_BYTES + 4
            or fcntl.fcntl(writer_fd, fcntl.F_GETPIPE_SZ) < MAX_IPC_BYTES + 4
        ):
            return unavailable("worker_error")
        process = subprocess.Popen(
            _worker_command(writer_fd, limits),
            pass_fds=(writer_fd,),
            start_new_session=True,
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
        ).encode()
        if len(envelope) > MAX_ENVELOPE_BYTES:
            return unavailable("worker_error")
        try:
            process.communicate(envelope, timeout=max(0.0, deadline - monotonic()))
        except subprocess.TimeoutExpired:
            return unavailable("timeout")
        if process.returncode == -signal.SIGXCPU:
            return unavailable("timeout")
        if process.returncode != 0:
            return unavailable("worker_died")
        try:
            payload = _read_frame(reader_fd, deadline)
        except TimeoutError:
            return unavailable("timeout")
        except (_BadFrame, OSError, ValueError):
            return unavailable("bad_ipc")
        try:
            receipt = FormatReceipt.from_json(payload)
        except (ValueError, RecursionError):
            return unavailable("bad_ipc")
        expected = (
            request.request_id,
            request.problem_id,
            request.group_id,
            request.sample_id,
            request.digest(),
            request.answer_contract.digest(),
            digest,
            len(completion.raw),
            completion.truncated,
            request.answer_contract.kind,
        )
        actual = (
            receipt.request_id,
            receipt.problem_id,
            receipt.group_id,
            receipt.sample_id,
            receipt.request_digest,
            receipt.answer_contract_digest,
            receipt.completion_digest,
            receipt.completion_bytes,
            receipt.truncated,
            receipt.kind,
        )
        if expected != actual:
            return unavailable("bad_ipc")
        if receipt.status == "valid":
            if not _span_bound_to_original(completion.raw, receipt):
                return unavailable("bad_ipc")
            # Slice only after strict receipt, binding and byte-range validation.
            return FormatValidation(
                receipt=receipt,
                final_json=completion.raw[receipt.final_json_start : receipt.final_json_end],
            )
        return FormatValidation(receipt=receipt)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return unavailable("worker_error")
    finally:
        for fd in (reader_fd, writer_fd):
            if fd is not None:
                with suppress(OSError):
                    os.close(fd)
        if process is not None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
