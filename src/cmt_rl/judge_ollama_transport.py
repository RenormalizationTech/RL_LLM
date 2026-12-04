"""One-attempt loopback Ollama transport for reviewed software probes.

Full HTTP envelopes stay in private sidecars. The frozen direct-score-v1 outcome
contains exactly the extracted message.content bytes, not the HTTP envelope.
This module grants no G2/G3/G4, calibration, training or runtime authority.
"""

from __future__ import annotations

import http.client
import os
import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from cmt_rl.judge_contracts import (
    AttemptContext,
    JudgeContractError,
    TransportOutcome,
    decode_json,
    freeze_json,
    sha256,
)
from cmt_rl.judge_request import PreparedJudgeRequest, validate_prepared_request
from cmt_rl.judge_transport import TransportCapabilities

ENVELOPE_CAP = 65536


class _ExchangeFailure(Exception):
    def __init__(self, reason: str, submitted: bool, raw: bytes = b"", complete: bool = False):
        self.reason = reason
        self.submitted = submitted
        self.raw = raw
        self.complete = complete


@contextmanager
def _deadline(end: float) -> Iterator[None]:
    if threading.current_thread() is not threading.main_thread():
        raise JudgeContractError("Absolute HTTP deadline requires the main thread")
    remaining = end - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("HTTP deadline expired before connect")
    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    if old_timer != (0.0, 0.0):
        raise JudgeContractError("Refuse to replace an existing alarm")

    def timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError("Absolute HTTP deadline")

    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def _exchange_loopback(
    host: str, port: int, method: str, path: str, body: bytes | None, end: float
) -> bytes:
    submitted = False
    captured = bytearray()
    conn = http.client.HTTPConnection(host, port, timeout=max(0.001, end - time.monotonic()))
    try:
        with _deadline(end):
            conn.connect()  # A connect failure cannot have submitted the chat body.
            submitted = method == "POST"
            conn.request(method, path, body=body, headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            while True:
                part = response.read1(min(4096, ENVELOPE_CAP + 1 - len(captured)))
                captured.extend(part)
                if len(captured) > ENVELOPE_CAP:
                    raise _ExchangeFailure(
                        "internal", submitted, bytes(captured[:ENVELOPE_CAP]), False
                    )
                if not part:
                    break
            raw = bytes(captured)
            if response.length not in (None, 0):
                raise _ExchangeFailure("internal", submitted, raw, False)
            if response.status != 200:
                raise _ExchangeFailure("internal", submitted, raw, True)
            return raw
    except _ExchangeFailure:
        raise
    except TimeoutError as exc:
        raise _ExchangeFailure("timeout", submitted, bytes(captured)) from exc
    except (OSError, http.client.HTTPException) as exc:
        raise _ExchangeFailure("connection", submitted, bytes(captured)) from exc
    finally:
        conn.close()


class OllamaLocalTransport:
    """Root owns service/placement/binary attestation; metadata is rechecked here.

    runtime_artifact_digest binds the root-verified runtime-file manifest. An API
    version response alone cannot authenticate a binary or its linked libraries.
    Instantiation performs no IO; send performs no retries and no redirects.
    """

    def __init__(
        self,
        *,
        endpoint: str,
        runtime_version: str,
        runtime_artifact_digest: str,
        sidecars: Path,
        timeout_seconds: float = 900,
    ) -> None:
        url = urlsplit(endpoint)
        if (
            url.scheme != "http"
            or url.hostname not in ("127.0.0.1", "::1")
            or url.path not in ("", "/")
            or url.query
            or url.fragment
            or url.username
            or url.password
            or url.port is None
        ):
            raise JudgeContractError("Explicit numeric loopback HTTP base endpoint required")
        if not 0 < timeout_seconds <= 900:
            raise JudgeContractError("HTTP deadline outside reviewed bound")
        self.endpoint = endpoint.rstrip("/")
        self.host = url.hostname
        self.port = url.port
        self.version = runtime_version
        self.runtime_digest = runtime_artifact_digest
        self.sidecars = sidecars
        self.timeout = timeout_seconds
        self._attempts: set[str] = set()

    @property
    def capabilities(self) -> TransportCapabilities:
        return TransportCapabilities(transport_kind="ollama_local", reliable_idempotency=False)

    def _exchange(self, method: str, path: str, body: bytes | None, end: float) -> bytes:
        return _exchange_loopback(self.host, self.port, method, path, body, end)

    def _attest(self, request: PreparedJudgeRequest, end: float) -> None:
        version = decode_json(self._exchange("GET", "/api/version", None, end))
        resident = decode_json(self._exchange("GET", "/api/ps", None, end))
        if not isinstance(version, dict) or version.get("version") != self.version:
            raise JudgeContractError("Live Ollama version mismatch")
        if not isinstance(resident, dict) or not isinstance(resident.get("models"), list):
            raise JudgeContractError("Missing resident model metadata")
        models = resident["models"]
        if len(models) != 1 or not isinstance(models[0], dict):
            raise JudgeContractError("Expected one own resident model")
        model = models[0]
        if (
            model.get("digest") != request.spec.model_digest
            or model.get("name") != request.spec.model_name
        ):
            raise JudgeContractError("Live resident model identity mismatch")

    def _capture(self, attempt: str, raw: bytes, complete: bool) -> dict[str, object]:
        if not self.sidecars.is_dir() or self.sidecars.stat().st_mode & 0o077:
            raise JudgeContractError("Sidecar directory must already be private0700")
        path = self.sidecars / f"{attempt}.envelope"
        with path.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        return {
            "envelope_file": path.name,
            "envelope_sha256": sha256(raw),
            "envelope_bytes": len(raw),
            "envelope_capture_complete": complete,
            "envelope_hash_scope": "full" if complete else "captured_prefix",
        }

    def send(self, request: PreparedJudgeRequest, context: AttemptContext) -> TransportOutcome:
        request = validate_prepared_request(request)
        context = AttemptContext.model_validate(context)
        if (
            request.spec.transport_kind != "ollama_local"
            or request.spec.endpoint != self.endpoint
            or request.spec.runtime_version != self.version
            or request.spec.runtime_artifact_digest != self.runtime_digest
            or context.request_fingerprint != request.fingerprint
        ):
            raise JudgeContractError("Foreign request/context/session identity")
        if context.attempt_id in self._attempts:
            raise JudgeContractError("An attempt cannot be submitted twice")
        if request.wire.get("stream") is not False:
            raise JudgeContractError("Only non-streaming chat is supported")
        if not self.sidecars.is_dir() or self.sidecars.stat().st_mode & 0o077:
            raise JudgeContractError("Sidecar directory must already be private0700")
        if (self.sidecars / f"{context.attempt_id}.envelope").exists():
            raise JudgeContractError("Prior attempt evidence exists; no resubmission")
        if request.spec.options.get("num_predict") != 768:
            raise JudgeContractError("Only the reviewed768-token software profile is supported")
        self._attempts.add(context.attempt_id)
        start = time.monotonic()
        seconds = min(self.timeout, (context.attempt_deadline_unix_ns - time.time_ns()) / 1e9)
        end = start + seconds
        raw = b""
        captured = False
        chat_started = False
        try:
            self._attest(request, end)
            chat_started = True
            raw = self._exchange("POST", "/api/chat", request.wire_bytes, end)
            capture = self._capture(context.attempt_id, raw, True)
            captured = True
            envelope = decode_json(raw)
            if not isinstance(envelope, dict):
                raise JudgeContractError("Envelope is not an object")
            message = envelope.get("message")
            if (
                envelope.get("done") is not True
                or envelope.get("model") != request.spec.model_name
                or not isinstance(envelope.get("done_reason"), str)
                or not isinstance(message, dict)
                or message.get("role") != "assistant"
                or not isinstance(message.get("content"), str)
                or not isinstance(message.get("thinking", ""), str)
            ):
                raise JudgeContractError("Incomplete/mismatched chat envelope")
            count = envelope.get("eval_count")
            prompt = envelope.get("prompt_eval_count")
            if (
                type(count) is not int
                or count < 0
                or (prompt is not None and (type(prompt) is not int or prompt < 0))
            ):
                raise JudgeContractError("Unknown/invalid output usage")
            content = message["content"].encode("utf-8")
            if len(content) > ENVELOPE_CAP:
                raise JudgeContractError("Score content exceeds outcome bound")
            usage = capture | {
                "input_tokens": prompt,
                "output_tokens": count,
                "thinking_bytes": len(message.get("thinking", "").encode("utf-8")),
                "backend_passes_bound": 2,
                "backend_tokens_bound": 1536,
            }
            return TransportOutcome(
                attempt=context,
                state="response",
                reason="received",
                raw_response=content,
                raw_response_sha256=sha256(content),
                score_content=content,
                score_content_sha256=sha256(content),
                reported_total_bytes=len(content),
                finish_reason=envelope["done_reason"],
                truncated=envelope["done_reason"] == "length" or count > 768,
                observed_model_digest=request.spec.model_digest,
                runtime_attestation_digest=self.runtime_digest,
                usage_json=freeze_json(usage),
                execution="executed",
                latency_seconds=time.monotonic() - start,
            )
        except (_ExchangeFailure, JudgeContractError, ValueError, UnicodeError) as exc:
            reason: Literal["timeout", "connection", "internal"] = "internal"
            execution: Literal["not_executed", "uncertain"] = (
                "uncertain" if chat_started else "not_executed"
            )
            complete = bool(raw)
            if isinstance(exc, _ExchangeFailure):
                raw, complete = exc.raw, exc.complete
                if exc.reason in ("timeout", "connection"):
                    reason = "timeout" if exc.reason == "timeout" else "connection"
                execution = "uncertain" if exc.submitted else "not_executed"
            # A sidecar IO failure propagates: never silently lose the response evidence.
            if not captured:
                capture = self._capture(context.attempt_id, raw, complete)
            return TransportOutcome(
                attempt=context,
                state="unavailable",
                reason=reason,
                raw_response_sha256=sha256(b""),
                usage_json=freeze_json(capture | {"input_tokens": None, "output_tokens": None}),
                execution=execution,
                latency_seconds=time.monotonic() - start,
            )
