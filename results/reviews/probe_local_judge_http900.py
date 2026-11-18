"""Pinned local HTTP helper variant:900s absolute per-call cap; no retry."""
import hashlib
import http.client
import json
import signal
import time
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path
OVERALL_DEADLINE = float('inf')


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def save(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)


def memory_available() -> int:
    rows = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    return int(rows["MemAvailable"].split()[0]) * 1024


def deadline_expired(signum: int, frame: object) -> None:
    raise TimeoutError("absolute request/probe deadline")


def call(path: Path, endpoint: str, payload: object | None = None) -> dict:
    assert time.monotonic() < OVERALL_DEADLINE
    # Durable attempt marker prevents an interrupted attempt from being silently repeated.
    save(
        path.with_suffix(".attempt.json"),
        canonical(
            {
                "utc": datetime.now(UTC).isoformat(),
                "endpoint": endpoint,
                "request_sha256": None if payload is None else digest(canonical(payload)),
            }
        ),
    )
    start = time.monotonic()
    url = urllib.parse.urlsplit(endpoint)
    assert url.scheme == "http" and url.hostname == "127.0.0.1"
    connection = http.client.HTTPConnection(url.hostname, url.port, timeout=5)
    raw = bytearray()
    status = None
    error = None
    previous = signal.signal(signal.SIGALRM, deadline_expired)
    signal.setitimer(signal.ITIMER_REAL, min(900, OVERALL_DEADLINE - start))
    try:
        connection.connect()
        connection.sock.settimeout(max(0.001, 900 - (time.monotonic() - start)))
        connection.request(
            "GET" if payload is None else "POST",
            url.path,
            body=None if payload is None else canonical(payload),
            headers={"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            status = response.status
            # Whole-body deadline includes loading and response reads. No retry.
            while not response.isclosed():
                remaining = 900 - (time.monotonic() - start)
                if remaining <= 0:
                    raise TimeoutError("whole-response deadline")
                response.fp.raw._sock.settimeout(remaining)
                part = response.read1(min(4096, 65537 - len(raw)))
                if not part:
                    break
                raw.extend(part)
                if len(raw) > 65536:
                    raise ValueError("response body overflow")
            if response.length not in (None, 0):
                raise ValueError("incomplete Content-Length body")
            if status != 200:
                raise ValueError(f"HTTP status {status}")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        connection.close()
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    save(path.with_suffix(".raw.json"), bytes(raw))
    save(
        path.with_suffix(".outcome.json"),
        canonical(
            {
                "http_status": status,
                "wall_seconds": time.monotonic() - start,
                "bytes": len(raw),
                "error": error,
                "uncertain_execution": error is not None,
            }
        ),
    )
    if error is not None:
        raise RuntimeError(error)
    return json.loads(raw)


def unique(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate response key")
        result[key] = value
    return result
