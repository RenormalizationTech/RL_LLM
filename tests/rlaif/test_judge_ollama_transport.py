"""Fake loopback HTTP only; known excluded software inputs, no model or data loader."""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from cmt_rl.dataset_build import render_public
from cmt_rl.dataset_pool import opaque_problem
from cmt_rl.judge_contracts import AttemptContext, FrozenJudgeSpec, JudgeContractError, sha256
from cmt_rl.judge_ollama_transport import ENVELOPE_CAP, OllamaLocalTransport
from cmt_rl.judge_request import PreparedJudgeRequest, prepare_judge_request
from cmt_rl.judge_transport import score_transport_outcome
from cmt_rl.public_tasks import PublicTask, answer_contract_for
from cmt_verifier.p1_contracts import P1Problem
from tests.g1_helpers import original, snapshot

MODEL = "fake-loopback-model:no-weights"
MODEL_HASH = sha256(b"fake-loopback-model")
RUNTIME_HASH = sha256(b"fake-loopback-runtime")


@pytest.fixture
def fake_server() -> Iterator[dict[str, Any]]:
    state: dict[str, Any] = {
        "posts": [],
        "delay": 0,
        "version": "test-v1",
        "digest": MODEL_HASH,
        "response": {
            "model": MODEL,
            "done": True,
            "done_reason": "stop",
            "eval_count": 12,
            "prompt_eval_count": 99,
            "message": {
                "role": "assistant",
                "content": '{"score":1}',
                "thinking": "private synthetic thinking",
            },
        },
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *args: Any) -> None:
            pass

        def reply(self, payload: Any) -> None:
            raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            time.sleep(state["delay"])
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self) -> None:
            if self.path == "/api/version":
                self.reply({"version": state["version"]})
            elif self.path == "/api/ps":
                self.reply({"models": [{"name": MODEL, "digest": state["digest"]}]})
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            state["posts"].append((self.path, raw))
            self.reply(state["response"])

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    state["endpoint"] = f"http://127.0.0.1:{server.server_port}"
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=1)


def software_task() -> PublicTask:
    path = (
        Path(__file__).resolve().parents[2]
        / "results/reviews/judge_fixture_s2b_software_bindings.json"
    )
    binding = next(
        b
        for b in json.loads(path.read_bytes())["bindings"]
        if b["binding"]["software_case_id"] == "pm-nonzero_cubic"
    )
    problem = opaque_problem(P1Problem.model_validate_json(binding["problem_json"]))
    return PublicTask(
        example_id=problem.problem_id,
        prompt=render_public(problem),
        problem=problem,
        answer_contract=answer_contract_for(problem),
        content_sha256=sha256(b"transport software fixture"),
        purpose="software_validation",
        partition="train",
        development_role=None,
    )


def prepared(endpoint: str) -> list[PreparedJudgeRequest]:
    task = software_task()
    finals = (
        b'{"kind":"series","coefficients":["0","1","-1/2"]}',
        b'{"kind":"series","coefficients":["0","1","1/2"]}',
        b'{"kind":"series","coefficients":["0","2","-1/2"]}',
    )
    originals = [
        original(task, b"<final>" + final + b"</final>", token=str(index))
        for index, final in enumerate(finals)
    ]
    spec = FrozenJudgeSpec.from_options(
        transport_kind="ollama_local",
        defaults_resolved=True,
        endpoint=endpoint,
        model_name=MODEL,
        model_digest=MODEL_HASH,
        quantization="fake-no-model",
        runtime_name="fake-loopback-test",
        runtime_version="test-v1",
        runtime_artifact_digest=RUNTIME_HASH,
        native_template_version="fake-native",
        native_template_utf8=b"fake-native",
        native_template_digest=sha256(b"fake-native"),
        options={"num_predict": 768},
        parameters={"stream": False, "think": "low"},
    )
    return [prepare_judge_request(value, snapshot(value), spec) for value in originals]


def context(request: PreparedJudgeRequest, token: str = "1") -> AttemptContext:
    now = time.time_ns()
    return AttemptContext(
        attempt_id=f"software-test-{token}",
        request_fingerprint=request.fingerprint,
        logical_resolution_id=f"software-logical-{token}",
        mode="training",
        fence_epoch=1,
        lease_token=f"software-token-{token}",
        attempt_number=1,
        attempt_deadline_unix_ns=now + 10_000_000_000,
        lease_expires_unix_ns=now + 11_000_000_000,
    )


def transport(endpoint: str, tmp_path: Path, timeout: float = 2) -> OllamaLocalTransport:
    tmp_path.chmod(0o700)
    return OllamaLocalTransport(
        endpoint=endpoint,
        runtime_version="test-v1",
        runtime_artifact_digest=RUNTIME_HASH,
        sidecars=tmp_path,
        timeout_seconds=timeout,
    )


def test_post_body_preserves_exact_public_problem_and_final(
    fake_server: dict[str, Any],
    tmp_path: Path,
) -> None:
    requests = prepared(fake_server["endpoint"])
    task = requests[0].original_snapshot.original().task
    live = transport(fake_server["endpoint"], tmp_path)
    assert not live.capabilities.reliable_idempotency
    for i, request in enumerate(requests):
        ctx = context(request, str(i))
        outcome = live.send(request, ctx)
        score = score_transport_outcome(request, ctx, outcome)
        assert score.score_ticks == 4
        assert fake_server["posts"][-1] == ("/api/chat", request.wire_bytes)
        user = json.loads(request.messages[1]["content"])
        assert set(user) == {"public_problem", "final_answer_json"}
        assert user["public_problem"] == task.prompt
        assert user["final_answer_json"].encode() == request.final_json
        assert "annotation" not in user and "expected_ticks" not in user
        assert outcome.raw_response == outcome.score_content == b'{"score":1}'
        assert b"thinking" not in outcome.raw_response
        envelope = (tmp_path / f"{ctx.attempt_id}.envelope").read_bytes()
        assert sha256(envelope) == outcome.usage["envelope_sha256"]
        thinking_bytes = outcome.usage["thinking_bytes"]
        assert isinstance(thinking_bytes, int) and thinking_bytes > 0
        with pytest.raises(JudgeContractError, match="twice"):
            live.send(request, ctx)
    assert len(fake_server["posts"]) == 3


@pytest.mark.parametrize(
    "content,ticks",
    [
        ('{"score":0}', 0),
        ('{"score":0.25}', 1),
        ('{"score":0.5}', 2),
        ('{"score":0.75}', 3),
        ('{"score":true}', None),
        ("not JSON", None),
        ('{"score":0.75000000000000000001}', None),
    ],
)
def test_strict_score_path(
    fake_server: dict[str, Any], tmp_path: Path, content: str, ticks: int | None
) -> None:
    fake_server["response"]["message"]["content"] = content
    request = prepared(fake_server["endpoint"])[0]
    ctx = context(request)
    outcome = transport(fake_server["endpoint"], tmp_path).send(request, ctx)
    assert score_transport_outcome(request, ctx, outcome).score_ticks == ticks
    assert len(fake_server["posts"]) == 1


@pytest.mark.parametrize("reason,count", [("length", 768), ("stop", 769)])
def test_RC1_unavailable_never_resampled(
    fake_server: dict[str, Any], tmp_path: Path, reason: str, count: int
) -> None:
    fake_server["response"].update(done_reason=reason, eval_count=count)
    request = prepared(fake_server["endpoint"])[0]
    ctx = context(request)
    outcome = transport(fake_server["endpoint"], tmp_path).send(request, ctx)
    assert outcome.truncated and score_transport_outcome(request, ctx, outcome).score_ticks is None
    assert outcome.usage["backend_tokens_bound"] == 1536
    assert len(fake_server["posts"]) == 1


@pytest.mark.parametrize(
    "response",
    [
        b"not-json",
        b"x" * (ENVELOPE_CAP + 1),
        {"done": False},
        {
            "done": True,
            "model": MODEL,
            "done_reason": "stop",
            "message": {"role": "assistant", "content": '{"score":1}'},
        },
    ],
)
def test_bad_envelope_and_unknown_usage_stop_without_zero(
    fake_server: dict[str, Any],
    tmp_path: Path,
    response: Any,
) -> None:
    fake_server["response"] = response
    request = prepared(fake_server["endpoint"])[0]
    outcome = transport(fake_server["endpoint"], tmp_path).send(request, context(request))
    assert outcome.state == "unavailable" and outcome.execution == "uncertain"
    assert outcome.score_content is None and outcome.usage["output_tokens"] is None
    assert len(fake_server["posts"]) == 1


@pytest.mark.parametrize("key,value", [("version", "wrong"), ("digest", "0" * 64)])
def test_identity_failure_prevents_submission(
    fake_server: dict[str, Any], tmp_path: Path, key: str, value: str
) -> None:
    fake_server[key] = value
    request = prepared(fake_server["endpoint"])[0]
    outcome = transport(fake_server["endpoint"], tmp_path).send(request, context(request))
    assert outcome.state == "unavailable" and outcome.execution == "not_executed"
    assert not fake_server["posts"]


def test_timeout_after_POST_is_uncertain_without_retry(
    fake_server: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = prepared(fake_server["endpoint"])[0]
    live = transport(fake_server["endpoint"], tmp_path, timeout=0.15)
    # Metadata passes immediately, only chat response stalls.
    original = live._attest

    def attest(req: PreparedJudgeRequest, end: float) -> None:
        original(req, end)
        fake_server["delay"] = 0.3

    monkeypatch.setattr(live, "_attest", attest)
    outcome = live.send(request, context(request))
    assert outcome.reason == "timeout" and outcome.execution == "uncertain"
    assert len(fake_server["posts"]) == 1


def test_connection_before_send_is_not_executed(tmp_path: Path) -> None:
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]  # Reserved but not listening.
        request = prepared(f"http://127.0.0.1:{port}")[0]
        outcome = transport(f"http://127.0.0.1:{port}", tmp_path).send(request, context(request))
    assert outcome.reason == "connection" and outcome.execution == "not_executed"


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://example.com:80",
        "http://localhost:80",
        "http://127.0.0.1:80/api/chat",
        "mock://fake/test",
        "http://user@127.0.0.1:80",
    ],
)
def test_non_numeric_loopback_base_rejected(endpoint: str, tmp_path: Path) -> None:
    with pytest.raises(JudgeContractError):
        transport(endpoint, tmp_path)


def test_mock_or_tampered_request_rejected_before_HTTP(
    fake_server: dict[str, Any], tmp_path: Path
) -> None:
    request = prepared(fake_server["endpoint"])[0]
    live = transport(fake_server["endpoint"], tmp_path)
    with pytest.raises(JudgeContractError):
        live.send(request.model_copy(update={"wire_bytes": b"{}"}), context(request))
    wrong = context(request).model_copy(update={"request_fingerprint": "0" * 64})
    with pytest.raises(JudgeContractError):
        live.send(request, wrong)
    assert not fake_server["posts"]
