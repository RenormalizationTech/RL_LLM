"""Scripted loopback wire responses. No Ollama or model endpoint is contacted."""

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from cmt_rl import judge_reserved_transport as transport_module
from cmt_rl.judge_contracts import canonical_object, freeze_json, sha256
from cmt_rl.judge_ollama_transport import _ExchangeFailure
from cmt_rl.judge_reserved_transport import (
    ReservedScoreProfile,
    ReservedScoreResult,
    ReservedScoreTransport,
)
from cmt_rl.judge_scores import ScoreUnavailable

SYSTEM = "  Public grading instructions.\n"
USER = '{"candidate":"ΔE = −2"}\n'
PROMPT = [4, 11, 8, 2]
CLOSE = 99
ALIAS = "qwen38-smoke"
MODEL = "/isolated/qwen38.gguf"
BUILD = "b1-391fac164"


def profile(**overrides: object) -> ReservedScoreProfile:
    return ReservedScoreProfile.model_validate(
        dict(
            endpoint="http://127.0.0.1:12588",
            runtime_artifact_digest="a" * 64,
            runtime_build=BUILD,
            model_path=MODEL,
            model_alias=ALIAS,
            model_digest="b" * 64,
            context_tokens=96,
            total_tokens=16,
            reasoning_tokens=8,
            timeout_seconds=5.0,
            seed=23,
            temperature=0.0,
            top_k=64,
            top_p=0.95,
            min_p=0.0,
            repeat_penalty=1.0,
            repeat_last_n=64,
            frequency_penalty=0.0,
            presence_penalty=0.0,
        )
        | overrides
    )


@dataclass
class Script:
    completions: list[dict[str, object] | _ExchangeFailure] = field(default_factory=list)
    props: dict[str, object] = field(
        default_factory=lambda: {
            "build_info": BUILD,
            "model_path": MODEL,
            "model_alias": ALIAS,
            "total_slots": 1,
            "is_sleeping": False,
            "default_generation_settings": {"n_ctx": 96, "params": {"speculative.types": "none"}},
        }
    )
    close_tokens: list[int] = field(default_factory=lambda: [CLOSE])
    calls: list[tuple[str, dict[str, object] | None, float]] = field(default_factory=list)

    def exchange(
        self, host: str, port: int, method: str, path: str, raw: bytes | None, end: float
    ) -> bytes:
        assert host == "127.0.0.1" and port == 12588
        assert method == ("GET" if path == "/props" else "POST")
        body = canonical_object(raw) if raw is not None else None
        self.calls.append((path, body, end))
        if path == "/props":
            return freeze_json(self.props)
        assert body is not None
        if path == "/tokenize":
            assert body["parse_special"] is True
            if body["content"] == "</think>":
                assert body["add_special"] is False
                return freeze_json({"tokens": self.close_tokens})
            assert body["add_special"] is True
            assert body["content"] == (
                "<|im_start|>system\n" + SYSTEM + "<|im_end|>\n"
                "<|im_start|>user\n" + USER + "<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n"
            )
            return freeze_json({"tokens": PROMPT})
        assert path == "/completion" and self.completions
        response = self.completions.pop(0)
        if isinstance(response, _ExchangeFailure):
            raise response
        prompt = body["prompt"]
        assert isinstance(prompt, list)
        return freeze_json(
            {
                "model": ALIAS,
                "stop": True,
                "generation_settings/n_predict": body["n_predict"],
                "truncated": False,
                "tokens_evaluated": len(prompt),
            }
            | response
        )

    @property
    def generations(self) -> list[dict[str, object]]:
        return [
            request
            for path, request, _ in self.calls
            if path == "/completion" and request is not None
        ]


def completion(
    tokens: list[int],
    *,
    stop: str = "eos",
    word: str = "",
    content: str = '{"score":0.75}',
    **overrides: object,
) -> dict[str, object]:
    return {
        "tokens": tokens,
        "tokens_predicted": len(tokens),
        "stop_type": stop,
        "stopping_word": word,
        "content": content,
    } | overrides


def natural() -> dict[str, object]:
    return completion([5, 7, CLOSE], stop="word", word="</think>", content="derive Δ")


def capped(size: int) -> dict[str, object]:
    return completion([42] * size, stop="limit", content='{"score":1}')


def send(
    monkeypatch: pytest.MonkeyPatch,
    sidecars: Path,
    script: Script,
    *,
    attempt: str = "synthetic",
    **overrides: object,
) -> ReservedScoreResult:
    monkeypatch.setattr(transport_module, "_exchange_loopback", script.exchange)
    return ReservedScoreTransport(profile(**overrides), sidecars=sidecars).send(
        system=SYSTEM, user=USER, attempt_id=attempt
    )


def test_forced_close_spends_one_token_and_records_every_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script = Script([capped(8), completion([74] * 7)])
    result = send(monkeypatch, tmp_path, script)

    assert (result.close, result.inserted_close_tokens, result.failure) == ("forced", 1, None)
    assert result.score.score_ticks == 3
    assert result.output_tokens == 15 and result.charged_tokens == 16
    reasoning, score = script.generations
    assert reasoning["n_predict"] == 8 and score["n_predict"] == 7
    assert reasoning["prompt"] == PROMPT
    assert score["prompt"] == PROMPT + [42] * 8 + [CLOSE]
    assert reasoning["stop"] == reasoning["preserved_tokens"] == ["</think>"]
    assert "json_schema" not in reasoning and "json_schema" in score
    assert score["stop"] == []
    assert len({end for _, _, end in script.calls}) == 1
    directory = tmp_path / "synthetic"
    assert (directory.stat().st_mode & 0o777) == 0o700
    identity = (directory / "identity.json").read_bytes()
    assert sha256(identity) == result.fingerprint
    assert canonical_object(identity)["messages"] == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER},
    ]
    for receipt in result.generations:
        request = (directory / f"{receipt.stage}.request.json").read_bytes()
        raw = (directory / f"{receipt.stage}.envelope").read_bytes()
        assert sha256(request) == receipt.request_sha256
        assert sha256(raw) == receipt.response_sha256
        assert receipt.capture_complete and receipt.execution == "executed"
        assert receipt.reported_prompt_tokens == receipt.prompt_tokens
        assert receipt.response_bytes == len(raw)
    assert canonical_object((directory / "result.json").read_bytes())["charged_tokens"] == 16


def test_unreserved_control_parity_on_natural_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reserved_script = Script([natural(), completion([74] * 6)])
    control_script = Script([natural(), completion([74] * 6)])
    reserved = send(monkeypatch, tmp_path, reserved_script)
    control = send(monkeypatch, tmp_path, control_script, attempt="control", reasoning_tokens=None)

    assert reserved.score == control.score
    assert reserved.close == control.close == "natural"
    assert reserved.inserted_close_tokens == control.inserted_close_tokens == 0
    assert reserved.output_tokens == control.output_tokens == 9
    assert reserved.fingerprint != control.fingerprint
    assert reserved_script.generations[0] | {"n_predict": 16} == control_script.generations[0]
    assert reserved_script.generations[1] == control_script.generations[1]
    assert control_script.generations[1]["prompt"] == PROMPT + [5, 7, CLOSE]
    assert control_script.generations[1]["n_predict"] == 13


def test_unreserved_cap_does_not_recover_score_or_start_another_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    script = Script([capped(16)])
    result = send(monkeypatch, tmp_path, script, reasoning_tokens=None)
    assert result.failure == "truncated"
    assert result.close is None and result.output_tokens == 16
    assert len(script.generations) == 1
    with pytest.raises(ScoreUnavailable):
        result.score.trainer_float()


def test_identity_binds_budgets_and_is_repeatable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def run(attempt: str, **overrides: object) -> str:
        script = Script([natural(), completion([74])])
        return send(monkeypatch, tmp_path, script, attempt=attempt, **overrides).fingerprint

    baseline = run("first")
    assert baseline == run("repeat")
    assert baseline != run("different-cap", reasoning_tokens=9)
    assert baseline != run("different-total", total_tokens=17)
    script = Script()
    with pytest.raises(FileExistsError):
        send(monkeypatch, tmp_path, script, attempt="first")
    assert script.calls == []


@pytest.mark.parametrize(
    ("first", "failure", "output"),
    [
        (completion([1] * 9, stop="limit"), "budget", 9),
        (completion([1, 2]), "missing_close", 2),
        (completion([1, 2], stop="word", word="</think>"), "bad_response", 2),
        (completion([1, CLOSE, CLOSE], stop="word", word="</think>"), "bad_response", 3),
        (capped(8) | {"generation_settings/n_predict": 10}, "bad_response", 8),
        (capped(8) | {"tokens_evaluated": 3}, "bad_response", 8),
        (capped(8) | {"truncated": True}, "context_limit", 8),
        (capped(8) | {"tokens_predicted": None}, "bad_response", None),
    ],
)
def test_unverified_reasoning_prevents_continuation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    first: dict[str, object],
    failure: str,
    output: int | None,
) -> None:
    script = Script([first])
    result = send(monkeypatch, tmp_path, script)
    assert result.failure == failure and result.output_tokens == output
    assert len(script.generations) == 1
    assert result.close is None and result.score.state == "unavailable"


@pytest.mark.parametrize(
    ("final", "failure", "reason"),
    [
        (completion([5], content='{"score":0.75,"score":1}'), "score_invalid", "json"),
        (completion([5], content='{"score":"1"}'), "score_invalid", "schema"),
        (
            completion([5], content='{"score":0.50000000000000000001}'),
            "score_invalid",
            "not_anchor",
        ),
        (completion([5], content='{"score":1}\nHere is why.'), "score_invalid", "json"),
        (capped(13), "truncated", "truncated"),
        (completion([5] * 14), "budget", "transport"),
    ],
)
def test_final_rejections_are_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    final: dict[str, object],
    failure: str,
    reason: str,
) -> None:
    result = send(monkeypatch, tmp_path, Script([natural(), final]))
    assert (result.close, result.failure, result.score.reason) == ("natural", failure, reason)
    with pytest.raises(ScoreUnavailable):
        result.score.trainer_float()


@pytest.mark.parametrize("submitted", [False, True])
def test_timeout_keeps_partial_envelope_and_usage_uncertainty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, submitted: bool
) -> None:
    partial = b'{"content":' if submitted else b""
    script = Script([capped(8), _ExchangeFailure("timeout", submitted, partial)])
    result = send(monkeypatch, tmp_path, script)
    assert (result.close, result.failure, result.score.state) == (
        "forced",
        "timeout",
        "unavailable",
    )
    assert result.output_tokens == (None if submitted else 8)
    assert result.generations[1].execution == ("uncertain" if submitted else "not_executed")
    assert not result.generations[1].capture_complete
    assert (tmp_path / "synthetic" / "score.envelope").read_bytes() == partial
    assert not script.completions and len(script.generations) == 2


@pytest.mark.parametrize(
    ("props", "close_tokens", "total", "failure"),
    [
        ({"model_path": "/different.gguf"}, [CLOSE], 16, "runtime_identity"),
        ({"is_sleeping": True}, [CLOSE], 16, "runtime_identity"),
        ({"total_slots": True}, [CLOSE], 16, "runtime_identity"),
        ({}, [99, 100], 16, "runtime_identity"),
        ({}, [CLOSE], 92, "context_limit"),
    ],
)
def test_preflight_failure_sends_no_generation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    props: dict[str, object],
    close_tokens: list[int],
    total: int,
    failure: str,
) -> None:
    script = Script(close_tokens=close_tokens)
    script.props.update(props)
    result = send(monkeypatch, tmp_path, script, total_tokens=total)
    assert result.failure == failure and result.output_tokens == 0
    assert result.generations == () and script.generations == []
