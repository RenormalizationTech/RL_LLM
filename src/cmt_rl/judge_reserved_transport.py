"""Experimental two-pass Qwen3.8 text judging through an isolated llama-server.

The caller owns process startup and attests the executable, libraries, launch
flags, and GGUF. This transport binds those identities and checks /props before
using the resident endpoint. All HTTP shares one deadline and has no retries.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast
from urllib.parse import urlsplit

from pydantic import Field, TypeAdapter, model_validator

from cmt_rl.judge_contracts import Hash, JudgeRecord, decode_json, freeze_json, sha256
from cmt_rl.judge_ollama_transport import _exchange_loopback, _ExchangeFailure
from cmt_rl.judge_rubric import SCORE_SCHEMA_JSON
from cmt_rl.judge_scores import ScoreValidation, parse_score_response, unavailable_score
from cmt_verifier.contracts import Identity

_CLOSE = "</think>"
_VERSION = "qwen38-llama-token-continuation-v1"
_ATTEMPT_ID = TypeAdapter(Identity)
Stage = Literal["reasoning", "score"]
Close = Literal["natural", "forced"]
Failure = Literal[
    "timeout",
    "connection",
    "bad_response",
    "runtime_identity",
    "context_limit",
    "missing_close",
    "budget",
    "truncated",
    "score_invalid",
]


class ReservedScoreProfile(JudgeRecord):
    endpoint: str
    runtime_artifact_digest: Hash
    runtime_build: str
    model_path: str
    model_alias: str
    model_digest: Hash
    context_tokens: int = Field(gt=0)
    total_tokens: int = Field(ge=1, le=4096)
    reasoning_tokens: int | None = Field(default=None, ge=1)
    timeout_seconds: float = Field(default=900.0, gt=0, le=900)
    # Explicit sampling settings shared by both passes and both policies.
    seed: int = Field(ge=0, lt=2**32 - 1)
    temperature: float = Field(ge=0)
    top_k: int = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    min_p: float = Field(ge=0, le=1)
    repeat_penalty: float = Field(gt=0)
    repeat_last_n: int = Field(ge=0)
    frequency_penalty: float
    presence_penalty: float

    @model_validator(mode="after")
    def check_profile(self) -> ReservedScoreProfile:
        url = urlsplit(self.endpoint)
        if (
            url.scheme != "http"
            or url.hostname not in ("127.0.0.1", "::1")
            or url.port is None
            or url.port == 0
            or url.path
            or url.query
            or url.fragment
            or url.username is not None
            or url.password is not None
        ):
            raise ValueError("Use a numeric loopback HTTP origin with an explicit port")
        if (
            not Path(self.model_path).is_absolute()
            or not self.model_alias
            or not self.runtime_build
        ):
            raise ValueError("Require the launched GGUF path, model alias and runtime build")
        if self.reasoning_tokens is not None and self.reasoning_tokens + 1 >= self.total_tokens:
            raise ValueError("Reserve at least one token for forced close and one for scoring")
        return self


@dataclass(frozen=True)
class GenerationReceipt:
    stage: Stage
    n_predict: int
    prompt_tokens: int
    reported_prompt_tokens: int | None
    reported_output_tokens: int | None
    stop_type: str | None
    stopping_word: str | None
    request_sha256: str
    response_sha256: str
    response_bytes: int
    capture_complete: bool
    execution: Literal["not_executed", "uncertain", "executed"]
    latency_seconds: float


@dataclass(frozen=True)
class ReservedScoreResult:
    fingerprint: str
    close: Close | None
    inserted_close_tokens: int
    generations: tuple[GenerationReceipt, ...]
    score: ScoreValidation
    failure: Failure | None

    @property
    def output_tokens(self) -> int | None:
        """Sampled output across both passes. Unknown when a submitted pass lacks usage."""
        total = 0
        for receipt in self.generations:
            if receipt.execution == "not_executed":
                continue
            if receipt.reported_output_tokens is None:
                return None
            total += receipt.reported_output_tokens
        return total

    @property
    def charged_tokens(self) -> int | None:
        """Sampled tokens plus the close token budgeted in a forced continuation."""
        sampled = self.output_tokens
        return None if sampled is None else sampled + self.inserted_close_tokens


class _Unavailable(Exception):
    def __init__(self, reason: Failure) -> None:
        self.reason = reason


def render_qwen38_judge_prompt(system: str, user: str) -> str:
    """Text-only Qwen3.8 assistant prefill matching Ollama's medium scaffold.

    Message contents are interpolated verbatim, including Unicode and whitespace.
    """
    if type(system) is not str or type(user) is not str or not system or not user:
        raise ValueError("Require exact nonempty system and user message strings")
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _tokens(value: object) -> list[int]:
    if type(value) is not list or not value or any(_count(token) is None for token in value):
        raise _Unavailable("bad_response")
    return cast(list[int], value)


def _object(raw: bytes) -> dict[str, object]:
    try:
        value = decode_json(raw)
    except (ValueError, RecursionError) as exc:
        raise _Unavailable("bad_response") from exc
    if not isinstance(value, dict):
        raise _Unavailable("bad_response")
    return value


def _save(path: Path, raw: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _failure(exc: _ExchangeFailure) -> _Unavailable:
    if exc.reason == "timeout":
        return _Unavailable("timeout")
    if exc.reason == "connection":
        return _Unavailable("connection")
    return _Unavailable("bad_response")


class ReservedScoreTransport:
    def __init__(self, profile: ReservedScoreProfile, *, sidecars: Path) -> None:
        self.profile = ReservedScoreProfile.model_validate(profile)
        self.sidecars = sidecars
        url = urlsplit(self.profile.endpoint)
        assert url.hostname is not None and url.port is not None
        self._host, self._port = url.hostname, url.port

    def _exchange(self, path: str, body: bytes | None, end: float) -> bytes:
        method = "GET" if body is None else "POST"
        return _exchange_loopback(self._host, self._port, method, path, body, end)

    def _metadata(self, path: str, body: bytes | None, end: float) -> dict[str, object]:
        try:
            return _object(self._exchange(path, body, end))
        except _ExchangeFailure as exc:
            raise _failure(exc) from exc

    def _attest(self, end: float) -> None:
        props = self._metadata("/props", None, end)
        settings = props.get("default_generation_settings")
        params = settings.get("params") if isinstance(settings, dict) else None
        if (
            props.get("build_info") != self.profile.runtime_build
            or props.get("model_path") != self.profile.model_path
            or props.get("model_alias") != self.profile.model_alias
            or _count(props.get("total_slots")) != 1
            or props.get("is_sleeping") is not False
            or not isinstance(settings, dict)
            or _count(settings.get("n_ctx")) != self.profile.context_tokens
            or not isinstance(params, dict)
            or params.get("speculative.types") not in ("", "none")
        ):
            raise _Unavailable("runtime_identity")

    def _tokenize(self, text: str, *, add_special: bool, end: float) -> list[int]:
        request = freeze_json({"content": text, "add_special": add_special, "parse_special": True})
        return _tokens(self._metadata("/tokenize", request, end).get("tokens"))

    def _complete(
        self,
        stage: Stage,
        prompt: list[int],
        cap: int,
        end: float,
        directory: Path,
        receipts: list[GenerationReceipt],
    ) -> dict[str, object]:
        options = self.profile.model_dump(
            include={
                "seed",
                "temperature",
                "top_k",
                "top_p",
                "min_p",
                "repeat_penalty",
                "repeat_last_n",
                "frequency_penalty",
                "presence_penalty",
            }
        )
        options.update(
            prompt=prompt,
            stream=False,
            cache_prompt=False,
            n_predict=cap,
            n_cmpl=1,
            return_tokens=True,
            ignore_eos=False,
            n_probs=0,
            typical_p=1.0,
            n_keep=0,
            reasoning_budget_tokens=-1,
            # Ensure the runner exposes the special tag to its stop matcher.
            preserved_tokens=[_CLOSE] if stage == "reasoning" else [],
            stop=[_CLOSE] if stage == "reasoning" else [],
            response_fields=[
                "model",
                "content",
                "tokens",
                "tokens_evaluated",
                "tokens_predicted",
                "stop",
                "stop_type",
                "stopping_word",
                "truncated",
                "generation_settings/n_predict",
            ],
        )
        if stage == "score":
            options["json_schema"] = decode_json(SCORE_SCHEMA_JSON)
        body = freeze_json(options)
        _save(directory / f"{stage}.request.json", body)
        start = time.monotonic()
        raw = b""
        complete = False
        reply: dict[str, object] = {}
        execution: Literal["not_executed", "uncertain", "executed"] = "uncertain"
        try:
            raw = self._exchange("/completion", body, end)
            complete = True
            reply = _object(raw)
            if reply.get("model") != self.profile.model_alias:
                raise _Unavailable("runtime_identity")
            if reply.get("stop") is not True:
                raise _Unavailable("bad_response")
            execution = "executed"
        except _ExchangeFailure as exc:
            raw, complete = exc.raw, exc.complete
            if not exc.submitted:
                execution = "not_executed"
            raise _failure(exc) from exc
        finally:
            stop, word = reply.get("stop_type"), reply.get("stopping_word")
            receipt = GenerationReceipt(
                stage=stage,
                n_predict=cap,
                prompt_tokens=len(prompt),
                reported_prompt_tokens=_count(reply.get("tokens_evaluated")),
                reported_output_tokens=_count(reply.get("tokens_predicted")),
                stop_type=stop if isinstance(stop, str) else None,
                stopping_word=word if isinstance(word, str) else None,
                request_sha256=sha256(body),
                response_sha256=sha256(raw),
                response_bytes=len(raw),
                capture_complete=complete,
                execution=execution,
                latency_seconds=time.monotonic() - start,
            )
            _save(directory / f"{stage}.envelope", raw)
            _save(directory / f"{stage}.receipt.json", freeze_json(asdict(receipt)))
            receipts.append(receipt)
        count = receipt.reported_output_tokens
        if count is not None and count > cap:
            raise _Unavailable("budget")
        # The pinned server's response_fields filter retains the full slash-delimited key.
        if (
            _count(reply.get("generation_settings/n_predict")) != cap
            or receipt.reported_prompt_tokens != len(prompt)
            or count is None
            or len(_tokens(reply.get("tokens"))) != count
            or not isinstance(reply.get("content"), str)
            or receipt.stop_type not in ("word", "eos", "limit")
            or receipt.stopping_word is None
            or type(reply.get("truncated")) is not bool
        ):
            raise _Unavailable("bad_response")
        if reply["truncated"]:
            raise _Unavailable("context_limit")
        if receipt.stop_type == "limit" and count != cap:
            raise _Unavailable("bad_response")
        if (receipt.stop_type == "word") != bool(receipt.stopping_word):
            raise _Unavailable("bad_response")
        return reply

    def send(self, *, system: str, user: str, attempt_id: str) -> ReservedScoreResult:
        """Run one observation on the main thread with a fresh attempt ID."""
        attempt_id = _ATTEMPT_ID.validate_python(attempt_id, strict=True)
        rendered = render_qwen38_judge_prompt(system, user)
        identity = freeze_json(
            {
                "version": _VERSION,
                "policy": "unreserved" if self.profile.reasoning_tokens is None else "reserved",
                "profile": self.profile.model_dump(mode="json"),
                "score_schema_sha256": sha256(SCORE_SCHEMA_JSON),
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "rendered_sha256": sha256(rendered.encode()),
            }
        )
        fingerprint = sha256(identity)
        if not self.sidecars.is_dir() or self.sidecars.stat().st_mode & 0o077:
            raise ValueError("Sidecar directory must already be private")
        directory = self.sidecars / attempt_id
        directory.mkdir(mode=0o700)  # Exclusive claim, including across client instances.
        _save(directory / "identity.json", identity)

        receipts: list[GenerationReceipt] = []
        close: Close | None = None
        inserted = 0
        failure: Failure | None = None
        score = unavailable_score(b"", "transport")
        total = self.profile.total_tokens
        cap = self.profile.reasoning_tokens
        end = time.monotonic() + self.profile.timeout_seconds
        try:
            self._attest(end)
            prompt = self._tokenize(rendered, add_special=True, end=end)
            close_ids = self._tokenize(_CLOSE, add_special=False, end=end)
            if len(close_ids) != 1:
                raise _Unavailable("runtime_identity")
            if len(prompt) + total >= self.profile.context_tokens:
                raise _Unavailable("context_limit")

            first = self._complete("reasoning", prompt, cap or total, end, directory, receipts)
            sampled = _tokens(first["tokens"])
            close_id = close_ids[0]
            if first["stop_type"] == "word" and first["stopping_word"] == _CLOSE:
                if sampled[-1] != close_id or close_id in sampled[:-1]:
                    raise _Unavailable("bad_response")
                close = "natural"
            elif first["stop_type"] == "limit":
                if close_id in sampled:
                    raise _Unavailable("bad_response")
                if cap is None:
                    raise _Unavailable("truncated")
                close = "forced"
                inserted = 1
            else:
                raise _Unavailable("missing_close")

            remaining = total - len(sampled) - inserted
            if remaining <= 0:
                raise _Unavailable("budget")
            continued = prompt + sampled + (close_ids if inserted else [])
            final = self._complete("score", continued, remaining, end, directory, receipts)
            content = cast(str, final["content"]).encode()
            if final["stop_type"] == "limit":
                score = parse_score_response(content, truncated=True)
                failure = "truncated"
            elif final["stop_type"] == "eos" and final["stopping_word"] == "":
                score = parse_score_response(content)
                if score.state != "ready":
                    failure = "score_invalid"
            else:
                raise _Unavailable("bad_response")
        except _Unavailable as exc:
            failure = exc.reason
        except UnicodeError:
            failure = "bad_response"

        result = ReservedScoreResult(fingerprint, close, inserted, tuple(receipts), score, failure)
        _save(
            directory / "result.json",
            freeze_json(
                {
                    "fingerprint": fingerprint,
                    "close": close,
                    "inserted_close_tokens": inserted,
                    "output_tokens": result.output_tokens,
                    "charged_tokens": result.charged_tokens,
                    "generations": [r.stage for r in receipts],
                    "failure": failure,
                    "score": score.model_dump(mode="json"),
                }
            ),
        )
        return result
