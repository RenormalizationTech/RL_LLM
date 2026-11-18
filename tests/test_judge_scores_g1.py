"""Exact numeric attacks and immutable raw response proofs, no inference."""

import json
from decimal import localcontext
from pathlib import Path

import pytest
from pydantic import ValidationError

from cmt_rl.judge_scores import ScoreUnavailable, ScoreValidation, parse_score_response

REQUIREMENTS = json.loads(Path("results/reviews/judge_score_parsing_requirements.json").read_text())


@pytest.mark.parametrize(
    "body",
    REQUIREMENTS["reject_examples"]
    + [
        '{"sc\\u006fre":0,"score":1}',
        '{"score":1,"extra":0}',
        '{"score":Infinity}',
        '{"score":-Infinity}',
        '{"score":null}',
        '{"score":0.2}',
        '{"score":-1}',
        '{"score":2}',
        '```json\n{"score":1}\n```',
        '{"score":1} trailing',
        "[1]",
    ],
)
def test_reject_every_non_anchor_lexeme(body: str) -> None:
    with localcontext() as context:
        context.prec = 2
        result = parse_score_response(body.encode())
    assert result.state == "unavailable" and result.score_ticks is None
    with pytest.raises(ScoreUnavailable):
        result.trainer_float()


@pytest.mark.parametrize(
    ("body", "ticks"),
    [
        ('{"score":0}', 0),
        ('{"score":0.25}', 1),
        ('{"score":5e-1}', 2),
        ('{"score":0.7500}', 3),
        ('{"score":1.0}', 4),
        ('{"score":-0}', 0),
    ],
)
def test_exact_anchors_before_trainer_float(body: str, ticks: int) -> None:
    result = parse_score_response(body.encode())
    assert result.state == "ready" and result.score_ticks == ticks
    assert result.trainer_float() == ticks / 4
    assert ScoreValidation.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("flags", [{"refused": True}, {"truncated": True}])
def test_valid_json_cannot_override_transport_failure(flags: dict[str, bool]) -> None:
    result = parse_score_response(b'{"score":1}', **flags)
    assert result.state == "unavailable" and result.score_ticks is None


def test_bounded_and_invalid_encoding_retention() -> None:
    assert parse_score_response(b"\xff").reason == "encoding"
    large = parse_score_response(b"x" * 100000)
    assert large.reason == "oversize" and large.state == "unavailable"
    assert len(large.raw_body) == 65536 and large.capture_complete is False
    assert large.reported_total_bytes == 100000
    assert parse_score_response(b"x" * 4097).reason == "oversize"


@pytest.mark.parametrize(
    "update",
    [
        {"score_ticks": 4},
        {"raw_body": b'{"score":1}'},
        {"raw_sha256": "0" * 64},
        {"raw_bytes": 1},
        {"reason": "schema"},
        {"score_ticks": True},
        {"schema_version": True},
    ],
)
def test_tampered_score_proof_rejected_on_consumption(update: dict[str, object]) -> None:
    proof = parse_score_response(b'{"score":0}')
    tampered = proof.model_copy(update=update)
    with pytest.raises(ValidationError):
        tampered.trainer_float()
