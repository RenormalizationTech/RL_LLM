"""Exact numeric-lexeme score validation; no floats before anchor recognition."""

import json
from decimal import Decimal, InvalidOperation
from typing import Annotated, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from cmt_rl.judge_contracts import Hash, JudgeContractError, JudgeRecord, sha256
from cmt_verifier.contracts import VersionOne

SCORE_BYTES = 4096
CAPTURE_BYTES = 65536
ANCHORS = (Decimal("0"), Decimal(".25"), Decimal(".5"), Decimal(".75"), Decimal("1"))
ScoreReason = Literal[
    "validated",
    "oversize",
    "encoding",
    "json",
    "schema",
    "not_anchor",
    "refused",
    "truncated",
    "transport",
    "model_identity",
    "finish_state",
]
Rejection = Literal["transport", "model_identity", "finish_state"]


class ScoreUnavailable(RuntimeError):
    pass


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate score key")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise ValueError("Nonfinite score constant")


def _decision(
    body: bytes,
    *,
    refused: bool,
    truncated: bool,
    capture_complete: bool,
    rejection: Rejection | None,
) -> tuple[ScoreReason, int | None]:
    if rejection is not None:
        return rejection, None
    if refused:
        return "refused", None
    if truncated:
        return "truncated", None
    if len(body) > SCORE_BYTES:
        return "oversize", None
    if not capture_complete:
        return "truncated", None
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        return "encoding", None
    try:
        value = json.loads(
            text,
            parse_int=Decimal,
            parse_float=Decimal,
            parse_constant=_constant,
            object_pairs_hook=_unique,
        )
    except (ValueError, InvalidOperation, RecursionError):
        return "json", None
    if type(value) is not dict or set(value) != {"score"} or type(value["score"]) is not Decimal:
        return "schema", None
    score = value["score"]
    if not score.is_finite():
        return "not_anchor", None
    # Exact constructor and equality only: never quantize or use rounded arithmetic.
    index = next((i for i, anchor in enumerate(ANCHORS) if score == anchor), None)
    return ("not_anchor", None) if index is None else ("validated", index)


class ScoreValidation(JudgeRecord):
    """Raw captured bytes are authoritative; every consumption rechecks recognition."""

    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")
    schema_version: VersionOne = 1
    score_schema_version: Literal["judge-score-v1"] = "judge-score-v1"
    state: Literal["ready", "unavailable"]
    reason: ScoreReason
    score_ticks: Annotated[int, Field(ge=0, le=4)] | None = None
    raw_body: Annotated[bytes, Field(max_length=CAPTURE_BYTES)]
    raw_sha256: Hash
    raw_bytes: Annotated[int, Field(ge=0, le=CAPTURE_BYTES)]
    capture_complete: bool = True
    reported_total_bytes: Annotated[int, Field(ge=0)] | None = None
    refused: bool = False
    truncated: bool = False
    rejection: Rejection | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if sha256(self.raw_body) != self.raw_sha256 or len(self.raw_body) != self.raw_bytes:
            raise ValueError("Score proof raw bytes/hash/length mismatch")
        if self.reported_total_bytes is not None:
            if self.reported_total_bytes < self.raw_bytes or (
                self.capture_complete and self.reported_total_bytes != self.raw_bytes
            ):
                raise ValueError("Score capture length mismatch")
        reason, ticks = _decision(
            self.raw_body,
            refused=self.refused,
            truncated=self.truncated,
            capture_complete=self.capture_complete,
            rejection=self.rejection,
        )
        if (self.reason, self.score_ticks, self.state) != (
            reason,
            ticks,
            "ready" if ticks is not None else "unavailable",
        ):
            raise ValueError("Score proof does not match exact raw recognition")
        return self

    def trainer_float(self) -> float:
        checked = type(self).model_validate(self)
        if checked.state != "ready" or checked.score_ticks is None:
            raise ScoreUnavailable("No numerical reward for unavailable score")
        return checked.score_ticks / 4.0


def _result(
    body: bytes,
    *,
    refused: bool = False,
    truncated: bool = False,
    rejection: Rejection | None = None,
) -> ScoreValidation:
    captured = body[:CAPTURE_BYTES]
    complete = len(captured) == len(body)
    reason, ticks = _decision(
        captured,
        refused=refused,
        truncated=truncated,
        capture_complete=complete,
        rejection=rejection,
    )
    return ScoreValidation(
        state="ready" if ticks is not None else "unavailable",
        reason=reason,
        score_ticks=ticks,
        raw_body=captured,
        raw_sha256=sha256(captured),
        raw_bytes=len(captured),
        reported_total_bytes=len(body),
        capture_complete=complete,
        refused=refused,
        truncated=truncated,
        rejection=rejection,
    )


def unavailable_score(body: bytes, reason: Rejection) -> ScoreValidation:
    return _result(body, rejection=reason)


def parse_score_response(
    body: bytes, *, refused: bool = False, truncated: bool = False
) -> ScoreValidation:
    if type(body) is not bytes or type(refused) is not bool or type(truncated) is not bool:
        raise JudgeContractError("Score input must be bytes and strict transport flags")
    return _result(body, refused=refused, truncated=truncated)
