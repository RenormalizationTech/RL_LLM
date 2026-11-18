"""Reference-free answer specifications and compact format-validation receipts."""

import hashlib
import json
from typing import Annotated, Literal, Self

from pydantic import Field, ValidationError, model_validator

from cmt_verifier.contracts import (
    AnswerKind,
    CompletionInput,
    ContractError,
    Identity,
    OperatorTask,
    StrictRecord,
    VersionOne,
)
from cmt_verifier.rational import FINAL_BYTES, RAW_BYTES

Hash = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
FormatStatus = Literal["valid", "format_invalid", "unavailable"]
FormatReason = Literal[
    "format_valid",
    "raw_limit",
    "encoding",
    "final_tags",
    "json",
    "scalar_syntax",
    "bounds",
    "division_by_zero",
    "undefined_power",
    "truncated",
    "timeout",
    "worker_died",
    "bad_ipc",
    "worker_error",
]
INVALID_REASONS = frozenset(
    {
        "raw_limit",
        "encoding",
        "final_tags",
        "json",
        "scalar_syntax",
        "bounds",
        "division_by_zero",
        "undefined_power",
        "truncated",
    }
)


class _AnswerContract(StrictRecord):
    schema_version: VersionOne = 1
    contract_version: Literal["cmt-answer-contract-v1"] = "cmt-answer-contract-v1"
    grammar_version: Literal["rational-v1"] = "rational-v1"

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class SeriesAnswerContract(_AnswerContract):
    kind: Literal["series"] = "series"
    shape: tuple[Annotated[int, Field(ge=3, le=3)]] = (3,)


class MatrixAnswerContract(_AnswerContract):
    kind: Literal["matrix_series"] = "matrix_series"
    shape: tuple[
        Annotated[int, Field(ge=3, le=3)],
        Annotated[int, Field(ge=2, le=2)],
        Annotated[int, Field(ge=2, le=2)],
    ] = (3, 2, 2)


class OperatorAnswerContract(_AnswerContract):
    kind: Literal["operator_polynomial"] = "operator_polynomial"
    task: OperatorTask
    max_eta: Annotated[int, Field(ge=0, le=1)]
    max_degree: Annotated[int, Field(ge=4, le=4)] = 4
    max_terms: Annotated[int, Field(ge=6, le=6)] = 6

    @model_validator(mode="after")
    def eta_matches(self) -> Self:
        if self.max_eta != (0 if self.task == "normal_order" else 1):
            raise ValueError("Task/eta bounds mismatch")
        return self


AnswerContract = Annotated[
    SeriesAnswerContract | MatrixAnswerContract | OperatorAnswerContract,
    Field(discriminator="kind"),
]


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate protocol JSON key")
        result[key] = value
    return result


def _nonfinite(value: str) -> None:
    raise ValueError("Nonfinite protocol JSON constant")


class _JsonRecord(StrictRecord):
    @classmethod
    def from_json(cls, payload: bytes | str) -> Self:
        json.loads(payload, object_pairs_hook=_unique, parse_constant=_nonfinite)
        return cls.model_validate_json(payload)


class FormatRequest(_JsonRecord):
    schema_version: VersionOne = 1
    request_id: Identity
    problem_id: Identity
    group_id: Identity
    sample_id: Identity
    answer_contract: AnswerContract

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


def completion_digest(completion: CompletionInput) -> str:
    """Hash every admitted byte and its trusted truncation flag, without copying raw."""
    if len(completion.raw) > RAW_BYTES:
        raise ContractError("Oversized completions are not hash-admitted")
    value = hashlib.sha256(b"cmt-format-completion-v1\0")
    value.update(b"\x01" if completion.truncated else b"\x00")
    value.update(len(completion.raw).to_bytes(8, "big"))
    value.update(completion.raw)
    return value.hexdigest()


class FormatReceipt(_JsonRecord):
    """IPC carries no candidate text, coefficient values, checks or correctness score."""

    schema_version: VersionOne = 1
    validator_version: Literal["cmt-format-v1"] = "cmt-format-v1"
    contract_version: Literal["cmt-answer-contract-v1"] = "cmt-answer-contract-v1"
    grammar_version: Literal["rational-v1"] = "rational-v1"
    request_id: Identity
    problem_id: Identity
    group_id: Identity
    sample_id: Identity
    request_digest: Hash
    answer_contract_digest: Hash
    completion_digest: Hash | None
    completion_bytes: Annotated[int, Field(ge=0, le=2**63 - 1)]
    truncated: bool
    kind: AnswerKind
    status: FormatStatus
    reason: FormatReason
    final_json_start: Annotated[int, Field(ge=0, le=RAW_BYTES)] | None = None
    final_json_end: Annotated[int, Field(ge=0, le=RAW_BYTES)] | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if self.completion_bytes > RAW_BYTES:
            if (
                self.status != "format_invalid"
                or self.reason != "raw_limit"
                or self.completion_digest is not None
            ):
                raise ValueError("Oversized input must be cheaply rejected without raw digest")
        else:
            if self.completion_digest is None:
                raise ValueError("Every admitted completion must be bound")
            if self.reason == "raw_limit":
                raise ValueError("Admitted completion cannot claim raw-limit rejection")
            if self.status == "format_invalid" and (self.reason == "truncated") != self.truncated:
                raise ValueError("Truncation rejection must match its trusted flag")
        if self.status == "valid":
            if (
                self.reason != "format_valid"
                or self.truncated
                or self.final_json_start is None
                or self.final_json_end is None
                or not 0 <= self.final_json_start < self.final_json_end <= self.completion_bytes
                or self.final_json_end - self.final_json_start > FINAL_BYTES
            ):
                raise ValueError("Invalid valid-format span/status")
        else:
            if self.final_json_start is not None or self.final_json_end is not None:
                raise ValueError("Invalid/unavailable receipt cannot carry a final span")
            reasons = (
                INVALID_REASONS
                if self.status == "format_invalid"
                else {"timeout", "worker_died", "bad_ipc", "worker_error"}
            )
            if self.reason not in reasons:
                raise ValueError("Format status/reason mismatch")
        return self


class FormatValidation(StrictRecord):
    receipt: FormatReceipt
    final_json: bytes | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if (self.receipt.status == "valid") != (self.final_json is not None):
            raise ValueError("Only valid format can expose original final bytes")
        if self.final_json is not None:
            assert (
                self.receipt.final_json_start is not None
                and self.receipt.final_json_end is not None
            )
            if len(self.final_json) != self.receipt.final_json_end - self.receipt.final_json_start:
                raise ValueError("Final byte length disagrees with receipt")
        return self

    @property
    def status(self) -> FormatStatus:
        return self.receipt.status

    @property
    def reason(self) -> FormatReason:
        return self.receipt.reason


def validate_format_request(value: object) -> FormatRequest:
    try:
        return FormatRequest.model_validate(value)
    except ValidationError as exc:
        raise ContractError("Invalid trusted reference-free format request") from exc


def make_receipt(
    request: FormatRequest,
    completion: CompletionInput,
    digest: str | None,
    status: FormatStatus,
    reason: FormatReason,
    *,
    span: tuple[int, int] | None = None,
) -> FormatReceipt:
    return FormatReceipt(
        request_id=request.request_id,
        problem_id=request.problem_id,
        group_id=request.group_id,
        sample_id=request.sample_id,
        request_digest=request.digest(),
        answer_contract_digest=request.answer_contract.digest(),
        completion_digest=digest,
        completion_bytes=len(completion.raw),
        truncated=completion.truncated,
        kind=request.answer_contract.kind,
        status=status,
        reason=reason,
        final_json_start=None if span is None else span[0],
        final_json_end=None if span is None else span[1],
    )
