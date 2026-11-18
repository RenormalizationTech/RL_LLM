"""Trusted, immutable contracts for the bounded rational-series verifier.

T2 compares a supplied private reference. It does not derive physics answers.
Invalid trusted inputs raise ContractError at the verifier boundary.
"""

import hashlib
from fractions import Fraction
from math import gcd
from typing import Annotated, Final, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

GRAMMAR_VERSION: Final = "rational-v1"
VERIFIER_VERSION: Final = "rational-series-v1"
MAX_BITS = 256
Identity = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")]
VersionOne = Annotated[int, Field(ge=1, le=1)]
Status = Literal["correct", "incorrect", "invalid", "unknown", "timeout", "error"]
Reason = Literal[
    "verified",
    "coefficient_mismatch",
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
    "unknown",
]


class ContractError(ValueError):
    """An invalid trusted request/configuration; never a candidate-zero reward."""


class StrictRecord(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        validate_default=True,
        revalidate_instances="always",
    )


class Rational(StrictRecord):
    """Canonical exact integer pair, including zero only as (0, 1)."""

    numerator: int
    denominator: Annotated[int, Field(gt=0)] = 1

    @model_validator(mode="after")
    def canonical(self) -> Self:
        if self.numerator.bit_length() > MAX_BITS or self.denominator.bit_length() > MAX_BITS:
            raise ValueError("Rational exceeds the 256-bit bound")
        if gcd(self.numerator, self.denominator) != 1:
            raise ValueError("Rational pair must be reduced with a positive denominator")
        return self

    def as_fraction(self) -> Fraction:
        return Fraction(self.numerator, self.denominator)


Series = tuple[Rational, Rational, Rational]
Matrix2 = tuple[tuple[Rational, Rational], tuple[Rational, Rational]]
MatrixSeries = tuple[Matrix2, Matrix2, Matrix2]
OperatorTask = Literal["normal_order", "hp_plus", "hp_minus"]
AnswerKind = Literal["series", "matrix_series", "operator_polynomial"]
VerifierVersion = Literal["rational-series-v1", "rational-matrix-series-v1", "rational-operator-v1"]
OPERATOR_KEYS = tuple((eta, p, q) for eta in range(2) for p in range(5) for q in range(5 - p))


class OperatorTerm(StrictRecord):
    eta_power: Annotated[int, Field(ge=0, le=1)]
    p: Annotated[int, Field(ge=0, le=4)]
    q: Annotated[int, Field(ge=0, le=4)]
    coefficient: Rational

    @model_validator(mode="after")
    def bounded_degree(self) -> Self:
        if self.p + self.q > 4:
            raise ValueError("Operator monomial total degree exceeds four")
        return self

    @property
    def key(self) -> tuple[int, int, int]:
        return self.eta_power, self.p, self.q


OperatorPolynomial = Annotated[tuple[OperatorTerm, ...], Field(max_length=6)]
Coefficients = Series | MatrixSeries | OperatorPolynomial


class _OperatorTerms(StrictRecord):
    terms: OperatorPolynomial


def canonical_operator_terms(value: object, *, max_eta: int = 1) -> OperatorPolynomial:
    """Validate bounds/duplicates before zero removal and canonical sorting."""
    if type(max_eta) is not int or max_eta not in (0, 1):
        raise ContractError("Operator eta limit must be zero or one")
    try:
        terms = _OperatorTerms.model_validate({"terms": value}).terms
        seen: set[tuple[int, int, int]] = set()
        for term in terms:
            if term.key in seen or term.eta_power > max_eta:
                raise ValueError("Duplicate or unsupported eta monomial")
            seen.add(term.key)
        return tuple(
            sorted((term for term in terms if term.coefficient.numerator), key=lambda t: t.key)
        )
    except (ValidationError, ValueError) as exc:
        raise ContractError("Invalid trusted bounded operator polynomial") from exc


class SeriesRequest(StrictRecord):
    """A private grading request, not a policy prompt or a P1 physics instance."""

    schema_version: VersionOne = 1
    request_id: Identity
    problem_id: Identity
    group_id: Identity
    sample_id: Identity
    grammar_version: Literal["rational-v1"] = GRAMMAR_VERSION
    expansion_variable: Literal["lambda"] = "lambda"
    order: Annotated[int, Field(ge=2, le=2)] = 2
    reference: Series

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()


class MatrixSeriesRequest(StrictRecord):
    """Private grading contract for exactly three fixed-basis 2x2 matrices."""

    schema_version: VersionOne = 1
    kind: Literal["matrix_series"] = "matrix_series"
    request_id: Identity
    problem_id: Identity
    group_id: Identity
    sample_id: Identity
    grammar_version: Literal["rational-v1"] = GRAMMAR_VERSION
    expansion_variable: Literal["lambda"] = "lambda"
    order: Annotated[int, Field(ge=2, le=2)] = 2
    reference: MatrixSeries

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()


class OperatorRequest(StrictRecord):
    schema_version: VersionOne = 1
    kind: Literal["operator_polynomial"] = "operator_polynomial"
    request_id: Identity
    problem_id: Identity
    group_id: Identity
    sample_id: Identity
    grammar_version: Literal["rational-v1"] = GRAMMAR_VERSION
    task: OperatorTask
    reference: OperatorPolynomial

    @model_validator(mode="after")
    def canonical_reference(self) -> Self:
        if self.reference != canonical_operator_terms(
            self.reference, max_eta=0 if self.task == "normal_order" else 1
        ):
            raise ValueError("Operator reference must be canonical and omit zero terms")
        return self

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


GradingRequest = SeriesRequest | MatrixSeriesRequest | OperatorRequest


def answer_kind(request: GradingRequest) -> AnswerKind:
    if isinstance(request, OperatorRequest):
        return "operator_polynomial"
    return "matrix_series" if isinstance(request, MatrixSeriesRequest) else "series"


def verifier_version(kind: AnswerKind) -> VerifierVersion:
    if kind == "operator_polynomial":
        return "rational-operator-v1"
    return "rational-matrix-series-v1" if kind == "matrix_series" else VERIFIER_VERSION


def flatten_coefficients(values: Coefficients) -> tuple[Rational, ...]:
    if not values or isinstance(values[0], OperatorTerm):
        lookup = {term.key: term.coefficient for term in values if isinstance(term, OperatorTerm)}
        return tuple(lookup.get(key, Rational(numerator=0)) for key in OPERATOR_KEYS)
    if isinstance(values[0], Rational):
        return tuple(value for value in values if isinstance(value, Rational))
    return tuple(cell for matrix in cast(MatrixSeries, values) for row in matrix for cell in row)


class CompletionInput(StrictRecord):
    """Raw UTF-8 candidate bytes plus a trusted generation termination flag."""

    raw: bytes
    truncated: bool = False


class WorkerLimits(StrictRecord):
    """Operational Linux process limits; grammar limits are fixed by version."""

    wall_seconds: Annotated[float, Field(gt=0, le=60, allow_inf_nan=False)] = 3.0
    cpu_seconds: Annotated[int, Field(ge=1, le=30)] = 2
    memory_bytes: Annotated[int, Field(ge=128 * 1024**2, le=2 * 1024**3)] = 512 * 1024**2


class VerificationResult(StrictRecord):
    schema_version: VersionOne = 1
    request_id: Identity
    problem_id: Identity
    group_id: Identity
    sample_id: Identity
    request_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    verifier_version: VerifierVersion = VERIFIER_VERSION
    kind: AnswerKind = "series"
    status: Status
    reason: Reason
    coefficient_checks: tuple[bool, ...] | None = None
    coefficients: Coefficients | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        expected_version = verifier_version(self.kind)
        if self.verifier_version != expected_version:
            raise ValueError("Kind/verifier version mismatch")
        if self.status in ("correct", "incorrect"):
            if self.coefficient_checks is None or self.coefficients is None:
                raise ValueError("Resolved grades require coefficients and all checks")
            count = {"series": 3, "matrix_series": 12, "operator_polynomial": 30}[self.kind]
            if self.kind == "operator_polynomial":
                if self.coefficients != canonical_operator_terms(self.coefficients):
                    raise ValueError("Operator result must be canonical")
            if (
                len(self.coefficient_checks) != count
                or len(flatten_coefficients(self.coefficients)) != count
            ):
                raise ValueError("Coefficient/check shape does not match answer kind")
            expected = "correct" if all(self.coefficient_checks) else "incorrect"
            reason = "verified" if expected == "correct" else "coefficient_mismatch"
            if self.status != expected or self.reason != reason:
                raise ValueError("Grade/check mismatch")
        else:
            if self.coefficient_checks is not None or self.coefficients is not None:
                raise ValueError("Unresolved/invalid results cannot carry correctness checks")
            reasons = {
                "invalid": {
                    "raw_limit",
                    "encoding",
                    "final_tags",
                    "json",
                    "scalar_syntax",
                    "bounds",
                    "division_by_zero",
                    "undefined_power",
                    "truncated",
                },
                "unknown": {"unknown"},
                "timeout": {"timeout"},
                "error": {"worker_died", "bad_ipc", "worker_error"},
            }
            if self.reason not in reasons[self.status]:
                raise ValueError("Status/reason mismatch")
        return self


def validate_request(value: object) -> SeriesRequest:
    """Validate even previously constructed instances at the trusted boundary."""
    try:
        return SeriesRequest.model_validate(value)
    except ValidationError as exc:
        raise ContractError("Invalid trusted series request") from exc


def validate_matrix_request(value: object) -> MatrixSeriesRequest:
    try:
        return MatrixSeriesRequest.model_validate(value)
    except ValidationError as exc:
        raise ContractError("Invalid trusted matrix-series request") from exc


def validate_operator_request(value: object) -> OperatorRequest:
    try:
        return OperatorRequest.model_validate(value)
    except ValidationError as exc:
        raise ContractError("Invalid trusted operator request") from exc


def make_result(
    request: GradingRequest,
    status: Status,
    reason: Reason,
    *,
    coefficients: Coefficients | None = None,
    checks: tuple[bool, ...] | None = None,
) -> VerificationResult:
    return VerificationResult(
        request_id=request.request_id,
        problem_id=request.problem_id,
        group_id=request.group_id,
        sample_id=request.sample_id,
        request_digest=request.digest(),
        kind=answer_kind(request),
        verifier_version=verifier_version(answer_kind(request)),
        status=status,
        reason=reason,
        coefficients=coefficients,
        coefficient_checks=checks,
    )
