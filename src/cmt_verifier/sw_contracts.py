"""Trusted real-rational, two-state low-energy SW problem contracts."""

import hashlib
from fractions import Fraction
from typing import Annotated, Literal, Self

from pydantic import Field, TypeAdapter, ValidationError, model_validator

from cmt_verifier.contracts import (
    ContractError,
    Identity,
    Matrix2,
    MatrixSeries,
    Rational,
    StrictRecord,
    VersionOne,
)

Index = Annotated[int, Field(ge=0, le=3)]


class SWProblem(StrictRecord):
    schema_version: VersionOne = 1
    family: Literal["sw-real-order2-v1"] = "sw-real-order2-v1"
    problem_id: Identity
    dimension: Annotated[int, Field(ge=3, le=4)]
    basis: Annotated[tuple[Identity, ...], Field(min_length=3, max_length=4)]
    h0_diagonal: Annotated[tuple[Rational, ...], Field(min_length=3, max_length=4)]
    v: Annotated[tuple[tuple[Rational, ...], ...], Field(min_length=3, max_length=4)]
    retained: tuple[Index, Index]
    minimum_gap: Rational = Rational(numerator=1, denominator=2)
    energy_unit: Identity = "E_unit"
    expansion_variable: Literal["lambda"] = "lambda"
    order: Annotated[int, Field(ge=2, le=2)] = 2
    convention: Literal["exp(S)Hexp(-S);offblock-skew-gauge"] = "exp(S)Hexp(-S);offblock-skew-gauge"

    @model_validator(mode="after")
    def domain(self) -> Self:
        d = self.dimension
        if len(self.basis) != d or len(set(self.basis)) != d:
            raise ValueError("SW basis must contain d unique ordered labels")
        if len(self.h0_diagonal) != d or len(self.v) != d or any(len(row) != d for row in self.v):
            raise ValueError("SW matrix dimensions must agree")
        if len(set(self.retained)) != 2 or any(index >= d for index in self.retained):
            raise ValueError("Exactly two distinct in-range ordered P indices are required")
        gap = self.minimum_gap.as_fraction()
        if gap < Fraction(1, 2):
            raise ValueError("SW cross-block minimum gap must be at least 1/2")
        if any(
            self.h0_diagonal[q].as_fraction() - self.h0_diagonal[p].as_fraction() < gap
            for p in self.retained
            for q in self.eliminated
        ):
            raise ValueError("P must be the isolated lower cluster with the declared cross-gap")
        if any(self.v[i][j] != self.v[j][i] for i in range(d) for j in range(d)):
            raise ValueError("SW V must be exactly real symmetric")
        return self

    @property
    def eliminated(self) -> tuple[int, ...]:
        return tuple(index for index in range(self.dimension) if index not in self.retained)

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class SWReference(StrictRecord):
    problem_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    method: Literal["symmetric-denominators-v1"] = "symmetric-denominators-v1"
    coefficients: MatrixSeries


_MATRICES = TypeAdapter[MatrixSeries](tuple[Matrix2, Matrix2, Matrix2])


def validate_sw_problem(value: object) -> SWProblem:
    try:
        return SWProblem.model_validate(value)
    except ValidationError as exc:
        raise ContractError("Invalid trusted SW problem") from exc


def validate_matrix_series(value: object) -> MatrixSeries:
    try:
        return _MATRICES.validate_python(value, strict=True)
    except ValidationError as exc:
        raise ContractError("Invalid trusted 2x2 matrix series") from exc
