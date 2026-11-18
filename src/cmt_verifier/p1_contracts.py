"""Trusted P1 inputs and private reference binding; no candidate parsing."""

import hashlib
from fractions import Fraction
from typing import Annotated, Literal, Self

from pydantic import Field, TypeAdapter, ValidationError, model_validator

from cmt_verifier.contracts import (
    ContractError,
    Identity,
    Rational,
    Series,
    StrictRecord,
    VersionOne,
)


def exact(value: Fraction | int) -> Rational:
    if type(value) not in (int, Fraction):
        raise ContractError("Exact values require an integer or Fraction, without coercion")
    fraction = Fraction(value)
    return Rational(numerator=fraction.numerator, denominator=fraction.denominator)


class RationalComplex(StrictRecord):
    real: Rational
    imag: Rational = Rational(numerator=0)

    def conjugate(self) -> "RationalComplex":
        return RationalComplex(real=self.real, imag=exact(-self.imag.as_fraction()))


class P1Problem(StrictRecord):
    """Diagonal H0, Hermitian V, and a specified isolated target in a fixed basis.

    Values are exact trusted rationals; generation domains are configured by the
    development generator rather than imposed on all valid physics instances.
    """

    schema_version: VersionOne = 1
    family: Literal["p1-energy-order2-v1"] = "p1-energy-order2-v1"
    problem_id: Identity
    dimension: Annotated[int, Field(ge=2, le=4)]
    basis: Annotated[tuple[Identity, ...], Field(min_length=2, max_length=4)]
    h0_diagonal: Annotated[tuple[Rational, ...], Field(min_length=2, max_length=4)]
    v: Annotated[tuple[tuple[RationalComplex, ...], ...], Field(min_length=2, max_length=4)]
    target: Annotated[int, Field(ge=0, le=3)]
    minimum_gap: Rational = Rational(numerator=1, denominator=2)
    energy_unit: Identity = "E_unit"
    expansion_variable: Literal["lambda"] = "lambda"
    order: Annotated[int, Field(ge=2, le=2)] = 2

    @model_validator(mode="after")
    def physics_shape(self) -> Self:
        d = self.dimension
        if len(self.basis) != d or len(set(self.basis)) != d:
            raise ValueError("Basis must contain d unique ordered labels")
        if len(self.h0_diagonal) != d or len(self.v) != d or any(len(row) != d for row in self.v):
            raise ValueError("Hamiltonian dimensions must agree")
        if self.target >= d:
            raise ValueError("Target is outside the ordered basis")
        gap = self.minimum_gap.as_fraction()
        if gap <= 0:
            raise ValueError("Minimum target gap must be positive")
        target_energy = self.h0_diagonal[self.target].as_fraction()
        if any(
            abs(target_energy - energy.as_fraction()) < gap
            for index, energy in enumerate(self.h0_diagonal)
            if index != self.target
        ):
            raise ValueError("Target is degenerate or below the declared minimum gap")
        for i in range(d):
            for j in range(d):
                if self.v[i][j] != self.v[j][i].conjugate():
                    raise ValueError("V must be exactly Hermitian")
        return self

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class P1Reference(StrictRecord):
    """Private coefficients, bound to the full problem including target and basis."""

    problem_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    method: Literal["nondegenerate-formula-v1"] = "nondegenerate-formula-v1"
    coefficients: Series


_SERIES = TypeAdapter[Series](tuple[Rational, Rational, Rational])


def validate_problem(value: object) -> P1Problem:
    try:
        return P1Problem.model_validate(value)
    except ValidationError as exc:
        raise ContractError("Invalid trusted P1 problem") from exc


def validate_series(value: object) -> Series:
    try:
        return _SERIES.validate_python(value, strict=True)
    except ValidationError as exc:
        raise ContractError("Invalid trusted coefficient series") from exc
