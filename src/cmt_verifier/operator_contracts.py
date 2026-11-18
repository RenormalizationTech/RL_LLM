"""Bounded single-mode word/HP problems and private reference binding."""

import hashlib
from typing import Annotated, Literal, Self

from pydantic import Field, ValidationError, model_validator

from cmt_verifier.contracts import (
    ContractError,
    Identity,
    OperatorPolynomial,
    OperatorTask,
    Rational,
    StrictRecord,
    VersionOne,
    canonical_operator_terms,
)

Token = Literal["a", "adag"]
Word = Annotated[tuple[Token, ...], Field(max_length=4)]


class WeightedWord(StrictRecord):
    coefficient: Rational
    word: Word


class OperatorProblem(StrictRecord):
    schema_version: VersionOne = 1
    family: Literal["single-mode-degree4-hp1-v1"] = "single-mode-degree4-hp1-v1"
    problem_id: Identity
    task: OperatorTask
    input_terms: Annotated[tuple[WeightedWord, ...], Field(max_length=2)] = ()
    commutator: Literal["[a,adag]=1"] = "[a,adag]=1"
    eta: Literal["1/S"] = "1/S"

    @model_validator(mode="after")
    def task_domain(self) -> Self:
        if self.task != "normal_order" and self.input_terms:
            raise ValueError("HP tasks have fixed ordered definitions and no input words")
        return self

    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class OperatorReference(StrictRecord):
    problem_digest: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    method: Literal["bounded-rewrite-hp1-v1"] = "bounded-rewrite-hp1-v1"
    terms: OperatorPolynomial

    @model_validator(mode="after")
    def canonical(self) -> Self:
        if self.terms != canonical_operator_terms(self.terms):
            raise ValueError("Private operator reference must be canonical")
        return self


def validate_operator_problem(value: object) -> OperatorProblem:
    try:
        return OperatorProblem.model_validate(value)
    except ValidationError as exc:
        raise ContractError("Invalid trusted bounded single-mode problem") from exc
