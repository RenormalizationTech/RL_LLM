"""Typed selected public tasks; no private reference or oracle access."""

from pathlib import Path
from typing import Self

from pydantic import model_validator

from cmt_rl.dataset_build import DatasetError, render_public
from cmt_rl.dataset_pool import opaque_problem
from cmt_rl.dataset_protocol import Hash, Partition, PolicyExample, Problem, Role
from cmt_rl.dataset_sealed import _header, _public, _selection
from cmt_rl.dataset_sealed_protocol import Purpose
from cmt_verifier.format_contracts import (
    AnswerContract,
    MatrixAnswerContract,
    OperatorAnswerContract,
    SeriesAnswerContract,
)
from cmt_verifier.operator_contracts import validate_operator_problem
from cmt_verifier.p1_contracts import P1Problem, validate_problem
from cmt_verifier.sw_contracts import SWProblem, validate_sw_problem


def answer_contract_for(problem: Problem) -> AnswerContract:
    if isinstance(problem, P1Problem):
        validate_problem(problem)
        return SeriesAnswerContract()
    if isinstance(problem, SWProblem):
        validate_sw_problem(problem)
        return MatrixAnswerContract()
    validate_operator_problem(problem)
    return OperatorAnswerContract(
        task=problem.task, max_eta=0 if problem.task == "normal_order" else 1
    )


class PublicTask(PolicyExample):
    problem: Problem
    answer_contract: AnswerContract
    content_sha256: Hash
    purpose: Purpose
    partition: Partition
    development_role: Role | None = None

    @model_validator(mode="after")
    def coherent(self) -> Self:
        if (
            self.example_id != self.problem.problem_id
            or opaque_problem(self.problem).problem_id != self.example_id
            or self.prompt != render_public(self.problem)
            or self.answer_contract != answer_contract_for(self.problem)
        ):
            raise ValueError("Public task identity/derived answer-contract mismatch")
        if (self.partition == "ml_development") != (self.development_role is not None):
            raise ValueError("Public task requires an exact development role")
        return self

    def as_policy_example(self) -> PolicyExample:
        return PolicyExample(example_id=self.example_id, prompt=self.prompt)


def load_public_tasks(
    root: Path,
    *,
    expected_content_sha256: str,
    partition: Partition,
    role: Role | None = None,
    expected_purpose: Purpose = "sealed_ml",
) -> tuple[PublicTask, ...]:
    try:
        manifest = _header(root, expected_content_sha256, expected_purpose)
        name, assignments = _selection(manifest, partition, role)
        rows = _public(root, manifest, name, assignments)
        return tuple(
            PublicTask(
                example_id=row.example_id,
                prompt=row.prompt,
                problem=row.problem,
                answer_contract=answer_contract_for(row.problem),
                content_sha256=expected_content_sha256,
                purpose=manifest.purpose,
                partition=partition,
                development_role=role,
            )
            for row in rows
        )
    except (OSError, ValueError) as exc:
        raise DatasetError("Public task selection failed") from exc
