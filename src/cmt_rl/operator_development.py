"""Bounded deterministic single-mode/HP development pilot, without sealed splits."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, ValidationError, model_validator

from cmt_rl.dataset_identity import reject_software_seed
from cmt_rl.p1_development import (
    GenerationError,
    _pool,
    _reject_config_constant,
    _unique_config_object,
)
from cmt_verifier.contracts import ContractError, OperatorTask, StrictRecord, VersionOne
from cmt_verifier.operator_contracts import OperatorProblem, OperatorReference, WeightedWord
from cmt_verifier.operator_oracle import OperatorOracleResult, check_operator_polynomial
from cmt_verifier.operators import operator_final, operator_public_prompt, operator_reference
from cmt_verifier.p1_contracts import exact


class OperatorDevelopmentConfig(StrictRecord):
    schema_version: VersionOne = 1
    generator_version: Literal["operator-python-mt19937-v1"] = "operator-python-mt19937-v1"
    seed: Annotated[int, Field(ge=0, lt=2**32)] = 0
    count: Annotated[int, Field(ge=1, le=5000)] = 48
    tasks: Annotated[tuple[OperatorTask, ...], Field(min_length=1, max_length=3)] = (
        "normal_order",
        "hp_plus",
        "hp_minus",
    )
    max_word_length: Annotated[int, Field(ge=0, le=4)] = 4
    max_input_terms: Annotated[int, Field(ge=0, le=2)] = 2
    coefficient_bound: Annotated[int, Field(ge=0, le=3)] = 3
    max_denominator: Annotated[int, Field(ge=1, le=4)] = 4

    @model_validator(mode="after")
    def domain(self) -> Self:
        reject_software_seed(self.seed)
        if len(set(self.tasks)) != len(self.tasks):
            raise ValueError("Development tasks must be unique")
        return self

    @classmethod
    def from_json(cls, payload: str) -> Self:
        json.loads(
            payload, object_pairs_hook=_unique_config_object, parse_constant=_reject_config_constant
        )
        return cls.model_validate_json(payload)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


class OperatorDevelopmentExample(StrictRecord):
    problem: OperatorProblem
    private_reference: OperatorReference
    oracle: OperatorOracleResult
    construction: Literal["bounded-direct-v1"] = "bounded-direct-v1"


def generate_operator_problem(
    config: OperatorDevelopmentConfig, index: int
) -> OperatorDevelopmentExample:
    try:
        config = OperatorDevelopmentConfig.model_validate(config)
    except ValidationError as exc:
        raise ContractError("Invalid trusted operator development config") from exc
    if type(index) is not int or not 0 <= index < 5000:
        raise ContractError("Operator development index must be an integer in [0,5000)")
    domain = config.model_dump(mode="json", exclude={"count"})
    key = json.dumps({"config": domain, "index": index}, sort_keys=True).encode()
    fingerprint = hashlib.sha256(key).hexdigest()
    rng = random.Random(int(fingerprint, 16))
    task = rng.choice(config.tasks)
    pool = _pool(config.coefficient_bound, config.max_denominator)
    words = (
        tuple(
            WeightedWord(
                coefficient=exact(rng.choice(pool)),
                word=tuple(
                    rng.choice(("a", "adag"))
                    for _ in range(rng.randrange(config.max_word_length + 1))
                ),
            )
            for _ in range(rng.randrange(config.max_input_terms + 1))
        )
        if task == "normal_order"
        else ()
    )
    problem = OperatorProblem(
        problem_id=f"op-dev-{config.seed}-{index}-{fingerprint[:32]}", task=task, input_terms=words
    )
    reference = operator_reference(problem)
    operator_final(reference.terms)
    oracle = check_operator_polynomial(problem, reference.terms)
    if not oracle.accepted:
        raise GenerationError(f"Independent ladder certificate failed: {problem.problem_id}")
    return OperatorDevelopmentExample(problem=problem, private_reference=reference, oracle=oracle)


def generate_operator_development(
    config: OperatorDevelopmentConfig,
) -> tuple[OperatorDevelopmentExample, ...]:
    try:
        config = OperatorDevelopmentConfig.model_validate(config)
    except ValidationError as exc:
        raise ContractError("Invalid trusted operator development config") from exc
    return tuple(generate_operator_problem(config, index) for index in range(config.count))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = OperatorDevelopmentConfig.load(args.config)
    examples = generate_operator_development(config)
    args.output.mkdir(parents=True, exist_ok=False)
    files = {
        "public.jsonl": "\n".join(
            json.dumps(
                {
                    "problem": row.problem.model_dump(mode="json"),
                    "prompt": operator_public_prompt(row.problem),
                },
                sort_keys=True,
            )
            for row in examples
        )
        + "\n",
        "private.jsonl": "\n".join(row.model_dump_json() for row in examples) + "\n",
    }
    for name, contents in files.items():
        (args.output / name).write_text(contents, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "purpose": "bounded operator/HP development only; no sealed splits",
        "config": config.model_dump(mode="json"),
        "count": len(examples),
        "tasks": dict(Counter(row.problem.task for row in examples)),
        "independent_oracle_passed": sum(row.oracle.accepted for row in examples),
        "proof": {
            "occupations": [4, 5, 6, 7, 8],
            "cutoffs": [13, 17],
            "degree_bound": 4,
            "coefficient_checks_per_answer": 30,
            "exact_action_checks_per_oracle": 180,
        },
        "sha256": {
            name: hashlib.sha256(contents.encode()).hexdigest() for name, contents in files.items()
        },
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
