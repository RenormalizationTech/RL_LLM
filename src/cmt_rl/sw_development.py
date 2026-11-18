"""Deterministic real SW development pilot; no sealed datasets or splits."""

import argparse
import hashlib
import json
import random
from collections import Counter
from fractions import Fraction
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
from cmt_verifier.contracts import ContractError, Rational, StrictRecord, VersionOne
from cmt_verifier.p1_contracts import exact
from cmt_verifier.perturbation import ReferenceEncodingError
from cmt_verifier.schrieffer_wolff import matrix_series_final, sw_public_prompt, sw_reference
from cmt_verifier.sw_contracts import SWProblem, SWReference
from cmt_verifier.sw_oracle import SWOracleResult, check_sw_series

Dimension = Annotated[int, Field(ge=3, le=4)]


class SWDevelopmentConfig(StrictRecord):
    schema_version: VersionOne = 1
    generator_version: Literal["sw-python-mt19937-v1"] = "sw-python-mt19937-v1"
    seed: Annotated[int, Field(ge=0, lt=2**32)] = 0
    count: Annotated[int, Field(ge=1, le=5000)] = 24
    dimensions: Annotated[tuple[Dimension, ...], Field(min_length=1, max_length=2)] = (3, 4)
    max_attempts: Annotated[int, Field(ge=1, le=1000)] = 64
    h0_bound: Annotated[int, Field(ge=1, le=8)] = 8
    v_bound: Annotated[int, Field(ge=0, le=3)] = 3
    max_denominator: Annotated[int, Field(ge=1, le=4)] = 4
    minimum_gap: Rational = Rational(numerator=1, denominator=2)

    @model_validator(mode="after")
    def domain(self) -> Self:
        reject_software_seed(self.seed)
        if self.minimum_gap.as_fraction() < Fraction(1, 2):
            raise ValueError("SW minimum cross-gap must be at least 1/2")
        if len(set(self.dimensions)) != len(self.dimensions):
            raise ValueError("SW dimensions must be unique")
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


class SWDevelopmentExample(StrictRecord):
    problem: SWProblem
    private_reference: SWReference
    oracle: SWOracleResult
    attempts: int
    rejected_attempts: tuple[str, ...]


def generate_sw_problem(config: SWDevelopmentConfig, index: int) -> SWDevelopmentExample:
    try:
        config = SWDevelopmentConfig.model_validate(config)
    except ValidationError as exc:
        raise ContractError("Invalid trusted SW development configuration") from exc
    if type(index) is not int or not 0 <= index < 5000:
        raise ContractError("SW development index must be an integer in [0,5000)")
    domain = config.model_dump(mode="json", exclude={"count", "max_attempts"})
    key = json.dumps({"config": domain, "index": index}, sort_keys=True).encode()
    fingerprint = hashlib.sha256(key).hexdigest()
    rng = random.Random(int(fingerprint, 16))
    dimension = rng.choice(config.dimensions)
    h0_pool, v_pool = (
        _pool(config.h0_bound, config.max_denominator),
        _pool(config.v_bound, config.max_denominator),
    )
    rejected: list[str] = []
    for attempt in range(1, config.max_attempts + 1):
        diagonal = tuple(rng.choice(h0_pool) for _ in range(dimension))
        ordered = sorted(range(dimension), key=lambda i: diagonal[i])
        if diagonal[ordered[2]] - diagonal[ordered[1]] < config.minimum_gap.as_fraction():
            rejected.append("cross_gap")
            continue
        retained = rng.sample(ordered[:2], 2)
        v = [[exact(0) for _ in range(dimension)] for _ in range(dimension)]
        for i in range(dimension):
            for j in range(i, dimension):
                v[i][j] = v[j][i] = exact(rng.choice(v_pool))
        problem = SWProblem(
            problem_id=f"sw-dev-{config.seed}-{index}-{fingerprint[:32]}",
            dimension=dimension,
            basis=tuple(f"b{i}" for i in range(dimension)),
            h0_diagonal=tuple(exact(value) for value in diagonal),
            v=tuple(tuple(row) for row in v),
            retained=(retained[0], retained[1]),
            minimum_gap=config.minimum_gap,
        )
        reference = sw_reference(problem)
        try:
            matrix_series_final(reference.coefficients)
        except ReferenceEncodingError:
            rejected.append("reference_encoding")
            continue
        oracle = check_sw_series(problem, reference.coefficients)
        if not oracle.accepted:
            raise GenerationError(f"SW independent reference audit failed: {problem.problem_id}")
        return SWDevelopmentExample(
            problem=problem,
            private_reference=reference,
            oracle=oracle,
            attempts=attempt,
            rejected_attempts=tuple(rejected),
        )
    raise GenerationError(f"No valid SW instance {index} after {config.max_attempts} attempts")


def generate_sw_development(config: SWDevelopmentConfig) -> tuple[SWDevelopmentExample, ...]:
    try:
        config = SWDevelopmentConfig.model_validate(config)
    except ValidationError as exc:
        raise ContractError("Invalid trusted SW development configuration") from exc
    return tuple(generate_sw_problem(config, index) for index in range(config.count))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = SWDevelopmentConfig.load(args.config)
    examples = generate_sw_development(config)
    args.output.mkdir(parents=True, exist_ok=False)
    files = {
        "public.jsonl": "\n".join(
            json.dumps(
                {
                    "problem": row.problem.model_dump(mode="json"),
                    "prompt": sw_public_prompt(row.problem),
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
        "purpose": "SW development-only; no sealed splits",
        "config": config.model_dump(mode="json"),
        "count": len(examples),
        "dimensions": dict(Counter(row.problem.dimension for row in examples)),
        "attempts": sum(row.attempts for row in examples),
        "rejections": dict(Counter(reason for row in examples for reason in row.rejected_attempts)),
        "independent_oracle_passed": sum(row.oracle.accepted for row in examples),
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
