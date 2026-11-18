"""Deterministic development-only P1 generation, not sealed datasets or splits.

Example: python -m cmt_rl.p1_development --config configs/p1_development.json
         --output artifacts/t3/pilot
"""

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
from cmt_verifier.contracts import ContractError, Rational, StrictRecord, VersionOne
from cmt_verifier.p1_contracts import P1Problem, P1Reference, RationalComplex, exact
from cmt_verifier.p1_oracle import P1OracleResult, check_energy_series
from cmt_verifier.perturbation import (
    ReferenceEncodingError,
    energy_reference,
    public_prompt,
    series_final,
)

Dimension = Annotated[int, Field(ge=2, le=4)]


def _unique_config_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate development configuration key: {key}")
        result[key] = value
    return result


def _reject_config_constant(value: str) -> None:
    raise ValueError(f"Nonfinite JSON constant is not permitted: {value}")


class DevelopmentConfig(StrictRecord):
    schema_version: VersionOne = 1
    generator_version: Literal["p1-python-mt19937-v1"] = "p1-python-mt19937-v1"
    seed: Annotated[int, Field(ge=0, lt=2**32)] = 0
    count: Annotated[int, Field(ge=1, le=5000)] = 32
    dimensions: Annotated[tuple[Dimension, ...], Field(min_length=1, max_length=3)] = (2, 3, 4)
    max_attempts: Annotated[int, Field(ge=1, le=1000)] = 64
    h0_bound: Annotated[int, Field(ge=1, le=8)] = 8
    v_component_bound: Annotated[int, Field(ge=0, le=3)] = 3
    max_denominator: Annotated[int, Field(ge=1, le=4)] = 4
    minimum_gap: Rational = Rational(numerator=1, denominator=2)

    @classmethod
    def from_json(cls, payload: str) -> Self:
        """Reject ambiguous JSON before strict typed JSON validation.

        Validate the original JSON a second time so strict JSON arrays retain
        Pydantic's array-to-tuple semantics without enabling Python coercion.
        """
        json.loads(
            payload, object_pairs_hook=_unique_config_object, parse_constant=_reject_config_constant
        )
        return cls.model_validate_json(payload)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    @model_validator(mode="after")
    def domain(self) -> Self:
        reject_software_seed(self.seed)
        if self.minimum_gap.numerator <= 0:
            raise ValueError("Minimum target gap must be positive")
        if len(set(self.dimensions)) != len(self.dimensions):
            raise ValueError("Development dimensions must be unique")
        return self


class DevelopmentExample(StrictRecord):
    problem: P1Problem
    private_reference: P1Reference
    oracle: P1OracleResult
    attempts: int
    rejected_attempts: tuple[str, ...]


class GenerationError(RuntimeError):
    """Bounded development generation failed; never silently emit bad data."""


def _pool(bound: int, denominator: int) -> tuple[Fraction, ...]:
    return tuple(
        sorted(
            {
                Fraction(n, d)
                for d in range(1, denominator + 1)
                for n in range(-bound * d, bound * d + 1)
            }
        )
    )


def generate_problem(config: DevelopmentConfig, index: int) -> DevelopmentExample:
    try:
        config = DevelopmentConfig.model_validate(config)
    except ValidationError as exc:
        raise ContractError("Invalid trusted development configuration") from exc
    if type(index) is not int or not 0 <= index < 5000:
        raise ContractError("Development instance index must be an integer in [0,5000)")
    if config.minimum_gap.numerator <= 0:
        raise ContractError("Development minimum gap must be positive")
    # Count and scheduling are deliberately absent from the per-instance RNG key.
    domain = config.model_dump(mode="json", exclude={"count", "max_attempts"})
    key = json.dumps({"config": domain, "index": index}, sort_keys=True).encode()
    fingerprint = hashlib.sha256(key).hexdigest()
    rng = random.Random(int(fingerprint, 16))
    dimension = rng.choice(config.dimensions)
    h0_pool = _pool(config.h0_bound, config.max_denominator)
    v_pool = _pool(config.v_component_bound, config.max_denominator)
    rejected: list[str] = []
    for attempt in range(1, config.max_attempts + 1):
        diagonal = tuple(rng.choice(h0_pool) for _ in range(dimension))
        target = rng.randrange(dimension)
        if any(
            abs(diagonal[target] - energy) < config.minimum_gap.as_fraction()
            for m, energy in enumerate(diagonal)
            if m != target
        ):
            rejected.append("target_gap")
            continue
        matrix = [
            [RationalComplex(real=exact(0)) for _ in range(dimension)] for _ in range(dimension)
        ]
        for i in range(dimension):
            for j in range(i, dimension):
                value = RationalComplex(
                    real=exact(rng.choice(v_pool)), imag=exact(0 if i == j else rng.choice(v_pool))
                )
                matrix[i][j] = value
                matrix[j][i] = value.conjugate()
        problem = P1Problem(
            problem_id=f"p1-dev-{config.seed}-{index}-{fingerprint[:32]}",
            dimension=dimension,
            basis=tuple(f"b{i}" for i in range(dimension)),
            h0_diagonal=tuple(exact(value) for value in diagonal),
            v=tuple(tuple(row) for row in matrix),
            target=target,
            minimum_gap=config.minimum_gap,
        )
        reference = energy_reference(problem)
        try:
            series_final(reference.coefficients)
        except ReferenceEncodingError:
            rejected.append("reference_encoding")
            continue
        oracle = check_energy_series(problem, reference.coefficients)
        if not oracle.accepted:
            raise GenerationError(f"Independent reference audit failed for {problem.problem_id}")
        return DevelopmentExample(
            problem=problem,
            private_reference=reference,
            oracle=oracle,
            attempts=attempt,
            rejected_attempts=tuple(rejected),
        )
    raise GenerationError(
        f"No valid development instance {index} after {config.max_attempts} attempts"
    )


def generate_development(config: DevelopmentConfig) -> tuple[DevelopmentExample, ...]:
    try:
        config = DevelopmentConfig.model_validate(config)
    except ValidationError as exc:
        raise ContractError("Invalid trusted development configuration") from exc
    return tuple(generate_problem(config, index) for index in range(config.count))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = DevelopmentConfig.load(args.config)
    examples = generate_development(config)
    # Refuse to overwrite any earlier pilot. All rows pass the oracle first.
    args.output.mkdir(parents=True, exist_ok=False)
    public_rows = [
        json.dumps(
            {"problem": row.problem.model_dump(mode="json"), "prompt": public_prompt(row.problem)},
            sort_keys=True,
        )
        for row in examples
    ]
    private_rows = [row.model_dump_json() for row in examples]
    files = {
        "public.jsonl": "\n".join(public_rows) + "\n",
        "private.jsonl": "\n".join(private_rows) + "\n",
    }
    for name, contents in files.items():
        (args.output / name).write_text(contents, encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "purpose": "development-only; no sealed splits",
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
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
