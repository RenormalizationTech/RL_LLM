import json
import os
import re
import uuid
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import cast

import pytest

from cmt_rl.dataset_keys import leakage_group_id
from cmt_rl.dataset_protocol import InspectionInventory, Problem
from cmt_verifier import CompletionInput, Rational, SeriesRequest
from cmt_verifier.contracts import (
    MatrixSeries,
    OperatorPolynomial,
    OperatorTask,
    OperatorTerm,
    Series,
    canonical_operator_terms,
)
from cmt_verifier.operator_contracts import OperatorProblem, WeightedWord
from cmt_verifier.p1_contracts import P1Problem, RationalComplex, exact
from cmt_verifier.sw_contracts import SWProblem, validate_matrix_series


@pytest.fixture
def series_request() -> SeriesRequest:
    return SeriesRequest(
        request_id="request-1",
        problem_id="problem-1",
        group_id="group-1",
        sample_id="sample-1",
        reference=(
            Rational(numerator=0),
            Rational(numerator=0),
            Rational(numerator=-1, denominator=2),
        ),
    )


@pytest.fixture
def good_completion() -> CompletionInput:
    return CompletionInput(raw=b'<final>{"kind":"series","coefficients":["0","0","-1/2"]}</final>')


@pytest.fixture(scope="session")
def p1_examples() -> dict[str, tuple[P1Problem, Series]]:
    fixtures = json.loads(
        (
            Path(__file__).resolve().parents[1] / "results/reviews/p1_reference_fixtures.json"
        ).read_text()
    )

    def complex_value(text: str) -> RationalComplex:
        match = re.fullmatch(r"(-?[0-9]+) ([+-]) I", text)
        if match:
            return RationalComplex(
                real=exact(Fraction(match[1])), imag=exact(1 if match[2] == "+" else -1)
            )
        return RationalComplex(real=exact(Fraction(text)))

    examples = {}
    for fixture in fixtures["fixtures"]:
        d = len(fixture["h0_diagonal"])
        problem = P1Problem(
            problem_id=fixture["id"],
            dimension=d,
            basis=tuple(f"b{i}" for i in range(d)),
            h0_diagonal=tuple(exact(Fraction(value)) for value in fixture["h0_diagonal"]),
            v=tuple(tuple(complex_value(value) for value in row) for row in fixture["v"]),
            target=fixture["target"],
        )
        coefficients = cast(
            Series, tuple(exact(Fraction(value)) for value in fixture["expected_coefficients"])
        )
        examples[problem.problem_id] = (problem, coefficients)
    return examples


@pytest.fixture(scope="session")
def sw_examples() -> dict[str, tuple[SWProblem, MatrixSeries]]:
    fixtures = json.loads(
        (
            Path(__file__).resolve().parents[1] / "results/reviews/sw_reference_fixtures.json"
        ).read_text()
    )
    examples = {}
    for fixture in fixtures["fixtures"]:
        d = len(fixture["h0_diagonal"])
        problem = SWProblem(
            problem_id=fixture["id"],
            dimension=d,
            basis=tuple(f"b{i}" for i in range(d)),
            h0_diagonal=tuple(exact(Fraction(value)) for value in fixture["h0_diagonal"]),
            v=tuple(tuple(exact(Fraction(value)) for value in row) for row in fixture["v"]),
            retained=tuple(fixture["retained"]),
        )
        coefficients = validate_matrix_series(
            tuple(
                tuple(tuple(exact(Fraction(value)) for value in row) for row in matrix)
                for matrix in fixture["expected_coefficients"]
            )
        )
        examples[problem.problem_id] = (problem, coefficients)
    return examples


@pytest.fixture(scope="session")
def operator_examples() -> dict[str, tuple[OperatorProblem, OperatorPolynomial]]:
    data = json.loads(
        (
            Path(__file__).resolve().parents[1] / "results/reviews/boson_reference_fixtures.json"
        ).read_text()
    )
    result = {}
    for fixture in data["fixtures"]:
        task = "normal_order" if fixture["task"] == "normal_order" else fixture["id"]
        problem = OperatorProblem(
            problem_id=fixture["id"],
            task=cast(OperatorTask, task),
            input_terms=tuple(
                WeightedWord(
                    coefficient=exact(Fraction(term["coefficient"])), word=tuple(term["word"])
                )
                for term in fixture.get("input_terms", [])
            ),
        )
        terms = canonical_operator_terms(
            tuple(
                OperatorTerm(
                    eta_power=term["eta_power"],
                    p=term["p"],
                    q=term["q"],
                    coefficient=exact(Fraction(term["coefficient"])),
                )
                for term in fixture["expected_terms"]
            )
        )
        result[problem.problem_id] = (problem, terms)
    return result


# Software validation inspections must remain excluded from future ML pools.
@pytest.fixture(scope="session")
def record_inspection() -> Callable[[Problem | InspectionInventory], None]:
    path = Path("artifacts/t6/test-inspections") / (uuid.uuid4().hex + ".jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()

    def record(value: Problem | InspectionInventory) -> None:
        if isinstance(value, InspectionInventory):
            rows = [g.model_dump() for g in value.groups]
        else:
            from cmt_rl.dataset_keys import family_of

            rows = [{"family": family_of(value), "leakage_group_id": leakage_group_id(value)}]
        with path.open("a") as stream:
            for row in rows:
                if row["leakage_group_id"] not in seen:
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    seen.add(row["leakage_group_id"])
            stream.flush()
            os.fsync(stream.fileno())

    return record
