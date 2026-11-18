import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from cmt_rl.operator_development import (
    OperatorDevelopmentConfig,
    generate_operator_development,
    generate_operator_problem,
)
from cmt_verifier.operators import operator_public_prompt


def test_operator_generation_determinism_and_identity() -> None:
    config = OperatorDevelopmentConfig(seed=23, count=6)
    rows = generate_operator_development(config)
    assert rows == generate_operator_development(config)
    for index in reversed(range(6)):
        row = generate_operator_problem(config.model_copy(update={"count": 10}), index)
        assert row == rows[index] and row.oracle.accepted
        assert len(row.problem.input_terms) <= 2
        assert all(len(term.word) <= 4 for term in row.problem.input_terms)
        assert json.loads(
            operator_public_prompt(row.problem).splitlines()[1]
        ) == row.problem.model_dump(mode="json")
    for update in (
        {"max_word_length": 3},
        {"max_input_terms": 1},
        {"max_denominator": 3},
        {"coefficient_bound": 2},
        {"tasks": ("normal_order",)},
    ):
        changed = generate_operator_problem(config.model_copy(update=update), 0)
        assert changed.problem.problem_id != rows[0].problem.problem_id
        assert len(changed.problem.problem_id) <= 64


def test_zero_construction_and_config_example() -> None:
    config = OperatorDevelopmentConfig(tasks=("normal_order",), max_input_terms=0, count=2)
    for row in generate_operator_development(config):
        assert row.problem.input_terms == () and row.private_reference.terms == ()
        assert row.oracle.accepted and row.oracle.amplitude_checks == (True,) * 180
    path = Path(__file__).resolve().parents[1] / "configs/operator_development.json"
    assert OperatorDevelopmentConfig.load(path).count == 48
    assert OperatorDevelopmentConfig.from_json('{"tasks":["hp_plus","hp_minus"]}').tasks == (
        "hp_plus",
        "hp_minus",
    )
    assert OperatorDevelopmentConfig.from_json(config.model_dump_json()) == config
    with pytest.raises(ValidationError):
        OperatorDevelopmentConfig.model_validate({"tasks": ["hp_plus"]})


@pytest.mark.parametrize(
    "payload",
    [
        '{"seed":1,"seed":2}',
        r'{"seed":1,"s\u0065ed":2}',
        '{"seed":NaN}',
        '{"seed":Infinity}',
        '{"seed":-Infinity}',
        '{"tasks":[]}',
        '{"tasks":["hp_plus","hp_plus"]}',
        '{"tasks":[true]}',
        '{"max_word_length":5}',
        '{"max_word_length":4.0}',
        '{"max_input_terms":3}',
        '{"max_input_terms":true}',
        '{"extra":0}',
    ],
)
def test_operator_config_rejects_before_output(payload: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        OperatorDevelopmentConfig.from_json(payload)
    config = tmp_path / "bad.json"
    config.write_text(payload)
    output = tmp_path / "uncreated" / "pilot"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "cmt_rl.operator_development",
            "--config",
            str(config),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode != 0 and not output.parent.exists()
