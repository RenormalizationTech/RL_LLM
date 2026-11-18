import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from pydantic import ValidationError

from cmt_rl.p1_development import GenerationError
from cmt_rl.sw_development import (
    SWDevelopmentConfig,
    generate_sw_development,
    generate_sw_problem,
)
from cmt_verifier.p1_contracts import exact
from cmt_verifier.schrieffer_wolff import matrix_series_final


def test_sw_generation_determinism_domains_and_identity() -> None:
    config = SWDevelopmentConfig(seed=19, count=6)
    rows = generate_sw_development(config)
    assert rows == generate_sw_development(config)
    for index in reversed(range(config.count)):
        row = generate_sw_problem(
            config.model_copy(update={"count": 10, "max_attempts": 100}), index
        )
        assert row == rows[index]
        assert row.oracle.accepted and len(row.oracle.coefficient_checks) == 12
        assert row.attempts == len(row.rejected_attempts) + 1
        assert matrix_series_final(row.private_reference.coefficients).startswith("<final>")
        problem = row.problem
        assert len(problem.retained) == 2 and problem.dimension in (3, 4)
        for p in problem.retained:
            for q in problem.eliminated:
                assert problem.h0_diagonal[q].as_fraction() - problem.h0_diagonal[
                    p
                ].as_fraction() >= Fraction(1, 2)
        assert all(
            abs(value.as_fraction()) <= 8 and value.denominator <= 4
            for value in problem.h0_diagonal
        )
        assert all(
            abs(value.as_fraction()) <= 3 and value.denominator <= 4
            for line in problem.v
            for value in line
        )
    original = rows[0]
    for update in (
        {"h0_bound": 7},
        {"v_bound": 2},
        {"max_denominator": 3},
        {"dimensions": (3,)},
        {"minimum_gap": exact(1)},
    ):
        changed = generate_sw_problem(config.model_copy(update=update), 0)
        assert changed.problem.problem_id != original.problem.problem_id
        assert len(changed.problem.problem_id) <= 64


def test_sw_generation_attempt_bound() -> None:
    config = SWDevelopmentConfig(h0_bound=1, minimum_gap=exact(3), max_attempts=2)
    with pytest.raises(GenerationError, match="after 2 attempts"):
        generate_sw_problem(config, 0)


@pytest.mark.parametrize(
    "payload",
    [
        '{"seed":1,"seed":2}',
        r'{"seed":1,"s\u0065ed":2}',
        r'{"minimum_gap":{"numerator":1,"nume\u0072ator":2,"denominator":2}}',
        '{"seed":NaN}',
        '{"seed":Infinity}',
        '{"seed":-Infinity}',
        '{"dimensions":[2]}',
        '{"dimensions":[true]}',
        '{"dimensions":[3.0]}',
        '{"minimum_gap":{"numerator":1,"denominator":4}}',
        '{"extra":0}',
    ],
)
def test_sw_config_rejects_before_output(payload: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        SWDevelopmentConfig.from_json(payload)
    config = tmp_path / "bad.json"
    config.write_text(payload)
    output = tmp_path / "uncreated" / "pilot"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "cmt_rl.sw_development",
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


def test_sw_config_valid_array_and_roundtrip() -> None:
    config = SWDevelopmentConfig.from_json('{"dimensions":[3,4],"count":1}')
    assert config.dimensions == (3, 4)
    assert SWDevelopmentConfig.from_json(config.model_dump_json()) == config
    assert (
        SWDevelopmentConfig.load(
            Path(__file__).resolve().parents[1] / "configs/sw_development.json"
        ).count
        == 32
    )
    with pytest.raises(ValidationError):
        SWDevelopmentConfig.model_validate({"dimensions": [3, 4]})
