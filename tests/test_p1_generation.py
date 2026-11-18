import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from pydantic import ValidationError

from cmt_rl.p1_development import (
    DevelopmentConfig,
    GenerationError,
    generate_development,
    generate_problem,
)
from cmt_verifier.p1_contracts import exact
from cmt_verifier.p1_oracle import check_energy_series
from cmt_verifier.perturbation import series_final


def test_deterministic_generation_and_count_independence() -> None:
    config = DevelopmentConfig(seed=17, count=6)
    first = generate_development(config)
    assert first == generate_development(config)
    for index in reversed(range(config.count)):
        row = generate_problem(config.model_copy(update={"count": 9, "max_attempts": 100}), index)
        assert row == first[index]
    for row in first:
        assert row.oracle.accepted
        assert check_energy_series(row.problem, row.private_reference.coefficients).accepted
        assert series_final(row.private_reference.coefficients).startswith("<final>")
        assert row.attempts == 1 + len(row.rejected_attempts)


def test_domains_change_problem_identity() -> None:
    config = DevelopmentConfig(seed=17, dimensions=(2,))
    original = generate_problem(config, 0)
    for update in (
        {"dimensions": (3,)},
        {"h0_bound": 7},
        {"v_component_bound": 2},
        {"max_denominator": 3},
        {"minimum_gap": exact(1)},
    ):
        changed = generate_problem(config.model_copy(update=update), 0)
        assert original.problem.problem_id != changed.problem.problem_id
        assert len(changed.problem.problem_id) <= 64


def test_default_domains() -> None:
    config = DevelopmentConfig(seed=99, count=20)
    for row in generate_development(config):
        p = row.problem
        assert p.dimension in (2, 3, 4)
        assert p.minimum_gap.as_fraction() == Fraction(1, 2)
        for value in p.h0_diagonal:
            assert abs(value.as_fraction()) <= 8 and value.denominator <= 4
        for line in p.v:
            for coupling in line:
                for component in (coupling.real, coupling.imag):
                    assert abs(component.as_fraction()) <= 3 and component.denominator <= 4


def test_attempt_exhaustion_is_explicit() -> None:
    config = DevelopmentConfig(h0_bound=1, minimum_gap=exact(3), max_attempts=2)
    with pytest.raises(GenerationError, match="after 2 attempts"):
        generate_problem(config, 0)


@pytest.mark.parametrize(
    "update",
    [{"dimensions": (2, 2)}, {"seed": True}, {"minimum_gap": exact(0)}, {"max_attempts": 0}],
)
def test_invalid_generator_config(update: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        DevelopmentConfig.model_validate(update)


def test_versioned_config_example() -> None:
    path = Path(__file__).resolve().parents[1] / "configs/p1_development.json"
    config = DevelopmentConfig.load(path)
    assert config.count == 96 and config.max_denominator == 4
    assert json.loads(config.model_dump_json())["generator_version"] == "p1-python-mt19937-v1"


BAD_CONFIGS = [
    '{"seed":1,"seed":2,"count":1}',
    r'{"seed":1,"s\u0065ed":2,"count":1}',
    r'{"minimum_gap":{"numerator":1,"nume\u0072ator":2,"denominator":2}}',
    '{"seed":NaN}',
    '{"seed":Infinity}',
    '{"seed":-Infinity}',
    '{"minimum_gap":{"numerator":NaN,"denominator":1}}',
    '{"dimensions":[true]}',
    '{"dimensions":[2.0]}',
    '{"seed":"1"}',
    '{"count":1,"unknown":0}',
    '{"count":',
]


@pytest.mark.parametrize("payload", BAD_CONFIGS)
def test_strict_config_loader_and_cli_reject_before_output(
    payload: str,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "bad.json"
    config_path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        DevelopmentConfig.from_json(payload)
    with pytest.raises(ValueError):
        DevelopmentConfig.load(config_path)
    output = tmp_path / "not-created" / "pilot"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "cmt_rl.p1_development",
            "--config",
            str(config_path),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode != 0
    assert not output.parent.exists()


def test_strict_json_dimensions_and_round_trip() -> None:
    config = DevelopmentConfig.from_json('{"seed":1,"count":1,"dimensions":[2,4]}')
    assert config.dimensions == (2, 4)
    assert DevelopmentConfig.from_json(config.model_dump_json()) == config
    with pytest.raises(ValidationError):
        DevelopmentConfig.model_validate({"dimensions": [2, 4]})
