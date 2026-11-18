"""Config acceptance tests; these do not exercise a physics parser."""

import json
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from cmt_rl import RunConfig


def test_example_and_resolved_defaults() -> None:
    config = RunConfig.load(Path(__file__).resolve().parents[1] / "configs/foundation.json")
    assert config == RunConfig(run_id="foundation")
    assert config.to_json() == (
        '{"artifact_root":"artifacts","run_id":"foundation","schema_version":1,"seed":0}\n'
    )


@given(
    run_id=st.from_regex(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", fullmatch=True),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
    root=st.text(alphabet=st.characters(exclude_categories=["Cs"]), min_size=1, max_size=80),
)
def test_round_trip(run_id: str, seed: int, root: str) -> None:
    config = RunConfig(run_id=run_id, seed=seed, artifact_root=root)
    restored = RunConfig.from_json(config.to_json())
    assert restored == config
    assert restored.to_json() == config.to_json()


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", True),
        ("seed", "1"),
        ("seed", 1.0),
        ("seed", -1),
        ("seed", 2**32),
        ("schema_version", True),
        ("schema_version", 1.0),
        ("schema_version", 2),
        ("run_id", ""),
        ("run_id", "../escape"),
        ("run_id", "a" * 65),
        ("artifact_root", ""),
        ("artifact_root", None),
        ("api_key", "must-not-be-accepted"),
    ],
)
def test_invalid_config(field: str, value: object) -> None:
    payload: dict[str, object] = {"run_id": "test", field: value}
    with pytest.raises(ValidationError):
        RunConfig.from_json(json.dumps(payload))


@pytest.mark.parametrize(
    "payload",
    [
        '{"run_id":"a","run_id":"b"}',
        '{"run_id":"a","seed":NaN}',
        '{"run_id":"a","seed":Infinity}',
        '{"run_id":"a","seed":-Infinity}',
        "[]",
        "null",
        "{}",
        '{"run_id":"a"} trailing',
    ],
)
def test_invalid_json_or_shape(payload: str) -> None:
    with pytest.raises(ValueError):
        RunConfig.from_json(payload)


def test_config_is_frozen() -> None:
    config = RunConfig(run_id="test")
    with pytest.raises(ValidationError):
        config.seed = 42


def test_loading_is_read_only(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    content = '{"run_id":"test","artifact_root":"uncreated"}'
    path.write_text(content, encoding="utf-8")
    config = RunConfig.load(path)
    assert config.artifact_root == "uncreated"
    assert path.read_text(encoding="utf-8") == content
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]
