"""Strict run identity and deterministic JSON configuration serialization.

This trusted configuration loader is not the model-output parser planned for T2.
Training, judging, and physics options will be introduced in their owning tasks.
"""

import json
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Nonfinite JSON constant is not permitted: {value}")


class RunConfig(BaseModel):
    """Version-one run identity, with resolved defaults and no secret fields.

    ``artifact_root`` is a serialized path, resolved relative to the invocation's
    working directory by future callers. Loading a config creates no directories.
    The seed fits NumPy's legacy 32-bit seed range; no RNG is mutated here.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, validate_default=True)

    schema_version: Annotated[int, Field(ge=1, le=1)] = 1
    run_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
    seed: Annotated[int, Field(ge=0, lt=2**32)] = 0
    artifact_root: Annotated[str, Field(min_length=1, max_length=4096)] = "artifacts"

    def to_json(self) -> str:
        """Return stable UTF-8-compatible JSON with explicit defaults and a newline."""
        return (
            json.dumps(
                self.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )

    @classmethod
    def from_json(cls, payload: str) -> Self:
        """Validate JSON without duplicate-key acceptance or value coercion."""
        value = json.loads(
            payload, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
        return cls.model_validate(value)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Load a trusted UTF-8 config file without modifying the filesystem."""
        return cls.from_json(Path(path).read_text(encoding="utf-8"))
