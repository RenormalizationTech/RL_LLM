"""Small consistency records, not dataset/transport/qualification authority."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

K = 4
G = 4
FAMILIES = ("p1", "p1", "sw", "normal_order")


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PendingUpdate(RuntimeError):
    """No numerical fallback or partial reward vector is exposed."""


@dataclass(frozen=True)
class Meta:
    example_id: str
    leakage_group_id: str
    family: str
    partition: str
    development_role: str | None = None
    seeds: tuple[int, ...] = ()


@dataclass(frozen=True)
class Slot:
    slot_id: str
    group_id: str
    family: str
    sample: int
    problem_id: str
    request_id: str
    prompt_ids: tuple[int, ...]
    completion_ids: tuple[int, ...]
    truncated: bool
    seed: int

    def training_ids(self) -> tuple[tuple[int, ...], tuple[bool, ...]]:
        if not self.prompt_ids or not self.completion_ids or len(self.completion_ids) > 4096:
            raise ValueError("prompt/completion bounds")
        if any(
            type(t) is not int or not 0 <= t < 151936 for t in self.prompt_ids + self.completion_ids
        ):
            raise ValueError("T14 token IDs")
        ids = self.completion_ids
        eos = next((i for i, t in enumerate(ids) if t in (151645, 151643)), None)
        if self.truncated:
            if len(ids) != 4096 or eos is not None:
                raise ValueError("truncated full4096/noEOS required")
            return ids, (True,) * 4096
        if eos is None or eos != len(ids) - 1:
            raise ValueError("first EOS must terminate unpadded completion")
        return ids, (True,) * len(ids)  # Training includes EOS; verifier decoding is separate.


@dataclass(frozen=True)
class Batch:
    update: int
    branch: str
    policy_sha256: str
    slots: tuple[Slot, ...]
    persisted: Path
    persisted_sha256: str

    def check(self) -> None:
        if (
            self.update not in range(4)
            or self.branch not in ("rlvr", "rlaif", "smoke")
            or len(self.slots) != 16
        ):
            raise ValueError("bounded K4G4 update required")
        if re.fullmatch(r"[0-9a-f]{64}", self.policy_sha256) is None:
            raise ValueError("policy hash")
        if len({s.request_id for s in self.slots}) != 16:
            raise ValueError("duplicate request ID")
        if file_sha(self.persisted) != self.persisted_sha256:
            raise ValueError("all-original artifact binding")
        value = json.loads(self.persisted.read_bytes())
        if value != dict(
            update=self.update,
            branch=self.branch,
            policy_sha256=self.policy_sha256,
            slots=[asdict(s) for s in self.slots],
        ):
            # JSON represents tuples as lists: compare canonical forms.
            if canonical(value) != canonical(
                dict(
                    update=self.update,
                    branch=self.branch,
                    policy_sha256=self.policy_sha256,
                    slots=[asdict(s) for s in self.slots],
                )
            ):
                raise ValueError("persisted all-original payload mismatch")
        if len({s.slot_id for s in self.slots}) != 16:
            raise ValueError("duplicate slot")
        groups = []
        for k in range(4):
            row = self.slots[k * 4 : (k + 1) * 4]
            if len({s.group_id for s in row}) != 1 or [s.sample for s in row] != list(range(4)):
                raise ValueError("original G4 group/order mismatch")
            if len({(s.problem_id, s.prompt_ids) for s in row}) != 1:
                raise ValueError("G4 must share original public problem and prompt bytes")
            if any(s.family != FAMILIES[k] for s in row):
                raise ValueError("family quota/order")
            groups.append(row[0].group_id)
            for s in row:
                s.training_ids()
        if len(set(groups)) != 4:
            raise ValueError("duplicate group within update")


def persist_batch(
    path: Path, update: int, branch: str, policy_sha256: str, slots: tuple[Slot, ...]
) -> Batch:
    body = canonical(
        dict(
            update=update,
            branch=branch,
            policy_sha256=policy_sha256,
            slots=[asdict(s) for s in slots],
        )
    )
    with path.open("xb") as f:
        f.write(body)
    result = Batch(update, branch, policy_sha256, slots, path, hashlib.sha256(body).hexdigest())
    result.check()
    return result


@dataclass
class Position:
    branch: str
    next_update: int = 0
