"""Only Batch update-domain extension; all original G4 checks retained."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from tools.student_rl14b.contracts import FAMILIES, Batch, Meta, Slot, canonical, file_sha


class Batch16(Batch):
    def check(self) -> None:
        if (
            self.update not in range(16)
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


def persist_batch16(
    path: Path, update: int, branch: str, policy_sha256: str, slots: tuple[Slot, ...]
) -> Batch16:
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
    result = Batch16(update, branch, policy_sha256, slots, path, hashlib.sha256(body).hexdigest())
    result.check()
    return result


@dataclass(frozen=True)
class TrainMeta(Meta):
    predicate: str = ""
