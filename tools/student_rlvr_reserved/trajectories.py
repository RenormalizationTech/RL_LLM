"""Reserved-action masks and exact on-policy shard assembly for the accepted verifier."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tools.student_p1_difficulty import runner as difficulty
from tools.student_rl14b.contracts import Batch, Slot, canonical, digest, file_sha
from tools.student_rl14b_live.rollouts import Originals, write
from tools.student_rlvr16 import protocol as p
from tools.student_rollout_screen import pairing

MARKERS = pairing.Markers(151667, (151668, 271))
FAMILIES = ("p1", "p1", "normal_order", "normal_order")


@dataclass(frozen=True)
class ReservedSlot(Slot):
    tail_seed: int
    inserted_close: bool

    def training_ids(self) -> tuple[tuple[int, ...], tuple[bool, ...]]:
        ids, active = super().training_ids()
        expected = len(ids) > pairing.SPLIT and pairing.open_at_split(
            self.prompt_ids, ids[: pairing.SPLIT], MARKERS
        )
        p.require(
            self.inserted_close is expected, "reserved trace intervention does not match policy"
        )
        if not self.inserted_close:
            return ids, active
        stop = pairing.SPLIT + len(MARKERS.close)
        p.require(
            len(ids) > stop and ids[pairing.SPLIT : stop] == MARKERS.close,
            "exact forced close followed by sampled tail",
        )
        return ids, active[: pairing.SPLIT] + (False,) * len(MARKERS.close) + active[stop:]


class ReservedBatch(Batch):
    """The new family order and provenance are validated before accepted optimizer use."""

    def check(self) -> None:
        p.require(
            self.update in range(16)
            and self.branch == "rlvr"
            and re.fullmatch(r"[0-9a-f]{64}", self.policy_sha256) is not None
            and len(self.slots) == 16,
            "reserved RLVR update domain",
        )
        p.require(
            len({s.slot_id for s in self.slots}) == len({s.request_id for s in self.slots}) == 16,
            "unique reserved slots and requests",
        )
        groups = set()
        for offset, family in enumerate(FAMILIES):
            group = self.slots[4 * offset : 4 * offset + 4]
            gid = group[0].group_id
            p.require(
                gid not in groups
                and [s.sample for s in group] == list(range(4))
                and len({(s.group_id, s.problem_id, s.prompt_ids) for s in group}) == 1,
                "exact four G4 groups and order",
            )
            groups.add(gid)
            for slot in group:
                p.require(
                    isinstance(slot, ReservedSlot) and slot.family == family,
                    "exact family order and reserved slot type",
                )
                slot.training_ids()
        p.require(
            file_sha(self.persisted) == self.persisted_sha256
            and self.persisted.read_bytes()
            == canonical(
                dict(
                    update=self.update,
                    branch=self.branch,
                    policy_sha256=self.policy_sha256,
                    slots=[asdict(s) for s in self.slots],
                )
            ),
            "exact original batch bytes",
        )


def merge(
    update: int,
    groups: list[dict[str, Any]],
    packets: dict[str, dict[str, Any]],
    policy: str,
    snapshot_sha256: str,
    shards: list[dict[str, Any]],
    settings: dict[str, Any],
) -> tuple[ReservedSlot, ...]:
    """Resolve two rollout receipts against one immutable pre-update adapter snapshot."""
    p.require(
        update in range(16)
        and tuple(g["family"] for g in groups) == FAMILIES
        and [g["gpu_index"] for g in groups] == [0, 1, 0, 1]
        and all(g["partition"] == "train" and g["development_role"] is None for g in groups),
        "frozen two-GPU TRAIN group assignment",
    )
    p.require(
        len(shards) == 2
        and re.fullmatch(r"[0-9a-f]{64}", snapshot_sha256) is not None
        and re.fullmatch(r"[0-9a-f]{64}", policy) is not None,
        "two pinned policy shards",
    )
    draws = {}
    for gpu, shard in enumerate(shards):
        p.require(
            (shard["update"], shard["gpu_index"], shard["policy_sha256"], shard["snapshot_sha256"])
            == (update, gpu, policy, snapshot_sha256),
            "stale or wrong policy shard",
        )
        assigned = [
            (g["example_id"], sample, *seeds)
            for g in groups
            if g["gpu_index"] == gpu
            for sample, seeds in enumerate(g["seed_pairs"])
        ]
        p.require(
            len(assigned) == 8 and [tuple(row["key"]) for row in shard["draws"]] == assigned,
            "exact shard order and seeds",
        )
        for row in shard["draws"]:
            value = row["draw"]
            p.require(set(value) == {"prefix", "tail"}, "reserved draw schema")
            key = tuple(row["key"])
            p.require(key not in draws, "duplicate draw")
            draws[key] = difficulty.Draw(tuple(value["prefix"]), tuple(value["tail"]))
    slots = []
    spec = dict(open_id=MARKERS.open_id, close_ids=list(MARKERS.close), settings=settings)
    for group in groups:
        eid = group["example_id"]
        packet = packets[eid]
        p.require(
            (
                packet["example_id"],
                packet["leakage_group_id"],
                packet["family"],
                packet["partition"],
            )
            == (eid, group["leakage_group_id"], group["family"], "train"),
            "bound TRAIN packet",
        )
        prompt = tuple(packet["prompt_ids"])
        for sample, (seed, tail) in enumerate(group["seed_pairs"]):
            draw = draws[eid, sample, seed, tail]
            ids = difficulty.sequence(draw, prompt, spec)
            evidence = pairing.native.completion_ids(list(ids), settings)
            sid = digest(["RLVR16-reserved-original-v1", update, group["leakage_group_id"], sample])
            slot = ReservedSlot(
                sid,
                group["leakage_group_id"],
                group["family"],
                sample,
                eid,
                sid,
                prompt,
                ids,
                evidence["truncated"],
                seed,
                tail,
                pairing.open_at_split(prompt, draw.prefix, MARKERS),
            )
            slot.training_ids()
            slots.append(slot)
    return tuple(slots)


def persist(
    directory: Path,
    update: int,
    policy: str,
    slots: tuple[ReservedSlot, ...],
    tokenizer: Any,
    settings: dict[str, Any],
) -> Originals:
    """Persist the unchanged generated region for strict typed grading; masks live in slots."""
    directory.mkdir(mode=0o700)
    batch_file = directory / "batch.json"
    write(
        batch_file,
        canonical(
            dict(
                update=update,
                branch="rlvr",
                policy_sha256=policy,
                slots=[asdict(slot) for slot in slots],
            )
        ),
    )
    batch = ReservedBatch(update, "rlvr", policy, slots, batch_file, file_sha(batch_file))
    batch.check()
    records = []
    for index, slot in enumerate(slots):
        decoded = pairing.native.completion_ids(list(slot.completion_ids), settings)
        raw = tokenizer.decode(
            decoded["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).encode()
        name = f"raw-{index:02d}.bin"
        write(directory / name, raw)
        records.append(
            dict(
                slot_id=slot.slot_id,
                generated_ids=list(slot.completion_ids),
                truncated=slot.truncated,
                raw_file=name,
                raw_sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
    body = directory / "originals.json"
    write(
        body,
        canonical(
            dict(
                batch_sha256=batch.persisted_sha256,
                slots=records,
                generation_settings=settings,
                decode_rule="t7_decode_semantics_addendum_v3",
            )
        ),
    )
    originals = Originals(batch, directory, file_sha(body))
    originals.check()
    return originals
