"""Mechanical original16 persistence: local Batch16 and frozen RLVR16 seeds/ID namespace."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tools.student_feasibility import runtime_14b_r3 as accepted
from tools.student_rl14b.contracts import Meta, Slot, canonical, digest, file_sha
from tools.student_rl14b_live.rollouts import Originals, write
from tools.student_rlvr16.batch import persist_batch16
from tools.student_rlvr16.selectors import slot_seed


def persist_originals(
    directory: Path,
    index: int,
    policy: str,
    group: tuple[Meta, ...],
    packets: dict[str, dict[str, Any]],
    generate: Callable[[tuple[int, ...], int], list[int]],
    decode: Callable[..., str],
    settings: dict[str, Any],
) -> Originals:
    directory.mkdir(parents=True, exist_ok=False, mode=0o700)
    slots: list[Slot] = []
    records = []
    for meta in group:
        p = packets[meta.example_id]
        prompt = tuple(p["prompt_ids"])
        for sample in range(4):
            seed = slot_seed(index, meta.leakage_group_id, sample)
            generated = generate(prompt, seed)
            evidence = accepted.completion_ids(generated, settings)
            raw = decode(
                evidence["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False
            ).encode("utf-8")
            sid = digest(["student14b-RLVR16-original-v1", index, meta.leakage_group_id, sample])
            slot = Slot(
                sid,
                meta.leakage_group_id,
                meta.family,
                sample,
                meta.example_id,
                sid,
                prompt,
                tuple(generated),
                bool(evidence["truncated"]),
                seed,
            )
            slot.training_ids()
            filename = f"raw-{len(slots):02d}.bin"
            write(directory / filename, raw)
            records.append(
                dict(
                    slot_id=sid,
                    generated_ids=generated,
                    raw_file=filename,
                    raw_sha256=hashlib.sha256(raw).hexdigest(),
                    raw_bytes=len(raw),
                    **{k: v for k, v in evidence.items() if k != "ids"},
                )
            )
            slots.append(slot)
    batch = persist_batch16(directory / "batch.json", index, "rlvr", policy, tuple(slots))
    write(
        directory / "originals.json",
        canonical(
            dict(
                batch_sha256=batch.persisted_sha256,
                generation_settings=settings,
                decode_rule="t7_decode_semantics_addendum_v3",
                slots=records,
            )
        ),
    )
    original = Originals(batch, directory, file_sha(directory / "originals.json"))
    original.check()
    return original
