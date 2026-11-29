"""Original16 persistence -> honest accepted verifier -> complete binary barrier."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from tools.student_feasibility import runtime_14b_r3 as accepted
from tools.student_rl14b.contracts import (
    Batch,
    Meta,
    Slot,
    canonical,
    digest,
    file_sha,
    persist_batch,
)
from tools.student_rl14b.rewards import CompleteUpdate, rlvr_rewards
from tools.student_rl14b.selectors import slot_seed


def write(path: Path, body: bytes) -> None:
    with path.open("xb") as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())


@dataclass(frozen=True)
class Originals:
    batch: Batch
    directory: Path
    manifest_sha256: str

    def check(self) -> dict[str, Any]:
        self.batch.check()
        path = self.directory / "originals.json"
        if file_sha(path) != self.manifest_sha256:
            raise ValueError("original16 manifest changed")
        body = json.loads(path.read_bytes())
        if body["batch_sha256"] != self.batch.persisted_sha256 or len(body["slots"]) != 16:
            raise ValueError("complete original16 required before any reward")
        if [r["slot_id"] for r in body["slots"]] != [s.slot_id for s in self.batch.slots]:
            raise ValueError("original order")
        for s, row in zip(self.batch.slots, body["slots"], strict=True):
            if row["generated_ids"] != list(s.completion_ids) or row["truncated"] != s.truncated:
                raise ValueError("original token/truncation binding")
            if file_sha(self.directory / row["raw_file"]) != row["raw_sha256"]:
                raise ValueError("uncropped raw binding")
        return cast(dict[str, Any], body)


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
            sid = digest(["student14b-RLVR-original-v1", index, meta.leakage_group_id, sample])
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
    batch = persist_batch(directory / "batch.json", index, "rlvr", policy, tuple(slots))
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


def load_train_references(
    dataset: Path,
    content_sha256: str,
    selected: tuple[Meta, ...],
    packets: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    from cmt_rl.dataset_sealed import load_reference_examples

    # Accepted loader reads the TRAIN pair view; grant must authorize that view read.
    rows = load_reference_examples(
        dataset,
        expected_content_sha256=content_sha256,
        partition="train",
        role=None,
        expected_purpose="sealed_ml",
    )
    wanted = {r.example_id: r for r in selected}
    references = {r.public.example_id: r for r in rows if r.public.example_id in wanted}
    del rows
    if set(references) != set(wanted):
        raise ValueError("selected TRAIN references missing")
    for eid, r in references.items():
        a = r.private.assignment
        m = wanted[eid]
        if (a.example_id, a.leakage_group_id, a.family, a.partition, a.development_role) != (
            eid,
            m.leakage_group_id,
            m.family,
            "train",
            None,
        ):
            raise ValueError("actual TRAIN reference membership")
        if r.public.prompt != packets[eid]["public_prompt"] or r.public.problem.problem_id != eid:
            raise ValueError("loaded public prompt/problem differs from frozen packet")
    return references


def request_for(reference: Any, slot: Slot) -> Any:
    from cmt_verifier.contracts import MatrixSeriesRequest, OperatorRequest, SeriesRequest

    identity = dict(
        request_id=slot.request_id,
        problem_id=slot.problem_id,
        group_id=slot.group_id,
        sample_id=str(slot.sample),
    )
    truth = reference.private.reference
    if slot.family == "p1":
        return SeriesRequest(**identity, reference=truth.coefficients)
    if slot.family == "sw":
        return MatrixSeriesRequest(**identity, reference=truth.coefficients)
    if slot.family != "normal_order" or reference.public.problem.task != "normal_order":
        raise ValueError("normal_order reference only")
    return OperatorRequest(**identity, task="normal_order", reference=truth.terms)


def grade_originals(
    original: Originals,
    load: Callable[[], dict[str, Any]],
    *,
    verify: Callable[..., Any] | None = None,
) -> CompleteUpdate:
    """load() is called only AFTER original16 hash validation; refs never enter policy."""
    from cmt_rl.rewards import verifier_reward
    from cmt_verifier.contracts import CompletionInput
    from cmt_verifier.worker import verify_series

    body = original.check()
    references = load()
    results = {}
    requests = {}
    verifier = verify_series if verify is None else verify
    for slot, row in zip(original.batch.slots, body["slots"], strict=True):
        request = request_for(references[slot.problem_id], slot)
        raw = (original.directory / row["raw_file"]).read_bytes()
        result = verifier(request, CompletionInput(raw=raw, truncated=slot.truncated))
        # The accepted worker already checks this; repeat at the bridge boundary.
        if result.request_digest != request.digest():
            raise ValueError("verifier receipt/raw-request linkage")
        reward = verifier_reward(result)
        write(original.directory / f"reward-{slot.slot_id}.json", reward.model_dump_json().encode())
        results[slot.slot_id] = reward
        requests[slot.slot_id] = request.digest()
    del references
    complete = rlvr_rewards(original.batch, results)
    complete.check(original.batch)
    # This is verifier provenance, not a CompleteRewardVector/judge-cache seal.
    write(
        original.directory / "complete_binary_rewards.json",
        canonical(
            dict(
                version="student14b-RLVR-complete-binary-v1",
                batch_sha256=original.batch.persisted_sha256,
                originals_sha256=original.manifest_sha256,
                requests_sha256=requests,
                receipts_sha256={
                    s.slot_id: file_sha(original.directory / f"reward-{s.slot_id}.json")
                    for s in original.batch.slots
                },
                groups=[asdict(g) for g in complete.groups],
            )
        ),
    )
    return complete
