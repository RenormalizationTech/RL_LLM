"""Single optimizer owner and the immutable adapter handoff to a rollout-only worker."""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from safetensors.torch import save_file

from tools.student_p1_difficulty.runner import reserved
from tools.student_rl14b import state, update
from tools.student_rl14b.contracts import Position, file_sha
from tools.student_rl14b_eval.adapter import copy_frozen_adapter
from tools.student_rl14b_live.rollouts import grade_originals
from tools.student_rlvr16 import protocol as p
from tools.student_rlvr16.deadlines import Deadline, GuardedBackend
from tools.student_rlvr_reserved import trajectories
from tools.student_rlvr_reserved.optimizer import ReservedBackend


def flush(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_ready(path: Path, value: dict[str, Any]) -> None:
    """A reader sees either an absent notice or the fully written receipt."""
    pending = path.with_suffix(".pending.json")
    p.save(pending, value)
    os.link(pending, path)
    pending.unlink()
    flush(path.parent)


def publish_policy(
    directory: Path, position: Position, model: Any, expires_at: float
) -> dict[str, Any]:
    """Publish only LoRA tensors. Optimizer and gradients stay on the owner."""
    p.require(position.branch == "rlvr" and position.next_update in range(16), "training position")
    directory.mkdir(mode=0o700)
    adapter = directory / "adapter.safetensors"
    tensors = state.adapter_tensors(model)
    save_file(tensors, str(adapter))
    flush(adapter)
    request = dict(
        update=position.next_update,
        policy_sha256=state.tensor_hash(tensors),
        snapshot_sha256=file_sha(adapter),
        expires_at=expires_at,
    )
    publish_ready(directory / "request.json", request)
    return request


def receive_policy(
    directory: Path, request: dict[str, Any], expected_update: int, model: Any
) -> None:
    """For the persistent rollout-only worker; one exact adapter per update."""
    adapter = directory / "adapter.safetensors"
    p.require(
        request["update"] == expected_update
        and not adapter.is_symlink()
        and file_sha(adapter) == request["snapshot_sha256"],
        "current snapshot bytes",
    )
    copy_frozen_adapter(model, adapter, request["policy_sha256"])


def rollout_shard(
    request: dict[str, Any],
    gpu: int,
    groups: list[dict[str, Any]],
    packets: dict[str, Any],
    model: Any,
    draw: Callable[..., Any],
) -> dict[str, Any]:
    p.require(
        gpu in (0, 1) and state.adapter_hash(model) == request["policy_sha256"],
        "exact rollout-preupdate LoRA",
    )
    model.eval()
    model.gradient_checkpointing_disable()
    assigned = [g for g in groups if g["gpu_index"] == gpu]
    p.require([g["family"] for g in assigned] == ["p1", "normal_order"], "fixed two-group shard")
    draws = []
    for group in assigned:
        eid = group["example_id"]
        prompt = tuple(packets[eid]["prompt_ids"])
        for sample, (seed, tail_seed) in enumerate(group["seed_pairs"]):
            value = reserved(prompt, seed, tail_seed, trajectories.MARKERS, draw)
            draws.append(dict(key=[eid, sample, seed, tail_seed], draw=asdict(value)))
    p.require(
        len(draws) == 8 and state.adapter_hash(model) == request["policy_sha256"],
        "eight draws from unchanged LoRA",
    )
    return dict(**request, gpu_index=gpu, draws=draws)


class Owner:
    """Hold one AdamW for the entire run; restore only via the explicit interruption path."""

    def __init__(
        self,
        model: Any,
        deadline: Deadline,
        bindings: dict[str, str],
        checkpoint: Callable[[], None] | None = None,
    ):
        self.model = model
        self.optimizer = update.optimizer(model)
        self.position = Position("rlvr")
        self.deadline = deadline
        self.backend = ReservedBackend(model, checkpoint)
        self.bindings = bindings

    def resume_interrupted(self, marker: Path, marker_sha: str, checkpoint: Path) -> None:
        """Call only after an external grant validates a stopped run and its newest marker."""
        import json

        p.require(
            self.position.next_update == 0 and not self.optimizer.state,
            "restore only into a fresh owner",
        )
        p.require(file_sha(marker) == marker_sha, "approved resume marker")
        body = json.loads(marker.read_bytes())
        expected = body["fully_saved_updates"]
        p.require(
            0 < expected < 16
            and checkpoint.name == f"state-{expected}"
            and checkpoint == p.path(body["state"])
            and checkpoint.parent == marker.parent
            and marker.name == f"complete-update-{expected - 1:02d}.json"
            and marker == sorted(marker.parent.glob("complete-update-*.json"))[-1]
            and file_sha(checkpoint / "manifest.json") == body["state_manifest_sha256"],
            "last fully committed state only",
        )
        position = state.load(checkpoint, self.model, self.optimizer, self.bindings)
        p.require(
            position == Position("rlvr", expected)
            and all(param.grad is None for param in self.model.parameters()),
            "clean resume",
        )
        self.position = position

    def commit(
        self,
        output: Path,
        request: dict[str, Any],
        group: list[dict[str, Any]],
        packets: dict[str, Any],
        shards: list[dict[str, Any]],
        tokenizer: Any,
        settings: dict[str, Any],
        load_train: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """After begin_update and both rollouts, grade original16 then apply one update."""
        index = self.position.next_update
        p.require(
            request["update"] == index
            and re.fullmatch(r"[0-9a-f]{64}", request["snapshot_sha256"])
            and request["policy_sha256"] == state.adapter_hash(self.model),
            "exact update policy",
        )
        self.deadline.check("before-original16")
        slots = trajectories.merge(
            index,
            group,
            packets,
            request["policy_sha256"],
            request["snapshot_sha256"],
            shards,
            settings,
        )
        directory = output / f"update-{index}"
        originals = trajectories.persist(
            directory, index, request["policy_sha256"], slots, tokenizer, settings
        )
        self.deadline.check("after-original16-before-verifier")
        rewards = grade_originals(originals, load_train)
        self.deadline.check("before-backward")
        self.model.train()
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.model.config.use_cache = False
        actions = []
        try:
            objective = update.apply_update(
                self.model,
                self.optimizer,
                originals.batch,
                rewards,
                self.position,
                GuardedBackend(self.backend, self.deadline),
                actions=actions,
            )
        finally:
            p.save(directory / "actions.json", actions)
        p.require(self.position == Position("rlvr", index + 1), "one optimizer step")
        checkpoint = output / f"state-{index + 1}"
        manifest = state.save(checkpoint, self.model, self.optimizer, self.position, self.bindings)
        report = dict(
            update=index,
            objective=asdict(objective),
            mixed_groups=sum(len(set(g.values)) > 1 for g in rewards.groups),
            inserted_close_count=sum(slot.inserted_close for slot in slots),
            adapter_sha256=manifest["adapter_sha256"],
            families={
                family: dict(
                    correct=sum(int(sum(g.values)) for g in rewards.groups[start : start + 2]),
                    mixed_groups=sum(
                        len(set(g.values)) > 1 for g in rewards.groups[start : start + 2]
                    ),
                    truncated=sum(s.truncated for s in slots[4 * start : 4 * start + 8]),
                )
                for family, start in (("p1", 0), ("normal_order", 2))
            },
        )
        p.save(directory / "aggregate.json", report)
        for file in checkpoint.iterdir():
            flush(file)
        flush(checkpoint)
        flush(directory)
        p.save(
            output / f"complete-update-{index:02d}.json",
            dict(
                fully_saved_updates=index + 1,
                state=str(checkpoint.relative_to(p.ROOT)),
                state_manifest_sha256=file_sha(checkpoint / "manifest.json"),
            ),
        )
        flush(output)
        if index < 15:
            self.deadline.finished_update()
        return report
