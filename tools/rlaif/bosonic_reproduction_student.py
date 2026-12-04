"""One-GPU rank-8 reproduction with released AI keys and a final-only holdout capture."""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from cmt_rl.judge_contracts import decode_json, sha256
from cmt_verifier.contracts import OperatorPolynomial
from cmt_verifier.operators import operator_final
from tools.rlaif import bosonic_reproduction as campaign
from tools.rlaif.answer_key_campaign import GPU, REPO
from tools.rlaif.answer_key_rewards import SOURCE as KEY_SOURCE
from tools.student_feasibility import runtime_14b_r3 as native
from tools.student_rl14b.contracts import Batch, Position, canonical, digest, file_sha
from tools.student_rl14b.rewards import CompleteGroup, CompleteUpdate
from tools.student_rlvr16.deadlines import Deadline, GuardedBackend
from tools.student_rlvr_holdout import evaluation as reserved
from tools.student_rlvr_rank import protocol as rank_protocol
from tools.student_rlvr_rank import selection as rank
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as runtime_profile
from tools.student_rollout_screen.device import GPU_UUIDS

VERSION = "bosonic-reproduction-student-r8-v1"
TRAIN_DIR = "student-r8"
CAPTURE_DIR = "student-r8-holdout"
GPU_INDEX = 1
CHECKPOINT_FILES = {"adapter.safetensors", "optimizer.pt", "rng.safetensors", "rng.json"}
ACTION_ORDER = (
    "zero_grad_before",
    "16_manual_B1_backwards_complete",
    "outer_gradient_mean_once",
    "clip_after_mean",
    "AdamW_step",
    "zero_grad_after",
)
BASELINE = {
    "grant": "cb3d51d500ca96d1eb894dae914ba7bd45de7298e279e812db54d75fd3c1ed9a",
    "exit": "d6cdc9d5248e56e2f490e7e10c9bd4114a9130fbc93d0c519592650cf15a9370",
    "completions": dict(
        zip(
            GPU_UUIDS,
            (
                "65bad53a42f0ac8c12ec708dfc1279065146a3475b315ecaf70d239564a94cac",
                "b35a8bf4bdf1b699f18eedce3bb233785b0cc58fbeaa9ce0a360d68d14ea5f7c",
            ),
            strict=True,
        )
    ),
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _read(path: Path, expected: str | None = None) -> Any:
    _require(path.resolve() == path, f"Use a nonsymlink evidence path at {path}")
    raw = path.read_bytes()
    _require(expected is None or sha256(raw) == expected, f"Evidence changed at {path}")
    return decode_json(raw)


def _flush(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _mkdir(path: Path) -> None:
    _require(path.resolve() == path, f"Use a nonsymlink output directory at {path}")
    if not path.exists():
        path.mkdir(mode=0o700)
        _flush(path.parent)


def _publish(path: Path, raw: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-") as pending:
        pending.write(raw)
        pending.flush()
        os.fsync(pending.fileno())
        os.link(pending.name, path)
        _flush(path.parent)


def _save(path: Path, value: Any) -> None:
    _publish(path, canonical(value))


def _confirm(path: Path, value: Any) -> None:
    if path.exists():
        _require(_read(path) == value, f"Frozen evidence changed at {path}")
    else:
        _save(path, value)


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    _mkdir(path)
    with (path / ".lock").open("ab") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"A student invocation owns {path}") from exc
        yield


@dataclass(frozen=True)
class Release:
    root: Path
    sha256: str
    body: dict[str, Any]

    @classmethod
    def load(cls, root: Path, pin: str | None) -> Release:
        root = root.resolve(strict=True)
        _require(not root.is_relative_to(campaign.SOURCE.parent), "Use a new reproduction root")
        path = root / "release.json"
        _require(path.resolve() == path, "Use a nonsymlink key release")
        identity = file_sha(path)
        _require(pin is None or identity == pin, "Release SHA-256 differs from the requested pin")
        body = _read(path, identity)
        _require(
            isinstance(body, dict)
            and body.get("version") == campaign.VERSION
            and body.get("source_protocol_sha256") == campaign.SOURCE_SHA
            and body.get("passed") is True
            and type(body.get("key_count")) is int
            and body["key_count"] == rank.TRAIN_POOL
            and type(body.get("archived_draw_count")) is int
            and body["archived_draw_count"] == rank.UPDATES * 16
            and all(
                _digest(body.get(name))
                for name in ("protocol_sha256", "teacher_keys_sha256", "reward_parity_sha256")
            )
            and isinstance(body.get("phase_audit_sha256"), dict)
            and set(body["phase_audit_sha256"]) == {"pilot", "remaining"}
            and all(_digest(v) for v in body["phase_audit_sha256"].values()),
            "Expected the complete passed 96-key release and 1,920-draw parity binding",
        )
        protocol = _read(root / "protocol.json", body["protocol_sha256"])
        _require(
            protocol.get("version") == campaign.VERSION
            and protocol.get("original_rlvr_protocol_sha256") == campaign.SOURCE_SHA,
            "Teacher campaign does not bind the frozen rank study",
        )
        return cls(root, identity, body)

    def training_keys(
        self, spec: dict[str, Any], packets: dict[str, Any]
    ) -> dict[str, OperatorPolynomial]:
        protocol = _read(self.root / "protocol.json", self.body["protocol_sha256"])
        _require(
            protocol.get("original_train_packets_sha256") == spec["packets_sha256"]["train"]
            and protocol.get("reserved_holdout_packets_sha256")
            == spec["packets_sha256"]["holdout"],
            "Teacher protocol does not bind the original public packets",
        )
        parity = _read(self.root / "reward-parity.json", self.body["reward_parity_sha256"])
        _require(
            parity.get("passed") is True
            and all(
                type(parity.get(k)) is int and parity[k] == v
                for k, v in {"keys": 96, "checked": 1920, "mismatches": 0}.items()
            ),
            "Archived per-draw binary reward parity must pass before model load",
        )
        records = _read(self.root / "teacher-keys.json", self.body["teacher_keys_sha256"])
        _require(
            isinstance(records, dict) and records.keys() == packets.keys(),
            "Require all 96 released TRAIN keys",
        )
        observed: set[str] = set()
        keys = {}
        for phase, expected in self.body["phase_audit_sha256"].items():
            report = _read(self.root / phase / "audit.json", expected)
            rows = report["rows"]
            phase_ids = protocol[f"{phase}_ids"]
            _require(
                report.get("version") == campaign.VERSION
                and report.get("phase") == phase
                and report.get("protocol_sha256") == self.body["protocol_sha256"]
                and report.get("passed") is True
                and report.get("complete") is True
                and report.get("size") == len(rows) == len(phase_ids)
                and set(phase_ids) == rows.keys() <= records.keys()
                and not observed.intersection(rows),
                "Phase audit must cover the exact released TRAIN cases",
            )
            phase_keys_sha = report.get("key_file_sha256")
            _require(_digest(phase_keys_sha), "Phase audit must bind its admitted keys")
            phase_keys = _read(self.root / phase / "teacher-keys.json", phase_keys_sha)
            _require(
                phase_keys == {case: records[case] for case in rows},
                "Phase keys differ from the merged release",
            )
            for case, result in rows.items():
                record = records[case]
                receipts = record["teacher_receipts"]
                answer = record["answer"]
                _require(
                    result.get("decision") == "agreed_correct"
                    and result.get("receipts") == receipts
                    and isinstance(receipts, dict)
                    and set(receipts) == {"gemma", "qwen"}
                    and all(_digest(v) for v in receipts.values())
                    and len(set(receipts.values())) == 2
                    and type(answer) is str,
                    f"Require two bound teacher receipts for {case}",
                )
                polynomial = campaign.normal_output(answer)
                if polynomial is None or operator_final(polynomial) != answer:
                    raise ValueError(f"Noncanonical teacher key for {case}")
                keys[case] = polynomial
            observed.update(rows)
        _require(keys.keys() == packets.keys(), "Audits and released training keys disagree")
        return keys


def _source_binding(spec: dict[str, Any]) -> str:
    # The historical snapshot includes the judge transport, which this student never calls.
    allowed_difference = "src/cmt_rl/judge_ollama_transport.py"
    for name, expected in spec["source_sha256"].items():
        if name != allowed_difference:
            _require(file_sha(REPO / name) == expected, f"Frozen native source changed: {name}")
    return digest(
        {
            "original_source_sha256": spec["source_sha256"],
            "student_runner_sha256": file_sha(Path(__file__)),
            "key_parser_sha256": file_sha(Path(campaign.__file__)),
            "answer_key_contract_sha256": file_sha(REPO / "tools/rlaif/answer_key_rewards.py"),
            "judge_transport_used": False,
        }
    )


def _frozen_plan(spec: dict[str, Any], release: Release) -> dict[str, Any]:
    _require(
        spec["settings"] == native.generation_settings("T14")
        and spec["cap"] == 4096
        and spec["reserve"] == 256
        and spec["enable_thinking"] is False
        and spec["epoch_updates"] == rank.EPOCH_UPDATES
        and spec["groups_per_update"] == spec["draws_per_group"] == 4
        and spec["holdout_draws"] == rank.HOLDOUT_DRAWS
        and spec["gpu_uuids"][GPU_INDEX] == GPU,
        "Frozen T14 sampler, geometry, or GPU1 assignment differs",
    )
    return {
        "version": VERSION,
        "rank": 8,
        "release_sha256": release.sha256,
        "source_sha256": _source_binding(spec),
        "source_protocol_sha256": campaign.SOURCE_SHA,
        "selection_sha256": spec["selection_sha256"],
        "training_packets_sha256": spec["packets_sha256"]["train"],
        "initial_adapter_sha256": spec["initial_adapter_sha256"],
        "key_source": KEY_SOURCE,
        "scheduled_updates": rank.UPDATES,
        "gpu_uuid": GPU,
    }


def _train_inputs(
    release: Release,
) -> tuple[dict[str, Any], Any, Any, dict[str, OperatorPolynomial]]:
    spec, packets, selected = campaign.source_packets()
    schedule = selected["train"]
    groups = rank_protocol.groups_for(selected, "train")  # type: ignore[no-untyped-call]
    _require(
        rank_protocol.packets_for(campaign.SOURCE, spec, groups, "train") == packets,  # type: ignore[no-untyped-call]
        "Live training must consume the original exact closed prompt tokens",
    )
    seen_seeds: set[int] = set()
    for start in range(0, rank.UPDATES, rank.EPOCH_UPDATES):
        cases: set[str] = set()
        for batch in schedule[start : start + rank.EPOCH_UPDATES]:
            _require(
                [row["gpu_index"] for row in batch] == [0, 1, 0, 1]
                and len({row["leakage_group_id"] for row in batch}) == 4,
                "Original distinct K4 order changed",
            )
            for group in batch:
                case = group["example_id"]
                seeds = group["seed_pairs"]
                _require(
                    case not in cases and len(seeds) == 4, "Expected one G4 per case per epoch"
                )
                cases.add(case)
                for pair in seeds:
                    _require(len(pair) == 2, "Expected a prefix/tail seed pair")
                    for seed in pair:
                        _require(
                            type(seed) is int and 0 <= seed < 2**32 and seed not in seen_seeds,
                            "Expected independent frozen B1 seeds",
                        )
                        seen_seeds.add(seed)
        _require(cases == packets.keys(), "Each frozen epoch must cover all 96 TRAIN problems")
    return spec, packets, schedule, release.training_keys(spec, packets)


def preflight(root: Path, pin: str | None = None) -> dict[str, Any]:
    release = Release.load(root, pin)
    spec, _, _, _ = _train_inputs(release)
    return _frozen_plan(spec, release)


def _load_model(out: Path, spec: dict[str, Any], *, trainable: bool) -> Any:
    runtime_profile.interpreter(runtime_profile.parent())
    _require(
        os.environ.get("CUDA_VISIBLE_DEVICES", GPU) == GPU,
        "Expose only the pinned physical GPU1 UUID",
    )
    os.environ.update(
        CUDA_VISIBLE_DEVICES=GPU,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    from tools.student_rlvr_rank import runtime

    loaded = runtime.load(out, GPU_INDEX, REPO / spec["snapshot"], 8, trainable)  # type: ignore[no-untyped-call]
    _require(loaded[3] == spec["initial_adapter_sha256"], "Expected exact seeded zero-B a56")
    return loaded


class AIKeyUpdate(CompleteUpdate):
    def check(self, batch: Batch) -> None:
        _require(
            self.batch_sha256 == batch.persisted_sha256 and len(self.groups) == 4,
            "Complete original K4G4 rewards required",
        )
        for i, group in enumerate(self.groups):
            slots = batch.slots[i * 4 : i * 4 + 4]
            _require(
                group.source == KEY_SOURCE
                and _digest(group.evidence_sha256)
                and group.slot_ids == tuple(row.slot_id for row in slots)
                and len(group.values) == 4
                and all(
                    type(value) is float
                    and value in (0.0, 1.0)
                    and (not row.truncated or value == 0)
                    for row, value in zip(slots, group.values, strict=True)
                ),
                "Invalid binary AI-key reward vector",
            )


def _rewards(
    original: Any, keys: dict[str, OperatorPolynomial], release: Release
) -> tuple[AIKeyUpdate, dict[str, Any]]:
    evidence = original.check()
    proofs = []
    for slot, receipt in zip(original.batch.slots, evidence["slots"], strict=True):
        raw = (original.directory / receipt["raw_file"]).read_bytes()
        _require(sha256(raw) == receipt["raw_sha256"], "Original raw completion changed")
        parsed = campaign.normal_bytes(raw, slot.truncated)
        proofs.append(
            {
                "slot_id": slot.slot_id,
                "case_id": slot.problem_id,
                "raw_sha256": receipt["raw_sha256"],
                "parsed": parsed is not None,
                "reward": float(parsed == keys[slot.problem_id]),
                "release_sha256": release.sha256,
            }
        )
    groups = []
    for offset in range(0, 16, 4):
        rows = proofs[offset : offset + 4]
        groups.append(
            CompleteGroup(
                tuple(row["slot_id"] for row in rows),
                tuple(row["reward"] for row in rows),
                KEY_SOURCE,
                digest(rows),
            )
        )
    rewards = AIKeyUpdate(original.batch.persisted_sha256, tuple(groups))
    rewards.check(original.batch)
    return rewards, {
        "batch_sha256": rewards.batch_sha256,
        "originals_sha256": original.manifest_sha256,
        "teacher_keys_sha256": release.body["teacher_keys_sha256"],
        "rows": proofs,
        "groups": decode_json(canonical([asdict(row) for row in groups])),
    }


def _draw(
    path: Path,
    key: tuple[Any, ...],
    prompt: tuple[int, ...],
    spec: dict[str, Any],
    draw: Callable[..., Any],
) -> tuple[dict[str, Any], tuple[int, ...], bool]:
    if path.exists():
        row = _read(path)
    else:
        observed = reserved.generate(prompt, key[-2], key[-1], spec["cap"], draw)
        row = decode_json(canonical({"key": list(key), "draw": asdict(observed)}))
        reserved.checked(observed, prompt, spec["cap"], spec["settings"])
        _save(path, row)
    return row, *_checked_draw(row, key, prompt, spec)


def _checked_draw(
    row: dict[str, Any], key: tuple[Any, ...], prompt: tuple[int, ...], spec: dict[str, Any]
) -> tuple[tuple[int, ...], bool]:
    _require(
        set(row) == {"key", "draw"}
        and row["key"] == list(key)
        and set(row["draw"]) == {"prefix", "tail"},
        "Rollout receipt does not match the frozen B1 seed pair",
    )
    item = reserved.Draw(tuple(row["draw"]["prefix"]), tuple(row["draw"]["tail"]))
    seq, inserted = reserved.checked(item, prompt, spec["cap"], spec["settings"])
    return cast(tuple[int, ...], seq), bool(inserted)


def _raw(tokenizer: Any, seq: tuple[int, ...], spec: dict[str, Any]) -> bytes:
    evidence = native.completion_ids(list(seq), spec["settings"])
    return cast(
        str,
        tokenizer.decode(
            evidence["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
    ).encode("utf-8")


def _originals(
    folder: Path,
    request: dict[str, Any],
    groups: Any,
    packets: Any,
    spec: dict[str, Any],
    tokenizer: Any,
    draw: Any,
) -> Any:
    from tools.student_rl14b_live.rollouts import Originals
    from tools.student_rlvr_rank import training

    shards = []
    # gpu_index describes the historical slots. All draws execute on this one model on GPU1.
    for logical in (0, 1):
        rows: list[dict[str, Any]] = []
        for key in training.keys(groups, logical):  # type: ignore[no-untyped-call]
            prompt = tuple(packets[key[0]]["prompt_ids"])
            row, _, _ = _draw(
                folder / f"draw-{logical}-{len(rows):02d}.json", key, prompt, spec, draw
            )
            rows.append(row)
        shards.append(dict(**request, gpu_index=logical, draws=rows))
    slots = training.merge(request, groups, packets, shards, spec["settings"])  # type: ignore[no-untyped-call]
    original = folder / "originals"
    if not original.exists():
        with tempfile.TemporaryDirectory(prefix=".decode-", dir=folder) as tmp:
            pending = Path(tmp) / "originals"
            training.originals(pending, request, slots, tokenizer, spec["settings"])  # type: ignore[no-untyped-call]
            _flush(pending)
            os.rename(pending, original)
            _flush(folder)
    path = original / "batch.json"
    batch = training.DirectBatch(
        request["update"], "rlvr", request["policy_sha256"], slots, path, file_sha(path)
    )
    result = Originals(batch, original, file_sha(original / "originals.json"))
    evidence = result.check()
    for row, receipt in zip(slots, evidence["slots"], strict=True):
        _require(
            sha256(_raw(tokenizer, row.completion_ids, spec)) == receipt["raw_sha256"],
            "Original special-token decode changed",
        )
    return result


def _checkpoint(
    path: Path, identity: str, bindings: dict[str, str], index: int, *, payload: bool
) -> dict[str, Any]:
    body = _read(path / "manifest.json", identity)
    _require(
        body.get("version") == "student14b-minimal-state-v1"
        and body["bindings"] == bindings
        and body["position"] == asdict(Position("rlvr", index))
        and set(body["files_sha256"]) == CHECKPOINT_FILES
        and _digest(body["adapter_sha256"])
        and _digest(body["optimizer_sha256"]),
        "Native checkpoint position or binding changed",
    )
    if payload:
        for name, expected in body["files_sha256"].items():
            _require(file_sha(path / name) == expected, f"Checkpoint payload changed: {name}")
    return cast(dict[str, Any], body)


@dataclass(frozen=True)
class Commit:
    path: Path
    marker_sha256: str
    manifest_sha256: str
    adapter_sha256: str
    optimizer_sha256: str
    update: int


def _action_chain(
    actions: Any,
    index: int,
    previous: str,
    manifest: dict[str, Any],
    previous_optimizer: str | None,
) -> None:
    _require(
        [row["kind"] for row in actions] == list(ACTION_ORDER)
        and all(row["update"] == index and row["branch"] == "rlvr" for row in actions)
        and all(
            row["adapter_sha256"] == previous
            and row["optimizer_sha256"] == actions[0]["optimizer_sha256"]
            for row in actions[:4]
        )
        and (previous_optimizer is None or actions[0]["optimizer_sha256"] == previous_optimizer)
        and all(
            row["adapter_sha256"] == manifest["adapter_sha256"]
            and row["optimizer_sha256"] == manifest["optimizer_sha256"]
            for row in actions[4:]
        )
        and actions[0]["optimizer_sha256"] != manifest["optimizer_sha256"],
        "Expected exactly one native AdamW action and a continuous optimizer chain",
    )


def _folder(out: Path, index: int) -> Path:
    return out / f"update-{index:03d}"


def _commit_files() -> set[str]:
    return {
        "request.json",
        "step-claim.json",
        "actions.json",
        "reward.json",
        "objective.json",
        "originals/batch.json",
        "originals/originals.json",
        *(f"draw-{shard}-{i:02d}.json" for shard in (0, 1) for i in range(8)),
        *(f"originals/raw-{i:02d}.bin" for i in range(16)),
    }


def _bindings(out: Path, folder: Path) -> dict[str, str]:
    return {"plan": file_sha(out / "plan.json"), "claim": file_sha(folder / "step-claim.json")}


def _history(out: Path, plan: dict[str, Any]) -> list[Commit]:
    records: list[Commit] = []
    before = plan["initial_adapter_sha256"]
    before_optimizer = None
    while len(records) < rank.UPDATES:
        index = len(records)
        folder = _folder(out, index)
        marker = folder / "commit.json"
        if not marker.exists():
            if any(
                (folder / name).exists() for name in ("step-claim.json", "actions.json", "state")
            ):
                raise ValueError(
                    f"Uncommitted optimizer claim at update {index + 1}; refusing replay"
                )
            break
        marker_sha = file_sha(marker)
        row = _read(marker, marker_sha)
        _require(
            row["update"] == index + 1 and row["before"] == before,
            "Checkpoint history is out of order",
        )
        _require(
            set(row["files_sha256"]) == _commit_files()
            and all(file_sha(folder / name) == sha for name, sha in row["files_sha256"].items()),
            "Committed update evidence changed",
        )
        claim = _read(folder / "step-claim.json", row["files_sha256"]["step-claim.json"])
        _require(
            claim
            == {
                "update": index,
                "policy_sha256": before,
                "originals_sha256": row["files_sha256"]["originals/originals.json"],
                "reward_sha256": row["files_sha256"]["reward.json"],
            },
            "Native optimizer claim binding changed",
        )
        path = folder / "state"
        manifest = _checkpoint(
            path, row["manifest_sha256"], _bindings(out, folder), index + 1, payload=False
        )
        actions = _read(folder / "actions.json", row["files_sha256"]["actions.json"])
        _action_chain(actions, index, before, manifest, before_optimizer)
        before, before_optimizer = manifest["adapter_sha256"], manifest["optimizer_sha256"]
        records.append(
            Commit(path, marker_sha, row["manifest_sha256"], before, before_optimizer, index + 1)
        )
    allowed = {_folder(out, i).name for i in range(min(len(records) + 1, rank.UPDATES))}
    _require(
        all(path.name in allowed for path in out.glob("update-*")), "Out-of-order update evidence"
    )
    return records


def _optimizer_position(opt: Any, position: int) -> None:
    states = opt.state_dict()
    if position == 0:
        _require(not states["state"], "Expected a fresh native AdamW")
    else:
        expected = {p for group in states["param_groups"] for p in group["params"]}
        _require(
            bool(expected)
            and states["state"].keys() == expected
            and all(entry["step"].item() == position for entry in states["state"].values()),
            "AdamW counters do not match the committed update",
        )


def _commit(
    out: Path,
    folder: Path,
    owner: Any,
    original: Any,
    rewards: AIKeyUpdate,
    evidence: dict[str, Any],
) -> Commit:
    from tools.student_rl14b import state, update

    _confirm(folder / "reward.json", evidence)
    batch = original.batch
    index = owner.position.next_update
    claim = folder / "step-claim.json"
    before_optimizer = state.optimizer_hash(owner.optimizer)
    owner.deadline.check("before-backward")
    owner.model.train()
    owner.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    owner.model.config.use_cache = False

    def claim_step(opt: Any, args: Any, kwargs: Any) -> None:
        owner.deadline.check("immediately-before-AdamW")
        _save(
            claim,
            {
                "update": index,
                "policy_sha256": batch.policy_sha256,
                "originals_sha256": original.manifest_sha256,
                "reward_sha256": file_sha(folder / "reward.json"),
            },
        )

    actions: list[dict[str, Any]] = []
    handle = owner.optimizer.register_step_pre_hook(claim_step)
    try:
        objective = update.apply_update(
            owner.model,
            owner.optimizer,
            batch,
            rewards,
            owner.position,
            GuardedBackend(owner.backend, owner.deadline),
            actions=actions,
        )
    finally:
        handle.remove()
        if claim.exists():
            _save(folder / "actions.json", actions)
    _require(
        claim.exists() and owner.position == Position("rlvr", index + 1),
        "Expected one claimed native update",
    )
    _optimizer_position(owner.optimizer, index + 1)
    bindings = _bindings(out, folder)
    path = folder / "state"
    manifest = state.save(path, owner.model, owner.optimizer, owner.position, bindings)
    _action_chain(actions, index, batch.policy_sha256, manifest, before_optimizer)
    if index == 0:
        import torch

        fresh = update.optimizer(owner.model)
        _optimizer_position(fresh, 0)
        # Disturb one live weight so the smoke verifies copying from the saved payload.
        with torch.no_grad():
            param = fresh.param_groups[0]["params"][0].view(-1)
            param[0] = 1.0 if param[0].item() == 0.0 else 0.0
        _require(
            state.adapter_hash(owner.model) != manifest["adapter_sha256"],
            "Expected a changed smoke reload probe",
        )
        restored = state.load(path, owner.model, fresh, bindings)
        _optimizer_position(fresh, 1)
        _require(
            restored == owner.position
            and state.adapter_hash(owner.model) == manifest["adapter_sha256"]
            and state.optimizer_hash(fresh) == manifest["optimizer_sha256"],
            "First update failed exact native reload",
        )
        owner.optimizer = fresh
    _save(
        folder / "objective.json",
        {
            "native": asdict(objective),
            "first_update_reload_verified": index == 0,
            "rewards": [sum(g.values) for g in rewards.groups],
        },
    )
    for entry in path.iterdir():
        _flush(entry)
    _flush(path)
    _flush(folder)
    manifest_sha = file_sha(path / "manifest.json")
    marker = folder / "commit.json"
    _save(
        marker,
        {
            "update": index + 1,
            "before": batch.policy_sha256,
            "manifest_sha256": manifest_sha,
            "files_sha256": {name: file_sha(folder / name) for name in _commit_files()},
        },
    )
    return Commit(
        path,
        file_sha(marker),
        manifest_sha,
        manifest["adapter_sha256"],
        manifest["optimizer_sha256"],
        index + 1,
    )


def _final(out: Path, committed: list[Commit]) -> dict[str, Any]:
    _require(len(committed) == rank.UPDATES, "Holdout capture requires the fixed final step 120")
    last = committed[-1]
    return {
        "version": VERSION,
        "rank": 8,
        "optimizer_updates": rank.UPDATES,
        "plan_sha256": file_sha(out / "plan.json"),
        "commit_sha256": [row.marker_sha256 for row in committed],
        "final_manifest_sha256": last.manifest_sha256,
        "final_adapter_sha256": last.adapter_sha256,
    }


def train(
    root: Path, pin: str | None = None, *, resume: bool = False, smoke: bool = False
) -> dict[str, Any]:
    release = Release.load(root, pin)
    spec, packets, schedule, keys = _train_inputs(release)
    plan = _frozen_plan(spec, release)
    out = release.root / TRAIN_DIR
    with _locked(out), _locked(release.root / ".bosonic-student-gpu1"):
        _require(
            (out / "plan.json").exists() == resume, "Use --resume for established student output"
        )
        _confirm(out / "plan.json", plan)
        committed = _history(out, plan)
        if len(committed) == rank.UPDATES:
            final = _final(out, committed)
            _confirm(out / "final.json", final)
            return final
        if smoke and committed:
            return {"status": "smoke_complete", "optimizer_updates": len(committed)}

        from tools.student_rl14b import state
        from tools.student_rlvr_rank import training

        deadline = Deadline(rank.TRAIN_SOFT)
        launch = Path(tempfile.mkdtemp(prefix="launch-", dir=out))
        torch, model, tokenizer, initial = _load_model(launch, spec, trainable=True)
        deadline.check("after-model-load")
        points: list[dict[str, Any]] = []

        def memory(name: str) -> None:
            native.checkpoint(torch, launch, name, points)

        memory("loaded")
        owner = training.owner_for(  # type: ignore[no-untyped-call]
            model, deadline, {}, lambda: memory(f"backward-{len(points):05d}")
        )
        _optimizer_position(owner.optimizer, 0)
        expected = initial
        if committed:
            last = committed[-1]
            bindings = _bindings(out, last.path.parent)
            _checkpoint(last.path, last.manifest_sha256, bindings, last.update, payload=True)
            owner.position = state.load(last.path, model, owner.optimizer, bindings)
            _require(
                owner.position == Position("rlvr", last.update)
                and state.optimizer_hash(owner.optimizer) == last.optimizer_sha256,
                "Exact optimizer resume failed",
            )
            _optimizer_position(owner.optimizer, last.update)
            expected = last.adapter_sha256
        end = 1 if smoke else rank.UPDATES
        draw = pairing.hf_draw(torch, model, lambda: deadline.check("on-policy-rollout"))
        for index in range(len(committed), end):
            deadline.begin_update()
            _require(
                state.adapter_hash(model) == expected,
                "Generation policy differs from committed LoRA",
            )
            folder = _folder(out, index)
            _mkdir(folder)
            request = {"update": index, "policy_sha256": expected}
            _confirm(folder / "request.json", request)
            model.eval()
            model.gradient_checkpointing_disable()
            original = _originals(folder, request, schedule[index], packets, spec, tokenizer, draw)
            _require(state.adapter_hash(model) == expected, "On-policy generation changed LoRA")
            memory(f"rollout-{index:03d}")
            rewards, evidence = _rewards(original, keys, release)
            commit = _commit(out, folder, owner, original, rewards, evidence)
            committed.append(commit)
            expected = commit.adapter_sha256
            deadline.finished_update()
            print(f"Committed bosonic rank-8 step {index + 1}/{rank.UPDATES}", flush=True)
        if smoke:
            return {
                "status": "smoke_complete",
                "optimizer_updates": 1,
                "checkpoint_manifest_sha256": committed[0].manifest_sha256,
            }
        final = _final(out, committed)
        _confirm(out / "final.json", final)
        return final


def _holdout_inputs(release: Release) -> tuple[dict[str, Any], Any, Any, dict[str, Any], Commit]:
    spec = _read(campaign.SOURCE / "protocol.json", campaign.SOURCE_SHA)
    selection = _read(campaign.SOURCE / "selection.json", spec["selection_sha256"])
    groups = selection["holdout"]
    _require(
        len(groups) == rank.HOLDOUT
        and len({g["example_id"] for g in groups}) == rank.HOLDOUT
        and all(len(g["seed_pairs"]) == rank.HOLDOUT_DRAWS for g in groups),
        "Expected the frozen 32 × 8 holdout",
    )
    packets = rank_protocol.packets_for(campaign.SOURCE, spec, groups, "holdout")  # type: ignore[no-untyped-call]
    plan = _frozen_plan(spec, release)
    train_out = release.root / TRAIN_DIR
    _require(
        _read(train_out / "plan.json") == plan, "Final capture must use the exact training plan"
    )
    history = _history(train_out, plan)
    final = _final(train_out, history)
    _require(_read(train_out / "final.json") == final, "Final rank-8 selection changed")
    last = history[-1]
    _checkpoint(
        last.path,
        last.manifest_sha256,
        _bindings(train_out, last.path.parent),
        last.update,
        payload=True,
    )
    capture_plan = {
        "version": VERSION,
        "rank": 8,
        "release_sha256": release.sha256,
        "final_sha256": file_sha(train_out / "final.json"),
        "adapter_sha256": last.adapter_sha256,
        "selection_sha256": plan["selection_sha256"],
        "holdout_packets_sha256": spec["packets_sha256"]["holdout"],
        "baseline": BASELINE,
        "gpu_uuid": GPU,
    }
    return spec, groups, packets, capture_plan, last


def _baseline(
    spec: dict[str, Any], groups: Any, packets: Any
) -> dict[tuple[str, int], tuple[tuple[int, ...], bool]]:
    from tools.student_rlvr_rank import evaluation

    common = evaluation.pins(  # type: ignore[no-untyped-call]
        campaign.SOURCE / "eval-a56.approved.json", "eval-a56", spec["initial_adapter_sha256"]
    )
    return cast(
        dict[tuple[str, int], tuple[tuple[int, ...], bool]],
        evaluation.verify(campaign.SOURCE, common, BASELINE, groups, packets, spec["settings"]),  # type: ignore[no-untyped-call]
    )


def _holdout_slots(groups: Any) -> Iterator[tuple[str, int, int, int]]:
    for group in groups:
        for i, (seed, tail) in enumerate(group["seed_pairs"]):
            yield group["example_id"], i, seed, tail


def _read_capture(
    out: Path, spec: dict[str, Any], groups: Any, packets: Any, plan: dict[str, Any]
) -> tuple[dict[str, Any], dict[tuple[str, int], tuple[tuple[int, ...], bool]]]:
    result = _read(out / "complete.json")
    keys = list(_holdout_slots(groups))
    draw_names = [f"draw-{i:03d}.json" for i in range(len(keys))]
    raw_names = [f"raw-{i:03d}.bin" for i in range(len(keys))]
    _require(
        _read(out / "plan.json") == plan
        and result
        == {
            "plan": plan,
            "draws": result["draws"],
            "decoded": result["decoded"],
            "optimizer_steps": 0,
            "backwards": 0,
            "decode_rule": "t7_decode_semantics_addendum_v3",
        }
        and result["draws"].keys()
        == set(draw_names)
        == {path.name for path in out.glob("draw-*.json")}
        and result["decoded"].keys()
        == set(raw_names)
        == {path.name for path in out.glob("raw-*.bin")},
        "Final adapter holdout evidence is incomplete or foreign",
    )
    merged = {}
    for key, draw_name, raw_name in zip(keys, draw_names, raw_names, strict=True):
        row = _read(out / draw_name, result["draws"][draw_name])
        eid, i, *_ = key
        prompt = tuple(packets[eid]["prompt_ids"])
        merged[eid, i] = _checked_draw(row, key, prompt, spec)
        _require(
            file_sha(out / raw_name) == result["decoded"][raw_name],
            "Raw holdout completion changed",
        )
    return result, merged


def capture(root: Path, pin: str | None = None, *, resume: bool = False) -> dict[str, Any]:
    release = Release.load(root, pin)
    spec, groups, packets, plan, last = _holdout_inputs(release)
    baseline = _baseline(spec, groups, packets)
    _require(
        baseline.keys() == {(eid, i) for eid, i, *_ in _holdout_slots(groups)},
        "Original a56 and adapter holdout slots must match",
    )
    out = release.root / CAPTURE_DIR
    with _locked(out), _locked(release.root / ".bosonic-student-gpu1"):
        _require(
            (out / "plan.json").exists() == resume, "Use --resume for established capture output"
        )
        _confirm(out / "plan.json", plan)
        if (out / "complete.json").exists():
            return _read_capture(out, spec, groups, packets, plan)[0]

        from tools.student_rl14b.state import adapter_hash
        from tools.student_rl14b_eval.adapter import copy_frozen_adapter

        launch = Path(tempfile.mkdtemp(prefix="launch-", dir=out))
        deadline = Deadline(spec["eval_soft_seconds"])
        torch, model, tokenizer, _ = _load_model(launch, spec, trainable=False)
        deadline.check("after-model-load")
        copy_frozen_adapter(model, last.path / "adapter.safetensors", last.adapter_sha256)
        model.eval()
        model.gradient_checkpointing_disable()
        points: list[dict[str, Any]] = []
        native.checkpoint(torch, launch, "loaded", points)
        draw = pairing.hf_draw(torch, model, lambda: deadline.check("holdout-rollout"))
        hashes = {}
        decoded = {}
        for i, key in enumerate(_holdout_slots(groups)):
            path = out / f"draw-{i:03d}.json"
            prompt = tuple(packets[key[0]]["prompt_ids"])
            _, seq, _ = _draw(path, key, prompt, spec, draw)
            raw = _raw(tokenizer, seq, spec)
            output = out / f"raw-{i:03d}.bin"
            if output.exists():
                _require(
                    output.read_bytes() == raw, "Saved raw holdout completion differs from tokens"
                )
            else:
                _publish(output, raw)
            hashes[path.name] = file_sha(path)
            decoded[output.name] = sha256(raw)
            if (i + 1) % rank.HOLDOUT_DRAWS == 0:
                native.checkpoint(torch, launch, f"generated-{i + 1:03d}", points)
                print(
                    f"Captured bosonic rank-8 holdout draw {i + 1}/"
                    f"{rank.HOLDOUT * rank.HOLDOUT_DRAWS}",
                    flush=True,
                )
        _require(adapter_hash(model) == last.adapter_sha256, "Holdout sampling changed LoRA")
        result = {
            "plan": plan,
            "draws": hashes,
            "decoded": decoded,
            "optimizer_steps": 0,
            "backwards": 0,
            "decode_rule": "t7_decode_semantics_addendum_v3",
        }
        _save(out / "complete.json", result)
        return result


def paired_sequences(
    root: Path, pin: str | None = None
) -> dict[str, dict[tuple[str, int], tuple[tuple[int, ...], bool]]]:
    """Return verified `(tokens, inserted_close)` rows for the offline exact scorer."""
    release = Release.load(root, pin)
    spec, groups, packets, plan, _ = _holdout_inputs(release)
    _, trained = _read_capture(release.root / CAPTURE_DIR, spec, groups, packets, plan)
    baseline = _baseline(spec, groups, packets)
    _require(trained.keys() == baseline.keys(), "Paired holdout slots differ")
    return {"eval-a56": baseline, "eval-r8": trained}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("preflight", "smoke", "train", "capture", "verify-capture"):
        stage = commands.add_parser(name)
        stage.add_argument("root", type=Path)
        stage.add_argument("--release-sha256")
        if name in ("smoke", "train", "capture"):
            stage.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action in ("train", "smoke"):
        result = train(
            args.root, args.release_sha256, resume=args.resume, smoke=args.action == "smoke"
        )
    elif args.action == "capture":
        manifest = capture(args.root, args.release_sha256, resume=args.resume)
        result = {
            "captured": len(manifest["draws"]),
            "policy_sha256": manifest["plan"]["adapter_sha256"],
        }
    elif args.action == "verify-capture":
        result = {
            arm: len(rows) for arm, rows in paired_sequences(args.root, args.release_sha256).items()
        }
    else:
        result = preflight(args.root, args.release_sha256)
    print(result, flush=True)


if __name__ == "__main__":
    main()
