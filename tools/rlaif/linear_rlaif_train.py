"""Native rank-8 K4G4 training and held-out capture for full-vector Ax=b."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from fractions import Fraction
from importlib import import_module
from pathlib import Path
from typing import Any

from tools.rlaif import bosonic_reproduction_student as evidence
from tools.rlaif import totto_qualification as qualification
from tools.student_feasibility import runtime_14b_r3 as native
from tools.student_rl14b.contracts import Batch, Position, Slot, canonical, digest, file_sha
from tools.student_rl14b.rewards import CompleteGroup, CompleteUpdate
from tools.student_rollout_screen import pairing
from tools.student_rollout_screen import protocol as runtime_profile

VERSION = "linear-rlaif-train-v1"
ARMS = ("rlaif", "format")
K = G = 4
RANK = 8
DEFAULT_CAP = 160
DEFAULT_SEED = 8027
Record = dict[str, Any]
Draw = Callable[[tuple[int, ...], int, int], tuple[int, ...]]


def _linear() -> Any:
    return import_module("tools.rlaif.linear_rlaif")


def _read(path: Path, pin: str) -> Any:
    if not evidence._digest(pin):
        raise ValueError("Expected an explicit SHA-256")
    return evidence._read(path.resolve(strict=True), pin)


def _public(path: Path, pin: str) -> list[Record]:
    rows = _read(path, pin)
    required = {"case_id", "band", "prompt"}
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty public JSON array")
    if any(
        not isinstance(row, dict)
        or row.keys() != required
        or type(row["band"]) is not int
        or any(
            not isinstance(row[key], str) or not row[key].strip() for key in ("case_id", "prompt")
        )
        for row in rows
    ):
        raise ValueError("Expected public rows with case_id, integer band, and prompt")
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate public case ID")
    return rows


def _approval(args: argparse.Namespace, rows: list[Record]) -> tuple[list[Record], Record]:
    screen = _read(args.screen, args.screen_sha256)
    teacher = _linear()
    profile = teacher.profile(args.judge, strategy=args.strategy)
    if (
        not evidence._digest(args.judge_profile_sha256)
        or digest(profile) != args.judge_profile_sha256
    ):
        raise ValueError("The selected judge profile does not match its pin")
    if (
        screen.get("approved") is not True
        or screen.get("train_input_sha256") != args.input_sha256
        or screen.get("judge_profile_sha256") != args.judge_profile_sha256
    ):
        raise ValueError("The pinned screen did not approve this training input and judge")
    if screen.get("prefill_vector", False) is not args.prefill_vector:
        raise ValueError("The pinned screen did not approve this vector prefill mode")
    protocol = screen.get("protocol", {})
    if "data_source_sha256" in protocol and protocol["data_source_sha256"] != file_sha(
        Path(teacher.__file__)
    ):
        raise ValueError("The judge implementation changed since the approved screen")
    band = screen.get("chosen_band")
    if band is not None and type(band) is not int:
        raise ValueError("Approved band must be an integer")
    selected = [row for row in rows if band is None or row["band"] == band]
    if len(selected) < K:
        raise ValueError("Need at least four distinct approved training cases")
    return selected, profile


def _prompt_ids(tokenizer: Any, prompt: str, *, prefill_vector: bool = False) -> tuple[int, ...]:
    ids = tuple(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    if not ids or any(type(token) is not int or not 0 <= token < 151936 for token in ids):
        raise ValueError("Invalid T14 prompt tokens")
    if prefill_vector:
        prefix = tuple(tokenizer.encode("[", add_special_tokens=False))
        if not prefix or any(
            type(token) is not int or not 0 <= token < 151936 or token in pairing.EOS
            for token in prefix
        ):
            raise ValueError("Invalid vector prefill tokens")
        ids += prefix
    return ids


def _draw_receipt(
    tokenizer: Any,
    draw: Draw,
    prompt: tuple[int, ...],
    cap: int,
    seed: int,
    *,
    prefill_vector: bool = False,
) -> Record:
    tokens = draw(prompt, cap, seed)
    pairing.checked(tokens, cap)
    ended = tokens[-1] in pairing.EOS
    decoded = tokenizer.decode(
        list(tokens[:-1] if ended else tokens),
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    return {
        "tokens": list(tokens),
        "candidate": (("[" if prefill_vector else "") + decoded).strip(),
        "decoded": decoded,
        "truncated": not ended,
        "seed": seed,
    }


@dataclass(frozen=True)
class LinearSlot(Slot):
    cap: int
    decoded: str
    candidate: str

    def training_ids(self) -> tuple[tuple[int, ...], tuple[bool, ...]]:
        tokens = self.completion_ids
        pairing.checked(tokens, self.cap)
        if self.truncated != (tokens[-1] not in pairing.EOS):
            raise ValueError("Truncation must reflect native EOS")
        if not self.prompt_ids or any(
            type(token) is not int or not 0 <= token < 151936 for token in self.prompt_ids
        ):
            raise ValueError("Invalid persisted prompt IDs")
        return tokens, (True,) * len(tokens)


@dataclass(frozen=True)
class LinearBatch(Batch):
    slots: tuple[LinearSlot, ...]
    attempt: int

    def body(self) -> Record:
        return {
            "attempt": self.attempt,
            "update": self.update,
            "branch": self.branch,
            "policy_sha256": self.policy_sha256,
            "slots": [asdict(slot) for slot in self.slots],
        }

    def check(self) -> None:
        if (
            self.branch not in ARMS
            or self.update < 0
            or self.attempt < 0
            or len(self.slots) != K * G
            or not evidence._digest(self.policy_sha256)
        ):
            raise ValueError("Invalid K4G4 batch")
        if any(
            len({getattr(slot, key) for slot in self.slots}) != K * G
            for key in ("slot_id", "request_id")
        ):
            raise ValueError("Duplicate original slot")
        if canonical(evidence._read(self.persisted, self.persisted_sha256)) != canonical(
            self.body()
        ):
            raise ValueError("Original rollout evidence changed")
        groups = set()
        for start in range(0, K * G, G):
            group = self.slots[start : start + G]
            if [slot.sample for slot in group] != list(range(G)) or len(
                {(slot.group_id, slot.problem_id, slot.prompt_ids, slot.cap) for slot in group}
            ) != 1:
                raise ValueError("Malformed original G4 group")
            groups.add(group[0].group_id)
            for slot in group:
                slot.training_ids()
        if len(groups) != K:
            raise ValueError("Expected four distinct public groups")


@dataclass(frozen=True)
class LinearRewards(CompleteUpdate):
    teacher_slot_ids: frozenset[str] = frozenset()

    def check(self, batch: Batch) -> None:
        provenance = "teacher_binary" if batch.branch == "rlaif" else "format_only"
        if self.batch_sha256 != batch.persisted_sha256 or len(self.groups) != K:
            raise ValueError("Complete original rewards are required")
        mixed = False
        for i, group in enumerate(self.groups):
            slots = batch.slots[i * G : (i + 1) * G]
            if (
                group.source != provenance
                or group.slot_ids != tuple(slot.slot_id for slot in slots)
                or len(group.values) != G
                or any(
                    value not in (0.0, 1.0) or (slot.truncated and value != 0.0)
                    for slot, value in zip(slots, group.values, strict=True)
                )
            ):
                raise ValueError("Wrong reward provenance, order, or value")
            qualifying = {
                value
                for slot, value in zip(slots, group.values, strict=True)
                if batch.branch == "format" or slot.slot_id in self.teacher_slot_ids
            }
            mixed |= len(qualifying) > 1
        if not mixed:
            raise ValueError("A batch without a mixed qualifying group cannot reach AdamW")


def _schedule(rows: list[Record], seed: int, attempt: int) -> list[Record]:
    epoch, batch = divmod(attempt, len(rows) // K)
    order = sorted(rows, key=lambda row: digest([VERSION, "schedule", seed, epoch, row["case_id"]]))
    return order[batch * K : (batch + 1) * K]


def _capture(
    path: Path,
    attempts: int,
    position: Position,
    policy_sha: str,
    cases: list[Record],
    tokenizer: Any,
    draw: Draw,
    cap: int,
    seed: int,
    *,
    prefill_vector: bool = False,
) -> LinearBatch:
    slots = []
    for case in cases:
        case_id = case["case_id"]
        prompt = _prompt_ids(tokenizer, case["prompt"], prefill_vector=prefill_vector)
        for sample in range(G):
            slot_id = digest([VERSION, "slot", seed, attempts, case_id, sample])
            derived = int(slot_id[:8], 16)
            capture = _draw_receipt(
                tokenizer, draw, prompt, cap, derived, prefill_vector=prefill_vector
            )
            slots.append(
                LinearSlot(
                    slot_id,
                    case_id,
                    "linear",
                    sample,
                    case_id,
                    digest([slot_id, policy_sha]),
                    prompt,
                    tuple(capture["tokens"]),
                    capture["truncated"],
                    derived,
                    cap,
                    capture["decoded"],
                    capture["candidate"],
                )
            )
    provisional = LinearBatch(
        position.next_update, position.branch, policy_sha, tuple(slots), path, "", attempts
    )
    evidence._save(path, provisional.body())
    batch = LinearBatch(
        position.next_update,
        position.branch,
        policy_sha,
        tuple(slots),
        path,
        file_sha(path),
        attempts,
    )
    batch.check()
    return batch


def _parsed(candidate: str) -> Any:
    if not isinstance(candidate, str) or len(candidate.strip().splitlines()) != 1:
        return None
    try:
        vector = _linear().parse_vector(candidate)
    except (ValueError, TypeError, ArithmeticError):
        return None
    return vector if isinstance(vector, (tuple, list)) and len(vector) == 4 else None


def format_grade(candidate: str, *, truncated: bool = False) -> bool:
    """Only parseability of a complete full vector, with no access to source or answer."""
    if truncated:
        return False
    return _parsed(candidate) is not None


def _rewards(
    path: Path,
    batch: LinearBatch,
    cases: list[Record],
    profile: Record,
) -> tuple[LinearRewards | None, str]:
    batch.check()
    prompts = {case["case_id"]: case["prompt"] for case in cases}
    results = []
    provenance = "teacher_binary" if batch.branch == "rlaif" else "format_only"
    teacher_slot_ids: set[str] = set()
    for slot in batch.slots:
        teacher_candidate = None
        source = provenance
        if batch.branch == "format":
            reward = float(format_grade(slot.candidate, truncated=slot.truncated))
            result = {"parseable_complete_vector": bool(reward)}
        else:
            vector = None if slot.truncated else _parsed(slot.candidate)
            if vector is None:
                reward = 0.0
                source = "response_contract_zero"
                result = {"reason": "truncated" if slot.truncated else "unparseable"}
            else:
                teacher_candidate = _linear().vector_text(vector)
                try:
                    result = _linear().judge_one(
                        profile, prompts[slot.problem_id], teacher_candidate, slot.seed
                    )
                except OSError as error:
                    result = {"verdict": None, "error": type(error).__name__}
                verdict = result.get("verdict")
                available = verdict in ("pass", "fail") and result.get("error") is None
                reward = float(verdict == "pass") if available else None
                if available:
                    teacher_slot_ids.add(slot.slot_id)
        results.append(
            {
                "slot_id": slot.slot_id,
                "request_id": slot.request_id,
                "reward": reward,
                "provenance": source,
                "teacher_called": teacher_candidate is not None,
                "teacher_candidate": teacher_candidate,
                "result": result,
            }
        )
        if reward is None:
            break
    groups = [results[start : start + G] for start in range(0, len(results), G)]
    mixed_teacher_groups = sum(
        {row["reward"] for row in group if row["slot_id"] in teacher_slot_ids} == {0.0, 1.0}
        for group in groups
    )
    evidence._save(
        path,
        {
            "originals_sha256": batch.persisted_sha256,
            "provenance": provenance,
            "results": results,
            "expected_count": K * G,
            "mixed_teacher_groups": mixed_teacher_groups,
        },
    )
    if len(results) != K * G or any(row["reward"] is None for row in results):
        return None, "transport_failure"
    mixed = (
        mixed_teacher_groups
        if batch.branch == "rlaif"
        else any(len({row["reward"] for row in group}) > 1 for group in groups)
    )
    if not mixed:
        return None, "constant"
    complete_groups = tuple(
        CompleteGroup(
            tuple(row["slot_id"] for row in group),
            tuple(row["reward"] for row in group),
            provenance,
            digest(group),
        )
        for group in groups
    )
    reward_batch = LinearRewards(
        batch.persisted_sha256, complete_groups, frozenset(teacher_slot_ids)
    )
    reward_batch.check(batch)
    return reward_batch, "ready"


@dataclass
class Progress:
    attempt: int
    updates: int
    policy_sha256: str
    previous_receipt: str | None = None
    checkpoint: Path | None = None
    checkpoint_sha256: str | None = None


def _start(progress: Progress, run_sha: str) -> Record:
    return {
        "attempt": progress.attempt,
        "update": progress.updates,
        "policy_sha256": progress.policy_sha256,
        "previous_receipt_sha256": progress.previous_receipt,
        "run_manifest_sha256": run_sha,
    }


def _finish(
    folder: Path,
    status: str,
    **fields: Any,
) -> Record:
    record = {"status": status, "start_sha256": file_sha(folder / "start.json"), **fields}
    evidence._save(folder / "receipt.json", record)
    return record


def _advance(
    progress: Progress,
    folder: Path,
    receipt: Record,
    run_sha: str,
    arm: str,
) -> None:
    if receipt["start_sha256"] != file_sha(folder / "start.json"):
        raise ValueError("Attempt receipt points to a different start")
    status = receipt["status"]
    if status == "committed":
        checkpoint = folder / "checkpoint"
        pin = receipt["checkpoint_manifest_sha256"]
        manifest = _read(checkpoint / "manifest.json", pin)
        if (
            manifest["version"] != "student14b-minimal-state-v1"
            or manifest["bindings"]["run_manifest_sha256"] != run_sha
            or manifest["bindings"]["start_sha256"] != receipt["start_sha256"]
            or manifest["position"] != {"branch": arm, "next_update": progress.updates + 1}
            or manifest["adapter_sha256"] != receipt["adapter_sha256"]
            or manifest["optimizer_sha256"] != receipt["optimizer_sha256"]
        ):
            raise ValueError("Committed checkpoint identity or optimizer position mismatch")
        for name, binding in (
            ("originals.json", "originals_sha256"),
            ("rewards.json", "rewards_sha256"),
        ):
            if file_sha(folder / name) != manifest["bindings"][binding]:
                raise ValueError("Committed training evidence changed")
        if (
            evidence._read(folder / "step-claim.json") != manifest["bindings"]
            or file_sha(folder / "actions.json") != receipt["actions_sha256"]
        ):
            raise ValueError("Committed AdamW evidence changed")
        progress.updates += 1
        progress.policy_sha256 = manifest["adapter_sha256"]
        progress.checkpoint = checkpoint
        progress.checkpoint_sha256 = pin
    elif status not in {"constant", "transport_failure", "interrupted", "error"}:
        raise ValueError("Unknown attempt state")
    progress.attempt += 1
    progress.previous_receipt = file_sha(folder / "receipt.json")


def _history(out: Path, run_sha: str, initial: str, arm: str) -> Progress:
    progress = Progress(0, 0, initial)
    folders = sorted(out.glob("attempt-*"))
    for index, folder in enumerate(folders):
        if not folder.is_dir() or folder.name != f"attempt-{index:08d}":
            raise ValueError("Attempt history has a gap or an unexpected artifact")
        start = folder / "start.json"
        receipt = folder / "receipt.json"
        last = index == len(folders) - 1
        if not start.exists() and last and not receipt.exists() and not any(folder.iterdir()):
            evidence._save(start, _start(progress, run_sha))
        if evidence._read(start) != _start(progress, run_sha):
            raise ValueError("Attempt history changed since the previous checkpoint")
        if not receipt.exists():
            if not last:
                raise ValueError("Only the last attempt may be interrupted")
            _finish(folder, "interrupted", step_claimed=(folder / "step-claim.json").exists())
        _advance(progress, folder, evidence._read(receipt), run_sha, arm)
    return progress


def _optimizer_position(opt: Any, expected: int) -> None:
    opt_state = opt.state_dict()
    states = opt_state["state"]
    params = {p for group in opt_state["param_groups"] for p in group["params"]}
    if expected == 0:
        valid = not states
    else:
        valid = states.keys() == params and all(
            entry["step"].item() == expected for entry in states.values()
        )
    if not valid:
        raise ValueError("AdamW counters do not match the published update")


def _commit(
    folder: Path,
    run_sha: str,
    model: Any,
    opt: Any,
    position: Position,
    backend: Any,
    batch: LinearBatch,
    reward_batch: LinearRewards,
) -> Record:
    from tools.student_rl14b import state, update

    bindings = {
        "run_manifest_sha256": run_sha,
        "start_sha256": file_sha(folder / "start.json"),
        "originals_sha256": batch.persisted_sha256,
        "rewards_sha256": file_sha(folder / "rewards.json"),
    }
    actions: list[Record] = []
    hook = opt.register_step_pre_hook(
        lambda *_: evidence._save(folder / "step-claim.json", bindings)
    )
    try:
        report = update.apply_update(
            model, opt, batch, reward_batch, position, backend, actions=actions
        )
    finally:
        hook.remove()
        evidence._save(folder / "actions.json", actions)
    if (
        sum(row["kind"] == "AdamW_step" for row in actions) != 1
        or position.next_update != batch.update + 1
    ):
        raise ValueError("Expected one verified optimizer step")
    _optimizer_position(opt, position.next_update)
    checkpoint = folder / "checkpoint"
    snapshot = state.save(checkpoint, model, opt, position, bindings)
    for path in checkpoint.iterdir():
        evidence._flush(path)
    evidence._flush(checkpoint)
    evidence._flush(folder)
    return _finish(
        folder,
        "committed",
        checkpoint_manifest_sha256=file_sha(checkpoint / "manifest.json"),
        adapter_sha256=snapshot["adapter_sha256"],
        optimizer_sha256=snapshot["optimizer_sha256"],
        actions_sha256=file_sha(folder / "actions.json"),
        report=asdict(report),
    )


def _runtime(out: Path, gpu: int, trainable: bool) -> tuple[Any, Any, Any, str]:
    from tools.student_rlvr_rank import runtime

    out.mkdir()
    snapshot = qualification.local.REPO / runtime_profile.parent()["snapshot"]
    return runtime.load(out, gpu, snapshot, RANK, trainable)


def _budget_receipt(out: Path, run_sha: str, progress: Progress, updates: int) -> None:
    manifest = _read(out / "manifest.json", run_sha)
    evidence._confirm(
        out / "receipt.json",
        {
            "status": "complete" if progress.updates == updates else "attempt_budget_exhausted",
            "arm": manifest["arm"],
            "attempts": progress.attempt,
            "optimizer_commits": progress.updates,
            "run_manifest_sha256": run_sha,
            "last_attempt_receipt_sha256": progress.previous_receipt,
            "checkpoint": str(progress.checkpoint.relative_to(out))
            if progress.checkpoint
            else None,
            "checkpoint_manifest_sha256": progress.checkpoint_sha256,
            "adapter_sha256": progress.policy_sha256,
        },
    )


def _run_attempts(
    args: argparse.Namespace,
    rows: list[Record],
    profile: Record,
    run_sha: str,
    progress: Progress,
    torch: Any,
    model: Any,
    tokenizer: Any,
    initial: str,
) -> None:
    from tools.student_rl14b import state, update

    if state.adapter_hash(model) != initial:
        raise ValueError("Pinned runtime returned the wrong initial adapter")
    opt = update.optimizer(model)
    position = Position(args.arm)
    if progress.checkpoint is not None:
        checkpoint = progress.checkpoint
        snapshot = _read(checkpoint / "manifest.json", progress.checkpoint_sha256)
        position = state.load(checkpoint, model, opt, snapshot["bindings"])
    else:
        torch.manual_seed(args.seed)
    if (
        position != Position(args.arm, progress.updates)
        or state.adapter_hash(model) != progress.policy_sha256
    ):
        raise ValueError("Restored optimizer or adapter does not match the last published commit")
    _optimizer_position(opt, progress.updates)
    draw = pairing.hf_draw(torch, model, lambda: None)
    backend = None
    while progress.updates < args.updates and progress.attempt < args.max_attempts:
        folder = args.output / f"attempt-{progress.attempt:08d}"
        folder.mkdir()
        evidence._flush(args.output)
        evidence._save(folder / "start.json", _start(progress, run_sha))
        cases = _schedule(rows, args.seed, progress.attempt)
        try:
            model.eval()
            batch = _capture(
                folder / "originals.json",
                progress.attempt,
                position,
                progress.policy_sha256,
                cases,
                tokenizer,
                draw,
                args.cap,
                args.seed,
                prefill_vector=args.prefill_vector,
            )
            rewards, status = _rewards(folder / "rewards.json", batch, cases, profile)
            if rewards is None:
                receipt = _finish(
                    folder,
                    status,
                    originals_sha256=batch.persisted_sha256,
                    rewards_sha256=file_sha(folder / "rewards.json"),
                )
            else:
                if backend is None:
                    backend = update.NativeBackend(model)
                model.train()
                receipt = _commit(folder, run_sha, model, opt, position, backend, batch, rewards)
        except Exception as error:
            if not (folder / "receipt.json").exists():
                _finish(
                    folder,
                    "error",
                    error=type(error).__name__,
                    step_claimed=(folder / "step-claim.json").exists(),
                )
            raise
        _advance(progress, folder, receipt, run_sha, args.arm)
        print(
            f"Attempt {progress.attempt}/{args.max_attempts}: {receipt['status']}, "
            f"commits {progress.updates}/{args.updates}",
            flush=True,
        )
        if receipt["status"] == "transport_failure":
            if progress.attempt == args.max_attempts:
                _budget_receipt(args.output, run_sha, progress, args.updates)
            raise RuntimeError("Teacher verdict unavailable; resume with the same pinned command")


def _gpu(gpu: int) -> str:
    uuid = qualification.GPU_UUIDS[gpu]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise ValueError("Expose only the requested physical GPU by its pinned UUID")
    return uuid


def train(args: argparse.Namespace) -> None:
    from tools.student_rl14b import runtime as parent

    rows, profile = _approval(args, _public(args.input, args.input_sha256))
    gpu_uuid = _gpu(args.gpu)
    if args.arm == "rlaif" and gpu_uuid == qualification.JUDGE_GPU:
        raise ValueError("The student and live teacher require separate physical GPUs")
    if args.arm == "rlaif" and profile["gpu_uuid"] != qualification.JUDGE_GPU:
        raise ValueError("Approved profile does not bind the qualification teacher GPU")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with evidence._locked(args.output):
        manifest = args.output / "manifest.json"
        evidence._confirm(
            manifest,
            {
                "version": VERSION,
                "source_sha256": file_sha(Path(__file__)),
                "judge_source_sha256": file_sha(Path(_linear().__file__)),
                "input_sha256": args.input_sha256,
                "screen_sha256": args.screen_sha256,
                "judge_profile_sha256": args.judge_profile_sha256,
                "profile": profile,
                "arm": args.arm,
                "updates": args.updates,
                "max_attempts": args.max_attempts,
                "seed": args.seed,
                "cap": args.cap,
                "prefill_vector": args.prefill_vector,
                "rank": RANK,
                "K": K,
                "G": G,
                "student_gpu_uuid": gpu_uuid,
                "initial_adapter_sha256": parent.INITIAL,
                "case_ids": sorted(row["case_id"] for row in rows),
            },
        )
        run_sha = file_sha(manifest)
        progress = _history(args.output, run_sha, parent.INITIAL, args.arm)
        if progress.updates > args.updates or progress.attempt > args.max_attempts:
            raise ValueError("Published history exceeds its budgets")
        if progress.updates < args.updates and progress.attempt < args.max_attempts:
            launches = args.output / "runtime"
            launches.mkdir(exist_ok=True)
            launch = launches / f"from-{progress.attempt:08d}"
            # An interrupted startup can leave an unused runtime directory.
            serial = 0
            while launch.exists():
                serial += 1
                launch = launches / f"from-{progress.attempt:08d}-{serial:04d}"
            with ExitStack() as resources:
                resources.enter_context(qualification.reserve_device(args.gpu))
                if args.arm == "rlaif":
                    judge_gpu = qualification.GPU_UUIDS.index(qualification.JUDGE_GPU)
                    resources.enter_context(qualification.reserve_device(judge_gpu))
                torch, model, tokenizer, initial = _runtime(launch, args.gpu, True)
                if initial != parent.INITIAL:
                    raise ValueError("Pinned rank-8 runtime changed")
                if args.arm == "rlaif":
                    resources.enter_context(qualification.judge_server(profile, launch))
                _run_attempts(
                    args, rows, profile, run_sha, progress, torch, model, tokenizer, initial
                )
        _budget_receipt(args.output, run_sha, progress, args.updates)
        if progress.updates != args.updates:
            raise RuntimeError("Attempt budget exhausted before the requested optimizer commits")


def _published(checkpoint: Path, pin: str) -> tuple[Record, Record]:
    attempt = checkpoint.parent
    if checkpoint.name != "checkpoint" or not attempt.name.startswith("attempt-"):
        raise ValueError("Expected the checkpoint directory of a published attempt")
    commit = evidence._read(attempt / "receipt.json")
    if commit["status"] != "committed" or commit["checkpoint_manifest_sha256"] != pin:
        raise ValueError("Checkpoint has no matching published optimizer commit")
    snapshot = _read(checkpoint / "manifest.json", pin)
    bindings = snapshot["bindings"]
    run = _read(attempt.parent / "manifest.json", bindings["run_manifest_sha256"])
    if (
        run["version"] != VERSION
        or snapshot["version"] != "student14b-minimal-state-v1"
        or snapshot["adapter_sha256"] != commit["adapter_sha256"]
        or bindings["start_sha256"] != file_sha(attempt / "start.json")
        or commit["start_sha256"] != bindings["start_sha256"]
    ):
        raise ValueError("Checkpoint provenance or identity mismatch")
    return snapshot, run


def _restore_adapter(checkpoint: Path, snapshot: Record, model: Any) -> str:
    import torch
    from safetensors.torch import load

    from tools.student_rl14b import state

    raw = (checkpoint / "adapter.safetensors").read_bytes()
    if evidence.sha256(raw) != snapshot["files_sha256"]["adapter.safetensors"]:
        raise ValueError("Checkpoint adapter file SHA-256 mismatch")
    tensors = load(raw)
    parameters = {name: p for name, p in model.named_parameters() if "lora_" in name}
    identity = snapshot["adapter_sha256"]
    if (
        tensors.keys() != parameters.keys()
        or not parameters
        or any(
            value.shape != parameters[name].shape or value.dtype != parameters[name].dtype
            for name, value in tensors.items()
        )
        or state.tensor_hash(tensors) != identity
    ):
        raise ValueError("Checkpoint LoRA inventory or tensor hash mismatch")
    with torch.no_grad():
        for name, tensor in tensors.items():
            parameters[name].copy_(tensor)
    if state.adapter_hash(model) != identity:
        raise ValueError("Checkpoint did not reload exactly")
    return identity


def eval_seed(seed: int, case_id: str, sample: int) -> int:
    return int(digest([VERSION, "eval", seed, case_id, sample])[:8], 16)


def generate(args: argparse.Namespace) -> None:
    rows = _public(args.input, args.input_sha256)
    snapshot = run = None
    if args.checkpoint is not None:
        snapshot, run = _published(args.checkpoint, args.checkpoint_sha256)
        if {row["case_id"] for row in rows} & set(run["case_ids"]):
            raise ValueError("Evaluation overlaps the checkpoint's training input")
    gpu_uuid = _gpu(args.gpu)
    with qualification.reserve_device(args.gpu):
        args.output.mkdir(mode=0o700, parents=True)
        torch, model, tokenizer, initial = _runtime(args.output / "runtime", args.gpu, False)
        identity = initial
        if snapshot is not None and run is not None:
            if run["initial_adapter_sha256"] != initial:
                raise ValueError("Checkpoint belongs to a different initial rank-8 policy")
            identity = _restore_adapter(args.checkpoint, snapshot, model)

        settings = dict(native.generation_settings("T14"), max_new_tokens=args.cap)
        manifest = args.output / "manifest.json"
        evidence._save(
            manifest,
            {
                "version": VERSION,
                "input_sha256": args.input_sha256,
                "source_sha256": file_sha(Path(__file__)),
                "checkpoint_sha256": args.checkpoint_sha256 or "base",
                "arm": run["arm"] if run is not None else "base",
                "initial_adapter_sha256": initial,
                "adapter_sha256": identity,
                "seed_namespace": VERSION + ":eval",
                "eval_seed": args.seed,
                "gpu_uuid": gpu_uuid,
                "draws": args.draws,
                "cap": args.cap,
                "prefill_vector": args.prefill_vector,
                "sampler": settings,
                "prompt_template": "qualification-nonthinking",
            },
        )
        model.eval()
        draw = pairing.hf_draw(torch, model, lambda: None)
        hashes = {}
        for index, row in enumerate(rows):
            prompt = _prompt_ids(tokenizer, row["prompt"], prefill_vector=args.prefill_vector)
            draws = [
                _draw_receipt(
                    tokenizer,
                    draw,
                    prompt,
                    args.cap,
                    eval_seed(args.seed, row["case_id"], i),
                    prefill_vector=args.prefill_vector,
                )
                for i in range(args.draws)
            ]
            path = args.output / f"{index:04d}.json"
            evidence._save(
                path,
                {
                    "case_id": row["case_id"],
                    "band": row["band"],
                    "adapter": identity,
                    "draws": draws,
                },
            )
            hashes[path.name] = file_sha(path)
        evidence._save(
            args.output / "receipt.json",
            {
                "status": "complete",
                "manifest_sha256": file_sha(manifest),
                "cases": len(rows),
                "draws_per_case": args.draws,
                "files_sha256": hashes,
            },
        )


def _exact_vector(vector: Any) -> tuple[Fraction, ...]:
    if not isinstance(vector, (tuple, list)) or len(vector) != 4:
        raise ValueError("Expected a full four-component vector")
    return tuple(Fraction(str(value)) for value in vector)


def diagnose(args: argparse.Namespace) -> Record:
    """Audit public captures on CPU; optional exact solutions never enter training."""
    public = _public(args.input, args.input_sha256)
    receipt = evidence._read(args.captures / "receipt.json")
    manifest = _read(args.captures / "manifest.json", receipt["manifest_sha256"])
    paths = {f"{index:04d}.json" for index in range(len(public))}
    if (
        receipt["status"] != "complete"
        or manifest["input_sha256"] != args.input_sha256
        or receipt["cases"] != len(public)
        or set(receipt["files_sha256"]) != paths
    ):
        raise ValueError("Diagnostic captures do not bind the pinned public inputs")
    oracle = None
    if args.oracle is not None:
        private = _read(args.oracle, args.oracle_sha256)
        oracle = {row["case_id"]: _exact_vector(row["solution"]) for row in private}
        if len(oracle) != len(private) or set(oracle) != {row["case_id"] for row in public}:
            raise ValueError("Exact oracle case IDs must match the public diagnostic input")
    counts = {
        "draws": 0,
        "parseable": 0,
        "truncated": 0,
        **({"exact": 0} if oracle is not None else {}),
    }
    for index, case in enumerate(public):
        filename = f"{index:04d}.json"
        row = _read(args.captures / filename, receipt["files_sha256"][filename])
        if (
            row["case_id"] != case["case_id"]
            or row["band"] != case["band"]
            or len(row["draws"]) != manifest["draws"]
        ):
            raise ValueError("Held-out capture does not match public case order")
        for draw in row["draws"]:
            counts["draws"] += 1
            counts["truncated"] += int(draw["truncated"])
            vector = None if draw["truncated"] else _parsed(draw["candidate"])
            if isinstance(vector, (list, tuple)) and len(vector) == 4:
                counts["parseable"] += 1
                if oracle is not None:
                    counts["exact"] += int(_exact_vector(vector) == oracle[case["case_id"]])
    return {**counts, "input_sha256": args.input_sha256, "oracle_sha256": args.oracle_sha256}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "generate", "diagnose"):
        mode = commands.add_parser(name)
        mode.add_argument("input", type=Path)
        mode.add_argument("output" if name != "diagnose" else "captures", type=Path)
        mode.add_argument("--input-sha256", required=True)
        if name != "diagnose":
            mode.add_argument(
                "--gpu", type=int, choices=range(len(qualification.GPU_UUIDS)), default=0
            )
            mode.add_argument("--seed", type=int, default=DEFAULT_SEED)
            mode.add_argument("--cap", type=int, default=DEFAULT_CAP)
            mode.add_argument("--prefill-vector", action="store_true")
        if name == "train":
            mode.add_argument("--screen", type=Path, required=True)
            mode.add_argument("--screen-sha256", required=True)
            mode.add_argument("--judge-profile-sha256", required=True)
            mode.add_argument("--judge", required=True)
            mode.add_argument("--strategy", required=True)
            mode.add_argument("--arm", choices=ARMS, required=True)
            mode.add_argument("--updates", type=int, required=True)
            mode.add_argument("--max-attempts", type=int, required=True)
        elif name == "generate":
            mode.add_argument("--draws", type=int, choices=(1, 2, 4), default=2)
            mode.add_argument("--checkpoint", type=Path)
            mode.add_argument("--checkpoint-sha256")
        else:
            mode.add_argument("--oracle", type=Path)
            mode.add_argument("--oracle-sha256")
    args = parser.parse_args()
    if args.command == "diagnose":
        if (args.oracle is None) != (args.oracle_sha256 is None):
            parser.error("Supply both exact oracle path and SHA-256")
        args.captures = args.captures.resolve(strict=True)
        print(json.dumps(diagnose(args), sort_keys=True))
        return
    if not 1 <= args.cap <= pairing.CAP or not 0 <= args.seed < 2**32:
        parser.error("Cap or seed is outside the native bounds")
    args.output = args.output.resolve()
    if args.command == "train":
        if not 1 <= args.updates <= args.max_attempts:
            parser.error("Require 1 <= --updates <= --max-attempts")
        train(args)
    else:
        if (args.checkpoint is None) != (args.checkpoint_sha256 is None):
            parser.error("Supply both a published checkpoint directory and its manifest SHA-256")
        if args.checkpoint is not None:
            args.checkpoint = args.checkpoint.resolve(strict=True)
        generate(args)


if __name__ == "__main__":
    main()
