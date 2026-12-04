"""Bounded continuation experiment for fermionic reserved-thinking RLAIF, from a56."""

from __future__ import annotations

import argparse
import math
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from cmt_rl.judge_contracts import decode_json, sha256
from tools.rlaif import fermionic_reserved_grpo as pilot
from tools.rlaif.answer_key_campaign import GPU, REPO, PublicTask
from tools.rlaif.answer_key_rewards import AnswerKeyUpdate, reward_group
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_adapter_run import (
    _check_optimizer_steps,
    _directory,
    _is_sha,
    _locked,
    _match_or_write,
    _rational,
    _write,
)
from tools.rlaif.fermionic_warmstart_reasoning import TAIL_SEED
from tools.rlaif.fermionic_warmstart_screen import SEED as PILOT_SEED
from tools.student_rl14b.contracts import Position, digest, file_sha
from tools.student_rl14b.runtime import INITIAL
from tools.student_rlvr_reserved.trajectories import MARKERS, ReservedSlot
from tools.student_rollout_screen import pairing

VERSION = "fermionic-reserved-grpo-extended-v1"
BRANCH = pilot.BRANCH
K, G = pilot.GROUPS, pilot.DRAWS
MAX_UPDATES, MAX_ATTEMPTS, MAX_CAP_STREAK = 24, 28, 2
ORDER_SEED = 1835217407
INDEX_BASE = 531328915
ADMISSION_FILE = "optimizer-admission.json"


def _schedule(cases: dict[str, PublicTask]) -> list[list[dict[str, Any]]]:
    def shuffled(epoch: int) -> list[str]:
        return sorted(cases, key=lambda case: (digest([VERSION, ORDER_SEED, epoch, case]), case))

    first, second = shuffled(1), shuffled(2)
    carried = first[len(first) - (len(first) % K) :]
    joining = [case for case in second if case not in carried][: K - len(carried)]
    second = joining + [case for case in second if case not in joining]
    ordered = [(1, case) for case in first] + [(2, case) for case in second]
    groups = [
        {
            "case_id": case,
            "epoch": epoch,
            "index": INDEX_BASE + i,
            "prefix_seed": PILOT_SEED + INDEX_BASE + i,
            "tail_seed": TAIL_SEED + INDEX_BASE + i,
        }
        for i, (epoch, case) in enumerate(ordered[: MAX_ATTEMPTS * K])
    ]
    schedule = [groups[i : i + K] for i in range(0, len(groups), K)]
    seeds = [row[field] for row in groups for field in ("prefix_seed", "tail_seed")]
    pilot._require(
        len(first) == pilot.KEYS
        and len(carried) == 2
        and len(schedule) == MAX_ATTEMPTS
        and all(len({row["case_id"] for row in batch}) == K for batch in schedule)
        and len(set(seeds)) == len(seeds),
        "Expected 86 distinct first-epoch cases, valid crossing K4, and distinct seeds",
    )
    return schedule


def _plan(
    release: dict[str, Any], tasks: dict[str, PublicTask], deadline_epoch: int
) -> dict[str, Any]:
    pilot._require(
        type(deadline_epoch) is int and deadline_epoch > 0,
        "Freeze a positive UNIX deadline in seconds",
    )
    common = pilot._plan(release, tasks)
    del common["unscheduled_case_ids"]
    extended = str(Path(__file__).resolve().relative_to(REPO))
    common["source_sha256"][extended] = file_sha(Path(__file__))
    return {
        **common,
        "version": VERSION,
        "max_updates": MAX_UPDATES,
        "max_attempts": MAX_ATTEMPTS,
        "order_seed": ORDER_SEED,
        "sampler_index_base": INDEX_BASE,
        "schedule": _schedule(tasks),
        "deadline_epoch": deadline_epoch,
        "consecutive_high_cap_attempts": MAX_CAP_STREAK,
        "planned_training_budget_seconds": 10 * 3600,
        "epoch_boundary": {
            "attempt": 22,
            "carry": 2,
            "rule": "append first two eligible epoch-two cases, preserving the order of the rest",
        },
    }


def preflight(root: Path, deadline_epoch: int) -> dict[str, Any]:
    release, tasks, _ = pilot._inputs()
    plan = _plan(release, tasks, deadline_epoch)
    root = root.resolve()
    path = root / "plan.json"
    if path.exists():
        pilot._require(
            pilot._read(path).get("version") == VERSION,
            "Use a separate extended training output root",
        )
    elif root.exists():
        pilot._require(
            not {p.name for p in root.iterdir()} - {".lock"},
            "Use a new separate training output root",
        )
    _directory(root)
    with _locked(root):
        if not path.exists():
            pilot._require(
                not {p.name for p in root.iterdir()} - {".lock"},
                "Use a new separate training output root",
            )
        _match_or_write(path, plan)
    return plan


def _prepared(root: Path) -> tuple[dict[str, Any], dict[str, PublicTask], dict[str, Any]]:
    path = root / "plan.json"
    frozen = pilot._read(path)
    release, tasks, keys = pilot._inputs()
    expected = _plan(release, tasks, frozen["deadline_epoch"])
    pilot._require(frozen == expected, "Frozen extended training plan changed")
    started = root / "training-started.json"
    if started.exists():
        pilot._require(
            pilot._read(started) == {"plan_sha256": file_sha(path)},
            "Training admission or deadline changed",
        )
    return expected, tasks, keys


def _now() -> float:
    return time.time()


class DeadlineReached(RuntimeError):
    def __init__(self, stage: str, observed_epoch: float) -> None:
        self.stage = stage
        self.observed_epoch = observed_epoch
        super().__init__(f"Frozen deadline reached at {stage}")


@dataclass(frozen=True)
class Deadline:
    epoch: int

    def check(self, stage: str) -> float:
        observed = _now()
        if observed >= self.epoch:
            raise DeadlineReached(stage, observed)
        return observed

    def optimizer_hook(self, folder: Path) -> Callable[[Any, Any, Any], None]:
        def admit(optimizer: Any, args: Any, kwargs: Any) -> None:
            observed = self.check("immediately_before_optimizer")
            _write(
                folder / ADMISSION_FILE,
                {
                    "deadline_epoch": self.epoch,
                    "observed_epoch": observed,
                    "claim_sha256": file_sha(folder / "step-claim.json"),
                },
            )
            self.check("immediately_before_optimizer")

        return admit


class ExtendedBatch(pilot.ReservedBatch):
    def check(self) -> None:
        pilot._require(
            self.branch == BRANCH
            and 0 <= self.update < MAX_UPDATES
            and _is_sha(self.policy_sha256)
            and len(self.slots)
            == len({s.slot_id for s in self.slots})
            == len({s.request_id for s in self.slots})
            == K * G,
            "Require a bounded complete extended K4G4 batch",
        )
        groups = [self.slots[i : i + G] for i in range(0, len(self.slots), G)]
        pilot._require(
            len({group[0].problem_id for group in groups}) == K, "K4 must have distinct cases"
        )
        for group in groups:
            pilot._require(
                all(isinstance(slot, ReservedSlot) for slot in group),
                "Native ReservedSlot required",
            )
            rows = cast(tuple[ReservedSlot, ...], group)
            pilot._require(
                [slot.sample for slot in rows] == list(range(G))
                and len({(s.problem_id, s.prompt_ids, s.seed, s.tail_seed) for s in rows}) == 1
                and all(s.group_id == s.problem_id and s.family == pilot.FAMILY for s in rows),
                "G4 order, seeds, or prompt changed",
            )
            for slot in rows:
                slot.training_ids()
        expected = pilot._batch_bytes(self.update, self.policy_sha256, self.slots)
        pilot._require(
            self.persisted_sha256 == sha256(expected) and self.persisted.read_bytes() == expected,
            "Persisted K4G4 changed",
        )


def _prepare_attempt(
    folder: Path,
    scheduled: list[dict[str, Any]],
    policy: str,
    position: Position,
    tasks: dict[str, PublicTask],
    keys: dict[str, Any],
    torch: Any,
    model: Any,
    tokenizer: Any,
    deadline: Deadline,
) -> tuple[ExtendedBatch, AnswerKeyUpdate, dict[str, Any]]:
    slots, groups, evidence = [], [], []
    capped = parsed = mixed = 0
    for j, spec in enumerate(scheduled):
        deadline.check("before_rollout_group")
        eid = spec["case_id"]
        path = folder / f"group-{j}.json"
        draws, texts = pilot._rollout(path, spec, tasks[eid], policy, torch, model, tokenizer)
        key = _rational(keys[eid]["key"])
        values = [
            None if slot.truncated else final_answer(text)
            for slot, text in zip(draws, texts, strict=True)
        ]
        capped += sum(s.truncated for s in draws)
        parsed += sum(value is not None for value in values)
        mixed += key in values and any(value is not None and value != key for value in values)
        proof = {
            "case_id": eid,
            "teacher": keys[eid],
            "rollout_sha256": file_sha(path),
            "parsed_exact_rationals": [str(v) if v is not None else None for v in values],
        }
        evidence.append(proof)
        groups.append(reward_group(draws, texts, key, digest(proof)))
        slots.extend(draws)
    path = folder / "batch.json"
    raw = pilot._batch_bytes(position.next_update, policy, slots)
    _match_or_write(path, decode_json(raw))
    batch = ExtendedBatch(position.next_update, BRANCH, policy, tuple(slots), path, sha256(raw))
    rewards = AnswerKeyUpdate(batch.persisted_sha256, tuple(groups))
    batch.check()
    rewards.check(batch)
    gate = pilot._gate(capped, parsed, mixed)
    _match_or_write(
        folder / "rewards.json",
        {
            "batch_sha256": batch.persisted_sha256,
            "gate": gate,
            "evidence": evidence,
            "groups": [asdict(group) for group in groups],
        },
    )
    return batch, rewards, gate


@dataclass
class Progress(pilot.Progress):
    cap_streak: int = 0

    def completed_stop(self) -> str | None:
        if self.cap_streak >= MAX_CAP_STREAK:
            return "consecutive_cap_stop"
        if self.updates == MAX_UPDATES:
            return "update_cap"
        if self.attempts == MAX_ATTEMPTS:
            return "schedule_exhausted"
        return None


def _accept(root: Path, plan: dict[str, Any], progress: Progress) -> None:
    index = progress.attempts
    scheduled = plan["schedule"][index]
    pilot._require(progress.completed_stop() is None, "Attempt recorded after a terminal bound")
    folder = pilot._attempt(root, index)
    result = folder / "result.json"
    result_sha = file_sha(result)
    row = pilot._read(result, result_sha)
    gate = row["gate"]
    committed = row["status"] == "committed"
    cap_streak = progress.cap_streak + 1 if gate["capped"] > pilot.MAX_CAPS else 0
    pilot._require(
        row["attempt"] == index + 1
        and row["scheduled"] == scheduled
        and row["before"] == progress.policy
        and row["updates_before"] == progress.updates
        and gate
        == pilot._gate(gate["capped"], gate["parsed_uncapped"], gate["correctly_mixed_groups"])
        and row["consecutive_high_cap_attempts"] == cap_streak
        and committed is gate["passed"]
        and (committed or (row["status"] == "skipped" and not pilot._claimed(folder))),
        "Attempt schedule, gate, or cap streak changed",
    )
    files = pilot.ATTEMPT_FILES | (pilot.STEP_FILES | {ADMISSION_FILE} if committed else set())
    if committed and not progress.updates:
        files |= pilot.RELOAD_FILES
    hashes = row["evidence_sha256"]
    pilot._require(
        set(hashes) == files
        and all(file_sha(folder / name) == value for name, value in hashes.items()),
        "Attempt evidence changed",
    )
    rewards = pilot._read(folder / "rewards.json", hashes["rewards.json"])
    pilot._require(
        rewards["gate"] == gate and rewards["batch_sha256"] == hashes["batch.json"],
        "The reward gate or batch changed",
    )
    if committed:
        info = row["checkpoint"]
        admission = pilot._read(folder / ADMISSION_FILE, hashes[ADMISSION_FILE])
        pilot._require(
            admission["deadline_epoch"] == plan["deadline_epoch"]
            and admission["observed_epoch"] < plan["deadline_epoch"]
            and admission["claim_sha256"] == hashes["step-claim.json"],
            "Native optimizer lacked in-window admission",
        )
        expected_claim = pilot._claim(
            index + 1,
            progress.updates,
            progress.policy,
            hashes["batch.json"],
            hashes["rewards.json"],
        )
        pilot._require(
            pilot._read(folder / "step-claim.json", hashes["step-claim.json"]) == expected_claim
            and info["updates"] == progress.updates + 1
            and info["adapter_sha256"] != progress.policy
            and math.isfinite(row["post_update_kl"])
            and row["post_update_kl"] <= pilot.MAX_KL,
            "Invalid native optimizer claim, checkpoint, or masked KL",
        )
        manifest = pilot._checkpoint_body(root, folder, info, payload=False)
        previous = progress.checkpoint["optimizer_sha256"] if progress.checkpoint else None
        pilot._actions(
            pilot._read(folder / "actions.json", hashes["actions.json"]),
            progress.updates,
            progress.policy,
            previous,
            manifest,
        )
        info = {**info, "result_sha256": result_sha}
        if progress.updates == 0:
            pilot._require(
                row["reload_verified"] is True
                and hashes["logits-before.f32"] == hashes["logits-after.f32"],
                "First update lacks exact same-mode reload evidence",
            )
            progress.first = info
        progress.checkpoint = info
        progress.policy = info["adapter_sha256"]
        progress.updates += 1
    progress.cap_streak = cap_streak
    progress.attempts += 1


def _history(root: Path, plan: dict[str, Any]) -> Progress:
    progress = Progress(policy=INITIAL)
    for i in range(len(plan["schedule"])):
        folder = pilot._attempt(root, i)
        if not (folder / "result.json").exists():
            progress.blocked = pilot._claimed(folder)
            break
        _accept(root, plan, progress)
    count = progress.attempts + int(progress.completed_stop() is None)
    allowed = {pilot._attempt(root, i).name for i in range(count)}
    pilot._require(
        all(path.name in allowed for path in root.glob("attempt-*")),
        "Out-of-order or post-terminal attempt evidence",
    )
    return progress


def _deadline_receipt(root: Path, plan: dict[str, Any]) -> str:
    path = root / "deadline-stop.json"
    evidence = pilot._read(path)
    pilot._require(
        evidence["plan_sha256"] == file_sha(root / "plan.json")
        and evidence["deadline_epoch"] == plan["deadline_epoch"]
        and evidence["observed_epoch"] >= plan["deadline_epoch"],
        "Invalid deadline stop evidence",
    )
    return file_sha(path)


def _record_deadline(root: Path, plan: dict[str, Any], error: DeadlineReached) -> None:
    _match_or_write(
        root / "deadline-stop.json",
        {
            "stage": error.stage,
            "observed_epoch": error.observed_epoch,
            "deadline_epoch": plan["deadline_epoch"],
            "plan_sha256": file_sha(root / "plan.json"),
        },
    )


def _final(root: Path, plan: dict[str, Any], progress: Progress, reason: str) -> dict[str, Any]:
    return {
        **pilot._final(root, progress, reason),
        "version": VERSION,
        "consecutive_high_cap_attempts": progress.cap_streak,
        "deadline_epoch": plan["deadline_epoch"],
        "deadline_stop_sha256": _deadline_receipt(root, plan) if reason == "deadline" else None,
    }


def _read_final(root: Path, plan: dict[str, Any], progress: Progress) -> dict[str, Any]:
    row = pilot._read(root / "final.json")
    reason = row["reason"]
    pilot._require(
        reason in ("sealed", "deadline") or reason == progress.completed_stop(),
        "Premature or invalid final reason",
    )
    pilot._require(
        row == _final(root, plan, progress, reason),
        "Final selection differs from the verified prefix",
    )
    latest = progress.checkpoint
    if latest is not None:
        pilot._checkpoint_body(root, (root / latest["relative_path"]).parent, latest, payload=True)
    return cast(dict[str, Any], row)


def _seal(root: Path, plan: dict[str, Any], progress: Progress, reason: str) -> dict[str, Any]:
    if not (root / "final.json").exists():
        latest = progress.checkpoint
        if latest is not None:
            pilot._checkpoint_body(
                root, (root / latest["relative_path"]).parent, latest, payload=True
            )
        _write(root / "final.json", _final(root, plan, progress, reason))
    return _read_final(root, plan, progress)


def finalize(root: Path) -> dict[str, Any]:
    """Seal the last verified commit, or a null selection when no step passed."""
    root = root.resolve(strict=True)
    with _locked(root):
        plan, _, _ = _prepared(root)
        progress = _history(root, plan)
        reason = progress.completed_stop() or (
            "deadline" if (root / "deadline-stop.json").exists() else "sealed"
        )
        return _seal(root, plan, progress, reason)


def selected_checkpoint(root: Path) -> tuple[Path, dict[str, Any]]:
    """Read the complete verified selection without loading model or optimizer state."""
    root = root.resolve(strict=True)
    plan, _, _ = _prepared(root)
    final = _read_final(root, plan, _history(root, plan))
    checkpoint = final["checkpoint"]
    pilot._require(
        checkpoint is not None, "Extended run stopped without a verified adapter checkpoint"
    )
    return root / checkpoint["relative_path"], checkpoint


def _smoke(root: Path, progress: Progress) -> dict[str, Any]:
    return {**pilot._smoke(root, progress), "version": VERSION}


def _run(
    root: Path,
    plan: dict[str, Any],
    tasks: dict[str, PublicTask],
    keys: dict[str, Any],
    progress: Progress,
    *,
    smoke: bool,
    deadline: Deadline,
) -> dict[str, Any]:
    from tools.rlaif.fermionic_student_smoke import load_model
    from tools.student_rl14b import state, update
    from tools.student_rl14b.smoke import base_evidence

    pilot._require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == GPU, "Expose only the pinned project GPU1"
    )
    deadline.check("before_model_load")
    _match_or_write(root / "training-started.json", {"plan_sha256": file_sha(root / "plan.json")})
    launch = Path(tempfile.mkdtemp(dir=root, prefix="launch-"))
    torch, model, tokenizer = load_model(launch / "runtime")
    deadline.check("after_model_load")
    pilot._require(
        state.adapter_hash(model) == INITIAL
        and pairing.markers(tokenizer) == MARKERS
        and (tokenizer.eos_token_id, tokenizer.pad_token_id) == pairing.EOS,
        "Pinned zero-B policy or native markers changed",
    )
    base = base_evidence(model)
    _match_or_write(root / "base.json", base)
    opt = update.optimizer(model)
    _check_optimizer_steps(opt, 0)
    position = Position(BRANCH)
    if (latest := progress.checkpoint) is not None:
        checkpoint = root / latest["relative_path"]
        pilot._checkpoint_body(root, checkpoint.parent, latest, payload=True)
        position = state.load(checkpoint, model, opt, pilot._bindings(root, checkpoint.parent))
        pilot._require(
            position == Position(BRANCH, progress.updates)
            and state.optimizer_hash(opt) == latest["optimizer_sha256"],
            "Native checkpoint resume failed",
        )
        _check_optimizer_steps(opt, progress.updates)

    for i in range(progress.attempts, MAX_ATTEMPTS):
        if (reason := progress.completed_stop()) is not None:
            return _seal(root, plan, progress, reason)
        deadline.check("before_attempt")
        folder = pilot._attempt(root, i)
        _directory(folder)
        pilot._require(
            not pilot._claimed(folder) and state.adapter_hash(model) == progress.policy,
            "Claimed attempt or wrong generating policy",
        )
        scheduled = plan["schedule"][i]
        batch, rewards, gate = _prepare_attempt(
            folder,
            scheduled,
            progress.policy,
            position,
            tasks,
            keys,
            torch,
            model,
            tokenizer,
            deadline,
        )
        pilot._require(
            state.adapter_hash(model) == progress.policy,
            "B4 sampling changed the generating policy",
        )
        cap_streak = progress.cap_streak + 1 if gate["capped"] > pilot.MAX_CAPS else 0
        row = {
            "attempt": i + 1,
            "scheduled": scheduled,
            "before": progress.policy,
            "updates_before": progress.updates,
            "status": "skipped",
            "gate": gate,
            "consecutive_high_cap_attempts": cap_streak,
        }
        files = set(pilot.ATTEMPT_FILES)
        if gate["passed"]:
            deadline.check("before_gradients")

            hook = opt.register_step_pre_hook(deadline.optimizer_hook(folder))
            try:
                # The immutable pilot step owns the native kernel, KL gate, and first reload.
                opt, step = pilot._step(
                    root, folder, i, batch, rewards, gate, position, opt, torch, model, base
                )
            finally:
                hook.remove()
            row.update(step, status="committed")
            files.update(pilot.STEP_FILES | {ADMISSION_FILE})
            if progress.updates == 0:
                files.update(pilot.RELOAD_FILES)
        row["evidence_sha256"] = {name: file_sha(folder / name) for name in files}
        _write(folder / "result.json", row)
        _accept(root, plan, progress)
        print(
            f"Extended attempt {i + 1}: {row['status']}, {progress.updates} updates, "
            f"cap streak {progress.cap_streak}",
            flush=True,
        )
        if smoke and progress.updates == 1:
            result = _smoke(root, progress)
            _match_or_write(root / "smoke.json", result)
            if progress.completed_stop() is None:
                return result
    reason = progress.completed_stop()
    pilot._require(reason is not None, "Schedule exited without a terminal bound")
    return _seal(root, plan, progress, cast(str, reason))


def train(root: Path, *, smoke: bool = False, resume: bool = False) -> dict[str, Any]:
    root = root.resolve(strict=True)
    with _locked(root):
        plan, tasks, keys = _prepared(root)
        progress = _history(root, plan)
        if (root / "final.json").exists():
            return _read_final(root, plan, progress)
        if (reason := progress.completed_stop()) is not None:
            return _seal(root, plan, progress, reason)
        if (root / "deadline-stop.json").exists():
            return _seal(root, plan, progress, "deadline")
        if progress.blocked:
            raise ValueError(
                "Uncommitted optimizer claim. Use final to seal the last verified checkpoint"
            )
        if smoke and progress.first is not None:
            ready = _smoke(root, progress)
            _match_or_write(root / "smoke.json", ready)
            return ready
        if not smoke:
            path = root / "smoke.json"
            pilot._require(
                resume and path.is_file() and pilot._read(path) == _smoke(root, progress),
                "Use train --resume after the successful first reload smoke",
            )
        elif (root / "training-started.json").exists():
            pilot._require(resume, "Use smoke --resume for interrupted pre-step rollouts")
        deadline = Deadline(plan["deadline_epoch"])
        try:
            deadline.check("before_training_admission")
            return _run(root, plan, tasks, keys, progress, smoke=smoke, deadline=deadline)
        except DeadlineReached as error:
            _record_deadline(root, plan, error)
            return _seal(root, plan, _history(root, plan), "deadline")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "smoke", "train", "final"):
        action = subparsers.add_parser(name)
        action.add_argument("root", type=Path)
        if name == "preflight":
            action.add_argument("--deadline-epoch", type=int, required=True)
        elif name in ("smoke", "train"):
            action.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "preflight":
        plan = preflight(args.root, args.deadline_epoch)
        result = {
            "plan": str(args.root / "plan.json"),
            "deadline_epoch": plan["deadline_epoch"],
            "max_attempts": MAX_ATTEMPTS,
            "max_updates": MAX_UPDATES,
        }
    elif args.command == "final":
        result = finalize(args.root)
    else:
        result = train(args.root, smoke=args.command == "smoke", resume=args.resume)
    print(result, flush=True)


if __name__ == "__main__":
    main()
