"""Fresh balanced reserved-thinking GRPO training with frozen rolling stop rules."""

from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from tools.rlaif import fermionic_reserved_grpo as pilot
from tools.rlaif import fermionic_reserved_grpo_extended as extended
from tools.rlaif.answer_key_campaign import GPU, REPO, PublicTask
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_adapter_run import (
    _check_optimizer_steps,
    _directory,
    _locked,
    _match_or_write,
    _rational,
    _write,
)
from tools.rlaif.fermionic_warmstart_reasoning import TAIL_SEED
from tools.rlaif.fermionic_warmstart_screen import SEED as PILOT_SEED
from tools.student_rl14b.contracts import Position, digest, file_sha
from tools.student_rl14b.runtime import INITIAL
from tools.student_rlvr_reserved.trajectories import MARKERS
from tools.student_rollout_screen import pairing

VERSION = "fermionic-reserved-grpo-balanced-v1"
LIMIT = 22
ORDER_SEED = 1714356013
INDEX_BASE = 820421138
EXPOSED_ATTEMPTS = (2, 5, 8, 11, 14, 17, 20, 22)
K, G = pilot.GROUPS, pilot.DRAWS
OLD = REPO / "artifacts/rlaif-fermionic-reserved-grpo-18h-v1"
OLD_PILOT_EVAL = REPO / "artifacts/rlaif-fermionic-reserved-grpo-eval-v1/plan.json"
OLD_PINS = {
    "training/plan.json": "cefd99d649a47d0d3f2c8e4f13d3371a2477935fc50d28f1ae63d179295538b1",
    "training/final.json": "8047976b0fe937b997c656ff7df38a6b2b7f50d3d32d1c7d1057f423e1de263c",
    "training/attempt-001/result.json": (
        "6936a89170735b4b6b4e493acde738ae81d2fceb919d3ed4bf64fda825071df3"
    ),
    "training/attempt-002/result.json": (
        "1bb929d3d7160adebf38235057bdceca71d39a1e3b95e55203d929f0bae95a00"
    ),
    "cap-resample/plan.json": "52893866f8945c4e30cd03cf9712e66d45354357aa09a63d5145ad30860d5f05",
    "cap-resample/report.json": "bc0b368fcbb8fc285054a64ada2edd62f9d2e78a6a8a20fc502a7af7c92b8188",
    "evaluation/plan.json": "704efc97bed20babd90291d22df9a226f7d00788cd097c24fca8962204d6df22",
}


def _group_outcome(row: dict[str, Any], key: Any) -> dict[str, Any]:
    draws = row["draws"]
    truth = _rational(key)
    values = [None if draw["capped"] else final_answer(draw["text"]) for draw in draws]
    return {
        "case_id": row["case_id"],
        "capped": sum(d["capped"] for d in draws),
        "parsed": sum(v is not None for v in values),
        "correct": values.count(truth),
        "mixed": truth in values and any(v is not None and v != truth for v in values),
        "natural_prefix_ends": sum(d["prefix_state"] == "completed" for d in draws),
        "forced_closes": sum(d["forced_close"] for d in draws),
    }


def _archive(keys: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    source = {name: pilot._read(OLD / name, pin) for name, pin in OLD_PINS.items()}
    plan, final = source["training/plan.json"], source["training/final.json"]
    cap_plan, report = source["cap-resample/plan.json"], source["cap-resample/report.json"]
    stopped = cap_plan["stopped_run"]
    progress = extended._history(OLD / "training", plan)
    pilot._require(
        (progress.attempts, progress.updates, progress.blocked) == (2, 0, False)
        and final == extended._read_final(OLD / "training", plan, progress)
        and final["reason"] == "consecutive_cap_stop"
        and stopped["training_plan_sha256"]
        == final["plan_sha256"]
        == OLD_PINS["training/plan.json"]
        and stopped["training_final_sha256"] == OLD_PINS["training/final.json"]
        and report["plan_sha256"] == OLD_PINS["cap-resample/plan.json"],
        "Stopped training and cap-resample provenance disagree",
    )
    groups, outcomes, hashes, gates = [], [], {}, []
    for i, batch in enumerate(plan["schedule"][:2], 1):
        attempt = f"training/attempt-{i:03d}"
        saved = source[f"{attempt}/result.json"]
        for j, slot in enumerate(batch):
            path = f"{attempt}/group-{j}.json"
            hashes[path] = saved["evidence_sha256"][f"group-{j}.json"]
            row = pilot._read(OLD / path, hashes[path])
            pilot._require(
                all(row[k] == v for k, v in slot.items())
                and row["policy_sha256"] == plan["initial_adapter_sha256"]
                and len(row["draws"]) == G,
                "Stopped B4 receipt changed",
            )
            groups.append(slot["case_id"])
            outcomes.append(_group_outcome(row, keys[row["case_id"]]["key"]))
        gate_rows = outcomes[-K:]
        gate = pilot._gate(*(sum(o[k] for o in gate_rows) for k in ("capped", "parsed", "mixed")))
        pilot._require(
            gate == saved["gate"], "Stopped batch gate does not match the original draws"
        )
        gates.append(gate)
    pilot._require(
        len(set(groups)) == 8
        and hashes == stopped["groups"]
        and outcomes == report["case_outcomes"]["original_seeds"]
        and gates == report["scheduled_batch_gates"]["original_seeds"]
        and groups
        == [row["case_id"] for row in cap_plan["schedule"] if row["cohort"] == "repeated_problems"]
        and groups == [row["case_id"] for row in report["case_outcomes"]["repeated_problems"]],
        "Cap-resample report does not confirm the exact eight exposed cases",
    )
    prior_groups = [row for batch in plan["schedule"] for row in batch]
    eval_groups = [
        row for cohort in source["evaluation/plan.json"]["schedule"].values() for row in cohort
    ]
    return groups, [
        *prior_groups,
        *cap_plan["schedule"],
        *eval_groups,
        *pilot._read(OLD_PILOT_EVAL)["schedule"],
    ]


def _schedule(
    tasks: dict[str, PublicTask], exposed: list[str], other_seeds: set[int]
) -> list[list[dict[str, Any]]]:
    def order(domain: str, cases: Any) -> list[str]:
        return sorted(cases, key=lambda case: (digest([VERSION, ORDER_SEED, domain, case]), case))

    special = dict(zip(EXPOSED_ATTEMPTS, order("exposed", exposed), strict=True))
    remaining = iter(order("first", tasks.keys() - set(exposed)))
    first: list[str] = []
    for attempt in range(1, LIMIT + 1):
        width = 2 if attempt == LIMIT else K
        if attempt in special:
            offset = int(digest([VERSION, ORDER_SEED, "exposed_slot", attempt]), 16) % width
            first.extend(special[attempt] if j == offset else next(remaining) for j in range(width))
        else:
            first.extend(next(remaining) for _ in range(width))
    eligible = tasks.keys() - set(exposed) - set(first[-2:])
    ordered = [(1, case) for case in first] + [(2, case) for case in order("second", eligible)[:2]]
    slots = [
        {
            "case_id": case,
            "epoch": epoch,
            "index": INDEX_BASE + i,
            "prefix_seed": PILOT_SEED + INDEX_BASE + i,
            "tail_seed": TAIL_SEED + INDEX_BASE + i,
        }
        for i, (epoch, case) in enumerate(ordered)
    ]
    batches = [slots[i : i + K] for i in range(0, len(slots), K)]
    seeds = {row[k] for row in slots for k in ("prefix_seed", "tail_seed")}
    pilot._require(
        len(first) == len(set(first)) == pilot.KEYS
        and set(first) == tasks.keys()
        and len(batches) == LIMIT
        and all(len({r["case_id"] for r in b}) == K for b in batches)
        and all(
            sum(r["case_id"] in exposed for r in b) == int(i in special)
            for i, b in enumerate(batches, 1)
        )
        and len(seeds) == 2 * LIMIT * K
        and not seeds & other_seeds,
        "Balanced first traversal, carry, or fresh seed domains changed",
    )
    return batches


def _plan(deadline: int) -> tuple[dict[str, Any], dict[str, PublicTask], dict[str, Any]]:
    release, tasks, keys = pilot._inputs()
    exposed, archived = _archive(keys)
    previous = [slot for batch in pilot._plan(release, tasks)["schedule"] for slot in batch]
    other_seeds = {
        row[k]
        for row in [*previous, *archived]
        for k in ("seed", "prefix_seed", "tail_seed")
        if k in row
    }
    plan = extended._plan(release, tasks, deadline)
    del plan["consecutive_high_cap_attempts"]
    del plan["planned_training_budget_seconds"]
    plan["source_sha256"][str(Path(__file__).resolve().relative_to(REPO))] = file_sha(
        Path(__file__)
    )
    plan.update(
        version=VERSION,
        max_attempts=LIMIT,
        max_updates=LIMIT,
        order_seed=ORDER_SEED,
        sampler_index_base=INDEX_BASE,
        schedule=_schedule(tasks, exposed, other_seeds),
        rolling_stops={
            "caps": {"window": 4, "stop_above": 38},
            "skips": {"window": 7, "stop_at_least": 5},
        },
        stopped_run={
            "files_sha256": OLD_PINS,
            "case_ids": exposed,
            "spaced_attempts": list(EXPOSED_ATTEMPTS),
        },
        earlier_pilot_eval_plan_sha256=file_sha(OLD_PILOT_EVAL),
        epoch_boundary={
            "attempt": 22,
            "carry": 2,
            "rule": "finish all 86, then rank second-pass cases excluding exposed and carried",
        },
    )
    return plan, tasks, keys


def preflight(root: Path, deadline_epoch: int) -> dict[str, Any]:
    root = root.resolve()
    path = root / "plan.json"
    if path.exists():
        pilot._require(
            pilot._read(path).get("version") == VERSION, "Use a separate balanced training root"
        )
    elif root.exists():
        pilot._require(
            not {p.name for p in root.iterdir()} - {".lock"}, "Use a new balanced training root"
        )
    plan, _, _ = _plan(deadline_epoch)
    _directory(root)
    with _locked(root):
        if not path.exists():
            pilot._require(
                not {p.name for p in root.iterdir()} - {".lock"}, "Use a new balanced training root"
            )
        _match_or_write(path, plan)
    return plan


def _prepared(root: Path) -> tuple[dict[str, Any], dict[str, PublicTask], dict[str, Any]]:
    path = root / "plan.json"
    frozen = pilot._read(path)
    pilot._require(frozen.get("version") == VERSION, "Use a separate balanced training root")
    result = _plan(frozen["deadline_epoch"])
    pilot._require(frozen == result[0], "Frozen balanced training plan changed")
    started = root / "training-started.json"
    if started.exists():
        pilot._require(
            pilot._read(started) == {"plan_sha256": file_sha(path)}, "Frozen admission changed"
        )
    return result


def _rolling(attempts: list[tuple[int, bool]]) -> dict[str, Any]:
    caps, skips = attempts[-4:], attempts[-7:]
    cap_total = sum(c for c, _ in caps)
    skip_total = sum(skip for _, skip in skips)
    return {
        "caps": {
            "attempts": len(caps),
            "total": cap_total,
            "stop": len(caps) == 4 and cap_total > 38,
        },
        "skips": {
            "attempts": len(skips),
            "total": skip_total,
            "stop": len(skips) == 7 and skip_total >= 5,
        },
    }


@dataclass
class Progress(extended.Progress):
    recent: list[tuple[int, bool]] = field(default_factory=list)

    def completed_stop(self) -> str | None:
        windows = _rolling(self.recent)
        if windows["caps"]["stop"]:
            return "rolling_cap_stop"
        if windows["skips"]["stop"]:
            return "rolling_skip_stop"
        if self.updates == LIMIT:
            return "update_cap"
        return "schedule_exhausted" if self.attempts == LIMIT else None


def _accept(root: Path, plan: dict[str, Any], progress: Progress) -> None:
    row = pilot._read(pilot._attempt(root, progress.attempts) / "result.json")
    recent = [*progress.recent, (row["gate"]["capped"], row["status"] == "skipped")][-7:]
    pilot._require(row["rolling"] == _rolling(recent), "Attempt rolling evidence changed")
    extended._accept(root, plan, progress)
    progress.recent = recent


def _history(root: Path, plan: dict[str, Any]) -> Progress:
    progress = Progress(policy=INITIAL)
    for i in range(LIMIT):
        folder = pilot._attempt(root, i)
        if not (folder / "result.json").exists():
            progress.blocked = pilot._claimed(folder)
            break
        _accept(root, plan, progress)
    allowed = {
        pilot._attempt(root, i).name
        for i in range(progress.attempts + int(progress.completed_stop() is None))
    }
    pilot._require(
        all(path.name in allowed for path in root.glob("attempt-*")),
        "Out-of-order or post-terminal attempt evidence",
    )
    return progress


def _final(root: Path, plan: dict[str, Any], progress: Progress, reason: str) -> dict[str, Any]:
    row = extended._final(root, plan, progress, reason)
    del row["consecutive_high_cap_attempts"]
    return {**row, "version": VERSION, "rolling": _rolling(progress.recent)}


def _seal(root: Path, plan: dict[str, Any], progress: Progress, reason: str) -> dict[str, Any]:
    path = root / "final.json"
    if path.exists():
        reason = pilot._read(path)["reason"]
    pilot._require(
        reason in ("sealed", "deadline") or reason == progress.completed_stop(),
        "Premature final selection",
    )
    latest = progress.checkpoint
    if latest is not None:
        pilot._checkpoint_body(root, (root / latest["relative_path"]).parent, latest, payload=True)
    report = _final(root, plan, progress, reason)
    _match_or_write(path, report)
    return report


def finalize(root: Path) -> dict[str, Any]:
    root = root.resolve(strict=True)
    pilot._require(
        pilot._read(root / "plan.json").get("version") == VERSION,
        "Use a separate balanced training root",
    )
    with _locked(root):
        plan, _, _ = _prepared(root)
        progress = _history(root, plan)
        fallback = "deadline" if (root / "deadline-stop.json").exists() else "sealed"
        return _seal(root, plan, progress, progress.completed_stop() or fallback)


def selected_checkpoint(root: Path) -> tuple[Path, dict[str, Any]]:
    root = root.resolve(strict=True)
    plan, _, _ = _prepared(root)
    progress = _history(root, plan)
    final = pilot._read(root / "final.json")
    reason = final["reason"]
    pilot._require(
        reason in ("sealed", "deadline") or reason == progress.completed_stop(),
        "Premature final selection",
    )
    checkpoint = progress.checkpoint
    if checkpoint is None:
        raise ValueError("Balanced run stopped without a verified adapter checkpoint")
    pilot._require(
        final == _final(root, plan, progress, reason),
        "Final selection differs from the verified prefix",
    )
    path = root / checkpoint["relative_path"]
    pilot._checkpoint_body(root, path.parent, checkpoint, payload=True)
    return path, checkpoint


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
    deadline: extended.Deadline,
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
        "Pinned zero-B or tokenizer identity changed",
    )
    base = base_evidence(model)
    _match_or_write(root / "base.json", base)
    opt = update.optimizer(model)
    _check_optimizer_steps(opt, 0)
    position = Position(pilot.BRANCH)
    if (latest := progress.checkpoint) is not None:
        path = root / latest["relative_path"]
        pilot._checkpoint_body(root, path.parent, latest, payload=True)
        position = state.load(path, model, opt, pilot._bindings(root, path.parent))
        pilot._require(
            position == Position(pilot.BRANCH, progress.updates)
            and state.optimizer_hash(opt) == latest["optimizer_sha256"],
            "Native checkpoint resume failed",
        )
        _check_optimizer_steps(opt, progress.updates)

    for index in range(progress.attempts, LIMIT):
        if (reason := progress.completed_stop()) is not None:
            return _seal(root, plan, progress, reason)
        deadline.check("before_attempt")
        folder = pilot._attempt(root, index)
        _directory(folder)
        pilot._require(
            not pilot._claimed(folder) and state.adapter_hash(model) == progress.policy,
            "Claimed attempt or wrong generating policy",
        )
        scheduled = plan["schedule"][index]
        batch, rewards, gate = extended._prepare_attempt(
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
            state.adapter_hash(model) == progress.policy, "Rollout changed the generating policy"
        )
        skipped = not gate["passed"]
        row = {
            "attempt": index + 1,
            "scheduled": scheduled,
            "before": progress.policy,
            "updates_before": progress.updates,
            "gate": gate,
            "status": "skipped" if skipped else "committed",
            "rolling": _rolling([*progress.recent, (gate["capped"], skipped)]),
            "consecutive_high_cap_attempts": progress.cap_streak + 1
            if gate["capped"] > pilot.MAX_CAPS
            else 0,
        }
        files = set(pilot.ATTEMPT_FILES)
        if not skipped:
            deadline.check("before_gradients")
            hook = opt.register_step_pre_hook(deadline.optimizer_hook(folder))
            try:
                opt, step = pilot._step(
                    root, folder, index, batch, rewards, gate, position, opt, torch, model, base
                )
            finally:
                hook.remove()
            row.update(step)
            files.update(pilot.STEP_FILES | {extended.ADMISSION_FILE})
            if progress.updates == 0:
                files.update(pilot.RELOAD_FILES)
        row["evidence_sha256"] = {name: file_sha(folder / name) for name in files}
        _write(folder / "result.json", row)
        _accept(root, plan, progress)
        print(
            f"Balanced attempt {index + 1}: {row['status']}, {progress.updates} updates", flush=True
        )
        if smoke and progress.updates == 1:
            report = _smoke(root, progress)
            _match_or_write(root / "smoke.json", report)
            if progress.completed_stop() is None:
                return report
    reason = progress.completed_stop()
    pilot._require(reason is not None, "Final attempt did not reach a bound")
    return _seal(root, plan, progress, cast(str, reason))


def train(root: Path, *, smoke: bool = False, resume: bool = False) -> dict[str, Any]:
    root = root.resolve(strict=True)
    pilot._require(
        pilot._read(root / "plan.json").get("version") == VERSION,
        "Use a separate balanced training root",
    )
    with _locked(root):
        plan, tasks, keys = _prepared(root)
        progress = _history(root, plan)
        if (root / "final.json").exists():
            return _seal(root, plan, progress, "sealed")
        if (reason := progress.completed_stop()) is not None:
            return _seal(root, plan, progress, reason)
        if (root / "deadline-stop.json").exists():
            return _seal(root, plan, progress, "deadline")
        if progress.blocked:
            raise ValueError(
                "Uncommitted optimizer claim. Use final to seal the last verified checkpoint"
            )
        smoke_path = root / "smoke.json"
        if smoke and progress.first is not None:
            report = _smoke(root, progress)
            _match_or_write(smoke_path, report)
            return report
        if not smoke:
            pilot._require(
                resume
                and smoke_path.is_file()
                and pilot._read(smoke_path) == _smoke(root, progress),
                "Use train --resume after the successful reload smoke",
            )
        elif (root / "training-started.json").exists():
            pilot._require(resume, "Use smoke --resume for interrupted pre-step rollouts")
        deadline = extended.Deadline(plan["deadline_epoch"])
        try:
            deadline.check("before_training_admission")
            return _run(root, plan, tasks, keys, progress, smoke=smoke, deadline=deadline)
        except extended.DeadlineReached as error:
            extended._record_deadline(root, plan, error)
            return _seal(root, plan, _history(root, plan), "deadline")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "smoke", "train", "final"):
        action = commands.add_parser(name)
        action.add_argument("root", type=Path)
        if name == "preflight":
            action.add_argument("--deadline-epoch", type=int, required=True)
        elif name in ("smoke", "train"):
            action.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "preflight":
        plan = preflight(args.root, args.deadline_epoch)
        report = {
            "plan": str(args.root / "plan.json"),
            "deadline_epoch": plan["deadline_epoch"],
            "max_attempts": LIMIT,
            "max_updates": LIMIT,
        }
    elif args.command == "final":
        report = finalize(args.root)
    else:
        report = train(args.root, smoke=args.command == "smoke", resume=args.resume)
    print(report, flush=True)


if __name__ == "__main__":
    main()
