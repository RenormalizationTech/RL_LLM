"""Train the fresh 8192-token fermionic GRPO lane with whole-G4 admission."""

from __future__ import annotations

import argparse
import math
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from cmt_rl.judge_contracts import decode_json, sha256
from tools.rlaif import fermionic_reserved_grpo as pilot
from tools.rlaif import fermionic_reserved_grpo_balanced as balanced
from tools.rlaif import fermionic_reserved_grpo_extended as extended
from tools.rlaif import fermionic_reserved_grpo_long_kernel as kernel
from tools.rlaif import fermionic_reserved_long_sampler as sampler
from tools.rlaif.answer_key_campaign import GPU, REPO, PublicTask
from tools.rlaif.answer_key_rewards import SOURCE as REWARD_SOURCE
from tools.rlaif.answer_key_rewards import reward_group
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_adapter_run import (
    ACTION_ORDER,
    _check_optimizer_steps,
    _directory,
    _is_sha,
    _locked,
    _match_or_write,
    _publish,
    _rational,
    _sync_directory,
    _write,
)
from tools.student_rl14b.contracts import Batch, Position, canonical, digest, file_sha
from tools.student_rl14b.rewards import CompleteUpdate
from tools.student_rl14b.runtime import INITIAL
from tools.student_rlvr_reserved.trajectories import MARKERS, ReservedSlot
from tools.student_rollout_screen import pairing

VERSION = "fermionic-reserved-grpo-long-v1"
ATTEMPTS, UPDATES = 28, 20
INDEX_BASE, ORDER_SEED = 5000, 1392454187
BRANCH = pilot.BRANCH
SMOKE_TELEMETRY = "smoke-telemetry.json"


def _plan(deadline: int) -> tuple[dict[str, Any], dict[str, PublicTask], dict[str, Any]]:
    release, tasks, keys = pilot._inputs()
    exposed, _ = balanced._archive(keys)
    pilot._require(
        (sampler.CAP, sampler.RESERVE, sampler.FIRST_PREFIX, sampler.THINK_PREFIX)
        == (8192, 256, 3840, 7936),
        "Long sampler profile changed",
    )

    def order(domain: str, cases: Any) -> list[str]:
        return sorted(cases, key=lambda case: (digest([VERSION, ORDER_SEED, domain, case]), case))

    spread = dict(zip(balanced.EXPOSED_ATTEMPTS, order("exposed", exposed), strict=True))
    remaining = iter(order("first", tasks.keys() - set(exposed)))
    first: list[str] = []
    for attempt in range(1, 23):
        width = 2 if attempt == 22 else 4
        offset = int(digest([VERSION, ORDER_SEED, "slot", attempt]), 16) % width
        first.extend(
            spread[attempt] if attempt in spread and j == offset else next(remaining)
            for j in range(width)
        )
    second = order("second", tasks.keys())
    carry = [case for case in second if case not in set(first[-2:]) | set(exposed)][:2]
    second = carry + [case for case in second if case not in carry]
    ordered = [(1, case) for case in first] + [(2, case) for case in second]
    slots: list[dict[str, Any]] = [
        {
            "case_id": case,
            "epoch": epoch,
            "index": INDEX_BASE + i,
            **sampler.stage_seeds(INDEX_BASE + i),
        }
        for i, (epoch, case) in enumerate(ordered[: ATTEMPTS * 4])
    ]
    batches = [slots[i : i + 4] for i in range(0, len(slots), 4)]
    seed_fields = {"prefix_seed", "extension_seed", "tail_seed"}
    seeds = [row[k] for row in slots for k in seed_fields]
    pilot._require(
        len(first) == len(set(first)) == 86
        and set(first) == tasks.keys()
        and len(batches) == ATTEMPTS
        and all(len({row["case_id"] for row in b}) == 4 for b in batches)
        and all(set(sampler.stage_seeds(row["index"])) == seed_fields for row in slots)
        and len(seeds) == len(set(seeds))
        and all(type(s) is int and 0 <= s < 2**63 for s in seeds),
        "Invalid epoch boundary, K4, or stage seeds",
    )
    plan = extended._plan(release, tasks, deadline)
    for key in ("consecutive_high_cap_attempts", "planned_training_budget_seconds"):
        del plan[key]
    for source in (
        Path(__file__),
        Path(kernel.__file__),
        Path(sampler.__file__),
        Path(balanced.__file__),
    ):
        plan["source_sha256"][str(source.resolve().relative_to(REPO))] = file_sha(source)
    plan.update(
        version=VERSION,
        max_updates=UPDATES,
        max_attempts=ATTEMPTS,
        order_seed=ORDER_SEED,
        sampler_index_base=INDEX_BASE,
        schedule=batches,
        sampler={
            "cap": 8192,
            "reserve": 256,
            "first_prefix": 3840,
            "think_prefix": 7936,
            "draws": 4,
            "forced_close_ids": list(MARKERS.close),
        },
        gates={
            "minimum_qualified_groups": 2,
            "uncapped_parsed": "all",
            "requires_parsed_correct_and_incorrect": True,
            "max_post_update_kl": 0.1,
        },
        rolling_stops={
            "caps": {"window": 4, "stop_above": 24},
            "skips": {"window": 7, "stop_at_least": 5},
        },
        stopped_run={
            "files_sha256": balanced.OLD_PINS,
            "case_ids": exposed,
            "spaced_attempts": list(balanced.EXPOSED_ATTEMPTS),
        },
        epoch_boundary={"attempt": 22, "carry": 2},
    )
    return plan, tasks, keys


@dataclass(frozen=True)
class LongSlot(ReservedSlot):
    extension_seed: int

    def training_ids(self) -> tuple[tuple[int, ...], tuple[bool, ...]]:
        ids = self.completion_ids
        sampler.validate_draw(
            {
                "token_ids": list(ids),
                "capped": self.truncated,
                "forced_close": self.inserted_close,
                "prefix_state": pairing_state(ids),
                "text": "",
            }
        )
        pilot._require(
            all(t < 151936 for t in ids)
            and bool(self.prompt_ids)
            and all(type(t) is int and 0 <= t < 151936 for t in self.prompt_ids)
            and MARKERS.open_id not in self.prompt_ids
            and MARKERS.close[0] not in self.prompt_ids,
            "Invalid long prompt tokens",
        )
        mask = [True] * len(ids)
        if self.inserted_close:
            mask[7936:7938] = [False, False]
        return ids, tuple(mask)


def pairing_state(ids: tuple[int, ...]) -> str:
    prefix = ids[:7936]
    if any(t in pairing.EOS for t in prefix):
        return "completed"
    marker = next((t for t in reversed(prefix) if t in (MARKERS.open_id, MARKERS.close[0])), None)
    return {
        MARKERS.open_id: "thinking_open",
        MARKERS.close[0]: "thinking_closed",
        None: "thinking_unmarked",
    }[marker]


class LongBatch(Batch):
    def check(self) -> None:
        groups = [self.slots[i : i + 4] for i in range(0, len(self.slots), 4)]
        pilot._require(
            self.branch == BRANCH
            and 0 <= self.update < UPDATES
            and _is_sha(self.policy_sha256)
            and len({s.request_id for s in self.slots}) == len(self.slots)
            and len(self.slots) in (8, 12, 16)
            and len({s.slot_id for s in self.slots}) == len(self.slots)
            and len({g[0].problem_id for g in groups}) == len(groups)
            and file_sha(self.persisted) == self.persisted_sha256
            and self.persisted.read_bytes()
            == pilot._batch_bytes(self.update, self.policy_sha256, self.slots),
            "Invalid persisted variable-K4 batch",
        )
        for group in groups:
            pilot._require(all(isinstance(s, LongSlot) for s in group), "Long slots required")
            slots = cast(tuple[LongSlot, ...], group)
            pilot._require(
                [s.sample for s in slots] == list(range(4))
                and len(
                    {
                        (s.problem_id, s.prompt_ids, s.seed, s.extension_seed, s.tail_seed)
                        for s in slots
                    }
                )
                == 1,
                "Invalid original G4 order",
            )
            for slot in slots:
                slot.training_ids()


class LongRewards(CompleteUpdate):
    def check(self, batch: Batch) -> None:
        pilot._require(
            self.batch_sha256 == batch.persisted_sha256
            and len(batch.slots) == 4 * len(self.groups),
            "Unbound G4 rewards",
        )
        for i, group in enumerate(self.groups):
            slots = batch.slots[4 * i : 4 * i + 4]
            pilot._require(
                group.source == REWARD_SOURCE
                and _is_sha(group.evidence_sha256)
                and group.slot_ids == tuple(s.slot_id for s in slots)
                and all(
                    type(v) is float and v in (0, 1) and (not s.truncated or v == 0)
                    for s, v in zip(slots, group.values, strict=True)
                ),
                "Invalid binary original-slot rewards",
            )


def _materialize(
    folder: Path, schedule: Any, policy: str, update: int, tasks: Any, keys: Any
) -> tuple[list[LongSlot], LongRewards, dict[str, Any]]:
    eligible, groups, observed = [], [], []
    for i, spec in enumerate(schedule):
        path = folder / f"group-{i}.json"
        row = pilot._read(path)
        case = spec["case_id"]
        key_record = keys[case]
        key = _rational(key_record["key"])
        pilot._require(
            all(row[k] == v for k, v in spec.items())
            and row["policy_sha256"] == policy
            and row["prompt_sha256"] == digest(tasks[case].prompt)
            and len(row["draws"]) == 4,
            "Unbound long rollout",
        )
        slots, texts, values = [], [], []
        for j, draw in enumerate(row["draws"]):
            sampler.validate_draw(draw)
            sid = digest([VERSION, spec["index"], case, j])
            slot = LongSlot(
                sid,
                case,
                pilot.FAMILY,
                j,
                case,
                sid,
                tuple(row["prompt_ids"]),
                tuple(draw["token_ids"]),
                draw["capped"],
                spec["prefix_seed"],
                spec["tail_seed"],
                draw["forced_close"],
                spec["extension_seed"],
            )
            slot.training_ids()
            slots.append(slot)
            texts.append(draw["text"])
            values.append(None if slot.truncated else final_answer(draw["text"]))
        capped = sum(s.truncated for s in slots)
        parsed = sum(v is not None for v in values)
        qualified = (
            parsed == 4 - capped
            and key in values
            and any(v is not None and v != key for v in values)
        )
        proof = {
            "case_id": case,
            "teacher": key_record,
            "rollout_sha256": file_sha(path),
            "capped": capped,
            "parsed": parsed,
            "qualified": qualified,
            "values": [str(v) if v is not None else None for v in values],
        }
        observed.append(proof)
        if qualified:
            eligible.extend(slots)
            groups.append(reward_group(slots, texts, key, digest(proof)))
    slots = eligible if len(groups) >= 2 else []
    raw = pilot._batch_bytes(update, policy, slots)
    rewards = LongRewards(sha256(raw), tuple(groups) if slots else ())
    evidence = {
        "batch_sha256": rewards.batch_sha256,
        "groups": [asdict(g) for g in rewards.groups],
        "observed": observed,
        "qualified_groups": len(groups),
        "capped": sum(g["capped"] for g in observed),
    }
    return slots, rewards, evidence


def _rolling(recent: list[tuple[int, bool]]) -> dict[str, Any]:
    row = balanced._rolling(recent)
    caps = row["caps"]
    caps["stop"] = caps["attempts"] == 4 and caps["total"] > 24
    return row


@dataclass
class Progress(balanced.Progress):
    def completed_stop(self) -> str | None:
        windows = _rolling(self.recent)
        if windows["caps"]["stop"]:
            return "rolling_cap_stop"
        if windows["skips"]["stop"]:
            return "rolling_skip_stop"
        if self.updates == UPDATES:
            return "update_cap"
        return "schedule_exhausted" if self.attempts == ATTEMPTS else None


def _actions(
    rows: Any, count: int, update: int, before: str, previous: str | None, manifest: dict[str, Any]
) -> None:
    pilot._require(
        tuple(r["kind"] for r in rows) == kernel.ACTIONS
        and all((r["groups"], r["trajectories"]) == (count, 4 * count) for r in rows),
        "Invalid native variable-K action evidence",
    )
    # Reuse the pilot's hash-chain validator after checking the actual action names above.
    normalized = [{**row, "kind": name} for row, name in zip(rows, ACTION_ORDER, strict=True)]
    pilot._actions(normalized, update, before, previous, manifest)


def _accept(root: Path, plan: dict[str, Any], tasks: Any, keys: Any, progress: Progress) -> None:
    i = progress.attempts
    folder = pilot._attempt(root, i)
    path = folder / "result.json"
    result_sha = file_sha(path)
    row = pilot._read(path, result_sha)
    scheduled = plan["schedule"][i]
    pilot._require(
        progress.completed_stop() is None
        and row["attempt"] == i + 1
        and row["scheduled"] == scheduled
        and row["before"] == progress.policy
        and row["updates_before"] == progress.updates,
        "Invalid attempt transition",
    )
    slots, rewards, evidence = _materialize(
        folder, scheduled, progress.policy, progress.updates, tasks, keys
    )
    committed = bool(slots)
    names = set(pilot.ATTEMPT_FILES)
    if committed:
        names |= pilot.STEP_FILES | {extended.ADMISSION_FILE}
        if progress.updates == 0:
            names |= pilot.RELOAD_FILES | {SMOKE_TELEMETRY}
    recent = [*progress.recent, (evidence["capped"], not committed)][-7:]
    pilot._require(
        row["status"] == ("committed" if committed else "skipped")
        and row["rolling"] == _rolling(recent)
        and row["qualified_groups"] == evidence["qualified_groups"]
        and row["capped"] == evidence["capped"]
        and row["evidence_sha256"] == {name: file_sha(folder / name) for name in names}
        and (folder / "rewards.json").read_bytes() == canonical(evidence)
        and (folder / "batch.json").read_bytes()
        == pilot._batch_bytes(progress.updates, progress.policy, slots),
        "Attempt evidence or G4 admission changed",
    )
    if committed:
        pins = row["evidence_sha256"]
        claim = pilot._claim(
            i + 1, progress.updates, progress.policy, rewards.batch_sha256, pins["rewards.json"]
        )
        admission = pilot._read(folder / extended.ADMISSION_FILE, pins[extended.ADMISSION_FILE])
        info = row["checkpoint"]
        pilot._require(
            pilot._read(folder / "step-claim.json", pins["step-claim.json"]) == claim
            and admission["claim_sha256"] == pins["step-claim.json"]
            and admission["deadline_epoch"] == plan["deadline_epoch"]
            and admission["observed_epoch"] < plan["deadline_epoch"]
            and info["updates"] == progress.updates + 1
            and info["adapter_sha256"] != progress.policy
            and math.isfinite(row["post_update_kl"])
            and row["post_update_kl"] <= pilot.MAX_KL,
            "Invalid verified step or deadline admission",
        )
        manifest = pilot._checkpoint_body(root, folder, info, payload=False)
        previous = progress.checkpoint["optimizer_sha256"] if progress.checkpoint else None
        _actions(
            pilot._read(folder / "actions.json"),
            len(rewards.groups),
            progress.updates,
            progress.policy,
            previous,
            manifest,
        )
        checkpoint = {**info, "result_sha256": result_sha}
        if progress.updates == 0:
            pilot._require(
                row["reload_verified"] is True
                and pins["logits-before.f32"] == pins["logits-after.f32"],
                "Missing first reload",
            )
            progress.first = checkpoint
        progress.policy = info["adapter_sha256"]
        progress.checkpoint = checkpoint
        progress.updates += 1
    else:
        pilot._require(not pilot._claimed(folder), "Skipped attempt has a claim")
    progress.recent = recent
    progress.attempts += 1


def _step(
    root: Path,
    folder: Path,
    index: int,
    batch: LongBatch,
    rewards: LongRewards,
    position: Position,
    opt: Any,
    torch: Any,
    model: Any,
    base: Any,
    deadline: extended.Deadline,
) -> tuple[Any, dict[str, Any]]:
    from tools.rlaif.answer_key_student import post_update_kl
    from tools.student_rl14b import state, update
    from tools.student_rl14b.smoke import base_evidence, check_base
    from tools.student_rlvr_reserved.optimizer import ReservedBackend

    batch.check()
    rewards.check(batch)
    deadline.check("before_gradients")
    previous = state.optimizer_hash(opt)
    _write(
        folder / "step-claim.json",
        pilot._claim(
            index + 1,
            position.next_update,
            batch.policy_sha256,
            batch.persisted_sha256,
            file_sha(folder / "rewards.json"),
        ),
    )
    actions: list[dict[str, Any]] = []
    hook = opt.register_step_pre_hook(deadline.optimizer_hook(folder))
    try:
        objective = kernel.apply(
            model, opt, batch, rewards, position, ReservedBackend(model), actions
        )
    finally:
        hook.remove()
        _write(folder / "actions.json", actions)
    after = state.adapter_hash(model)
    pilot._require(
        position.next_update == batch.update + 1
        and after != batch.policy_sha256
        and objective["preclip_norm"] > 0,
        "Native step failed to move the adapter",
    )
    _check_optimizer_steps(opt, position.next_update)
    base_check = check_base(base, base_evidence(model))
    kl = post_update_kl(torch, model, cast(Any, batch))
    if not math.isfinite(kl) or kl > pilot.MAX_KL:
        raise ArithmeticError(f"Post-update masked KL exceeds {pilot.MAX_KL}: {kl}")
    path = folder / "checkpoint"
    bindings = pilot._bindings(root, folder)
    manifest = state.save(path, model, opt, position, bindings)
    _actions(actions, len(rewards.groups), batch.update, batch.policy_sha256, previous, manifest)
    if batch.update == 0:
        original_logits = pilot._probe(torch, model, batch.slots[0].prompt_ids)
        _publish(folder / "logits-before.f32", original_logits)
        fresh = update.optimizer(model)
        _check_optimizer_steps(fresh, 0)
        with torch.no_grad():
            param = fresh.param_groups[0]["params"][0]
            at = (0,) * param.ndim
            param[at] = 1.0 if param[at].item() == 0.0 else 0.0
        pilot._require(state.adapter_hash(model) != after, "Reload probe must disturb live weights")
        restored = state.load(path, model, fresh, bindings)
        logits = pilot._probe(torch, model, batch.slots[0].prompt_ids)
        _publish(folder / "logits-after.f32", logits)
        pilot._require(
            restored == position
            and logits == original_logits
            and state.adapter_hash(model) == after
            and state.optimizer_hash(fresh) == manifest["optimizer_sha256"],
            "First long checkpoint failed native reload",
        )
        _check_optimizer_steps(fresh, position.next_update)
        opt = fresh
    for entry in path.iterdir():
        with entry.open("rb") as stream:
            os.fsync(stream.fileno())
    _sync_directory(path)
    _sync_directory(folder)
    return opt, {
        "checkpoint": {
            "relative_path": str(path.relative_to(root)),
            "updates": position.next_update,
            "adapter_sha256": after,
            "optimizer_sha256": manifest["optimizer_sha256"],
            "manifest_sha256": file_sha(path / "manifest.json"),
        },
        "objective": objective,
        "post_update_kl": kl,
        "base": base_check,
        "reload_verified": batch.update == 0,
    }


def preflight(root: Path, deadline_epoch: int) -> dict[str, Any]:
    root = root.resolve()
    path = root / "plan.json"
    if path.exists():
        pilot._require(
            pilot._read(path).get("version") == VERSION, "Use a separate long training root"
        )
    elif root.exists():
        pilot._require(
            not {p.name for p in root.iterdir()} - {".lock"}, "Use a new long training root"
        )
    plan, _, _ = _plan(deadline_epoch)
    _directory(root)
    with _locked(root):
        if not path.exists():
            pilot._require(
                not {p.name for p in root.iterdir()} - {".lock"}, "Use a new long training root"
            )
        _match_or_write(path, plan)
    return plan


def _prepared(root: Path) -> tuple[dict[str, Any], dict[str, PublicTask], dict[str, Any]]:
    path = root / "plan.json"
    frozen = pilot._read(path)
    pilot._require(frozen.get("version") == VERSION, "Use a separate long training root")
    result = _plan(frozen["deadline_epoch"])
    pilot._require(frozen == result[0], "Frozen long training plan changed")
    started = root / "training-started.json"
    if started.exists():
        pilot._require(
            pilot._read(started) == {"plan_sha256": file_sha(path)}, "Frozen admission changed"
        )
    return result


def _history(root: Path, plan: dict[str, Any], tasks: Any, keys: Any) -> Progress:
    progress = Progress(policy=INITIAL)
    for i in range(ATTEMPTS):
        folder = pilot._attempt(root, i)
        if not (folder / "result.json").exists():
            progress.blocked = pilot._claimed(folder)
            break
        _accept(root, plan, tasks, keys, progress)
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
        "Use a separate long training root",
    )
    with _locked(root):
        plan, tasks, keys = _prepared(root)
        progress = _history(root, plan, tasks, keys)
        fallback = "deadline" if (root / "deadline-stop.json").exists() else "sealed"
        return _seal(root, plan, progress, progress.completed_stop() or fallback)


def selected_checkpoint(root: Path) -> tuple[Path, dict[str, Any]]:
    root = root.resolve(strict=True)
    plan, tasks, keys = _prepared(root)
    progress = _history(root, plan, tasks, keys)
    final = pilot._read(root / "final.json")
    reason = final["reason"]
    pilot._require(
        reason in ("sealed", "deadline") or reason == progress.completed_stop(),
        "Premature final selection",
    )
    checkpoint = progress.checkpoint
    if checkpoint is None:
        raise ValueError("Long run stopped without a verified adapter checkpoint")
    pilot._require(
        final == _final(root, plan, progress, reason),
        "Final selection differs from the verified prefix",
    )
    path = root / checkpoint["relative_path"]
    pilot._checkpoint_body(root, path.parent, checkpoint, payload=True)
    return path, checkpoint


def _smoke(root: Path, progress: Progress) -> dict[str, Any]:
    report = pilot._smoke(root, progress)
    folder = (root / report["checkpoint"]["relative_path"]).parent
    telemetry = folder / SMOKE_TELEMETRY
    return {
        **report,
        "version": VERSION,
        "telemetry": pilot._read(telemetry),
        "telemetry_sha256": file_sha(telemetry),
    }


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

    for index in range(progress.attempts, ATTEMPTS):
        if (reason := progress.completed_stop()) is not None:
            return _seal(root, plan, progress, reason)
        deadline.check("before_attempt")
        measuring = progress.updates == 0
        started = time.monotonic()
        device = next(model.parameters()).device
        cuda = device.type == "cuda"
        if measuring and cuda:
            torch.cuda.reset_peak_memory_stats(device)
        folder = pilot._attempt(root, index)
        _directory(folder)
        pilot._require(
            not pilot._claimed(folder) and state.adapter_hash(model) == progress.policy,
            "Claimed attempt or wrong generating policy",
        )
        scheduled = plan["schedule"][index]
        for j, spec in enumerate(scheduled):
            deadline.check("before_rollout_group")
            path = folder / f"group-{j}.json"
            task = tasks[spec["case_id"]]
            if not path.exists():
                ids, draws = sampler.sample(torch, model, tokenizer, task, spec["index"])
                _write(
                    path,
                    {
                        **spec,
                        "policy_sha256": progress.policy,
                        "prompt_sha256": digest(task.prompt),
                        "prompt_ids": ids,
                        "draws": draws,
                    },
                )
            row = pilot._read(path)
            pilot._require(
                row["prompt_ids"] == pilot._prompt_ids(tokenizer, task) and len(row["draws"]) == 4,
                "Long sampler changed the original prompt",
            )
            for draw in row["draws"]:
                sampler.validate_draw(draw)
                pilot._require(
                    draw["text"]
                    == pilot._visible(tokenizer, tuple(draw["token_ids"]), draw["capped"]),
                    "Long scorer-visible decode changed",
                )
        pilot._require(state.adapter_hash(model) == progress.policy, "Long sampling changed policy")
        slots, rewards, evidence = _materialize(
            folder, scheduled, progress.policy, progress.updates, tasks, keys
        )
        batch_file = folder / "batch.json"
        _match_or_write(
            batch_file, decode_json(pilot._batch_bytes(progress.updates, progress.policy, slots))
        )
        _match_or_write(folder / "rewards.json", evidence)
        skipped = not slots
        row = {
            "attempt": index + 1,
            "scheduled": scheduled,
            "updates_before": progress.updates,
            "before": progress.policy,
            "status": "skipped" if skipped else "committed",
            "qualified_groups": evidence["qualified_groups"],
            "capped": evidence["capped"],
            "rolling": _rolling([*progress.recent, (evidence["capped"], skipped)]),
        }
        names = set(pilot.ATTEMPT_FILES)
        if slots:
            batch = LongBatch(
                progress.updates,
                BRANCH,
                progress.policy,
                tuple(slots),
                batch_file,
                rewards.batch_sha256,
            )
            step_started = time.monotonic()
            try:
                opt, step = _step(
                    root, folder, index, batch, rewards, position, opt, torch, model, base, deadline
                )
            except torch.OutOfMemoryError:
                _write(
                    folder / "oom.json",
                    {
                        "stage": "admitted_update",
                        "attempt": index + 1,
                        "elapsed_seconds": time.monotonic() - step_started,
                    },
                )
                raise
            row.update(step)
            names |= pilot.STEP_FILES | {extended.ADMISSION_FILE}
            if progress.updates == 0:
                finished = time.monotonic()
                telemetry = {
                    "attempt_elapsed_seconds": finished - started,
                    "update_kl_reload_elapsed_seconds": finished - step_started,
                    "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
                    if cuda
                    else None,
                    "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)
                    if cuda
                    else None,
                }
                _write(folder / SMOKE_TELEMETRY, telemetry)
                names |= pilot.RELOAD_FILES | {SMOKE_TELEMETRY}
        row["evidence_sha256"] = {name: file_sha(folder / name) for name in names}
        _write(folder / "result.json", row)
        _accept(root, plan, tasks, keys, progress)
        print(f"Long attempt {index + 1}: {row['status']}, {progress.updates} updates", flush=True)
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
        "Use a separate long training root",
    )
    with _locked(root):
        plan, tasks, keys = _prepared(root)
        progress = _history(root, plan, tasks, keys)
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
            return _seal(root, plan, _history(root, plan, tasks, keys), "deadline")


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
            "max_attempts": ATTEMPTS,
            "max_updates": UPDATES,
        }
    elif args.command == "final":
        report = finalize(args.root)
    else:
        report = train(args.root, smoke=args.command == "smoke", resume=args.resume)
    print(report, flush=True)


if __name__ == "__main__":
    main()
