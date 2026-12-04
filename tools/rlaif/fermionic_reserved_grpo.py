"""Train a bounded rank-8 adapter using audited keys and native reserved-thinking rollouts."""

from __future__ import annotations

import argparse
import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from cmt_rl.judge_contracts import decode_json, sha256
from tools.rlaif import fermionic_warmstart_reasoning as pilot
from tools.rlaif.answer_key_campaign import GPU, REPO, PublicTask
from tools.rlaif.answer_key_rewards import AnswerKeyBatch, AnswerKeyUpdate, reward_group
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_adapter_run import (
    ACTION_ORDER,
    Campaign,
    _check_optimizer_steps,
    _checkpoint,
    _directory,
    _is_sha,
    _locked,
    _match_or_write,
    _publish,
    _rational,
    _sync_directory,
    _training_data,
    _write,
)
from tools.rlaif.fermionic_warmstart_screen import DRAWS as PILOT_DRAWS
from tools.rlaif.fermionic_warmstart_screen import SEED as PILOT_SEED
from tools.rlaif.fermionic_warmstart_screen import SOURCE, SOURCE_SHA
from tools.student_rl14b.contracts import Position, Slot, canonical, digest, file_sha
from tools.student_rl14b.runtime import INITIAL
from tools.student_rlvr_reserved.trajectories import MARKERS, ReservedSlot
from tools.student_rollout_screen import pairing

VERSION = "fermionic-reserved-grpo-v1"
BRANCH = "rlaif_fermionic_reserved_grpo"
FAMILY = "fermionic_normal_order_length4"
KEYS = 86
GROUPS = DRAWS = 4
ATTEMPTS, MAX_UPDATES = 12, 4
CAP, RESERVE = 4096, 256
ORDER_SEED = 226329017
INDEX_BASE = 414235512
MAX_CAPS, MIN_MIXED = 8, 1
MIN_UNCAPPED_PARSED = Fraction(9, 10)
MAX_KL = 0.1
GROUP_FILES = {f"group-{i}.json" for i in range(GROUPS)}
ATTEMPT_FILES = GROUP_FILES | {"batch.json", "rewards.json"}
STEP_FILES = {"step-claim.json", "actions.json"}
RELOAD_FILES = {"logits-before.f32", "logits-after.f32"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read(path: Path, expected: str | None = None) -> Any:
    _require(path.resolve() == path, f"Use a nonsymlink evidence path at {path}")
    raw = path.read_bytes()
    _require(expected is None or sha256(raw) == expected, f"Evidence changed at {path}")
    return decode_json(raw)


def _inputs() -> tuple[dict[str, Any], dict[str, PublicTask], dict[str, Any]]:
    source = Campaign.load(SOURCE)
    _require(source.protocol_sha256 == SOURCE_SHA, "Audited 86-key release protocol changed")
    tasks, keys = _training_data(source)
    _require(
        len(tasks) == len(keys) == KEYS and tasks.keys() == keys.keys(),
        "Require the exact audited 86 fermionic cases",
    )
    for case, row in keys.items():
        verifier = row.get("verifier_receipt")
        stage = row.get("stage")
        bound_verifier = (stage == "draft" and _is_sha(verifier)) or (
            stage == "backstop"
            and isinstance(verifier, list)
            and len(verifier) == 2
            and all(_is_sha(pin) for pin in verifier)
            and len(set(verifier)) == 2
        )
        _require(
            _rational(row["key"]) != 0
            and bound_verifier
            and all(_is_sha(row.get(key)) for key in ("teacher_audit_sha256", "draft_receipt")),
            f"Missing nonzero key or teacher receipt provenance for {case}",
        )
    return (
        {
            "protocol_sha256": SOURCE_SHA,
            "public_sha256": source.protocol["training_public_sha256"],
            "keys_sha256": source.protocol["training_keys_sha256"],
            "count": KEYS,
        },
        tasks,
        keys,
    )


def _plan(release: dict[str, Any], tasks: dict[str, PublicTask]) -> dict[str, Any]:
    _require(
        (pilot.CAP, pilot.TAIL, PILOT_DRAWS) == (CAP, RESERVE, DRAWS),
        "Pilot B4 sampler budget changed",
    )
    _require(
        (pairing.CAP, pairing.RESERVE) == (CAP, RESERVE), "Native reserved-slot budget changed"
    )
    ranked = sorted(tasks, key=lambda case: (digest([VERSION, ORDER_SEED, case]), case))
    groups = []
    for i, case in enumerate(ranked[: ATTEMPTS * GROUPS]):
        index = INDEX_BASE + i
        groups.append(
            {
                "case_id": case,
                "index": index,
                "prefix_seed": PILOT_SEED + index,
                "tail_seed": pilot.TAIL_SEED + index,
            }
        )
    schedule = [groups[i : i + GROUPS] for i in range(0, len(groups), GROUPS)]
    seeds = [group[key] for group in groups for key in ("prefix_seed", "tail_seed")]
    _require(
        len(schedule) == ATTEMPTS and len(seeds) == len(set(seeds)),
        "Invalid frozen attempt or seed domain",
    )
    files = (
        "tools/rlaif/fermionic_reserved_grpo.py",
        "tools/rlaif/fermionic_warmstart_reasoning.py",
        "tools/rlaif/fermionic_warmstart_screen.py",
        "tools/rlaif/fermionic_student_smoke.py",
        "tools/rlaif/fermionic_adapter_run.py",
        "tools/rlaif/answer_key_student.py",
        "tools/rlaif/answer_key_rewards.py",
        "tools/rlaif/canonical_tasks.py",
        "tools/sft_p1_reserved_policy.py",
        "tools/sft_p1_thinking_budget.py",
        "tools/student_rlvr_reserved/trajectories.py",
        "tools/student_rlvr_reserved/optimizer.py",
        "tools/student_rollout_screen/pairing.py",
        "tools/student_rl14b/contracts.py",
        "tools/student_rl14b/state.py",
        "tools/student_rl14b/update.py",
        "tools/student_rl14b/runtime.py",
        "tools/student_rl14b/smoke.py",
        "tools/student_feasibility/gpu_kernel_14b.py",
        "tools/student_feasibility/runtime_14b_r3.py",
        "results/reviews/model_cache_audit_qwen3_14b_v1.json",
    )
    return {
        "version": VERSION,
        "branch": BRANCH,
        "key_release": release,
        "initial_adapter_sha256": INITIAL,
        "rank": 8,
        "alpha": 16,
        "gpu": GPU,
        "sampler": {
            "cap": CAP,
            "reserve": RESERVE,
            "draws": DRAWS,
            "think_open_id": MARKERS.open_id,
            "forced_close_ids": list(MARKERS.close),
        },
        "gates": {
            "minimum_uncapped_parsed_rate": float(MIN_UNCAPPED_PARSED),
            "max_capped_per_attempt": MAX_CAPS,
            "minimum_correctly_mixed_groups": MIN_MIXED,
            "max_post_update_kl": MAX_KL,
        },
        "max_updates": MAX_UPDATES,
        "max_attempts": ATTEMPTS,
        "groups_per_attempt": GROUPS,
        "order_seed": ORDER_SEED,
        "sampler_index_base": INDEX_BASE,
        "schedule": schedule,
        "unscheduled_case_ids": ranked[ATTEMPTS * GROUPS :],
        "source_sha256": {name: file_sha(REPO / name) for name in files},
    }


def preflight(root: Path) -> dict[str, Any]:
    release, tasks, _ = _inputs()
    plan = _plan(release, tasks)
    root = root.resolve()
    _require(not root.is_relative_to(SOURCE), "Use a separate output root")
    _directory(root)
    path = root / "plan.json"
    if not path.exists():
        _require(
            not {p.name for p in root.iterdir()} - {".lock"},
            "Preflight requires a new empty pilot root",
        )
    with _locked(root):
        if not path.exists():
            _require(
                not {p.name for p in root.iterdir()} - {".lock"},
                "Preflight requires a new empty pilot root",
            )
        _match_or_write(path, plan)
    return plan


def _prepared(root: Path) -> tuple[dict[str, Any], dict[str, PublicTask], dict[str, Any]]:
    release, tasks, keys = _inputs()
    plan = _plan(release, tasks)
    _require(_read(root / "plan.json") == plan, "Frozen reserved GRPO plan changed")
    return plan, tasks, keys


def _attempt(root: Path, index: int) -> Path:
    return root / f"attempt-{index + 1:03d}"


def _batch_bytes(index: int, policy: str, slots: Sequence[Slot]) -> bytes:
    return canonical(
        {
            "update": index,
            "branch": BRANCH,
            "policy_sha256": policy,
            "slots": [asdict(slot) for slot in slots],
        }
    )


class ReservedBatch(AnswerKeyBatch):
    def check(self) -> None:
        _require(
            self.branch == BRANCH
            and 0 <= self.update < MAX_UPDATES
            and _is_sha(self.policy_sha256)
            and len(self.slots)
            == len({row.slot_id for row in self.slots})
            == len({row.request_id for row in self.slots})
            == GROUPS * DRAWS,
            "Expected a complete reserved K4G4 batch",
        )
        cases = set()
        for i in range(0, len(self.slots), DRAWS):
            group = self.slots[i : i + DRAWS]
            _require(
                all(isinstance(slot, ReservedSlot) for slot in group),
                "Require native reserved slots",
            )
            slots = cast(tuple[ReservedSlot, ...], group)
            _require(
                [slot.sample for slot in slots] == list(range(DRAWS))
                and len({(s.problem_id, s.prompt_ids, s.seed, s.tail_seed) for s in slots}) == 1
                and all(s.group_id == s.problem_id and s.family == FAMILY for s in slots),
                "Reserved seed or training group order changed",
            )
            cases.add(slots[0].problem_id)
            for slot in slots:
                slot.training_ids()
        _require(
            len(cases) == GROUPS
            and file_sha(self.persisted) == self.persisted_sha256
            and self.persisted.read_bytes()
            == _batch_bytes(self.update, self.policy_sha256, self.slots),
            "Persisted K4G4 batch changed",
        )


def _prompt_ids(tokenizer: Any, task: PublicTask) -> list[int]:
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": task.prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    # The pilot checks the generated prefix. ReservedSlot also inspects the prompt.
    _require(
        MARKERS.open_id not in ids and MARKERS.close[0] not in ids,
        "Prompt contains a marker that can change the native reservation decision",
    )
    return list(ids)


def _visible(tokenizer: Any, ids: tuple[int, ...], capped: bool) -> str:
    visible = ids if capped else ids[:-1]
    if MARKERS.close[0] in visible:
        close = max(i for i, token in enumerate(visible) if token == MARKERS.close[0])
        visible = visible[close + 1 :]
    elif MARKERS.open_id in visible:
        visible = ()
    return str(
        tokenizer.decode(visible, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    )


def _rollout(
    path: Path,
    spec: dict[str, Any],
    task: PublicTask,
    policy: str,
    torch: Any,
    model: Any,
    tokenizer: Any,
) -> tuple[list[ReservedSlot], list[str]]:
    binding = {**spec, "policy_sha256": policy, "prompt_sha256": sha256(task.prompt.encode())}
    expected_prompt = _prompt_ids(tokenizer, task)
    existing = path.exists()
    if existing:
        row = _read(path)
    else:
        prompt, draws = pilot.sample(torch, model, tokenizer, task, spec["index"])
        row = {**binding, "prompt_ids": prompt, "draws": draws}
    _require(
        all(row[key] == value for key, value in binding.items())
        and row["prompt_ids"] == expected_prompt
        and len(row["draws"]) == DRAWS,
        "Reserved rollout does not bind the original prompt, policy and B4 seeds",
    )
    slots, texts = [], []
    for i, draw in enumerate(row["draws"]):
        ids = tuple(draw["token_ids"])
        truncated, forced = draw["capped"], draw["forced_close"]
        _require(
            type(truncated) is bool and type(forced) is bool,
            "Explicit cap and forced-close flags required",
        )
        slot_id = digest([VERSION, spec["prefix_seed"], task.case_id, i])
        slot = ReservedSlot(
            slot_id,
            task.case_id,
            FAMILY,
            i,
            task.case_id,
            slot_id,
            tuple(expected_prompt),
            ids,
            truncated,
            spec["prefix_seed"],
            spec["tail_seed"],
            forced,
        )
        slot.training_ids()
        prefix = ids[: CAP - RESERVE]
        last = next((t for t in reversed(prefix) if t in (MARKERS.open_id, MARKERS.close[0])), None)
        state = (
            "completed"
            if prefix[-1] in pairing.EOS
            else {
                MARKERS.open_id: "thinking_open",
                MARKERS.close[0]: "thinking_closed",
                None: "thinking_unmarked",
            }[last]
        )
        _require(
            draw["prefix_state"] == state
            and forced == (state == "thinking_open")
            and (state == "completed" or len(ids) > CAP - RESERVE)
            and draw["text"] == _visible(tokenizer, ids, truncated),
            "Reserved prefix, tail, or scorer-visible decode differs from the pilot",
        )
        slots.append(slot)
        texts.append(draw["text"])
    if not existing:
        _write(path, row)
    return slots, texts


def _gate(capped: int, parsed: int, mixed: int) -> dict[str, Any]:
    uncapped = GROUPS * DRAWS - capped
    _require(
        0 <= parsed <= uncapped <= GROUPS * DRAWS and 0 <= mixed <= GROUPS,
        "Invalid original-batch gate counts",
    )
    checks = {
        "uncapped_parsed": uncapped > 0 and Fraction(parsed, uncapped) >= MIN_UNCAPPED_PARSED,
        "cap_count": capped <= MAX_CAPS,
        "correctness_mixed": mixed >= MIN_MIXED,
    }
    return {
        "capped": capped,
        "uncapped": uncapped,
        "parsed_uncapped": parsed,
        "correctly_mixed_groups": mixed,
        "checks": checks,
        "passed": all(checks.values()),
    }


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
) -> tuple[ReservedBatch, AnswerKeyUpdate, dict[str, Any]]:
    slots, groups, evidence = [], [], []
    capped = parsed = mixed = 0
    for j, spec in enumerate(scheduled):
        eid = spec["case_id"]
        path = folder / f"group-{j}.json"
        original, texts = _rollout(path, spec, tasks[eid], policy, torch, model, tokenizer)
        key = _rational(keys[eid]["key"])
        values = [
            None if slot.truncated else final_answer(text)
            for slot, text in zip(original, texts, strict=True)
        ]
        capped += sum(s.truncated for s in original)
        parsed += sum(value is not None for value in values)
        mixed += key in values and any(value is not None and value != key for value in values)
        proof = {
            "case_id": eid,
            "teacher": keys[eid],
            "rollout_sha256": file_sha(path),
            "parsed_exact_rationals": [str(v) if v is not None else None for v in values],
        }
        evidence.append(proof)
        groups.append(reward_group(original, texts, key, digest(proof)))
        slots.extend(original)
    path = folder / "batch.json"
    raw = _batch_bytes(position.next_update, policy, slots)
    _match_or_write(path, decode_json(raw))
    batch = ReservedBatch(position.next_update, BRANCH, policy, tuple(slots), path, sha256(raw))
    rewards = AnswerKeyUpdate(batch.persisted_sha256, tuple(groups))
    batch.check()
    rewards.check(batch)
    gate = _gate(capped, parsed, mixed)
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
class Progress:
    attempts: int = 0
    updates: int = 0
    policy: str = INITIAL
    first: dict[str, Any] | None = None
    checkpoint: dict[str, Any] | None = None
    blocked: bool = False


def _claimed(folder: Path) -> bool:
    return any((folder / name).exists() for name in STEP_FILES | RELOAD_FILES | {"checkpoint"})


def _bindings(root: Path, folder: Path) -> dict[str, str]:
    return {
        "plan_sha256": file_sha(root / "plan.json"),
        "claim_sha256": file_sha(folder / "step-claim.json"),
    }


def _claim(
    attempt: int, update: int, before: str, batch_sha: str, rewards_sha: str
) -> dict[str, Any]:
    return {
        "attempt": attempt,
        "update": update,
        "before": before,
        "batch_sha256": batch_sha,
        "rewards_sha256": rewards_sha,
    }


def _actions(
    rows: Any, update: int, before: str, previous_optimizer: str | None, manifest: dict[str, Any]
) -> None:
    _require(
        tuple(row["kind"] for row in rows) == ACTION_ORDER
        and all((row["update"], row["branch"]) == (update, BRANCH) for row in rows)
        and all(
            row["adapter_sha256"] == before
            and row["optimizer_sha256"] == rows[0]["optimizer_sha256"]
            for row in rows[:4]
        )
        and (previous_optimizer is None or rows[0]["optimizer_sha256"] == previous_optimizer)
        and all(
            row["adapter_sha256"] == manifest["adapter_sha256"]
            and row["optimizer_sha256"] == manifest["optimizer_sha256"]
            for row in rows[4:]
        )
        and rows[0]["optimizer_sha256"] != manifest["optimizer_sha256"],
        "Expected the exact native action sequence and one AdamW step",
    )


def _checkpoint_body(
    root: Path, folder: Path, info: dict[str, Any], *, payload: bool
) -> dict[str, Any]:
    _require(
        info["relative_path"] == str((folder / "checkpoint").relative_to(root)),
        "Foreign checkpoint path",
    )
    manifest = _checkpoint(folder / "checkpoint", info["manifest_sha256"], verify_files=payload)
    _require(
        manifest["position"] == asdict(Position(BRANCH, info["updates"]))
        and manifest["bindings"] == _bindings(root, folder)
        and all(
            manifest[k] == info[k] and _is_sha(info[k])
            for k in ("adapter_sha256", "optimizer_sha256")
        ),
        "Native checkpoint identity or position changed",
    )
    return manifest


def _history(root: Path, plan: dict[str, Any]) -> Progress:
    progress = Progress(policy=plan["initial_adapter_sha256"])
    for i, scheduled in enumerate(plan["schedule"]):
        folder = _attempt(root, i)
        path = folder / "result.json"
        if not path.exists():
            progress.blocked = _claimed(folder)
            break
        raw_hash = file_sha(path)
        row = _read(path, raw_hash)
        _require(
            row["attempt"] == i + 1
            and row["scheduled"] == scheduled
            and row["before"] == progress.policy
            and row["updates_before"] == progress.updates
            and progress.updates < MAX_UPDATES,
            "Attempt order, policy, or update cap changed",
        )
        gate = row["gate"]
        committed = row["status"] == "committed"
        _require(
            gate == _gate(gate["capped"], gate["parsed_uncapped"], gate["correctly_mixed_groups"])
            and committed is gate["passed"]
            and (committed or (row["status"] == "skipped" and not _claimed(folder))),
            "Attempt result disagrees with its reward gate",
        )
        files = (
            ATTEMPT_FILES
            | (STEP_FILES if committed else set())
            | (RELOAD_FILES if committed and not progress.updates else set())
        )
        hashes = row["evidence_sha256"]
        _require(
            set(hashes) == files
            and all(file_sha(folder / name) == expected for name, expected in hashes.items()),
            "Committed attempt evidence changed",
        )
        _require(
            _read(folder / "rewards.json", hashes["rewards.json"])["gate"] == gate,
            "Persisted reward gate changed",
        )
        if committed:
            info = row["checkpoint"]
            expected_claim = _claim(
                i + 1,
                progress.updates,
                progress.policy,
                hashes["batch.json"],
                hashes["rewards.json"],
            )
            _require(
                _read(folder / "step-claim.json", hashes["step-claim.json"]) == expected_claim,
                "Native optimizer claim changed",
            )
            _require(
                info["updates"] == progress.updates + 1
                and info["adapter_sha256"] != progress.policy
                and math.isfinite(row["post_update_kl"])
                and row["post_update_kl"] <= MAX_KL,
                "Invalid committed native update",
            )
            manifest = _checkpoint_body(root, folder, info, payload=False)
            previous = progress.checkpoint["optimizer_sha256"] if progress.checkpoint else None
            _actions(
                _read(folder / "actions.json", hashes["actions.json"]),
                progress.updates,
                progress.policy,
                previous,
                manifest,
            )
            info = {**info, "result_sha256": raw_hash}
            if progress.updates == 0:
                _require(
                    row["reload_verified"] is True
                    and hashes["logits-before.f32"] == hashes["logits-after.f32"],
                    "First step lacks exact same-mode reload proof",
                )
                progress.first = info
            progress.checkpoint = info
            progress.policy = info["adapter_sha256"]
            progress.updates += 1
        progress.attempts += 1
    allowed = {
        _attempt(root, i).name for i in range(min(len(plan["schedule"]), progress.attempts + 1))
    }
    _require(
        all(p.name in allowed for p in root.glob("attempt-*")), "Out-of-order attempt evidence"
    )
    return progress


def _probe(torch: Any, model: Any, prompt: tuple[int, ...]) -> bytes:
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        ids = torch.tensor([prompt], dtype=torch.long, device=device)
        hidden = (
            model.get_base_model().model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
        )
        logits = model.get_output_embeddings()(hidden).float().cpu().contiguous()
        if not bool(torch.isfinite(logits).all()):
            raise ArithmeticError("Nonfinite reserved-mode reload probe")
        return cast(bytes, logits.numpy().tobytes())


def _step(
    root: Path,
    folder: Path,
    index: int,
    batch: ReservedBatch,
    rewards: AnswerKeyUpdate,
    gate: dict[str, Any],
    position: Position,
    opt: Any,
    torch: Any,
    model: Any,
    base: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    from tools.rlaif.answer_key_student import post_update_kl
    from tools.student_rl14b import state, update
    from tools.student_rl14b.smoke import base_evidence, check_base
    from tools.student_rlvr_reserved.optimizer import ReservedBackend

    _require(gate["passed"] is True, "Reward gate must pass before gradients")
    persisted = _read(folder / "rewards.json")
    _require(
        persisted["gate"] == gate and persisted["batch_sha256"] == batch.persisted_sha256,
        "Gradients require frozen original rewards",
    )
    previous_optimizer = state.optimizer_hash(opt)
    claim = _claim(
        index + 1,
        position.next_update,
        batch.policy_sha256,
        batch.persisted_sha256,
        file_sha(folder / "rewards.json"),
    )
    _write(folder / "step-claim.json", claim)
    actions: list[dict[str, Any]] = []
    try:
        objective = update.apply_update(
            model, opt, batch, rewards, position, ReservedBackend(model), actions=actions
        )
    finally:
        _write(folder / "actions.json", actions)
    after = state.adapter_hash(model)
    if (
        position.next_update != batch.update + 1
        or after == batch.policy_sha256
        or objective.preclip_norm <= 0
    ):
        raise ArithmeticError("Native step did not move the adapter")
    _check_optimizer_steps(opt, position.next_update)
    base_check = check_base(base, base_evidence(model))
    kl = post_update_kl(torch, model, batch)
    if not math.isfinite(kl) or kl > MAX_KL:
        raise ArithmeticError(f"Post-update masked KL exceeds {MAX_KL}: {kl}")
    path = folder / "checkpoint"
    bindings = _bindings(root, folder)
    manifest = state.save(path, model, opt, position, bindings)
    _actions(actions, batch.update, batch.policy_sha256, previous_optimizer, manifest)
    if batch.update == 0:
        before = _probe(torch, model, batch.slots[0].prompt_ids)
        _publish(folder / "logits-before.f32", before)
        fresh = update.optimizer(model)
        _check_optimizer_steps(fresh, 0)
        with torch.no_grad():
            param = fresh.param_groups[0]["params"][0]
            coordinate = (0,) * param.ndim
            param[coordinate] = 1.0 if param[coordinate].item() == 0.0 else 0.0
        _require(state.adapter_hash(model) != after, "First reload probe must disturb live weights")
        restored = state.load(path, model, fresh, bindings)
        after_logits = _probe(torch, model, batch.slots[0].prompt_ids)
        _publish(folder / "logits-after.f32", after_logits)
        _require(
            restored == position
            and after_logits == before
            and state.adapter_hash(model) == after
            and state.optimizer_hash(fresh) == manifest["optimizer_sha256"],
            "First native checkpoint failed exact reload",
        )
        _check_optimizer_steps(fresh, position.next_update)
        opt = fresh
    for file in path.iterdir():
        with file.open("rb") as handle:
            os.fsync(handle.fileno())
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
        "objective": asdict(objective),
        "post_update_kl": kl,
        "base": base_check,
        "reload_verified": batch.update == 0,
    }


def _final(root: Path, progress: Progress, reason: str) -> dict[str, Any]:
    return {
        "version": VERSION,
        "plan_sha256": file_sha(root / "plan.json"),
        "status": "finished",
        "reason": reason,
        "attempts_completed": progress.attempts,
        "optimizer_updates": progress.updates,
        "uncommitted_claim": progress.blocked,
        "checkpoint": progress.checkpoint,
    }


def _validated_final(root: Path, progress: Progress) -> dict[str, Any]:
    row = _read(root / "final.json")
    reason = row["reason"]
    _require(
        (reason == "sealed")
        or (reason == "update_cap" and progress.updates == MAX_UPDATES)
        or (reason == "schedule_exhausted" and progress.attempts == ATTEMPTS),
        "Unknown or premature final reason",
    )
    _require(
        row == _final(root, progress, reason),
        "Final selection differs from the committed attempt chain",
    )
    if (checkpoint := progress.checkpoint) is not None:
        _checkpoint_body(
            root, (root / checkpoint["relative_path"]).parent, checkpoint, payload=True
        )
    return cast(dict[str, Any], row)


def finalize(root: Path) -> dict[str, Any]:
    """CPU seal the last verified step after an authorized stop, including failed claims."""
    root = root.resolve(strict=True)
    with _locked(root):
        plan, _, _ = _prepared(root)
        progress = _history(root, plan)
        if not (root / "final.json").exists():
            if (checkpoint := progress.checkpoint) is not None:
                _checkpoint_body(
                    root, (root / checkpoint["relative_path"]).parent, checkpoint, payload=True
                )
            _write(root / "final.json", _final(root, progress, "sealed"))
        return _validated_final(root, progress)


def selected_checkpoint(root: Path) -> tuple[Path, dict[str, Any]]:
    """Return the final native checkpoint directory and pinned descriptor without loading it."""
    root = root.resolve(strict=True)
    plan, _, _ = _prepared(root)
    final = _validated_final(root, _history(root, plan))
    checkpoint = final["checkpoint"]
    _require(checkpoint is not None, "Pilot stopped without a verified adapter checkpoint")
    return root / checkpoint["relative_path"], checkpoint


def _smoke(root: Path, progress: Progress) -> dict[str, Any]:
    first = progress.first
    if first is None:
        raise ValueError("Continuation requires a committed first step with native reload proof")
    _checkpoint_body(root, (root / first["relative_path"]).parent, first, payload=True)
    return {
        "version": VERSION,
        "status": "smoke_complete",
        "plan_sha256": file_sha(root / "plan.json"),
        "optimizer_updates": 1,
        "checkpoint": first,
    }


def train(root: Path, *, smoke: bool = False, resume: bool = False) -> dict[str, Any]:
    root = root.resolve(strict=True)
    with _locked(root):
        plan, tasks, keys = _prepared(root)
        progress = _history(root, plan)
        if (root / "final.json").exists():
            return _validated_final(root, progress)
        if smoke and progress.first is not None:
            result = _smoke(root, progress)
            _match_or_write(root / "smoke.json", result)
            return result
        if progress.blocked:
            raise ValueError(
                "Uncommitted optimizer claim. Use final to seal the last verified checkpoint"
            )
        if not smoke:
            smoke_path = root / "smoke.json"
            _require(
                resume and smoke_path.is_file() and _read(smoke_path) == _smoke(root, progress),
                "Use train --resume after successful smoke",
            )
        elif (root / "training-started.json").exists():
            _require(resume, "Use smoke --resume for interrupted pre-step rollouts")
        if progress.updates == MAX_UPDATES or progress.attempts == ATTEMPTS:
            reason = "update_cap" if progress.updates == MAX_UPDATES else "schedule_exhausted"
            _write(root / "final.json", _final(root, progress, reason))
            return _validated_final(root, progress)

        from tools.rlaif.fermionic_student_smoke import load_model
        from tools.student_rl14b import state, update
        from tools.student_rl14b.smoke import base_evidence

        _require(
            os.environ.get("CUDA_VISIBLE_DEVICES") == GPU, "Expose only the pinned project GPU1"
        )
        _match_or_write(
            root / "training-started.json", {"plan_sha256": file_sha(root / "plan.json")}
        )
        launch = Path(tempfile.mkdtemp(dir=root, prefix="launch-"))
        torch, model, tokenizer = load_model(launch / "runtime")
        _require(
            state.adapter_hash(model) == INITIAL
            and pairing.markers(tokenizer) == MARKERS
            and (tokenizer.eos_token_id, tokenizer.pad_token_id) == pairing.EOS,
            "Pinned zero-B policy or native thinking markers changed",
        )
        base = base_evidence(model)
        _match_or_write(root / "base.json", base)
        opt = update.optimizer(model)
        _check_optimizer_steps(opt, 0)
        position = Position(BRANCH)
        if (latest := progress.checkpoint) is not None:
            path = root / latest["relative_path"]
            _checkpoint_body(root, path.parent, latest, payload=True)
            position = state.load(path, model, opt, _bindings(root, path.parent))
            _require(
                position == Position(BRANCH, progress.updates)
                and state.optimizer_hash(opt) == latest["optimizer_sha256"],
                "Exact reserved checkpoint resume failed",
            )
            _check_optimizer_steps(opt, progress.updates)
        for index in range(progress.attempts, ATTEMPTS):
            folder = _attempt(root, index)
            _directory(folder)
            _require(
                not _claimed(folder) and state.adapter_hash(model) == progress.policy,
                "Claimed attempt or unexpected generation policy",
            )
            schedule = plan["schedule"][index]
            batch, rewards, gate = _prepare_attempt(
                folder, schedule, progress.policy, position, tasks, keys, torch, model, tokenizer
            )
            _require(
                state.adapter_hash(model) == progress.policy, "Rollout changed the current policy"
            )
            row = {
                "attempt": index + 1,
                "scheduled": schedule,
                "before": progress.policy,
                "updates_before": progress.updates,
                "status": "skipped",
                "gate": gate,
            }
            files = set(ATTEMPT_FILES)
            if gate["passed"]:
                opt, step = _step(
                    root, folder, index, batch, rewards, gate, position, opt, torch, model, base
                )
                row.update(step, status="committed")
                files.update(STEP_FILES)
                if progress.updates == 0:
                    files.update(RELOAD_FILES)
            row["evidence_sha256"] = {name: file_sha(folder / name) for name in files}
            _write(folder / "result.json", row)
            if gate["passed"]:
                progress.checkpoint = {
                    **row["checkpoint"],
                    "result_sha256": file_sha(folder / "result.json"),
                }
                progress.policy = row["checkpoint"]["adapter_sha256"]
                progress.updates = position.next_update
                if progress.updates == 1:
                    progress.first = progress.checkpoint
            progress.attempts += 1
            print(
                f"Reserved attempt {index + 1}: {row['status']}, "
                f"{progress.updates} optimizer updates",
                flush=True,
            )
            if smoke and progress.updates == 1:
                result = _smoke(root, progress)
                _match_or_write(root / "smoke.json", result)
                if progress.attempts < ATTEMPTS:
                    return result
            if progress.updates == MAX_UPDATES:
                break
        reason = "update_cap" if progress.updates == MAX_UPDATES else "schedule_exhausted"
        result = _final(root, progress, reason)
        _write(root / "final.json", result)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("preflight", "smoke", "train", "final"):
        stage = commands.add_parser(name)
        stage.add_argument("root", type=Path)
        if name in ("smoke", "train"):
            stage.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action == "preflight":
        plan = preflight(args.root)
        print(
            {
                "plan": str(args.root / "plan.json"),
                "max_attempts": plan["max_attempts"],
                "max_updates": plan["max_updates"],
            },
            flush=True,
        )
    elif args.action == "final":
        print(finalize(args.root), flush=True)
    else:
        print(train(args.root, smoke=args.action == "smoke", resume=args.resume), flush=True)


if __name__ == "__main__":
    main()
