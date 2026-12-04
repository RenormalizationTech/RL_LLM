"""Screen the initial 14B policy and run at most one audited physics update."""

from __future__ import annotations

import argparse
import math
import os
import re
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from cmt_rl.judge_contracts import sha256
from tools.rlaif import fermionic_overnight_teacher as overnight
from tools.rlaif.answer_key_campaign import GPU, PublicTask, digest_file, read, write
from tools.rlaif.answer_key_rewards import AnswerKeyBatch, AnswerKeyUpdate, reward_group
from tools.rlaif.canonical_tasks import final_answer
from tools.rlaif.fermionic_iterative_teacher import (
    STUDENT_DRAWS,
    STUDENT_SEED,
    VERSION,
    load_public,
    replay,
)
from tools.student_rl14b import runtime
from tools.student_rl14b.contracts import PendingUpdate, Position, Slot, canonical, digest
from tools.student_rl14b.rewards import CompleteGroup

BRANCH = "rlaif_fermionic_teacher_keys"
FAMILY = "fermionic_normal_order_length4"
TRAIN_SEED = STUDENT_SEED + 1000


class FermionicBatch(AnswerKeyBatch):
    """The physics lane binds one original K4G4 batch and its teacher-only rewards."""

    def check(self) -> None:
        if (
            self.update != 0
            or self.branch != BRANCH
            or len(self.slots) != 16
            or not re.fullmatch(r"[0-9a-f]{64}", self.policy_sha256)
        ):
            raise ValueError("Expected the first and only fermionic K4G4 update")
        if (
            len({slot.slot_id for slot in self.slots}) != 16
            or len({slot.request_id for slot in self.slots}) != 16
        ):
            raise ValueError("Nonunique original samples")
        if (
            len({slot.group_id for slot in self.slots}) != 4
            or len({slot.problem_id for slot in self.slots}) != 4
        ):
            raise ValueError("Expected four distinct keyed problems")
        for i in range(0, 16, 4):
            group = self.slots[i : i + 4]
            if (
                [slot.sample for slot in group] != list(range(4))
                or len(
                    {(slot.group_id, slot.problem_id, slot.prompt_ids, slot.seed) for slot in group}
                )
                != 1
                or any(slot.family != FAMILY for slot in group)
            ):
                raise ValueError("The original physics group ordering or prompt changed")
            for slot in group:
                slot.training_ids()
        expected = batch_bytes(self.policy_sha256, self.slots)
        if (
            self.persisted.read_bytes() != expected
            or digest_file(self.persisted) != self.persisted_sha256
        ):
            raise ValueError("The persisted physics batch changed")


def batch_bytes(policy: str, slots: tuple[Slot, ...]) -> bytes:
    return canonical(
        {
            "update": 0,
            "branch": BRANCH,
            "policy_sha256": policy,
            "slots": [asdict(slot) for slot in slots],
        }
    )


def admitted(root: Path, teacher_report: Path) -> tuple[dict[str, PublicTask], dict[str, Any]]:
    protocol = root / "protocol.json"
    key_path = root / "teacher-keys.json"
    audit = read(teacher_report)
    if audit["passed"] is not True:
        raise PendingUpdate("The fresh teacher audit did not release training keys")
    version = read(protocol)["version"]
    if version == VERSION:
        tasks = load_public(root)[0]
        evidence = replay(root, execute=False)
    elif version == overnight.VERSION:
        tasks = overnight.load_public(root)[0]
        evidence = overnight.replay(root, execute=False)
    else:
        raise PendingUpdate("Unknown teacher protocol")
    public = {task.case_id: task for task in tasks}
    keys = read(key_path)
    if (
        audit["version"] != version
        or audit["protocol_sha256"] != digest_file(protocol)
        or not all(audit["checks"].values())
        or audit["wrong"] != 0
        or audit["teacher_keys_sha256"] != digest_file(key_path)
        or audit["correct"] != len(keys)
        or not set(keys) <= set(public)
        or keys != evidence["keys"]
        or audit["teacher_evidence_sha256"] != digest(evidence)
    ):
        raise PendingUpdate("The fresh teacher audit did not admit this set of keys")
    return public, keys


def load_model(out: Path) -> tuple[Any, Any, Any]:
    from tools.rlaif.answer_key_student import SNAPSHOT

    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU:
        raise ValueError("Expected the designated idle project GPU")
    out.mkdir(mode=0o700)
    args = argparse.Namespace(output=out, adapter=runtime.INITIAL_DIR, snapshot=SNAPSHOT)
    torch, model, tokenizer = runtime.load_initial(args)
    config = model.peft_config[model.active_adapter]
    if config.r != 8 or config.lora_alpha != 16:
        raise ValueError("Expected LoRA rank 8 and alpha 16")
    return torch, model, tokenizer


def capture(root: Path, teacher_report: Path) -> None:
    from tools.rlaif.answer_key_student import sample
    from tools.student_rl14b import state

    public, keys = admitted(root, teacher_report)
    out = root / "student-screen"
    torch, model, tokenizer = load_model(out)
    model.requires_grad_(False)
    receipts = {}
    for i, case_id in enumerate(sorted(keys)):
        seed = STUDENT_SEED + i
        prompt, draws = sample(torch, model, tokenizer, public[case_id], seed, STUDENT_DRAWS)
        path = out / f"{case_id}.json"
        write(
            path,
            {
                "case_id": case_id,
                "prompt_ids": list(prompt),
                "seed": seed,
                "prompt_sha256": sha256(public[case_id].prompt.encode()),
                "draws": [
                    {"sample": j, "completion_ids": list(ids), "truncated": capped, "text": text}
                    for j, (ids, capped, text) in enumerate(draws)
                ],
            },
        )
        receipts[case_id] = digest_file(path)
        print(f"Student signal group {i + 1}/{len(keys)}", flush=True)
    if state.adapter_hash(model) != runtime.INITIAL:
        raise ValueError("Screening altered the initial policy")
    write(out / "manifest.json", {"adapter_sha256": runtime.INITIAL, "receipts": receipts})


def signal(root: Path, teacher_report: Path) -> dict[str, Any]:
    public, keys = admitted(root, teacher_report)
    out = root / "student-screen"
    path = out / "manifest.json"
    manifest = read(path)
    if manifest["adapter_sha256"] != runtime.INITIAL or set(manifest["receipts"]) != set(keys):
        raise ValueError("The 14B screening outputs do not correspond to the approved keys")
    valid = exact = 0
    mixed = []
    for i, case_id in enumerate(sorted(keys)):
        receipt = out / f"{case_id}.json"
        row = read(receipt)
        if (
            digest_file(receipt) != manifest["receipts"][case_id]
            or row["case_id"] != case_id
            or row["seed"] != STUDENT_SEED + i
            or row["prompt_sha256"] != sha256(public[case_id].prompt.encode())
            or [draw["sample"] for draw in row["draws"]] != list(range(STUDENT_DRAWS))
        ):
            raise ValueError("Screening draw evidence changed")
        answers = [
            None if draw["truncated"] else final_answer(draw["text"]) for draw in row["draws"]
        ]
        target = Fraction(keys[case_id]["key"])
        valid += sum(value is not None for value in answers)
        exact += sum(value == target for value in answers)
        if target in answers and any(value is not None and value != target for value in answers):
            mixed.append(case_id)
    draws = len(keys) * STUDENT_DRAWS
    checks = {
        "parseability": Fraction(valid, draws) >= Fraction(17, 20),
        "accuracy_band": Fraction(1, 10) <= Fraction(exact, draws) <= Fraction(3, 5),
        "correctness_mixed": Fraction(len(mixed), len(keys)) >= Fraction(1, 4),
    }
    return {
        "protocol_sha256": digest_file(root / "protocol.json"),
        "teacher_report_sha256": digest_file(teacher_report),
        "screen_manifest_sha256": digest_file(path),
        "keyed_problems": len(keys),
        "draws": draws,
        "parseable": valid,
        "exact": exact,
        "mixed": mixed,
        "selected": mixed[:4],
        "checks": checks,
        "passed": all(checks.values()),
    }


def train(root: Path, teacher_report: Path, *, optimizer_claim: Path | None = None) -> None:
    from tools.rlaif.answer_key_student import post_update_kl, probe, sample
    from tools.student_rl14b import state, update
    from tools.student_rl14b.smoke import base_evidence, check_base

    signal_path = root / "student-signal.json"
    if read(teacher_report)["version"] == overnight.VERSION and optimizer_claim is None:
        raise ValueError("The overnight update requires the shared one-update receipt path")
    if optimizer_claim is not None and optimizer_claim.exists():
        raise PendingUpdate("The overnight optimizer allowance was already claimed")
    observed = signal(root, teacher_report)
    if read(signal_path) != observed or not observed["passed"] or len(observed["selected"]) != 4:
        raise PendingUpdate("The on-policy student screen did not admit a physics update")
    public, keys = admitted(root, teacher_report)
    out = root / "update-01"
    torch, model, tokenizer = load_model(out)
    reference = base_evidence(model)
    policy = state.adapter_hash(model)
    if policy != runtime.INITIAL:
        raise ValueError("Physics smoke must start at the original 14B policy")
    slots: list[Slot] = []
    groups: list[CompleteGroup] = []
    proof = []
    mixed = parsed = 0
    for i, case_id in enumerate(observed["selected"]):
        task = public[case_id]
        seed = TRAIN_SEED + i
        prompt, draws = sample(torch, model, tokenizer, task, seed, STUDENT_DRAWS)
        items = tuple(
            Slot(
                f"{case_id}-{j}",
                case_id,
                FAMILY,
                j,
                case_id,
                f"reply-{case_id}-{j}",
                prompt,
                completion,
                capped,
                seed,
            )
            for j, (completion, capped, _) in enumerate(draws)
        )
        texts = [text for _, _, text in draws]
        target = Fraction(keys[case_id]["key"])
        answers = [None if capped else final_answer(text) for _, capped, text in draws]
        mixed += int(target in answers and any(a is not None and a != target for a in answers))
        parsed += sum(a is not None for a in answers)
        rollout = out / f"rollouts-{i}.json"
        write(rollout, {"slots": [asdict(slot) for slot in items], "texts": texts})
        evidence = {
            "case_id": case_id,
            "teacher": keys[case_id],
            "rollouts_sha256": digest_file(rollout),
        }
        groups.append(reward_group(items, texts, target, digest(evidence)))
        proof.append(evidence)
        slots.extend(items)
        print(f"Fresh update group {i + 1}/4", flush=True)
    path = out / "batch.json"
    with path.open("xb") as stream:
        stream.write(batch_bytes(policy, tuple(slots)))
        stream.flush()
        os.fsync(stream.fileno())
    batch = FermionicBatch(0, BRANCH, policy, tuple(slots), path, digest_file(path))
    feedback = AnswerKeyUpdate(batch.persisted_sha256, tuple(groups))
    batch.check()
    feedback.check(batch)
    reward_path = out / "rewards.json"
    write(
        reward_path,
        {
            "batch_sha256": batch.persisted_sha256,
            "evidence": proof,
            "groups": [asdict(group) for group in groups],
        },
    )
    if mixed == 0 or parsed < 12:
        write(
            out / "report.json",
            {
                "status": "stopped_before_optimizer",
                "optimizer_steps": 0,
                "fresh_mixed_groups": mixed,
                "parseable": parsed,
            },
        )
        return
    if optimizer_claim is not None:
        write(
            optimizer_claim,
            {
                "root": str(root),
                "protocol_sha256": observed["protocol_sha256"],
                "batch_sha256": batch.persisted_sha256,
            },
        )
    pos = Position(BRANCH)
    opt = update.optimizer(model)
    actions: list[dict[str, Any]] = []
    try:
        metrics = update.apply_update(
            model, opt, batch, feedback, pos, update.NativeBackend(model), actions=actions
        )
    finally:
        write(out / "actions.json", actions)
    after = state.adapter_hash(model)
    steps = sum(row["kind"] == "AdamW_step" for row in actions)
    if steps != 1 or pos.next_update != 1 or after == policy or metrics.preclip_norm <= 0:
        raise ArithmeticError("Physics update lacks a verified nonzero adapter change")
    frozen = check_base(reference, base_evidence(model))
    kl = post_update_kl(torch, model, batch)
    bindings = {
        "protocol": observed["protocol_sha256"],
        "teacher": digest_file(teacher_report),
        "signal": digest_file(signal_path),
        "rewards": digest_file(reward_path),
        "runner": digest_file(Path(__file__)),
        "initial": policy,
    }
    checkpoint = out / "checkpoint"
    manifest = state.save(checkpoint, model, opt, pos, bindings)
    task = public[observed["selected"][0]]
    expected = probe(torch, model, tokenizer, task)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.zero_()
    fresh_opt = update.optimizer(model)
    reload_position = state.load(checkpoint, model, fresh_opt, bindings)
    delta = float((expected - probe(torch, model, tokenizer, task)).abs().max())
    if (
        reload_position != pos
        or state.adapter_hash(model) != after
        or state.optimizer_hash(fresh_opt) != manifest["optimizer_sha256"]
        or delta != 0.0
        or not math.isfinite(kl)
        or kl > 0.1
    ):
        raise ArithmeticError("Physics checkpoint reload or post-update KL check failed")
    write(
        out / "report.json",
        {
            "status": "passed",
            "optimizer_steps": steps,
            "lora_rank": 8,
            "lora_alpha": 16,
            "fresh_mixed_groups": mixed,
            "parseable": parsed,
            "rollouts": 16,
            "adapter_before": policy,
            "adapter_after": after,
            "frozen_base": frozen,
            "reload_max_logit_delta": delta,
            "post_update_kl": kl,
            "objective": asdict(metrics),
            "checkpoint_sha256": digest_file(checkpoint / "manifest.json"),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sample", "audit", "update"))
    parser.add_argument("root", type=Path)
    parser.add_argument("teacher_report", type=Path)
    parser.add_argument("--optimizer-claim", type=Path)
    args = parser.parse_args()
    if args.action == "audit":
        result = signal(args.root, args.teacher_report)
        write(args.root / "student-signal.json", result)
        print(result, flush=True)
    elif args.action == "sample":
        capture(args.root, args.teacher_report)
    else:
        train(args.root, args.teacher_report, optimizer_claim=args.optimizer_claim)


if __name__ == "__main__":
    main()
