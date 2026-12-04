"""Run the bounded Qwen3-14B answer-key smoke and checkpointed continuation."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
from typing import Any

from tools.rlaif.answer_key_campaign import (
    EVAL_COUNT,
    GPU,
    MAX_UPDATES,
    REPO,
    TRAIN_COUNT,
    PublicTask,
    digest_file,
    key_rows,
    load_public,
    read,
    write,
)
from tools.rlaif.answer_key_rewards import (
    BRANCH,
    TIER,
    AnswerKeyBatch,
    AnswerKeyUpdate,
    reward_group,
)
from tools.rlaif.canonical_tasks import final_answer
from tools.sft_p1_reserved_policy import generate
from tools.sft_p1_thinking_budget import EOS_IDS
from tools.student_feasibility import gpu_kernel_14b as kernel
from tools.student_rl14b import runtime, state, update
from tools.student_rl14b.contracts import PendingUpdate, Position, Slot, canonical, digest
from tools.student_rl14b.smoke import base_evidence, check_base

SNAPSHOT = REPO / (
    ".hf/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18"
)
LIMIT = 4096
SEED = 781210


def audited_keys(root: Path, phase: str) -> list[dict[str, Any]]:
    path = root / f"{phase}-keys.json"
    rows = read(path)
    if rows != key_rows(root, count=6 if phase == "smoke" else TRAIN_COUNT):
        raise ValueError("Agreed keys do not match their two independently parsed replies")
    audited = read(root / "offline-audit" / f"{phase}-audit.json")
    if audited["keys_sha256"] != digest_file(path) or audited["passed"] is not True:
        raise PendingUpdate("The offline whole-collection key audit failed or is stale")
    return [row for row in rows if row["answer"] is not None]


def read_train_keys(root: Path, phase: str) -> list[dict[str, Any]]:
    smoke = audited_keys(root, "smoke")
    if phase == "smoke" and len(smoke) >= 4:
        return smoke
    expansion = audited_keys(root, "expansion")
    if expansion[: len(smoke)] != smoke:
        raise ValueError("Accepted keys changed under expansion")
    return expansion


def checkpoint_bindings(root: Path) -> dict[str, str]:
    here = Path(__file__).resolve().parent
    sources = [
        *here.glob("answer_key_*.py"),
        here / "canonical_tasks.py",
        REPO / "tools/sft_p1_reserved_policy.py",
        REPO / "tools/sft_p1_thinking_budget.py",
        *runtime.source_paths(),
    ]
    return {
        "protocol": digest_file(root / "protocol.json"),
        "source": digest({str(path.relative_to(REPO)): digest_file(path) for path in sources}),
        "branch": BRANCH,
        "initial": runtime.INITIAL,
    }


def encode_prompt(tokenizer: Any, task: PublicTask) -> tuple[int, ...]:
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": task.prompt}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not tokenizer.decode(ids).endswith("<think>\n\n</think>\n\n"):
        raise ValueError("Expected native direct mode")
    return tuple(ids)


def unpad(sequence: list[int]) -> tuple[tuple[int, ...], bool]:
    ending = next((i for i, token in enumerate(sequence) if token in EOS_IDS), None)
    return (tuple(sequence), True) if ending is None else (tuple(sequence[: ending + 1]), False)


def sample(
    torch: Any, model: Any, tokenizer: Any, task: PublicTask, seed: int, draws: int
) -> tuple[tuple[int, ...], list[tuple[tuple[int, ...], bool, str]]]:
    model.eval()
    model.gradient_checkpointing_disable()
    prompt = encode_prompt(tokenizer, task)
    sequences = generate(torch, model, [list(prompt)] * draws, limit=LIMIT, seed=seed)  # type: ignore[no-untyped-call]
    rows = []
    for sequence in sequences:
        completion, truncated = unpad(sequence)
        raw = tokenizer.decode(
            completion if truncated else completion[:-1],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        rows.append((completion, truncated, raw))
    return prompt, rows


def evaluate(torch: Any, model: Any, tokenizer: Any, root: Path, out: Path) -> str:
    out.mkdir(mode=0o700)
    adapter_sha = state.adapter_hash(model)
    receipts = {}
    for i, task in enumerate(load_public(root, "holdout")):
        seed = SEED + 100 + i
        prompt, rows = sample(torch, model, tokenizer, task, seed, 2)
        path = out / f"{task.case_id}.json"
        write(
            path,
            {
                "prompt_ids": list(prompt),
                "case_id": task.case_id,
                "seed": seed,
                "adapter_sha256": adapter_sha,
                "rows": [
                    {"draw": j, "completion_ids": list(ids), "truncated": capped, "text": text}
                    for j, (ids, capped, text) in enumerate(rows)
                ],
            },
        )
        receipts[task.case_id] = digest_file(path)
        print(f"{out.name}: holdout group {i + 1}/{EVAL_COUNT}", flush=True)
    if state.adapter_hash(model) != adapter_sha:
        raise ValueError("Holdout generation changed the adapter")
    manifest = out / "manifest.json"
    write(manifest, {"adapter_sha256": adapter_sha, "receipts": receipts})
    return digest_file(manifest)


def rollout_batch(
    torch: Any,
    model: Any,
    tokenizer: Any,
    position: Position,
    keys: list[dict[str, Any]],
    public: dict[str, PublicTask],
    out: Path,
) -> tuple[AnswerKeyBatch, AnswerKeyUpdate]:
    index = position.next_update
    old_policy = state.adapter_hash(model)
    all_slots: list[Slot] = []
    evidence = []
    groups = []
    for group, key in enumerate(keys):
        task = public[key["case_id"]]
        seed = SEED + 4 * index + group
        prompt, sampled = sample(torch, model, tokenizer, task, seed, 4)
        slots, texts = [], []
        for draw, (completion, capped, text) in enumerate(sampled):
            identity = f"{index}-{task.case_id}-{draw}"
            slots.append(
                Slot(
                    identity,
                    task.case_id,
                    TIER,
                    draw,
                    task.case_id,
                    f"reply-{identity}",
                    prompt,
                    completion,
                    capped,
                    seed,
                )
            )
            texts.append(text)
        raw_path = out / f"rollout-{group}.json"
        write(raw_path, {"original_slot_ids": [slot.slot_id for slot in slots], "raw": texts})
        source = digest({"key": key, "original_rollouts_sha256": digest_file(raw_path)})
        groups.append(reward_group(slots, texts, Fraction(key["answer"]), source))
        all_slots.extend(slots)
        evidence.append({"key": key, "raw_file": raw_path.name, "evidence_sha256": source})
        print(f"Update {index + 1}: sampled original group {group + 1}/4", flush=True)
    if state.adapter_hash(model) != old_policy:
        raise ValueError("Rollouts changed the optimizer policy")
    path = out / "batch.json"
    with path.open("xb") as stream:
        stream.write(
            canonical(
                dict(
                    update=index,
                    branch=BRANCH,
                    policy_sha256=old_policy,
                    slots=[asdict(slot) for slot in all_slots],
                )
            )
        )
        stream.flush()
        os.fsync(stream.fileno())
    batch = AnswerKeyBatch(index, BRANCH, old_policy, tuple(all_slots), path, digest_file(path))
    rewards = AnswerKeyUpdate(batch.persisted_sha256, tuple(groups))
    batch.check()
    rewards.check(batch)
    write(
        out / "rewards.json",
        {
            "batch_sha256": batch.persisted_sha256,
            "source": evidence,
            "groups": [
                {
                    "slot_ids": list(row.slot_ids),
                    "values": list(row.values),
                    "source": row.source,
                    "evidence_sha256": row.evidence_sha256,
                }
                for row in groups
            ],
        },
    )
    return batch, rewards


def probe(torch: Any, model: Any, tokenizer: Any, task: PublicTask) -> Any:
    model.eval()
    ids = torch.tensor([encode_prompt(tokenizer, task)], device="cuda:0", dtype=torch.long)
    with torch.inference_mode():
        final = (
            model.get_base_model().model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
        )
        return model.get_output_embeddings()(final).float().cpu()


def post_update_kl(torch: Any, model: Any, batch: AnswerKeyBatch) -> float:
    model.eval()
    head = model.get_output_embeddings()
    costs = []
    with torch.no_grad():
        for slot in batch.slots:
            ids, active = slot.training_ids()
            inputs = torch.tensor([slot.prompt_ids + ids], device="cuda:0")
            attention = torch.ones_like(inputs)
            targets = torch.tensor([ids], device="cuda:0")
            mask = torch.tensor([active], device="cuda:0", dtype=torch.bool)
            hidden = kernel.aligned_hidden(model, inputs, attention, len(slot.prompt_ids))
            policy = kernel.completion_logps(head, hidden, targets, mask)
            with model.disable_adapter():
                hidden = kernel.aligned_hidden(model, inputs, attention, len(slot.prompt_ids))
                reference = kernel.completion_logps(head, hidden, targets, mask)
            costs.append(float(kernel.consistency(policy, policy, reference, mask)["kl_mean"]))
    return sum(costs) / len(costs)


def train_one(
    torch: Any,
    model: Any,
    tokenizer: Any,
    opt: Any,
    position: Position,
    keys: list[dict[str, Any]],
    public: dict[str, PublicTask],
    reference: dict[str, Any],
    out: Path,
    bindings: dict[str, str],
) -> tuple[Any, Position, dict[str, Any]]:
    out.mkdir(mode=0o700)
    batch, rewards = rollout_batch(torch, model, tokenizer, position, keys, public, out)
    mixed = sum(len(set(group.values)) > 1 for group in rewards.groups)
    if not mixed:
        raise PendingUpdate("The frozen batch has no within-group reward variation")
    decoded = sum(
        final_answer(text) is not None and not slot.truncated
        for i in range(4)
        for slot, text in zip(
            batch.slots[i * 4 : i * 4 + 4], read(out / f"rollout-{i}.json")["raw"], strict=True
        )
    )
    if decoded < 12:
        raise PendingUpdate("Fewer than 12 of 16 sampled answers were parseable")
    actions: list[dict[str, Any]] = []
    try:
        result = update.apply_update(
            model,
            opt,
            batch,
            rewards,
            position,
            update.NativeBackend(model),
            actions=actions,
        )
    finally:
        write(out / "actions.json", actions)
    after = state.adapter_hash(model)
    steps = sum(action["kind"] == "AdamW_step" for action in actions)
    if steps != 1 or after == batch.policy_sha256 or result.preclip_norm <= 0:
        raise RuntimeError("Optimizer failed to move the intended adapter")
    base = check_base(reference, base_evidence(model))
    kl_after = post_update_kl(torch, model, batch)
    if not math.isfinite(kl_after):
        raise ArithmeticError("Nonfinite post-update KL")
    checkpoint = out / "checkpoint"
    reward_sha = digest_file(out / "rewards.json")
    checkpoint_inputs = {**bindings, "rewards": reward_sha}
    manifest = state.save(checkpoint, model, opt, position, checkpoint_inputs)
    task = public[keys[0]["case_id"]]
    expected = probe(torch, model, tokenizer, task)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.zero_()
    opt = update.optimizer(model)
    reloaded = state.load(checkpoint, model, opt, checkpoint_inputs)
    logits_delta = float((expected - probe(torch, model, tokenizer, task)).abs().max())
    if (
        reloaded != position
        or state.adapter_hash(model) != after
        or not math.isfinite(logits_delta)
        or logits_delta > 1e-4
        or state.optimizer_hash(opt) != manifest["optimizer_sha256"]
    ):
        raise RuntimeError("Saved checkpoint did not reproduce adapter, optimizer, and logits")
    report = {
        "status": "passed",
        "completed_updates": reloaded.next_update,
        "optimizer_steps": steps,
        "mixed_groups": mixed,
        "parseable": decoded,
        "rollouts": 16,
        "adapter_before": batch.policy_sha256,
        "adapter_after": after,
        "base": base,
        "checkpoint_manifest_sha256": digest_file(checkpoint / "manifest.json"),
        "reward_sha256": reward_sha,
        "reload_max_logit_delta": logits_delta,
        "post_update_kl": kl_after,
        "objective": asdict(result),
    }
    write(out / "report.json", report)
    return opt, reloaded, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "expansion", "evaluate-smoke"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root, phase = args.root, args.phase
    key_phase = "expansion" if phase == "expansion" else "smoke"
    keys = read_train_keys(root, key_phase)
    max_updates = min(MAX_UPDATES, len(keys) // 4) if phase == "expansion" else 1
    if len(keys) < 4:
        raise PendingUpdate("Four complete agreeing keys were not available for the first update")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU:
        raise ValueError("The student must use only the designated idle project GPU")
    if phase == "expansion":
        prior = read(root / "student-smoke/report.json")
        if prior["completed_updates"] != 1 or prior["stop"] is not None:
            raise PendingUpdate("Continuation requires the completed first-stage gate")
    out = root / f"student-{phase}"
    out.mkdir(mode=0o700)
    runtime_args = argparse.Namespace(output=out, adapter=runtime.INITIAL_DIR, snapshot=SNAPSHOT)
    torch, model, tokenizer = runtime.load_initial(runtime_args)
    opt = update.optimizer(model)
    reference = base_evidence(model)
    bindings = checkpoint_bindings(root)
    public = {task.case_id: task for task in load_public(root, "train")}
    last_checkpoint = None
    initial_holdout = final_holdout = None
    if phase == "smoke":
        position = Position(BRANCH)
        initial_holdout = evaluate(torch, model, tokenizer, root, out / "heldout-initial")
    else:
        prior_path = root / "student-smoke/update-01"
        last_checkpoint = prior_path / "checkpoint"
        prior_report = read(prior_path / "report.json")
        manifest_sha = prior_report["checkpoint_manifest_sha256"]
        if digest_file(last_checkpoint / "manifest.json") != manifest_sha:
            raise ValueError("Smoke checkpoint changed after its reload check")
        reward_path = prior_path / "rewards.json"
        reward_sha = digest_file(reward_path)
        original_keys = [row["key"] for row in read(reward_path)["source"]]
        if reward_sha != prior_report["reward_sha256"] or original_keys != keys[:4]:
            raise ValueError("Continuation keys differ from the verified first-update inputs")
        position = state.load(last_checkpoint, model, opt, {**bindings, "rewards": reward_sha})
        if position.next_update != 1 or position.branch != BRANCH:
            raise ValueError("Continuation requires exactly one verified earlier update")
    stop = None
    reports = []
    for index in range(position.next_update, max_updates):
        step_dir = out / f"update-{index + 1:02d}"
        try:
            opt, position, report = train_one(
                torch,
                model,
                tokenizer,
                opt,
                position,
                keys[4 * index : 4 * index + 4],
                public,
                reference,
                step_dir,
                bindings,
            )
        except PendingUpdate as error:
            stop = str(error)
            break
        reports.append(report)
        last_checkpoint = step_dir / "checkpoint"
        print(f"Completed and reloaded update {position.next_update}/{MAX_UPDATES}", flush=True)
        if report["post_update_kl"] > 0.1:
            stop = "The post-update KL check blocked continuation"
            break
    if position.next_update >= 1 and (phase != "smoke" or stop is not None):
        final_holdout = evaluate(torch, model, tokenizer, root, out / "heldout-final")
    write(
        out / "report.json",
        {
            "completed_updates": position.next_update,
            "next_update": position.next_update,
            "last_verified_checkpoint": str(last_checkpoint) if last_checkpoint else None,
            "stage": phase,
            "stop": stop,
            "reports": reports,
            "heldout_initial_manifest_sha256": initial_holdout,
            "heldout_final_manifest_sha256": final_holdout,
        },
    )


if __name__ == "__main__":
    main()
