"""L1 entrypoint: two synthetic AdamW steps and exactly one flagged step-two replay.

Unexecuted during L0. Requires independent source acceptance, a real TRAIN-public
preflight and a fresh root GPU grant. The trained synthetic adapter is never a
pilot initialization. There is no retry loop.
"""

from __future__ import annotations

import argparse
import json
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tools.student_rl14b import runtime, state
from tools.student_rl14b.contracts import (
    FAMILIES,
    Batch,
    Position,
    Slot,
    canonical,
    digest,
    file_sha,
    persist_batch,
)
from tools.student_rl14b.rewards import CompleteGroup, CompleteUpdate
from tools.student_rl14b.update import NativeBackend, apply_update, optimizer, parameters


def synthetic(root: Path, model: Any, index: int, prompt: int) -> tuple[Batch, CompleteUpdate]:
    slots = tuple(
        Slot(
            f"L1-{index}-{i}",
            f"L1-{index}-g{i // 4}",
            FAMILIES[i // 4],
            i % 4,
            f"L1-problem-{i // 4}",
            f"L1-request-{index}-{i}",
            (42,) * prompt,
            (42 + i % 4,) * 4095 + (151645,),
            False,
            20261121 + i,
        )
        for i in range(16)
    )
    batch = persist_batch(
        root / f"rollouts-{index}.json", index, "smoke", state.adapter_hash(model), slots
    )
    groups = tuple(
        CompleteGroup(
            tuple(s.slot_id for s in slots[k * 4 : k * 4 + 4]),
            (0.75, 0.5, 0.25, 0.0),
            "L1_synthetic_only",
            digest(["L1", index, k]),
        )
        for k in range(4)
    )
    return batch, CompleteUpdate(batch.persisted_sha256, groups)


def base_evidence(model: Any) -> dict[str, Any]:
    import torch

    from tools.student_feasibility import gpu_kernel_14b as k

    chosen = {}
    for name, p in model.named_parameters():
        if "lora_" in name:
            continue
        label = (
            "embedding"
            if name.endswith("embed_tokens.weight")
            else "q_proj"
            if ".layers.0." in name and name.endswith("q_proj.base_layer.weight")
            else "norm"
            if name.endswith("model.norm.weight")
            else "head"
            if name.endswith("lm_head.weight")
            else None
        )
        if label is not None:
            chosen[label] = p
    if set(chosen) != {"embedding", "q_proj", "norm", "head"}:
        raise ValueError("four fixed base tensors")
    fingerprints = {}
    with torch.no_grad():
        for label, p in chosen.items():
            flat = p.flatten()
            total = squares = 0.0
            for start in range(0, len(flat), 1048576):
                work = flat[start : start + 1048576].float()
                total += float(work.sum())
                squares += float(work.square().sum())
            fingerprints[label] = dict(sum_fp32_chunks=total, norm_fp32_chunks=squares**0.5)
        model.eval()
        with model.disable_adapter():
            ids = torch.full((1, 16), 42, dtype=torch.long, device=next(model.parameters()).device)
            h = k.aligned_hidden(model, ids, torch.ones_like(ids), 12)
            target = ids[:, 12:]
            mask = torch.ones_like(target, dtype=torch.bool)
            probe = k.completion_logps(model.get_output_embeddings(), h, target, mask).cpu().clone()
        model.train()
    return dict(fingerprints=fingerprints, reference_probe=probe.tolist())


def check_base(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    import torch

    a = torch.tensor(expected["reference_probe"], dtype=torch.float32)
    b = torch.tensor(actual["reference_probe"], dtype=torch.float32)
    delta = float((a - b).abs().max())
    if expected["fingerprints"] != actual["fingerprints"] or delta > 1e-4:
        raise ValueError("frozen base/reference changed")
    return dict(
        reference_max_abs_delta=delta, reference_bitexact=torch.equal(a, b), fingerprints_equal=True
    )


def memory_outcome(points: list[dict[str, Any]], *, oom: bool = False) -> dict[str, Any]:
    """Use the accepted .85/6/6/zero-OOM decision, including shared-GPU attribution."""
    from tools.student_feasibility import runtime_14b_r3 as old

    decision = old.memory_decision(points, oom=oom)
    return dict(
        status="L1_passed" if decision == "passed" else decision,
        memory_decision=decision,
        memory=points,
        oom_observed=oom,
    )


def run(args: Any) -> None:
    grant = runtime.prepare(args.grant, "L1_optimizer_smoke", args.output)
    actions: list[dict[str, Any]] = []
    try:
        from tools.student_feasibility import runtime_14b_r3 as old

        torch, model, _ = runtime.load_initial(args)
        points: list[dict[str, Any]] = []
        old.checkpoint(torch, args.output, "loaded", points)
        pre = json.loads((runtime.ROOT / grant["train_preflight"]["path"]).read_bytes())
        prompt = pre["prompt_max"]
        if not isinstance(prompt, int) or prompt <= 0:
            raise ValueError("actual TRAIN max")
        opt = optimizer(model)
        position = Position("smoke")
        bind = runtime.bindings("smoke")
        initial = state.adapter_tensors(model)
        base = base_evidence(model)
        reports = []

        def mark(kind: str) -> None:
            actions.append(
                dict(
                    kind=kind,
                    update=position.next_update,
                    adapter_sha256=state.adapter_hash(model),
                    optimizer_sha256=state.optimizer_hash(opt),
                )
            )

        replaying = False

        def checkpoint() -> None:
            old.checkpoint(
                torch,
                args.output,
                f"backward-{sum(a['kind'] == 'backward_memory' for a in actions)}",
                points,
            )
            actions.append(
                dict(kind="backward_memory", update=position.next_update, replay=replaying)
            )

        backend = NativeBackend(model, checkpoint)
        for step in range(2):
            batch, rewards = synthetic(args.output, model, step, prompt)
            before = state.adapter_tensors(model)
            report = apply_update(model, opt, batch, rewards, position, backend, actions=actions)
            after = state.adapter_tensors(model)
            for letter in ("B",) if step == 0 else ("A", "B"):
                if not any(
                    not torch.equal(before[n], after[n]) for n in before if f"lora_{letter}" in n
                ):
                    raise ValueError("required adapter activity missing; infrastructure-incomplete")
            parameters(model)
            report_base = check_base(base, base_evidence(model))
            reports.append(dict(update=step, objective=asdict(report), base=report_base))
            mark("save")
            state.save(args.output / f"step-{step + 1}", model, opt, position, bind)
            old.checkpoint(torch, args.output, f"step-{step + 1}", points)
        # Load step2 into fresh optimizer; exact saved-state hash check is in load.
        opt = optimizer(model)
        position = state.load(args.output / "step-2", model, opt, bind)
        mark("load_step2_fresh_optimizer")
        actual = state.adapter_tensors(model)
        # Exactly ONE replay of step2 from saved step1. Not a third real update.
        opt = optimizer(model)
        position = state.load(args.output / "step-1", model, opt, bind)
        mark("load_step1_for_replay")
        step1 = state.adapter_tensors(model)
        batch_path = args.output / "rollouts-1.json"
        from tools.student_rl14b.contracts import Batch

        saved = json.loads(batch_path.read_bytes())
        slots = tuple(
            Slot(
                **{
                    **s,
                    "prompt_ids": tuple(s["prompt_ids"]),
                    "completion_ids": tuple(s["completion_ids"]),
                }
            )
            for s in saved["slots"]
        )
        batch = Batch(1, "smoke", saved["policy_sha256"], slots, batch_path, file_sha(batch_path))
        groups = tuple(
            CompleteGroup(
                tuple(s.slot_id for s in slots[k * 4 : k * 4 + 4]),
                (0.75, 0.5, 0.25, 0.0),
                "L1_synthetic_only",
                str(k) * 64,
            )
            for k in range(4)
        )
        mark("replay_begin_EXCLUDED_FROM_REAL_UPDATES")
        replay_actions: list[dict[str, Any]] = []
        replaying = True
        apply_update(
            model,
            opt,
            batch,
            CompleteUpdate(batch.persisted_sha256, groups),
            position,
            backend,
            actions=replay_actions,
        )
        actions.extend(dict(a, replay=True) for a in replay_actions)
        replay = state.adapter_tensors(model)
        a = torch.cat([(actual[n] - step1[n]).flatten() for n in sorted(actual)])
        b = torch.cat([(replay[n] - step1[n]).flatten() for n in sorted(replay)])
        relative = float((a - b).norm() / a.norm().clamp_min(1e-30))
        cosine = float(torch.nn.functional.cosine_similarity(a, b, dim=0, eps=1e-30))
        if relative > 0.01 or cosine < 0.999:
            raise ValueError("GPU replay delta gate")
        check_base(base, base_evidence(model))
        parameters(model)
        (args.output / "report.json").write_bytes(
            canonical(
                dict(
                    **memory_outcome(points),
                    real_updates=2,
                    replay_actions=1,
                    total_optimizer_steps=3,
                    initial_adapter_sha256=runtime.INITIAL,
                    initial_hash_matches=state.tensor_hash(initial) == runtime.INITIAL,
                    reports=reports,
                    replay_relative_l2=relative,
                    replay_cosine=cosine,
                    synthetic_adapter_ineligible_for_pilot_initialization=True,
                )
            )
        )
    except Exception as exc:
        status = "incomplete_infrastructure"
        if "torch" in locals() and torch.cuda.is_initialized():
            old.snapshot_failure(torch, args.output)
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                snapshot = old.read_json(args.output / "memory_failure.json")
                if "native" in snapshot:
                    status = old.memory_decision([snapshot["native"]], oom=True)
            elif isinstance(exc, MemoryError):
                status = "failed"
        (args.output / "FAILED.json").write_bytes(
            canonical(
                dict(
                    status=status,
                    actual_optimizer_steps=sum(a["kind"] == "AdamW_step" for a in actions),
                    reason_type=type(exc).__name__,
                    private_traceback=traceback.format_exc(),
                    automatic_retry=False,
                )
            )
        )
        raise
    finally:
        (args.output / "actions.json").write_bytes(canonical(actions))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("grant", "output", "snapshot"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--adapter", type=Path, default=runtime.INITIAL_DIR)
    args = p.parse_args()
    args.stage = "L1_optimizer_smoke"
    args.config = "T14"
    run(args)


if __name__ == "__main__":
    main()
