"""One bounded K4G4 update. No trainer-framework backward/accumulation."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch import Tensor, nn

from tools.student_rl14b.contracts import Batch, Position, Slot
from tools.student_rl14b.rewards import CompleteUpdate


def parameters(model: nn.Module, *, cpu_fp64_test: bool = False) -> list[nn.Parameter]:
    pairs = sorted((n, p) for n, p in model.named_parameters() if "lora_" in n)
    if not pairs or {id(p) for _, p in pairs} != {
        id(p) for p in model.parameters() if p.requires_grad
    }:
        raise ValueError("exactly LoRA parameters must be trainable")
    for _, p in pairs:
        if p.dtype != (torch.float64 if cpu_fp64_test else torch.float32):
            raise ValueError("production LoRA FP32; explicit CPU proof FP64")
        if cpu_fp64_test and p.device.type != "cpu":
            raise ValueError("test collector cannot execute CUDA")
        if not bool(torch.isfinite(p).all()):
            raise ArithmeticError("nonfinite adapter")
    if any(p.grad is not None for n, p in model.named_parameters() if "lora_" not in n):
        raise ValueError("frozen parameter gradient")
    return [p for _, p in pairs]


def optimizer(model: nn.Module, *, cpu_fp64_test: bool = False) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        parameters(model, cpu_fp64_test=cpu_fp64_test),
        lr=1e-5,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
        foreach=False,
        fused=False,
    )


class Backend(Protocol):
    def backward(self, slot: Slot, advantage: Tensor) -> tuple[float, float]: ...


class NativeBackend:
    """Identical B1 train/checkpoint/head context for old and policy; no CPU proxy."""

    def __init__(self, model: Any, checkpoint: Callable[[], None] | None = None):
        from tools.student_feasibility import gpu_kernel_14b as kernel

        self.model, self.kernel, self.checkpoint = model, kernel, checkpoint
        self.model.train()
        self.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        self.model.config.use_cache = False
        kernel.validate_head(self.model.get_output_embeddings())  # once, not per chunk

    def backward(self, slot: Slot, advantage: Tensor) -> tuple[float, float]:
        ids, active = slot.training_ids()
        device = next(self.model.parameters()).device
        inputs = torch.tensor([slot.prompt_ids + ids], dtype=torch.long, device=device)
        attention = torch.ones_like(inputs)
        target = torch.tensor([ids], dtype=torch.long, device=device)
        mask = torch.tensor([active], dtype=torch.bool, device=device)
        head = self.model.get_output_embeddings()
        k = self.kernel
        with torch.no_grad():
            old = k.completion_logps(
                head,
                k.aligned_hidden(self.model, inputs, attention, len(slot.prompt_ids)),
                target,
                mask,
            )
            with self.model.disable_adapter():
                ref = k.completion_logps(
                    head,
                    k.aligned_hidden(self.model, inputs, attention, len(slot.prompt_ids)),
                    target,
                    mask,
                )
        hidden = k.aligned_hidden(self.model, inputs, attention, len(slot.prompt_ids))
        loss, diag = k.backward_microbatch(
            hidden, head, target, mask, old, ref, advantage.reshape(1)
        )
        k.check_consistency(diag, zero_b=False)
        if self.checkpoint is not None:
            self.checkpoint()
        return float(loss), float(diag["kl_mean"]) / 4


@dataclass(frozen=True)
class UpdateReport:
    loss: float
    kl: float
    preclip_norm: float
    postclip_norm: float
    constant_groups: int
    framework_gradient_accumulation_steps: int = 1
    complete_g4_vectors: int = 4
    manual_b1_backwards: int = 16
    outer_gradient_scale: float = 0.25


def apply_update(
    model: nn.Module,
    opt: torch.optim.AdamW,
    batch: Batch,
    rewards: CompleteUpdate,
    position: Position,
    backend: Backend,
    *,
    cpu_fp64_test: bool = False,
    actions: list[dict[str, Any]] | None = None,
) -> UpdateReport:
    """All original rewards are checked BEFORE zero_grad/backward/step or position change.

    A backend error propagates; no optimizer step/position advance occurs. A caller must
    preserve failure evidence and exit, never retry a partially executed update.
    """
    batch.check()
    rewards.check(batch)
    if position.branch != batch.branch or position.next_update != batch.update:
        raise ValueError("branch/data position")
    from tools.student_rl14b.state import adapter_hash, optimizer_hash

    if adapter_hash(model) != batch.policy_sha256:
        raise ValueError("persisted rollouts belong to different policy")
    ps = parameters(model, cpu_fp64_test=cpu_fp64_test)
    if [id(p) for group in opt.param_groups for p in group["params"]] != [id(p) for p in ps]:
        raise ValueError("optimizer parameter identity/order")
    if type(opt) is not torch.optim.AdamW:
        raise ValueError("exact AdamW implementation required")
    if len(opt.param_groups) != 1 or any(
        opt.param_groups[0][key] != value
        for key, value in dict(
            lr=1e-5,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0,
            amsgrad=False,
            maximize=False,
            differentiable=False,
            foreach=False,
            fused=False,
        ).items()
    ):
        raise ValueError("fixed AdamW profile")
    log = actions if actions is not None else []

    def action(kind: str) -> None:
        log.append(
            dict(
                update=batch.update,
                kind=kind,
                branch=batch.branch,
                adapter_sha256=adapter_hash(model),
                optimizer_sha256=optimizer_hash(opt),
            )
        )

    opt.zero_grad(set_to_none=True)
    action("zero_grad_before")
    loss = kl = 0.0
    constant = 0
    for k, group in enumerate(rewards.groups):
        values = torch.tensor(group.values, device=ps[0].device, dtype=ps[0].dtype)
        constant += int(bool((values == values[0]).all()))
        advantages = (values - values.mean()) / (values.std(correction=1) + 1e-4)
        for j in range(4):
            row_loss, q = backend.backward(batch.slots[k * 4 + j], advantages[j].detach())
            if not math.isfinite(row_loss + q):
                raise ArithmeticError("nonfinite per-sequence loss/KL")
            loss += row_loss
            kl += q
            for p in ps:
                if (
                    p.grad is None
                    or p.grad.dtype != p.dtype
                    or not bool(torch.isfinite(p.grad).all())
                ):
                    raise ArithmeticError("missing/nonfinite or wrong dtype adapter gradient")
    parameters(model, cpu_fp64_test=cpu_fp64_test)
    action("16_manual_B1_backwards_complete")
    for p in ps:
        assert p.grad is not None
        p.grad.mul_(0.25)
    action("outer_gradient_mean_once")
    pre = torch.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True, foreach=False)
    post = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(p.grad) for p in ps if p.grad is not None])
    )
    action("clip_after_mean")
    opt.step()
    action("AdamW_step")
    for p in ps:
        if not bool(torch.isfinite(p).all()):
            raise ArithmeticError("nonfinite updated adapter")
        for key, value in opt.state[p].items():
            if isinstance(value, Tensor):
                expected_dtype = torch.float32 if key == "step" else p.dtype
                if value.dtype != expected_dtype or not bool(torch.isfinite(value).all()):
                    raise ArithmeticError("nonfinite or wrong dtype optimizer state")
    position.next_update += 1
    opt.zero_grad(set_to_none=True)
    action("zero_grad_after")
    return UpdateReport(loss / 4, kl / 4, float(pre), float(post), constant)
