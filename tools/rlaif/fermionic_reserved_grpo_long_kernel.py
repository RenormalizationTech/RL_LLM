"""Variable-G4 update using the unchanged native B1 kernel and AdamW."""

from __future__ import annotations

import math
from typing import Any

from tools.student_rl14b.contracts import Position

ACTIONS = (
    "zero_grad_before",
    "manual_B1_backwards_complete",
    "outer_gradient_mean_once",
    "clip_after_mean",
    "AdamW_step",
    "zero_grad_after",
)


def apply(
    model: Any,
    opt: Any,
    batch: Any,
    rewards: Any,
    position: Position,
    backend: Any,
    actions: list[dict[str, Any]],
) -> dict[str, Any]:
    import torch

    from tools.student_rl14b import state, update

    batch.check()
    rewards.check(batch)
    if (
        position != Position(batch.branch, batch.update)
        or state.adapter_hash(model) != batch.policy_sha256
    ):
        raise ValueError("Invalid native position or rollout policy")
    ps = update.parameters(model)
    reference = update.optimizer(model)
    if type(opt) is not torch.optim.AdamW or len(opt.param_groups) != 1:
        raise ValueError("Exact native AdamW required")
    actual_group, native_group = opt.param_groups[0], reference.param_groups[0]
    if [id(p) for p in actual_group["params"]] != [id(p) for p in ps] or {
        k: v for k, v in actual_group.items() if k != "params"
    } != {k: v for k, v in native_group.items() if k != "params"}:
        raise ValueError("Native optimizer parameters or profile changed")
    del reference
    k = len(rewards.groups)

    def action(kind: str) -> None:
        actions.append(
            {
                "kind": kind,
                "update": batch.update,
                "branch": batch.branch,
                "adapter_sha256": state.adapter_hash(model),
                "optimizer_sha256": state.optimizer_hash(opt),
                "groups": k,
                "trajectories": 4 * k,
            }
        )

    opt.zero_grad(set_to_none=True)
    action(ACTIONS[0])
    loss = kl = 0.0
    for group, offset in zip(rewards.groups, range(0, len(batch.slots), 4), strict=True):
        values = torch.tensor(group.values, device=ps[0].device, dtype=ps[0].dtype)
        adv = (values - values.mean()) / (values.std(correction=1) + 1e-4)
        for slot, weight in zip(batch.slots[offset : offset + 4], adv, strict=True):
            local_loss, local_kl = backend.backward(slot, weight.detach())
            if not math.isfinite(local_loss + local_kl):
                raise ArithmeticError("Nonfinite B1 objective")
            loss += local_loss
            kl += local_kl
            for p in ps:
                if (
                    p.grad is None
                    or p.grad.dtype != p.dtype
                    or not bool(torch.isfinite(p.grad).all())
                ):
                    raise ArithmeticError("Invalid native gradient")
    update.parameters(model)
    action(ACTIONS[1])
    for p in ps:
        # Native backward_microbatch already includes the inner 1/4.
        p.grad.mul_(1.0 / k)
    action(ACTIONS[2])
    pre = torch.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True, foreach=False)
    post = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for p in ps]))
    action(ACTIONS[3])
    opt.step()
    action(ACTIONS[4])
    for p in ps:
        if not bool(torch.isfinite(p).all()):
            raise ArithmeticError("Nonfinite trained adapter")
        for name, value in opt.state[p].items():
            if isinstance(value, torch.Tensor):
                dtype = torch.float32 if name == "step" else p.dtype
                if value.dtype != dtype or not bool(torch.isfinite(value).all()):
                    raise ArithmeticError("Invalid native AdamW state")
    position.next_update += 1
    opt.zero_grad(set_to_none=True)
    action(ACTIONS[5])
    return {
        "loss": loss / k,
        "kl": kl / k,
        "preclip_norm": float(pre),
        "postclip_norm": float(post),
        "complete_g4_vectors": k,
        "manual_b1_backwards": 4 * k,
        "outer_gradient_scale": 1 / k,
    }
