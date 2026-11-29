"""Proposed device-native frozen-head kernel. Execution requires reviewed runners.

No CPU reference validator is imported. Head validation occurs once per loaded
model, never per token chunk. No model, tokenizer or CUDA operation at import.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn

TEMPERATURE, EPSILON, BETA, TOKEN_CHUNK = 0.6, 0.2, 0.04, 512


@dataclass
class KernelAudit:
    chunks: list[tuple[int, ...]] = field(default_factory=list)
    released: int = 0
    backbone_backwards: int = 0


def validate_head(head: nn.Linear, *, cuda: bool = True) -> None:
    if type(head) is not nn.Linear or any(p.requires_grad for p in head.parameters()):
        raise ValueError("ordinary completely frozen Linear head required")
    if cuda and (head.weight.device.type != "cuda" or head.weight.dtype != torch.bfloat16):
        raise ValueError("CUDA BF16 head required")
    if not bool(torch.isfinite(head.weight).all()):
        raise ValueError("nonfinite frozen head")
    if head.bias is not None and not bool(torch.isfinite(head.bias).all()):
        raise ValueError("nonfinite head bias")


def selected_logps(head: nn.Linear, hidden: Tensor, targets: Tensor) -> Tensor:
    """ONE path for policy/old/ref. Caller supplies <=512 active aligned positions."""
    if hidden.ndim != 2 or targets.shape != hidden.shape[:1] or len(hidden) > TOKEN_CHUNK:
        raise ValueError("bounded aligned token chunk required")
    raw = head(hidden)
    if not bool(torch.isfinite(raw).all()):
        raise ArithmeticError("nonfinite raw head logits")
    # Frozen head stays native dtype; only chunk logits are promoted.
    work = raw if raw.dtype == torch.float64 else raw.float()
    result: Tensor = (work / TEMPERATURE).log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)
    return result


def aligned_hidden(model: Any, ids: Tensor, attention: Tensor, prompt: int) -> Tensor:
    # Qwen3Model returns final normalized hidden states, avoiding CausalLM logits.
    output = model.get_base_model().model(
        input_ids=ids, attention_mask=attention, use_cache=False, return_dict=True
    )
    result: Tensor = output.last_hidden_state[:, prompt - 1 : -1]
    return result


def _positions(hidden: Tensor, targets: Tensor, mask: Tensor) -> Tensor:
    if hidden.ndim != 3 or targets.shape != hidden.shape[:2] or mask.shape != targets.shape:
        raise ValueError("B,T,H alignment mismatch")
    if targets.dtype != torch.long or mask.dtype != torch.bool:
        raise ValueError("target/mask dtype mismatch")
    if any(t.device != hidden.device for t in (targets, mask)):
        raise ValueError("device mismatch")
    return mask.nonzero()


def completion_logps(head: nn.Linear, hidden: Tensor, targets: Tensor, mask: Tensor) -> Tensor:
    """No-grad old/reference pass; only B*T selected FP32 values survive."""
    if torch.is_grad_enabled():
        raise ValueError("old/ref completion pass requires no_grad")
    positions = _positions(hidden, targets, mask)
    result = hidden.new_zeros(
        targets.shape, dtype=torch.float64 if hidden.dtype == torch.float64 else torch.float32
    )
    for start in range(0, len(positions), TOKEN_CHUNK):
        b, t = positions[start : start + TOKEN_CHUNK].unbind(1)
        result[b, t] = selected_logps(head, hidden[b, t], targets[b, t])
    return result


def objective(lp: Tensor, old: Tensor, ref: Tensor, adv: Tensor) -> Tensor:
    ratio = (lp - old).exp()
    delta = ref - lp
    return -torch.minimum(ratio * adv, ratio.clamp(1 - EPSILON, 1 + EPSILON) * adv) + BETA * (
        delta.exp() - delta - 1
    )


def consistency(policy: Tensor, old: Tensor, ref: Tensor, mask: Tensor) -> dict[str, float | int]:
    with torch.no_grad():
        p, o, r = policy[mask], old[mask], ref[mask]
        if not len(p) or not all(bool(torch.isfinite(v).all()) for v in (p, o, r)):
            raise ValueError("empty/nonfinite consistency input")
        ratio = (p - o).exp()
        delta = r - p
        kl = delta.exp() - delta - 1
        return dict(
            active_tokens=len(p),
            policy_old_max=float((p - o).abs().max()),
            policy_old_mean=float((p - o).abs().mean()),
            old_ref_max=float((o - r).abs().max()),
            old_ref_mean=float((o - r).abs().mean()),
            ratio_min=float(ratio.min()),
            ratio_max=float(ratio.max()),
            kl_mean=float(kl.mean()),
            kl_max=float(kl.max()),
            clipped=int(((ratio < 0.8) | (ratio > 1.2)).sum()),
        )


def aggregate_consistency(rows: list[dict[str, float | int]]) -> dict[str, float | int]:
    count = sum(int(r["active_tokens"]) for r in rows)
    if count <= 0:
        raise ValueError("missing consistency rows")
    result: dict[str, float | int] = {
        "active_tokens": count,
        "clipped": sum(int(r["clipped"]) for r in rows),
    }
    for key in ("policy_old_max", "old_ref_max", "ratio_max", "kl_max"):
        result[key] = max(r[key] for r in rows)
    result["ratio_min"] = min(r["ratio_min"] for r in rows)
    for key in ("policy_old_mean", "old_ref_mean", "kl_mean"):
        result[key] = sum(float(r[key]) * int(r["active_tokens"]) for r in rows) / count
    return result


def check_consistency(stats: dict[str, float | int], *, zero_b: bool) -> None:
    if not (
        stats["policy_old_max"] <= 0.02
        and stats["policy_old_mean"] <= 0.002
        and stats["ratio_min"] >= 0.98
        and stats["ratio_max"] <= 1.02
        and stats["clipped"] == 0
    ):
        raise ValueError(f"policy/old consistency gate: {stats}")
    if zero_b and not (stats["old_ref_max"] <= 0.02 and stats["kl_mean"] <= 0.0001):
        raise ValueError(f"zero-B reference consistency gate: {stats}")


def _chunk(
    head: nn.Linear, h: Tensor, target: Tensor, old: Tensor, ref: Tensor, adv: Tensor, denom: Tensor
) -> tuple[Tensor, Tensor, Tensor, list[weakref.ReferenceType[Tensor]]]:
    leaf = h.detach().requires_grad_(True)
    saved: list[weakref.ReferenceType[Tensor]] = []

    # Audit saved vocabulary tensors without owning them. Hooks do not change values.
    def pack(t: Tensor) -> Tensor:
        if t.ndim == 2 and t.shape[-1] == head.out_features:
            saved.append(weakref.ref(t))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        lp = selected_logps(head, leaf, target)
        loss = (objective(lp, old, ref, adv) / denom).sum()
        (dh,) = torch.autograd.grad(loss, leaf)
    if not bool(torch.isfinite(loss)) or not bool(torch.isfinite(dh).all()):
        raise ArithmeticError("nonfinite chunk loss/hidden gradient")
    return loss.detach(), dh.detach(), lp.detach(), saved


def backward_microbatch(
    hidden: Tensor,
    head: nn.Linear,
    targets: Tensor,
    mask: Tensor,
    old: Tensor,
    ref: Tensor,
    adv: Tensor,
    *,
    audit: KernelAudit | None = None,
    capture: list[dict[str, Any]] | None = None,
) -> tuple[Tensor, dict[str, float | int]]:
    positions = _positions(hidden, targets, mask)
    if hidden.shape[0] != 1 or not hidden.requires_grad or adv.shape != (1,):
        raise ValueError("differentiable microbatch1 required")
    if old.shape != targets.shape or ref.shape != targets.shape:
        raise ValueError("old/reference shape mismatch")
    if any(x.requires_grad for x in (old, ref, adv)):
        raise ValueError("detached old/ref/advantages required")
    expected_dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    if hidden.dtype != head.weight.dtype or head.weight.device != hidden.device:
        raise ValueError("head/hidden dtype or device mismatch")
    if any(x.device != hidden.device or x.dtype != expected_dtype for x in (old, ref, adv)):
        raise ValueError("old/ref/advantage precision or device mismatch")
    stats = audit if audit is not None else KernelAudit()
    gradient = torch.zeros_like(hidden, requires_grad=False)
    policy = torch.zeros_like(old)
    total = hidden.new_zeros(
        (), dtype=torch.float64 if hidden.dtype == torch.float64 else torch.float32
    )
    lengths = mask.sum(1).clamp(min=1)
    for start in range(0, len(positions), TOKEN_CHUNK):
        b, t = positions[start : start + TOKEN_CHUNK].unbind(1)
        loss, dh, lp, refs = _chunk(
            head, hidden.detach()[b, t], targets[b, t], old[b, t], ref[b, t], adv[b], 4 * lengths[b]
        )
        if any(r() is not None for r in refs):
            raise AssertionError("head graph survives chunk")
        stats.chunks.append((len(b), head.out_features))
        stats.released += 1
        gradient[b, t] = dh
        policy[b, t] = lp
        total += loss
        del loss, dh, lp, refs
    diagnostics = consistency(policy, old, ref, mask)
    if capture is not None:
        # Actual selected policy values used above, not another forward/head call.
        capture.append(
            dict(
                policy=policy.detach().cpu().tolist(),
                old=old.detach().cpu().tolist(),
                ref=ref.detach().cpu().tolist(),
                mask=mask.cpu().tolist(),
                diagnostics=dict(diagnostics),
                masked_positions="uncomputed zero placeholders; mask identifies actual values",
            )
        )
    torch.autograd.backward(hidden, grad_tensors=gradient)
    stats.backbone_backwards += 1
    return total.detach(), diagnostics


def lora_grads(model: Any) -> dict[str, Tensor]:
    result = {}
    for n, p in model.named_parameters():
        if "lora_" in n:
            if p.dtype != torch.float32 or p.grad is None or p.grad.dtype != torch.float32:
                raise ValueError("LoRA parameters and gradients must be FP32")
            if not bool(torch.isfinite(p.grad).all()):
                raise ArithmeticError("nonfinite LoRA gradient")
            result[n] = p.grad.detach().clone()
    if not result:
        raise ValueError("no LoRA gradients")
    return result
