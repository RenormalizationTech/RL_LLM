"""Memory-bounded P1 PPO and GRPO on the same sampled actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from transformers import (
    LogitsProcessorList,
    TemperatureLogitsWarper,
    TopKLogitsWarper,
    TopPLogitsWarper,
)

from tools.rlaif.p1_online_rollout import Rollout
from tools.student_feasibility import gpu_kernel_14b as kernel
from tools.student_rl14b import update as native_update

ACTOR_LR, CRITIC_LR = 1e-4, 5e-5
CLIP, KL_BETA, MAX_GRAD_NORM = 0.2, 0.04, 1.0
HEAD_CHUNK = 64
PREFIXES = (0, 704, 1408, 2112, 2816)


def finite(value: Tensor, name: str) -> None:
    if not torch.isfinite(value).all():
        raise ArithmeticError(f"Nonfinite {name}")


def policy_warpers(settings: dict[str, Any]) -> LogitsProcessorList:
    # All remaining fixed3072 processors are no-ops. Freeze the complete
    # GenerationConfig and validate against the actual chain in CPU tests.
    return LogitsProcessorList(
        [
            TemperatureLogitsWarper(settings["temperature"]),
            TopKLogitsWarper(settings["top_k"]),
            TopPLogitsWarper(settings["top_p"]),
        ]
    )


def group_advantages(rewards: Tensor) -> Tensor:
    mean = rewards.mean(dim=-1, keepdim=True)
    scale = rewards.std(dim=-1, correction=1, keepdim=True)
    return (rewards - mean) / (scale + 1e-4)


def objective(
    logp: Tensor, supported: Tensor, behavior: Tensor, raw: Tensor, ref: Tensor, adv: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Use filtered policies for ratios and the native full-support reference KL."""
    ratio = torch.where(supported, (logp - behavior).exp(), 0.0)
    clipped_ratio = ratio.clamp(1 - CLIP, 1 + CLIP)
    actor = -torch.minimum(ratio * adv, clipped_ratio * adv)
    delta = ref - raw
    kl = delta.expm1() - delta
    return actor + KL_BETA * kl, ratio, kl, ratio != clipped_ratio


def selected(
    head: nn.Linear, hidden: Tensor, targets: Tensor, warpers: LogitsProcessorList
) -> tuple[Tensor, Tensor, Tensor]:
    raw_scores = head(hidden).float()
    finite(raw_scores, "head logits")
    scaled = raw_scores / warpers[0].temperature
    raw = scaled.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)
    # Sample support is discrete. Compute the exact HF mask outside autograd,
    # then differentiate the softmax over the supported logits.
    with torch.no_grad():
        processed = warpers(None, raw_scores.detach())
        keep = torch.isfinite(processed)
    filtered = scaled.masked_fill(~keep, -torch.inf).log_softmax(-1)
    logp = filtered.gather(1, targets[:, None]).squeeze(1)
    supported = keep.gather(1, targets[:, None]).squeeze(1)
    # A finite placeholder keeps the masked branch safe during backward.
    return torch.where(supported, logp, 0.0), supported, raw


def make_critic(model) -> nn.Linear:
    head = model.get_output_embeddings()
    critic = nn.Linear(head.in_features, 1, device=head.weight.device, dtype=torch.float32)
    nn.init.zeros_(critic.weight)
    nn.init.zeros_(critic.bias)
    return critic


@dataclass
class _Draw:
    row: Rollout
    inputs: Tensor
    positions: Tensor
    tokens: Tensor
    behavior: Tensor

    @classmethod
    def from_rollout(cls, row: Rollout, device: torch.device) -> _Draw:
        if not row.prompt or len(row.ids) != len(row.behavior):
            raise ValueError("Rollout token/probability alignment")
        positions = [i for i, value in enumerate(row.behavior) if value is not None]
        if not positions:
            raise ValueError("No sampled actions in rollout")
        inputs = torch.tensor([row.prompt + row.ids], device=device)
        behavior = torch.tensor([row.behavior[i] for i in positions], device=device)
        finite(behavior, "behavior log probabilities")
        if (behavior > 0).any():
            raise ValueError("Behavior log probabilities must be nonpositive")
        return cls(
            row,
            inputs,
            torch.tensor(positions, device=device),
            torch.tensor([row.ids[i] for i in positions], device=device),
            behavior,
        )

    def aligned(self, model) -> Tensor:
        return kernel.aligned_hidden(
            model, self.inputs, torch.ones_like(self.inputs), len(self.row.prompt)
        )[0]


class OnlineTrainer:
    def __init__(self, model, settings, arm, adamw):
        if arm not in {"ppo", "grpo"}:
            raise ValueError(f"Unknown arm {arm}")
        self.model = model
        self.warpers = policy_warpers(settings)
        self.actor = native_update.parameters(model)
        self.critic = make_critic(model) if arm == "ppo" else None
        self.params = [{"params": self.actor}]
        if self.critic is not None:
            self.params.append({"params": list(self.critic.parameters()), "lr": CRITIC_LR})
        self.adamw = adamw
        self.opt = self.new_optimizer()
        self.head = model.get_output_embeddings()
        kernel.validate_head(self.head, cuda=self.head.weight.is_cuda)
        if any(isinstance(layer, nn.Dropout) and layer.p for layer in model.modules()):
            raise ValueError("Online replay requires zero model dropout")
        if getattr(model.config, "attention_dropout", 0):
            raise ValueError("Online replay requires zero attention dropout")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.eval()

    def new_optimizer(self):
        return torch.optim.AdamW(self.params, **self.adamw)

    def _reference(self, draw: _Draw) -> Tensor:
        with torch.no_grad(), self.model.disable_adapter():
            hidden = draw.aligned(self.model)[draw.positions]
            chunks = []
            for features, target in zip(
                hidden.split(HEAD_CHUNK), draw.tokens.split(HEAD_CHUNK), strict=True
            ):
                scores = self.head(features).float()
                finite(scores, "reference logits")
                logp = (scores / self.warpers[0].temperature).log_softmax(-1)
                chunks.append(logp.gather(1, target[:, None]).squeeze(1))
            return torch.cat(chunks)

    def _actor_pass(
        self,
        draw: _Draw,
        hidden: Tensor,
        ref: Tensor,
        advantage: Tensor,
        *,
        backward: bool,
        divisor: int,
    ) -> dict[str, float | int]:
        gradient = torch.zeros_like(hidden) if backward else None
        all_lp, all_ratios, all_kl, all_support, all_clipped, all_loss = [], [], [], [], [], []
        indices = torch.arange(len(draw.positions), device=hidden.device)
        for index in indices.split(HEAD_CHUNK):
            positions = draw.positions[index]
            leaf = hidden.detach()[positions].requires_grad_(backward)
            logp, supported, raw = selected(self.head, leaf, draw.tokens[index], self.warpers)
            loss, ratio, kl, clipped = objective(
                logp, supported, draw.behavior[index], raw, ref[index], advantage[index]
            )
            if gradient is not None:
                (chunk_gradient,) = torch.autograd.grad(loss.sum() / divisor, leaf)
                gradient[positions] = chunk_gradient
            all_loss.append(loss.detach())
            all_lp.append(logp.detach())
            all_ratios.append(ratio.detach())
            all_kl.append(kl.detach())
            all_support.append(supported)
            all_clipped.append(clipped)
        if gradient is not None:
            finite(gradient, "hidden gradient")
            hidden.backward(gradient)
        lp, ratio, kl, supported, clipped, loss = map(
            torch.cat, (all_lp, all_ratios, all_kl, all_support, all_clipped, all_loss)
        )
        for name, values in (("loss", loss), ("ratio", ratio), ("KL", kl)):
            finite(values, name)
        drift = (lp[supported] - draw.behavior[supported]).abs()
        return {
            "tokens": len(lp),
            "loss": float(loss.mean()),
            "kl_mean": float(kl.mean()),
            "ratio_min": float(ratio.min()),
            "ratio_max": float(ratio.max()),
            "clipped": int(clipped.sum()),
            "support_lost": int((~supported).sum()),
            "replay_error_total": float(drift.sum()),
            "replay_error_max": float(drift.max()) if len(drift) else 0.0,
        }

    def step(self, rows, rewards, *, past_reward: float, replay_gate=None) -> dict[str, Any]:
        if (
            len(rows) != 16
            or len(rewards) != 16
            or any(
                r not in (0, 1) or (row.capped and r) for row, r in zip(rows, rewards, strict=True)
            )
            or len({row.case for row in rows}) != 4
            or any(
                len({row.case for row in rows[i : i + 4]}) != 1
                or [row.draw for row in rows[i : i + 4]] != list(range(4))
                for i in range(0, 16, 4)
            )
        ):
            raise ValueError("Expected all sixteen ordered K4G4 draws and binary terminal rewards")
        device = self.head.weight.device
        draws = [_Draw.from_rollout(row, device) for row in rows]
        targets = torch.tensor(rewards, dtype=torch.float32, device=device)
        group_adv = group_advantages(targets.reshape(4, 4)).flatten()
        self.opt.zero_grad(set_to_none=True)
        before, after, work, value_metrics = [], [], [], []
        self.model.train()
        for i, draw in enumerate(draws):
            ref = self._reference(draw)
            hidden = draw.aligned(self.model)
            if self.critic is None:
                advantage = group_adv[i].expand_as(draw.behavior)
            else:
                features = hidden.detach()[draw.positions].float()
                pred = self.critic(features).squeeze(-1).sigmoid()
                advantage = targets[i] - pred.detach()
                mse = (pred - targets[i]).square().mean()
                finite(mse, "critic loss")
                (mse / len(draws)).backward()
                value_metrics.append(
                    {
                        "mse": float(mse.detach()),
                        "constant_mse": float((targets[i] - past_reward).square()),
                        "prefix_squared_errors": {
                            p: float((pred[p].detach() - targets[i]).square())
                            for p in PREFIXES
                            if p < len(pred)
                        },
                    }
                )
            before.append(
                self._actor_pass(
                    draw,
                    hidden,
                    ref,
                    advantage,
                    backward=True,
                    divisor=len(draws) * len(draw.behavior),
                )
            )
            work.append((ref, advantage))
        pre = summarize_pass(before)
        for param in self.actor:
            if param.grad is None:
                raise ArithmeticError("Missing actor gradient")
            finite(param.grad, "actor gradient")
        actor_norm = nn.utils.clip_grad_norm_(
            self.actor, MAX_GRAD_NORM, error_if_nonfinite=True, foreach=False
        )
        critic_norm = None
        if self.critic is not None:
            critic_norm = nn.utils.clip_grad_norm_(
                list(self.critic.parameters()),
                MAX_GRAD_NORM,
                error_if_nonfinite=True,
                foreach=False,
            )
        diagnostics = {
            "actor_grad_norm": float(actor_norm),
            "critic_grad_norm": float(critic_norm) if critic_norm is not None else None,
            "pre": pre,
            "value": summarize_value(value_metrics),
        }
        replay_failures = replay_gate(pre) if replay_gate is not None else []
        if replay_failures:
            self.opt.zero_grad(set_to_none=True)
            self.model.eval()
            return {**diagnostics, "replay_failures": replay_failures, "stepped": False}
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.model.eval()
        with torch.no_grad():
            errors = []
            for i, (draw, (ref, advantage)) in enumerate(zip(draws, work, strict=True)):
                hidden = draw.aligned(self.model)
                after.append(
                    self._actor_pass(draw, hidden, ref, advantage, backward=False, divisor=1)
                )
                if self.critic is not None:
                    features = hidden[draw.positions].float()
                    prediction = self.critic(features).squeeze(-1).sigmoid()
                    errors.append((prediction - targets[i]).square().mean())
            post_value_mse = None
            if errors:
                value_mse = torch.stack(errors).mean()
                finite(value_mse, "post-fit critic MSE")
                post_value_mse = float(value_mse)
        return {
            **diagnostics,
            "post": summarize_pass(after),
            "value_post_fit_mse": post_value_mse,
            "stepped": True,
        }


def summarize_pass(rows: list[dict[str, float | int]]) -> dict[str, float | int]:
    tokens = sum(row["tokens"] for row in rows)
    lost = sum(row["support_lost"] for row in rows)
    return {
        "tokens": tokens,
        "loss": sum(row["loss"] for row in rows) / len(rows),
        "kl_mean": sum(row["kl_mean"] for row in rows) / len(rows),
        "ratio_min": min(row["ratio_min"] for row in rows),
        "ratio_max": max(row["ratio_max"] for row in rows),
        "clip_fraction": sum(row["clipped"] for row in rows) / tokens,
        "support_loss_fraction": lost / tokens,
        "supported_logp_error_max": max(row["replay_error_max"] for row in rows),
        "supported_logp_error_mean": sum(row["replay_error_total"] for row in rows)
        / max(tokens - lost, 1),
    }


def summarize_value(rows):
    if not rows:
        return None
    by_prefix = {}
    for prefix in PREFIXES:
        reached = [row for row in rows if prefix in row["prefix_squared_errors"]]
        if reached:
            by_prefix[str(prefix)] = {
                "draws": len(reached),
                "mse": sum(row["prefix_squared_errors"][prefix] for row in reached) / len(reached),
                "constant_mse": sum(row["constant_mse"] for row in reached) / len(reached),
            }
    return {
        "mse": sum(row["mse"] for row in rows) / len(rows),
        "constant_mse": sum(row["constant_mse"] for row in rows) / len(rows),
        "prefix": by_prefix,
    }
