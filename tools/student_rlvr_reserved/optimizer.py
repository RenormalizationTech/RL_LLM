"""Same full-vocabulary RLVR surrogate, including its reference KL and scaling."""

from __future__ import annotations

import math

import torch

from tools.student_rl14b.contracts import Slot
from tools.student_rl14b.update import NativeBackend
from tools.student_rlvr_reserved.trajectories import ReservedSlot


class ReservedBackend(NativeBackend):
    """The T14 top-k/top-p behavior sampler has no importance correction here."""

    def backward(self, slot: Slot, advantage: torch.Tensor) -> tuple[float, float]:
        if not isinstance(slot, ReservedSlot):
            raise ValueError("reserved slot and intervention mask required")
        ids, active = slot.training_ids()
        device = next(self.model.parameters()).device
        inputs = torch.tensor([slot.prompt_ids + ids], dtype=torch.long, device=device)
        attention = torch.ones_like(inputs)
        targets = torch.tensor([ids], dtype=torch.long, device=device)
        mask = torch.tensor([active], dtype=torch.bool, device=device)
        head = self.model.get_output_embeddings()
        kernel = self.kernel

        def hidden():
            return kernel.aligned_hidden(self.model, inputs, attention, len(slot.prompt_ids))

        with torch.no_grad():
            old = kernel.completion_logps(head, hidden(), targets, mask)
            with self.model.disable_adapter():
                ref = kernel.completion_logps(head, hidden(), targets, mask)
        loss, diagnostics = kernel.backward_microbatch(
            hidden(), head, targets, mask, old, ref, advantage.reshape(1)
        )
        if not all(math.isfinite(value) for value in diagnostics.values()):
            raise ArithmeticError("nonfinite reserved optimizer diagnostics")
        kernel.check_consistency(diagnostics, zero_b=False)
        if self.checkpoint is not None:
            self.checkpoint()
        return float(loss), float(diagnostics["kl_mean"]) / 4
