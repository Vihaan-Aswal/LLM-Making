"""Zero-FLOP CPU-offloaded FP32 Tail-EMA across the final 15% WSD cooldown (M05).

Refs: [B06], [P14], docs/04_STAGE1_ARCHITECTURE_SPEC.md §5.3.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class CPUTailEMA:
    """Maintains FP32 shadow weights strictly on CPU (0 bytes GPU VRAM)."""

    def __init__(
        self,
        *,
        start_step: int = 8106,
        update_every: int = 20,
        decay: float = 0.95,
    ) -> None:
        if update_every <= 0:
            raise ValueError(f"update_every must be > 0, got {update_every}")
        if not (0.0 < decay < 1.0):
            raise ValueError(f"decay must be in (0, 1), got {decay}")
        self.start_step = start_step
        self.update_every = update_every
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] | None = None
        self.updates: int = 0

    @torch.no_grad()
    def maybe_update(self, model: nn.Module, step: int) -> bool:
        """Snapshot at start_step; apply EMA every update_every steps thereafter."""
        if step < self.start_step:
            return False

        if self.shadow is None:
            if step == self.start_step:
                self.shadow = {
                    name: p.detach().float().cpu().clone()
                    for name, p in model.named_parameters()
                }
                self.updates = 0
                return True
            return False

        if step > self.start_step and (step - self.start_step) % self.update_every == 0:
            d = self.decay
            one_minus_d = 1.0 - d
            for name, p in model.named_parameters():
                self.shadow[name].mul_(d).add_(p.detach().float().cpu(), alpha=one_minus_d)
            self.updates += 1
            return True
        return False

    def export_state_dict(self) -> dict[str, torch.Tensor]:
        if self.shadow is None:
            raise RuntimeError("CPUTailEMA shadow is not initialized yet")
        return {k: v.clone() for k, v in self.shadow.items()}

    @torch.no_grad()
    def load_into(self, model: nn.Module) -> None:
        if self.shadow is None:
            raise RuntimeError("CPUTailEMA shadow is not initialized yet")
        for name, p in model.named_parameters():
            p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))

    def state_dict(self) -> dict[str, Any]:
        return {
            "start_step": self.start_step,
            "update_every": self.update_every,
            "decay": self.decay,
            "updates": self.updates,
            "shadow": {k: v.clone() for k, v in self.shadow.items()}
            if self.shadow is not None
            else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.start_step = int(state["start_step"])
        self.update_every = int(state["update_every"])
        self.decay = float(state["decay"])
        self.updates = int(state["updates"])
        sh = state.get("shadow")
        self.shadow = (
            {k: v.float().cpu().clone() for k, v in sh.items()} if sh is not None else None
        )
