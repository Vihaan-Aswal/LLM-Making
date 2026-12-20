"""Exact WSD (warmup -> stable -> 1-sqrt cooldown) learning-rate schedule (M05).

Refs: ADR-003, ADR-017, [P17], docs/04_STAGE1_ARCHITECTURE_SPEC.md §5.3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WSDSchedule:
    """Piecewise WSD schedule hitting exact 0.0 -> 1.0 -> 1.0 -> 0.0 boundaries."""

    total_steps: int = 9537
    warmup_steps: int = 300
    cooldown_start: int = 8106

    def __post_init__(self) -> None:
        if self.warmup_steps <= 0:
            raise ValueError(f"warmup_steps must be > 0, got {self.warmup_steps}")
        if self.cooldown_start < self.warmup_steps:
            raise ValueError("cooldown_start must be >= warmup_steps")
        if self.total_steps <= self.cooldown_start:
            raise ValueError("total_steps must be > cooldown_start")

    def lr_mult(self, step: int) -> float:
        """Return multiplier in [0.0, 1.0] for step."""
        if step <= 0:
            return 0.0
        if step < self.warmup_steps:
            return float(step) / float(self.warmup_steps)
        if step <= self.cooldown_start:
            return 1.0
        if step >= self.total_steps:
            return 0.0
        progress = float(step - self.cooldown_start) / float(self.total_steps - self.cooldown_start)
        return 1.0 - math.sqrt(progress)

    def apply_lr(self, optimizer: Any, step: int) -> float:
        """Scale every param group's base_lr by lr_mult(step), preserving lr_mult ratios."""
        mult = self.lr_mult(step)
        for group in optimizer.param_groups:
            base_lr = float(group.get("base_lr", group["lr"]))
            group["lr"] = base_lr * mult
        return mult


def pilot_wsd_schedule() -> WSDSchedule:
    """Gate-1 lean pilot WSD schedule (572 steps = 150M tokens @ B_tok=262,144)."""
    return WSDSchedule(total_steps=572, warmup_steps=30, cooldown_start=486)
