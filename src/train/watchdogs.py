"""Training stability watchdogs: NaN/Inf, consecutive clipped spikes, and USD budget (M03)."""

from __future__ import annotations

import math

from src.train.modal_guards import CostWatchdog


class TrainingAbortError(RuntimeError):
    """Raised when a training health watchdog forces a clean abort."""


class TrainingWatchdog:
    """Checks non-finite loss/grad, >spike_limit consecutive spikes, and USD cap.

    A step is counted as a spike only when `grad_norm > spike_multiplier * grad_clip`
    (default `5.0 * grad_clip`), so normal early-training clipping does not false-abort.
    The counter resets to 0 on the first non-spike step. Exceeding `spike_limit`
    consecutive spikes raises TrainingAbortError so the trainer saves an emergency
    checkpoint and exits cleanly.
    """

    def __init__(
        self,
        *,
        grad_clip: float = 1.0,
        spike_limit: int = 20,
        spike_multiplier: float = 5.0,
        cost_watchdog: CostWatchdog | None = None,
    ) -> None:
        if grad_clip <= 0:
            raise ValueError(f"grad_clip must be > 0, got {grad_clip}")
        if spike_limit <= 0:
            raise ValueError(f"spike_limit must be > 0, got {spike_limit}")
        if spike_multiplier <= 0:
            raise ValueError(f"spike_multiplier must be > 0, got {spike_multiplier}")
        self.grad_clip = float(grad_clip)
        self.spike_limit = int(spike_limit)
        self.spike_multiplier = float(spike_multiplier)
        self.cost_watchdog = cost_watchdog
        self.consecutive_spikes = 0

    @property
    def spike_threshold(self) -> float:
        return self.spike_multiplier * self.grad_clip

    def check_step(self, *, step: int, loss: float, grad_norm: float) -> float:
        """Validate step health and return estimated USD spend (0.0 if no cost watchdog)."""
        if not math.isfinite(loss):
            raise TrainingAbortError(f"Non-finite loss at step {step}: {loss!r}")
        if not math.isfinite(grad_norm):
            raise TrainingAbortError(f"Non-finite grad_norm at step {step}: {grad_norm!r}")

        if grad_norm > self.spike_threshold:
            self.consecutive_spikes += 1
            if self.consecutive_spikes > self.spike_limit:
                raise TrainingAbortError(
                    f"Consecutive gradient spikes exceeded {self.spike_limit} at step {step} "
                    f"(count={self.consecutive_spikes}, grad_norm={grad_norm:.4f}, "
                    f"spike_threshold={self.spike_threshold:.4f})"
                )
        else:
            self.consecutive_spikes = 0

        if self.cost_watchdog is not None:
            return self.cost_watchdog.check()
        return 0.0
