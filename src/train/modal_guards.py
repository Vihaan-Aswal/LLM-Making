"""Code-level Modal cost guardrails, rate estimator, and spend watchdog (Layer 3).

Verified Dec 2026 Modal base rates (USD/second, override via rate_overrides if pricing shifts).
Refs: ADR-016, docs/05_EXPERIMENTS_EVAL_AND_HARDWARE.md §2.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

# Verified Dec 2026 Modal base rates (USD/s)
MODAL_RATES_USD_PER_SEC: dict[str, float] = {
    "RTX_PRO_6000": 0.000942,  # ~$3.391/hr
    "H100": 0.001192,  # ~$4.291/hr
    "CPU_CORE": 0.0000131,  # ~$0.0472/hr per physical core
    "RAM_GIB": 0.00000222,  # ~$0.00799/hr per GiB
}

_GPU_ALIASES: dict[str, str] = {
    "RTX_PRO_6000": "RTX_PRO_6000",
    "RTX-PRO-6000": "RTX_PRO_6000",
    "RTXPRO6000": "RTX_PRO_6000",
    "H100": "H100",
}

MAX_ALLOWED_TIMEOUT_S = 7200
MIN_SCALEDOWN_S = 2
MAX_SCALEDOWN_S = 60


class BudgetExceededError(RuntimeError):
    """Raised when a Modal job exceeds its configured CostWatchdog budget threshold."""


def estimate_all_in_rate_per_sec(
    gpu: str | None = None,
    cpu: float = 8,
    memory_mib: int = 16384,
    *,
    rate_overrides: Mapping[str, float] | None = None,
) -> float:
    """Estimate all-in Modal billing rate (USD/s) for GPU + CPU + RAM."""
    if cpu <= 0:
        raise ValueError(f"cpu must be > 0, got {cpu}")
    if memory_mib <= 0:
        raise ValueError(f"memory_mib must be > 0, got {memory_mib}")

    rates = dict(MODAL_RATES_USD_PER_SEC)
    if rate_overrides:
        for k, v in rate_overrides.items():
            if v < 0:
                raise ValueError(f"Rate override for {k!r} must be >= 0, got {v}")
            rates[k] = float(v)

    total = float(cpu) * rates["CPU_CORE"] + (float(memory_mib) / 1024.0) * rates["RAM_GIB"]
    if gpu is not None:
        key = _GPU_ALIASES.get(gpu.strip().upper(), gpu.strip().upper())
        if key not in rates:
            raise ValueError(f"Unknown Modal GPU tier {gpu!r}; known: {sorted(rates)}")
        total += rates[key]
    return total


def modal_safe_kwargs(
    *,
    gpu: str | None = None,
    cpu: float = 8,
    memory: int = 16384,
    timeout: int,
    max_containers: int = 1,
    min_containers: int = 0,
    scaledown_window: int = 5,
    retries: int = 0,
    allow_retries_reason: str | None = None,
    nonpreemptible: bool = False,
    region: str | None = None,
    volumes: Mapping[str, Any] | None = None,
    secrets: list[Any] | None = None,
) -> dict[str, Any]:
    """Build strictly validated kwargs for @app.function(...) with hard cost caps."""
    if max_containers != 1:
        raise ValueError(f"max_containers must be 1 for guarded runs, got {max_containers}")
    if min_containers != 0:
        raise ValueError(f"min_containers must be 0 to prevent idle burn, got {min_containers}")
    if not (isinstance(scaledown_window, int) and not isinstance(scaledown_window, bool)):
        raise ValueError(f"scaledown_window must be an int, got {scaledown_window!r}")
    if not (MIN_SCALEDOWN_S <= scaledown_window <= MAX_SCALEDOWN_S):
        raise ValueError(
            f"scaledown_window must be in [{MIN_SCALEDOWN_S}, {MAX_SCALEDOWN_S}], "
            f"got {scaledown_window}"
        )
    if timeout is None or not isinstance(timeout, int) or isinstance(timeout, bool):
        raise ValueError(f"timeout must be an explicit int in [1, {MAX_ALLOWED_TIMEOUT_S}]")
    if not (1 <= timeout <= MAX_ALLOWED_TIMEOUT_S):
        raise ValueError(f"timeout must be in [1, {MAX_ALLOWED_TIMEOUT_S}], got {timeout}")
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries}")
    if retries > 0 and not (allow_retries_reason and allow_retries_reason.strip()):
        raise ValueError("retries > 0 requires a non-empty allow_retries_reason")
    if nonpreemptible:
        raise ValueError("nonpreemptible=True is forbidden (3x Modal billing multiplier)")
    if region is not None:
        raise ValueError(f"region={region!r} is forbidden (1.15x-1.75x Modal billing multiplier)")
    if cpu <= 0:
        raise ValueError(f"cpu must be > 0, got {cpu}")
    if memory <= 0:
        raise ValueError(f"memory (MiB) must be > 0, got {memory}")

    kwargs: dict[str, Any] = {
        "cpu": cpu,
        "memory": memory,
        "timeout": timeout,
        "max_containers": max_containers,
        "min_containers": min_containers,
        "scaledown_window": scaledown_window,
        "retries": retries,
    }
    if gpu is not None:
        kwargs["gpu"] = gpu
    if volumes is not None:
        kwargs["volumes"] = dict(volumes)
    if secrets is not None:
        kwargs["secrets"] = list(secrets)
    return kwargs


class CostWatchdog:
    """Tracks elapsed wall time and estimated USD spend, raising before hitting the cap."""

    def __init__(
        self,
        max_job_usd: float,
        rate_per_sec: float,
        *,
        trip_fraction: float = 0.90,
        clock: Callable[[], float] = time.monotonic,
        on_trip: Callable[[float, float], None] | None = None,
    ) -> None:
        if max_job_usd <= 0:
            raise ValueError(f"max_job_usd must be > 0, got {max_job_usd}")
        if rate_per_sec <= 0:
            raise ValueError(f"rate_per_sec must be > 0, got {rate_per_sec}")
        if not (0.0 < trip_fraction <= 1.0):
            raise ValueError(f"trip_fraction must be in (0, 1], got {trip_fraction}")

        self.max_job_usd = float(max_job_usd)
        self.rate_per_sec = float(rate_per_sec)
        self.trip_fraction = float(trip_fraction)
        self._clock = clock
        self._on_trip = on_trip
        self._start_s = float(clock())
        self._tripped = False

    @property
    def trip_usd(self) -> float:
        return self.max_job_usd * self.trip_fraction

    def elapsed_s(self) -> float:
        return max(0.0, float(self._clock()) - self._start_s)

    def estimated_usd(self) -> float:
        return self.elapsed_s() * self.rate_per_sec

    def check(self) -> float:
        """Return estimated USD spend, or invoke on_trip once and raise BudgetExceededError."""
        est = self.estimated_usd()
        if est >= self.trip_usd:
            if not self._tripped and self._on_trip is not None:
                self._tripped = True
                self._on_trip(self.elapsed_s(), est)
            raise BudgetExceededError(
                f"CostWatchdog tripped: est=${est:.4f} >= trip=${self.trip_usd:.4f} "
                f"(cap=${self.max_job_usd:.4f}, elapsed={self.elapsed_s():.1f}s)"
            )
        return est
