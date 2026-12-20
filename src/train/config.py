"""Declarative Stage 1 training configuration and YAML loader with SHA-256 fingerprint (M03).

Refs: ADR-002, ADR-004, ADR-016, ADR-017, docs/04_STAGE1_ARCHITECTURE_SPEC.md.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import yaml

ModelPreset = Literal[
    "arm0_dense",
    "toy_12m",
    "arm2_loop_p7a",
    "arm2_loop_p7b",
    "toy_loop_p7a",
    "toy_loop_p7b",
    "arm3_dense_engram",
    "arm4_hero_p7a",
    "arm4_hero_p7b",
    "toy_engram",
    "toy_hero_p7a",
    "toy_hero_p7b",
]
OptimizerChoice = Literal["adamw", "polar5", "normuon_ns5"]
SchedulePreset = Literal["full", "pilot", "dryrun"]
PrecisionMode = Literal["bf16", "fp32"]
AttnBackend = Literal["sdpa", "flex"]


@dataclass(frozen=True)
class TrainConfig:
    """Validated Stage 1 training configuration."""

    run_tag: str
    model: ModelPreset = "arm0_dense"
    optimizer: OptimizerChoice = "polar5"
    adamw_lr: float = 1.5e-3
    muon_lr: float = 3e-3
    wd: float = 0.1
    grad_clip: float = 1.0
    schedule: SchedulePreset = "full"
    total_steps: int = 9537
    warmup_steps: int = 300
    cooldown_start: int = 8106
    precision: PrecisionMode = "bf16"
    use_compile: bool = True
    attn_backend: AttnBackend = "sdpa"
    batch_tokens: int = 262_144
    micro_batch_2k: int = 32
    micro_batch_8k: int = 8
    eval_every: int = 250
    eval_batches: int = 4
    ckpt_every: int = 1500
    pre_cooldown_step: int = 8106
    ema_start: int = 8106
    ema_every: int = 20
    ema_decay: float = 0.95
    seed: int = 1337
    max_job_usd: float = 8.0
    spike_limit: int = 20
    spike_multiplier: float = 5.0
    lr_status: str = "LOCKED"

    def __post_init__(self) -> None:
        if self.model not in (
            "arm0_dense",
            "toy_12m",
            "arm2_loop_p7a",
            "arm2_loop_p7b",
            "toy_loop_p7a",
            "toy_loop_p7b",
            "arm3_dense_engram",
            "arm4_hero_p7a",
            "arm4_hero_p7b",
            "toy_engram",
            "toy_hero_p7a",
            "toy_hero_p7b",
        ):
            raise ValueError(f"Unsupported model preset: {self.model!r}")
        if self.optimizer not in ("adamw", "polar5", "normuon_ns5"):
            raise ValueError(f"Unsupported optimizer: {self.optimizer!r}")
        if self.schedule not in ("full", "pilot", "dryrun"):
            raise ValueError(f"Unsupported schedule: {self.schedule!r}")
        if self.precision not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported precision: {self.precision!r}")
        if self.attn_backend not in ("sdpa", "flex"):
            raise ValueError(f"Unsupported attn_backend: {self.attn_backend!r}")
        if self.batch_tokens <= 0:
            raise ValueError("batch_tokens must be > 0")
        if self.batch_tokens == 262_144:
            if (self.batch_tokens // 2048) % self.micro_batch_2k != 0:
                raise ValueError(
                    f"micro_batch_2k={self.micro_batch_2k} must evenly divide "
                    f"b_short={self.batch_tokens // 2048}"
                )
            if (self.batch_tokens // 8192) % self.micro_batch_8k != 0:
                raise ValueError(
                    f"micro_batch_8k={self.micro_batch_8k} must evenly divide "
                    f"b_long={self.batch_tokens // 8192}"
                )
        if self.total_steps <= 0 or self.warmup_steps <= 0:
            raise ValueError("total_steps and warmup_steps must be > 0")
        if self.cooldown_start < self.warmup_steps or self.total_steps <= self.cooldown_start:
            raise ValueError("Must satisfy warmup_steps <= cooldown_start < total_steps")
        if self.max_job_usd <= 0:
            raise ValueError("max_job_usd must be > 0")
        if self.spike_limit <= 0:
            raise ValueError("spike_limit must be > 0")
        if self.spike_multiplier <= 0:
            raise ValueError("spike_multiplier must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def with_overrides(
        self,
        *,
        adamw_lr: float | None = None,
        muon_lr: float | None = None,
        optimizer: OptimizerChoice | None = None,
        micro_batch_2k: int | None = None,
        micro_batch_8k: int | None = None,
        lr_status: str | None = None,
        max_job_usd: float | None = None,
    ) -> TrainConfig:
        """Return a validated TrainConfig copy with explicit non-None overrides applied."""
        updates: dict[str, Any] = {}
        if adamw_lr is not None:
            updates["adamw_lr"] = float(adamw_lr)
        if muon_lr is not None:
            updates["muon_lr"] = float(muon_lr)
        if optimizer is not None:
            updates["optimizer"] = optimizer
        if micro_batch_2k is not None:
            updates["micro_batch_2k"] = int(micro_batch_2k)
        if micro_batch_8k is not None:
            updates["micro_batch_8k"] = int(micro_batch_8k)
        if lr_status is not None:
            updates["lr_status"] = lr_status
        if max_job_usd is not None:
            updates["max_job_usd"] = float(max_job_usd)
        if not updates:
            return self
        return replace(self, **updates)

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrainConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Config YAML {path} must decode to a mapping")
        return cls(**raw)
