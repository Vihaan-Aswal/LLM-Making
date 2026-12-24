"""Shared Stage 1 checkpoint & preset loader reused across M12–M14 eval/quant/profile CLIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.model import (
    DenseTransformerLM,
    LoopedTransformerLM,
    arm0_dense_config,
    arm2_loop_config,
    arm3_dense_engram_config,
    arm4_hero_config,
    toy_12m_config,
    toy_engram_config,
    toy_hero_config,
    toy_loop_config,
)
from src.model.config import AttnBackend

STAGE1_PRESETS: tuple[str, ...] = (
    "arm0_dense",
    "arm2_loop",
    "arm2_loop_p7a",
    "arm2_loop_p7b",
    "arm3_dense_engram",
    "arm4_hero",
    "arm4_hero_p7a",
    "arm4_hero_p7b",
    "toy_12m",
    "toy_loop_p7a",
    "toy_engram",
    "toy_hero_p7a",
)


def build_stage1_model(preset: str, *, attn_backend: AttnBackend = "sdpa") -> nn.Module:
    """Construct an uninitialized Stage 1 model from a canonical preset name."""
    if preset == "arm0_dense":
        return DenseTransformerLM(arm0_dense_config(attn_backend=attn_backend))
    if preset in ("arm2_loop", "arm2_loop_p7a"):
        return LoopedTransformerLM(arm2_loop_config("loop_mup", attn_backend=attn_backend))
    if preset == "arm2_loop_p7b":
        return LoopedTransformerLM(arm2_loop_config("n_rec", attn_backend=attn_backend))
    if preset == "arm3_dense_engram":
        return DenseTransformerLM(arm3_dense_engram_config(attn_backend=attn_backend))
    if preset in ("arm4_hero", "arm4_hero_p7a"):
        return LoopedTransformerLM(arm4_hero_config("loop_mup", attn_backend=attn_backend))
    if preset == "arm4_hero_p7b":
        return LoopedTransformerLM(arm4_hero_config("n_rec", attn_backend=attn_backend))
    if preset == "toy_12m":
        return DenseTransformerLM(toy_12m_config(attn_backend=attn_backend))
    if preset == "toy_loop_p7a":
        return LoopedTransformerLM(toy_loop_config("loop_mup", attn_backend=attn_backend))
    if preset == "toy_engram":
        return DenseTransformerLM(toy_engram_config(attn_backend=attn_backend))
    if preset == "toy_hero_p7a":
        return LoopedTransformerLM(toy_hero_config("loop_mup", attn_backend=attn_backend))
    raise ValueError(f"Unsupported Stage 1 model preset: {preset!r}")


def extract_state_dict(raw: Any) -> dict[str, torch.Tensor]:
    """Extract parameter state_dict from EMA export, full training checkpoint, or raw dict."""
    if isinstance(raw, dict):
        if "ema_weights" in raw:
            return raw["ema_weights"]
        if "model" in raw:
            return raw["model"]
    return raw


def load_stage1_checkpoint(
    ckpt_path: str | Path,
    preset: str,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    attn_backend: AttnBackend = "sdpa",
) -> nn.Module:
    """Build model from preset, strictly load checkpoint weights, and move to device/dtype."""
    model = build_stage1_model(preset, attn_backend=attn_backend)
    raw = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    sd = extract_state_dict(raw)
    missing, unexpected = model.load_state_dict(sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint mismatch for {preset} ({ckpt_path}): "
            f"missing={missing}, unexpected={unexpected}"
        )
    return model.to(device=device, dtype=dtype).eval()


def parse_checkpoint_spec(
    spec: str, *, default_preset: str = "arm0_dense"
) -> tuple[str, str, str]:
    """Parse `LABEL=PATH` or `LABEL=MODEL:PATH` into `(label, preset, path)`."""
    if "=" not in spec:
        raise ValueError(f"Expected LABEL=PATH or LABEL=MODEL:PATH, got {spec!r}")
    label, rhs = spec.split("=", 1)
    label = label.strip()
    rhs = rhs.strip()
    if ":" in rhs:
        maybe_preset, maybe_path = rhs.split(":", 1)
        if maybe_preset in STAGE1_PRESETS:
            return label, maybe_preset, maybe_path.strip()
    return label, default_preset, rhs
