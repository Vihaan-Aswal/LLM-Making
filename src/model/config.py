"""Stage 1 model configuration dataclasses and locked presets (M04).

Refs: ADR-002, ADR-016, ADR-017, docs/04_STAGE1_ARCHITECTURE_SPEC.md §2.1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AttnBackend = Literal["sdpa", "flex"]


@dataclass(frozen=True)
class ModelConfig:
    """Pure-PyTorch Stage 1 Transformer configuration."""

    vocab_size: int = 16_384
    n_layers: int = 16
    d_model: int = 768
    d_ff: int = 2048
    n_q_heads: int = 12
    n_kv_heads: int = 3
    d_head: int = 64
    partial_rotary_factor: float = 0.25
    rope_theta: float = 100_000.0
    rms_eps: float = 1e-6
    tie_word_embeddings: bool = True
    c_branch: float = 1.0
    init_std: float = 0.02
    init_depth: int = 16
    attn_backend: AttnBackend = "sdpa"

    def __post_init__(self) -> None:
        if self.n_q_heads * self.d_head != self.d_model:
            raise ValueError(
                f"n_q_heads ({self.n_q_heads}) * d_head ({self.d_head}) "
                f"must equal d_model ({self.d_model})"
            )
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_q_heads ({self.n_q_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if not (0.0 < self.partial_rotary_factor <= 1.0):
            raise ValueError(
                f"partial_rotary_factor must be in (0, 1], got {self.partial_rotary_factor}"
            )
        d_rot = int(round(self.d_head * self.partial_rotary_factor))
        if d_rot <= 0 or d_rot % 2 != 0:
            raise ValueError(f"d_rot ({d_rot}) must be positive and even")
        if self.init_depth <= 0:
            raise ValueError(f"init_depth must be > 0, got {self.init_depth}")
        if self.attn_backend not in ("sdpa", "flex"):
            raise ValueError(f"Unsupported attn_backend={self.attn_backend!r}")

    @property
    def d_rot(self) -> int:
        return int(round(self.d_head * self.partial_rotary_factor))


def arm0_dense_config(*, attn_backend: AttnBackend = "sdpa") -> ModelConfig:
    """Locked Arm 0 / Arm 1 Dense backbone (exact 111,700,736 params, ADR-002 / ADR-017)."""
    return ModelConfig(
        vocab_size=16_384,
        n_layers=16,
        d_model=768,
        d_ff=2048,
        n_q_heads=12,
        n_kv_heads=3,
        d_head=64,
        partial_rotary_factor=0.25,
        rope_theta=100_000.0,
        rms_eps=1e-6,
        tie_word_embeddings=True,
        c_branch=1.0,
        init_std=0.02,
        init_depth=16,
        attn_backend=attn_backend,
    )


def toy_12m_config(*, attn_backend: AttnBackend = "sdpa") -> ModelConfig:
    """Fast local sm_75 smoke/overfit preset (~7.8M unique params, matching Arm 0 design)."""
    return ModelConfig(
        vocab_size=16_384,
        n_layers=4,
        d_model=256,
        d_ff=768,
        n_q_heads=4,
        n_kv_heads=1,
        d_head=64,
        partial_rotary_factor=0.25,
        rope_theta=100_000.0,
        rms_eps=1e-6,
        tie_word_embeddings=True,
        c_branch=1.0,
        init_std=0.02,
        init_depth=4,
        attn_backend=attn_backend,
    )
