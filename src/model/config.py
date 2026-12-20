"""Stage 1 model configuration dataclasses and locked presets (M04).

Refs: ADR-002, ADR-016, ADR-017, docs/04_STAGE1_ARCHITECTURE_SPEC.md §2.1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AttnBackend = Literal["sdpa", "flex"]
LoopTransition = Literal["loop_mup", "n_rec"]

# Locked Arm 3 / Arm 4 prime moduli (docs/04 §4.1): 2,097,418 + 2,098,290 = 4,195,708 rows.
ENGRAM_PRIMES_N2: tuple[int, ...] = (
    262139,
    262147,
    262151,
    262153,
    262187,
    262193,
    262217,
    262231,
)
ENGRAM_PRIMES_N3: tuple[int, ...] = (
    262237,
    262253,
    262261,
    262271,
    262303,
    262313,
    262321,
    262331,
)

# Small prime moduli for fast local CPU / sm_75 unit tests.
TOY_ENGRAM_PRIMES_N2: tuple[int, ...] = (1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049)
TOY_ENGRAM_PRIMES_N3: tuple[int, ...] = (1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097)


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
    is_looped: bool = False
    n_prelude: int = 2
    n_shared_core: int = 4
    n_loops: int = 3
    n_coda: int = 2
    lpt_window: int = 128
    loop_transition: LoopTransition = "loop_mup"
    core_c_branch: float = 1.0
    use_engram: bool = False
    engram_layer_idx: int = 2
    engram_d_emb: int = 32
    engram_primes_n2: tuple[int, ...] = ENGRAM_PRIMES_N2
    engram_primes_n3: tuple[int, ...] = ENGRAM_PRIMES_N3
    engram_eos_token_id: int = 2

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
        if self.is_looped:
            if self.n_prelude < 0:
                raise ValueError(f"n_prelude must be >= 0, got {self.n_prelude}")
            if self.n_shared_core <= 0:
                raise ValueError(f"n_shared_core must be > 0, got {self.n_shared_core}")
            if self.n_loops < 1:
                raise ValueError(f"n_loops must be >= 1, got {self.n_loops}")
            if self.n_coda < 0:
                raise ValueError(f"n_coda must be >= 0, got {self.n_coda}")
            expected_layers = self.n_prelude + self.n_shared_core * self.n_loops + self.n_coda
            if self.n_layers != expected_layers:
                raise ValueError(
                    f"n_layers ({self.n_layers}) must equal "
                    f"n_prelude + n_shared_core * n_loops + n_coda ({expected_layers})"
                )
            if self.lpt_window < 1:
                raise ValueError(f"lpt_window must be >= 1, got {self.lpt_window}")
            if self.loop_transition not in ("loop_mup", "n_rec"):
                raise ValueError(f"Unsupported loop_transition={self.loop_transition!r}")
            if self.core_c_branch <= 0.0:
                raise ValueError(f"core_c_branch must be > 0, got {self.core_c_branch}")

    @property
    def d_rot(self) -> int:
        return int(round(self.d_head * self.partial_rotary_factor))

    @property
    def n_unique_layers(self) -> int:
        if self.is_looped:
            return self.n_prelude + self.n_shared_core + self.n_coda
        return self.n_layers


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


def arm2_loop_config(
    loop_transition: LoopTransition = "loop_mup",
    *,
    attn_backend: AttnBackend = "sdpa",
    lpt_window: int = 128,
) -> ModelConfig:
    """Locked Arm 2 Loop-2+4x3+2 LPT backbone (62,142,208 P7a / 62,142,976 P7b params).

    Refs: ADR-005, ADR-011, ADR-016, ADR-017, docs/04_STAGE1_ARCHITECTURE_SPEC.md §3.
    """
    if loop_transition == "loop_mup":
        core_c_branch = 1.0 / 3.0
        init_depth = 8  # L_unique = 2 + 4 + 2 = 8 (NO double-damping with L_eff=16)
    elif loop_transition == "n_rec":
        core_c_branch = 1.0
        init_depth = 16  # L_eff = 2 + 4*3 + 2 = 16
    else:
        raise ValueError(f"Unsupported loop_transition={loop_transition!r}")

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
        init_depth=init_depth,
        attn_backend=attn_backend,
        is_looped=True,
        n_prelude=2,
        n_shared_core=4,
        n_loops=3,
        n_coda=2,
        lpt_window=lpt_window,
        loop_transition=loop_transition,
        core_c_branch=core_c_branch,
    )


def toy_loop_config(
    loop_transition: LoopTransition = "loop_mup",
    *,
    attn_backend: AttnBackend = "sdpa",
    lpt_window: int = 128,
) -> ModelConfig:
    """Fast local sm_75 looped model preset (1 + 2x3 + 1 = 8 effective, 4 unique layers)."""
    if loop_transition == "loop_mup":
        core_c_branch = 1.0 / 3.0
        init_depth = 4  # L_unique = 1 + 2 + 1 = 4
    elif loop_transition == "n_rec":
        core_c_branch = 1.0
        init_depth = 8  # L_eff = 1 + 2*3 + 1 = 8
    else:
        raise ValueError(f"Unsupported loop_transition={loop_transition!r}")

    return ModelConfig(
        vocab_size=16_384,
        n_layers=8,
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
        init_depth=init_depth,
        attn_backend=attn_backend,
        is_looped=True,
        n_prelude=1,
        n_shared_core=2,
        n_loops=3,
        n_coda=1,
        lpt_window=lpt_window,
        loop_transition=loop_transition,
        core_c_branch=core_c_branch,
    )


def arm3_dense_engram_config(*, attn_backend: AttnBackend = "sdpa") -> ModelConfig:
    """Locked Arm 3 Dense + Layer-2 Engram (112,492,544 GPU + 134,262,656 table, ADR-006)."""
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
        use_engram=True,
        engram_layer_idx=2,
        engram_d_emb=32,
        engram_primes_n2=ENGRAM_PRIMES_N2,
        engram_primes_n3=ENGRAM_PRIMES_N3,
    )


def arm4_hero_config(
    loop_transition: LoopTransition = "loop_mup",
    *,
    attn_backend: AttnBackend = "sdpa",
    lpt_window: int = 128,
) -> ModelConfig:
    """Locked Arm 4 Hero Dual-Spine (62,934,016 P7a / 62,934,784 P7b GPU + 134,262,656 table)."""
    base = arm2_loop_config(
        loop_transition=loop_transition, attn_backend=attn_backend, lpt_window=lpt_window
    )
    return ModelConfig(
        **{
            **base.__dict__,
            "use_engram": True,
            "engram_layer_idx": 2,
            "engram_d_emb": 32,
            "engram_primes_n2": ENGRAM_PRIMES_N2,
            "engram_primes_n3": ENGRAM_PRIMES_N3,
        }
    )


def toy_engram_config(*, attn_backend: AttnBackend = "sdpa") -> ModelConfig:
    """Fast local sm_75 Dense + Layer-2 Engram preset with small prime tables."""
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
        use_engram=True,
        engram_layer_idx=2,
        engram_d_emb=32,
        engram_primes_n2=TOY_ENGRAM_PRIMES_N2,
        engram_primes_n3=TOY_ENGRAM_PRIMES_N3,
    )


def toy_hero_config(
    loop_transition: LoopTransition = "loop_mup",
    *,
    attn_backend: AttnBackend = "sdpa",
    lpt_window: int = 128,
) -> ModelConfig:
    """Fast local sm_75 Looped + Engram preset (Engram after 1-layer toy prelude)."""
    base = toy_loop_config(
        loop_transition=loop_transition, attn_backend=attn_backend, lpt_window=lpt_window
    )
    return ModelConfig(
        **{
            **base.__dict__,
            "use_engram": True,
            "engram_layer_idx": 1,
            "engram_d_emb": 32,
            "engram_primes_n2": TOY_ENGRAM_PRIMES_N2,
            "engram_primes_n3": TOY_ENGRAM_PRIMES_N3,
        }
    )
