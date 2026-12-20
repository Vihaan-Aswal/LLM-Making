"""Pure-PyTorch Stage 1 model components (zero Hugging Face AutoModel wrappers)."""

from src.model.config import (
    LoopTransition,
    ModelConfig,
    arm0_dense_config,
    arm2_loop_config,
    arm3_dense_engram_config,
    arm4_hero_config,
    toy_12m_config,
    toy_engram_config,
    toy_hero_config,
    toy_loop_config,
)
from src.model.dense import DenseTransformerLM
from src.model.engram import (
    ENGRAM_PRIMES_N2,
    ENGRAM_PRIMES_N3,
    TOY_ENGRAM_PRIMES_N2,
    TOY_ENGRAM_PRIMES_N3,
    EngramDecodeHistory,
    EngramLayer,
    load_canon_lut,
)
from src.model.engram_offload import EngramOffloadTable, GateRQEngramTable
from src.model.layers import (
    GroupedQueryAttention,
    KVCache,
    PartialRoPE,
    RMSNorm,
    SwiGLU,
    TransformerBlock,
)
from src.model.looped import (
    LoopedCoreBlock,
    LoopedTransformerLM,
    LPTKVCache,
    build_lpt_sdpa_mask,
)

__all__ = [
    "ENGRAM_PRIMES_N2",
    "ENGRAM_PRIMES_N3",
    "TOY_ENGRAM_PRIMES_N2",
    "TOY_ENGRAM_PRIMES_N3",
    "DenseTransformerLM",
    "EngramDecodeHistory",
    "EngramLayer",
    "EngramOffloadTable",
    "GateRQEngramTable",
    "GroupedQueryAttention",
    "KVCache",
    "LPTKVCache",
    "LoopTransition",
    "LoopedCoreBlock",
    "LoopedTransformerLM",
    "ModelConfig",
    "PartialRoPE",
    "RMSNorm",
    "SwiGLU",
    "TransformerBlock",
    "arm0_dense_config",
    "arm2_loop_config",
    "arm3_dense_engram_config",
    "arm4_hero_config",
    "build_lpt_sdpa_mask",
    "load_canon_lut",
    "toy_12m_config",
    "toy_engram_config",
    "toy_hero_config",
    "toy_loop_config",
]
