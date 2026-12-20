"""Pure-PyTorch Stage 1 model components (zero Hugging Face AutoModel wrappers)."""

from src.model.config import (
    LoopTransition,
    ModelConfig,
    arm0_dense_config,
    arm2_loop_config,
    toy_12m_config,
    toy_loop_config,
)
from src.model.dense import DenseTransformerLM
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
    "DenseTransformerLM",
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
    "build_lpt_sdpa_mask",
    "toy_12m_config",
    "toy_loop_config",
]
