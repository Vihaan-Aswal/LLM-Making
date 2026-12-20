"""Pure-PyTorch Stage 1 model components (zero Hugging Face AutoModel wrappers)."""

from src.model.config import ModelConfig, arm0_dense_config, toy_12m_config
from src.model.dense import DenseTransformerLM
from src.model.layers import (
    GroupedQueryAttention,
    KVCache,
    PartialRoPE,
    RMSNorm,
    SwiGLU,
    TransformerBlock,
)

__all__ = [
    "DenseTransformerLM",
    "GroupedQueryAttention",
    "KVCache",
    "ModelConfig",
    "PartialRoPE",
    "RMSNorm",
    "SwiGLU",
    "TransformerBlock",
    "arm0_dense_config",
    "toy_12m_config",
]
