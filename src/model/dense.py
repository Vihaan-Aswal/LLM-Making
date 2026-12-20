"""Pure-PyTorch Dense Backbone (Arm 0 & Arm 1 — exact 111,700,736 params, M04).

Standard FP32 CE logits (NO torchao FP8, NO chunked nn.LinearCrossEntropyLoss per [U05]).
Refs: ADR-002, ADR-016, ADR-017, docs/04_STAGE1_ARCHITECTURE_SPEC.md §2.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.config import ModelConfig
from src.model.layers import KVCache, RMSNorm, TransformerBlock


class DenseTransformerLM(nn.Module):
    """Weight-tied causal language model with Pre-Norm GQA + QK-Norm + Partial RoPE + SwiGLU."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.d_model)  # [V, d_model]
        self.blocks = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_eps)
        self._init_weights()

    def _init_weights(self) -> None:
        std = self.config.init_std
        resid_std = std / math.sqrt(2.0 * self.config.init_depth)
        nn.init.normal_(self.wte.weight, mean=0.0, std=std)
        for block in self.blocks:
            nn.init.normal_(block.attn.w_q.weight, mean=0.0, std=std)
            nn.init.normal_(block.attn.w_k.weight, mean=0.0, std=std)
            nn.init.normal_(block.attn.w_v.weight, mean=0.0, std=std)
            nn.init.normal_(block.attn.w_o.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.mlp.w_gate.weight, mean=0.0, std=std)
            nn.init.normal_(block.mlp.w_up.weight, mean=0.0, std=std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=resid_std)
            nn.init.ones_(block.attn_norm.weight)
            nn.init.ones_(block.mlp_norm.weight)
            nn.init.ones_(block.attn.q_norm.weight)
            nn.init.ones_(block.attn.k_norm.weight)
        nn.init.ones_(self.final_norm.weight)

    def make_kv_cache(
        self,
        *,
        batch_size: int,
        max_seq_len: int,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> KVCache:
        dt = dtype if dtype is not None else self.wte.weight.dtype
        dev = device if device is not None else self.wte.weight.device
        return KVCache(
            n_layers=self.config.n_layers,
            batch_size=batch_size,
            n_kv_heads=self.config.n_kv_heads,
            max_seq_len=max_seq_len,
            d_head=self.config.d_head,
            dtype=dt,
            device=dev,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        pos_id: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = input_ids.shape  # [B, T]
        if pos_id is None:
            offset = kv_cache.seq_pos if kv_cache is not None else 0
            pos_id = (
                torch.arange(offset, offset + seq_len, device=input_ids.device, dtype=torch.int64)
                .unsqueeze(0)
                .expand(bsz, seq_len)
            )  # [B, T]

        x = self.wte(input_ids)  # [B, T, d_model]
        for block in self.blocks:
            x = block(x, pos_id=pos_id, doc_id=doc_id, kv_cache=kv_cache)

        if kv_cache is not None:
            kv_cache.advance(seq_len)

        h = self.final_norm(x)  # [B, T, d_model]
        # Weight-tied output head, explicitly cast to FP32 for loss stability ([U05]).
        logits = F.linear(h, self.wte.weight).float()  # [B, T, V]

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    def param_count_breakdown(self) -> dict[str, int]:
        """Return exact unique parameter counts per architectural component."""
        wte = self.wte.weight.numel()
        attn_proj = sum(
            b.attn.w_q.weight.numel()
            + b.attn.w_k.weight.numel()
            + b.attn.w_v.weight.numel()
            + b.attn.w_o.weight.numel()
            for b in self.blocks
        )
        qk_norm = sum(
            b.attn.q_norm.weight.numel() + b.attn.k_norm.weight.numel() for b in self.blocks
        )
        mlp = sum(
            b.mlp.w_gate.weight.numel() + b.mlp.w_up.weight.numel() + b.mlp.w_down.weight.numel()
            for b in self.blocks
        )
        block_norms = sum(
            b.attn_norm.weight.numel() + b.mlp_norm.weight.numel() for b in self.blocks
        )
        final_norm = self.final_norm.weight.numel()
        total_unique = sum(p.numel() for p in self.parameters())
        per_layer = (attn_proj + qk_norm + mlp + block_norms) // self.config.n_layers
        return {
            "wte": wte,
            "attn_proj": attn_proj,
            "qk_norm": qk_norm,
            "mlp": mlp,
            "block_norms": block_norms,
            "final_norm": final_norm,
            "per_layer": per_layer,
            "non_emb": total_unique - wte,
            "total_unique": total_unique,
        }
