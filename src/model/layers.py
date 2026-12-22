"""Pure-PyTorch building blocks for Stage 1 Dense & Looped Transformers (M04).

All linear projections stay strictly unfused (separate W_Q, W_K, W_V, W_O and
W_gate, W_up, W_down) for Split-Muon orthogonalization ([P22] §3.1).
Refs: ADR-002, ADR-016, ADR-017, [B02], [B06], [P13], [R02], [R06].
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.config import ModelConfig


def build_causal_sdpa_mask(
    *,
    t_q: int,
    t_k: int,
    offset: int,
    doc_id: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor | None, bool]:
    """Build causal (and optional intra-document) boolean SDPA mask once per forward pass."""
    if doc_id is not None:
        q_pos = torch.arange(offset, offset + t_q, device=device).unsqueeze(1)  # [T_q, 1]
        k_pos = torch.arange(t_k, device=device).unsqueeze(0)  # [1, T_k]
        causal = k_pos <= q_pos  # [T_q, T_k]
        if doc_id.shape[1] == t_k:
            q_doc = doc_id[:, offset : offset + t_q]  # [B, T_q]
            k_doc = doc_id  # [B, T_k]
        else:
            q_doc = doc_id  # [B, T_q]
            k_doc = doc_id  # [B, T_q] (t_q == t_k)
        same_doc = q_doc.unsqueeze(2) == k_doc.unsqueeze(1)  # [B, T_q, T_k]
        mask = (same_doc & causal.unsqueeze(0)).unsqueeze(1)  # [B, 1, T_q, T_k]
        return mask, False

    if offset == 0 and t_q == t_k:
        return None, True  # fast fused causal SDPA path
    if t_q == 1:
        return None, False  # single-token decode attends to all cached <= seq_pos keys

    q_pos = torch.arange(offset, offset + t_q, device=device).unsqueeze(1)  # [T_q, 1]
    k_pos = torch.arange(t_k, device=device).unsqueeze(0)  # [1, T_k]
    mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)  # [1, 1, T_q, T_k]
    return mask, False


_COMPILED_CREATE_BLOCK_MASK: Any | None = None


def _get_create_block_mask(device: torch.device) -> Any:
    global _COMPILED_CREATE_BLOCK_MASK
    from torch.nn.attention.flex_attention import create_block_mask

    if device.type == "cuda":
        if _COMPILED_CREATE_BLOCK_MASK is None:
            try:
                _COMPILED_CREATE_BLOCK_MASK = torch.compile(create_block_mask)
            except Exception:
                _COMPILED_CREATE_BLOCK_MASK = create_block_mask
        return _COMPILED_CREATE_BLOCK_MASK
    return create_block_mask


def _pack_block_mask(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack boolean [B, 1, N_q, N_kv] tile mask into (num_blocks, indices) int32 tensors."""
    num = mask.sum(dim=-1, dtype=torch.int32)
    idx = mask.to(torch.int32).argsort(dim=-1, descending=True, stable=True).to(torch.int32)
    return num, idx


def build_causal_flex_block_mask(
    *,
    bsz: int,
    t_q: int,
    t_k: int,
    doc_id: torch.Tensor | None,
    device: torch.device,
    block_size: int = 128,
) -> Any:
    """Build causal (and optional intra-document) FlexAttention BlockMask in O(blocks)."""
    from torch.nn.attention.flex_attention import BlockMask

    if doc_id is not None:

        def mask_mod(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ) -> torch.Tensor:
            return (q_idx >= kv_idx) & (doc_id[b, q_idx] == doc_id[b, kv_idx])

        bm_b: int | None = bsz
    else:

        def mask_mod(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ) -> torch.Tensor:
            return q_idx >= kv_idx

        bm_b = None

    if t_q != t_k or t_q % block_size != 0:
        cbm = _get_create_block_mask(device)
        return cbm(
            mask_mod, B=bm_b, H=None, Q_LEN=t_q, KV_LEN=t_k, BLOCK_SIZE=block_size, device=device
        )

    n_blk = t_q // block_size
    blk_idx = torch.arange(n_blk, device=device)
    q_blk = blk_idx.view(1, 1, n_blk, 1)  # [1, 1, N, 1]
    k_blk = blk_idx.view(1, 1, 1, n_blk)  # [1, 1, 1, N]

    if doc_id is not None:
        # doc_id is monotonically non-decreasing per row, so tile endpoints fully classify tiles.
        doc_blocks = doc_id.view(bsz, n_blk, block_size)
        doc_min = doc_blocks[:, :, 0]  # [B, N]
        doc_max = doc_blocks[:, :, -1]  # [B, N]
        q_min = doc_min.view(bsz, 1, n_blk, 1)
        q_max = doc_max.view(bsz, 1, n_blk, 1)
        k_min = doc_min.view(bsz, 1, 1, n_blk)
        k_max = doc_max.view(bsz, 1, 1, n_blk)

        full_mask = (k_blk < q_blk) & (q_max == k_min)
        partial_mask = (k_blk <= q_blk) & (q_min <= k_max) & (~full_mask)
    else:
        full_mask = (k_blk < q_blk).expand(1, 1, n_blk, n_blk)
        partial_mask = (k_blk == q_blk).expand(1, 1, n_blk, n_blk)

    kv_num, kv_idx = _pack_block_mask(partial_mask)
    full_num, full_idx = _pack_block_mask(full_mask)
    return BlockMask.from_kv_blocks(
        kv_num,
        kv_idx,
        full_num,
        full_idx,
        BLOCK_SIZE=block_size,
        mask_mod=mask_mod,
        seq_lengths=(t_q, t_k),
    )


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with FP32 variance stability ([R02])."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))  # [dim]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute norm and weight scale in FP32, then cast back to input dtype so BF16
        # activations are never promoted to FP32 by the FP32 learnable weight parameter.
        x_f32 = x.float()  # [..., dim]
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)  # [..., 1]
        return ((x_f32 * inv_rms) * self.weight.float()).to(x.dtype)  # [..., dim]


class PartialRoPE(nn.Module):
    """Partial Rotary Position Embedding applied to first d_rot dims ([P13], [B02]).

    Supports explicit per-token pos_id [B, T] for intra-document resets and KV-cache decode.
    """

    def __init__(
        self,
        d_head: int = 64,
        partial_rotary_factor: float = 0.25,
        theta: float = 100_000.0,
    ) -> None:
        super().__init__()
        self.d_head = d_head
        self.d_rot = int(round(d_head * partial_rotary_factor))
        if self.d_rot <= 0 or self.d_rot % 2 != 0:
            raise ValueError(f"d_rot ({self.d_rot}) must be positive and even")
        self.theta = float(theta)

        half_rot = self.d_rot // 2
        idx = torch.arange(0, self.d_rot, 2, dtype=torch.float32)  # [d_rot // 2]
        inv_freq = 1.0 / (self.theta ** (idx / self.d_rot))  # [d_rot // 2]
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        assert inv_freq.shape == (half_rot,)

    def compute_cos_sin(self, pos_id: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute FP32 (cos, sin) [B, 1, T, d_rot // 2] once per forward pass."""
        angles = pos_id.float().unsqueeze(-1) * self.inv_freq  # [B, T, d_rot // 2]
        cos = torch.cos(angles).unsqueeze(1)  # [B, 1, T, d_rot // 2]
        sin = torch.sin(angles).unsqueeze(1)  # [B, 1, T, d_rot // 2]
        return cos, sin

    def forward(
        self,
        x: torch.Tensor,
        pos_id: torch.Tensor,
        *,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Apply partial RoPE to x [B, H, T, d_head] using pos_id [B, T] or cached cos_sin."""
        # x_rot: [B, H, T, d_rot], x_pass: [B, H, T, d_head - d_rot]
        x_rot = x[..., : self.d_rot]
        x_pass = x[..., self.d_rot :]

        if cos_sin is None:
            cos, sin = self.compute_cos_sin(pos_id)
        else:
            cos, sin = cos_sin

        half = self.d_rot // 2
        x1 = x_rot[..., :half].float()  # [B, H, T, d_rot // 2]
        x2 = x_rot[..., half:].float()  # [B, H, T, d_rot // 2]
        r1 = x1 * cos - x2 * sin  # [B, H, T, d_rot // 2]
        r2 = x1 * sin + x2 * cos  # [B, H, T, d_rot // 2]
        x_rot_out = torch.cat([r1, r2], dim=-1).to(x.dtype)  # [B, H, T, d_rot]

        if x_pass.shape[-1] == 0:
            return x_rot_out
        return torch.cat([x_rot_out, x_pass], dim=-1)  # [B, H, T, d_head]


class KVCache:
    """Pre-allocated per-layer KV cache for multi-token prefill & single-token decode."""

    def __init__(
        self,
        *,
        n_layers: int,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        d_head: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.n_kv_heads = n_kv_heads
        self.max_seq_len = max_seq_len
        self.d_head = d_head
        self.dtype = dtype
        self.device = torch.device(device)
        self.seq_pos = 0

        # Pre-allocate contiguous [B, n_kv_heads, max_seq_len, d_head] buffers per layer.
        self.k_cache: list[torch.Tensor] = [
            torch.empty((batch_size, n_kv_heads, max_seq_len, d_head), dtype=dtype, device=device)
            for _ in range(n_layers)
        ]
        self.v_cache: list[torch.Tensor] = [
            torch.empty((batch_size, n_kv_heads, max_seq_len, d_head), dtype=dtype, device=device)
            for _ in range(n_layers)
        ]

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new K/V [B, n_kv_heads, T, d_head] and return filled prefix [B, n_kv, L, D]."""
        t_new = k.shape[2]
        end = self.seq_pos + t_new
        if end > self.max_seq_len:
            raise ValueError(
                f"KVCache overflow: seq_pos={self.seq_pos} + T={t_new} > max={self.max_seq_len}"
            )
        self.k_cache[layer_idx][:, :, self.seq_pos : end, :] = k
        self.v_cache[layer_idx][:, :, self.seq_pos : end, :] = v
        return (
            self.k_cache[layer_idx][:, :, :end, :],
            self.v_cache[layer_idx][:, :, :end, :],
        )

    def advance(self, n_tokens: int) -> None:
        end = self.seq_pos + n_tokens
        if end > self.max_seq_len:
            raise ValueError(f"KVCache advance overflow: {end} > {self.max_seq_len}")
        self.seq_pos = end

    def reset(self) -> None:
        self.seq_pos = 0

    def kv_bytes_per_token(self, dtype: torch.dtype | None = None) -> int:
        """Exact analytic KV cache bytes per token across all layers."""
        dt = dtype if dtype is not None else self.dtype
        return 2 * self.n_layers * self.n_kv_heads * self.d_head * dt.itemsize

    @staticmethod
    def analytic_bytes_per_token(config: ModelConfig, dtype: torch.dtype) -> int:
        """Compute KV bytes/token directly from ModelConfig (12,288 B/tok for Arm 0 BF16)."""
        return 2 * config.n_layers * config.n_kv_heads * config.d_head * dtype.itemsize


class SwiGLU(nn.Module):
    """Bias-free SwiGLU MLP with strictly separate W_gate, W_up, W_down ([R06], [P22])."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)  # [d_model, d_ff]
        self.w_up = nn.Linear(d_model, d_ff, bias=False)  # [d_model, d_ff]
        self.w_down = nn.Linear(d_ff, d_model, bias=False)  # [d_ff, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model]
        h = F.silu(self.w_gate(x)) * self.w_up(x)  # [B, T, d_ff]
        return self.w_down(h)  # [B, T, d_model]


class GroupedQueryAttention(nn.Module):
    """Split-projection 4:1 GQA with per-head RMS QK-Norm and Partial RoPE ([P13], [B06])."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_q_heads = config.n_q_heads
        self.n_kv_heads = config.n_kv_heads
        self.d_head = config.d_head
        self.attn_backend = config.attn_backend

        kv_dim = config.n_kv_heads * config.d_head
        # Separate nn.Linear tensors (NEVER fuse W_Q/W_K/W_V — [P22] §3.1).
        self.w_q = nn.Linear(config.d_model, config.d_model, bias=False)  # [768, 768]
        self.w_k = nn.Linear(config.d_model, kv_dim, bias=False)  # [768, 192]
        self.w_v = nn.Linear(config.d_model, kv_dim, bias=False)  # [768, 192]
        self.w_o = nn.Linear(config.d_model, config.d_model, bias=False)  # [768, 768]

        # Per-head-dim QK-Norm (64 + 64 = 128 params/layer for Arm 0) [P13].
        self.q_norm = RMSNorm(config.d_head, eps=config.rms_eps)
        self.k_norm = RMSNorm(config.d_head, eps=config.rms_eps)
        self.rope = PartialRoPE(
            d_head=config.d_head,
            partial_rotary_factor=config.partial_rotary_factor,
            theta=config.rope_theta,
        )

    def _build_sdpa_mask(
        self,
        *,
        t_q: int,
        t_k: int,
        offset: int,
        doc_id: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor | None, bool]:
        return build_causal_sdpa_mask(
            t_q=t_q, t_k=t_k, offset=offset, doc_id=doc_id, device=device
        )

    def _flex_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        doc_id: torch.Tensor | None,
        *,
        block_mask: Any | None = None,
    ) -> torch.Tensor:
        from torch.nn.attention.flex_attention import flex_attention

        bsz, _hq, t_q, _d = q.shape
        t_k = k.shape[2]

        if block_mask is None:
            block_mask = build_causal_flex_block_mask(
                bsz=bsz, t_q=t_q, t_k=t_k, doc_id=doc_id, device=q.device
            )
        return flex_attention(
            q,
            k,
            v,
            block_mask=block_mask,
            enable_gqa=True,
            kernel_options=None,
        )

    def project_qkv(
        self,
        x: torch.Tensor,
        pos_id: torch.Tensor,
        *,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute split Q/K/V projections, per-head RMS QK-Norm, and Partial RoPE."""
        bsz, t_q, _d = x.shape

        q = self.w_q(x).view(bsz, t_q, self.n_q_heads, self.d_head).transpose(1, 2)  # [B,12,T,64]
        k = self.w_k(x).view(bsz, t_q, self.n_kv_heads, self.d_head).transpose(1, 2)  # [B,3,T,64]
        v = self.w_v(x).view(bsz, t_q, self.n_kv_heads, self.d_head).transpose(1, 2)  # [B,3,T,64]

        # Per-head RMS QK-Norm BEFORE Partial RoPE [P13].
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = self.rope(q, pos_id, cos_sin=cos_sin)
        k = self.rope(k, pos_id, cos_sin=cos_sin)
        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        *,
        pos_id: torch.Tensor,
        doc_id: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        causal_block_mask: Any | None = None,
        causal_sdpa_mask: tuple[torch.Tensor | None, bool] | None = None,
    ) -> torch.Tensor:
        bsz, t_q, _d = x.shape
        q, k, v = self.project_qkv(x, pos_id, cos_sin=cos_sin)

        offset = 0
        if kv_cache is not None:
            offset = kv_cache.seq_pos
            k, v = kv_cache.update(self.layer_idx, k, v)  # [B, 3, offset + T_q, 64]

        t_k = k.shape[2]
        if self.attn_backend == "flex" and kv_cache is None:
            out = self._flex_attention(
                q, k, v, doc_id, block_mask=causal_block_mask
            )  # [B, 12, T_q, 64]
        else:
            if causal_sdpa_mask is not None and kv_cache is None:
                attn_mask, is_causal = causal_sdpa_mask
            else:
                attn_mask, is_causal = self._build_sdpa_mask(
                    t_q=t_q, t_k=t_k, offset=offset, doc_id=doc_id, device=q.device
                )
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=True
            )  # [B, 12, T_q, 64]

        out = (
            out.transpose(1, 2).contiguous().view(bsz, t_q, self.n_q_heads * self.d_head)
        )  # [B, T, d]
        return self.w_o(out)  # [B, T, d]


class TransformerBlock(nn.Module):
    """Pre-Norm residual Transformer block (zero P8a/P8b hooks per ADR-016)."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.c_branch = float(config.c_branch)
        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_eps)
        self.attn = GroupedQueryAttention(config, layer_idx=layer_idx)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.rms_eps)
        self.mlp = SwiGLU(config.d_model, config.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        *,
        pos_id: torch.Tensor,
        doc_id: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        causal_block_mask: Any | None = None,
        causal_sdpa_mask: tuple[torch.Tensor | None, bool] | None = None,
    ) -> torch.Tensor:
        x = x + self.c_branch * self.attn(
            self.attn_norm(x),
            pos_id=pos_id,
            doc_id=doc_id,
            kv_cache=kv_cache,
            cos_sin=cos_sin,
            causal_block_mask=causal_block_mask,
            causal_sdpa_mask=causal_sdpa_mask,
        )  # [B, T, d_model]
        x = x + self.c_branch * self.mlp(self.mlp_norm(x))  # [B, T, d_model]
        return x
