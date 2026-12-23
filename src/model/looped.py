"""Pure-PyTorch Shared-Memory Looped Core (Loop-2+4x3+2, LPT w=128, P7a-b, M08).

Hard architectural invariants (ADR-005, ADR-011, ADR-016, ADR-017, [P09], [P38]):
  - ZERO non-residual loop-entry adapters (W_s s_t + W_e e banned per [P38]).
  - NEVER .detach() C^(1) during LPT training ([P09] Table 6).
  - NO P7c/P7d (Loopback) hooks in core (post-v1.0 backlog only).
  - On SM90+/SM120+, attn_backend="flex" MUST use compiled block-sparse FlexAttention
    with kernel_options={"BACKEND": "FLASH"} (BLOCK_SIZE=128 aligned 1:1 with w=128).
    Naive dense 2T SDPA is strictly for local CPU/sm_75 (T <= 512) unit tests.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.config import ModelConfig
from src.model.engram import EngramDecodeHistory, EngramLayer
from src.model.layers import (
    GroupedQueryAttention,
    RMSNorm,
    SwiGLU,
    TransformerBlock,
    _get_create_block_mask,
    _pack_block_mask,
    build_causal_flex_block_mask,
    build_causal_sdpa_mask,
)


def build_lpt_sdpa_mask(
    *,
    t_q: int,
    lpt_window: int,
    doc_id: torch.Tensor | None,
    device: torch.device,
    q_offset: int = 0,
    shared_len: int | None = None,
    local_positions: torch.Tensor | None = None,
    local_doc_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build exact inclusive boolean LPT mask [B or 1, 1, T_q, KV_len] for SDPA.

    Parallel mode (shared_len=None, local_positions=None):
      query i in [0, T-1] attends to:
        - shared bank j in [0, T-1] iff j <= i and doc_id[j] == doc_id[i]
        - local bank T + j iff max(0, i - (w - 1)) <= j <= i and doc_id[j] == doc_id[i]
    """
    if shared_len is None and local_positions is None:
        q_pos = torch.arange(q_offset, q_offset + t_q, device=device).unsqueeze(1)  # [T_q, 1]
        k_pos = torch.arange(t_q, device=device).unsqueeze(0)  # [1, T_q]
        shared_mask = k_pos <= q_pos  # [T_q, T_q]
        local_mask = (k_pos <= q_pos) & ((q_pos - k_pos) < lpt_window)  # [T_q, T_q]

        if doc_id is not None:
            q_doc = doc_id[:, q_offset : q_offset + t_q] if doc_id.shape[1] != t_q else doc_id
            same_doc = q_doc.unsqueeze(2) == doc_id.unsqueeze(1)  # [B, T_q, T_q]
            shared_b = same_doc & shared_mask.unsqueeze(0)  # [B, T_q, T_q]
            local_b = same_doc & local_mask.unsqueeze(0)  # [B, T_q, T_q]
            return torch.cat([shared_b, local_b], dim=-1).unsqueeze(1)  # [B, 1, T_q, 2*T_q]

        return torch.cat([shared_mask, local_mask], dim=-1).unsqueeze(0).unsqueeze(0)  # [1,1,T,2T]

    if shared_len is None or local_positions is None:
        raise ValueError("shared_len and local_positions must both be provided in cached mode")

    q_pos = torch.arange(q_offset, q_offset + t_q, device=device).unsqueeze(1)  # [T_q, 1]
    shared_pos = torch.arange(shared_len, device=device).unsqueeze(0)  # [1, S]
    shared_mask = shared_pos <= q_pos  # [T_q, S]

    loc_pos = local_positions.to(device=device).unsqueeze(0)  # [1, L]
    local_mask = (loc_pos >= 0) & (loc_pos <= q_pos) & ((q_pos - loc_pos) < lpt_window)  # [T_q, L]

    if doc_id is not None:
        q_doc = doc_id[:, q_offset : q_offset + t_q] if doc_id.shape[1] == shared_len else doc_id
        if doc_id.shape[1] == shared_len:
            shared_doc = doc_id  # [B, S]
        else:
            raise ValueError(
                f"In cached LPT mask mode, doc_id width ({doc_id.shape[1]}) "
                f"must match shared_len ({shared_len})"
            )
        same_shared = q_doc.unsqueeze(2) == shared_doc.unsqueeze(1)  # [B, T_q, S]
        shared_b = same_shared & shared_mask.unsqueeze(0)  # [B, T_q, S]

        if local_doc_ids is not None:
            same_local = q_doc.unsqueeze(2) == local_doc_ids.to(device).unsqueeze(1)  # [B, T_q, L]
        else:
            clamped_loc = local_positions.to(device=device).clamp(min=0, max=shared_len - 1)
            loc_doc = shared_doc[:, clamped_loc]  # [B, L]
            same_local = q_doc.unsqueeze(2) == loc_doc.unsqueeze(1)  # [B, T_q, L]
        local_b = same_local & local_mask.unsqueeze(0)  # [B, T_q, L]
        return torch.cat([shared_b, local_b], dim=-1).unsqueeze(1)  # [B, 1, T_q, S+L]

    return torch.cat([shared_mask, local_mask], dim=-1).unsqueeze(0).unsqueeze(0)  # [1,1,T_q,S+L]


def _build_lpt_flex_block_mask(
    *,
    bsz: int,
    t_q: int,
    lpt_window: int,
    doc_id: torch.Tensor | None,
    device: torch.device,
    block_size: int = 128,
) -> Any:
    """Build 1:1 BLOCK_SIZE=128 FlexAttention BlockMask for [C^(1), C^(t)] in O(blocks)."""
    from torch.nn.attention.flex_attention import BlockMask

    if doc_id is not None:

        def mask_mod(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ) -> torch.Tensor:
            in_shared = kv_idx < t_q
            k_pos = torch.where(in_shared, kv_idx, kv_idx - t_q)
            shared_ok = in_shared & (k_pos <= q_idx)
            local_ok = (~in_shared) & (k_pos <= q_idx) & ((q_idx - k_pos) < lpt_window)
            same_doc = doc_id[b, q_idx] == doc_id[b, k_pos]
            return (shared_ok | local_ok) & same_doc

        bm_b: int | None = bsz
    else:

        def mask_mod(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ) -> torch.Tensor:
            in_shared = kv_idx < t_q
            k_pos = torch.where(in_shared, kv_idx, kv_idx - t_q)
            shared_ok = in_shared & (k_pos <= q_idx)
            local_ok = (~in_shared) & (k_pos <= q_idx) & ((q_idx - k_pos) < lpt_window)
            return shared_ok | local_ok

        bm_b = None

    if t_q % block_size != 0 or lpt_window > block_size:
        cbm = _get_create_block_mask(device)
        return cbm(
            mask_mod,
            B=bm_b,
            H=None,
            Q_LEN=t_q,
            KV_LEN=2 * t_q,
            BLOCK_SIZE=block_size,
            device=device,
        )

    n_blk = t_q // block_size
    blk_idx = torch.arange(n_blk, device=device)
    q_blk = blk_idx.view(1, 1, n_blk, 1)  # [1, 1, N, 1]
    k_blk = blk_idx.view(1, 1, 1, n_blk)  # [1, 1, 1, N]
    blk_span = math.ceil((lpt_window - 1) / block_size)

    if doc_id is not None:
        doc_blocks = doc_id.view(bsz, n_blk, block_size)
        doc_min = doc_blocks[:, :, 0]
        doc_max = doc_blocks[:, :, -1]
        q_min = doc_min.view(bsz, 1, n_blk, 1)
        q_max = doc_max.view(bsz, 1, n_blk, 1)
        k_min = doc_min.view(bsz, 1, 1, n_blk)
        k_max = doc_max.view(bsz, 1, 1, n_blk)

        shared_full = (k_blk < q_blk) & (q_max == k_min)
        shared_partial = (k_blk <= q_blk) & (q_min <= k_max) & (~shared_full)
        local_partial = (k_blk <= q_blk) & ((q_blk - k_blk) <= blk_span) & (q_min <= k_max)
        local_full = torch.zeros_like(local_partial)
    else:
        shared_full = (k_blk < q_blk).expand(1, 1, n_blk, n_blk)
        shared_partial = (k_blk == q_blk).expand(1, 1, n_blk, n_blk)
        local_partial = ((k_blk <= q_blk) & ((q_blk - k_blk) <= blk_span)).expand(
            1, 1, n_blk, n_blk
        )
        local_full = torch.zeros_like(local_partial)

    full_mask = torch.cat([shared_full, local_full], dim=-1)  # [B, 1, N, 2N]
    partial_mask = torch.cat([shared_partial, local_partial], dim=-1)  # [B, 1, N, 2N]
    kv_num, kv_idx = _pack_block_mask(partial_mask)
    full_num, full_idx = _pack_block_mask(full_mask)
    return BlockMask.from_kv_blocks(
        kv_num,
        kv_idx,
        full_num,
        full_idx,
        BLOCK_SIZE=block_size,
        mask_mod=mask_mod,
        seq_lengths=(t_q, 2 * t_q),
    )


build_lpt_flex_block_mask = _build_lpt_flex_block_mask


class LPTKVCache:
    """Hybrid growing + sliding ring-buffer KV cache for Loop-LPT inference (ADR-005 / ADR-017).

    For Arm 2 (Loop-2+4x3+2, w=128, BF16):
      - Growing full-causal KV buffers ONLY for Prelude (2) + Core t=1 C^(1) (4) + Coda (2) = 8
        layers -> exact slope = 6,144 B/tok (50.0% of Dense 12,288 B/tok).
      - Fixed-size sliding ring buffers (capacity = w = 128) for Core t in {2, 3} ->
        2 * 4 = 8 ring buffers = 786,432 B (0.75 MiB total BF16).
      - Total @ L=4096 = 25,952,256 B (24.75 MiB = 6,336 B/tok avg).
    """

    def __init__(
        self,
        *,
        n_prelude: int,
        n_shared_core: int,
        n_loops: int,
        n_coda: int,
        lpt_window: int,
        batch_size: int,
        n_kv_heads: int,
        max_seq_len: int,
        d_head: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        self.n_prelude = n_prelude
        self.n_shared_core = n_shared_core
        self.n_loops = n_loops
        self.n_coda = n_coda
        self.lpt_window = lpt_window
        self.batch_size = batch_size
        self.n_kv_heads = n_kv_heads
        self.max_seq_len = max_seq_len
        self.d_head = d_head
        self.dtype = dtype
        self.device = torch.device(device)
        self.seq_pos = 0

        full_shape = (batch_size, n_kv_heads, max_seq_len, d_head)
        ring_shape = (batch_size, n_kv_heads, lpt_window, d_head)

        self.prelude_k: list[torch.Tensor] = [
            torch.empty(full_shape, dtype=dtype, device=device) for _ in range(n_prelude)
        ]
        self.prelude_v: list[torch.Tensor] = [
            torch.empty(full_shape, dtype=dtype, device=device) for _ in range(n_prelude)
        ]
        self.c1_k: list[torch.Tensor] = [
            torch.empty(full_shape, dtype=dtype, device=device) for _ in range(n_shared_core)
        ]
        self.c1_v: list[torch.Tensor] = [
            torch.empty(full_shape, dtype=dtype, device=device) for _ in range(n_shared_core)
        ]
        self.coda_k: list[torch.Tensor] = [
            torch.empty(full_shape, dtype=dtype, device=device) for _ in range(n_coda)
        ]
        self.coda_v: list[torch.Tensor] = [
            torch.empty(full_shape, dtype=dtype, device=device) for _ in range(n_coda)
        ]

        # Fixed-size sliding ring buffers for recursions t in {2..n_loops}.
        n_ring_loops = max(0, n_loops - 1)
        self.ring_k: list[list[torch.Tensor]] = [
            [torch.empty(ring_shape, dtype=dtype, device=device) for _ in range(n_shared_core)]
            for _ in range(n_ring_loops)
        ]
        self.ring_v: list[list[torch.Tensor]] = [
            [torch.empty(ring_shape, dtype=dtype, device=device) for _ in range(n_shared_core)]
            for _ in range(n_ring_loops)
        ]

    @property
    def n_growing_layers(self) -> int:
        return self.n_prelude + self.n_shared_core + self.n_coda

    @property
    def n_ring_buffers(self) -> int:
        return max(0, self.n_loops - 1) * self.n_shared_core

    def _update_full(
        self,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_new = k.shape[2]
        end = self.seq_pos + t_new
        if end > self.max_seq_len:
            raise ValueError(
                f"LPTKVCache overflow: seq_pos={self.seq_pos} + T={t_new} > max={self.max_seq_len}"
            )
        k_buf[:, :, self.seq_pos : end, :] = k
        v_buf[:, :, self.seq_pos : end, :] = v
        return k_buf[:, :, :end, :], v_buf[:, :, :end, :]

    def update_prelude(
        self, idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._update_full(self.prelude_k[idx], self.prelude_v[idx], k, v)

    def update_c1(
        self, core_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._update_full(self.c1_k[core_idx], self.c1_v[core_idx], k, v)

    def get_c1(self, core_idx: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.c1_k[core_idx][:, :, :end, :], self.c1_v[core_idx][:, :, :end, :]

    def update_coda(
        self, idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._update_full(self.coda_k[idx], self.coda_v[idx], k, v)

    def update_ring(
        self, loop_t: int, core_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Write new K/V [B, n_kv, T_new, D] to sliding ring buffer (evicting oldest > w).

        Returns (k_local, v_local, local_positions_or_None).
        In single-token decode (T_new == 1), local_positions is None and the returned view
        contains exactly the last min(seq_pos + 1, w) tokens with zero extra allocation.
        """
        if loop_t < 2 or loop_t > self.n_loops:
            raise ValueError(f"Ring buffer loop_t must be in [2, {self.n_loops}], got {loop_t}")
        r_idx = loop_t - 2
        rk = self.ring_k[r_idx][core_idx]
        rv = self.ring_v[r_idx][core_idx]
        t_new = k.shape[2]
        offset = self.seq_pos
        w = self.lpt_window

        if t_new == 1:
            slot = offset % w
            rk[:, :, slot : slot + 1, :] = k
            rv[:, :, slot : slot + 1, :] = v
            n_valid = min(offset + 1, w)
            # Zero-copy view of valid ring slots; when offset >= w, slot (offset - w) % w
            # has just been overwritten by token `offset`, cleanly evicting it.
            return rk[:, :, :n_valid, :], rv[:, :, :n_valid, :], None

        # Multi-token prefill / chunk path: preserve previous min(offset, w - 1) tokens in order.
        n_prev = min(offset, w - 1)
        if n_prev > 0:
            prev_global = torch.arange(offset - n_prev, offset, device=rk.device)  # [n_prev]
            prev_slots = prev_global % w
            prev_k = rk.index_select(dim=2, index=prev_slots)
            prev_v = rv.index_select(dim=2, index=prev_slots)
            k_span = torch.cat([prev_k, k], dim=2)  # [B, n_kv, n_prev + T_new, D]
            v_span = torch.cat([prev_v, v], dim=2)
            local_pos = torch.arange(offset - n_prev, offset + t_new, device=rk.device)
        else:
            k_span = k
            v_span = v
            local_pos = torch.arange(offset, offset + t_new, device=rk.device)

        # Write the tail min(t_new, w) tokens into their modulo ring slots.
        n_keep = min(t_new, w)
        start_tok = t_new - n_keep
        tail_global = torch.arange(offset + start_tok, offset + t_new, device=rk.device)
        tail_slots = tail_global % w
        rk.index_copy_(dim=2, index=tail_slots, source=k[:, :, start_tok:, :])
        rv.index_copy_(dim=2, index=tail_slots, source=v[:, :, start_tok:, :])

        return k_span, v_span, local_pos

    def advance(self, n_tokens: int) -> None:
        end = self.seq_pos + n_tokens
        if end > self.max_seq_len:
            raise ValueError(f"LPTKVCache advance overflow: {end} > {self.max_seq_len}")
        self.seq_pos = end

    def reset(self) -> None:
        self.seq_pos = 0

    def kv_bytes_per_token_slope(self, dtype: torch.dtype | None = None) -> int:
        """Exact analytic growing KV bytes/token slope (6,144 B/tok BF16 for Arm 2)."""
        dt = dtype if dtype is not None else self.dtype
        return 2 * self.n_growing_layers * self.n_kv_heads * self.d_head * dt.itemsize

    def ring_buffer_bytes(self, dtype: torch.dtype | None = None) -> int:
        """Fixed byte footprint of all sliding ring buffers (786,432 B = 0.75 MiB BF16 Arm 2)."""
        dt = dtype if dtype is not None else self.dtype
        return (
            2 * self.n_ring_buffers * self.n_kv_heads * self.lpt_window * self.d_head * dt.itemsize
        )

    def total_kv_bytes(self, seq_len: int, dtype: torch.dtype | None = None) -> int:
        """Total analytic KV bytes at seq_len (25,952,256 B = 24.75 MiB @ 4096 BF16 Arm 2)."""
        return seq_len * self.kv_bytes_per_token_slope(dtype) + self.ring_buffer_bytes(dtype)

    @staticmethod
    def analytic_kv_bytes_per_token_slope(config: ModelConfig, dtype: torch.dtype) -> int:
        """Compute LPT KV slope directly from ModelConfig (6,144 B/tok BF16 for Arm 2)."""
        n_growing = config.n_prelude + config.n_shared_core + config.n_coda
        return 2 * n_growing * config.n_kv_heads * config.d_head * dtype.itemsize

    @staticmethod
    def analytic_total_kv_bytes(config: ModelConfig, seq_len: int, dtype: torch.dtype) -> int:
        """Compute total LPT KV bytes @ seq_len directly from ModelConfig."""
        slope = LPTKVCache.analytic_kv_bytes_per_token_slope(config, dtype)
        n_rings = max(0, config.n_loops - 1) * config.n_shared_core
        ring_bytes = (
            2 * n_rings * config.n_kv_heads * config.lpt_window * config.d_head * dtype.itemsize
        )
        return seq_len * slope + ring_bytes


class LoopedCoreBlock(nn.Module):
    """Shared middle core block supporting t=1 C^(1) write and t>=2 LPT attention.

    Reuses exact split-projection RMSNorm, GroupedQueryAttention, and SwiGLU primitives
    from src/model/layers.py with zero duplicated math or fused weights.
    """

    def __init__(self, config: ModelConfig, core_idx: int) -> None:
        super().__init__()
        self.core_idx = core_idx
        self.c_branch = float(config.core_c_branch)
        self.lpt_window = config.lpt_window
        self.attn_backend = config.attn_backend

        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_eps)
        self.attn = GroupedQueryAttention(config, layer_idx=config.n_prelude + core_idx)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.rms_eps)
        self.mlp = SwiGLU(config.d_model, config.d_ff)

    def _run_attn_out(self, out: torch.Tensor, bsz: int, t_q: int) -> torch.Tensor:
        out_flat = (
            out.transpose(1, 2)
            .contiguous()
            .view(bsz, t_q, self.attn.n_q_heads * self.attn.d_head)
        )  # [B, T, d_model]
        return self.attn.w_o(out_flat)  # [B, T, d_model]

    def forward_t1(
        self,
        x: torch.Tensor,
        *,
        pos_id: torch.Tensor,
        doc_id: torch.Tensor | None = None,
        kv_cache: LPTKVCache | None = None,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        causal_block_mask: Any | None = None,
        causal_sdpa_mask: tuple[torch.Tensor | None, bool] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Recursion t=1: causal attention writing C^(1)=(K^(1), V^(1)) IN THE AUTOGRAD GRAPH."""
        bsz, t_q, _d = x.shape
        q, k, v = self.attn.project_qkv(self.attn_norm(x), pos_id, cos_sin=cos_sin)
        # Retain C^(1) strictly in autograd graph — NEVER .detach() ([P09] Table 6)!
        c1: tuple[torch.Tensor, torch.Tensor] = (k, v)

        offset = 0
        if kv_cache is not None:
            offset = kv_cache.seq_pos
            k_attn, v_attn = kv_cache.update_c1(self.core_idx, k, v)
        else:
            k_attn, v_attn = k, v

        t_k = k_attn.shape[2]
        if self.attn_backend == "flex" and kv_cache is None:
            out = self.attn._flex_attention(
                q, k_attn, v_attn, doc_id, block_mask=causal_block_mask
            )  # [B, n_q, T, d_head]
        else:
            if causal_sdpa_mask is not None and kv_cache is None:
                attn_mask, is_causal = causal_sdpa_mask
            else:
                attn_mask, is_causal = self.attn._build_sdpa_mask(
                    t_q=t_q, t_k=t_k, offset=offset, doc_id=doc_id, device=q.device
                )
            out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=True
            )  # [B, n_q, T, d_head]

        x = x + self.c_branch * self._run_attn_out(out, bsz, t_q)  # [B, T, d_model]
        x = x + self.c_branch * self.mlp(self.mlp_norm(x))  # [B, T, d_model]
        return x, c1

    def forward_lpt(
        self,
        x: torch.Tensor,
        *,
        pos_id: torch.Tensor,
        c1: tuple[torch.Tensor, torch.Tensor] | None,
        loop_t: int,
        doc_id: torch.Tensor | None = None,
        kv_cache: LPTKVCache | None = None,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        lpt_block_mask: Any | None = None,
        lpt_sdpa_mask: torch.Tensor | None = None,
        capture_c1_grads: list[tuple[int, int, torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """Recursions t >= 2: single-softmax LPT attention over C^(1)_<=i U C^(t)_window."""
        bsz, t_q, _d = x.shape
        q, k_t, v_t = self.attn.project_qkv(self.attn_norm(x), pos_id, cos_sin=cos_sin)

        if kv_cache is not None:
            offset = kv_cache.seq_pos
            shared_len = offset + t_q
            k_1, v_1 = kv_cache.get_c1(self.core_idx, shared_len)
            k_loc, v_loc, local_pos = kv_cache.update_ring(loop_t, self.core_idx, k_t, v_t)
            k_cat = torch.cat([k_1, k_loc], dim=2)  # [B, n_kv, S + L, d_head]
            v_cat = torch.cat([v_1, v_loc], dim=2)  # [B, n_kv, S + L, d_head]

            if local_pos is None and doc_id is None:
                # Single-token decode without doc boundaries: ring holds exact <= w latest tokens.
                attn_mask: torch.Tensor | None = None
            else:
                if local_pos is None:
                    n_valid = k_loc.shape[2]
                    slot_idx = torch.arange(n_valid, device=q.device)
                    # Map each ring slot back to its most recent global position <= offset.
                    age = (offset - slot_idx) % self.lpt_window
                    local_pos = offset - age
                attn_mask = build_lpt_sdpa_mask(
                    t_q=t_q,
                    lpt_window=self.lpt_window,
                    doc_id=doc_id,
                    device=q.device,
                    q_offset=offset,
                    shared_len=shared_len,
                    local_positions=local_pos,
                )
            out = F.scaled_dot_product_attention(
                q, k_cat, v_cat, attn_mask=attn_mask, is_causal=False, enable_gqa=True
            )  # [B, n_q, T_q, d_head]
        else:
            if c1 is None:
                raise ValueError("c1 must be provided when kv_cache is None")
            k_cat = torch.cat([c1[0], k_t], dim=2)  # [B, n_kv, 2T, d_head]
            v_cat = torch.cat([c1[1], v_t], dim=2)  # [B, n_kv, 2T, d_head]

            if capture_c1_grads is not None and k_cat.requires_grad:
                k_cat.retain_grad()
                v_cat.retain_grad()
                capture_c1_grads.append((loop_t, self.core_idx, k_cat, v_cat))

            if self.attn_backend == "flex":
                from torch.nn.attention.flex_attention import flex_attention

                out = flex_attention(
                    q,
                    k_cat,
                    v_cat,
                    block_mask=lpt_block_mask,
                    enable_gqa=True,
                    kernel_options=None,
                )  # [B, n_q, T, d_head]
            else:
                if (
                    q.is_cuda
                    and torch.cuda.get_device_capability(q.device)[0] >= 9
                    and t_q > 512
                ):
                    raise RuntimeError(
                        "Naive dense 2T SDPA is forbidden on Hopper/Blackwell (SM90+/SM120+) "
                        "for T > 512 (ADR-005). Use attn_backend='flex' with BACKEND='FLASH'."
                    )
                out = F.scaled_dot_product_attention(
                    q, k_cat, v_cat, attn_mask=lpt_sdpa_mask, is_causal=False, enable_gqa=True
                )  # [B, n_q, T, d_head]

        x = x + self.c_branch * self._run_attn_out(out, bsz, t_q)  # [B, T, d_model]
        x = x + self.c_branch * self.mlp(self.mlp_norm(x))  # [B, T, d_model]
        return x


class LoopedTransformerLM(nn.Module):
    """Weight-tied Loop-2+4x3+2 LPT Language Model (Arm 2 / P7a-b, 62.14M unique params).

    Zero non-residual loop-entry adapters ([P38] guard).
    Zero P7c/P7d (Loopback) hooks (ADR-016).
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if not config.is_looped:
            raise ValueError("LoopedTransformerLM requires config.is_looped=True")
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.d_model)  # [V, d_model]
        self.prelude_blocks = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.n_prelude)]
        )
        self.engram: EngramLayer | None = EngramLayer(config) if config.use_engram else None
        self.core_blocks = nn.ModuleList(
            [LoopedCoreBlock(config, core_idx=i) for i in range(config.n_shared_core)]
        )
        self.n_rec: RMSNorm | None = (
            RMSNorm(config.d_model, eps=config.rms_eps)
            if config.loop_transition == "n_rec"
            else None
        )
        coda_offset = config.n_prelude + config.n_shared_core
        self.coda_blocks = nn.ModuleList(
            [
                TransformerBlock(config, layer_idx=coda_offset + i)
                for i in range(config.n_coda)
            ]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_eps)
        self._init_weights()

    def _init_weights(self) -> None:
        std = self.config.init_std
        # P7a (loop_mup): init_depth = L_unique (8 for Arm 2, NO double-damping).
        # P7b (n_rec):    init_depth = L_eff (16 for Arm 2).
        resid_std = std / math.sqrt(2.0 * self.config.init_depth)
        nn.init.normal_(self.wte.weight, mean=0.0, std=std)

        all_blocks: list[nn.Module] = [
            *self.prelude_blocks,
            *self.core_blocks,
            *self.coda_blocks,
        ]
        for block in all_blocks:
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

        if self.n_rec is not None:
            nn.init.ones_(self.n_rec.weight)
        nn.init.ones_(self.final_norm.weight)

    @torch.no_grad()
    def fold_loop_mup_weights(self) -> None:
        """Fold core_c_branch (1/3) into w_o & w_down of core_blocks (0 extra inference FLOPs)."""
        if self.config.loop_transition != "loop_mup":
            raise ValueError(
                "fold_loop_mup_weights() is only valid for loop_transition='loop_mup', "
                f"got {self.config.loop_transition!r}"
            )
        if self.config.n_loops != 3:
            raise ValueError(
                f"fold_loop_mup_weights() requires n_loops == 3, got {self.config.n_loops}"
            )
        for block in self.core_blocks:
            scale = float(block.c_branch)
            block.attn.w_o.weight.mul_(scale)
            block.mlp.w_down.weight.mul_(scale)
            block.c_branch = 1.0

    def make_kv_cache(
        self,
        *,
        batch_size: int,
        max_seq_len: int,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> LPTKVCache:
        dt = dtype if dtype is not None else self.wte.weight.dtype
        dev = device if device is not None else self.wte.weight.device
        return LPTKVCache(
            n_prelude=self.config.n_prelude,
            n_shared_core=self.config.n_shared_core,
            n_loops=self.config.n_loops,
            n_coda=self.config.n_coda,
            lpt_window=self.config.lpt_window,
            batch_size=batch_size,
            n_kv_heads=self.config.n_kv_heads,
            max_seq_len=max_seq_len,
            d_head=self.config.d_head,
            dtype=dt,
            device=dev,
        )

    def _forward_block_cached(
        self,
        block: TransformerBlock,
        x: torch.Tensor,
        *,
        pos_id: torch.Tensor,
        doc_id: torch.Tensor | None,
        kv_cache: LPTKVCache,
        is_coda: bool,
        idx: int,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run a Prelude or Coda TransformerBlock against LPTKVCache buffers."""
        bsz, t_q, _d = x.shape
        q, k, v = block.attn.project_qkv(block.attn_norm(x), pos_id, cos_sin=cos_sin)
        offset = kv_cache.seq_pos
        if is_coda:
            k_full, v_full = kv_cache.update_coda(idx, k, v)
        else:
            k_full, v_full = kv_cache.update_prelude(idx, k, v)
        attn_mask, is_causal = block.attn._build_sdpa_mask(
            t_q=t_q, t_k=k_full.shape[2], offset=offset, doc_id=doc_id, device=q.device
        )
        out = F.scaled_dot_product_attention(
            q, k_full, v_full, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=True
        )
        out_flat = (
            out.transpose(1, 2)
            .contiguous()
            .view(bsz, t_q, block.attn.n_q_heads * block.attn.d_head)
        )
        x = x + block.c_branch * block.attn.w_o(out_flat)
        x = x + block.c_branch * block.mlp(block.mlp_norm(x))
        return x

    def make_engram_history(
        self,
        *,
        batch_size: int,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> EngramDecodeHistory:
        dt = dtype if dtype is not None else self.wte.weight.dtype
        dev = device if device is not None else self.wte.weight.device
        return EngramDecodeHistory.create(
            batch_size=batch_size,
            d_model=self.config.d_model,
            eos_token_id=self.config.engram_eos_token_id,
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
        kv_cache: LPTKVCache | None = None,
        engram_history: EngramDecodeHistory | None = None,
        unplug_engram: bool = False,
        engram_offload: object | None = None,
        precomputed_e_raw: torch.Tensor | None = None,
        precomputed_valid_masks: tuple[torch.Tensor, torch.Tensor] | None = None,
        engram_ready_event: torch.cuda.Event | None = None,
        return_engram_telemetry: bool = False,
        return_diagnostics: bool = False,
        capture_c1_grads: list[tuple[int, int, torch.Tensor, torch.Tensor]] | None = None,
        n_loops_override: int | None = None,
        capture_recursion_states: list[torch.Tensor] | None = None,
        causal_block_mask: Any | None = None,
        causal_sdpa_mask: tuple[torch.Tensor | None, bool] | None = None,
        lpt_block_mask: Any | None = None,
        logits_to_keep: int | torch.Tensor | None = None,
        return_logits: bool = True,
    ) -> (
        tuple[torch.Tensor | None, torch.Tensor | None]
        | tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any]]
    ):
        if logits_to_keep is not None and targets is not None:
            raise ValueError("logits_to_keep cannot be combined with targets")
        bsz, seq_len = input_ids.shape  # [B, T]
        effective_loops = (
            self.config.n_loops if n_loops_override is None else int(n_loops_override)
        )
        if effective_loops < 1:
            raise ValueError(f"n_loops_override must be >= 1, got {effective_loops}")
        if n_loops_override is not None and kv_cache is not None:
            raise ValueError("n_loops_override is not supported with kv_cache")
        if pos_id is None:
            offset = kv_cache.seq_pos if kv_cache is not None else 0
            pos_id = (
                torch.arange(offset, offset + seq_len, device=input_ids.device, dtype=torch.int64)
                .unsqueeze(0)
                .expand(bsz, seq_len)
            )  # [B, T]

        # Hoist PartialRoPE (cos, sin) once per forward pass.
        ref_blocks = self.prelude_blocks or self.core_blocks or self.coda_blocks
        cos_sin = ref_blocks[0].attn.rope.compute_cos_sin(pos_id) if ref_blocks else None

        # Hoist causal and LPT attention masks once per forward pass (outside layers).
        lpt_sdpa_mask = None
        if kv_cache is None:
            if self.config.attn_backend == "flex":
                if causal_block_mask is None:
                    causal_block_mask = build_causal_flex_block_mask(
                        bsz=bsz,
                        t_q=seq_len,
                        t_k=seq_len,
                        doc_id=doc_id,
                        device=input_ids.device,
                    )
                if effective_loops >= 2 and lpt_block_mask is None:
                    lpt_block_mask = _build_lpt_flex_block_mask(
                        bsz=bsz,
                        t_q=seq_len,
                        lpt_window=self.config.lpt_window,
                        doc_id=doc_id,
                        device=input_ids.device,
                    )
            else:
                if causal_sdpa_mask is None:
                    causal_sdpa_mask = build_causal_sdpa_mask(
                        t_q=seq_len,
                        t_k=seq_len,
                        offset=0,
                        doc_id=doc_id,
                        device=input_ids.device,
                    )
                if effective_loops >= 2:
                    lpt_sdpa_mask = build_lpt_sdpa_mask(
                        t_q=seq_len,
                        lpt_window=self.config.lpt_window,
                        doc_id=doc_id,
                        device=input_ids.device,
                    )

        x = self.wte(input_ids)  # [B, T, d_model]
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))

        # 1. Prelude (unique layers, full causal KV).
        for idx, block in enumerate(self.prelude_blocks):
            if kv_cache is not None:
                x = self._forward_block_cached(
                    block,
                    x,
                    pos_id=pos_id,
                    doc_id=doc_id,
                    kv_cache=kv_cache,
                    is_coda=False,
                    idx=idx,
                    cos_sin=cos_sin,
                )
            else:
                x = block(
                    x,
                    pos_id=pos_id,
                    doc_id=doc_id,
                    cos_sin=cos_sin,
                    causal_block_mask=causal_block_mask,
                    causal_sdpa_mask=causal_sdpa_mask,
                )

        # Layer-2 Engram injection immediately after Prelude (Arm 4 Hero, ADR-006).
        if self.engram is not None:
            x = self.engram(
                x,
                input_ids=input_ids,
                doc_id=doc_id,
                history=engram_history,
                unplug=unplug_engram,
                offload_table=engram_offload,
                precomputed_e_raw=precomputed_e_raw,
                precomputed_valid_masks=precomputed_valid_masks,
                engram_ready_event=engram_ready_event,
                return_telemetry=return_engram_telemetry,
            )

        # 2. Shared Middle Core (t=1 writes C^(1) in autograd graph; t>=2 attends LPT).
        recursion_rms: list[float] = []
        c1_bank: list[tuple[torch.Tensor, torch.Tensor] | None] = [
            None for _ in range(self.config.n_shared_core)
        ]

        for core_idx, block in enumerate(self.core_blocks):
            x, c1 = block.forward_t1(
                x,
                pos_id=pos_id,
                doc_id=doc_id,
                kv_cache=kv_cache,
                cos_sin=cos_sin,
                causal_block_mask=causal_block_mask,
                causal_sdpa_mask=causal_sdpa_mask,
            )
            c1_bank[core_idx] = c1
        if capture_recursion_states is not None:
            capture_recursion_states.append(x.detach().float())
        if return_diagnostics:
            recursion_rms.append(float(x.detach().float().pow(2).mean().sqrt().item()))

        for loop_t in range(2, effective_loops + 1):
            if self.n_rec is not None:
                x = self.n_rec(x)  # P7b: dedicated inter-loop RMSNorm
            for core_idx, block in enumerate(self.core_blocks):
                x = block.forward_lpt(
                    x,
                    pos_id=pos_id,
                    c1=c1_bank[core_idx],
                    loop_t=loop_t,
                    doc_id=doc_id,
                    kv_cache=kv_cache,
                    cos_sin=cos_sin,
                    lpt_block_mask=lpt_block_mask,
                    lpt_sdpa_mask=lpt_sdpa_mask,
                    capture_c1_grads=capture_c1_grads,
                )
            if capture_recursion_states is not None:
                capture_recursion_states.append(x.detach().float())
            if return_diagnostics:
                recursion_rms.append(float(x.detach().float().pow(2).mean().sqrt().item()))

        # 3. Coda (unique layers, full causal KV).
        for idx, block in enumerate(self.coda_blocks):
            if kv_cache is not None:
                x = self._forward_block_cached(
                    block,
                    x,
                    pos_id=pos_id,
                    doc_id=doc_id,
                    kv_cache=kv_cache,
                    is_coda=True,
                    idx=idx,
                    cos_sin=cos_sin,
                )
            else:
                x = block(
                    x,
                    pos_id=pos_id,
                    doc_id=doc_id,
                    cos_sin=cos_sin,
                    causal_block_mask=causal_block_mask,
                    causal_sdpa_mask=causal_sdpa_mask,
                )

        if kv_cache is not None:
            kv_cache.advance(seq_len)

        if logits_to_keep is not None:
            if isinstance(logits_to_keep, int):
                x = x[:, -logits_to_keep:, :]
            elif logits_to_keep.dtype == torch.bool:
                x = x[logits_to_keep]
            else:
                x = x[:, logits_to_keep, :]

        h = self.final_norm(x)  # [B, T_kept, d_model] or [N_sel, d_model]
        # Final-recursion FP32 CE logits only ([P09], [P11], [U05]).
        logits = F.linear(h, self.wte.weight).float()  # [B, T_kept, V] or [N_sel, V]

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
            )
            if not return_logits:
                if return_diagnostics:
                    return None, loss, {"recursion_rms": recursion_rms}
                return None, loss

        if return_diagnostics:
            return logits, loss, {"recursion_rms": recursion_rms}
        return logits, loss

    def param_count_breakdown(self) -> dict[str, int]:
        """Return exact unique parameter counts per architectural component."""
        all_blocks: list[nn.Module] = [
            *self.prelude_blocks,
            *self.core_blocks,
            *self.coda_blocks,
        ]
        wte = self.wte.weight.numel()
        attn_proj = sum(
            b.attn.w_q.weight.numel()
            + b.attn.w_k.weight.numel()
            + b.attn.w_v.weight.numel()
            + b.attn.w_o.weight.numel()
            for b in all_blocks
        )
        qk_norm = sum(
            b.attn.q_norm.weight.numel() + b.attn.k_norm.weight.numel() for b in all_blocks
        )
        mlp = sum(
            b.mlp.w_gate.weight.numel() + b.mlp.w_up.weight.numel() + b.mlp.w_down.weight.numel()
            for b in all_blocks
        )
        block_norms = sum(
            b.attn_norm.weight.numel() + b.mlp_norm.weight.numel() for b in all_blocks
        )
        n_rec_params = self.n_rec.weight.numel() if self.n_rec is not None else 0
        final_norm = self.final_norm.weight.numel()
        engram_table_params = self.engram.e_flat.weight.numel() if self.engram is not None else 0
        engram_proj_params = (
            sum(p.numel() for p in self.engram.parameters()) - engram_table_params
            if self.engram is not None
            else 0
        )
        total_unique = sum(p.numel() for p in self.parameters())
        gpu_backbone = total_unique - engram_table_params - engram_proj_params
        gpu_total = gpu_backbone + engram_proj_params
        n_unique = self.config.n_unique_layers
        per_layer = (attn_proj + qk_norm + mlp + block_norms) // n_unique
        return {
            "wte": wte,
            "attn_proj": attn_proj,
            "qk_norm": qk_norm,
            "mlp": mlp,
            "block_norms": block_norms,
            "n_rec": n_rec_params,
            "final_norm": final_norm,
            "per_layer": per_layer,
            "n_unique_layers": n_unique,
            "non_emb": gpu_backbone - wte,
            "gpu_backbone": gpu_backbone,
            "gpu_engram_proj": engram_proj_params,
            "gpu_total": gpu_total,
            "engram_table_params": engram_table_params,
            "total_unique": total_unique,
        }
