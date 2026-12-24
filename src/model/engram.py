"""Pure-PyTorch Layer-2 Contiguous Engram Module (134.26M table, M10).

Implements [P02] Eqs. 1-5 with ADR-006 / ADR-018 invariants:
  - Whitespace-preserving canonicalization LUT loaded from src/data/engram_canon.py.
  - 16 prime tables (8 bigram + 8 trigram) packed into ONE contiguous nn.Embedding:
      4,195,708 x 32 = 134,262,656 params (cloud GPU HBM train / pinned Host-RAM 4 GB infer).
  - Strict <|eos|> and doc_id boundary isolation on both n-gram hashing and Conv1D.
  - Context-gated residual injection with alpha_t=0 unplug ablation hook (ADR-018).
  - 4-shifted-slice masked depthwise causal Conv1D (w=4, d=3, left_pad=9), zero-init,
    torch.compile-friendly with zero Python loops over tokens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.config import (
    ENGRAM_PRIMES_N2,
    ENGRAM_PRIMES_N3,
    TOY_ENGRAM_PRIMES_N2,
    TOY_ENGRAM_PRIMES_N3,
)
from src.model.layers import RMSNorm

if TYPE_CHECKING:
    from src.model.config import ModelConfig

__all__ = [
    "ENGRAM_PRIMES_N2",
    "ENGRAM_PRIMES_N3",
    "TOY_ENGRAM_PRIMES_N2",
    "TOY_ENGRAM_PRIMES_N3",
    "EngramDecodeHistory",
    "EngramLayer",
    "load_canon_lut",
]

# Distinct odd 64-bit multipliers per head k=0..7 (deterministic across CPU & CUDA).
_MULT2_A: tuple[int, ...] = (
    0x9E3779B97F4A7C15 & 0x7FFFFFFFFFFFFFFF,
    0xBF58476D1CE4E5B9 & 0x7FFFFFFFFFFFFFFF,
    0x94D049BB133111EB & 0x7FFFFFFFFFFFFFFF,
    0xD6E8FEB86659FD93 & 0x7FFFFFFFFFFFFFFF,
    0xA0761D6478BD642F & 0x7FFFFFFFFFFFFFFF,
    0xE7037ED1A0B428DB & 0x7FFFFFFFFFFFFFFF,
    0x8EBC6AF09C88C6E3 & 0x7FFFFFFFFFFFFFFF,
    0x589965CC75374CC3 & 0x7FFFFFFFFFFFFFFF,
)
_MULT2_B: tuple[int, ...] = (
    0x2545F4914F6CDD1D & 0x7FFFFFFFFFFFFFFF,
    0x632BE59BD9B4E019 & 0x7FFFFFFFFFFFFFFF,
    0x369DEA0F31A53F85 & 0x7FFFFFFFFFFFFFFF,
    0xDB4F0B9175AE2165 & 0x7FFFFFFFFFFFFFFF,
    0xBBE0563303A4615F & 0x7FFFFFFFFFFFFFFF,
    0x2B7E151628AED2A7 & 0x7FFFFFFFFFFFFFFF,
    0x4F1BBCDCBFA54001 & 0x7FFFFFFFFFFFFFFF,
    0x1B873593E6546B65 & 0x7FFFFFFFFFFFFFFF,
)
_MULT3_A: tuple[int, ...] = (
    0xC2B2AE3D27D4EB4F & 0x7FFFFFFFFFFFFFFF,
    0x165667B19E3779F9 & 0x7FFFFFFFFFFFFFFF,
    0x85EBCA77C2B2AE63 & 0x7FFFFFFFFFFFFFFF,
    0x27D4EB2F165667C5 & 0x7FFFFFFFFFFFFFFF,
    0x9FB21C651E98DF25 & 0x7FFFFFFFFFFFFFFF,
    0x517CC1B727220A95 & 0x7FFFFFFFFFFFFFFF,
    0x76E15D3EF45B2A19 & 0x7FFFFFFFFFFFFFFF,
    0x3C6EF372FE94F82B & 0x7FFFFFFFFFFFFFFF,
)
_MULT3_B: tuple[int, ...] = (
    0xA54FF53A5F1D36F1 & 0x7FFFFFFFFFFFFFFF,
    0x510E527FADE682D1 & 0x7FFFFFFFFFFFFFFF,
    0x9B05688C2B3E6C1F & 0x7FFFFFFFFFFFFFFF,
    0x1F83D9ABFB41BD6B & 0x7FFFFFFFFFFFFFFF,
    0x5BE0CD19137E2179 & 0x7FFFFFFFFFFFFFFF,
    0x6A09E667F3BCC909 & 0x7FFFFFFFFFFFFFFF,
    0xBB67AE8584CAA73B & 0x7FFFFFFFFFFFFFFF,
    0x3C6EF372FE94F829 & 0x7FFFFFFFFFFFFFFF,
)
_MULT3_C: tuple[int, ...] = (
    0x7F4A7C159E3779B9 & 0x7FFFFFFFFFFFFFFF,
    0x1CE4E5B9BF58476D & 0x7FFFFFFFFFFFFFFF,
    0x133111EB94D049BB & 0x7FFFFFFFFFFFFFFF,
    0x6659FD93D6E8FEB9 & 0x7FFFFFFFFFFFFFFF,
    0x78BD642FA0761D65 & 0x7FFFFFFFFFFFFFFF,
    0xA0B428DBE7037ED1 & 0x7FFFFFFFFFFFFFFF,
    0x9C88C6E38EBC6AF1 & 0x7FFFFFFFFFFFFFFF,
    0x75374CC3589965CD & 0x7FFFFFFFFFFFFFFF,
)

_POS_INT64_MASK = 0x7FFFFFFFFFFFFFFF
_DEFAULT_TOKENIZER_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "tokenizer" / (
    "tokenizer.json"
)


def load_canon_lut(
    vocab_size: int = 16_384,
    tokenizer_path: str | Path | None = None,
) -> torch.Tensor:
    """Load whitespace-preserving canon_id[0..V-1] as int64 tensor."""
    if tokenizer_path is not None:
        tok_path = Path(tokenizer_path)
        if not tok_path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")
    else:
        tok_path = _DEFAULT_TOKENIZER_PATH
    if vocab_size == 16_384 and tok_path.exists():
        from src.data.engram_canon import build_engram_canon_table
        from src.data.tokenizer import load_tokenizer

        canon_np, _diag = build_engram_canon_table(load_tokenizer(tok_path))
        return torch.from_numpy(canon_np.astype("int64"))
    return torch.arange(vocab_size, dtype=torch.int64)


@dataclass
class EngramDecodeHistory:
    """Lightweight incremental decode state for bit-exact Engram parity (~15 KB)."""

    prev_tokens: torch.Tensor  # [B, 2] int64 (last 2 raw token IDs)
    prev_doc_ids: torch.Tensor  # [B, 9] int64 (last 9 doc_ids for Conv1D left_pad=9)
    prev_u_norm: torch.Tensor  # [B, 9, d_model] (last 9 RMSNorm(u_t) vectors)
    seq_pos: int = 0

    @classmethod
    def create(
        cls,
        *,
        batch_size: int,
        d_model: int,
        eos_token_id: int = 2,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> EngramDecodeHistory:
        dev = torch.device(device)
        return cls(
            prev_tokens=torch.full((batch_size, 2), eos_token_id, dtype=torch.int64, device=dev),
            prev_doc_ids=torch.full((batch_size, 9), -1, dtype=torch.int64, device=dev),
            prev_u_norm=torch.zeros((batch_size, 9, d_model), dtype=dtype, device=dev),
            seq_pos=0,
        )

    def reset(self, eos_token_id: int = 2) -> None:
        self.prev_tokens.fill_(eos_token_id)
        self.prev_doc_ids.fill_(-1)
        self.prev_u_norm.zero_()
        self.seq_pos = 0

    def bytes_footprint(self) -> int:
        return (
            self.prev_tokens.numel() * self.prev_tokens.element_size()
            + self.prev_doc_ids.numel() * self.prev_doc_ids.element_size()
            + self.prev_u_norm.numel() * self.prev_u_norm.element_size()
        )


class EngramLayer(nn.Module):
    """Layer-2 contiguous n-gram Engram memory with doc-safe gating and causal Conv1D."""

    def __init__(self, config: ModelConfig, tokenizer_path: str | Path | None = None) -> None:
        super().__init__()
        self.d_model = config.d_model
        self.d_emb = config.engram_d_emb
        self.eos_token_id = config.engram_eos_token_id
        self.n_heads = len(config.engram_primes_n2)
        if len(config.engram_primes_n3) != self.n_heads or self.n_heads != 8:
            raise ValueError(
                f"Expected 8 bigram and 8 trigram primes, got "
                f"{len(config.engram_primes_n2)} and {len(config.engram_primes_n3)}"
            )

        primes_n2 = list(config.engram_primes_n2)
        primes_n3 = list(config.engram_primes_n3)
        all_primes = primes_n2 + primes_n3
        offsets: list[int] = []
        running = 0
        for p in all_primes:
            offsets.append(running)
            running += p
        self.total_rows = running
        self.e_dim_total = 2 * self.n_heads * self.d_emb  # 512 for 16 x 32

        # Static non-persistent lookup buffers.
        canon_lut = load_canon_lut(config.vocab_size, tokenizer_path=tokenizer_path)
        self.register_buffer("canon_lut", canon_lut, persistent=False)
        self.register_buffer("primes_n2", torch.tensor(primes_n2, dtype=torch.int64), False)
        self.register_buffer("primes_n3", torch.tensor(primes_n3, dtype=torch.int64), False)
        self.register_buffer("offsets_n2", torch.tensor(offsets[:8], dtype=torch.int64), False)
        self.register_buffer("offsets_n3", torch.tensor(offsets[8:], dtype=torch.int64), False)
        self.register_buffer("mult2_a", torch.tensor(_MULT2_A, dtype=torch.int64), False)
        self.register_buffer("mult2_b", torch.tensor(_MULT2_B, dtype=torch.int64), False)
        self.register_buffer("mult3_a", torch.tensor(_MULT3_A, dtype=torch.int64), False)
        self.register_buffer("mult3_b", torch.tensor(_MULT3_B, dtype=torch.int64), False)
        self.register_buffer("mult3_c", torch.tensor(_MULT3_C, dtype=torch.int64), False)

        # Single contiguous embedding table (4,195,708 x 32 = 134,262,656 params for Arm 3/4).
        self.e_flat = nn.Embedding(self.total_rows, self.d_emb)
        # Separate bias-free projections -> routes cleanly to Muon Group 4 [2, 512, 768].
        self.w_k_eng = nn.Linear(self.e_dim_total, self.d_model, bias=False)  # [512, 768]
        self.w_v_eng = nn.Linear(self.e_dim_total, self.d_model, bias=False)  # [512, 768]
        # 1D norms -> routes to AdamW norms (wd=0.1).
        self.h_norm = RMSNorm(self.d_model, eps=config.rms_eps)
        self.k_norm = RMSNorm(self.d_model, eps=config.rms_eps)
        self.u_norm = RMSNorm(self.d_model, eps=config.rms_eps)
        # ZERO-INITIALIZED depthwise causal Conv1D (w=4, dilation=3, left_pad=9) -> AdamW wd=0.0.
        self.conv_weight = nn.Parameter(torch.zeros(self.d_model, 4))

        self.last_telemetry: dict[str, float] = {
            "alpha_mean": 0.0,
            "alpha_std": 0.0,
            "conv_weight_norm": 0.0,
        }
        self._init_weights(init_std=config.init_std)

    def _init_weights(self, init_std: float) -> None:
        nn.init.normal_(self.e_flat.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_k_eng.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.w_v_eng.weight, mean=0.0, std=init_std)
        nn.init.ones_(self.h_norm.weight)
        nn.init.ones_(self.k_norm.weight)
        nn.init.ones_(self.u_norm.weight)
        nn.init.zeros_(self.conv_weight)

    def compute_ngram_indices(
        self,
        input_ids: torch.Tensor,
        *,
        doc_id: torch.Tensor | None = None,
        history: EngramDecodeHistory | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute vectorized flat table indices [B, T, 16] and valid masks [B, T]."""
        bsz, seq_len = input_ids.shape  # [B, T]
        dev = input_ids.device

        if doc_id is None:
            doc_cur = torch.zeros((bsz, seq_len), dtype=torch.int64, device=dev)
        else:
            doc_cur = doc_id.to(dtype=torch.int64, device=dev)

        if history is not None:
            prev_tok = history.prev_tokens.to(device=dev)  # [B, 2]
            prev_doc = history.prev_doc_ids[:, -2:].to(device=dev)  # [B, 2]
            tok_pad = torch.cat([prev_tok, input_ids], dim=1)  # [B, T + 2]
            doc_pad = torch.cat([prev_doc, doc_cur], dim=1)  # [B, T + 2]
        else:
            eos_pad = torch.full((bsz, 2), self.eos_token_id, dtype=torch.int64, device=dev)
            neg_pad = torch.full((bsz, 2), -1, dtype=torch.int64, device=dev)
            tok_pad = torch.cat([eos_pad, input_ids], dim=1)  # [B, T + 2]
            doc_pad = torch.cat([neg_pad, doc_cur], dim=1)  # [B, T + 2]

        t0 = tok_pad[:, 2:]  # [B, T]
        t1 = tok_pad[:, 1 : seq_len + 1]  # [B, T]
        t2 = tok_pad[:, :seq_len]  # [B, T]

        d0 = doc_pad[:, 2:]  # [B, T]
        d1 = doc_pad[:, 1 : seq_len + 1]  # [B, T]
        d2 = doc_pad[:, :seq_len]  # [B, T]

        # Strict <|eos|> and doc_id boundary masks.
        valid_n2 = (d1 == d0) & (t0 != self.eos_token_id) & (t1 != self.eos_token_id)
        valid_n3 = (
            valid_n2 & (d2 == d0) & (t2 != self.eos_token_id)
        )  # [B, T]

        c0 = self.canon_lut[t0].unsqueeze(-1)  # [B, T, 1]
        c1 = self.canon_lut[t1].unsqueeze(-1)  # [B, T, 1]
        c2 = self.canon_lut[t2].unsqueeze(-1)  # [B, T, 1]

        # Multiplicative-XOR int64 hash masked to non-negative int63 before modulo prime.
        h2 = ((c1 * self.mult2_a) ^ (c0 * self.mult2_b)) & _POS_INT64_MASK  # [B, T, 8]
        idx_n2 = (h2 % self.primes_n2) + self.offsets_n2  # [B, T, 8]

        h3 = (
            (c2 * self.mult3_a) ^ (c1 * self.mult3_b) ^ (c0 * self.mult3_c)
        ) & _POS_INT64_MASK  # [B, T, 8]
        idx_n3 = (h3 % self.primes_n3) + self.offsets_n3  # [B, T, 8]

        flat_idx = torch.cat([idx_n2, idx_n3], dim=-1)  # [B, T, 16]
        return flat_idx, valid_n2, valid_n3

    def forward(
        self,
        h_t: torch.Tensor,
        *,
        input_ids: torch.Tensor,
        doc_id: torch.Tensor | None = None,
        history: EngramDecodeHistory | None = None,
        unplug: bool = False,
        offload_table: Any | None = None,
        precomputed_e_raw: torch.Tensor | None = None,
        precomputed_valid_masks: tuple[torch.Tensor, torch.Tensor] | None = None,
        engram_ready_event: torch.cuda.Event | None = None,
        return_telemetry: bool = False,
    ) -> torch.Tensor:
        """Apply Engram context-gated memory injection entering Layer 2."""
        bsz, seq_len, _d = h_t.shape  # [B, T, d_model]
        dev = h_t.device

        if doc_id is None:
            doc_cur = torch.zeros((bsz, seq_len), dtype=torch.int64, device=dev)
        else:
            doc_cur = doc_id.to(dtype=torch.int64, device=dev)

        # Compute flat indices and boundary masks (skip when precomputed for 2-stream overlap).
        if precomputed_e_raw is not None and precomputed_valid_masks is not None:
            valid_n2, valid_n3 = precomputed_valid_masks
            if engram_ready_event is not None and h_t.is_cuda:
                torch.cuda.current_stream(h_t.device).wait_event(engram_ready_event)
            e_raw = precomputed_e_raw.to(h_t.dtype)
        else:
            flat_idx, valid_n2, valid_n3 = self.compute_ngram_indices(
                input_ids, doc_id=doc_cur, history=history
            )
            # Look up 16 x d_emb rows in ONE vectorized call (HBM or pinned Host-RAM offload).
            if precomputed_e_raw is not None:
                if engram_ready_event is not None and h_t.is_cuda:
                    torch.cuda.current_stream(h_t.device).wait_event(engram_ready_event)
                e_raw = precomputed_e_raw.to(h_t.dtype)
            elif offload_table is not None:
                e_raw = offload_table.lookup(flat_idx, out_dtype=h_t.dtype)  # [B, T, 16, d_emb]
            else:
                e_raw = F.embedding(flat_idx, self.e_flat.weight).to(h_t.dtype)  # [B,T,16,d_emb]

        # Zero out invalid n-gram slices crossing <|eos|> or doc boundaries via one broadcast mask.
        m_n2 = valid_n2.to(h_t.dtype).unsqueeze(-1).expand(bsz, seq_len, self.n_heads)  # [B, T, 8]
        m_n3 = valid_n3.to(h_t.dtype).unsqueeze(-1).expand(bsz, seq_len, self.n_heads)  # [B, T, 8]
        mask_16 = torch.cat([m_n2, m_n3], dim=-1).unsqueeze(-1)  # [B, T, 16, 1]
        e_t = (e_raw * mask_16).reshape(bsz, seq_len, self.e_dim_total)  # [B, T, 512]

        k_t = self.w_k_eng(e_t)  # [B, T, d_model]
        v_t = self.w_v_eng(e_t)  # [B, T, d_model]

        if unplug:
            # ADR-018 $0 unplug ablation: force alpha_t = 0 so u_t = 0, Y = 0, h_2 = h_t.
            alpha_t = torch.zeros((bsz, seq_len, 1), dtype=h_t.dtype, device=dev)
        else:
            dot = (self.h_norm(h_t) * self.k_norm(k_t)).sum(dim=-1, keepdim=True)  # [B, T, 1]
            alpha_t = torch.sigmoid(dot / math.sqrt(self.d_model)).to(h_t.dtype)  # [B, T, 1]

        u_t = alpha_t * v_t  # [B, T, d_model]
        u_normed = self.u_norm(u_t)  # [B, T, d_model]

        # Document-safe 4-shifted-slice depthwise causal Conv1D (w=4, dilation=3, left_pad=9).
        if history is not None:
            u_pad = torch.cat([history.prev_u_norm.to(device=dev, dtype=h_t.dtype), u_normed], 1)
            d_pad = torch.cat([history.prev_doc_ids.to(device=dev), doc_cur], dim=1)  # [B, T + 9]
        else:
            u_pad = F.pad(u_normed, (0, 0, 9, 0))  # [B, T + 9, d_model]
            neg_d = torch.full((bsz, 9), -1, dtype=torch.int64, device=dev)
            d_pad = torch.cat([neg_d, doc_cur], dim=1)  # [B, T + 9]

        conv_out = torch.zeros_like(u_normed)  # [B, T, d_model]
        # Tap k=0..3 corresponds to shift delta*k = 0, 3, 6, 9 inside padded buffer (offset 9).
        for tap_k in range(4):
            start = 9 - 3 * tap_k
            end = start + seq_len
            tap_u = u_pad[:, start:end, :]  # [B, T, d_model]
            tap_d = d_pad[:, start:end]  # [B, T]
            tap_mask = (tap_d == doc_cur).to(h_t.dtype).unsqueeze(-1)  # [B, T, 1]
            w_k = self.conv_weight[:, tap_k].to(h_t.dtype)  # [d_model]
            conv_out = conv_out + (tap_u * tap_mask) * w_k

        y = F.silu(conv_out) + u_t  # exact step-0 identity Y == u_t when conv_weight == 0

        if history is not None:
            # Save tail 2 tokens and tail 9 doc_ids / u_normed vectors for next incremental step.
            if seq_len >= 2:
                history.prev_tokens.copy_(input_ids[:, -2:].detach())
            else:
                new_tok = torch.cat([history.prev_tokens[:, 1:], input_ids], dim=1)
                history.prev_tokens.copy_(new_tok.detach())
            history.prev_doc_ids.copy_(d_pad[:, -9:].detach())
            history.prev_u_norm.copy_(u_pad[:, -9:, :].detach())
            history.seq_pos += seq_len

        if return_telemetry:
            a_f = alpha_t.detach().float()
            self.last_telemetry = {
                "alpha_mean": float(a_f.mean().item()),
                "alpha_std": float(a_f.std(unbiased=False).item()),
                "conv_weight_norm": float(self.conv_weight.detach().float().norm().item()),
            }

        return h_t + y

    def telemetry(self) -> dict[str, float]:
        return dict(self.last_telemetry)
