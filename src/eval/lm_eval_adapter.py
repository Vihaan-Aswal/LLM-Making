"""Custom lm-evaluation-harness LM adapter for pure-PyTorch Stage 1 models (M13).

Handles:
  - Frozen custom V=16,384 Byte-Level BPE tokenizer (<|pad|>=0, <|bos|>=1, <|eos|>=2).
  - Exact continuation log-likelihood with zero <|pad|> contamination (pad tokens
    isolated in doc_id=1 so batched scoring matches batch_size=1 within < 1e-5).
  - Rolling log-likelihood (returns list[float] matching lm-eval 0.4.13 contract).
  - Incremental greedy generate_until using KVCache / LPTKVCache (+ EngramDecodeHistory).
  - Optional unplug_engram=True (ADR-018) and EngramOffloadTable inference.

Refs: ADR-008, ADR-018, docs/05_EXPERIMENTS_EVAL_AND_HARDWARE.md §3.1.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from tokenizers import Tokenizer

from src.data.tokenizer import BOS_TOKEN_ID, EOS_TOKEN_ID, PAD_TOKEN_ID


def compute_bpb(total_nll_nats: float, total_utf8_bytes: int) -> float:
    """Tokenizer-independent Bits-Per-Byte metric."""
    if total_utf8_bytes <= 0:
        raise ValueError(f"total_utf8_bytes must be > 0, got {total_utf8_bytes}")
    return total_nll_nats / (float(total_utf8_bytes) * math.log(2.0))


def chance_adjusted_score(raw_score: float, chance: float) -> float:
    """Chance-corrected MC score: clip((S - chance) / (1 - chance), 0.0, 1.0)."""
    if not (0.0 <= chance < 1.0):
        raise ValueError(f"chance must be in [0, 1), got {chance}")
    return max(0.0, min(1.0, (raw_score - chance) / (1.0 - chance)))


def _model_has_engram(model: nn.Module) -> bool:
    return getattr(model, "engram", None) is not None


class TinyLLMLM(LM):
    """lm-evaluation-harness adapter wrapping DenseTransformerLM / LoopedTransformerLM."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Tokenizer,
        *,
        device: str | torch.device = "cpu",
        batch_size: int = 4,
        max_length: int = 2048,
        precision: str = "fp32",
        unplug_engram: bool = False,
        engram_offload: Any | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self._device = torch.device(device)
        self.batch_size = max(1, int(batch_size))
        self.max_length = int(max_length)
        self.precision = precision
        self.unplug_engram = unplug_engram
        self.engram_offload = engram_offload
        self.model.to(self._device)
        self.model.eval()

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def eot_token_id(self) -> int:
        return EOS_TOKEN_ID

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        return list(self.tokenizer.encode(text).ids)

    def _decode(self, token_ids: list[int]) -> str:
        if not token_ids:
            return ""
        return str(self.tokenizer.decode(token_ids))

    def _forward_logits(
        self,
        inp: torch.Tensor,
        *,
        pos_id: torch.Tensor,
        doc_id: torch.Tensor | None,
        kv_cache: Any | None = None,
        engram_history: Any | None = None,
        logits_to_keep: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        kwargs: dict[str, Any] = {"pos_id": pos_id}
        if doc_id is not None:
            kwargs["doc_id"] = doc_id
        if kv_cache is not None:
            kwargs["kv_cache"] = kv_cache
        if logits_to_keep is not None:
            kwargs["logits_to_keep"] = logits_to_keep
        if _model_has_engram(self.model):
            if engram_history is not None:
                kwargs["engram_history"] = engram_history
            if self.unplug_engram:
                kwargs["unplug_engram"] = True
            if self.engram_offload is not None:
                kwargs["engram_offload"] = self.engram_offload

        use_bf16 = self.precision == "bf16" and self.device.type == "cuda"
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = self.model(inp, **kwargs)
        else:
            logits, _ = self.model(inp, **kwargs)
        return logits.float()

    def _prepare_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        """Encode (context, continuation) safely with <|bos|> fallback for empty context."""
        if context == "":
            ctx_ids = [BOS_TOKEN_ID]
            cont_ids = self._encode(continuation)
        else:
            ctx_ids = self._encode(context)
            full_ids = self._encode(context + continuation)
            if len(full_ids) >= len(ctx_ids) and full_ids[: len(ctx_ids)] == ctx_ids:
                cont_ids = full_ids[len(ctx_ids) :]
            else:
                # Fallback when BPE merges across context/continuation boundary.
                cont_ids = self._encode(continuation)
                if not cont_ids:
                    return ctx_ids, []

        if not cont_ids:
            return ctx_ids, []
        if not ctx_ids:
            ctx_ids = [BOS_TOKEN_ID]

        # Right-truncate context from the LEFT, keeping full continuation intact.
        total_len = len(ctx_ids) + len(cont_ids)
        if total_len > self.max_length:
            overflow = total_len - self.max_length
            if overflow >= len(ctx_ids):
                ctx_ids = [BOS_TOKEN_ID]
                cont_ids = cont_ids[-(self.max_length - 1) :]
            else:
                ctx_ids = ctx_ids[overflow:]
        return ctx_ids, cont_ids

    @torch.no_grad()
    def _score_batch(
        self, items: list[tuple[list[int], list[int]]]
    ) -> list[tuple[float, bool]]:
        bsz = len(items)
        seq_lens = [len(ctx) + len(cont) for ctx, cont in items]
        max_len = max(seq_lens)

        inp = torch.full((bsz, max_len), PAD_TOKEN_ID, dtype=torch.int64, device=self.device)
        # Zero pad contamination: valid tokens in doc_id=0, pad tokens isolated in doc_id=1.
        doc_id = torch.ones((bsz, max_len), dtype=torch.int64, device=self.device)
        pos_id = torch.zeros((bsz, max_len), dtype=torch.int64, device=self.device)
        cont_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=self.device)

        for i, (ctx, cont) in enumerate(items):
            full = ctx + cont
            length = len(full)
            inp[i, :length] = torch.tensor(full, dtype=torch.int64, device=self.device)
            doc_id[i, :length] = 0
            pos_id[i, :length] = torch.arange(length, dtype=torch.int64, device=self.device)
            c_len = len(ctx)
            k_len = len(cont)
            if k_len > 0:
                cont_mask[i, c_len - 1 : c_len + k_len - 1] = True

        if not bool(cont_mask.any().item()):
            return [(0.0, True)] * bsz

        # Project & log_softmax ONLY continuation token positions (skip context & <|pad|>).
        logits = self._forward_logits(
            inp, pos_id=pos_id, doc_id=doc_id, logits_to_keep=cont_mask
        )  # [N_cont, V]
        log_probs = F.log_softmax(logits, dim=-1)  # [N_cont, V]

        results: list[tuple[float, bool]] = []
        cursor = 0
        for _ctx, cont in items:
            k_len = len(cont)
            if k_len == 0:
                results.append((0.0, True))
                continue
            pred_slice = log_probs[cursor : cursor + k_len, :]  # [k_len, V]
            cursor += k_len
            tgt_ids = torch.tensor(cont, dtype=torch.int64, device=self.device)
            tok_lps = pred_slice.gather(dim=-1, index=tgt_ids.unsqueeze(-1)).squeeze(-1)
            sum_lp = float(tok_lps.sum().item())
            greedy_ids = pred_slice.argmax(dim=-1)
            is_greedy = bool(torch.equal(greedy_ids, tgt_ids))
            results.append((sum_lp, is_greedy))
        return results

    def loglikelihood(self, requests: list[Instance]) -> list[tuple[float, bool]]:
        """Score continuation log-probabilities (sum_logprob, is_greedy)."""
        prepared: list[tuple[list[int], list[int]]] = []
        for req in requests:
            ctx, cont = req.args
            prepared.append(self._prepare_pair(str(ctx), str(cont)))

        if len(prepared) <= self.batch_size:
            return self._score_batch(prepared) if prepared else []

        # Sort by sequence length to minimize <|pad|> waste inside each batch, then restore order.
        order = sorted(
            range(len(prepared)), key=lambda i: len(prepared[i][0]) + len(prepared[i][1])
        )
        out: list[tuple[float, bool]] = [(0.0, False)] * len(prepared)
        for start in range(0, len(order), self.batch_size):
            idxs = order[start : start + self.batch_size]
            batch = [prepared[i] for i in idxs]
            res = self._score_batch(batch)
            for idx, item in zip(idxs, res, strict=True):
                out[idx] = item
        return out

    @torch.no_grad()
    def loglikelihood_rolling(self, requests: list[Instance]) -> list[float]:
        """Compute rolling log-likelihood per document string (returns list[float])."""
        scores: list[float] = []
        for req in requests:
            text = req.args[0] if isinstance(req.args, tuple) else req.args
            token_ids = self._encode(str(text))
            if not token_ids:
                scores.append(0.0)
                continue

            total_lp = 0.0
            # Prefix <|bos|> so token 0 is scored exactly once.
            seq = [BOS_TOKEN_ID, *token_ids]
            # Sliding windows of size max_length covering every token exactly once.
            cursor = 1  # first target index inside seq
            stride = max(1, self.max_length - 1)
            while cursor < len(seq):
                win_end = min(len(seq), cursor + stride)
                win_start = max(0, win_end - self.max_length)
                chunk = seq[win_start:win_end]
                t_len = len(chunk)

                inp = torch.tensor([chunk], dtype=torch.int64, device=self.device)
                doc_id = torch.zeros((1, t_len), dtype=torch.int64, device=self.device)
                pos_id = torch.arange(t_len, dtype=torch.int64, device=self.device).unsqueeze(0)
                logits = self._forward_logits(inp, pos_id=pos_id, doc_id=doc_id)
                log_probs = F.log_softmax(logits[0], dim=-1)  # [T, V]

                # Score only positions [cursor .. win_end - 1].
                local_start = cursor - win_start
                pred = log_probs[local_start - 1 : t_len - 1, :]
                tgt = inp[0, local_start:t_len]
                tok_lps = pred.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
                total_lp += float(tok_lps.sum().item())
                cursor = win_end
            scores.append(total_lp)
        return scores

    @torch.no_grad()
    def generate_until(self, requests: list[Instance]) -> list[str]:
        """Greedy incremental decoding with KVCache/LPTKVCache (+ EngramDecodeHistory)."""
        outputs: list[str] = []
        for req in requests:
            context, gen_kwargs = req.args
            ctx_ids = self._encode(str(context))
            if not ctx_ids:
                ctx_ids = [BOS_TOKEN_ID]

            kwargs = gen_kwargs if isinstance(gen_kwargs, dict) else {}
            until_raw = kwargs.get("until", [])
            if isinstance(until_raw, str):
                stop_seqs = [until_raw]
            else:
                stop_seqs = [str(s) for s in until_raw if s]
            max_gen = int(kwargs.get("max_gen_toks", 64))
            if max_gen <= 0:
                outputs.append("")
                continue

            # Reserve room for generation inside max_length.
            max_ctx = max(1, self.max_length - max_gen)
            if len(ctx_ids) > max_ctx:
                ctx_ids = ctx_ids[-max_ctx:]

            total_cap = len(ctx_ids) + max_gen
            kv_cache = self.model.make_kv_cache(
                batch_size=1,
                max_seq_len=total_cap,
                dtype=next(self.model.parameters()).dtype,
                device=self.device,
            )
            eng_hist = (
                self.model.make_engram_history(
                    batch_size=1,
                    dtype=next(self.model.parameters()).dtype,
                    device=self.device,
                )
                if _model_has_engram(self.model)
                else None
            )

            # Prefill prompt (single-doc decode -> doc_id=None enables fast LPT ring path).
            p_len = len(ctx_ids)
            inp = torch.tensor([ctx_ids], dtype=torch.int64, device=self.device)
            pos = torch.arange(p_len, dtype=torch.int64, device=self.device).unsqueeze(0)
            logits = self._forward_logits(
                inp,
                pos_id=pos,
                doc_id=None,
                kv_cache=kv_cache,
                engram_history=eng_hist,
                logits_to_keep=1,
            )
            next_tok = int(logits[0, -1, :].argmax(dim=-1).item())

            gen_ids: list[int] = []
            text_out = ""
            for step in range(max_gen):
                if next_tok == EOS_TOKEN_ID:
                    break
                gen_ids.append(next_tok)
                text_out = self._decode(gen_ids)

                hit_stop = False
                best_pos: int | None = None
                for s in stop_seqs:
                    idx = text_out.find(s)
                    if idx != -1 and (best_pos is None or idx < best_pos):
                        best_pos = idx
                        hit_stop = True
                if hit_stop and best_pos is not None:
                    text_out = text_out[:best_pos]
                    break

                if step + 1 >= max_gen:
                    break
                cur_pos = p_len + step
                tok_t = torch.tensor([[next_tok]], dtype=torch.int64, device=self.device)
                pos_t = torch.tensor([[cur_pos]], dtype=torch.int64, device=self.device)
                logits = self._forward_logits(
                    tok_t, pos_id=pos_t, doc_id=None, kv_cache=kv_cache, engram_history=eng_hist
                )
                next_tok = int(logits[0, -1, :].argmax(dim=-1).item())

            outputs.append(text_out)
        return outputs
