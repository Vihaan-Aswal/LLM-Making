"""Atomic full-state checkpointing, retention policy, and validation BPB evaluator (M03).

Protected milestone checkpoints (never auto-deleted):
  - step_008106.pt (reusable pre-cooldown checkpoint)
  - step_009537.pt (final raw step)
  - ema_final.pt   (CPU Tail-EMA export)
"""

from __future__ import annotations

import math
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from src.data.loader import ShardPool, compute_doc_pos_targets
from src.model.layers import build_causal_flex_block_mask
from src.model.looped import LoopedTransformerLM, _build_lpt_flex_block_mask
from src.optim.ema import CPUTailEMA

PROTECTED_MILESTONES: frozenset[str] = frozenset(
    {"step_008106.pt", "step_009537.pt", "ema_final.pt"}
)


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return underlying module when wrapped by torch.compile (_orig_mod)."""
    return getattr(model, "_orig_mod", model)


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch_cpu") is not None:
        torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_states = state.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target_path)


def save_checkpoint(
    run_dir: str | Path,
    *,
    model: nn.Module,
    optimizer: Any,
    ema: CPUTailEMA | None,
    loader: Any,
    step: int,
    tokens_seen: int,
    config_sha: str,
    git_sha: str,
    milestone_name: str | None = None,
) -> Path:
    """Atomically write rolling latest.pt (rotating prev_latest.pt) and optional milestone."""
    out_dir = Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_model = unwrap_model(model)

    payload: dict[str, Any] = {
        "model": {k: v.detach().cpu() for k, v in base_model.state_dict().items()},
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "ema": ema.state_dict() if ema is not None else None,
        "loader": loader.state_dict() if loader is not None else None,
        "rng": _capture_rng_state(),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "config_sha": config_sha,
        "git_sha": git_sha,
    }

    latest_path = out_dir / "latest.pt"
    prev_path = out_dir / "prev_latest.pt"
    tmp_latest = out_dir / ".latest.pt.tmp"
    # Write tmp_latest completely BEFORE rotating latest.pt -> prev_latest.pt so
    # SIGKILL mid-write never leaves latest.pt absent on restart.
    torch.save(payload, tmp_latest)
    if latest_path.exists():
        os.replace(latest_path, prev_path)
    os.replace(tmp_latest, latest_path)

    if milestone_name is not None:
        m_path = out_dir / milestone_name
        tmp_path = out_dir / f".{milestone_name}.tmp"
        if tmp_path.exists():
            tmp_path.unlink()
        try:
            os.link(latest_path, tmp_path)
        except OSError:
            shutil.copy2(latest_path, tmp_path)
        os.replace(tmp_path, m_path)
        return m_path
    return latest_path


def save_ema_export(
    run_dir: str | Path, ema: CPUTailEMA, *, filename: str = "ema_final.pt"
) -> Path:
    """Atomically save CPU Tail-EMA shadow weights."""
    target = Path(run_dir) / filename
    _atomic_torch_save({"ema_weights": ema.export_state_dict(), "updates": ema.updates}, target)
    return target


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Any | None = None,
    ema: CPUTailEMA | None = None,
    loader: Any | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Restore full training state (model, optimizer, EMA, loader, RNG) from checkpoint."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    unwrap_model(model).load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if ema is not None and ckpt.get("ema") is not None:
        ema.load_state_dict(ckpt["ema"])
    if loader is not None and ckpt.get("loader") is not None:
        loader.load_state_dict(ckpt["loader"])
    if ckpt.get("rng") is not None:
        _restore_rng_state(ckpt["rng"])
    return {
        "step": int(ckpt["step"]),
        "tokens_seen": int(ckpt["tokens_seen"]),
        "config_sha": ckpt.get("config_sha", ""),
        "git_sha": ckpt.get("git_sha", ""),
    }


@dataclass
class CachedValSet:
    """Pre-loaded static validation batches, UTF-8 byte total, and optional Flex BlockMasks."""

    seq_len: int
    batch_size: int
    num_batches: int
    total_valid_tokens: int
    total_utf8_bytes: int
    batches: list[dict[str, Any]]


def build_val_cache(
    model: nn.Module,
    val_pool: ShardPool,
    tokenizer: Tokenizer,
    *,
    seq_len: int = 2048,
    batch_size: int = 4,
    num_batches: int = 4,
    device: torch.device | str = "cuda",
    eos_token_id: int = 2,
    use_compiled_flex: bool = False,
) -> CachedValSet:
    """Read val_pool once, compute UTF-8 byte count, and cache tensors/BlockMasks on device."""
    base_model = unwrap_model(model)
    dev = torch.device(device)
    saved_pool_state = val_pool.state_dict()
    val_pool.load_state_dict({"shard_idx": 0, "token_offset": 0})
    batches: list[dict[str, Any]] = []
    total_valid_tokens = 0
    total_utf8_bytes = 0

    try:
        for _ in range(num_batches):
            seqs = [val_pool.read_seq(seq_len) for _ in range(batch_size)]
            raw_t = torch.from_numpy(np.stack(seqs, axis=0)).to(dev)
            inp, tgt, doc_id, pos_id = compute_doc_pos_targets(raw_t, eos_token_id=eos_token_id)

            fwd_kwargs: dict[str, Any] = {"pos_id": pos_id, "doc_id": doc_id}
            if use_compiled_flex:
                mb_bsz, mb_len = inp.shape
                fwd_kwargs["causal_block_mask"] = build_causal_flex_block_mask(
                    bsz=mb_bsz,
                    t_q=mb_len,
                    t_k=mb_len,
                    doc_id=doc_id,
                    device=dev,
                )
                if isinstance(base_model, LoopedTransformerLM) and base_model.config.n_loops >= 2:
                    fwd_kwargs["lpt_block_mask"] = _build_lpt_flex_block_mask(
                        bsz=mb_bsz,
                        t_q=mb_len,
                        lpt_window=base_model.config.lpt_window,
                        doc_id=doc_id,
                        device=dev,
                    )

            valid_mask = tgt != -100
            total_valid_tokens += int(valid_mask.sum().item())
            tgt_cpu = tgt.cpu().tolist()
            for row in tgt_cpu:
                valid_ids = [tid for tid in row if tid != -100 and tid != eos_token_id]
                if valid_ids:
                    total_utf8_bytes += len(tokenizer.decode(valid_ids).encode("utf-8"))
            batches.append({"inp": inp, "tgt": tgt, "fwd_kwargs": fwd_kwargs})
    finally:
        val_pool.load_state_dict(saved_pool_state)

    return CachedValSet(
        seq_len=seq_len,
        batch_size=batch_size,
        num_batches=num_batches,
        total_valid_tokens=total_valid_tokens,
        total_utf8_bytes=total_utf8_bytes,
        batches=batches,
    )


@torch.no_grad()
def eval_val_bpb(
    model: nn.Module,
    val_pool: ShardPool,
    tokenizer: Tokenizer,
    *,
    seq_len: int = 2048,
    batch_size: int = 4,
    num_batches: int = 4,
    device: torch.device | str = "cuda",
    precision: str = "bf16",
    eos_token_id: int = 2,
    compiled_model: Any | None = None,
    val_cache: CachedValSet | None = None,
) -> tuple[float, float]:
    """Evaluate (mean_ce_loss_nats, bits_per_byte) on val_pool using exact UTF-8 byte counts."""
    base_model = unwrap_model(model)
    was_training = base_model.training
    base_model.eval()
    runner = compiled_model if compiled_model is not None else model
    use_compiled_flex = (
        compiled_model is not None or hasattr(model, "_orig_mod")
    ) and getattr(getattr(base_model, "config", None), "attn_backend", None) == "flex"

    dev = torch.device(device)
    use_bf16 = precision == "bf16" and dev.type == "cuda"
    total_nll_nats = 0.0

    try:
        if val_cache is not None:
            total_valid_tokens = val_cache.total_valid_tokens
            total_utf8_bytes = val_cache.total_utf8_bytes
            for item in val_cache.batches:
                inp = item["inp"]
                tgt = item["tgt"]
                fwd_kwargs = item["fwd_kwargs"]
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits, _ = runner(inp, **fwd_kwargs)
                else:
                    logits, _ = runner(inp, **fwd_kwargs)
                nll = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    tgt.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                total_nll_nats += float(nll.item())
        else:
            saved_pool_state = val_pool.state_dict()
            val_pool.load_state_dict({"shard_idx": 0, "token_offset": 0})
            total_valid_tokens = 0
            total_utf8_bytes = 0
            try:
                for _ in range(num_batches):
                    seqs = [val_pool.read_seq(seq_len) for _ in range(batch_size)]
                    raw_t = torch.from_numpy(np.stack(seqs, axis=0)).to(dev)
                    inp, tgt, doc_id, pos_id = compute_doc_pos_targets(
                        raw_t, eos_token_id=eos_token_id
                    )

                    fwd_kwargs = {"pos_id": pos_id, "doc_id": doc_id}
                    if use_compiled_flex:
                        mb_bsz, mb_len = inp.shape
                        fwd_kwargs["causal_block_mask"] = build_causal_flex_block_mask(
                            bsz=mb_bsz,
                            t_q=mb_len,
                            t_k=mb_len,
                            doc_id=doc_id,
                            device=dev,
                        )
                        if (
                            isinstance(base_model, LoopedTransformerLM)
                            and base_model.config.n_loops >= 2
                        ):
                            fwd_kwargs["lpt_block_mask"] = _build_lpt_flex_block_mask(
                                bsz=mb_bsz,
                                t_q=mb_len,
                                lpt_window=base_model.config.lpt_window,
                                doc_id=doc_id,
                                device=dev,
                            )

                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            logits, _ = runner(inp, **fwd_kwargs)
                    else:
                        logits, _ = runner(inp, **fwd_kwargs)

                    nll = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]),
                        tgt.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    valid_mask = tgt != -100
                    total_nll_nats += float(nll.item())
                    total_valid_tokens += int(valid_mask.sum().item())

                    tgt_cpu = tgt.cpu().tolist()
                    for row in tgt_cpu:
                        valid_ids = [tid for tid in row if tid != -100 and tid != eos_token_id]
                        if valid_ids:
                            total_utf8_bytes += len(tokenizer.decode(valid_ids).encode("utf-8"))
            finally:
                val_pool.load_state_dict(saved_pool_state)
    finally:
        if was_training:
            base_model.train()

    mean_loss = total_nll_nats / max(1, total_valid_tokens)
    bpb = total_nll_nats / (max(1, total_utf8_bytes) * math.log(2.0))
    return mean_loss, bpb
