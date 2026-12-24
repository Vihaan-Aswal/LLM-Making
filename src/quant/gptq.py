"""RTN, 1-Step GPTQ (H_0), and Trajectory-GPTQ (H_deploy = sum_t H_t) (M12, [P38]).

Shared vectorized Cholesky block-GPTQ solver (blocksize=128, damping=1% of mean diag(H))
so the ONLY difference between 1-step GPTQ and Trajectory-GPTQ is the Hessian H.

Refs: ADR-008, ADR-018, [P38], docs/05_EXPERIMENTS_EVAL_AND_HARDWARE.md §3.2.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn as nn

from src.model.looped import LoopedTransformerLM
from src.quant.int4 import (
    INT4_QMAX,
    iter_quantizable_linears,
    pack_qint_and_scales,
    quantize_group_int4,
)
from src.quant.triton_w4 import TritonW4Linear

QuantMethod = Literal["rtn", "gptq_1step", "trajectory_gptq"]
QuantBackend = Literal["fake_quant", "triton_w4"]
HessianMode = Literal["one_step", "trajectory"]


@dataclass
class QuantAuditStats:
    """Structured per-run quantization diagnostics."""

    method: str
    group_size: int
    damp_perc: float
    layers_quantized: int
    total_damp_bumps: int
    mean_recon_mse: float
    fp32_weight_bytes: int
    quant_weight_bytes: int
    layer_mse: dict[str, float] = field(default_factory=dict)


def _cholesky_inverse_with_damping(
    hessian: torch.Tensor, damp_perc: float
) -> tuple[torch.Tensor, int]:
    """Compute Cholesky inverse of damped Hessian with automatic bump fallback."""
    k = hessian.shape[0]
    diag = torch.diagonal(hessian)
    mean_diag = float(diag.mean().item())
    if mean_diag <= 0.0:
        mean_diag = 1e-6

    idx = torch.arange(k, device=hessian.device)
    for bump, mult in enumerate((1.0, 10.0, 100.0, 1000.0)):
        h_d = hessian.clone()
        h_d[idx, idx] += (damp_perc * mult) * mean_diag
        try:
            chol = torch.linalg.cholesky(h_d)
            h_inv = torch.cholesky_inverse(chol)
            chol_inv = torch.linalg.cholesky(h_inv, upper=True)
            return chol_inv, bump
        except torch.linalg.LinAlgError:
            continue
    raise RuntimeError("GPTQ Cholesky factorization failed even after 1000x damping bump")


def gptq_quantize_weight(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    group_size: int = 128,
    blocksize: int = 128,
    damp_perc: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, int]:
    """Vectorized block-GPTQ quantization matching [-7, 7] symmetric group-128 INT4.

    Returns (w_dequant [N, K], qweight_packed [N, K//2], scales_fp16 [N, K//G], mse, damp_bumps).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(weight.shape)}")
    n_out, n_in = weight.shape
    if n_in % group_size != 0:
        raise ValueError(f"in_features ({n_in}) must be divisible by group_size ({group_size})")

    dev = weight.device
    w_orig = weight.detach().float()
    w = w_orig.clone()
    # Clone so zeroing dead-column diagonals never mutates a shared sibling Hessian.
    h = hessian.detach().to(device=dev, dtype=torch.float32).clone()

    # Zero dead columns identically to reference GPTQ.
    dead = torch.diagonal(h) == 0
    h[dead, dead] = 1.0
    w[:, dead] = 0.0

    h_inv, damp_bumps = _cholesky_inverse_with_damping(h, damp_perc)

    q_int8_all = torch.empty((n_out, n_in), dtype=torch.int8, device=dev)
    scales_all = torch.empty((n_out, n_in // group_size), dtype=torch.float16, device=dev)
    w_deq_all = torch.empty((n_out, n_in), dtype=torch.float32, device=dev)

    for i1 in range(0, n_in, blocksize):
        i2 = min(i1 + blocksize, n_in)
        count = i2 - i1

        w1 = w[:, i1:i2].clone()
        q1 = torch.zeros_like(w1)
        err1 = torch.zeros_like(w1)
        hinv1 = h_inv[i1:i2, i1:i2]

        for j in range(count):
            col = i1 + j
            if col % group_size == 0:
                g_idx = col // group_size
                g_slice = w[:, col : col + group_size]
                max_abs = g_slice.abs().amax(dim=1)
                sc_fp16 = (max_abs / float(INT4_QMAX)).clamp(min=1e-8).to(torch.float16)
                scales_all[:, g_idx] = sc_fp16
            sc_f32 = scales_all[:, col // group_size].float()

            w_col = w1[:, j]
            q_i = torch.round(w_col / sc_f32).clamp(-INT4_QMAX, INT4_QMAX)
            q_deq = q_i * sc_f32
            q1[:, j] = q_deq
            q_int8_all[:, col] = q_i.to(torch.int8)

            d = hinv1[j, j]
            err = (w_col - q_deq) / d
            if j + 1 < count:
                w1[:, j + 1 :] -= err.unsqueeze(1) * hinv1[j, j + 1 :].unsqueeze(0)
            err1[:, j] = err

        w_deq_all[:, i1:i2] = q1
        if i2 < n_in:
            w[:, i2:] -= err1 @ h_inv[i1:i2, i2:]

    qw_packed, sc_out = pack_qint_and_scales(q_int8_all, scales_all)
    # Output-weighted Hessian reconstruction error (0.5 * tr((W-Wq) H (W-Wq)^T) / N_out).
    diff = w_orig - w_deq_all
    recon_mse = float(((diff @ h) * diff).sum().item() / max(1, n_out))
    return w_deq_all, qw_packed, sc_out, recon_mse, damp_bumps


def _unpack_batch(batch: Any, device: torch.device) -> tuple[torch.Tensor, dict[str, Any]]:
    if isinstance(batch, torch.Tensor):
        return batch.to(device), {}
    if isinstance(batch, dict):
        inp = batch["input_ids"].to(device)
        kwargs: dict[str, Any] = {}
        if "pos_ids" in batch:
            kwargs["pos_id"] = batch["pos_ids"].to(device)
        elif "pos_id" in batch:
            kwargs["pos_id"] = batch["pos_id"].to(device)
        if "doc_ids" in batch:
            kwargs["doc_id"] = batch["doc_ids"].to(device)
        elif "doc_id" in batch:
            kwargs["doc_id"] = batch["doc_id"].to(device)
        return inp, kwargs
    raise TypeError(f"Unsupported calibration batch type: {type(batch)}")


_SIBLING_HESSIAN_GROUP: dict[str, str] = {
    "w_q": "qkv",
    "w_k": "qkv",
    "w_v": "qkv",
    "w_gate": "gate_up",
    "w_up": "gate_up",
    "w_k_eng": "eng_kv",
    "w_v_eng": "eng_kv",
}


@torch.no_grad()
def collect_hessians(
    model: nn.Module,
    calib_batches: Iterable[Any],
    *,
    mode: HessianMode = "trajectory",
) -> dict[str, torch.Tensor]:
    """Collect input Hessians H = (2/N) X^T X for every quantizable linear layer.

    mode="one_step":   on shared looped core blocks, accumulate ONLY recursion t=1 (H_0).
    mode="trajectory": accumulate across ALL recursions t=1..R (H_deploy = sum_t H_t).

    Shares identical input Hessians across sibling projections receiving the same post-norm
    activations: (w_q, w_k, w_v), (w_gate, w_up), and (w_k_eng, w_v_eng).
    """
    if mode not in ("one_step", "trajectory"):
        raise ValueError(f"Unsupported Hessian mode={mode!r}")

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    hessians: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    call_counter: dict[str, int] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []
    group_leader: dict[tuple[int, str], str] = {}
    sibling_to_leader: dict[str, str] = {}

    def _make_hook(name: str, k_dim: int):
        hessians[name] = torch.zeros((k_dim, k_dim), dtype=torch.float32, device=device)
        counts[name] = 0

        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
            c = call_counter.get(name, 0) + 1
            call_counter[name] = c
            if mode == "one_step" and c > 1:
                return
            x = inputs[0].detach().float().reshape(-1, k_dim)
            hessians[name] += x.T @ x
            counts[name] += int(x.shape[0])

        return _hook

    for name, parent, attr, lin in iter_quantizable_linears(model):
        group_tag = _SIBLING_HESSIAN_GROUP.get(attr)
        if group_tag is not None:
            key = (id(parent), group_tag)
            leader = group_leader.get(key)
            if leader is not None:
                sibling_to_leader[name] = leader
                continue
            group_leader[key] = name
        handles.append(lin.register_forward_hook(_make_hook(name, lin.in_features)))

    try:
        for batch in calib_batches:
            call_counter.clear()
            inp, kwargs = _unpack_batch(batch, device)
            model(inp, **kwargs)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    for name, h_acc in list(hessians.items()):
        n = max(1, counts[name])
        hessians[name] = h_acc * (2.0 / float(n))
    for sib_name, leader_name in sibling_to_leader.items():
        hessians[sib_name] = hessians[leader_name]
    return hessians


def _maybe_fold_p7a(model: nn.Module) -> None:
    if isinstance(model, LoopedTransformerLM) and model.config.loop_transition == "loop_mup":
        if any(blk.c_branch != 1.0 for blk in model.core_blocks):
            model.fold_loop_mup_weights()


def quantize_rtn(
    model: nn.Module,
    *,
    group_size: int = 128,
    backend: QuantBackend = "fake_quant",
    in_place: bool = False,
) -> tuple[nn.Module, QuantAuditStats]:
    """Pure group-128 symmetric INT4 [-7, 7] round-to-nearest baseline."""
    return quantize_model(
        model,
        method="rtn",
        calib_batches=None,
        group_size=group_size,
        backend=backend,
        in_place=in_place,
    )


def quantize_model(
    model: nn.Module,
    *,
    method: QuantMethod = "trajectory_gptq",
    calib_batches: Iterable[Any] | None = None,
    group_size: int = 128,
    damp_perc: float = 0.01,
    backend: QuantBackend = "fake_quant",
    in_place: bool = False,
) -> tuple[nn.Module, QuantAuditStats]:
    """Optionally deep-copy model, fold P7a if needed, and quantize hidden linears."""
    if method not in ("rtn", "gptq_1step", "trajectory_gptq"):
        raise ValueError(f"Unsupported quant method={method!r}")
    if backend not in ("fake_quant", "triton_w4"):
        raise ValueError(f"Unsupported quant backend={backend!r}")

    engram_mod = getattr(model, "engram", None)
    memo: dict[int, Any] = (
        {id(engram_mod.e_flat): engram_mod.e_flat}
        if engram_mod is not None and hasattr(engram_mod, "e_flat")
        else {}
    )
    q_model = model if in_place else copy.deepcopy(model, memo)
    _maybe_fold_p7a(q_model)

    hessians: dict[str, torch.Tensor] | None = None
    if method != "rtn":
        if calib_batches is None:
            raise ValueError(f"calib_batches is required for method={method!r}")
        h_mode: HessianMode = "one_step" if method == "gptq_1step" else "trajectory"
        hessians = collect_hessians(q_model, calib_batches, mode=h_mode)

    layer_mse: dict[str, float] = {}
    total_bumps = 0
    fp32_bytes = 0
    quant_bytes = 0

    targets = list(iter_quantizable_linears(q_model))
    for name, parent, attr, lin in targets:
        w = lin.weight.detach()
        fp32_bytes += w.numel() * 4

        if method == "rtn":
            w_deq, q_i, sc = quantize_group_int4(w, group_size=group_size)
            qw_packed, sc_fp16 = pack_qint_and_scales(q_i, sc)
            mse = float((w.float() - w_deq).pow(2).mean().item())
            bumps = 0
        else:
            assert hessians is not None
            w_deq, qw_packed, sc_fp16, mse, bumps = gptq_quantize_weight(
                w,
                hessians[name],
                group_size=group_size,
                blocksize=group_size,
                damp_perc=damp_perc,
            )

        layer_mse[name] = mse
        total_bumps += bumps
        quant_bytes += (
            qw_packed.numel() * qw_packed.element_size() + sc_fp16.numel() * sc_fp16.element_size()
        )

        if backend == "fake_quant":
            with torch.no_grad():
                lin.weight.copy_(w_deq.to(device=w.device, dtype=w.dtype))
        else:
            w4_lin = TritonW4Linear.from_packed(
                qw_packed.to(w.device), sc_fp16.to(w.device), group_size=group_size
            )
            setattr(parent, attr, w4_lin)

    mean_mse = sum(layer_mse.values()) / max(1, len(layer_mse))
    stats = QuantAuditStats(
        method=method,
        group_size=group_size,
        damp_perc=damp_perc,
        layers_quantized=len(targets),
        total_damp_bumps=total_bumps,
        mean_recon_mse=mean_mse,
        fp32_weight_bytes=fp32_bytes,
        quant_weight_bytes=quant_bytes,
        layer_mse=layer_mse,
    )
    return q_model, stats
