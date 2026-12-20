"""Symmetric group-128 INT4 quantization, packing, and scope helpers (M12).

Locked symmetric INT4 convention (shared identically across RTN, 1-step GPTQ,
Trajectory-GPTQ, and the sm_75 Triton W4 GEMV kernel):
  - Range: [-7, 7] (QMAX = 7), offset by +8 into unsigned [1..15] for 4-bit packing.
  - Packing: even column in low nibble (bits 0..3), odd column in high nibble (bits 4..7).
  - Scales: per-group FP16 tensor [out_features, in_features // group_size].
  - Exclusions: wte (tied embedding/LM-head), all 1D norms, Conv1D, and Engram e_flat
    are strictly excluded from INT4 weight quantization.

Refs: ADR-008, ADR-018, [P38], docs/05_EXPERIMENTS_EVAL_AND_HARDWARE.md §3.2.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn as nn

INT4_QMAX = 7
INT4_OFFSET = 8

QUANTIZABLE_LINEAR_SUFFIXES: frozenset[str] = frozenset(
    {"w_q", "w_k", "w_v", "w_o", "w_gate", "w_up", "w_down", "w_k_eng", "w_v_eng"}
)


def quantize_group_int4(
    weight: torch.Tensor, *, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D weight [N, K] into symmetric INT4 [-7, 7] with FP16 group scales.

    Returns (w_dequant [N, K] fp32, q_int8 [N, K] int8, scales [N, K // G] fp16).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got shape {tuple(weight.shape)}")
    n_out, n_in = weight.shape
    if n_in % group_size != 0:
        raise ValueError(f"in_features ({n_in}) must be divisible by group_size ({group_size})")

    n_groups = n_in // group_size
    w_g = weight.detach().float().view(n_out, n_groups, group_size)  # [N, G_cnt, G]
    max_abs = w_g.abs().amax(dim=-1, keepdim=True)  # [N, G_cnt, 1]
    scales_fp16 = (max_abs / float(INT4_QMAX)).clamp(min=1e-8).to(torch.float16)
    scales_f32 = scales_fp16.float()

    q_int8 = (
        torch.round(w_g / scales_f32)
        .clamp(-INT4_QMAX, INT4_QMAX)
        .to(torch.int8)
    )  # [N, G_cnt, G]
    w_dequant = (q_int8.float() * scales_f32).view(n_out, n_in)
    return w_dequant, q_int8.view(n_out, n_in), scales_fp16.squeeze(-1)


def pack_qint_and_scales(
    q_int8: torch.Tensor, scales_fp16: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack signed int8 values in [-7, 7] of shape [N, K] into uint8 [N, K // 2]."""
    if q_int8.ndim != 2 or q_int8.shape[1] % 2 != 0:
        raise ValueError(f"Expected 2D q_int8 with even K, got {tuple(q_int8.shape)}")
    u = (q_int8.to(torch.int16) + INT4_OFFSET).clamp(0, 15).to(torch.uint8)
    low = u[:, 0::2]  # even cols -> low nibble
    high = u[:, 1::2]  # odd cols -> high nibble
    packed = (low | (high << 4)).contiguous()
    return packed, scales_fp16.to(torch.float16).contiguous()


def pack_int4_g128(
    weight: torch.Tensor, *, group_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize and bit-pack 2D weight [N, K] into (qweight_packed [N, K//2], scales [N, K//G])."""
    _w_deq, q_int8, scales_fp16 = quantize_group_int4(weight, group_size=group_size)
    return pack_qint_and_scales(q_int8, scales_fp16)


def unpack_int4_g128(
    qweight_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 128,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact inverse of pack_int4_g128 matching quantize_group_int4 with 0.0 error."""
    n_out, half_k = qweight_packed.shape
    n_in = half_k * 2
    n_groups = n_in // group_size
    if scales.shape != (n_out, n_groups):
        raise ValueError(
            f"scales shape {tuple(scales.shape)} mismatch for ({n_out}, {n_groups})"
        )

    low = (qweight_packed & 0x0F).to(torch.int16) - INT4_OFFSET  # [N, K // 2]
    high = ((qweight_packed >> 4) & 0x0F).to(torch.int16) - INT4_OFFSET  # [N, K // 2]
    q = torch.stack([low, high], dim=-1).view(n_out, n_groups, group_size)
    w = q.to(torch.float32) * scales.to(torch.float32).unsqueeze(-1)
    return w.view(n_out, n_in).to(dtype)


def iter_quantizable_linears(
    model: nn.Module,
) -> Iterator[tuple[str, nn.Module, str, nn.Linear]]:
    """Yield (full_name, parent_module, attr_name, nn.Linear) for hidden 2D projections ONLY.

    Excludes wte, e_flat, 1D norms, and Conv1D parameters strictly.
    """
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in QUANTIZABLE_LINEAR_SUFFIXES:
            continue
        if "." in name:
            parent_name, attr_name = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
        else:
            parent = model
            attr_name = name
        yield name, parent, attr_name, mod


def compute_weight_footprint(
    model: nn.Module, *, group_size: int = 128
) -> dict[str, float]:
    """Compute exact GPU weight memory footprint (bytes & MiB) in FP32, BF16, and W4(g128)."""
    quant_params = 0
    quant_w4_bytes = 0
    non_quant_gpu_params = 0

    quant_ids: set[int] = set()
    for _name, _parent, _attr, lin in iter_quantizable_linears(model):
        n_out, n_in = lin.weight.shape
        quant_params += lin.weight.numel()
        quant_ids.add(id(lin.weight))
        # uint8 packed [N, K//2] + fp16 scales [N, K//group_size]
        quant_w4_bytes += (n_out * (n_in // 2)) + (n_out * (n_in // group_size) * 2)

    for name, p in model.named_parameters():
        if "e_flat" in name.lower():
            continue  # Engram table is offloaded / accounted separately
        if id(p) not in quant_ids:
            non_quant_gpu_params += p.numel()

    total_gpu_params = quant_params + non_quant_gpu_params
    fp32_bytes = total_gpu_params * 4
    bf16_bytes = total_gpu_params * 2
    w4_bf16_nonq_bytes = quant_w4_bytes + non_quant_gpu_params * 2
    w4_fp32_nonq_bytes = quant_w4_bytes + non_quant_gpu_params * 4
    mib = float(1024**2)

    return {
        "total_gpu_params": float(total_gpu_params),
        "quant_params": float(quant_params),
        "non_quant_gpu_params": float(non_quant_gpu_params),
        "fp32_bytes": float(fp32_bytes),
        "fp32_mib": fp32_bytes / mib,
        "bf16_bytes": float(bf16_bytes),
        "bf16_mib": bf16_bytes / mib,
        "w4_g128_bf16_nonq_bytes": float(w4_bf16_nonq_bytes),
        "w4_g128_bf16_nonq_mib": w4_bf16_nonq_bytes / mib,
        "w4_g128_fp32_nonq_bytes": float(w4_fp32_nonq_bytes),
        "w4_g128_fp32_nonq_mib": w4_fp32_nonq_bytes / mib,
        "compression_vs_fp32": fp32_bytes / max(1.0, float(w4_bf16_nonq_bytes)),
        "compression_vs_bf16": bf16_bytes / max(1.0, float(w4_bf16_nonq_bytes)),
    }
