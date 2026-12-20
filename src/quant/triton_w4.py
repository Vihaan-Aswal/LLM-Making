"""sm_75-Native Packed-INT4 (g128) Triton W4A32/W4A16 GEMV Kernel (M12).

NO Marlin (sm_80+ only, banned per ADR-018).
Accumulates strictly in FP32 so batch-1 decode flies on Turing GTX 1650 Ti (sm_75)
without touching its slow FP16 GEMM path (0.43 TFLOP/s).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.quant.int4 import pack_int4_g128, unpack_int4_g128

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_N": 16}, num_warps=2),
            triton.Config({"BLOCK_N": 32}, num_warps=4),
            triton.Config({"BLOCK_N": 64}, num_warps=4),
        ],
        key=["N", "K"],
    )
    @triton.jit
    def _w4_gemv_kernel(
        x_ptr,
        qw_ptr,
        scale_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_om,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        if pid_m >= M:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # [BLOCK_N]
        mask_n = offs_n < N

        half_g: tl.constexpr = GROUP_SIZE // 2
        n_groups = K // GROUP_SIZE
        half_k = K // 2

        offs_hg = tl.arange(0, half_g)  # [HALF_G]
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        x_row = x_ptr + pid_m * stride_xm
        for g in range(0, n_groups):
            k_base = g * GROUP_SIZE
            x_even = tl.load(x_row + k_base + offs_hg * 2).to(tl.float32)  # [HALF_G]
            x_odd = tl.load(x_row + k_base + offs_hg * 2 + 1).to(tl.float32)  # [HALF_G]

            qw_ptrs = qw_ptr + offs_n[:, None] * half_k + (g * half_g + offs_hg[None, :])
            packed = tl.load(qw_ptrs, mask=mask_n[:, None], other=8)  # [BLOCK_N, HALF_G]
            w_even = (packed & 0x0F).to(tl.float32) - 8.0
            w_odd = ((packed >> 4) & 0x0F).to(tl.float32) - 8.0

            sc = tl.load(scale_ptr + offs_n * n_groups + g, mask=mask_n, other=0.0).to(tl.float32)
            dot_g = tl.sum(w_even * x_even[None, :] + w_odd * x_odd[None, :], axis=1)
            acc += dot_g * sc

        tl.store(out_ptr + pid_m * stride_om + offs_n, acc, mask=mask_n)


def w4_gemv_triton(
    x: torch.Tensor,
    qweight_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 128,
) -> torch.Tensor:
    """Run sm_75-native packed-INT4 (g128) GEMV with FP32 accumulation."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for w4_gemv_triton")
    orig_shape = x.shape
    k = orig_shape[-1]
    n = qweight_packed.shape[0]
    x_2d = x.reshape(-1, k).contiguous()
    m = x_2d.shape[0]

    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    def grid(meta: dict[str, int]) -> tuple[int, int]:
        return (triton.cdiv(n, meta["BLOCK_N"]), m)
    _w4_gemv_kernel[grid](
        x_2d,
        qweight_packed,
        scales,
        out,
        m,
        n,
        k,
        x_2d.stride(0),
        out.stride(0),
        GROUP_SIZE=group_size,
    )
    return out.to(x.dtype).view(*orig_shape[:-1], n)


class TritonW4Linear(nn.Module):
    """Packed-INT4 (g128) linear layer using Triton W4 GEMV for small-M CUDA decode."""

    def __init__(
        self,
        qweight_packed: torch.Tensor,
        scales: torch.Tensor,
        *,
        group_size: int = 128,
    ) -> None:
        super().__init__()
        self.out_features = qweight_packed.shape[0]
        self.in_features = qweight_packed.shape[1] * 2
        self.group_size = group_size
        self.register_buffer("qweight_packed", qweight_packed.contiguous())
        self.register_buffer("scales", scales.to(torch.float16).contiguous())

    @classmethod
    def from_packed(
        cls,
        qweight_packed: torch.Tensor,
        scales: torch.Tensor,
        *,
        group_size: int = 128,
    ) -> TritonW4Linear:
        return cls(qweight_packed, scales, group_size=group_size)

    @classmethod
    def from_linear(cls, linear: nn.Linear, *, group_size: int = 128) -> TritonW4Linear:
        qw, sc = pack_int4_g128(linear.weight.detach(), group_size=group_size)
        return cls(qw.to(linear.weight.device), sc.to(linear.weight.device), group_size=group_size)

    def weight_bytes(self) -> int:
        return (
            self.qweight_packed.numel() * self.qweight_packed.element_size()
            + self.scales.numel() * self.scales.element_size()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m = int(x.numel() // x.shape[-1])
        if _TRITON_AVAILABLE and x.is_cuda and m <= 8:
            return w4_gemv_triton(
                x, self.qweight_packed, self.scales, group_size=self.group_size
            )
        w = unpack_int4_g128(
            self.qweight_packed, self.scales, group_size=self.group_size, dtype=x.dtype
        )
        return F.linear(x, w)
