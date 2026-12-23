"""4 GB Laptop Engram Offload Backends & GateRQ 1-Bit Sign-Plane (M10).

Refs: ADR-006, ADR-018, [P02], GateRQ (arXiv:2610.35985), docs/04 §4.1.
  - Cloud GPU Training: keep E_flat directly in GPU HBM (~2.15 GB incl. AdamW states).
  - 4 GB Laptop Inference: offload E_flat to pinned Host RAM (0 B VRAM for the table):
      * backend="pinned_h2d": vectorized CPU gather into pinned staging + non_blocking H2D
      * backend="mapped_uva_triton": cudaHostAllocMapped + Triton zero-copy gather kernel
  - GateRQEngramTable: 1-bit GPU sign-plane (16.01 MiB for 4,195,708 x 32) + per-row FP16
    scale (8.00 MiB) + INT8 residual refinement plane in pinned Host RAM (0 B VRAM).
"""

from __future__ import annotations

import ctypes
import glob
import importlib.util
import sys
from pathlib import Path
from typing import Literal

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:
    _TRITON_AVAILABLE = False

OffloadBackend = Literal["pinned_h2d", "mapped_uva_triton"]

_CUDA_HOST_ALLOC_MAPPED = 0x02


def _find_cudart_path() -> str:
    spec = importlib.util.find_spec("nvidia.cuda_runtime")
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            hits = sorted(glob.glob(str(Path(loc) / "lib" / "libcudart.so*")))
            if hits:
                return hits[0]
    pattern = str(
        Path(sys.prefix) / "lib" / "python*" / "site-packages" / "nvidia" / "*" / "lib"
        / "libcudart.so*"
    )
    candidates = sorted(glob.glob(pattern))
    return candidates[0] if candidates else "libcudart.so"


def _load_cudart() -> ctypes.CDLL:
    return ctypes.CDLL(_find_cudart_path())


if _TRITON_AVAILABLE:

    @triton.jit
    def _uva_gather_fp16_kernel(
        src_addr: tl.int64,
        idx_ptr,
        dst_ptr,
        n_indices,
        D: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        if pid >= n_indices:
            return
        row_idx = tl.load(idx_ptr + pid).to(tl.int64)
        offs = tl.arange(0, D)
        src_ptr = tl.cast(src_addr, tl.pointer_type(tl.float16))
        vals = tl.load(src_ptr + row_idx * D + offs)
        tl.store(dst_ptr + pid * D + offs, vals)


class EngramOffloadTable:
    """Pinned Host-RAM Engram embedding table (0 B GPU VRAM for E_flat)."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        storage_dtype: torch.dtype = torch.float16,
        backend: OffloadBackend = "pinned_h2d",
        device: str | torch.device = "cuda",
    ) -> None:
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D Engram weight, got {tuple(weight.shape)}")
        if storage_dtype not in (torch.float16, torch.int8):
            raise ValueError(f"Unsupported storage_dtype={storage_dtype}; use fp16 or int8")
        if backend not in ("pinned_h2d", "mapped_uva_triton"):
            raise ValueError(f"Unsupported backend={backend!r}")
        if backend == "mapped_uva_triton" and storage_dtype != torch.float16:
            raise ValueError("mapped_uva_triton currently supports storage_dtype=torch.float16")

        self.num_rows, self.d_emb = weight.shape
        self.storage_dtype = storage_dtype
        self.backend = backend
        self.device = torch.device(device)

        self._cudart: ctypes.CDLL | None = None
        self._uva_host_ptr = ctypes.c_void_p()
        self._uva_dev_ptr = ctypes.c_void_p()
        self._uva_dev_addr = 0
        self._uva_nbytes = 0

        self._host_table: torch.Tensor | None = None
        self._host_scales: torch.Tensor | None = None
        self._staging_cpu: torch.Tensor | None = None
        self._staging_scales_cpu: torch.Tensor | None = None
        self._staging_gpu: torch.Tensor | None = None
        self._staging_scales_gpu: torch.Tensor | None = None

        w_cpu = weight.detach().cpu()

        if backend == "mapped_uva_triton":
            if not _TRITON_AVAILABLE:
                raise RuntimeError("Triton is required for mapped_uva_triton backend")
            if self.device.type != "cuda":
                raise ValueError("mapped_uva_triton requires a CUDA device")
            # Ensure primary CUDA context exists before cudaHostAlloc.
            torch.empty(1, device=self.device)
            w_fp16 = w_cpu.to(torch.float16).contiguous()
            nbytes = w_fp16.numel() * 2
            cudart = _load_cudart()
            host_ptr = ctypes.c_void_p()
            dev_ptr = ctypes.c_void_p()
            rc_alloc = cudart.cudaHostAlloc(
                ctypes.byref(host_ptr),
                ctypes.c_size_t(nbytes),
                ctypes.c_uint(_CUDA_HOST_ALLOC_MAPPED),
            )
            if rc_alloc != 0 or not host_ptr.value:
                raise RuntimeError(f"cudaHostAllocMapped failed (rc={rc_alloc}, nbytes={nbytes})")
            rc_dev = cudart.cudaHostGetDevicePointer(
                ctypes.byref(dev_ptr), host_ptr, ctypes.c_uint(0)
            )
            if rc_dev != 0 or not dev_ptr.value:
                cudart.cudaFreeHost(host_ptr)
                raise RuntimeError(f"cudaHostGetDevicePointer failed (rc={rc_dev})")

            ctypes.memmove(host_ptr.value, w_fp16.data_ptr(), nbytes)
            self._cudart = cudart
            self._uva_host_ptr = host_ptr
            self._uva_dev_ptr = dev_ptr
            self._uva_dev_addr = int(dev_ptr.value)
            self._uva_nbytes = nbytes
        else:
            if storage_dtype == torch.float16:
                pinned = torch.empty((self.num_rows, self.d_emb), dtype=torch.float16,
                                     pin_memory=True)
                pinned.copy_(w_cpu.to(torch.float16))
                self._host_table = pinned
            else:
                # Symmetric per-row INT8 quantization with FP16 scale.
                w_f32 = w_cpu.float()
                max_abs = w_f32.abs().amax(dim=1)  # [N]
                scales = (max_abs / 127.0).clamp(min=1e-8).to(torch.float16)  # [N]
                q = torch.round(w_f32 / scales.float().unsqueeze(1)).clamp(-127, 127).to(torch.int8)
                pinned_q = torch.empty((self.num_rows, self.d_emb), dtype=torch.int8,
                                       pin_memory=True)
                pinned_s = torch.empty((self.num_rows,), dtype=torch.float16, pin_memory=True)
                pinned_q.copy_(q)
                pinned_s.copy_(scales)
                self._host_table = pinned_q
                self._host_scales = pinned_s

    def _ensure_staging(self, n_idx: int) -> None:
        if (
            self._staging_cpu is None
            or self._staging_cpu.shape[0] < n_idx
        ):
            self._staging_cpu = torch.empty(
                (n_idx, self.d_emb), dtype=self.storage_dtype, pin_memory=True
            )
            self._staging_gpu = torch.empty(
                (n_idx, self.d_emb), dtype=self.storage_dtype, device=self.device
            )
            if self.storage_dtype == torch.int8:
                self._staging_scales_cpu = torch.empty(
                    (n_idx,), dtype=torch.float16, pin_memory=True
                )
                self._staging_scales_gpu = torch.empty(
                    (n_idx,), dtype=torch.float16, device=self.device
                )

    def host_ram_bytes(self) -> int:
        if self.backend == "mapped_uva_triton":
            return self._uva_nbytes
        total = 0
        if self._host_table is not None:
            total += self._host_table.numel() * self._host_table.element_size()
        if self._host_scales is not None:
            total += self._host_scales.numel() * self._host_scales.element_size()
        return total

    def vram_bytes(self) -> int:
        """Exact GPU VRAM occupied by E_flat (always 0 B for Host-RAM offload)."""
        return 0

    def lookup(
        self,
        flat_idx: torch.Tensor,
        *,
        stream: torch.cuda.Stream | None = None,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Gather rows for flat_idx [...] -> [..., d_emb] on target device."""
        orig_shape = flat_idx.shape
        n_idx = int(flat_idx.numel())
        # Gate torch.unique dedup strictly to large synchronous prefill (never T=1 or s_copy).
        use_dedup = (n_idx >= 1024) and (stream is None)

        if self.backend == "mapped_uva_triton":
            idx_gpu = flat_idx.to(device=self.device, dtype=torch.int64).reshape(-1).contiguous()
            if use_dedup:
                uniq_idx, inv = torch.unique(idx_gpu, return_inverse=True)
                n_u = int(uniq_idx.numel())
                dst_uniq = torch.empty((n_u, self.d_emb), dtype=torch.float16, device=self.device)
                _uva_gather_fp16_kernel[(n_u,)](
                    self._uva_dev_addr, uniq_idx, dst_uniq, n_u, D=self.d_emb
                )
                dst_fp16 = dst_uniq.index_select(0, inv)
                return dst_fp16.to(out_dtype).view(*orig_shape, self.d_emb)
            dst_fp16 = torch.empty((n_idx, self.d_emb), dtype=torch.float16, device=self.device)
            if stream is not None:
                with torch.cuda.stream(stream):
                    _uva_gather_fp16_kernel[(n_idx,)](
                        self._uva_dev_addr, idx_gpu, dst_fp16, n_idx, D=self.d_emb
                    )
            else:
                _uva_gather_fp16_kernel[(n_idx,)](
                    self._uva_dev_addr, idx_gpu, dst_fp16, n_idx, D=self.d_emb
                )
            return dst_fp16.to(out_dtype).view(*orig_shape, self.d_emb)

        assert self._host_table is not None
        idx_cpu = flat_idx.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        if use_dedup:
            uniq_cpu, inv_cpu = torch.unique(idx_cpu, return_inverse=True)
            n_u = int(uniq_cpu.numel())
            self._ensure_staging(n_u)
            assert self._staging_cpu is not None and self._staging_gpu is not None
            torch.index_select(self._host_table, 0, uniq_cpu, out=self._staging_cpu[:n_u])
            if self.storage_dtype == torch.int8:
                assert (
                    self._host_scales is not None
                    and self._staging_scales_cpu is not None
                    and self._staging_scales_gpu is not None
                )
                torch.index_select(
                    self._host_scales, 0, uniq_cpu, out=self._staging_scales_cpu[:n_u]
                )
            dst = self._staging_gpu[:n_u]
            dst.copy_(self._staging_cpu[:n_u], non_blocking=True)
            if self.storage_dtype == torch.float16:
                gathered = dst.to(out_dtype)
            else:
                dst_s = self._staging_scales_gpu[:n_u]
                dst_s.copy_(self._staging_scales_cpu[:n_u], non_blocking=True)
                gathered = dst.to(out_dtype) * dst_s.to(out_dtype).unsqueeze(1)
            inv_dev = inv_cpu.to(device=self.device, non_blocking=True)
            return gathered.index_select(0, inv_dev).view(*orig_shape, self.d_emb)

        self._ensure_staging(n_idx)
        assert self._staging_cpu is not None and self._staging_gpu is not None

        # Vectorized CPU gather into pre-allocated pinned staging tensor.
        torch.index_select(self._host_table, 0, idx_cpu, out=self._staging_cpu[:n_idx])
        if self.storage_dtype == torch.int8:
            assert (
                self._host_scales is not None
                and self._staging_scales_cpu is not None
                and self._staging_scales_gpu is not None
            )
            torch.index_select(self._host_scales, 0, idx_cpu, out=self._staging_scales_cpu[:n_idx])

        def _copy_and_cast() -> torch.Tensor:
            dst = self._staging_gpu[:n_idx]
            dst.copy_(self._staging_cpu[:n_idx], non_blocking=True)
            if self.storage_dtype == torch.float16:
                return dst.to(out_dtype)
            dst_s = self._staging_scales_gpu[:n_idx]
            dst_s.copy_(self._staging_scales_cpu[:n_idx], non_blocking=True)
            return (dst.to(out_dtype) * dst_s.to(out_dtype).unsqueeze(1))

        if stream is not None and self.device.type == "cuda":
            with torch.cuda.stream(stream):
                out = _copy_and_cast()
        else:
            out = _copy_and_cast()
        return out.view(*orig_shape, self.d_emb)

    def close(self) -> None:
        if self._cudart is not None and self._uva_host_ptr.value:
            self._cudart.cudaFreeHost(self._uva_host_ptr)
            self._uva_host_ptr = ctypes.c_void_p()
            self._uva_dev_ptr = ctypes.c_void_p()
            self._uva_dev_addr = 0
            self._uva_nbytes = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class GateRQEngramTable:
    """GateRQ 1-bit GPU sign-plane + pinned Host-RAM INT8 residual refinement (arXiv:2610.35985).

    For Arm 3 / Arm 4 (4,195,708 x 32):
      - GPU sign-plane: uint8 [4,195,708, 4] = 16,782,832 B (16.01 MiB)
      - GPU per-row FP16 scale: [4,195,708] = 8,391,416 B (8.00 MiB)
      - Total GPU VRAM: 25,174,248 B (24.01 MiB)
      - Host-RAM INT8 residual plane + FP16 scale: 142,654,072 B (136.05 MiB, 0 B VRAM)
    """

    def __init__(self, weight: torch.Tensor, *, device: str | torch.device = "cuda") -> None:
        if weight.ndim != 2 or weight.shape[1] % 8 != 0:
            raise ValueError(
                f"GateRQEngramTable requires 2D weight with d_emb % 8 == 0, "
                f"got {tuple(weight.shape)}"
            )
        self.num_rows, self.d_emb = weight.shape
        self.n_bytes_per_row = self.d_emb // 8
        self.device = torch.device(device)

        w_f32 = weight.detach().cpu().float()
        # 1-bit sign plane: bit = 1 iff val >= 0, else 0.
        signs = (w_f32 >= 0).to(torch.uint8)  # [N, D]
        sign_bits = signs.view(self.num_rows, self.n_bytes_per_row, 8)
        bit_weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)
        packed = (sign_bits * bit_weights).sum(dim=-1).to(torch.uint8)  # [N, D // 8]
        # Per-row optimal L1/MSE magnitude scale = mean(|row|).
        scales_1bit = w_f32.abs().mean(dim=1).to(torch.float16)  # [N]

        self.gpu_sign_plane = packed.to(self.device).contiguous()
        self.gpu_sign_scales = scales_1bit.to(self.device).contiguous()
        self._bit_shifts = torch.arange(8, dtype=torch.uint8, device=self.device)

        # Residual INT8 refinement plane in pinned Host RAM (0 B VRAM).
        recon_sign = (signs.float() * 2.0 - 1.0) * scales_1bit.float().unsqueeze(1)
        residual = w_f32 - recon_sign
        r_max = residual.abs().amax(dim=1)
        r_scale = (r_max / 127.0).clamp(min=1e-8).to(torch.float16)
        r_q = torch.round(residual / r_scale.float().unsqueeze(1)).clamp(-127, 127).to(torch.int8)

        self.host_res_q = torch.empty((self.num_rows, self.d_emb), dtype=torch.int8,
                                      pin_memory=True)
        self.host_res_scale = torch.empty((self.num_rows,), dtype=torch.float16, pin_memory=True)
        self.host_res_q.copy_(r_q)
        self.host_res_scale.copy_(r_scale)

        self._sel_q_cpu: torch.Tensor | None = None
        self._sel_s_cpu: torch.Tensor | None = None
        self._sel_q_gpu: torch.Tensor | None = None
        self._sel_s_gpu: torch.Tensor | None = None

    def _ensure_sel_staging(self, n_idx: int) -> None:
        if self._sel_q_cpu is None or self._sel_q_cpu.shape[0] < n_idx:
            pin = self.device.type == "cuda"
            self._sel_q_cpu = torch.empty((n_idx, self.d_emb), dtype=torch.int8, pin_memory=pin)
            self._sel_s_cpu = torch.empty((n_idx,), dtype=torch.float16, pin_memory=pin)
            self._sel_q_gpu = torch.empty((n_idx, self.d_emb), dtype=torch.int8, device=self.device)
            self._sel_s_gpu = torch.empty((n_idx,), dtype=torch.float16, device=self.device)

    def vram_breakdown(self) -> dict[str, int]:
        sign_bytes = self.gpu_sign_plane.numel() * self.gpu_sign_plane.element_size()
        scale_bytes = self.gpu_sign_scales.numel() * self.gpu_sign_scales.element_size()
        return {
            "sign_plane_bytes": sign_bytes,
            "scale_bytes": scale_bytes,
            "total_vram_bytes": sign_bytes + scale_bytes,
        }

    def host_ram_bytes(self) -> int:
        return (
            self.host_res_q.numel() * self.host_res_q.element_size()
            + self.host_res_scale.numel() * self.host_res_scale.element_size()
        )

    def lookup(
        self,
        flat_idx: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.float32,
        stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Unified offload interface delegating to GPU 1-bit sign-plane lookup."""
        return self.lookup_1bit(flat_idx, out_dtype=out_dtype)

    def lookup_1bit(
        self, flat_idx: torch.Tensor, *, out_dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """Pure GPU 1-bit sign-plane lookup (zero PCIe traffic)."""
        orig_shape = flat_idx.shape
        idx_gpu = flat_idx.to(device=self.device, dtype=torch.int64).reshape(-1)
        packed = self.gpu_sign_plane.index_select(0, idx_gpu)  # [M, D // 8]
        scales = self.gpu_sign_scales.index_select(0, idx_gpu).to(out_dtype)  # [M]
        # Unpack bits -> {-1, +1}.
        bits = ((packed.unsqueeze(-1) >> self._bit_shifts) & 1).reshape(-1, self.d_emb)
        vals = (bits.to(out_dtype) * 2.0 - 1.0) * scales.unsqueeze(1)
        return vals.view(*orig_shape, self.d_emb)

    def lookup_selective(
        self,
        flat_idx: torch.Tensor,
        *,
        alpha_t: torch.Tensor | None = None,
        threshold: float = 0.5,
        out_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """GPU 1-bit lookup with selective Host-RAM INT8 residual refinement.

        Refines only tokens where alpha_t > threshold (or all tokens if alpha_t is None).
        """
        base = self.lookup_1bit(flat_idx, out_dtype=out_dtype)  # [..., d_emb]
        if alpha_t is None:
            idx_cpu = flat_idx.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
            n_idx = int(idx_cpu.numel())
            self._ensure_sel_staging(n_idx)
            assert (
                self._sel_q_cpu is not None
                and self._sel_s_cpu is not None
                and self._sel_q_gpu is not None
                and self._sel_s_gpu is not None
            )
            torch.index_select(self.host_res_q, 0, idx_cpu, out=self._sel_q_cpu[:n_idx])
            torch.index_select(self.host_res_scale, 0, idx_cpu, out=self._sel_s_cpu[:n_idx])
            dst_q = self._sel_q_gpu[:n_idx]
            dst_s = self._sel_s_gpu[:n_idx]
            dst_q.copy_(self._sel_q_cpu[:n_idx], non_blocking=True)
            dst_s.copy_(self._sel_s_cpu[:n_idx], non_blocking=True)
            ref = (dst_q.to(out_dtype) * dst_s.to(out_dtype).unsqueeze(1)).view(
                *flat_idx.shape, self.d_emb
            )
            return base.add_(ref)

        # Selective token mask broadcast across heads (flat_idx: [B, T, 16], alpha_t: [B, T, 1]).
        mask = (alpha_t.squeeze(-1) > threshold)  # [B, T]
        if not bool(mask.any().item()):
            return base
        idx_sel = flat_idx[mask].reshape(-1).detach().to(device="cpu", dtype=torch.int64)
        n_sel = int(idx_sel.numel())
        self._ensure_sel_staging(n_sel)
        assert (
            self._sel_q_cpu is not None
            and self._sel_s_cpu is not None
            and self._sel_q_gpu is not None
            and self._sel_s_gpu is not None
        )
        torch.index_select(self.host_res_q, 0, idx_sel, out=self._sel_q_cpu[:n_sel])
        torch.index_select(self.host_res_scale, 0, idx_sel, out=self._sel_s_cpu[:n_sel])
        dst_q = self._sel_q_gpu[:n_sel]
        dst_s = self._sel_s_gpu[:n_sel]
        dst_q.copy_(self._sel_q_cpu[:n_sel], non_blocking=True)
        dst_s.copy_(self._sel_s_cpu[:n_sel], non_blocking=True)
        ref = (dst_q.to(out_dtype) * dst_s.to(out_dtype).unsqueeze(1)).view(
            -1, flat_idx.shape[-1], self.d_emb
        )
        base[mask] = base[mask] + ref
        return base
