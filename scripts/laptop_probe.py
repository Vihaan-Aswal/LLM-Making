"""Local GTX 1650 Ti (sm_75) Gate 0 hardware, SDPA, PCIe, and Triton UVA probe."""

from __future__ import annotations

import ctypes
import glob
import os
import platform
import shutil
import subprocess
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def run_cmd(cmd: str) -> str:
    try:
        out = subprocess.check_output(
            cmd, shell=True, stderr=subprocess.STDOUT, text=True, timeout=10
        )
        return out.strip()
    except Exception as e:
        return f"[unavailable: {e}]"


def bench_cuda(fn, warmup: int = 15, iters: int = 80) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters  # ms


def bench_cuda_stats(fn, warmup: int = 15, iters: int = 200) -> tuple[float, float, float]:
    """Return (mean_ms, median_ms, p95_ms) via per-iteration CUDA Events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e))
    samples.sort()
    mean_ms = sum(samples) / len(samples)
    median_ms = samples[len(samples) // 2]
    p95_ms = samples[int(0.95 * (len(samples) - 1))]
    return mean_ms, median_ms, p95_ms


def main() -> None:
    print("=" * 72)
    print("1. SYSTEM, OS, CPU, RAM & DISK (GATE 0 — v2.1)")
    print("=" * 72)
    rel = platform.release().lower()
    is_wsl = "microsoft" in rel or "wsl" in rel
    print(f"OS / Kernel  : {platform.system()} {platform.release()} (WSL2={is_wsl})")
    print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
    print(f"CPU Cores    : {os.cpu_count()} logical threads")
    if platform.system() == "Linux":
        cpu_model = run_cmd("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")
        print(f"CPU Model    : {cpu_model}")
        print(f"Memory (WSL) :\n{run_cmd('free -h')}")
    disk = shutil.disk_usage(".")
    print(f"Disk (cwd)   : Free={disk.free / 1e9:.1f} GB / Total={disk.total / 1e9:.1f} GB")

    print("\n" + "=" * 72)
    print("2. TOOLCHAIN & NVIDIA-SMI")
    print("=" * 72)
    for tool in ["git", "uv", "modal", "nvcc", "ollama", "llama-cli"]:
        p = shutil.which(tool)
        print(f"  {tool:<10}: {p if p else 'not installed'}")
    print("\nnvidia-smi:")
    query = (
        "name,driver_version,memory.total,memory.free,"
        "pcie.link.gen.max,pcie.link.width.max,pcie.link.gen.current,pcie.link.width.current"
    )
    print(run_cmd(f"nvidia-smi --query-gpu={query} --format=csv"))

    print("\n" + "=" * 72)
    print("3. PYTORCH, CUDA, SM75 KERNELS, TRITON & COMPUTE BENCH")
    print("=" * 72)
    print(
        f"PyTorch      : {torch.__version__} | CUDA compiled: {torch.version.cuda} "
        f"| CUDA avail: {torch.cuda.is_available()}"
    )
    for mod in ["triton", "flash_attn", "fla", "lm_eval", "pytest"]:
        try:
            m = __import__(mod)
            print(f"  pkg {mod:<13}: installed ({getattr(m, '__version__', 'ok')})")
        except Exception:
            print(f"  pkg {mod:<13}: not installed")

    if not torch.cuda.is_available():
        print("FATAL: CUDA not available in PyTorch!")
        sys.exit(1)

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(
        f"GPU          : {props.name} | Compute Cap: sm_{props.major}{props.minor} "
        f"| SMs: {props.multi_processor_count}"
    )
    print(
        f"VRAM (PyTorch): Free={free_b / 1e9:.3f} GB / Total={total_b / 1e9:.3f} GB "
        f"| BF16 native={torch.cuda.is_bf16_supported()}"
    )

    # A. GEMM TFLOP/s
    n = 2048
    flops = 2 * (n**3)
    print("\n[GEMM 2048x2048 Throughput]")
    for name, dt in [("FP32", torch.float32), ("FP16", torch.float16), ("BF16", torch.bfloat16)]:
        try:
            a = torch.randn(n, n, device=dev, dtype=dt)
            b = torch.randn(n, n, device=dev, dtype=dt)
            ms = bench_cuda(lambda a=a, b=b: a @ b, warmup=10, iters=40)
            print(f"  {name}: {ms:6.3f} ms | {(flops / (ms * 1e-3)) / 1e12:5.2f} TFLOP/s")
            del a, b
        except Exception as ex:
            print(f"  {name}: FAILED ({str(ex).splitlines()[0][:80]})")

    # B. SDPA Backends on sm_75 (4:1 GQA dims: 12Q/3KV, d_head=64, T=512) across FP16, BF16, FP32
    backends = [
        ("FLASH", SDPBackend.FLASH_ATTENTION),
        ("EFFICIENT", SDPBackend.EFFICIENT_ATTENTION),
        ("MATH", SDPBackend.MATH),
    ]
    for dname, dt in [("FP16", torch.float16), ("BF16", torch.bfloat16), ("FP32", torch.float32)]:
        print(f"\n[SDPA Backends on sm_75 (B=2, Q=12, KV=3 GQA, T=512, D=64, {dname})]")
        q = torch.randn(2, 12, 512, 64, device=dev, dtype=dt)
        k = torch.randn(2, 3, 512, 64, device=dev, dtype=dt)
        v = torch.randn_like(k)
        for bname, btype in backends:
            try:
                with sdpa_kernel(btype):
                    ms = bench_cuda(
                        lambda q=q, k=k, v=v: F.scaled_dot_product_attention(
                            q, k, v, is_causal=True, enable_gqa=True
                        ),
                        warmup=5,
                        iters=25,
                    )
                print(f"  SDPA {bname:<10} (enable_gqa=True): OK ({ms:.3f} ms)")
            except Exception as ex:
                msg = str(ex).splitlines()[0][:80]
                print(f"  SDPA {bname:<10} (enable_gqa=True): UNSUPPORTED ({msg})")
        del q, k, v

    # C. torch.compile / Triton smoke check on sm_75
    print("\n[torch.compile / Triton Smoke Check on sm_75]")
    try:

        @torch.compile
        def tiny_fn(x: torch.Tensor) -> torch.Tensor:
            return F.silu(x) * x + 1.0

        xt = torch.randn(1024, 768, device=dev, dtype=torch.float32)
        eager_out = F.silu(xt) * xt + 1.0
        comp_out = tiny_fn(xt)
        torch.cuda.synchronize()
        max_diff = (comp_out - eager_out).abs().max().item()
        print(f"  torch.compile (Inductor/Triton on sm_75, FP32): OK (max_diff={max_diff:.2e})")
        del xt, eager_out, comp_out
    except Exception as ex:
        print(f"  torch.compile on sm_75: FAILED ({str(ex).splitlines()[0][:100]})")
    torch.cuda.empty_cache()

    # D. 2-Layer Prelude Compute Window vs Host-RAM Engram PCIe Prefetch
    print("\n" + "=" * 72)
    print("4. ENGRAM HOST-RAM -> GPU PCIe PREFETCH vs 2-LAYER PRELUDE COMPUTE")
    print("=" * 72)
    d, d_ff = 768, 2048
    layers = [
        (
            torch.randn(d, d, device=dev, dtype=torch.float16),  # W_Q
            torch.randn(d, 192, device=dev, dtype=torch.float16),  # W_K
            torch.randn(d, 192, device=dev, dtype=torch.float16),  # W_V
            torch.randn(d, d, device=dev, dtype=torch.float16),  # W_O
            torch.randn(d, d_ff, device=dev, dtype=torch.float16),  # W_gate
            torch.randn(d, d_ff, device=dev, dtype=torch.float16),  # W_up
            torch.randn(d_ff, d, device=dev, dtype=torch.float16),  # W_down
        )
        for _ in range(2)
    ]

    def run_prelude(x: torch.Tensor) -> torch.Tensor:
        h = x
        for wq, _wk, _wv, wo, wg, wu, wd in layers:
            h = h + ((h @ wq) @ wo) + (F.silu(h @ wg) * (h @ wu)) @ wd
        return h

    for label, seq_len in [("Decode (B=1, T=1)", 1), ("Prefill (B=1, T=1024)", 1024)]:
        x = torch.randn(1, seq_len, d, device=dev, dtype=torch.float16)
        ms_pre = bench_cuda(lambda x=x: run_prelude(x), warmup=15, iters=80)
        print(f"  2-Layer Prelude GEMMs [{label:<21}]: {ms_pre:7.3f} ms ({ms_pre * 1000:7.1f} us)")
        del x

    print("\n[Pinned Host-RAM -> GPU H2D Transfer (Engram Offload Probe)]")
    sizes = [
        ("Engram Decode exact 1-tok (16x32 FP16 = 1 KB)", 1024),
        ("Engram Decode 12 KB", 12 * 1024),
        ("Engram Decode 64 KB", 64 * 1024),
        ("Engram Prefill 1024-tok (1 MB)", 1024 * 1024),
        ("Engram Prefill 12 MB", 12 * 1024 * 1024),
        ("Bulk PCIe Bandwidth (64 MB)", 64 * 1024 * 1024),
    ]
    h2d_1k_us = 0.0
    for label, nbytes in sizes:
        host_buf = torch.empty(nbytes // 2, dtype=torch.float16, pin_memory=True)
        gpu_buf = torch.empty_like(host_buf, device=dev)
        ms_h2d = bench_cuda(
            lambda g=gpu_buf, h=host_buf: g.copy_(h, non_blocking=True),
            warmup=15,
            iters=100,
        )
        if nbytes == 1024:
            h2d_1k_us = ms_h2d * 1000
        gbps = (nbytes / (ms_h2d * 1e-3)) / 1e9
        print(f"  {label:<47}: {ms_h2d:7.4f} ms ({ms_h2d * 1000:7.1f} us | {gbps:5.2f} GB/s)")
        del host_buf, gpu_buf

    # E. 2-Stream Async Overlap Test (Prelude Prefill T=1024 + 1 MB Exact Engram Prefill Copy)
    s_comp, s_copy = torch.cuda.Stream(), torch.cuda.Stream()
    x_pre = torch.randn(1, 1024, d, device=dev, dtype=torch.float16)
    host_1m = torch.empty(512 * 1024, dtype=torch.float16, pin_memory=True)
    gpu_1m = torch.empty_like(host_1m, device=dev)

    def serial_run() -> None:
        gpu_1m.copy_(host_1m, non_blocking=False)
        _ = run_prelude(x_pre)

    def overlap_run() -> None:
        with torch.cuda.stream(s_copy):
            gpu_1m.copy_(host_1m, non_blocking=True)
        with torch.cuda.stream(s_comp):
            _ = run_prelude(x_pre)
        torch.cuda.synchronize()

    t_ser = bench_cuda(serial_run, warmup=10, iters=40)
    t_ovl = bench_cuda(overlap_run, warmup=10, iters=40)
    print("\n[Overlap Test: 2-Layer Prelude Prefill (T=1024) + 1 MB Exact Engram Copy]")
    print(
        f"  Serial : {t_ser:.3f} ms | Overlapped (2 streams): {t_ovl:.3f} ms "
        f"| Speedup: {t_ser / t_ovl:.2f}x"
    )

    # F. Mapped Pinned Host Memory (UVA Zero-Copy) Check for Engram Inference (M00 / M10)
    print("\n[Mapped Pinned Host Memory (UVA Zero-Copy) Check]")
    try:
        pattern = (
            "/home/vihaan/tiny-llm-lab/.venv/lib/python*/site-packages/"
            "nvidia/*/lib/libcudart.so*"
        )
        candidates = glob.glob(pattern)
        cudart = ctypes.CDLL(candidates[0] if candidates else "libcudart.so")
        cuda_host_alloc_mapped = 0x02
        host_ptr = ctypes.c_void_p()
        dev_ptr = ctypes.c_void_p()
        nbytes_uva = 1024  # exact 1-tok Engram gather (16x32 FP16 = 1 KB)
        rc_alloc = cudart.cudaHostAlloc(
            ctypes.byref(host_ptr),
            ctypes.c_size_t(nbytes_uva),
            ctypes.c_uint(cuda_host_alloc_mapped),
        )
        rc_dev = (
            cudart.cudaHostGetDevicePointer(ctypes.byref(dev_ptr), host_ptr, ctypes.c_uint(0))
            if rc_alloc == 0
            else -1
        )
        print(
            f"  cudaHostAllocMapped (1 KB): rc_alloc={rc_alloc}, rc_getDevPtr={rc_dev}, "
            f"host=0x{host_ptr.value or 0:x}, dev=0x{dev_ptr.value or 0:x}"
        )
        if rc_alloc == 0 and rc_dev == 0:
            import triton
            import triton.language as tl

            host_arr = (ctypes.c_uint16 * (nbytes_uva // 2)).from_address(host_ptr.value)
            for idx in range(nbytes_uva // 2):
                host_arr[idx] = 0x3C00  # FP16 1.0

            @triton.jit
            def _uva_read_k(src_addr: tl.int64, dst_ptr, num_elems: tl.constexpr):
                src_ptr = tl.cast(src_addr, tl.pointer_type(tl.float16))
                offs = tl.arange(0, num_elems)
                tl.store(dst_ptr + offs, tl.load(src_ptr + offs))

            dst = torch.empty(nbytes_uva // 2, dtype=torch.float16, device=dev)
            addr_int = int(dev_ptr.value)
            try:
                _uva_read_k[(1,)](addr_int, dst, num_elems=512)
                torch.cuda.synchronize()
                ok_val = bool(torch.all(dst == 1.0).item())
                mean_ms, med_ms, p95_ms = bench_cuda_stats(
                    lambda: _uva_read_k[(1,)](addr_int, dst, num_elems=512),
                    warmup=15,
                    iters=200,
                )
                med_us = med_ms * 1000
                p95_us = p95_ms * 1000
                mean_us = mean_ms * 1000
                vs_h2d = f"{h2d_1k_us / med_us:.2f}x faster" if med_us > 0 and h2d_1k_us else "n/a"
                print(
                    f"  Triton UVA 1 KB read      : median={med_us:5.1f} us | p95={p95_us:5.1f} us "
                    f"| mean={mean_us:5.1f} us | correct={ok_val}"
                )
                print(
                    f"  vs Pinned H2D 1 KB ({h2d_1k_us:.1f} us): {vs_h2d} "
                    f"(delta={med_us - h2d_1k_us:+.1f} us)"
                )
            except Exception as tex:
                print(f"  Triton UVA read skipped   : {str(tex).splitlines()[0][:110]}")
            del dst
        if host_ptr.value:
            cudart.cudaFreeHost(host_ptr)
    except Exception as ex:
        print(f"  UVA check failed          : {str(ex).splitlines()[0][:100]}")
    print("=" * 72)


if __name__ == "__main__":
    main()
