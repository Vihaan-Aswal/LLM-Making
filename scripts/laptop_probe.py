import os, platform, shutil, subprocess, sys

def run_cmd(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT, text=True, timeout=10).strip()
    except Exception as e:
        return f"[unavailable: {e}]"

print("=" * 72)
print("1. SYSTEM, OS, CPU, RAM & DISK (GATE 0 — v2.1)")
print("=" * 72)
is_wsl = "microsoft" in platform.release().lower() or "wsl" in platform.release().lower()
print(f"OS / Kernel  : {platform.system()} {platform.release()} (WSL2={is_wsl})")
print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
print(f"CPU Cores    : {os.cpu_count()} logical threads")
if platform.system() == "Linux":
    cpu_model = run_cmd("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")
    print(f"CPU Model    : {cpu_model}")
    print(f"Memory (WSL) :\n{run_cmd('free -h')}")
disk = shutil.disk_usage(".")
print(f"Disk (cwd)   : Free={disk.free/1e9:.1f} GB / Total={disk.total/1e9:.1f} GB")

print("\n" + "=" * 72)
print("2. TOOLCHAIN & NVIDIA-SMI")
print("=" * 72)
for tool in ["git", "uv", "modal", "nvcc", "ollama", "llama-cli"]:
    p = shutil.which(tool)
    print(f"  {tool:<10}: {p if p else 'not installed'}")
print("\nnvidia-smi:")
print(run_cmd("nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,pcie.link.gen.max,pcie.link.width.max,pcie.link.gen.current,pcie.link.width.current --format=csv"))

print("\n" + "=" * 72)
print("3. PYTORCH, CUDA, SM75 KERNELS, TRITON & COMPUTE BENCH")
print("=" * 72)
import torch
import torch.nn.functional as F

print(f"PyTorch      : {torch.__version__} | CUDA compiled: {torch.version.cuda} | CUDA avail: {torch.cuda.is_available()}")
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
print(f"GPU          : {props.name} | Compute Cap: sm_{props.major}{props.minor} | SMs: {props.multi_processor_count}")
print(f"VRAM (PyTorch): Free={free_b/1e9:.3f} GB / Total={total_b/1e9:.3f} GB | BF16 native={torch.cuda.is_bf16_supported()}")

def bench_cuda(fn, warmup=15, iters=80):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters  # ms

# A. GEMM TFLOP/s
N = 2048
flops = 2 * (N ** 3)
print("\n[GEMM 2048x2048 Throughput]")
for name, dt in [("FP32", torch.float32), ("FP16", torch.float16), ("BF16", torch.bfloat16)]:
    try:
        a = torch.randn(N, N, device=dev, dtype=dt)
        b = torch.randn(N, N, device=dev, dtype=dt)
        ms = bench_cuda(lambda: a @ b, warmup=10, iters=40)
        print(f"  {name}: {ms:6.3f} ms | {(flops / (ms * 1e-3)) / 1e12:5.2f} TFLOP/s")
        del a, b
    except Exception as ex:
        print(f"  {name}: FAILED ({str(ex).splitlines()[0][:80]})")

# B. SDPA Backends on sm_75 (4:1 GQA dims: 12Q/3KV, d_head=64, T=512)
print("\n[SDPA Backends on sm_75 (B=2, Q=12, KV=3 GQA, T=512, D=64, FP16)]")
q = torch.randn(2, 12, 512, 64, device=dev, dtype=torch.float16)
k = torch.randn(2, 3, 512, 64, device=dev, dtype=torch.float16)
v = torch.randn_like(k)
from torch.nn.attention import SDPBackend, sdpa_kernel
for bname, btype in [("FLASH", SDPBackend.FLASH_ATTENTION), ("EFFICIENT", SDPBackend.EFFICIENT_ATTENTION), ("MATH", SDPBackend.MATH)]:
    try:
        with sdpa_kernel(btype):
            ms = bench_cuda(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True), warmup=5, iters=25)
        print(f"  SDPA {bname:<10} (enable_gqa=True): OK ({ms:.3f} ms)")
    except Exception as ex:
        print(f"  SDPA {bname:<10} (enable_gqa=True): UNSUPPORTED ({str(ex).splitlines()[0][:80]})")
del q, k, v

# C. torch.compile / Triton smoke check on sm_75
print("\n[torch.compile / Triton Smoke Check on sm_75]")
try:
    @torch.compile
    def tiny_fn(x):
        return F.silu(x) * x + 1.0
    xt = torch.randn(1024, 768, device=dev, dtype=torch.float16)
    _ = tiny_fn(xt)
    torch.cuda.synchronize()
    print("  torch.compile (Inductor/Triton on sm_75): OK")
    del xt
except Exception as ex:
    print(f"  torch.compile on sm_75: FAILED ({str(ex).splitlines()[0][:100]})")
torch.cuda.empty_cache()

# D. 2-Layer Prelude Compute Window vs Host-RAM Engram PCIe Prefetch
print("\n" + "=" * 72)
print("4. ENGRAM HOST-RAM -> GPU PCIe PREFETCH vs 2-LAYER PRELUDE COMPUTE")
print("=" * 72)
d, d_ff = 768, 2048
layers = [(
    torch.randn(d, d, device=dev, dtype=torch.float16),      # W_Q
    torch.randn(d, 192, device=dev, dtype=torch.float16),    # W_K
    torch.randn(d, 192, device=dev, dtype=torch.float16),    # W_V
    torch.randn(d, d, device=dev, dtype=torch.float16),      # W_O
    torch.randn(d, d_ff, device=dev, dtype=torch.float16),   # W_gate
    torch.randn(d, d_ff, device=dev, dtype=torch.float16),   # W_up
    torch.randn(d_ff, d, device=dev, dtype=torch.float16),   # W_down
) for _ in range(2)]

def run_prelude(x):
    h = x
    for wq, wk, wv, wo, wg, wu, wd in layers:
        h = h + ((h @ wq) @ wo) + (F.silu(h @ wg) * (h @ wu)) @ wd
    return h

for label, T in [("Decode (B=1, T=1)", 1), ("Prefill (B=1, T=1024)", 1024)]:
    x = torch.randn(1, T, d, device=dev, dtype=torch.float16)
    ms_pre = bench_cuda(lambda: run_prelude(x), warmup=15, iters=80)
    print(f"  2-Layer Prelude GEMMs [{label:<21}]: {ms_pre:7.3f} ms ({ms_pre*1000:7.1f} us)")
    del x

print("\n[Pinned Host-RAM -> GPU H2D Transfer (Engram Offload Probe)]")
for label, nbytes in [
    ("Engram Decode exact 1-tok (16x32 FP16 = 1 KB)", 1024),
    ("Engram Decode 12 KB", 12 * 1024),
    ("Engram Decode 64 KB", 64 * 1024),
    ("Engram Prefill 1024-tok (1 MB)", 1024 * 1024),
    ("Engram Prefill 12 MB", 12 * 1024 * 1024),
    ("Bulk PCIe Bandwidth (64 MB)", 64 * 1024 * 1024),
]:
    host_buf = torch.empty(nbytes // 2, dtype=torch.float16, pin_memory=True)
    gpu_buf = torch.empty_like(host_buf, device=dev)
    ms_h2d = bench_cuda(lambda: gpu_buf.copy_(host_buf, non_blocking=True), warmup=15, iters=100)
    gbps = (nbytes / (ms_h2d * 1e-3)) / 1e9
    print(f"  {label:<47}: {ms_h2d:7.4f} ms ({ms_h2d*1000:7.1f} us | {gbps:5.2f} GB/s)")
    del host_buf, gpu_buf

# E. 2-Stream Async Overlap Test (Prelude Prefill T=1024 + 1 MB Exact Engram Prefill Copy)
s_comp, s_copy = torch.cuda.Stream(), torch.cuda.Stream()
x_pre = torch.randn(1, 1024, d, device=dev, dtype=torch.float16)
host_1m = torch.empty(512 * 1024, dtype=torch.float16, pin_memory=True)  # 1 MB exact for 1024 tok x 1KB
gpu_1m = torch.empty_like(host_1m, device=dev)

def serial_run():
    gpu_1m.copy_(host_1m, non_blocking=False)
    _ = run_prelude(x_pre)

def overlap_run():
    with torch.cuda.stream(s_copy):
        gpu_1m.copy_(host_1m, non_blocking=True)
    with torch.cuda.stream(s_comp):
        _ = run_prelude(x_pre)
    torch.cuda.synchronize()

t_ser = bench_cuda(serial_run, warmup=10, iters=40)
t_ovl = bench_cuda(overlap_run, warmup=10, iters=40)
print(f"\n[Overlap Test: 2-Layer Prelude Prefill (T=1024) + 1 MB Exact Engram Copy]")
print(f"  Serial : {t_ser:.3f} ms | Overlapped (2 streams): {t_ovl:.3f} ms | Speedup: {t_ser/t_ovl:.2f}x")

# F. Mapped Pinned Host Memory (UVA Zero-Copy) Check for Engram Inference (M00 / M10)
print("\n[Mapped Pinned Host Memory (UVA Zero-Copy) Check]")
try:
    import ctypes, glob
    candidates = glob.glob("/home/vihaan/tiny-llm-lab/.venv/lib/python*/site-packages/nvidia/*/lib/libcudart.so*")
    cudart = ctypes.CDLL(candidates[0] if candidates else "libcudart.so")
    cudaHostAllocMapped = 0x02
    host_ptr = ctypes.c_void_p()
    dev_ptr = ctypes.c_void_p()
    nbytes_uva = 1024  # exact 1-tok Engram gather (16x32 FP16 = 1 KB)
    rc_alloc = cudart.cudaHostAlloc(ctypes.byref(host_ptr), ctypes.c_size_t(nbytes_uva), ctypes.c_uint(cudaHostAllocMapped))
    rc_dev = cudart.cudaHostGetDevicePointer(ctypes.byref(dev_ptr), host_ptr, ctypes.c_uint(0)) if rc_alloc == 0 else -1
    print(f"  cudaHostAllocMapped (1 KB): rc_alloc={rc_alloc}, rc_getDevPtr={rc_dev}, host=0x{host_ptr.value or 0:x}, dev=0x{dev_ptr.value or 0:x}")
    if rc_alloc == 0 and rc_dev == 0:
        import triton, triton.language as tl
        @triton.jit
        def _uva_read_k(src_ptr, dst_ptr, N: tl.constexpr):
            offs = tl.arange(0, N)
            tl.store(dst_ptr + offs, tl.load(src_ptr + offs))
        dst = torch.empty(nbytes_uva // 2, dtype=torch.float16, device=dev)
        # Try Triton kernel read (requires gcc/build-essential on WSL2)
        src_fake = torch.empty(0, dtype=torch.float16, device=dev)
        class _PtrWrap:
            def __init__(self, p): self._p = p
            def data_ptr(self): return self._p
            @property
            def dtype(self): return torch.float16
        try:
            ms_uva = bench_cuda(lambda: _uva_read_k[(1,)](dev_ptr.value, dst, N=512), warmup=10, iters=100)
            print(f"  Triton UVA 1 KB read      : {ms_uva*1000:7.1f} us")
        except Exception as tex:
            print(f"  Triton UVA read skipped   : {str(tex).splitlines()[0][:90]}")
        del dst
    if host_ptr.value:
        cudart.cudaFreeHost(host_ptr)
except Exception as ex:
    print(f"  UVA check failed          : {str(ex).splitlines()[0][:100]}")
print("=" * 72)
