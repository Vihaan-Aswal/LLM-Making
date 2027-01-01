"""Thermal-controlled live GTX 1650 Ti (sm_75) 4-axis hardware profiler (M14).

Enforces strictly --batch_size 1 (never auto [B16]), median of 3 timed runs after warmup,
chunked prefill for L in {512, 2048, 4096, 8192}, explicit GC + empty_cache between arms,
and ASUS TUF thermal/clock telemetry via nvidia-smi.

Refs: ADR-008, ADR-018, docs/05_EXPERIMENTS_EVAL_AND_HARDWARE.md §3.2.
"""

from __future__ import annotations

import gc
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn

from src.model.engram_offload import EngramOffloadTable, GateRQEngramTable
from src.model.layers import KVCache
from src.model.looped import LPTKVCache
from src.quant.gptq import quantize_model


@dataclass(frozen=True)
class GPUTelemetry:
    """Snapshot of live nvidia-smi thermal, clock, power, and memory telemetry."""

    temp_c: float | None
    graphics_clock_mhz: float | None
    mem_clock_mhz: float | None
    power_w: float | None
    mem_used_mib: float | None

    def to_dict(self) -> dict[str, float | None]:
        return asdict(self)


def _parse_float_field(raw: str) -> float | None:
    s = raw.strip()
    if not s or s.upper() in ("[N/A]", "N/A", "[NOT SUPPORTED]", "ERR!"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_nvidia_smi_csv(line: str) -> GPUTelemetry:
    """Parse one CSV line from nvidia-smi thermal/clock/power/memory query."""
    parts = [p.strip() for p in line.strip().split(",")]
    if len(parts) < 5:
        raise ValueError(f"Expected 5 CSV fields from nvidia-smi, got {len(parts)}: {line!r}")
    return GPUTelemetry(
        temp_c=_parse_float_field(parts[0]),
        graphics_clock_mhz=_parse_float_field(parts[1]),
        mem_clock_mhz=_parse_float_field(parts[2]),
        power_w=_parse_float_field(parts[3]),
        mem_used_mib=_parse_float_field(parts[4]),
    )


def query_gpu_telemetry() -> GPUTelemetry | None:
    """Query live nvidia-smi telemetry; returns None if unavailable."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,clocks.current.graphics,clocks.current.memory,"
        "power.draw,memory.used",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5)
        first = out.strip().splitlines()[0]
        return parse_nvidia_smi_csv(first)
    except Exception:
        return None


def wait_for_cooldown(
    cooldown_s: float = 5.0,
    *,
    max_start_temp_c: float | None = 72.0,
    poll_timeout_s: float = 30.0,
) -> GPUTelemetry | None:
    """Sleep cooldown interval and optionally wait until GPU temp <= max_start_temp_c."""
    if cooldown_s > 0:
        time.sleep(cooldown_s)
    tel = query_gpu_telemetry()
    if max_start_temp_c is None or tel is None or tel.temp_c is None:
        return tel
    deadline = time.monotonic() + poll_timeout_s
    while tel.temp_c is not None and tel.temp_c > max_start_temp_c and time.monotonic() < deadline:
        time.sleep(1.0)
        nxt = query_gpu_telemetry()
        if nxt is None:
            break
        tel = nxt
    return tel


def detect_throttling(
    before: GPUTelemetry | None,
    after: GPUTelemetry | None,
    *,
    peak_clock_mhz: float,
    drop_frac: float = 0.15,
) -> bool:
    """Flag thermal throttling if active graphics clock drops > 15% below peak active clock."""
    if peak_clock_mhz < 800.0 or after is None or after.graphics_clock_mhz is None:
        return False
    cur = after.graphics_clock_mhz
    if cur < 800.0:
        return False
    return cur < peak_clock_mhz * (1.0 - drop_frac)


def cleanup_cuda() -> None:
    """Release cached CUDA memory and reset peak statistics cleanly between arms."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def compute_kv_slope_bytes(
    bytes_l1: float, bytes_l2: float, len_1: int, len_2: int
) -> float:
    """Exact empirical KV cache slope: (V(L2) - V(L1)) / (L2 - L1) in bytes/token."""
    if len_2 <= len_1:
        raise ValueError(f"Expected len_2 ({len_2}) > len_1 ({len_1})")
    return (bytes_l2 - bytes_l1) / float(len_2 - len_1)


def arm_param_summary(model: nn.Module) -> dict[str, Any]:
    """Honest Axis-2 parameter breakdown separating GPU params from Host-RAM offloaded tables."""
    bd = model.param_count_breakdown()  # type: ignore[operator]
    gpu_total = int(bd.get("gpu_total", bd["total_unique"]))
    engram_table = int(bd.get("engram_table_params", 0))
    return {
        "gpu_active_params": gpu_total,
        "gpu_total_params": gpu_total,
        "host_ram_offloaded_params": engram_table,
        "gpu_engram_proj_params": int(bd.get("gpu_engram_proj", 0)),
        "total_unique_params": int(bd["total_unique"]),
    }


def _analytic_kv_slope(model: nn.Module, kv_dtype: torch.dtype) -> int:
    cfg = model.config  # type: ignore[attr-defined]
    if getattr(cfg, "is_looped", False):
        return LPTKVCache.analytic_kv_bytes_per_token_slope(cfg, kv_dtype)
    return KVCache.analytic_bytes_per_token(cfg, kv_dtype)


def _analytic_kv_total(model: nn.Module, seq_len: int, kv_dtype: torch.dtype) -> int:
    cfg = model.config  # type: ignore[attr-defined]
    if getattr(cfg, "is_looped", False):
        return LPTKVCache.analytic_total_kv_bytes(cfg, seq_len, kv_dtype)
    return seq_len * KVCache.analytic_bytes_per_token(cfg, kv_dtype)


def prepare_model_for_sm75(
    model_cpu: nn.Module,
    *,
    dtype: torch.dtype = torch.float32,
    quant_w4: bool = False,
    engram_backend: str | None = None,
    device: str | torch.device = "cuda",
) -> tuple[nn.Module, Any | None]:
    """Move a Stage 1 model to sm_75, offloading Engram E_flat to Host RAM / GateRQ (0 B table).

    engram_backend: None | "mapped_uva_fp16" | "pinned_h2d_fp16" | "pinned_h2d_int8" | "gaterq"
    """
    dev = torch.device(device)
    offload_table: Any | None = None
    engram_mod = getattr(model_cpu, "engram", None)

    if engram_mod is not None and engram_backend is not None:
        w_eng = engram_mod.e_flat.weight.detach().cpu()
        if engram_backend == "mapped_uva_fp16":
            offload_table = EngramOffloadTable(
                w_eng, storage_dtype=torch.float16, backend="mapped_uva_triton", device=dev
            )
        elif engram_backend == "pinned_h2d_fp16":
            offload_table = EngramOffloadTable(
                w_eng, storage_dtype=torch.float16, backend="pinned_h2d", device=dev
            )
        elif engram_backend == "pinned_h2d_int8":
            offload_table = EngramOffloadTable(
                w_eng, storage_dtype=torch.int8, backend="pinned_h2d", device=dev
            )
        elif engram_backend == "gaterq":
            offload_table = GateRQEngramTable(w_eng, device=dev)
        else:
            raise ValueError(f"Unsupported engram_backend={engram_backend!r}")
        # Replace E_flat with tiny 1-row placeholder so 0 B of the 134.26M table enters VRAM.
        engram_mod.e_flat = nn.Embedding(1, engram_mod.d_emb)

    if quant_w4:
        q_model, _stats = quantize_model(
            model_cpu.to(device="cpu", dtype=torch.float32),
            method="rtn",
            group_size=128,
            backend="triton_w4",
            in_place=True,
        )
        q_model = q_model.to(device=dev).eval()
        return q_model, offload_table

    model_gpu = model_cpu.to(device=dev, dtype=dtype).eval()
    return model_gpu, offload_table


def _actual_kv_cache_bytes(cache: Any) -> int:
    if isinstance(cache, LPTKVCache):
        total = 0
        for group in (cache.prelude_k, cache.prelude_v, cache.c1_k, cache.c1_v,
                      cache.coda_k, cache.coda_v):
            for t in group:
                total += t.numel() * t.element_size()
        for ring_group in (cache.ring_k, cache.ring_v):
            for loop_list in ring_group:
                for t in loop_list:
                    total += t.numel() * t.element_size()
        return total
    total = 0
    for group in (cache.k_cache, cache.v_cache):
        for t in group:
            total += t.numel() * t.element_size()
    return total


@torch.no_grad()
def _chunked_prefill(
    model: nn.Module,
    tokens: torch.Tensor,
    *,
    kv_cache: Any,
    eng_hist: Any | None,
    chunk_size: int,
    engram_offload: Any | None,
) -> torch.Tensor:
    seq_len = tokens.shape[1]
    device = tokens.device
    has_engram = getattr(model, "engram", None) is not None
    last_logits: torch.Tensor | None = None
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        chunk = tokens[:, start:end]
        pos = torch.arange(start, end, device=device, dtype=torch.int64).unsqueeze(0)
        kwargs: dict[str, Any] = {"pos_id": pos, "kv_cache": kv_cache}
        if has_engram:
            if eng_hist is not None:
                kwargs["engram_history"] = eng_hist
            if engram_offload is not None:
                kwargs["engram_offload"] = engram_offload
        kwargs["logits_to_keep"] = 1
        last_logits, _ = model(chunk, **kwargs)
    assert last_logits is not None
    return last_logits


@torch.no_grad()
def measure_kv_scaling(
    model: nn.Module,
    *,
    lengths: tuple[int, ...] = (512, 2048, 4096, 8192),
    chunk_size: int = 256,
    kv_dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cuda",
    engram_offload: Any | None = None,
) -> dict[str, Any]:
    """Measure live V_peak(L) & empirical KV bytes/token via chunked prefill (--batch_size 1)."""
    dev = torch.device(device)
    has_engram = getattr(model, "engram", None) is not None
    analytic_slope = _analytic_kv_slope(model, kv_dtype)

    points: list[dict[str, Any]] = []
    kv_bytes_by_len: list[tuple[int, int]] = []
    peak_alloc_by_len: list[tuple[int, float]] = []

    for seq_len in lengths:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        kv_cache = model.make_kv_cache(  # type: ignore[operator]
            batch_size=1, max_seq_len=seq_len, dtype=kv_dtype, device=dev
        )
        eng_hist = (
            model.make_engram_history(batch_size=1, dtype=kv_dtype, device=dev)  # type: ignore[operator]
            if has_engram
            else None
        )
        kv_bytes = _actual_kv_cache_bytes(kv_cache)
        tokens = torch.randint(3, 512, (1, seq_len), device=dev, dtype=torch.int64)
        _chunked_prefill(
            model,
            tokens,
            kv_cache=kv_cache,
            eng_hist=eng_hist,
            chunk_size=chunk_size,
            engram_offload=engram_offload,
        )
        torch.cuda.synchronize()

        peak_alloc_b = float(torch.cuda.max_memory_allocated())
        peak_res_b = float(torch.cuda.max_memory_reserved())
        tel = query_gpu_telemetry()
        smi_used_mib = tel.mem_used_mib if tel is not None else None
        peak_alloc_mib = peak_alloc_b / (1024**2)
        v_peak_mib = max(peak_alloc_mib, smi_used_mib or 0.0)

        kv_bytes_by_len.append((seq_len, kv_bytes))
        peak_alloc_by_len.append((seq_len, peak_alloc_b))
        points.append(
            {
                "seq_len": seq_len,
                "actual_kv_bytes": kv_bytes,
                "actual_kv_mib": round(kv_bytes / (1024**2), 3),
                "analytic_kv_bytes": _analytic_kv_total(model, seq_len, kv_dtype),
                "torch_peak_allocated_mib": round(peak_alloc_mib, 2),
                "torch_peak_reserved_mib": round(peak_res_b / (1024**2), 2),
                "nvidia_smi_used_mib": smi_used_mib,
                "v_peak_mib": round(v_peak_mib, 2),
            }
        )
        del kv_cache, eng_hist, tokens
        torch.cuda.empty_cache()

    # Exact KV buffer slope across full (L_min -> L_max) span.
    l1, kv1 = kv_bytes_by_len[0]
    l2, kv2 = kv_bytes_by_len[-1]
    emp_kv_slope = compute_kv_slope_bytes(float(kv1), float(kv2), l1, l2)
    slope_err_pct = 100.0 * (emp_kv_slope - analytic_slope) / max(1.0, float(analytic_slope))

    # Also record peak-allocated slope across (L_min -> L_max) for transparency.
    p_l1, p_b1 = peak_alloc_by_len[0]
    p_l2, p_b2 = peak_alloc_by_len[-1]
    emp_peak_slope = compute_kv_slope_bytes(p_b1, p_b2, p_l1, p_l2)

    return {
        "kv_dtype": str(kv_dtype).replace("torch.", ""),
        "analytic_kv_bytes_per_tok": analytic_slope,
        "empirical_kv_bytes_per_tok": round(emp_kv_slope, 2),
        "empirical_peak_alloc_slope_bytes_per_tok": round(emp_peak_slope, 2),
        "slope_error_pct": round(slope_err_pct, 4),
        "points": points,
    }


@torch.no_grad()
def _run_one_decode(
    model: nn.Module,
    prompt: torch.Tensor,
    *,
    decode_len: int,
    chunk_size: int,
    kv_dtype: torch.dtype,
    engram_offload: Any | None,
    overlap_stream: bool,
    s_comp: torch.cuda.Stream | None,
    s_copy: torch.cuda.Stream | None,
) -> tuple[float, float]:
    """Run one prefill + greedy decode pass, returning (ttft_ms, decode_ms)."""
    dev = prompt.device
    p_len = prompt.shape[1]
    total_cap = p_len + decode_len
    has_engram = getattr(model, "engram", None) is not None

    kv_cache = model.make_kv_cache(  # type: ignore[operator]
        batch_size=1, max_seq_len=total_cap, dtype=kv_dtype, device=dev
    )
    eng_hist = (
        model.make_engram_history(batch_size=1, dtype=kv_dtype, device=dev)  # type: ignore[operator]
        if has_engram
        else None
    )

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_mid = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    ev_s.record()
    logits = _chunked_prefill(
        model,
        prompt,
        kv_cache=kv_cache,
        eng_hist=eng_hist,
        chunk_size=chunk_size,
        engram_offload=engram_offload,
    )
    ev_mid.record()

    next_tok = logits[:, -1:, :].argmax(dim=-1)  # [1, 1]
    use_ovl = overlap_stream and has_engram and engram_offload is not None and s_copy is not None
    eng_ready_ev = torch.cuda.Event() if use_ovl else None
    for step in range(decode_len):
        cur_pos = p_len + step
        pos_t = torch.tensor([[cur_pos]], device=dev, dtype=torch.int64)
        kwargs: dict[str, Any] = {"pos_id": pos_t, "kv_cache": kv_cache, "logits_to_keep": 1}
        if has_engram:
            if eng_hist is not None:
                kwargs["engram_history"] = eng_hist
            if use_ovl:
                # True 2-stream overlap: launch Layer-2 Engram lookup on s_copy BEFORE
                # Prelude Layers 0..1 start on main_stream; Layer 2 waits on eng_ready_ev.
                assert s_copy is not None and eng_ready_ev is not None
                main_stream = torch.cuda.current_stream(dev)
                s_copy.wait_stream(main_stream)
                with torch.cuda.stream(s_copy):
                    flat_idx, v2, v3 = model.engram.compute_ngram_indices(  # type: ignore[union-attr]
                        next_tok, history=eng_hist
                    )
                    e_pre = engram_offload.lookup(
                        flat_idx, stream=s_copy, out_dtype=kv_dtype
                    )
                    eng_ready_ev.record(s_copy)
                e_pre.record_stream(main_stream)
                v2.record_stream(main_stream)
                v3.record_stream(main_stream)
                kwargs["precomputed_e_raw"] = e_pre
                kwargs["precomputed_valid_masks"] = (v2, v3)
                kwargs["engram_ready_event"] = eng_ready_ev
                logits, _ = model(next_tok, **kwargs)
            elif engram_offload is not None:
                kwargs["engram_offload"] = engram_offload
                logits, _ = model(next_tok, **kwargs)
            else:
                logits, _ = model(next_tok, **kwargs)
        else:
            logits, _ = model(next_tok, **kwargs)
        next_tok = logits[:, -1:, :].argmax(dim=-1)

    ev_e.record()
    torch.cuda.synchronize()
    ttft_ms = float(ev_s.elapsed_time(ev_mid))
    decode_ms = float(ev_mid.elapsed_time(ev_e))
    del kv_cache, eng_hist
    return ttft_ms, decode_ms


def measure_batch1_throughput(
    model: nn.Module,
    *,
    prompt_len: int = 512,
    decode_len: int = 256,
    chunk_size: int = 256,
    kv_dtype: torch.dtype = torch.bfloat16,
    runs: int = 3,
    device: str | torch.device = "cuda",
    engram_offload: Any | None = None,
    overlap_stream: bool = False,
) -> dict[str, Any]:
    """Measure median-of-3 batch-1 TTFT (ms) & greedy decode tok/s with thermal telemetry."""
    dev = torch.device(device)
    prompt = torch.randint(3, 512, (1, prompt_len), device=dev, dtype=torch.int64)
    s_comp = torch.cuda.Stream(device=dev) if overlap_stream else None
    s_copy = torch.cuda.Stream(device=dev) if overlap_stream else None

    tel_before = query_gpu_telemetry()

    # 1 untimed warmup pass (absorbs cold Triton autotune / allocator buffers).
    _run_one_decode(
        model,
        prompt,
        decode_len=min(8, decode_len),
        chunk_size=chunk_size,
        kv_dtype=kv_dtype,
        engram_offload=engram_offload,
        overlap_stream=overlap_stream,
        s_comp=s_comp,
        s_copy=s_copy,
    )
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    ttfts: list[float] = []
    decode_tps: list[float] = []
    clocks: list[float] = []
    for _ in range(runs):
        ttft_ms, dec_ms = _run_one_decode(
            model,
            prompt,
            decode_len=decode_len,
            chunk_size=chunk_size,
            kv_dtype=kv_dtype,
            engram_offload=engram_offload,
            overlap_stream=overlap_stream,
            s_comp=s_comp,
            s_copy=s_copy,
        )
        ttfts.append(ttft_ms)
        decode_tps.append(float(decode_len) / max(1e-6, dec_ms / 1000.0))
        t_now = query_gpu_telemetry()
        if t_now is not None and t_now.graphics_clock_mhz is not None:
            clocks.append(t_now.graphics_clock_mhz)

    tel_after = query_gpu_telemetry()
    ttfts.sort()
    decode_tps.sort()
    med_ttft = ttfts[len(ttfts) // 2]
    med_tps = decode_tps[len(decode_tps) // 2]
    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024**2)
    smi_mib = tel_after.mem_used_mib if tel_after is not None else None
    peak_clk = max(clocks) if clocks else 0.0
    throttled = detect_throttling(tel_before, tel_after, peak_clock_mhz=peak_clk)

    return {
        "prompt_len": prompt_len,
        "decode_len": decode_len,
        "runs": runs,
        "ttft_ms": round(med_ttft, 2),
        "decode_tok_per_s": round(med_tps, 2),
        "torch_peak_allocated_mib": round(peak_alloc_mib, 2),
        "nvidia_smi_used_mib": smi_mib,
        "v_peak_mib": round(max(peak_alloc_mib, smi_mib or 0.0), 2),
        "telemetry_before": tel_before.to_dict() if tel_before else None,
        "telemetry_after": tel_after.to_dict() if tel_after else None,
        "throttling_suspected": throttled,
    }
