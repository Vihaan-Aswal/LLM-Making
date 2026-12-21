"""Unit & local GTX 1650 Ti (sm_75) tests for M14 thermal-controlled profiler."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from src.eval import (
    compute_kv_slope_bytes,
    detect_throttling,
    parse_nvidia_smi_csv,
    query_gpu_telemetry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.cpu
def test_profiler_csv_parser_and_kv_slope_math() -> None:
    tel = parse_nvidia_smi_csv("56, 1485, 6001, 41.25, 1024")
    assert tel.temp_c == 56.0
    assert tel.graphics_clock_mhz == 1485.0
    assert tel.mem_clock_mhz == 6001.0
    assert tel.power_w == pytest.approx(41.25)
    assert tel.mem_used_mib == 1024.0

    tel_na = parse_nvidia_smi_csv("48, 300, 405, [N/A], 231")
    assert tel_na.temp_c == 48.0
    assert tel_na.power_w is None
    assert tel_na.mem_used_mib == 231.0

    # Exact KV slope math: Dense 12,288 B/tok, Loop-LPT 6,144 B/tok.
    assert compute_kv_slope_bytes(512 * 12_288, 8192 * 12_288, 512, 8192) == pytest.approx(12_288.0)
    assert compute_kv_slope_bytes(
        512 * 6_144 + 786_432, 8192 * 6_144 + 786_432, 512, 8192
    ) == pytest.approx(6_144.0)

    # Throttling detection: > 15% drop triggers; idle P8 300 MHz ignored.
    assert detect_throttling(tel, parse_nvidia_smi_csv("78, 1100, 6001, 30, 1024"),
                             peak_clock_mhz=1485.0) is True
    assert detect_throttling(tel, parse_nvidia_smi_csv("65, 1400, 6001, 40, 1024"),
                             peak_clock_mhz=1485.0) is False
    assert detect_throttling(tel_na, tel_na, peak_clock_mhz=300.0) is False


@pytest.mark.sm75
def test_profiler_toy_smoke_sm75(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    tel = query_gpu_telemetry()
    assert tel is not None
    assert tel.temp_c is not None and tel.mem_used_mib is not None

    from scripts.profile_sm75 import run_toy_smoke

    out = tmp_path / "m14_toy_smoke.json"
    report = run_toy_smoke(out)
    assert report["weights_status"] == "arch_profile_untrained_init"
    assert report["batch_size"] == 1
    assert len(report["entries"]) == 2
    for entry in report["entries"]:
        tp = entry["throughput"]
        kv = entry["kv_scaling"]
        assert math.isfinite(tp["ttft_ms"]) and tp["ttft_ms"] > 0.0
        assert math.isfinite(tp["decode_tok_per_s"]) and tp["decode_tok_per_s"] > 0.0
        assert tp["v_peak_mib"] <= 3.5 * 1024
        assert kv["empirical_kv_bytes_per_tok"] == pytest.approx(
            kv["analytic_kv_bytes_per_tok"], rel=0.01
        )


@pytest.mark.sm75
def test_overlap_stream_single_lookup_and_parity_sm75() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    from src.eval.profiler_sm75 import _run_one_decode
    from src.model import LoopedTransformerLM, toy_hero_config
    from src.model.engram_offload import EngramOffloadTable

    torch.manual_seed(0)
    dev = torch.device("cuda")
    model = LoopedTransformerLM(toy_hero_config("loop_mup")).to(device=dev, dtype=torch.float32)
    model.eval()
    assert model.engram is not None

    base_offload = EngramOffloadTable(
        model.engram.e_flat.weight.detach().cpu(),
        storage_dtype=torch.float16,
        backend="mapped_uva_triton",
        device=dev,
    )

    class _CountingOffload:
        def __init__(self, inner: EngramOffloadTable) -> None:
            self.inner = inner
            self.calls = 0

        def lookup(self, *args, **kwargs):
            self.calls += 1
            return self.inner.lookup(*args, **kwargs)

    prompt_len = 16
    decode_len = 5
    prompt = torch.randint(3, 256, (1, prompt_len), device=dev, dtype=torch.int64)
    n_prefill_chunks = (prompt_len + 15) // 16

    try:
        # 1. Verify overlap_stream=True calls offload.lookup EXACTLY once per step.
        counter_ovl = _CountingOffload(base_offload)
        s_comp = torch.cuda.Stream(device=dev)
        s_copy = torch.cuda.Stream(device=dev)
        _run_one_decode(
            model,
            prompt,
            decode_len=decode_len,
            chunk_size=16,
            kv_dtype=torch.float32,
            engram_offload=counter_ovl,
            overlap_stream=True,
            s_comp=s_comp,
            s_copy=s_copy,
        )
        expected_calls = n_prefill_chunks + decode_len
        assert counter_ovl.calls == expected_calls, (
            f"Expected {expected_calls} lookups (1/step), got {counter_ovl.calls}"
        )

        # 2. Verify exact logits parity: overlap_stream=True vs overlap_stream=False.
        tok = torch.randint(3, 256, (1, 1), device=dev, dtype=torch.int64)
        pos = torch.tensor([[0]], device=dev, dtype=torch.int64)

        kv_ser = model.make_kv_cache(batch_size=1, max_seq_len=8, dtype=torch.float32, device=dev)
        eh_ser = model.make_engram_history(batch_size=1, dtype=torch.float32, device=dev)
        with torch.no_grad():
            logits_ser, _ = model(
                tok,
                pos_id=pos,
                kv_cache=kv_ser,
                engram_history=eh_ser,
                engram_offload=base_offload,
                logits_to_keep=1,
            )

        kv_ovl = model.make_kv_cache(batch_size=1, max_seq_len=8, dtype=torch.float32, device=dev)
        eh_ovl = model.make_engram_history(batch_size=1, dtype=torch.float32, device=dev)
        ev = torch.cuda.Event()
        main_stream = torch.cuda.current_stream(dev)
        counter_step = _CountingOffload(base_offload)
        with torch.no_grad():
            s_copy.wait_stream(main_stream)
            with torch.cuda.stream(s_copy):
                flat_idx, _v2, _v3 = model.engram.compute_ngram_indices(tok, history=eh_ovl)
                e_pre = counter_step.lookup(flat_idx, stream=s_copy, out_dtype=torch.float32)
                ev.record(s_copy)
            e_pre.record_stream(main_stream)
            logits_ovl, _ = model(
                tok,
                pos_id=pos,
                kv_cache=kv_ovl,
                engram_history=eh_ovl,
                precomputed_e_raw=e_pre,
                engram_ready_event=ev,
                logits_to_keep=1,
            )
        torch.cuda.synchronize()
        assert counter_step.calls == 1
        max_diff = float((logits_ser - logits_ovl).abs().max().item())
        assert max_diff < 1e-5, f"Overlap vs serial logits mismatch: {max_diff:.3e}"
    finally:
        base_offload.close()
