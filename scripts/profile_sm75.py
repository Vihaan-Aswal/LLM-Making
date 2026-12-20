"""Live GTX 1650 Ti (sm_75) Thermal-Controlled 4-Axis Hardware Profiler CLI (M14).

Modes:
  --all-arms:   Profiles full-scale Arm 0/1 (111.70M), Arm 2 (62.14M), Arm 3
                (112.49M + 134.26M), and Arm 4 Hero (62.93M + 134.26M) at
                --batch_size 1 (median of 3 runs) across FP32, BF16 (with BF16
                KV scaling L in {512, 2048, 4096, 8192}), TritonW4 (g128), and
                Engram offload backends (mapped_uva_fp16 serial/overlap,
                pinned_h2d_fp16, pinned_h2d_int8, GateRQ).
  --toy-smoke:  Fast local smoke profile of toy_12m & toy_hero.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from src.eval.profiler_sm75 import (
    arm_param_summary,
    cleanup_cuda,
    measure_batch1_throughput,
    measure_kv_scaling,
    prepare_model_for_sm75,
    query_gpu_telemetry,
    wait_for_cooldown,
)
from src.model import (
    DenseTransformerLM,
    LoopedTransformerLM,
    arm0_dense_config,
    arm2_loop_config,
    arm3_dense_engram_config,
    arm4_hero_config,
    toy_12m_config,
    toy_hero_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _close_offload(offload: Any | None) -> None:
    if offload is not None and hasattr(offload, "close"):
        offload.close()


def _profile_arm_mode(
    arm_label: str,
    model_builder,
    *,
    dtype_label: str,
    dtype: torch.dtype,
    quant_w4: bool,
    engram_backend: str | None,
    overlap_stream: bool,
    kv_lengths: tuple[int, ...] | None,
    prompt_len: int,
    decode_len: int,
    chunk_size: int,
    cooldown_s: float,
    max_start_temp_c: float | None,
) -> dict[str, Any]:
    cleanup_cuda()
    wait_for_cooldown(cooldown_s, max_start_temp_c=max_start_temp_c)

    model_cpu = model_builder()
    params = arm_param_summary(model_cpu)
    kv_dtype = torch.bfloat16 if dtype == torch.bfloat16 else torch.float32
    model_gpu, offload = prepare_model_for_sm75(
        model_cpu,
        dtype=dtype,
        quant_w4=quant_w4,
        engram_backend=engram_backend,
        device="cuda",
    )
    del model_cpu

    res: dict[str, Any] = {
        "arm": arm_label,
        "mode": dtype_label,
        "engram_backend": engram_backend,
        "overlap_stream": overlap_stream,
        "params": params,
    }
    if offload is not None and hasattr(offload, "host_ram_bytes"):
        res["engram_host_ram_mib"] = round(offload.host_ram_bytes() / (1024**2), 2)
    if offload is not None and hasattr(offload, "vram_breakdown"):
        vb = offload.vram_breakdown()
        res["gaterq_vram_mib"] = round(vb["total_vram_bytes"] / (1024**2), 2)

    if kv_lengths is not None:
        res["kv_scaling"] = measure_kv_scaling(
            model_gpu,
            lengths=kv_lengths,
            chunk_size=chunk_size,
            kv_dtype=kv_dtype,
            device="cuda",
            engram_offload=offload,
        )

    tp = measure_batch1_throughput(
        model_gpu,
        prompt_len=prompt_len,
        decode_len=decode_len,
        chunk_size=chunk_size,
        kv_dtype=kv_dtype,
        runs=3,
        device="cuda",
        engram_offload=offload,
        overlap_stream=overlap_stream,
    )
    res["throughput"] = tp

    tel_after = tp.get("telemetry_after") or {}
    kv_str = ""
    if kv_lengths is not None:
        kv = res["kv_scaling"]
        kv_str = (
            f" | KV={kv['empirical_kv_bytes_per_tok']:.0f}/{kv['analytic_kv_bytes_per_tok']} B/tok"
            f" (err={kv['slope_error_pct']:.2f}%)"
        )
    print(
        f"[M14 {arm_label:<10} | {dtype_label:<18}] "
        f"TTFT={tp['ttft_ms']:6.1f} ms | dec={tp['decode_tok_per_s']:5.2f} tok/s | "
        f"vpeak={tp['v_peak_mib']:6.1f} MiB | T={tel_after.get('temp_c')}C "
        f"clk={tel_after.get('graphics_clock_mhz')}MHz{kv_str}"
    )

    _close_offload(offload)
    del model_gpu, offload
    cleanup_cuda()
    return res


def run_toy_smoke(
    out_path: str | Path = REPO_ROOT / "logs" / "m14_toy_smoke.json",
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable.")
    entries = [
        _profile_arm_mode(
            "toy_12m",
            lambda: DenseTransformerLM(toy_12m_config()),
            dtype_label="bf16",
            dtype=torch.bfloat16,
            quant_w4=False,
            engram_backend=None,
            overlap_stream=False,
            kv_lengths=(128, 256),
            prompt_len=64,
            decode_len=32,
            chunk_size=64,
            cooldown_s=0.0,
            max_start_temp_c=None,
        ),
        _profile_arm_mode(
            "toy_hero",
            lambda: LoopedTransformerLM(toy_hero_config("loop_mup")),
            dtype_label="triton_w4",
            dtype=torch.float32,
            quant_w4=True,
            engram_backend="gaterq",
            overlap_stream=False,
            kv_lengths=(128, 256),
            prompt_len=64,
            decode_len=32,
            chunk_size=64,
            cooldown_s=0.0,
            max_start_temp_c=None,
        ),
    ]
    report = {
        "weights_status": "arch_profile_untrained_init",
        "batch_size": 1,
        "device": torch.cuda.get_device_name(0),
        "entries": entries,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_all_arms(
    *,
    out_path: str | Path,
    cooldown_s: float,
    max_start_temp_c: float | None,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable — run on GTX 1650 Ti.")

    t0 = time.perf_counter()
    kv_lens = (512, 2048, 4096, 8192)
    entries: list[dict[str, Any]] = []

    arms = [
        ("arm0_1", lambda: DenseTransformerLM(arm0_dense_config()), False),
        ("arm2_p7a", lambda: LoopedTransformerLM(arm2_loop_config("loop_mup")), False),
        ("arm3_eng", lambda: DenseTransformerLM(arm3_dense_engram_config()), True),
        ("arm4_hero", lambda: LoopedTransformerLM(arm4_hero_config("loop_mup")), True),
    ]

    for arm_name, builder, has_engram in arms:
        default_eb = "mapped_uva_fp16" if has_engram else None
        # 1. FP32 compute baseline (with BF16 KV scaling L=512..8192).
        entries.append(
            _profile_arm_mode(
                arm_name,
                builder,
                dtype_label="fp32",
                dtype=torch.float32,
                quant_w4=False,
                engram_backend=default_eb,
                overlap_stream=False,
                kv_lengths=kv_lens,
                prompt_len=512,
                decode_len=256,
                chunk_size=256,
                cooldown_s=cooldown_s,
                max_start_temp_c=max_start_temp_c,
            )
        )
        # 2. BF16 compute + BF16 KV scaling.
        entries.append(
            _profile_arm_mode(
                arm_name,
                builder,
                dtype_label="bf16",
                dtype=torch.bfloat16,
                quant_w4=False,
                engram_backend=default_eb,
                overlap_stream=False,
                kv_lengths=kv_lens,
                prompt_len=512,
                decode_len=256,
                chunk_size=256,
                cooldown_s=cooldown_s,
                max_start_temp_c=max_start_temp_c,
            )
        )
        # 3. Packed INT4 (g128) TritonW4Linear (FP32 accumulation, NO Marlin).
        entries.append(
            _profile_arm_mode(
                arm_name,
                builder,
                dtype_label="triton_w4",
                dtype=torch.float32,
                quant_w4=True,
                engram_backend=default_eb,
                overlap_stream=False,
                kv_lengths=None,
                prompt_len=512,
                decode_len=256,
                chunk_size=256,
                cooldown_s=cooldown_s,
                max_start_temp_c=max_start_temp_c,
            )
        )

        # 4. Engram offload & GateRQ comparison (Arm 3 & Arm 4).
        if has_engram:
            for eb_name, ovl in (
                ("mapped_uva_fp16", True),
                ("pinned_h2d_fp16", False),
                ("pinned_h2d_int8", False),
                ("gaterq", False),
            ):
                label = f"fp32_{eb_name}{'_ovl' if ovl else ''}"
                entries.append(
                    _profile_arm_mode(
                        arm_name,
                        builder,
                        dtype_label=label,
                        dtype=torch.float32,
                        quant_w4=False,
                        engram_backend=eb_name,
                        overlap_stream=ovl,
                        kv_lengths=None,
                        prompt_len=512,
                        decode_len=256,
                        chunk_size=256,
                        cooldown_s=cooldown_s,
                        max_start_temp_c=max_start_temp_c,
                    )
                )

    peak_smi = max(
        (e["throughput"]["nvidia_smi_used_mib"] or 0.0) for e in entries
    )
    any_throttle = any(e["throughput"]["throttling_suspected"] for e in entries)
    report: dict[str, Any] = {
        "weights_status": "arch_profile_untrained_init",
        "batch_size": 1,
        "device": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cooldown_s": cooldown_s,
        "max_start_temp_c": max_start_temp_c,
        "peak_nvidia_smi_used_mib": peak_smi,
        "within_3_5_gib_ceiling": peak_smi <= 3.5 * 1024,
        "any_throttling_suspected": any_throttle,
        "initial_telemetry": (t := query_gpu_telemetry()) and t.to_dict(),
        "entries": entries,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nSaved {p} | peak_smi={peak_smi:.1f} MiB | "
        f"<=3.5GiB={report['within_3_5_gib_ceiling']} | throttled={any_throttle}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Live GTX 1650 Ti 4-Axis Profiler (M14)")
    parser.add_argument("--all-arms", action="store_true", help="Profile all Stage 1 arms 0..4")
    parser.add_argument("--toy-smoke", action="store_true", help="Fast toy_12m/toy_hero smoke")
    parser.add_argument("--cooldown-s", type=float, default=10.0)
    parser.add_argument("--max-start-temp-c", type=float, default=72.0)
    parser.add_argument(
        "--output", type=str, default=str(REPO_ROOT / "logs" / "stage1_sm75_profile.json")
    )
    args = parser.parse_args()

    if args.toy_smoke:
        run_toy_smoke(args.output)
        return
    if args.all_arms:
        run_all_arms(
            out_path=args.output,
            cooldown_s=args.cooldown_s,
            max_start_temp_c=args.max_start_temp_c,
        )
        return
    raise SystemExit("Pass --all-arms or --toy-smoke.")


if __name__ == "__main__":
    main()
