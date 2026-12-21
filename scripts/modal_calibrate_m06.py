"""M06 Modal GPU calibration: RTX PRO 6000 vs H100 MFU, compile, bmm Muon & FA4 LPT probe.

Built & AST-audited locally; do NOT launch until human approves.
Refs: ADR-002, ADR-004, ADR-016, ADR-017, docs/05_EXPERIMENTS_EVAL_AND_HARDWARE.md §2.1.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/app") if Path("/app/src").is_dir() else Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, Path("/app")):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.data.loader import CurriculumConfig, CurriculumDataLoader  # noqa: E402
from src.model import DenseTransformerLM, arm0_dense_config  # noqa: E402
from src.model.layers import build_causal_flex_block_mask  # noqa: E402
from src.optim import build_optimizer, polar5_bmm  # noqa: E402
from src.train.modal_common import (  # noqa: E402
    DEFAULT_CPU,
    DEFAULT_MEMORY_MIB,
    H100_GPU,
    INDUCTOR_CACHE_DIR,
    RTX_PRO_6000_GPU,
    SHARDS_DIR,
    TRITON_CACHE_DIR,
    VOLUME_MOUNT,
    VOLUME_NAME,
    build_s1_image,
)
from src.train.modal_guards import (  # noqa: E402
    BudgetExceededError,
    CostWatchdog,
    estimate_all_in_rate_per_sec,
    modal_safe_kwargs,
)
from src.train.trainer import _compute_grad_norm_and_clip  # noqa: E402

CALIB_TIMEOUT_S = 600
RTX_MAX_JOB_USD = 0.35
H100_MAX_JOB_USD = 0.50

# Peak dense BF16 TFLOP/s references for MFU% calculation (no sparsity).
# RTX-PRO-6000 Blackwell Server Edition dense BF16 peak is ~500 TFLOP/s; H100 SXM5 is 989.5.
_PEAK_BF16_TFLOPS: dict[str, float] = {
    RTX_PRO_6000_GPU: 500.0,
    H100_GPU: 989.5,
}


def _arm0_flops_per_token(seq_len: int) -> float:
    """Analytic Arm 0 forward+backward FLOPs/token (6*N + 12*L*d*T attention term)."""
    n_non_emb = 99_117_824.0
    n_emb = 12_582_912.0
    n_total = n_non_emb + n_emb
    return 6.0 * n_total + 12.0 * 16.0 * 768.0 * float(seq_len)


def _run_calibration_suite(gpu_label: str, max_job_usd: float, volume: Any) -> dict[str, Any]:
    import torch

    torch.set_float32_matmul_precision("high")
    Path(INDUCTOR_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    Path(TRITON_CACHE_DIR).mkdir(parents=True, exist_ok=True)

    rate = estimate_all_in_rate_per_sec(
        gpu=gpu_label, cpu=DEFAULT_CPU, memory_mib=DEFAULT_MEMORY_MIB
    )
    hourly_usd = rate * 3600.0
    peak_bf16_tflops = _PEAK_BF16_TFLOPS.get(gpu_label, 500.0)
    watchdog = CostWatchdog(
        max_job_usd=max_job_usd,
        rate_per_sec=rate,
        on_trip=lambda _e, _u: volume.commit(),
    )
    props = torch.cuda.get_device_properties(0)
    results: dict[str, Any] = {
        "gpu_label": gpu_label,
        "gpu_name": props.name,
        "compute_cap": f"sm_{props.major}{props.minor}",
        "total_vram_gb": round(props.total_memory / 1e9, 2),
        "torch_version": torch.__version__,
        "all_in_usd_per_hr": round(hourly_usd, 4),
        "peak_bf16_tflops_ref": peak_bf16_tflops,
        "attn_backend": "flex (native Triton, BLOCK_SIZE=128)",
        "micro_batch_sweep": [],
    }

    # 1. Micro-batch sweep (Arm 0 111.7M, BF16 autocast + torch.compile + FP32 CE logits)
    #    Uses REAL synthetic doc_id boundaries (~512 tok docs) and hoisted BlockMask.
    #    4 decisive shapes (cuts cold compile overhead while covering best candidates).
    cfg = arm0_dense_config(attn_backend="flex")
    model = DenseTransformerLM(cfg).cuda()
    compiled = torch.compile(model)
    best_2k_mb = 32
    best_2k_tps = 0.0
    best_8k_mb = 8
    best_8k_tps = 0.0

    try:
        for seq_len, mbs in [(2048, [32, 64]), (8192, [8, 16])]:
            for mb in mbs:
                watchdog.check()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    inp = torch.randint(3, cfg.vocab_size, (mb, seq_len), device="cuda")
                    tgt = torch.randint(3, cfg.vocab_size, (mb, seq_len), device="cuda")
                    pos_id = (
                        torch.arange(seq_len, device="cuda", dtype=torch.int64)
                        .unsqueeze(0)
                        .expand(mb, seq_len)
                    )
                    doc_id = (
                        torch.arange(seq_len, device="cuda", dtype=torch.int64) // 512
                    ).unsqueeze(0).expand(mb, seq_len).to(torch.int32).contiguous()
                    bm = build_causal_flex_block_mask(
                        bsz=mb, t_q=seq_len, t_k=seq_len, doc_id=doc_id, device=inp.device
                    )

                    # Warmup compile
                    for _ in range(2):
                        model.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _, loss = compiled(
                                inp,
                                pos_id=pos_id,
                                doc_id=doc_id,
                                targets=tgt,
                                causal_block_mask=bm,
                            )
                        loss.backward()
                    torch.cuda.synchronize()

                    iters = 5
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        model.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _, loss = compiled(
                                inp,
                                pos_id=pos_id,
                                doc_id=doc_id,
                                targets=tgt,
                                causal_block_mask=bm,
                            )
                        loss.backward()
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - t0
                    tok_per_s = (iters * mb * seq_len) / elapsed
                    tflops = (tok_per_s * _arm0_flops_per_token(seq_len)) / 1e12
                    mfu_pct = 100.0 * tflops / peak_bf16_tflops
                    proj_hrs = 2_500_067_328.0 / tok_per_s / 3600.0
                    entry = {
                        "seq_len": seq_len,
                        "micro_batch": mb,
                        "tok_per_s": round(tok_per_s, 1),
                        "achieved_tflops": round(tflops, 2),
                        "mfu_pct": round(mfu_pct, 2),
                        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                        "projected_hrs_per_arm": round(proj_hrs, 3),
                        "projected_usd_per_arm": round(proj_hrs * hourly_usd, 3),
                        "status": "OK",
                    }
                    if seq_len == 2048 and tok_per_s > best_2k_tps:
                        best_2k_tps = tok_per_s
                        best_2k_mb = mb
                    elif seq_len == 8192 and tok_per_s > best_8k_tps:
                        best_8k_tps = tok_per_s
                        best_8k_mb = mb
                except torch.cuda.OutOfMemoryError as exc:
                    torch.cuda.empty_cache()
                    entry = {
                        "seq_len": seq_len,
                        "micro_batch": mb,
                        "status": f"OOM: {str(exc)[:120]}",
                    }
                except Exception as exc:
                    torch.cuda.empty_cache()
                    entry = {
                        "seq_len": seq_len,
                        "micro_batch": mb,
                        "status": f"FAIL: {str(exc)[:120]}",
                    }
                results["micro_batch_sweep"].append(entry)
        results["winners"] = {"micro_batch_2k": best_2k_mb, "micro_batch_8k": best_8k_mb}
        volume.commit()

        # 2. Shape-batched bmm Polar5 vs unbatched loop timing
        watchdog.check()
        bmm_groups = [(32, 192, 768), (32, 768, 768), (48, 768, 2048)]
        tensors_bmm = [torch.randn(n, r, c, device="cuda") for n, r, c in bmm_groups]
        for _ in range(3):
            for t in tensors_bmm:
                _ = polar5_bmm(t)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            for t in tensors_bmm:
                _ = polar5_bmm(t)
        torch.cuda.synchronize()
        bmm_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0

        t0 = time.perf_counter()
        for _ in range(10):
            for t in tensors_bmm:
                for i in range(t.shape[0]):
                    _ = polar5_bmm(t[i : i + 1])
        torch.cuda.synchronize()
        unbatched_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
        results["muon_polar5_timing"] = {
            "bmm_ms": round(bmm_ms, 3),
            "unbatched_ms": round(unbatched_ms, 3),
            "speedup": round(unbatched_ms / max(1e-6, bmm_ms), 2),
        }

        # 3. Early M08 De-Risk: Native Triton FlexAttention LPT omega=128 (n_kv=3 vs n_kv=4)
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        lpt_results: dict[str, Any] = {}
        t_len, omega = 2048, 128
        for n_kv in (3, 4):
            watchdog.check()
            try:
                q = torch.randn(4, 12, t_len, 64, device="cuda", dtype=torch.bfloat16,
                                requires_grad=True)
                k_cat = torch.randn(4, n_kv, 2 * t_len, 64, device="cuda", dtype=torch.bfloat16,
                                    requires_grad=True)
                v_cat = torch.randn(4, n_kv, 2 * t_len, 64, device="cuda", dtype=torch.bfloat16,
                                    requires_grad=True)

                def _lpt_mask(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
                    in_shared = (kv_idx < t_len) & (kv_idx <= q_idx)
                    j_loc = kv_idx - t_len
                    in_local = (kv_idx >= t_len) & (j_loc <= q_idx) & (j_loc >= q_idx - (omega - 1))
                    return in_shared | in_local

                bm = create_block_mask(
                    _lpt_mask,
                    B=None,
                    H=None,
                    Q_LEN=t_len,
                    KV_LEN=2 * t_len,
                    BLOCK_SIZE=128,
                    device="cuda",
                )
                flex_c = torch.compile(flex_attention)
                for _ in range(2):
                    out = flex_c(
                        q, k_cat, v_cat, block_mask=bm, enable_gqa=True, kernel_options=None
                    )
                    out.sum().backward()
                    assert q.grad is not None and k_cat.grad is not None and v_cat.grad is not None
                    assert torch.isfinite(q.grad).all() and torch.isfinite(k_cat.grad).all()
                    assert torch.isfinite(v_cat.grad).all()
                    assert float(q.grad.abs().max().item()) > 0.0
                    q.grad = k_cat.grad = v_cat.grad = None
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(5):
                    out = flex_c(
                        q, k_cat, v_cat, block_mask=bm, enable_gqa=True, kernel_options=None
                    )
                    out.sum().backward()
                    q.grad = k_cat.grad = v_cat.grad = None
                torch.cuda.synchronize()
                lpt_results[f"n_kv_{n_kv}"] = {
                    "status": "OK",
                    "backend": "TRITON",
                    "grads_finite_nonzero": True,
                    "fwd_bwd_ms": round(((time.perf_counter() - t0) / 5.0) * 1000.0, 3),
                }
            except Exception as exc:
                lpt_results[f"n_kv_{n_kv}"] = {"status": f"FAIL: {str(exc)[:180]}"}
        results["flex_lpt_probe"] = lpt_results

        # 4. 50-step sustained real-shard Stage 1 throughput (+ 5 untimed warmup steps)
        watchdog.check()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        warmup_steps, timed_steps = 5, 50
        loader = CurriculumDataLoader(
            SHARDS_DIR,
            CurriculumConfig(
                batch_tokens=best_2k_mb * 2048,
                t_short=2048,
                b_short=best_2k_mb,
                t_long=8192,
                b_long=max(1, (best_2k_mb * 2048) // 8192),
                phase1_steps=warmup_steps + timed_steps,
                phase2_steps=0,
                phase3_steps=0,
            ),
            pin_memory=True,
        )
        opt = build_optimizer(
            model, use_muon=True, adamw_lr=1.5e-3, muon_lr=3e-3, variant="polar5"
        )

        def _one_real_step() -> None:
            b = loader.next_batch()
            inp = b["input_ids"].to("cuda", non_blocking=True)
            tgt = b["targets"].to("cuda", non_blocking=True)
            doc_id = b["doc_ids"].to("cuda", non_blocking=True)
            pos_id = b["pos_ids"].to("cuda", non_blocking=True)
            bm = build_causal_flex_block_mask(
                bsz=best_2k_mb, t_q=2048, t_k=2048, doc_id=doc_id, device=inp.device
            )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _logits, loss = compiled(
                    inp, pos_id=pos_id, doc_id=doc_id, targets=tgt, causal_block_mask=bm
                )
            assert loss is not None
            loss.backward()
            _compute_grad_norm_and_clip(model, 1.0)
            opt.step()

        for _ in range(warmup_steps):
            watchdog.check()
            _one_real_step()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(timed_steps):
            watchdog.check()
            _one_real_step()
        torch.cuda.synchronize()
        sus_s = time.perf_counter() - t0
        sus_tps = (timed_steps * best_2k_mb * 2048) / sus_s
        sus_tflops = (sus_tps * _arm0_flops_per_token(2048)) / 1e12
        sus_mfu = 100.0 * sus_tflops / peak_bf16_tflops
        sus_hrs_arm = 2_500_067_328.0 / sus_tps / 3600.0
        sus_usd_arm = sus_hrs_arm * hourly_usd
        pilot_usd = (150_000_000.0 / sus_tps / 3600.0) * hourly_usd
        month1_usd = 3.0 * sus_usd_arm + 11.0 * pilot_usd
        results["sustained_50_steps"] = {
            "warmup_steps": warmup_steps,
            "steps": timed_steps,
            "micro_batch": best_2k_mb,
            "seq_len": 2048,
            "elapsed_s": round(sus_s, 2),
            "tok_per_s": round(sus_tps, 1),
            "achieved_tflops": round(sus_tflops, 2),
            "mfu_pct": round(sus_mfu, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "sustained_hrs_per_arm": round(sus_hrs_arm, 3),
            "sustained_usd_per_arm": round(sus_usd_arm, 3),
            "projected_month1_usd": round(month1_usd, 3),
            "est_usd_this_job": round(watchdog.estimated_usd(), 5),
        }
    except BudgetExceededError as exc:
        results["watchdog_tripped"] = str(exc)
        results["est_usd_this_job"] = round(watchdog.estimated_usd(), 5)
    finally:
        results["inductor_cache_entries"] = len(list(Path(INDUCTOR_CACHE_DIR).rglob("*")))
        volume.commit()
    return results


try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

if modal is not None:
    app = modal.App("tiny-llm-lab-calibrate-m06")
    volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    image = build_s1_image(modal, REPO_ROOT)

    @app.function(
        image=image,
        **modal_safe_kwargs(
            gpu=RTX_PRO_6000_GPU,
            cpu=DEFAULT_CPU,
            memory=DEFAULT_MEMORY_MIB,
            timeout=CALIB_TIMEOUT_S,
            max_containers=1,
            min_containers=0,
            scaledown_window=5,
            retries=0,
            volumes={VOLUME_MOUNT: volume},
        ),
    )
    def calibrate_rtx_pro_6000() -> dict[str, Any]:
        sys.path.insert(0, "/app")
        return _run_calibration_suite(RTX_PRO_6000_GPU, RTX_MAX_JOB_USD, volume)

    @app.function(
        image=image,
        **modal_safe_kwargs(
            gpu=H100_GPU,
            cpu=DEFAULT_CPU,
            memory=DEFAULT_MEMORY_MIB,
            timeout=CALIB_TIMEOUT_S,
            max_containers=1,
            min_containers=0,
            scaledown_window=5,
            retries=0,
            volumes={VOLUME_MOUNT: volume},
        ),
    )
    def calibrate_h100() -> dict[str, Any]:
        sys.path.insert(0, "/app")
        return _run_calibration_suite(H100_GPU, H100_MAX_JOB_USD, volume)

    @app.local_entrypoint()
    def entrypoint(gpu: str = "rtx_pro_6000") -> None:
        targets = {
            "rtx_pro_6000": [("rtx_pro_6000", calibrate_rtx_pro_6000)],
            "h100": [("h100", calibrate_h100)],
            "both": [("rtx_pro_6000", calibrate_rtx_pro_6000), ("h100", calibrate_h100)],
        }
        if gpu not in targets:
            raise ValueError(f"--gpu must be one of {sorted(targets)}, got {gpu!r}")
        for name, fn in targets[gpu]:
            res = fn.remote()
            out_path = REPO_ROOT / "logs" / f"m06_calibration_{name}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(f"Saved {out_path}")
            print(json.dumps(res, indent=2))
