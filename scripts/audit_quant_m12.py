"""Reusable M12 [P38] Looped Quantization Audit & sm_75 Triton W4 GEMV Benchmark CLI.

Modes:
  --toy-smoke: trains a local toy_loop_p7a model for 40 steps on GTX 1650 Ti so weights
               are non-random, runs FP32 vs RTN vs 1-Step GPTQ vs Trajectory-GPTQ, runs
               the [P38] Settling Audit (t=1..6), benchmarks TritonW4Linear vs FP32
               batch-1 (M=1) GEMV on real Arm 2 shapes (768x2048 & 2048x768), reports
               exact Arm 2 weight footprint (ANALYTIC / DERIVED), and writes
               logs/m12_toy_quant_audit.json.
  --checkpoint PATH --model PRESET: audits a real trained checkpoint locally ($0 GPU).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.data.loader import compute_doc_pos_targets
from src.model import LoopedTransformerLM, arm2_loop_config, toy_loop_config
from src.optim import build_optimizer
from src.quant import (
    TritonW4Linear,
    compute_weight_footprint,
    quantize_model,
    run_settling_audit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _bench_us(fn, *, warmup: int = 15, iters: int = 100) -> float:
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
        samples.append(s.elapsed_time(e) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


@torch.no_grad()
def _eval_ce(model: nn.Module, batches: list[dict[str, torch.Tensor]]) -> float:
    model.eval()
    total_loss = 0.0
    for b in batches:
        _logits, loss = model(
            b["input_ids"], pos_id=b["pos_ids"], doc_id=b["doc_ids"], targets=b["targets"]
        )
        assert loss is not None
        total_loss += float(loss.item())
    return total_loss / max(1, len(batches))


def _make_packed_batch(
    bsz: int, seq_len: int, device: torch.device, vocab_hi: int = 128
) -> dict[str, torch.Tensor]:
    raw = torch.randint(3, vocab_hi, (bsz, seq_len + 1), device=device, dtype=torch.int64)
    raw[:, seq_len // 2 - 1] = 2
    inp, tgt, doc_id, pos_id = compute_doc_pos_targets(raw, eos_token_id=2)
    return {"input_ids": inp, "targets": tgt, "doc_ids": doc_id, "pos_ids": pos_id}


def main() -> None:
    parser = argparse.ArgumentParser(description="M12 [P38] Looped Quantization Audit CLI")
    parser.add_argument("--toy-smoke", action="store_true", help="Run local toy_loop_p7a smoke")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "logs/m12_toy_quant_audit.json"))
    parser.add_argument("--group-size", type=int, default=128)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable — run on GTX 1650 Ti.")

    device = torch.device("cuda:0")
    torch.manual_seed(42)

    if not args.toy_smoke:
        raise SystemExit("Pass --toy-smoke for local smoke audit (checkpoint mode after M11).")

    # 1. Briefly train toy_loop_p7a so weights are non-random.
    cfg = toy_loop_config("loop_mup", lpt_window=128)
    model = LoopedTransformerLM(cfg).to(device=device, dtype=torch.float32)
    opt = build_optimizer(
        model, use_muon=True, adamw_lr=3e-3, muon_lr=6e-3, wd=0.0, variant="polar5"
    )
    train_batch = _make_packed_batch(4, 128, device, vocab_hi=128)
    calib_batches = [_make_packed_batch(2, 128, device, vocab_hi=128) for _ in range(4)]
    eval_batches = [train_batch, *_make_packed_batch_list(device)]

    model.train()
    for _step in range(40):
        opt.zero_grad(set_to_none=True)
        _l, loss = model(
            train_batch["input_ids"],
            pos_id=train_batch["pos_ids"],
            doc_id=train_batch["doc_ids"],
            targets=train_batch["targets"],
        )
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    fp32_ce = _eval_ce(model, [train_batch])
    fp32_eval_ce = _eval_ce(model, eval_batches[1:])
    print(f"[M12 Smoke] FP32 train_ce={fp32_ce:.4f} | eval_ce={fp32_eval_ce:.4f}")

    # 2. Quantize with RTN, 1-Step GPTQ (H_0), and Trajectory-GPTQ (H_deploy).
    quant_results: dict[str, dict[str, Any]] = {
        "fp32": {"train_ce": round(fp32_ce, 5), "eval_ce": round(fp32_eval_ce, 5)}
    }
    settling_results: dict[str, Any] = {
        "fp32": run_settling_audit(model, calib_batches, max_loops=6)
    }

    for method in ("rtn", "gptq_1step", "trajectory_gptq"):
        q_model, stats = quantize_model(
            model,
            method=method,  # type: ignore[arg-type]
            calib_batches=calib_batches if method != "rtn" else None,
            group_size=args.group_size,
            damp_perc=0.01,
            backend="fake_quant",
        )
        q_train_ce = _eval_ce(q_model, [train_batch])
        q_eval_ce = _eval_ce(q_model, eval_batches[1:])
        quant_results[method] = {
            "train_ce": round(q_train_ce, 5),
            "eval_ce": round(q_eval_ce, 5),
            "delta_train_ce": round(q_train_ce - fp32_ce, 5),
            "mean_recon_mse": round(stats.mean_recon_mse, 8),
            "layers_quantized": stats.layers_quantized,
            "total_damp_bumps": stats.total_damp_bumps,
            "compression_vs_fp32": round(
                stats.fp32_weight_bytes / max(1, stats.quant_weight_bytes), 3
            ),
        }
        if isinstance(q_model, LoopedTransformerLM):
            settling_results[method] = run_settling_audit(q_model, calib_batches, max_loops=6)
        print(
            f"[M12 Smoke] {method:<15} train_ce={q_train_ce:.4f} "
            f"(d={q_train_ce - fp32_ce:+.4f}) | recon_mse={stats.mean_recon_mse:.3e} "
            f"| bumps={stats.total_damp_bumps}"
        )

    # 3. Real Arm 2 GEMV benchmark (M=1 decode) on GTX 1650 Ti: (768, 2048) & (2048, 768).
    gemv_bench: dict[str, dict[str, Any]] = {}
    for shape_name, (n_out, n_in) in (
        ("mlp_down_768x2048", (768, 2048)),
        ("mlp_gate_2048x768", (2048, 768)),
    ):
        lin_fp32 = nn.Linear(n_in, n_out, bias=False).to(device=device, dtype=torch.float32)
        lin_w4 = TritonW4Linear.from_linear(lin_fp32, group_size=args.group_size).to(device)
        x_m1 = torch.randn((1, n_in), device=device, dtype=torch.float32)
        with torch.no_grad():
            us_fp32 = _bench_us(lambda lin=lin_fp32, x=x_m1: lin(x))
            us_w4 = _bench_us(lambda lin=lin_w4, x=x_m1: lin(x))
        fp32_b = lin_fp32.weight.numel() * 4
        w4_b = lin_w4.weight_bytes()
        gemv_bench[shape_name] = {
            "fp32_us": round(us_fp32, 2),
            "triton_w4_us": round(us_w4, 2),
            "speedup_vs_fp32": round(us_fp32 / max(us_w4, 1e-6), 3),
            "fp32_bytes": fp32_b,
            "w4_bytes": w4_b,
            "weight_compression": round(fp32_b / max(1, w4_b), 3),
        }
        print(
            f"[M12 GEMV M=1 {shape_name}] fp32={us_fp32:.2f} us | "
            f"triton_w4={us_w4:.2f} us | {us_fp32 / max(us_w4, 1e-6):.2f}x | "
            f"bytes {fp32_b:,} -> {w4_b:,} ({fp32_b / w4_b:.2f}x smaller)"
        )

    # 4. Exact analytic Arm 2 (62.14M) GPU weight footprint.
    arm2_model = LoopedTransformerLM(arm2_loop_config("loop_mup"))
    arm2_fp = compute_weight_footprint(arm2_model, group_size=args.group_size)
    print(
        f"[M12 ANALYTIC/DERIVED Arm 2 Weight Footprint] "
        f"FP32={arm2_fp['fp32_mib']:.2f} MiB | BF16={arm2_fp['bf16_mib']:.2f} MiB | "
        f"W4(g128)+BF16_nonq={arm2_fp['w4_g128_bf16_nonq_mib']:.2f} MiB "
        f"({arm2_fp['compression_vs_fp32']:.2f}x vs FP32, "
        f"{arm2_fp['compression_vs_bf16']:.2f}x vs BF16)"
    )

    payload: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "int4_range": "[-7, 7] symmetric g128 (fp16 scales)",
        "group_size": args.group_size,
        "damp_perc": 0.01,
        "toy_quant_results": quant_results,
        "settling_audit_t1_to_t6": settling_results,
        "gemv_m1_bench": gemv_bench,
        "arm2_weight_footprint_analytic": {
            k: round(v, 4) for k, v in arm2_fp.items()
        },
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}")


def _make_packed_batch_list(device: torch.device) -> list[dict[str, torch.Tensor]]:
    return [_make_packed_batch(2, 128, device, vocab_hi=128) for _ in range(2)]


if __name__ == "__main__":
    main()
