"""Live GTX 1650 Ti (sm_75) Layer-2 Engram PCIe Overlap & GateRQ Benchmark (M10).

Measures real d=768 2-layer Prelude compute (FP32) vs full 4,195,708 x 32 Host-RAM
Engram offload:
  - pinned_h2d (FP16 & INT8 Host RAM): serial vs 2-stream overlapped
  - mapped_uva_triton (FP16 Host RAM): serial vs 2-stream overlapped
  - GateRQ 1-bit GPU sign-plane: VRAM footprint, lookup latency, cosine sim / MSE

Saves JSON output to logs/m10_engram_sm75_bench.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src.model import (
    EngramOffloadTable,
    GateRQEngramTable,
    TransformerBlock,
    arm0_dense_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "logs" / "m10_engram_sm75_bench.json"

NUM_ROWS = 4_195_708
D_EMB = 32


def _bench_median_ms(fn, *, warmup: int = 10, iters: int = 50) -> float:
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
    return samples[len(samples) // 2]


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable — run on GTX 1650 Ti.")

    torch.manual_seed(0)
    dev = torch.device("cuda:0")
    cfg = arm0_dense_config(attn_backend="sdpa")
    prelude = torch.nn.ModuleList(
        [TransformerBlock(cfg, layer_idx=i) for i in range(2)]
    ).to(device=dev, dtype=torch.float32).eval()

    def run_prelude(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in prelude:
            h = blk(h, pos_id=pos)
        return h

    s_comp = torch.cuda.Stream(device=dev)
    s_copy = torch.cuda.Stream(device=dev)

    print(f"Building full {NUM_ROWS:,} x {D_EMB} FP16 table on CPU...")
    w_fp16 = torch.randn((NUM_ROWS, D_EMB), dtype=torch.float16)

    results: dict[str, object] = {
        "device": torch.cuda.get_device_name(0),
        "table_rows": NUM_ROWS,
        "d_emb": D_EMB,
        "prelude_dtype": "float32",
        "warmup": 10,
        "iters": 50,
        "workloads": {},
    }

    workloads: dict[str, dict[str, object]] = {}
    for label, seq_len in (("decode_T1", 1), ("prefill_T512", 512)):
        x = torch.randn((1, seq_len, cfg.d_model), device=dev, dtype=torch.float32)
        pos = torch.arange(seq_len, device=dev, dtype=torch.int64).unsqueeze(0)
        flat_idx = torch.randint(0, NUM_ROWS, (1, seq_len, 16), device=dev, dtype=torch.int64)

        with torch.no_grad():
            pre_ms = _bench_median_ms(lambda x=x, pos=pos: run_prelude(x, pos))

        wl: dict[str, object] = {
            "seq_len": seq_len,
            "prelude_2L_ms": round(pre_ms, 4),
        }
        print(f"\n=== {label} (2-Layer Prelude FP32 median = {pre_ms:.4f} ms) ===")

        # 1. pinned_h2d FP16 & INT8
        for dt_name, dt in (("fp16", torch.float16), ("int8", torch.int8)):
            tbl = EngramOffloadTable(
                w_fp16, storage_dtype=dt, backend="pinned_h2d", device=dev
            )
            with torch.no_grad():
                ser_ms = _bench_median_ms(
                    lambda tbl=tbl, flat_idx=flat_idx, x=x, pos=pos: (
                        tbl.lookup(flat_idx, out_dtype=torch.float32),
                        run_prelude(x, pos),
                    )
                )

                def _ovl(tbl=tbl, flat_idx=flat_idx, x=x, pos=pos) -> None:
                    with torch.cuda.stream(s_copy):
                        tbl.lookup(flat_idx, stream=s_copy, out_dtype=torch.float32)
                    with torch.cuda.stream(s_comp):
                        run_prelude(x, pos)
                    torch.cuda.synchronize()

                ovl_ms = _bench_median_ms(_ovl)
            wl[f"pinned_h2d_{dt_name}"] = {
                "host_ram_mib": round(tbl.host_ram_bytes() / (1024**2), 2),
                "vram_bytes": tbl.vram_bytes(),
                "serial_ms": round(ser_ms, 4),
                "overlap_ms": round(ovl_ms, 4),
                "speedup": round(ser_ms / max(ovl_ms, 1e-6), 3),
            }
            print(
                f"  pinned_h2d_{dt_name:<4} | host={tbl.host_ram_bytes() / (1024**2):.2f} MiB "
                f"| serial={ser_ms:.4f} ms | overlap={ovl_ms:.4f} ms "
                f"| {ser_ms / max(ovl_ms, 1e-6):.2f}x"
            )
            del tbl

        # 2. mapped_uva_triton FP16
        uva = EngramOffloadTable(
            w_fp16, storage_dtype=torch.float16, backend="mapped_uva_triton", device=dev
        )
        with torch.no_grad():
            ser_uva_ms = _bench_median_ms(
                lambda uva=uva, flat_idx=flat_idx, x=x, pos=pos: (
                    uva.lookup(flat_idx, out_dtype=torch.float32),
                    run_prelude(x, pos),
                )
            )

            def _ovl_uva(uva=uva, flat_idx=flat_idx, x=x, pos=pos) -> None:
                with torch.cuda.stream(s_copy):
                    uva.lookup(flat_idx, stream=s_copy, out_dtype=torch.float32)
                with torch.cuda.stream(s_comp):
                    run_prelude(x, pos)
                torch.cuda.synchronize()

            ovl_uva_ms = _bench_median_ms(_ovl_uva)
        wl["mapped_uva_triton_fp16"] = {
            "host_ram_mib": round(uva.host_ram_bytes() / (1024**2), 2),
            "vram_bytes": uva.vram_bytes(),
            "serial_ms": round(ser_uva_ms, 4),
            "overlap_ms": round(ovl_uva_ms, 4),
            "speedup": round(ser_uva_ms / max(ovl_uva_ms, 1e-6), 3),
        }
        print(
            f"  mapped_uva_fp16 | host={uva.host_ram_bytes() / (1024**2):.2f} MiB "
            f"| serial={ser_uva_ms:.4f} ms | overlap={ovl_uva_ms:.4f} ms "
            f"| {ser_uva_ms / max(ovl_uva_ms, 1e-6):.2f}x"
        )
        uva.close()
        del uva

        workloads[label] = wl

    results["workloads"] = workloads

    # 3. GateRQ 1-bit GPU sign-plane benchmark
    grq = GateRQEngramTable(w_fp16, device=dev)
    vb = grq.vram_breakdown()
    idx_1 = torch.randint(0, NUM_ROWS, (1, 1, 16), device=dev, dtype=torch.int64)
    idx_512 = torch.randint(0, NUM_ROWS, (1, 512, 16), device=dev, dtype=torch.int64)
    with torch.no_grad():
        lat_1_ms = _bench_median_ms(lambda: grq.lookup_1bit(idx_1, out_dtype=torch.float32))
        lat_512_ms = _bench_median_ms(lambda: grq.lookup_1bit(idx_512, out_dtype=torch.float32))
        out_1b = grq.lookup_1bit(idx_512, out_dtype=torch.float32)
        out_ref = grq.lookup_selective(idx_512, alpha_t=None, out_dtype=torch.float32)
        truth = F.embedding(idx_512.cpu(), w_fp16).to(dev, dtype=torch.float32)
        cos_1b = F.cosine_similarity(out_1b.flatten(0, -2), truth.flatten(0, -2), dim=-1).mean()
        cos_ref = F.cosine_similarity(out_ref.flatten(0, -2), truth.flatten(0, -2), dim=-1).mean()
        mse_1b = F.mse_loss(out_1b, truth)
        mse_ref = F.mse_loss(out_ref, truth)

    results["gaterq"] = {
        "sign_plane_mib": round(vb["sign_plane_bytes"] / (1024**2), 2),
        "scale_mib": round(vb["scale_bytes"] / (1024**2), 2),
        "total_vram_mib": round(vb["total_vram_bytes"] / (1024**2), 2),
        "host_ram_residual_mib": round(grq.host_ram_bytes() / (1024**2), 2),
        "lookup_1bit_T1_ms": round(lat_1_ms, 4),
        "lookup_1bit_T512_ms": round(lat_512_ms, 4),
        "cos_1bit": round(float(cos_1b.item()), 5),
        "cos_refined": round(float(cos_ref.item()), 5),
        "mse_1bit": round(float(mse_1b.item()), 5),
        "mse_refined": round(float(mse_ref.item()), 6),
    }
    print(
        f"\n=== GateRQ ===\n"
        f"  VRAM={vb['total_vram_bytes'] / (1024**2):.2f} MiB "
        f"(sign={vb['sign_plane_bytes'] / (1024**2):.2f} + "
        f"scale={vb['scale_bytes'] / (1024**2):.2f}) | "
        f"Host res={grq.host_ram_bytes() / (1024**2):.2f} MiB\n"
        f"  1-bit lookup T=1: {lat_1_ms:.4f} ms | T=512: {lat_512_ms:.4f} ms | "
        f"cos {float(cos_1b.item()):.4f} -> {float(cos_ref.item()):.4f}"
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
