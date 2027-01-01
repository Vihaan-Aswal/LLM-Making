"""GateRQ vs INT8 vs FP16 Engram Accuracy Audit on Arm 3 & Arm 4 Hero (M14/M15).

Evaluates four Host-RAM / GateRQ Engram table modes on each trained Engram arm:
  1. fp16            - pinned Host-RAM FP16 reference baseline
  2. int8            - pinned Host-RAM per-row INT8 + FP16 scale
  3. gaterq_1bit     - pure GPU 1-bit sign-plane (24.01 MiB VRAM, 0 PCIe traffic)
  4. gaterq_refined  - GPU 1-bit sign-plane + Host-RAM INT8 residual refinement

Metrics:
  - CE / BPB on exact M12 held-out split (EleutherAI/lambada_openai test, disjoint 32x512)
  - PopQA (n=1,000) stratified High-Freq / Long-Tail / Overall mean_logprob
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from scripts.audit_quant_m12 import _build_text_calib_eval_batches
from scripts.eval_popqa import _score_popqa_rows, ensure_popqa_cache
from src.data.tokenizer import load_tokenizer
from src.eval import TinyLLMLM, load_stage1_checkpoint
from src.model.engram_offload import EngramOffloadTable, GateRQEngramTable

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZER = REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"
DEFAULT_POPQA_CACHE = REPO_ROOT / "artifacts" / "eval_cache" / "popqa_1000.jsonl"
DEFAULT_OUT = REPO_ROOT / "logs" / "eval" / "m14_gaterq_accuracy_arm3_arm4.json"


class _GateRQRefinedAdapter:
    """Thin wrapper routing lookup() to GateRQEngramTable.lookup_selective(alpha_t=None)."""

    def __init__(self, table: GateRQEngramTable) -> None:
        self._table = table

    def lookup(
        self,
        flat_idx: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.float32,
        stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        return self._table.lookup_selective(flat_idx, alpha_t=None, out_dtype=out_dtype)


@torch.no_grad()
def _eval_ce_bpb_offload(
    model: nn.Module,
    eval_batches: list[dict[str, torch.Tensor]],
    eval_bytes: int,
    offload: Any,
) -> tuple[float, float]:
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for b in eval_batches:
        _logits, loss = model(
            b["input_ids"],
            pos_id=b["pos_ids"],
            doc_id=b["doc_ids"],
            targets=b["targets"],
            engram_offload=offload,
        )
        assert loss is not None
        n_valid = int((b["targets"] != -100).sum().item())
        total_nll += float(loss.item()) * n_valid
        total_toks += n_valid
    ce = total_nll / max(1, total_toks)
    bpb = total_nll / (max(1, eval_bytes) * math.log(2.0))
    return ce, bpb


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable — run on GTX 1650 Ti.")

    dev = torch.device("cuda:0")
    tok = load_tokenizer(DEFAULT_TOKENIZER)
    _calib, eval_batches, eval_bytes = _build_text_calib_eval_batches(
        tok, device=dev, seq_len=512, n_calib=32, n_eval=32
    )
    popqa_rows = ensure_popqa_cache(DEFAULT_POPQA_CACHE, per_tier=500)

    specs = (
        (
            "arm3_dense_engram",
            "arm3_dense_engram",
            REPO_ROOT / "artifacts" / "checkpoints" / "arm3_ema_final.pt",
        ),
        (
            "arm4_hero_dualspine",
            "arm4_hero_p7a",
            REPO_ROOT / "artifacts" / "checkpoints" / "arm4_ema_final.pt",
        ),
    )

    arms_out: dict[str, Any] = {}
    for label, preset, ckpt in specs:
        model = load_stage1_checkpoint(
            ckpt, preset, device="cpu", dtype=torch.float32, attn_backend="sdpa"
        )
        engram_mod = getattr(model, "engram", None)
        assert engram_mod is not None
        w_eng = engram_mod.e_flat.weight.detach().cpu()
        engram_mod.e_flat = nn.Embedding(1, engram_mod.d_emb)
        model = model.to(device=dev, dtype=torch.float32).eval()

        tbl_fp16 = EngramOffloadTable(
            w_eng, storage_dtype=torch.float16, backend="pinned_h2d", device=dev
        )
        tbl_int8 = EngramOffloadTable(
            w_eng, storage_dtype=torch.int8, backend="pinned_h2d", device=dev
        )
        tbl_gaterq = GateRQEngramTable(w_eng, device=dev)
        tbl_gaterq_ref = _GateRQRefinedAdapter(tbl_gaterq)

        modes: list[tuple[str, Any, float, float]] = [
            ("fp16", tbl_fp16, 0.0, tbl_fp16.host_ram_bytes() / (1024**2)),
            ("int8", tbl_int8, 0.0, tbl_int8.host_ram_bytes() / (1024**2)),
            (
                "gaterq_1bit",
                tbl_gaterq,
                tbl_gaterq.vram_breakdown()["total_vram_bytes"] / (1024**2),
                tbl_gaterq.host_ram_bytes() / (1024**2),
            ),
            (
                "gaterq_refined",
                tbl_gaterq_ref,
                tbl_gaterq.vram_breakdown()["total_vram_bytes"] / (1024**2),
                tbl_gaterq.host_ram_bytes() / (1024**2),
            ),
        ]

        mode_results: dict[str, Any] = {}
        ref_bpb: float | None = None
        ref_pq: dict[str, float] | None = None

        for mode_name, offload, table_vram_mib, host_ram_mib in modes:
            ce, bpb = _eval_ce_bpb_offload(model, eval_batches, eval_bytes, offload)
            adapter = TinyLLMLM(
                model,
                tok,
                device=dev,
                batch_size=8,
                max_length=256,
                precision="fp32",
                engram_offload=offload,
            )
            pq = _score_popqa_rows(adapter, DEFAULT_POPQA_CACHE, popqa_rows)
            del adapter

            if mode_name == "fp16":
                ref_bpb = bpb
                ref_pq = {t: pq[t]["mean_logprob"] for t in ("high_freq", "long_tail", "overall")}

            assert ref_bpb is not None and ref_pq is not None
            entry: dict[str, Any] = {
                "table_vram_mib": round(table_vram_mib, 2),
                "host_ram_mib": round(host_ram_mib, 2),
                "eval_ce": round(ce, 6),
                "eval_bpb": round(bpb, 6),
                "delta_bpb_vs_fp16": round(bpb - ref_bpb, 6),
                "popqa": pq,
                "delta_popqa_lp_vs_fp16": {
                    t: round(pq[t]["mean_logprob"] - ref_pq[t], 5)
                    for t in ("high_freq", "long_tail", "overall")
                },
            }
            mode_results[mode_name] = entry
            print(
                f"[GateRQ {label} | {mode_name:<14}] bpb={bpb:.6f} "
                f"(d={bpb - ref_bpb:+.6f}) | "
                f"PopQA HF={pq['high_freq']['mean_logprob']:.3f} "
                f"(d={entry['delta_popqa_lp_vs_fp16']['high_freq']:+.3f}) "
                f"LT={pq['long_tail']['mean_logprob']:.3f} "
                f"(d={entry['delta_popqa_lp_vs_fp16']['long_tail']:+.3f})"
            )

        tbl_fp16.close()
        tbl_int8.close()
        arms_out[label] = {
            "model_preset": preset,
            "checkpoint": str(ckpt.relative_to(REPO_ROOT)),
            "modes": mode_results,
        }
        del tbl_fp16, tbl_int8, tbl_gaterq, tbl_gaterq_ref, w_eng, model
        torch.cuda.empty_cache()

    payload: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "precision": "fp32",
        "bpb_eval_split": (
            f"EleutherAI/lambada_openai (test, disjoint 32x512 eval split, {eval_bytes:,} bytes)"
        ),
        "popqa_cache": str(DEFAULT_POPQA_CACHE.relative_to(REPO_ROOT)),
        "arms": arms_out,
    }
    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {DEFAULT_OUT}")


if __name__ == "__main__":
    main()
