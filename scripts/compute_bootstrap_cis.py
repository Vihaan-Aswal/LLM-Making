"""Paired Bootstrap 95% Confidence Intervals across all 5 Stage 1 arms (M15).

Computes B=2000, seed=42 paired bootstrap 95% CIs for key pairwise deltas:
  - Arm 1 vs Arm 0 (Polar5 vs AdamW on Dense 111.7M)
  - Arm 2 vs Arm 0 (Loop-μP 62.1M vs Dense AdamW 111.7M)
  - Arm 3 vs Arm 1 (Engram lift on Dense 112M spine)
  - Arm 4 vs Arm 2 (Engram lift on Looped 62M spine)
  - Arm 4 vs Arm 1 (Dual-Spine Hero vs Dense Polar5)

Metrics:
  1. FineWeb-Edu val per-chunk BPB (64 deterministic 512-tok chunks from pinned ADR-012a shard)
  2. PopQA (n=1,000 cached: High-Freq 500, Long-Tail 500, Overall 1,000 mean_logprob)
  3. Needle-in-a-Haystack (dist>128: stratified n=100 paired bootstrap + n=1,000 analytical EM)
  4. HellaSwag acc_norm (n=10,042 analytical two-proportion binomial SE/95% CI from M13 logs)
  5. Factual (n=100) & Manipulation (n=300) analytical binomial SEs for fig3 error bars
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lm_eval.api.instance import Instance

from scripts.eval_popqa import ensure_popqa_cache
from src.data.loader import compute_doc_pos_targets
from src.data.tokenizer import EOS_TOKEN_ID, load_tokenizer
from src.eval import TinyLLMLM, load_stage1_checkpoint
from src.eval.probes import generate_factual_prompts, generate_needle_prompts

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZER = REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"
DEFAULT_POPQA_CACHE = REPO_ROOT / "artifacts" / "eval_cache" / "popqa_1000.jsonl"
DEFAULT_OUT = REPO_ROOT / "logs" / "eval" / "m15_bootstrap_cis.json"

B_RESAMPLES = 2000
SEED = 42
FINEWEB_VAL_URL = (
    "hf://datasets/HuggingFaceFW/fineweb-edu@"
    "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/013_00000.parquet"
)

ARM_SPECS: tuple[tuple[str, str, str], ...] = (
    ("arm0_dense_adamw", "arm0_dense", "artifacts/checkpoints/arm0_ema_final.pt"),
    ("arm1_dense_muon", "arm0_dense", "artifacts/checkpoints/arm1_ema_final.pt"),
    ("arm2_loop_lpt", "arm2_loop_p7a", "artifacts/checkpoints/arm2_ema_final.pt"),
    ("arm3_dense_engram", "arm3_dense_engram", "artifacts/checkpoints/arm3_ema_final.pt"),
    ("arm4_hero_dualspine", "arm4_hero_p7a", "artifacts/checkpoints/arm4_ema_final.pt"),
)

KEY_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("arm1_dense_muon", "arm0_dense_adamw", "Arm 1 - Arm 0 (Polar5 vs AdamW)"),
    ("arm2_loop_lpt", "arm0_dense_adamw", "Arm 2 - Arm 0 (Loop-μP vs Dense AdamW)"),
    ("arm3_dense_engram", "arm1_dense_muon", "Arm 3 - Arm 1 (Engram on Dense)"),
    ("arm4_hero_dualspine", "arm2_loop_lpt", "Arm 4 - Arm 2 (Engram on Loop-μP)"),
    ("arm4_hero_dualspine", "arm1_dense_muon", "Arm 4 - Arm 1 (Hero vs Dense Polar5)"),
)


def _paired_bootstrap_mean(
    a: np.ndarray, b: np.ndarray, rng: np.random.Generator, n_boot: int = B_RESAMPLES
) -> dict[str, Any]:
    diff = a - b
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(n),
        "mean_a": round(float(a.mean()), 6),
        "mean_b": round(float(b.mean()), 6),
        "delta": round(float(diff.mean()), 6),
        "se": round(float(boot_means.std(ddof=1)), 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "stat_tie": bool(lo <= 0.0 <= hi),
    }


def _paired_bootstrap_bpb(
    nll_a: np.ndarray,
    nll_b: np.ndarray,
    utf8_bytes: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = B_RESAMPLES,
) -> dict[str, Any]:
    n = len(nll_a)
    ln2 = math.log(2.0)
    bpb_a = float(nll_a.sum() / (utf8_bytes.sum() * ln2))
    bpb_b = float(nll_b.sum() / (utf8_bytes.sum() * ln2))
    delta = bpb_a - bpb_b
    idx = rng.integers(0, n, size=(n_boot, n))
    b_sums = utf8_bytes[idx].sum(axis=1) * ln2
    boot_deltas = (nll_a[idx].sum(axis=1) - nll_b[idx].sum(axis=1)) / b_sums
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "n_chunks": int(n),
        "bpb_a": round(bpb_a, 6),
        "bpb_b": round(bpb_b, 6),
        "delta": round(delta, 6),
        "se": round(float(boot_deltas.std(ddof=1)), 6),
        "ci_lo": round(float(lo), 6),
        "ci_hi": round(float(hi), 6),
        "stat_tie": bool((lo <= 0.0 <= hi) or abs(delta) <= 0.003),
    }


def _two_prop_ci(p_a: float, p_b: float, n: int) -> dict[str, Any]:
    se_a = math.sqrt(max(0.0, p_a * (1.0 - p_a)) / n)
    se_b = math.sqrt(max(0.0, p_b * (1.0 - p_b)) / n)
    se_d = math.sqrt(se_a * se_a + se_b * se_b)
    d = p_a - p_b
    lo = d - 1.96 * se_d
    hi = d + 1.96 * se_d
    return {
        "n": int(n),
        "a": round(p_a, 6),
        "b": round(p_b, 6),
        "delta": round(d, 6),
        "se": round(se_d, 6),
        "ci_lo": round(lo, 6),
        "ci_hi": round(hi, 6),
        "stat_tie": bool(lo <= 0.0 <= hi),
    }


def _build_fineweb_val_chunks(
    tokenizer: Any,
    *,
    n_chunks: int = 64,
    seq_len: int = 512,
    device: torch.device,
) -> tuple[list[dict[str, torch.Tensor]], np.ndarray]:
    from datasets import load_dataset

    ds = load_dataset("parquet", data_files=FINEWEB_VAL_URL, split="train", streaming=True)
    chunk_len = seq_len + 1
    need = n_chunks * chunk_len
    tok_stream: list[int] = []
    for row in ds:
        txt = str(row.get("text", "")).strip()
        if not txt:
            continue
        tok_stream.extend(tokenizer.encode(txt).ids)
        tok_stream.append(EOS_TOKEN_ID)
        if len(tok_stream) >= need:
            break
    if len(tok_stream) < need:
        raise RuntimeError(f"FineWeb-Edu val shard yielded {len(tok_stream)} < {need} tokens")

    chunks: list[dict[str, torch.Tensor]] = []
    chunk_bytes = np.zeros(n_chunks, dtype=np.float64)
    for i in range(n_chunks):
        off = i * chunk_len
        raw = torch.tensor(tok_stream[off : off + chunk_len], dtype=torch.int64, device=device)
        raw = raw.unsqueeze(0)
        inp, tgt, doc_id, pos_id = compute_doc_pos_targets(raw, eos_token_id=EOS_TOKEN_ID)
        chunks.append({"input_ids": inp, "targets": tgt, "doc_ids": doc_id, "pos_ids": pos_id})
        valid_tgt = [int(t) for t in tgt[0].tolist() if t != -100]
        chunk_bytes[i] = float(len(tokenizer.decode(valid_tgt).encode("utf-8")))
    return chunks, chunk_bytes


def _load_m13_per_arm() -> dict[str, dict[str, Any]]:
    mapping = {
        "arm0_dense_adamw": REPO_ROOT / "logs" / "eval" / "m13_arm0_eval.json",
        "arm1_dense_muon": REPO_ROOT / "logs" / "eval" / "m13_arm1_eval.json",
        "arm2_loop_lpt": REPO_ROOT / "logs" / "eval" / "m13_arm2_loop_lpt_eval.json",
        "arm3_dense_engram": REPO_ROOT / "logs" / "eval" / "m13_arm3_dense_engram_eval.json",
        "arm4_hero_dualspine": REPO_ROOT / "logs" / "eval" / "m13_arm4_hero_dualspine_eval.json",
    }
    return {k: json.loads(p.read_text(encoding="utf-8")) for k, p in mapping.items()}


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable — run on GTX 1650 Ti.")

    dev = torch.device("cuda:0")
    tok = load_tokenizer(DEFAULT_TOKENIZER)
    rng = np.random.default_rng(SEED)

    print("[CI] Streaming disjoint FineWeb-Edu val shard (64x512 chunks)...")
    fw_chunks, fw_bytes = _build_fineweb_val_chunks(tok, n_chunks=64, seq_len=512, device=dev)

    popqa_rows = ensure_popqa_cache(DEFAULT_POPQA_CACHE, per_tier=500)
    popqa_samples = generate_factual_prompts(
        n_prompts=len(popqa_rows), popqa_jsonl_path=DEFAULT_POPQA_CACHE
    )
    popqa_reqs = [
        Instance(request_type="loglikelihood", doc={}, arguments=(s.prompt, s.target), idx=i)
        for i, s in enumerate(popqa_samples)
    ]
    hf_mask = np.array([r["tier"] == "high_freq" for r in popqa_rows], dtype=bool)
    lt_mask = np.array([r["tier"] == "long_tail" for r in popqa_rows], dtype=bool)

    needle_by_len = generate_needle_prompts(
        tok, lengths=(512, 1024, 2048, 4096, 8192), n_prompts=20, seed=1234, min_distance=129
    )
    needle_samples = [s for _l, lst in sorted(needle_by_len.items()) for s in lst]
    needle_reqs = [
        Instance(request_type="loglikelihood", doc={}, arguments=(s.prompt, s.target), idx=i)
        for i, s in enumerate(needle_samples)
    ]

    fw_nll: dict[str, np.ndarray] = {}
    pq_lp: dict[str, np.ndarray] = {}
    nd_lp: dict[str, np.ndarray] = {}
    nd_em: dict[str, np.ndarray] = {}

    for label, preset, ckpt_rel in ARM_SPECS:
        model = load_stage1_checkpoint(
            REPO_ROOT / ckpt_rel, preset, device=dev, dtype=torch.float32, attn_backend="sdpa"
        )
        # 1. FineWeb-Edu val per-chunk NLL
        nlls = np.zeros(len(fw_chunks), dtype=np.float64)
        with torch.no_grad():
            for i, b in enumerate(fw_chunks):
                _logits, loss = model(
                    b["input_ids"], pos_id=b["pos_ids"], doc_id=b["doc_ids"], targets=b["targets"]
                )
                assert loss is not None
                n_valid = int((b["targets"] != -100).sum().item())
                nlls[i] = float(loss.item()) * n_valid
        fw_nll[label] = nlls

        # 2. PopQA per-item logprobs
        ad_pq = TinyLLMLM(model, tok, device=dev, batch_size=8, max_length=256, precision="fp32")
        out_pq = ad_pq.loglikelihood(popqa_reqs)
        pq_lp[label] = np.array([lp for lp, _g in out_pq], dtype=np.float64)
        del ad_pq

        # 3. Needle stratified n=100 per-item logprobs & EM
        ad_nd = TinyLLMLM(model, tok, device=dev, batch_size=1, max_length=8192, precision="fp32")
        out_nd = ad_nd.loglikelihood(needle_reqs)
        nd_lp[label] = np.array([lp for lp, _g in out_nd], dtype=np.float64)
        nd_em[label] = np.array([1.0 if g else 0.0 for _lp, g in out_nd], dtype=np.float64)
        del ad_nd, model
        torch.cuda.empty_cache()

        bpb_val = float(nlls.sum() / (fw_bytes.sum() * math.log(2.0)))
        print(
            f"[CI {label}] fw_val_bpb={bpb_val:.6f} | "
            f"pq_hf={pq_lp[label][hf_mask].mean():.3f} lt={pq_lp[label][lt_mask].mean():.3f} | "
            f"needle_n100 lp={nd_lp[label].mean():.3f} em={nd_em[label].mean():.3f}"
        )

    m13 = _load_m13_per_arm()

    pairs_out: dict[str, Any] = {}
    for a, b, desc in KEY_PAIRS:
        pair_key = f"{a}__vs__{b}"
        hs_a = float(m13[a]["lm_eval"]["primary"]["hellaswag"]["acc_norm,none"])
        hs_b = float(m13[b]["lm_eval"]["primary"]["hellaswag"]["acc_norm,none"])
        ne_a = float(m13[a]["needle"]["dist_gt_128_exact_match"])
        ne_b = float(m13[b]["needle"]["dist_gt_128_exact_match"])
        pairs_out[pair_key] = {
            "description": desc,
            "arm_a": a,
            "arm_b": b,
            "fineweb_val_bpb": _paired_bootstrap_bpb(fw_nll[a], fw_nll[b], fw_bytes, rng),
            "popqa_high_freq_lp": _paired_bootstrap_mean(pq_lp[a][hf_mask], pq_lp[b][hf_mask], rng),
            "popqa_long_tail_lp": _paired_bootstrap_mean(pq_lp[a][lt_mask], pq_lp[b][lt_mask], rng),
            "popqa_overall_lp": _paired_bootstrap_mean(pq_lp[a], pq_lp[b], rng),
            "needle_n100_lp": _paired_bootstrap_mean(nd_lp[a], nd_lp[b], rng),
            "needle_n100_em": _paired_bootstrap_mean(nd_em[a], nd_em[b], rng),
            "needle_n1000_em_analytical": _two_prop_ci(ne_a, ne_b, 1000),
            "hellaswag_acc_norm_analytical": _two_prop_ci(hs_a, hs_b, 10042),
        }

    # Per-arm binomial SEs for fig3 error bars.
    per_arm_se: dict[str, Any] = {}
    for label, _preset, _ckpt in ARM_SPECS:
        p_hs = float(m13[label]["lm_eval"]["primary"]["hellaswag"]["acc_norm,none"])
        p_fa = float(m13[label]["factual_vs_manipulation"]["factual"]["greedy_exact_match"])
        p_ma = float(m13[label]["factual_vs_manipulation"]["manipulation_mean_exact_match"])
        per_arm_se[label] = {
            "fineweb_val_bpb_64chunks": round(
                float(fw_nll[label].sum() / (fw_bytes.sum() * math.log(2.0))), 6
            ),
            "hellaswag_acc_norm_se": round(math.sqrt(p_hs * (1.0 - p_hs) / 10042.0), 6),
            "factual_em_se": round(math.sqrt(p_fa * (1.0 - p_fa) / 100.0), 6),
            "manipulation_em_se": round(math.sqrt(p_ma * (1.0 - p_ma) / 300.0), 6),
        }

    payload: dict[str, Any] = {
        "bootstrap": {"B": B_RESAMPLES, "seed": SEED, "ci": "percentile [2.5%, 97.5%]"},
        "sources": {
            "fineweb_val_bpb": f"{FINEWEB_VAL_URL} (64 deterministic 512-tok chunks, FP32)",
            "popqa": f"{DEFAULT_POPQA_CACHE.relative_to(REPO_ROOT)} (n=1,000, HF=500, LT=500)",
            "needle_n100": "stratified 20/len x {512,1024,2048,4096,8192}, seed=1234, dist>128",
            "needle_n1000_em_analytical": "two-proportion binomial 95% CI from M13 n=1,000 EM",
            "hellaswag_acc_norm_analytical": "analytical_binomial_from_n10042_aggregate",
        },
        "per_arm": per_arm_se,
        "pairs": pairs_out,
    }
    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {DEFAULT_OUT}")


if __name__ == "__main__":
    main()
