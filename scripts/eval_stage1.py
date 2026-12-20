"""Unified Stage 1 Evaluation CLI (M13, ADR-008, ADR-018).

Modes:
  --smoke-local: runs the full offline eval pipeline (BPB, lm-eval adapter sanity,
                 Needle-in-a-Haystack probe with dist > 128, Factual-vs-Manipulation,
                 and $0 alpha_t=0 Engram-unplug ablation) on a toy_hero model on
                 GTX 1650 Ti (FP32) and writes logs/m13_eval_smoke.json.
  --checkpoint PATH --model PRESET [--ema-checkpoint PATH]:
                 compares raw vs EMA on held-out BPB (when --ema-checkpoint is given)
                 and runs the full pinned Stage 1 evaluation suite on the winner.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from lm_eval.api.instance import Instance

from src.data.loader import compute_doc_pos_targets
from src.data.tokenizer import load_tokenizer
from src.eval import (
    TinyLLMLM,
    compute_bpb,
    evaluate_factual_vs_manipulation,
    evaluate_needle_probe,
    generate_needle_prompts,
    run_engram_unplug_ablation,
)
from src.model import LoopedTransformerLM, toy_hero_config
from src.optim import build_optimizer

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PINS = REPO_ROOT / "eval" / "pins.yaml"
DEFAULT_TOKENIZER = REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"


def run_smoke_local(out_path: str | Path = REPO_ROOT / "logs" / "m13_eval_smoke.json") -> dict[
    str, Any
]:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable — run --smoke-local on GTX 1650 Ti.")

    torch.manual_seed(1234)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    pins = yaml.safe_load(DEFAULT_PINS.read_text(encoding="utf-8"))
    tok = load_tokenizer(DEFAULT_TOKENIZER)
    dev = torch.device("cuda:0")

    cfg = toy_hero_config("loop_mup", lpt_window=128)
    model = LoopedTransformerLM(cfg).to(device=dev, dtype=torch.float32)

    # Brief 10-step train so Engram conv_weight & gate are non-trivial.
    opt = build_optimizer(
        model, use_muon=True, adamw_lr=3e-3, muon_lr=6e-3, wd=0.0, variant="polar5"
    )
    raw = torch.randint(3, 512, (2, 129), device=dev, dtype=torch.int64)
    raw[:, 63] = 2
    inp, tgt, doc_id, pos_id = compute_doc_pos_targets(raw, eos_token_id=2)
    model.train()
    for _ in range(10):
        opt.zero_grad(set_to_none=True)
        _l, loss = model(inp, pos_id=pos_id, doc_id=doc_id, targets=tgt)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()

    sample_text = (
        "The morning mist drifted quietly across the cedar ridge below the observatory. "
        "Engineers checked the valve pressure before restarting the cooling loop."
    )
    sample_bytes = len(sample_text.encode("utf-8"))
    needle_prompts = generate_needle_prompts(
        tok, lengths=(192, 256), n_prompts=4, seed=1234, min_distance=129
    )

    def _eval_once(*, unplug_engram: bool) -> dict[str, Any]:
        adapter = TinyLLMLM(
            model,
            tok,
            device=dev,
            batch_size=2,
            max_length=512,
            precision="fp32",
            unplug_engram=unplug_engram,
        )
        roll_lp = adapter.loglikelihood_rolling(
            [Instance(request_type="loglikelihood_rolling", doc={}, arguments=(sample_text,),
                      idx=0)]
        )[0]
        bpb = compute_bpb(-roll_lp, sample_bytes)
        needle = evaluate_needle_probe(
            adapter, needle_prompts, max_gen_toks=6, run_generation=True
        )
        fvm = evaluate_factual_vs_manipulation(
            adapter, n_factual=8, n_manip_per_task=6, seed=1234
        )
        return {
            "bpb": round(bpb, 6),
            "needle": needle,
            "factual_vs_manipulation": fvm,
            "factual_mean_logprob": fvm["factual"]["mean_logprob"],
            "manipulation_mean_logprob": fvm["manipulation_mean_logprob"],
            "needle_mean_logprob": needle["dist_gt_128_mean_logprob"],
        }

    # Unplug ablation over scalar summaries.
    full_plugged = _eval_once(unplug_engram=False)
    full_unplugged = _eval_once(unplug_engram=True)
    ablation = run_engram_unplug_ablation(
        lambda unplug_engram: (
            {
                "bpb": full_unplugged["bpb"],
                "factual_mean_logprob": full_unplugged["factual_mean_logprob"],
                "manipulation_mean_logprob": full_unplugged["manipulation_mean_logprob"],
                "needle_mean_logprob": full_unplugged["needle_mean_logprob"],
            }
            if unplug_engram
            else {
                "bpb": full_plugged["bpb"],
                "factual_mean_logprob": full_plugged["factual_mean_logprob"],
                "manipulation_mean_logprob": full_plugged["manipulation_mean_logprob"],
                "needle_mean_logprob": full_plugged["needle_mean_logprob"],
            }
        )
    )

    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)

    report: dict[str, Any] = {
        "mode": "smoke_local",
        "device": torch.cuda.get_device_name(0),
        "lm_eval_version": pins["lm_eval"]["version"],
        "tokenizer_sha256": pins["tokenizer"]["sha256"],
        "seeds": pins["seeds"],
        "elapsed_s": round(elapsed_s, 3),
        "peak_vram_mib": round(peak_mib, 2),
        "bpb": full_plugged["bpb"],
        "needle": full_plugged["needle"],
        "factual_vs_manipulation": full_plugged["factual_vs_manipulation"],
        "engram_unplug_ablation": ablation,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[M13 Smoke sm_75] bpb={report['bpb']:.4f} | "
        f"needle_lp={full_plugged['needle_mean_logprob']:.3f} | "
        f"fact_lp={full_plugged['factual_mean_logprob']:.3f} | "
        f"manip_lp={full_plugged['manipulation_mean_logprob']:.3f} | "
        f"unplug_d_bpb={ablation['delta']['bpb']:+.6f} | "
        f"{elapsed_s:.2f}s | peak={peak_mib:.1f} MiB"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Stage 1 Evaluation CLI (M13)")
    parser.add_argument("--smoke-local", action="store_true", help="Run offline toy_hero smoke")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "logs/m13_eval_smoke.json"))
    args = parser.parse_args()

    if args.smoke_local:
        run_smoke_local(args.out)
        return
    raise SystemExit("Pass --smoke-local for offline verification (full arm eval after M07/09/11).")


if __name__ == "__main__":
    main()
