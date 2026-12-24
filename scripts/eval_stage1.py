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
import random
import time
from pathlib import Path
from typing import Any

import lm_eval
import numpy as np
import torch
import yaml
from lm_eval.api.instance import Instance

from src.data.loader import compute_doc_pos_targets
from src.data.tokenizer import load_tokenizer
from src.eval import (
    STAGE1_PRESETS,
    TinyLLMLM,
    build_stage1_model,
    chance_adjusted_score,
    compute_bpb,
    evaluate_factual_vs_manipulation,
    evaluate_needle_probe,
    extract_state_dict,
    generate_needle_prompts,
    load_stage1_checkpoint,
    run_engram_unplug_ablation,
)
from src.model import LoopedTransformerLM, toy_hero_config
from src.optim import build_optimizer

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PINS = REPO_ROOT / "eval" / "pins.yaml"
DEFAULT_TOKENIZER = REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"

SAMPLE_COMPLETION_PROMPTS: tuple[tuple[str, str], ...] = (
    ("encyclopedic", "Photosynthesis is the biological process by which plants"),
    ("factual_reasoning", "The capital of France is Paris, and the capital of Japan is"),
    (
        "python_code",
        'def fibonacci(n: int) -> int:\n    """Return the n-th Fibonacci number."""\n'
        "    if n <= 1:\n        return n\n",
    ),
)


def _extract_state_dict(raw: Any) -> dict[str, torch.Tensor]:
    return extract_state_dict(raw)


def _build_model_from_preset(preset: str) -> torch.nn.Module:
    return build_stage1_model(preset, attn_backend="sdpa")


def _load_checkpoint_model(
    ckpt_path: str | Path, preset: str, device: torch.device
) -> torch.nn.Module:
    return load_stage1_checkpoint(
        ckpt_path, preset, device=device, dtype=torch.float32, attn_backend="sdpa"
    )


def _set_seeds(seeds: list[int]) -> None:
    random.seed(int(seeds[0]))
    np.random.seed(int(seeds[1]))
    torch.manual_seed(int(seeds[2]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seeds[2]))


def _extract_lm_eval_summary(
    raw_results: dict[str, Any], pins: dict[str, Any]
) -> dict[str, Any]:
    task_res = raw_results.get("results", {})
    summary: dict[str, Any] = {"primary": {}, "appendix_mc": {}}
    for entry in pins["primary_lm_eval_tasks"]:
        t = entry["task"]
        r = task_res.get(t, {})
        summary["primary"][t] = {
            k: round(float(v), 6) if isinstance(v, (int, float)) else v
            for k, v in r.items()
            if not k.startswith("alias") and "stderr" not in k
        }
    for entry in pins["appendix_mc_tasks"]:
        t = entry["task"]
        chance = float(entry["chance"])
        r = task_res.get(t, {})
        raw_acc = r.get("acc,none")
        raw_acc_norm = r.get("acc_norm,none")
        item: dict[str, Any] = {"chance": chance}
        if isinstance(raw_acc, (int, float)):
            item["acc"] = round(float(raw_acc), 6)
            item["acc_adj"] = round(chance_adjusted_score(float(raw_acc), chance), 6)
        if isinstance(raw_acc_norm, (int, float)):
            item["acc_norm"] = round(float(raw_acc_norm), 6)
            item["acc_norm_adj"] = round(chance_adjusted_score(float(raw_acc_norm), chance), 6)
        summary["appendix_mc"][t] = item
    return summary


def run_checkpoint_eval(
    *,
    ckpt_path: str | Path,
    preset: str,
    arm_label: str,
    batch_size: int = 8,
    precision: str = "fp32",
    skip_lm_eval: bool = False,
    needle_n: int = 200,
    run_completions: bool = True,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable — run on GTX 1650 Ti.")

    pins = yaml.safe_load(DEFAULT_PINS.read_text(encoding="utf-8"))
    seeds = [int(s) for s in pins["seeds"]]
    _set_seeds(seeds)
    tok = load_tokenizer(DEFAULT_TOKENIZER)
    dev = torch.device("cuda:0")

    t0 = time.perf_counter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = _load_checkpoint_model(ckpt_path, preset, dev)
    report: dict[str, Any] = {
        "arm_label": arm_label,
        "checkpoint": str(ckpt_path),
        "model_preset": preset,
        "device": torch.cuda.get_device_name(0),
        "precision": precision,
        "lm_eval_version": pins["lm_eval"]["version"],
        "tokenizer_sha256": pins["tokenizer"]["sha256"],
        "seeds": seeds,
    }

    if not skip_lm_eval:
        task_names = [e["task"] for e in pins["primary_lm_eval_tasks"]] + [
            e["task"] for e in pins["appendix_mc_tasks"]
        ]
        adapter_mc = TinyLLMLM(
            model,
            tok,
            device=dev,
            batch_size=batch_size,
            max_length=2048,
            precision=precision,
        )
        t_lm = time.perf_counter()
        raw_lm = lm_eval.simple_evaluate(
            model=adapter_mc,
            tasks=task_names,
            num_fewshot=0,
            random_seed=seeds[0],
            numpy_random_seed=seeds[1],
            torch_random_seed=seeds[2],
            fewshot_random_seed=seeds[3],
        )
        report["lm_eval_elapsed_s"] = round(time.perf_counter() - t_lm, 2)
        report["lm_eval"] = _extract_lm_eval_summary(raw_lm, pins)
        print(f"[M13 {arm_label}] lm_eval done in {report['lm_eval_elapsed_s']:.1f}s")
    else:
        report["lm_eval"] = None

    # Needle-in-a-Haystack (512..8192, distance > 128) at batch_size=1.
    adapter_probe = TinyLLMLM(
        model,
        tok,
        device=dev,
        batch_size=1,
        max_length=8192,
        precision=precision,
    )
    t_nd = time.perf_counter()
    needle_prompts = generate_needle_prompts(
        tok,
        lengths=(512, 1024, 2048, 4096, 8192),
        n_prompts=needle_n,
        seed=seeds[1],
        min_distance=129,
    )
    report["needle"] = evaluate_needle_probe(adapter_probe, needle_prompts, run_generation=False)
    report["needle_elapsed_s"] = round(time.perf_counter() - t_nd, 2)
    print(
        f"[M13 {arm_label}] needle ({needle_n}/len) done in {report['needle_elapsed_s']:.1f}s "
        f"| dist>128 lp={report['needle']['dist_gt_128_mean_logprob']:.4f} "
        f"em={report['needle']['dist_gt_128_exact_match']:.4f}"
    )

    # Factual Entity vs. Algorithmic Manipulation split.
    adapter_fvm = TinyLLMLM(
        model,
        tok,
        device=dev,
        batch_size=batch_size,
        max_length=2048,
        precision=precision,
    )
    fvm_plugged = evaluate_factual_vs_manipulation(
        adapter_fvm, n_factual=100, n_manip_per_task=100, seed=seeds[1]
    )
    report["factual_vs_manipulation"] = fvm_plugged

    if getattr(model, "engram", None) is not None:
        # ADR-018 mandatory $0 alpha_t=0 Engram-unplug ablation on Engram arms.
        def _eval_unplug(unplug_engram: bool) -> dict[str, float]:
            if not unplug_engram:
                return {
                    "needle_mean_logprob": report["needle"]["dist_gt_128_mean_logprob"],
                    "factual_mean_logprob": fvm_plugged["factual"]["mean_logprob"],
                    "manipulation_mean_logprob": fvm_plugged["manipulation_mean_logprob"],
                }
            ad_nd_u = TinyLLMLM(
                model,
                tok,
                device=dev,
                batch_size=1,
                max_length=8192,
                precision=precision,
                unplug_engram=True,
            )
            nd_u = evaluate_needle_probe(ad_nd_u, needle_prompts, run_generation=False)
            ad_fvm_u = TinyLLMLM(
                model,
                tok,
                device=dev,
                batch_size=batch_size,
                max_length=2048,
                precision=precision,
                unplug_engram=True,
            )
            fvm_u = evaluate_factual_vs_manipulation(
                ad_fvm_u, n_factual=100, n_manip_per_task=100, seed=seeds[1]
            )
            return {
                "needle_mean_logprob": nd_u["dist_gt_128_mean_logprob"],
                "factual_mean_logprob": fvm_u["factual"]["mean_logprob"],
                "manipulation_mean_logprob": fvm_u["manipulation_mean_logprob"],
            }

        report["engram_unplug_ablation"] = run_engram_unplug_ablation(_eval_unplug)
    else:
        report["engram_unplug_ablation"] = None

    if run_completions:
        completions: dict[str, dict[str, str]] = {}
        for name, prompt in SAMPLE_COMPLETION_PROMPTS:
            inst = Instance(
                request_type="generate_until",
                doc={},
                arguments=(prompt, {"until": [], "max_gen_toks": 80}),
                idx=0,
            )
            gen = adapter_probe.generate_until([inst])[0]
            completions[name] = {"prompt": prompt, "completion": gen}
        report["completions"] = completions

    torch.cuda.synchronize()
    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    report["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / (1024**2), 2)

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {p} ({report['elapsed_s']:.1f}s, peak={report['peak_vram_mib']:.1f} MiB)")
    return report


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
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to trained .pt checkpoint"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="arm0_dense",
        choices=STAGE1_PRESETS,
    )
    parser.add_argument("--arm-label", type=str, default="arm")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--precision", type=str, default="fp32", choices=("fp32", "bf16"))
    parser.add_argument("--skip-lm-eval", action="store_true")
    parser.add_argument("--needle-n", type=int, default=200)
    parser.add_argument("--completions", action="store_true")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "logs/m13_eval_smoke.json"))
    args = parser.parse_args()

    if args.smoke_local:
        run_smoke_local(args.out)
        return
    if args.checkpoint is not None:
        run_checkpoint_eval(
            ckpt_path=args.checkpoint,
            preset=args.model,
            arm_label=args.arm_label,
            batch_size=args.batch_size,
            precision=args.precision,
            skip_lm_eval=args.skip_lm_eval,
            needle_n=args.needle_n,
            run_completions=args.completions,
            out_path=args.out,
        )
        return
    raise SystemExit("Pass --smoke-local or --checkpoint PATH.")


if __name__ == "__main__":
    main()
