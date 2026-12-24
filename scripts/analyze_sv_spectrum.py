"""Weight SV-spectrum & linear-input (X) outlier analysis for Arm 0 vs. Arm 1 (Wave 1).

Iterates over the exact 112 quantized 2D linears (excluding wte) via iter_quantizable_linears:
  - Weight SV spectrum (torch.linalg.svdvals): normalized spectral entropy, effective rank,
    top-1 / top-5 energy share, and condition ratio (s[0] / s[-1]).
  - Linear-input (X) outliers over a deterministic lambada_openai batch (16 x 512, FP32):
    excess kurtosis and max-to-RMS outlier ratio.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.data.tokenizer import EOS_TOKEN_ID, load_tokenizer
from src.model import DenseTransformerLM, arm0_dense_config
from src.quant.int4 import iter_quantizable_linears

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZER = REPO_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"
DEFAULT_OUT = REPO_ROOT / "logs" / "eval" / "sv_spectrum_arm0_vs_arm1.json"


def _build_lambada_batch(
    tokenizer: Any,
    *,
    num_seqs: int = 16,
    seq_len: int = 512,
    device: torch.device,
) -> torch.Tensor:
    from datasets import load_dataset

    ds = load_dataset("EleutherAI/lambada_openai", "default", split="test")
    tok_stream: list[int] = []
    need = num_seqs * seq_len
    for row in ds:
        txt = str(row["text"]).strip()
        if not txt:
            continue
        tok_stream.extend(tokenizer.encode(txt).ids)
        tok_stream.append(EOS_TOKEN_ID)
        if len(tok_stream) >= need:
            break
    if len(tok_stream) < need:
        raise RuntimeError(f"Insufficient lambada_openai tokens: {len(tok_stream)} < {need}")
    return torch.tensor(tok_stream[:need], dtype=torch.int64, device=device).view(num_seqs, seq_len)


def _weight_sv_metrics(weight: torch.Tensor) -> dict[str, float]:
    s = torch.linalg.svdvals(weight.detach().float())  # descending
    s_sq = s.pow(2)
    energy_total = float(s_sq.sum().item())
    if energy_total <= 0.0:
        return {
            "rank": float(s.numel()),
            "spectral_entropy_norm": 0.0,
            "effective_rank": 0.0,
            "top1_energy_share": 0.0,
            "top5_energy_share": 0.0,
            "cond_ratio": 0.0,
        }
    p = (s_sq / energy_total).clamp(min=1e-18)
    entropy = float(-(p * p.log()).sum().item())
    rank = int(s.numel())
    entropy_norm = entropy / max(1e-12, math.log(float(rank)))
    eff_rank = math.exp(entropy)
    top1 = float(s_sq[0].item() / energy_total)
    top5 = float(s_sq[: min(5, rank)].sum().item() / energy_total)
    s_min = float(s[-1].item())
    cond = float(s[0].item() / max(s_min, 1e-12))
    return {
        "rank": float(rank),
        "spectral_entropy_norm": entropy_norm,
        "effective_rank": eff_rank,
        "top1_energy_share": top1,
        "top5_energy_share": top5,
        "cond_ratio": cond,
    }


@torch.no_grad()
def _analyze_model(
    model: DenseTransformerLM,
    input_ids: torch.Tensor,
    *,
    batch_chunk: int = 4,
) -> dict[str, Any]:
    model.eval()
    targets = list(iter_quantizable_linears(model))
    if len(targets) != 112:
        raise ValueError(f"Expected 112 quantizable linears on Dense arm, got {len(targets)}")

    # Accumulate streaming moments for linear-input X outliers via forward pre-hooks.
    stats_acc: dict[str, dict[str, float]] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _make_pre_hook(name: str):
        stats_acc[name] = {"n": 0.0, "s1": 0.0, "s2": 0.0, "s3": 0.0, "s4": 0.0, "max_abs": 0.0}

        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            x = inputs[0].detach().double().reshape(-1)
            n = float(x.numel())
            acc = stats_acc[name]
            acc["n"] += n
            acc["s1"] += float(x.sum().item())
            x2 = x * x
            acc["s2"] += float(x2.sum().item())
            acc["s3"] += float((x2 * x).sum().item())
            acc["s4"] += float((x2 * x2).sum().item())
            cur_max = float(x.abs().max().item())
            if cur_max > acc["max_abs"]:
                acc["max_abs"] = cur_max

        return _hook

    for name, _p, _a, lin in targets:
        handles.append(lin.register_forward_pre_hook(_make_pre_hook(name)))

    try:
        for start in range(0, input_ids.shape[0], batch_chunk):
            model(input_ids[start : start + batch_chunk])
    finally:
        for h in handles:
            h.remove()

    per_layer: dict[str, dict[str, float]] = {}
    for name, _p, _a, lin in targets:
        wm = _weight_sv_metrics(lin.weight)
        acc = stats_acc[name]
        n = max(1.0, acc["n"])
        m1 = acc["s1"] / n
        m2 = acc["s2"] / n
        m3 = acc["s3"] / n
        m4 = acc["s4"] / n
        var = max(1e-18, m2 - m1 * m1)
        mu4 = max(0.0, m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * (m1**4))
        excess_kurt = (mu4 / (var * var)) - 3.0
        rms = max(1e-12, math.sqrt(max(0.0, m2)))
        max_to_rms = acc["max_abs"] / rms

        per_layer[name] = {
            **{k: round(v, 6) for k, v in wm.items()},
            "input_excess_kurtosis": round(excess_kurt, 4),
            "input_max_to_rms": round(max_to_rms, 4),
        }

    def _mean(key: str) -> float:
        return round(sum(v[key] for v in per_layer.values()) / len(per_layer), 6)

    def _max(key: str) -> float:
        return round(max(v[key] for v in per_layer.values()), 6)

    aggregate = {
        "n_layers": len(per_layer),
        "mean_spectral_entropy_norm": _mean("spectral_entropy_norm"),
        "mean_effective_rank": _mean("effective_rank"),
        "mean_top1_energy_share": _mean("top1_energy_share"),
        "mean_top5_energy_share": _mean("top5_energy_share"),
        "mean_cond_ratio": _mean("cond_ratio"),
        "max_cond_ratio": _max("cond_ratio"),
        "mean_input_excess_kurtosis": _mean("input_excess_kurtosis"),
        "max_input_excess_kurtosis": _max("input_excess_kurtosis"),
        "mean_input_max_to_rms": _mean("input_max_to_rms"),
        "max_input_max_to_rms": _max("input_max_to_rms"),
    }
    return {"aggregate": aggregate, "per_layer": per_layer}


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze weight SV-spectrum & input X outliers.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--num-seqs", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    dev = torch.device(args.device)
    tok = load_tokenizer(DEFAULT_TOKENIZER)
    inp = _build_lambada_batch(tok, num_seqs=args.num_seqs, seq_len=args.seq_len, device=dev)

    arms = {
        "arm0_dense_adamw": REPO_ROOT / "artifacts" / "checkpoints" / "arm0_ema_final.pt",
        "arm1_dense_muon": REPO_ROOT / "artifacts" / "checkpoints" / "arm1_ema_final.pt",
    }
    results: dict[str, Any] = {}
    for label, ckpt in arms.items():
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = state["ema_weights"] if "ema_weights" in state else state["model"]
        model = DenseTransformerLM(arm0_dense_config(attn_backend="sdpa"))
        model.load_state_dict(sd)
        model = model.to(dev).eval()
        results[label] = {
            "checkpoint": str(ckpt.relative_to(REPO_ROOT)),
            **_analyze_model(model, inp),
        }
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    a0 = results["arm0_dense_adamw"]["aggregate"]
    a1 = results["arm1_dense_muon"]["aggregate"]
    delta = {k: round(a1[k] - a0[k], 6) for k in a0 if k != "n_layers"}

    payload = {
        "batch": f"EleutherAI/lambada_openai test ({args.num_seqs}x{args.seq_len}, fp32)",
        "layers_analyzed": 112,
        "exclusions": ["wte"],
        "arms": results,
        "delta_arm1_minus_arm0": delta,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"arm0": a0, "arm1": a1, "delta": delta, "out": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
