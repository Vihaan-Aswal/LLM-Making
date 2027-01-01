"""Idempotent Stage 1 M15 Report & Plot Pipeline (Final 5-Arm Polish).

Ingests:
  - logs/pilots/{adamw,adamw_low,muon,muon_low,normuon,loop}_summary.json
  - logs/arm*_summary.json & logs/s1_*_metrics.jsonl
  - logs/eval/{m12,m13,m14,popqa,sv_spectrum}_*.json
  - logs/eval/engram_unplug_bpb_arm3_arm4.json
  - logs/eval/m14_gaterq_accuracy_arm3_arm4.json
  - logs/eval/m15_bootstrap_cis.json

Outputs to reports/m15/ (or --out-dir):
  - fig1_lr_bowls_adr010_adr011.{png,svg}
  - fig2_training_curves.{png,svg}
  - fig3_m13_popqa_bars.{png,svg}
  - fig4_sv_rank_vs_m12_quant.{png,svg}
  - tables.md & tables.tex (4 complete tables when all 5 arms are present)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOGS_DIR = REPO_ROOT / "logs"
DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "m15"

ARMS_ORDER: tuple[tuple[str, str], ...] = (
    ("arm0_dense_adamw", "Arm 0 (Dense AdamW)"),
    ("arm1_dense_muon", "Arm 1 (Dense Polar5)"),
    ("arm2_loop_lpt", "Arm 2 (2+4×3+2 Loop-μP)"),
    ("arm3_dense_engram", "Arm 3 (Dense+Engram)"),
    ("arm4_hero_dualspine", "Arm 4 (2+4×3+2 Hero)"),
)

ARMS_SHORT: dict[str, str] = {
    "arm0_dense_adamw": "Arm 0 (Dense AdamW)",
    "arm1_dense_muon": "Arm 1 (Dense Polar5)",
    "arm2_loop_lpt": "Arm 2 (2+4×3+2 LPT)",
    "arm3_dense_engram": "Arm 3 (Dense+Engram)",
    "arm4_hero_dualspine": "Arm 4 (2+4×3+2 Hero)",
}

PALETTE: dict[str, str] = {
    "arm0_dense_adamw": "#1f77b4",
    "arm1_dense_muon": "#2ca02c",
    "arm2_loop_lpt": "#9467bd",
    "arm3_dense_engram": "#ff7f0e",
    "arm4_hero_dualspine": "#d62728",
}


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_pilot_rows(pilots_dir: Path, names: tuple[str, ...]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for n in names:
        d = _load_json(pilots_dir / f"{n}_summary.json")
        if d and "ranked" in d:
            rows.extend(d["ranked"])
    return rows


def _fmt_lr(val: float) -> str:
    return f"{val:.2g}".replace("e-0", "e-").replace("e+0", "e+")


def _plot_fig1_lr_bowls(pilots_dir: Path, out_dir: Path) -> None:
    adamw = sorted(
        _load_pilot_rows(pilots_dir, ("adamw", "adamw_low")), key=lambda r: r["adamw_lr"]
    )
    muon = sorted(_load_pilot_rows(pilots_dir, ("muon", "muon_low")), key=lambda r: r["muon_lr"])
    normuon = _load_pilot_rows(pilots_dir, ("normuon",))
    loop = _load_pilot_rows(pilots_dir, ("loop",))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2), dpi=150)

    # Panel A: AdamW LR bowl (clean major ticks only, no overlapping minor log labels)
    if adamw:
        xs = [r["adamw_lr"] for r in adamw]
        ys = [r["val_bpb"] for r in adamw]
        axes[0].plot(xs, ys, "o-", color="#1f77b4", lw=2, markersize=6)
        best = min(adamw, key=lambda r: r["val_bpb"])
        axes[0].scatter([best["adamw_lr"]], [best["val_bpb"]], color="#d62728", s=90, zorder=5)
        axes[0].set_xscale("log")
        axes[0].set_xticks(xs)
        axes[0].set_xticklabels([_fmt_lr(v) for v in xs], fontsize=8)
        axes[0].xaxis.set_minor_formatter(NullFormatter())
        axes[0].tick_params(axis="x", which="minor", bottom=False)
        axes[0].set_title("AdamW LR Bowl (6-pt)\nWinner: 6.0e-4")
        axes[0].set_xlabel("AdamW LR (log)")
        axes[0].set_ylabel("Step-572 Val BPB")
        axes[0].grid(alpha=0.3)

    # Panel B: Split-Muon Polar5 LR bowl + NorMuon
    if muon:
        xs = [r["muon_lr"] for r in muon]
        ys = [r["val_bpb"] for r in muon]
        axes[1].plot(xs, ys, "s-", color="#2ca02c", lw=2, markersize=6, label="Polar5+CWD")
        best = min(muon, key=lambda r: r["val_bpb"])
        axes[1].scatter([best["muon_lr"]], [best["val_bpb"]], color="#d62728", s=90, zorder=5)
        if normuon:
            axes[1].scatter(
                [normuon[0]["muon_lr"]],
                [normuon[0]["val_bpb"]],
                color="#ff7f0e",
                marker="D",
                s=80,
                zorder=6,
                label="NorMuon+NS5",
            )
        axes[1].set_xscale("log")
        axes[1].set_xticks(xs)
        axes[1].set_xticklabels([_fmt_lr(v) for v in xs], fontsize=8)
        axes[1].xaxis.set_minor_formatter(NullFormatter())
        axes[1].tick_params(axis="x", which="minor", bottom=False)
        axes[1].set_title("Split-Muon Bowl (ADR-010)\nWinner: Polar5 1.5e-3")
        axes[1].set_xlabel("Muon LR (log)")
        axes[1].set_ylabel("Step-572 Val BPB")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)

    # Panel C: Loop P7a vs P7b vs Dense P5a
    labels: list[str] = []
    vals: list[float] = []
    colors: list[str] = []
    if muon:
        p5a = next((r for r in muon if abs(r["muon_lr"] - 1.5e-3) < 1e-9), None)
        if p5a:
            labels.append("Dense P5a\n(111.7M)")
            vals.append(p5a["val_bpb"])
            colors.append("#7f7f7f")
    for r in sorted(loop, key=lambda x: x["run_tag"]):
        if "p7a" in r["run_tag"]:
            labels.append("P7a Loop-μP\n(62.14M)")
            colors.append("#2ca02c")
        else:
            labels.append("P7b N_rec\n(62.14M)")
            colors.append("#9467bd")
        vals.append(r["val_bpb"])
    if vals:
        bars = axes[2].bar(labels, vals, color=colors, width=0.58)
        axes[2].set_ylim(min(vals) - 0.015, max(vals) + 0.015)
        for b, v in zip(bars, vals, strict=True):
            axes[2].text(
                b.get_x() + b.get_width() / 2,
                v + 0.001,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        axes[2].set_title("Looped Core (ADR-011)\nWinner: P7a Loop-μP")
        axes[2].set_ylabel("Step-572 Val BPB")
        axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig1_lr_bowls_adr010_adr011.{ext}")
    plt.close(fig)


def _plot_fig2_training_curves(logs_dir: Path, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=150)
    has_any_metrics = any(
        (logs_dir / f"s1_{key}_metrics.jsonl").is_file() for key, _ in ARMS_ORDER
    )
    ins_loss = axes[0].inset_axes([0.36, 0.36, 0.60, 0.56]) if has_any_metrics else None
    ins_bpb = axes[1].inset_axes([0.36, 0.36, 0.60, 0.56]) if has_any_metrics else None
    has_loss = False
    has_bpb = False

    for key, label in ARMS_ORDER:
        mpath = logs_dir / f"s1_{key}_metrics.jsonl"
        if not mpath.is_file():
            continue
        rows = [
            json.loads(line)
            for line in mpath.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rows = [r for r in rows if "abort_reason" not in r and isinstance(r.get("step"), int)]
        if not rows:
            continue
        toks_b = [r["tokens_seen"] / 1e9 for r in rows]
        losses = [r["train_loss"] for r in rows]
        stride = max(1, len(rows) // 180)
        win = 25
        sx: list[float] = []
        sy: list[float] = []
        for idx in range(0, len(rows), stride):
            lo = max(0, idx - win + 1)
            sx.append(toks_b[idx])
            sy.append(sum(losses[lo : idx + 1]) / (idx - lo + 1))
        ls = "--" if key == "arm4_hero_dualspine" else "-"
        lw = 2.0 if key == "arm4_hero_dualspine" else 1.5
        zord = 5 if key == "arm4_hero_dualspine" else 3
        axes[0].plot(sx, sy, label=label, color=PALETTE[key], lw=lw, ls=ls, zorder=zord)
        if ins_loss is not None:
            ins_loss.plot(sx, sy, color=PALETTE[key], lw=lw * 0.9, ls=ls, zorder=zord)
        has_loss = True

        vx = [r["tokens_seen"] / 1e9 for r in rows if r.get("val_bpb") is not None]
        vy = [r["val_bpb"] for r in rows if r.get("val_bpb") is not None]
        if vx:
            mk = "^" if key == "arm4_hero_dualspine" else "o"
            axes[1].plot(
                vx, vy, marker=mk, linestyle=ls, label=label, color=PALETTE[key],
                lw=lw, markersize=3.2, zorder=zord,
            )
            if ins_bpb is not None:
                ins_bpb.plot(
                    vx, vy, marker=mk, linestyle=ls, color=PALETTE[key],
                    lw=lw * 0.9, markersize=2.8, zorder=zord,
                )
            has_bpb = True

    phase_axes = [ax for ax in (axes[0], axes[1], ins_loss, ins_bpb) if ax is not None]
    for ax in phase_axes:
        ax.axvline(2.00, color="#555555", ls=":", lw=1.0, zorder=1)
        ax.axvline(2.125, color="#888888", ls="--", lw=1.0, zorder=1)

    axes[0].set_title("Smoothed Train Loss (CE nats)")
    axes[0].set_xlabel("Tokens Seen (B)")
    axes[0].set_ylabel("Train Loss")
    axes[0].grid(alpha=0.3)
    if has_loss and ins_loss is not None:
        ins_loss.set_xlim(1.80, 2.52)
        ins_loss.set_ylim(2.55, 3.32)
        ins_loss.text(2.008, 3.30, "2K→8K", fontsize=6.5, color="#444444", va="top", ha="left")
        ins_loss.text(
            2.133, 3.30, "WSD+Anneal", fontsize=6.5, color="#555555", va="top", ha="left"
        )
        ins_loss.tick_params(labelsize=6.5)
        ins_loss.set_title("Zoom: 1.8B–2.5B", fontsize=7.5)
        ins_loss.grid(alpha=0.3)
        axes[0].legend(fontsize=7.2, loc="lower left")
    elif ins_loss is not None:
        ins_loss.set_visible(False)

    axes[1].set_title("Held-Out Validation BPB")
    axes[1].set_xlabel("Tokens Seen (B)")
    axes[1].set_ylabel("Val BPB")
    axes[1].grid(alpha=0.3)
    if has_bpb and ins_bpb is not None:
        axes[1].set_ylim(0.76, 1.76)
        ins_bpb.set_xlim(1.98, 2.52)
        ins_bpb.set_ylim(0.915, 0.990)
        ins_bpb.text(2.008, 0.918, "2K→8K", fontsize=6.5, color="#444444", va="bottom", ha="left")
        ins_bpb.text(
            2.133, 0.918, "WSD+Anneal", fontsize=6.5, color="#555555", va="bottom", ha="left"
        )
        ins_bpb.tick_params(labelsize=6.5)
        ins_bpb.set_title("Zoom: 2.0B–2.5B", fontsize=7.5)
        ins_bpb.grid(alpha=0.3)
        axes[1].legend(fontsize=7.2, loc="lower left")
    elif ins_bpb is not None:
        ins_bpb.set_visible(False)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig2_training_curves.{ext}")
    plt.close(fig)


def _merge_eval_jsons(eval_dir: Path, pattern: str) -> dict[str, dict[str, Any]]:
    """Merge multi-arm and per-arm eval JSONs keyed by arm label."""
    merged: dict[str, dict[str, Any]] = {}
    if not eval_dir.is_dir():
        return merged
    arm_keys = {k for k, _ in ARMS_ORDER}
    for path in sorted(eval_dir.glob(pattern)):
        data = _load_json(path)
        if not data:
            continue
        if isinstance(data.get("arms"), dict):
            for k, v in data["arms"].items():
                if isinstance(v, dict):
                    merged[k] = v
        elif "arm_label" in data:
            merged[str(data["arm_label"])] = data
        else:
            for k, v in data.items():
                if k in arm_keys and isinstance(v, dict):
                    merged[k] = v
    return merged


def _escape_latex_usd(usd: str) -> str:
    return usd.replace("~", "\\textasciitilde{}").replace("$", "\\$")


def _escape_latex_text(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("μ", "$\\mu$")
        .replace("×", "$\\times$")
        .replace("Δ", "$\\Delta$")
        .replace("α", "$\\alpha$")
        .replace("≥", "$\\ge$")
        .replace("≤", "$\\le$")
        .replace("−", "-")
    )


def _plot_fig3_m13_popqa(logs_dir: Path, out_dir: Path) -> None:
    eval_dir = logs_dir / "eval"
    m13 = _merge_eval_jsons(eval_dir, "m13_*.json")
    popqa = _merge_eval_jsons(eval_dir, "popqa_*.json")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4), dpi=150)
    m13_arms = [(k, lbl) for k, lbl in ARMS_ORDER if k in m13]
    if m13_arms:
        cats = [
            "LAMBADA\nOpenAI",
            "LAMBADA\nStd",
            "HellaSwag\n(norm)",
            "Needle 8K\n(EM)",
            "Factual\n(EM ±1SE)",
            "Manip\n(EM ±1SE)",
        ]
        n_a = len(m13_arms)
        w = min(0.32, 0.80 / max(1, n_a))
        x = list(range(len(cats)))
        for idx, (k, lbl) in enumerate(m13_arms):
            a = m13[k]
            f_em = a["factual_vs_manipulation"]["factual"]["greedy_exact_match"]
            m_em = a["factual_vs_manipulation"]["manipulation_mean_exact_match"]
            vals = [
                a["lm_eval"]["primary"]["lambada_openai"]["acc,none"],
                a["lm_eval"]["primary"]["lambada_standard"]["acc,none"],
                a["lm_eval"]["primary"]["hellaswag"]["acc_norm,none"],
                a["needle"]["dist_gt_128_exact_match"],
                f_em,
                m_em,
            ]
            yerr = [
                0.0,
                0.0,
                0.0,
                0.0,
                math.sqrt(max(0.0, f_em * (1.0 - f_em)) / 100.0),
                math.sqrt(max(0.0, m_em * (1.0 - m_em)) / 300.0),
            ]
            offset = (idx - (n_a - 1) / 2.0) * w
            axes[0].bar(
                [i + offset for i in x],
                vals,
                w,
                yerr=yerr,
                capsize=2,
                error_kw={"elinewidth": 0.9, "alpha": 0.8},
                label=lbl,
                color=PALETTE[k],
            )
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(cats, fontsize=7.8)
        axes[0].set_ylim(0, 1.24)
        axes[0].set_ylabel("Score / Exact Match")
        axes[0].set_title("M13 Primary & Open-Gap Probes (±1 SE on Factual/Manip)")
        axes[0].legend(fontsize=6.9, loc="upper center", ncol=2, frameon=True)
        axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Δ PopQA log-prob vs Arm 0 (positive = better)
    pq_arms = [(k, lbl) for k, lbl in ARMS_ORDER if k in popqa and k != "arm0_dense_adamw"]
    if "arm0_dense_adamw" in popqa and pq_arms:
        ref = popqa["arm0_dense_adamw"]
        tiers = ["High-Freq\n(top 500)", "Long-Tail\n(bot 500)", "Overall\n(n=1,000)"]
        n_a = len(pq_arms)
        w = min(0.30, 0.78 / max(1, n_a))
        x = list(range(len(tiers)))
        axes[1].axhline(0.0, color="#1f77b4", lw=1.4, ls="--", label="Arm 0 baseline (0.0)")
        all_vals: list[float] = [0.0]
        for idx, (k, lbl) in enumerate(pq_arms):
            p = popqa[k]
            pv = [
                p["high_freq"]["mean_logprob"] - ref["high_freq"]["mean_logprob"],
                p["long_tail"]["mean_logprob"] - ref["long_tail"]["mean_logprob"],
                p["overall"]["mean_logprob"] - ref["overall"]["mean_logprob"],
            ]
            all_vals.extend(pv)
            offset = (idx - (n_a - 1) / 2.0) * w
            axes[1].bar([i + offset for i in x], pv, w, label=lbl, color=PALETTE[k])
        lo = min(all_vals) - 0.18
        hi = max(all_vals) + 0.34
        axes[1].set_ylim(lo, hi)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(tiers, fontsize=8.5)
        axes[1].set_ylabel("Δ Mean Target Log-Prob vs Arm 0\n(higher = better)")
        axes[1].set_title("PopQA Δ Log-Prob vs Arm 0 (n=1,000)")
        axes[1].legend(fontsize=7.0, loc="upper left", ncol=2, frameon=True)
        axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig3_m13_popqa_bars.{ext}")
    plt.close(fig)


def _plot_fig4_sv_vs_m12(logs_dir: Path, out_dir: Path) -> None:
    eval_dir = logs_dir / "eval"
    sv = _merge_eval_jsons(eval_dir, "sv_spectrum_*.json")
    m12 = _merge_eval_jsons(eval_dir, "m12_*.json")

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.3), dpi=150)
    sv_arms = [(k, lbl) for k, lbl in ARMS_ORDER if k in sv and "per_layer" in sv[k]]
    if sv_arms:
        for k, lbl in sv_arms:
            ranks = [v["effective_rank"] for v in sv[k]["per_layer"].values()]
            n_l = len(ranks)
            axes[0].hist(
                ranks,
                bins=18,
                density=True,
                histtype="step",
                linewidth=2.0,
                label=f"{lbl} (L={n_l})",
                color=PALETTE[k],
            )
        axes[0].set_title("Normalized Effective Rank Density\n(excl. wte, e_flat)")
        axes[0].set_xlabel("Effective Rank exp(H)")
        axes[0].set_ylabel("Density (area = 1)")
        axes[0].legend(fontsize=7.2, loc="upper left")
        axes[0].grid(alpha=0.3)

    m12_arms = [(k, lbl) for k, lbl in ARMS_ORDER if k in m12 and "quant_results" in m12[k]]
    if m12_arms:
        labels = [lbl.replace(" (", "\n(") for _, lbl in m12_arms]
        rtn = [m12[k]["quant_results"]["rtn"]["delta_bpb"] for k, _ in m12_arms]
        gptq = [m12[k]["quant_results"]["gptq_1step"]["delta_bpb"] for k, _ in m12_arms]
        x = list(range(len(m12_arms)))
        w = 0.26
        b1 = axes[1].bar(
            [i - w for i in x], rtn, w, label="INT4 g128 RTN ΔBPB", color="#d62728"
        )
        b2 = axes[1].bar(
            x, gptq, w, label="INT4 g128 GPTQ-1step ΔBPB", color="#ff7f0e"
        )
        traj_x: list[float] = []
        traj_v: list[float] = []
        for i, (k, _lbl) in enumerate(m12_arms):
            tq = m12[k]["quant_results"].get("trajectory_gptq")
            if tq is not None:
                traj_x.append(i + w)
                traj_v.append(tq["delta_bpb"])
        b3 = (
            axes[1].bar(
                traj_x, traj_v, w, label="INT4 g128 Trajectory-GPTQ ΔBPB", color="#2ca02c"
            )
            if traj_x
            else []
        )
        for bars in (b1, b2, b3):
            for b in bars:
                v = b.get_height()
                axes[1].text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.0008,
                    f"{v:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.3,
                )
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, fontsize=7.2)
        axes[1].set_ylim(0, max(rtn) * 1.28)
        axes[1].set_ylabel("ΔBPB vs FP32 (lower = better)")
        axes[1].set_title(
            "M12 INT4 Sensitivity by Arm\n(EleutherAI/lambada_openai test, disjoint 32×512)"
        )
        axes[1].legend(fontsize=7.3)
        axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig4_sv_rank_vs_m12_quant.{ext}")
    plt.close(fig)


def _build_tables(logs_dir: Path) -> tuple[str, str]:
    eval_dir = logs_dir / "eval"
    m12 = _merge_eval_jsons(eval_dir, "m12_*.json")
    m13 = _merge_eval_jsons(eval_dir, "m13_*.json")
    popqa = _merge_eval_jsons(eval_dir, "popqa_*.json")
    sv = _merge_eval_jsons(eval_dir, "sv_spectrum_*.json")
    cis = _load_json(eval_dir / "m15_bootstrap_cis.json")
    gaterq_acc = _load_json(eval_dir / "m14_gaterq_accuracy_arm3_arm4.json")
    unplug_bpb = _load_json(eval_dir / "engram_unplug_bpb_arm3_arm4.json")

    # ---- Table 1: Master 5-Arm Pretraining & M13 Summary ----
    md_t1: list[str] = []
    tex_t1: list[str] = []
    for key, label in ARMS_ORDER:
        summ = _load_json(logs_dir / f"{key}_summary.json")
        if summ is None:
            md_t1.append(
                f"| {label} | `PENDING_MONTH_2` | `PENDING_MONTH_2` | `PENDING_MONTH_2` | "
                f"`PENDING_MONTH_2` | `PENDING_MONTH_2` | `PENDING_MONTH_2` | `PENDING_MONTH_2` | "
                f"`PENDING_MONTH_2` | `PENDING_MONTH_2` |"
            )
            tex_t1.append(
                f"{_escape_latex_text(label)} & \\texttt{{PENDING\\_MONTH\\_2}} "
                f"& -- & -- & -- & -- & -- & -- & -- & -- \\\\"
            )
            continue
        ema_bpb = summ.get("ema_val_bpb", "n/a")
        m13_a = m13.get(key, {})
        lam_ppl = (
            f"{m13_a['lm_eval']['primary']['lambada_openai']['perplexity,none']:.2f}"
            if m13_a else "n/a"
        )
        hs = (
            f"{m13_a['lm_eval']['primary']['hellaswag']['acc_norm,none']:.4f}"
            if m13_a else "n/a"
        )
        needle = (
            f"{m13_a['needle']['dist_gt_128_exact_match']:.4f} / "
            f"{m13_a['needle']['dist_gt_128_mean_logprob']:.2f}"
            if m13_a else "n/a"
        )
        fact = (
            f"{m13_a['factual_vs_manipulation']['factual']['greedy_exact_match']:.2f}"
            if m13_a else "n/a"
        )
        manip = (
            f"{m13_a['factual_vs_manipulation']['manipulation_mean_exact_match']:.3f}"
            if m13_a else "n/a"
        )
        pq_a = popqa.get(key, {})
        pq_s = (
            f"{pq_a['high_freq']['mean_logprob']:.2f} / {pq_a['long_tail']['mean_logprob']:.2f}"
            if pq_a else "n/a"
        )
        sv_a = sv.get(key, {}).get("aggregate", {})
        erank = f"{sv_a['mean_effective_rank']:.2f}" if sv_a else "n/a"
        m12_a = m12.get(key, {}).get("quant_results", {})
        if m12_a:
            tq = m12_a.get("trajectory_gptq")
            if tq is not None:
                q_s = (
                    f"+{m12_a['rtn']['delta_bpb']:.4f} / "
                    f"+{m12_a['gptq_1step']['delta_bpb']:.4f} / "
                    f"+{tq['delta_bpb']:.4f}"
                )
            else:
                q_s = f"+{m12_a['rtn']['delta_bpb']:.4f} / +{m12_a['gptq_1step']['delta_bpb']:.4f}"
        else:
            q_s = "n/a"
        usd = f"${summ.get('est_usd', 0.0):.2f}" if key != "arm0_dense_adamw" else "~$8.55"
        md_t1.append(
            f"| {label} | `{ema_bpb}` | `{lam_ppl}` | `{hs}` | `{needle}` | `{fact}` / `{manip}` | "
            f"`{pq_s}` | `{erank}` | `{q_s}` | `{usd}` |"
        )
        tex_t1.append(
            f"{_escape_latex_text(label)} & {ema_bpb} & {lam_ppl} & {hs} & {needle} & "
            f"{fact}/{manip} & {pq_s} & {erank} & {q_s} & {_escape_latex_usd(usd)} \\\\"
        )

    md_sections: list[str] = [
        "# Stage 1 `M15` Auto-Generated Summary Tables",
        "",
        "## Table 1 — Master 5-Arm Pretraining & `M13` Summary",
        "*(M12 `ΔBPB` evaluated on `EleutherAI/lambada_openai` test, disjoint `32×512` split, "
        "`61,420` UTF-8 bytes; looped core = `2 + 4×3 + 2` `LPT ω=128`.)*",
        "",
        "| Arm | EMA `val_bpb` | `lambada_openai` PPL | `hellaswag` `acc_norm` | "
        "`8K` Needle `EM / lp` | `Fact / Manip` EM | PopQA `lp (HF / LT)` | SV `eff_rank` | "
        "`M12 ΔBPB (RTN / GPTQ / Traj)` | Est. USD |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *md_t1,
        "",
    ]
    tex_sections: list[str] = [
        "% Auto-generated by scripts/build_m15_report.py",
        "% Table 1: Master 5-Arm Pretraining & M13 Summary",
        "\\begin{tabular}{lccccccccc}",
        "\\toprule",
        "Arm & EMA BPB & LAMBADA & HellaSwag & Needle (EM/lp) & Fact/Manip & "
        "PopQA (HF/LT) & EffRank & M12 $\\Delta$BPB & USD \\\\",
        "\\midrule",
        *tex_t1,
        "\\bottomrule",
        "\\end{tabular}",
        "",
    ]

    # ---- Table 2: Paired Bootstrap 95% CIs ----
    if cis and "pairs" in cis:
        md_t2: list[str] = []
        tex_t2: list[str] = []
        for _pk, pv in cis["pairs"].items():
            desc = pv["description"]
            fw = pv["fineweb_val_bpb"]
            ph = pv["popqa_high_freq_lp"]
            pl = pv["popqa_long_tail_lp"]
            nd = pv["needle_n100_lp"]
            hs = pv["hellaswag_acc_norm_analytical"]
            tie_lbl = "TIE" if fw["stat_tie"] else "SIG"
            md_t2.append(
                f"| {desc} | `{fw['delta']:+.4f} [{fw['ci_lo']:+.4f}, {fw['ci_hi']:+.4f}]` "
                f"(**{tie_lbl}**) | "
                f"`{ph['delta']:+.2f} [{ph['ci_lo']:+.2f}, {ph['ci_hi']:+.2f}]` | "
                f"`{pl['delta']:+.2f} [{pl['ci_lo']:+.2f}, {pl['ci_hi']:+.2f}]` | "
                f"`{nd['delta']:+.3f} [{nd['ci_lo']:+.3f}, {nd['ci_hi']:+.3f}]` | "
                f"`{hs['delta']:+.4f} [{hs['ci_lo']:+.4f}, {hs['ci_hi']:+.4f}]` |"
            )
            tex_t2.append(
                f"{_escape_latex_text(desc)} & {fw['delta']:+.4f} "
                f"[{fw['ci_lo']:+.4f}, {fw['ci_hi']:+.4f}] ({tie_lbl}) & "
                f"{ph['delta']:+.2f} [{ph['ci_lo']:+.2f}, {ph['ci_hi']:+.2f}] & "
                f"{pl['delta']:+.2f} [{pl['ci_lo']:+.2f}, {pl['ci_hi']:+.2f}] & "
                f"{nd['delta']:+.3f} [{nd['ci_lo']:+.3f}, {nd['ci_hi']:+.3f}] & "
                f"{hs['delta']:+.4f} [{hs['ci_lo']:+.4f}, {hs['ci_hi']:+.4f}] \\\\"
            )
        md_sections.extend([
            "## Table 2 — Paired Bootstrap 95% CIs (`B=2000`, `seed=42`)",
            "*(FineWeb-Val BPB over 64 disjoint 512-tok chunks; PopQA `n=1,000`; Needle `n=100` "
            "stratified; HellaSwag analytical two-proportion binomial from `n=10,042`. "
            "`|ΔBPB| ≤ 0.003` or CI crossing `0` marked **TIE**.)*",
            "",
            "| Pairwise Contrast | `Δ FineWeb-Val BPB` | `Δ PopQA HF lp` | `Δ PopQA LT lp` | "
            "`Δ Needle lp (n=100)` | `Δ HellaSwag norm` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            *md_t2,
            "",
        ])
        tex_sections.extend([
            "% Table 2: Paired Bootstrap 95% CIs (B=2000, seed=42)",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "Contrast & $\\Delta$ FW-Val BPB & $\\Delta$ PopQA HF & $\\Delta$ PopQA LT & "
            "$\\Delta$ Needle lp & $\\Delta$ HellaSwag \\\\",
            "\\midrule",
            *tex_t2,
            "\\bottomrule",
            "\\end{tabular}",
            "",
        ])

    # ---- Table 3: Uniform M14 sm_75 Profile + GateRQ Accuracy Audit ----
    m14_entries_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    for p in sorted(eval_dir.glob("m14_*_sm75.json")):
        d = _load_json(p)
        if not d or "entries" not in d:
            continue
        for e in d["entries"]:
            m14_entries_by_arm.setdefault(e["arm"], {})[e["mode"]] = e
    if m14_entries_by_arm:
        md_t3: list[str] = []
        tex_t3: list[str] = []
        for key, _lbl in ARMS_ORDER:
            modes = m14_entries_by_arm.get(key, {})
            if not modes:
                continue
            for mname in (
                "fp32",
                "bf16",
                "triton_w4",
                "fp32_mapped_uva_fp16_ovl",
                "fp32_pinned_h2d_fp16",
                "fp32_pinned_h2d_int8",
                "fp32_gaterq",
            ):
                e = modes.get(mname)
                if e is None:
                    continue
                tp = e["throughput"]
                kv_s = (
                    f"{int(e['kv_scaling']['empirical_kv_bytes_per_tok']):,}"
                    if "kv_scaling" in e else "—"
                )
                thr = "True" if tp["throttling_suspected"] else "False"
                md_t3.append(
                    f"| {ARMS_SHORT[key]} | `{mname}` | `{kv_s}` | "
                    f"`{tp['torch_peak_allocated_mib']:.1f}` | `{tp['nvidia_smi_used_mib']:.0f}` | "
                    f"`{tp['decode_tok_per_s']:.2f}` | `{thr}` |"
                )
                arm_tex = _escape_latex_text(ARMS_SHORT[key])
                m_tex = _escape_latex_text(mname)
                tex_t3.append(
                    f"{arm_tex} & \\texttt{{{m_tex}}}"
                    f" & {kv_s} & {tp['torch_peak_allocated_mib']:.1f} & "
                    f"{tp['nvidia_smi_used_mib']:.0f} & {tp['decode_tok_per_s']:.2f} & {thr} \\\\"
                )
        md_sections.extend([
            "## Table 3 — Uniform `M14` `sm_75` Profile (`throttled=False`) & `GateRQ` Accuracy",
            "",
            "| Arm | Mode | `KV B/tok` | `torch_alloc MiB` | `smi MiB` | `tok/s` | Throttled |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            *md_t3,
            "",
        ])
        tex_sections.extend([
            "% Table 3: Uniform M14 sm_75 Profile",
            "\\begin{tabular}{llccccc}",
            "\\toprule",
            "Arm & Mode & KV B/tok & Alloc MiB & SMI MiB & tok/s & Throttled \\\\",
            "\\midrule",
            *tex_t3,
            "\\bottomrule",
            "\\end{tabular}",
            "",
        ])
    if gaterq_acc and "arms" in gaterq_acc:
        md_gq: list[str] = []
        tex_gq: list[str] = []
        for key in ("arm3_dense_engram", "arm4_hero_dualspine"):
            arm_d = gaterq_acc["arms"].get(key)
            if not arm_d:
                continue
            for mname in ("fp16", "int8", "gaterq_1bit", "gaterq_refined"):
                md_v = arm_d["modes"][mname]
                dpq = md_v["delta_popqa_lp_vs_fp16"]
                md_gq.append(
                    f"| {ARMS_SHORT[key]} | `{mname}` | `{md_v['table_vram_mib']:.2f}` | "
                    f"`{md_v['host_ram_mib']:.2f}` | `{md_v['delta_bpb_vs_fp16']:+.6f}` | "
                    f"`{dpq['high_freq']:+.3f} / {dpq['long_tail']:+.3f}` |"
                )
                tex_gq.append(
                    f"{_escape_latex_text(ARMS_SHORT[key])} & "
                    f"\\texttt{{{_escape_latex_text(mname)}}} & {md_v['table_vram_mib']:.2f} & "
                    f"{md_v['host_ram_mib']:.2f} & {md_v['delta_bpb_vs_fp16']:+.6f} & "
                    f"{dpq['high_freq']:+.3f} / {dpq['long_tail']:+.3f} \\\\"
                )
        md_sections.extend([
            "### Table 3b — `GateRQ` vs `INT8` vs `FP16` Engram Accuracy "
            "(`lambada_openai` `32×512` & `PopQA n=1,000`)",
            "",
            "| Arm | Backend | Table VRAM MiB | Host RAM MiB | `ΔBPB vs FP16` | "
            "`ΔPopQA lp (HF / LT)` |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
            *md_gq,
            "",
        ])
        tex_sections.extend([
            "% Table 3b: GateRQ vs INT8 vs FP16 Engram Accuracy",
            "\\begin{tabular}{llcccc}",
            "\\toprule",
            "Arm & Backend & VRAM MiB & RAM MiB & $\\Delta$BPB & $\\Delta$PopQA (HF/LT) \\\\",
            "\\midrule",
            *tex_gq,
            "\\bottomrule",
            "\\end{tabular}",
            "",
        ])

    # ---- Table 4: α_t=0 Causal Engram Unplug & M12 Looped Settling Audit ----
    if unplug_bpb and "arms" in unplug_bpb:
        md_t4: list[str] = []
        tex_t4: list[str] = []
        for key in ("arm3_dense_engram", "arm4_hero_dualspine"):
            up_b = unplug_bpb["arms"].get(key)
            ab = m13.get(key, {}).get("engram_unplug_ablation")
            if not up_b or not ab:
                continue
            df = ab["delta"]["factual_mean_logprob"]
            dm = ab["delta"]["manipulation_mean_logprob"]
            dn = ab["delta"]["needle_mean_logprob"]
            ratio = abs(df) / max(abs(dn), 1e-9)
            md_t4.append(
                f"| {ARMS_SHORT[key]} | `+{up_b['delta']['bpb']:.4f}` | "
                f"`{df:+.4f}` | `{dm:+.4f}` | `{dn:+.4f}` | **`{ratio:.1f}×`** |"
            )
            tex_t4.append(
                f"{_escape_latex_text(ARMS_SHORT[key])} & +{up_b['delta']['bpb']:.4f} & "
                f"{df:+.4f} & {dm:+.4f} & {dn:+.4f} & {ratio:.1f}$\\times$ \\\\"
            )
        md_sections.extend([
            "## Table 4 — `α_t = 0` Causal Engram Unplug & `M12` Looped Settling Audit",
            "",
            "| Arm | `ΔBPB` (`lambada 32×512`) | `Δfactual_lp` | `Δmanip_lp` | `Δneedle_lp` | "
            "`|Δfact| / |Δneedle|` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            *md_t4,
            "",
        ])
        tex_sections.extend([
            "% Table 4: Causal Engram Unplug",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "Arm & $\\Delta$BPB & $\\Delta$Fact & $\\Delta$Manip & $\\Delta$Needle & Ratio \\\\",
            "\\midrule",
            *tex_t4,
            "\\bottomrule",
            "\\end{tabular}",
            "",
        ])
    looped_m12 = [
        (k, m12[k]["settling_audit"])
        for k in ("arm2_loop_lpt", "arm4_hero_dualspine")
        if k in m12 and isinstance(m12[k].get("settling_audit"), dict)
    ]
    if looped_m12:
        md_sa: list[str] = []
        tex_sa: list[str] = []
        for k, sa in looped_m12:
            for meth in ("fp32", "rtn", "gptq_1step", "trajectory_gptq"):
                s = sa[meth]
                md_sa.append(
                    f"| {ARMS_SHORT[k]} | `{meth}` | `{s['max_contraction_ratio']:.4f}` | "
                    f"`{s['contraction_ratio'][-1]:.4f}` | `{s['diverged']}` |"
                )
                tex_sa.append(
                    f"{_escape_latex_text(ARMS_SHORT[k])} & "
                    f"\\texttt{{{_escape_latex_text(meth)}}} & {s['max_contraction_ratio']:.4f} & "
                    f"{s['contraction_ratio'][-1]:.4f} & {s['diverged']} \\\\"
                )
        md_sections.extend([
            "### Table 4b — `M12` Looped Settling Audit (`max_loops=6`, `t=1..6`)",
            "",
            "| Arm | Quant Method | Max Contraction Ratio | Final Ratio (`t=5→6`) | Diverged |",
            "| :--- | :--- | :---: | :---: | :---: |",
            *md_sa,
            "",
        ])
        tex_sections.extend([
            "% Table 4b: M12 Looped Settling Audit",
            "\\begin{tabular}{llccc}",
            "\\toprule",
            "Arm & Method & Max Ratio & Final Ratio & Diverged \\\\",
            "\\midrule",
            *tex_sa,
            "\\bottomrule",
            "\\end{tabular}",
            "",
        ])

    return "\n".join(md_sections), "\n".join(tex_sections)


def build_report(logs_dir: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    _plot_fig1_lr_bowls(logs_dir / "pilots", out_dir)
    _plot_fig2_training_curves(logs_dir, out_dir)
    _plot_fig3_m13_popqa(logs_dir, out_dir)
    _plot_fig4_sv_vs_m12(logs_dir, out_dir)
    md, tex = _build_tables(logs_dir)
    (out_dir / "tables.md").write_text(md, encoding="utf-8")
    (out_dir / "tables.tex").write_text(tex, encoding="utf-8")
    return sorted(out_dir.iterdir())


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 1 M15 plots and tables.")
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    outputs = build_report(args.logs_dir, args.out_dir)
    print(f"Generated {len(outputs)} artifacts in {args.out_dir}:")
    for p in outputs:
        print(f"  - {p.name} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
