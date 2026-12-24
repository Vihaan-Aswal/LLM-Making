"""Idempotent Stage 1 M15 Report & Plot Pipeline (Wave 2).

Ingests:
  - logs/pilots/{adamw,adamw_low,muon,muon_low,normuon,loop}_summary.json
  - logs/arm*_summary.json & logs/s1_*_metrics.jsonl
  - logs/eval/{m12,m13,m14,popqa,sv_spectrum}_*.json

Outputs to reports/m15/ (or --out-dir):
  - fig1_lr_bowls_adr010_adr011.{png,svg}
  - fig2_training_curves.{png,svg}
  - fig3_m13_popqa_bars.{png,svg}
  - fig4_sv_rank_vs_m12_quant.{png,svg}
  - tables.md & tables.tex (with PENDING_MONTH_2 slots auto-filled when Arm 2-4 logs land)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOGS_DIR = REPO_ROOT / "logs"
DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "m15"

ARMS_ORDER: tuple[tuple[str, str], ...] = (
    ("arm0_dense_adamw", "Arm 0 (Dense AdamW)"),
    ("arm1_dense_muon", "Arm 1 (Dense Polar5)"),
    ("arm2_loop_lpt", "Arm 2 (Loop-μP LPT)"),
    ("arm3_dense_engram", "Arm 3 (Dense+Engram)"),
    ("arm4_hero_dualspine", "Arm 4 (Hero Dual-Spine)"),
)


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


def _plot_fig1_lr_bowls(pilots_dir: Path, out_dir: Path) -> None:
    adamw = sorted(
        _load_pilot_rows(pilots_dir, ("adamw", "adamw_low")), key=lambda r: r["adamw_lr"]
    )
    muon = sorted(_load_pilot_rows(pilots_dir, ("muon", "muon_low")), key=lambda r: r["muon_lr"])
    normuon = _load_pilot_rows(pilots_dir, ("normuon",))
    loop = _load_pilot_rows(pilots_dir, ("loop",))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=150)

    # Panel A: AdamW LR bowl
    if adamw:
        xs = [r["adamw_lr"] for r in adamw]
        ys = [r["val_bpb"] for r in adamw]
        axes[0].plot(xs, ys, "o-", color="#1f77b4", lw=2, markersize=6)
        best = min(adamw, key=lambda r: r["val_bpb"])
        axes[0].scatter([best["adamw_lr"]], [best["val_bpb"]], color="#d62728", s=90, zorder=5)
        axes[0].set_xscale("log")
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
        ymin = min(vals) - 0.015
        ymax = max(vals) + 0.015
        axes[2].set_ylim(ymin, ymax)
        for b, v in zip(bars, vals, strict=True):
            axes[2].text(b.get_x() + b.get_width() / 2, v + 0.001, f"{v:.4f}",
                         ha="center", va="bottom", fontsize=8)
        axes[2].set_title("Looped Core (ADR-011)\nWinner: P7a Loop-μP")
        axes[2].set_ylabel("Step-572 Val BPB")
        axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig1_lr_bowls_adr010_adr011.{ext}")
    plt.close(fig)


def _plot_fig2_training_curves(logs_dir: Path, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), dpi=150)
    palette = {
        "arm0_dense_adamw": "#1f77b4",
        "arm1_dense_muon": "#2ca02c",
        "arm2_loop_lpt": "#9467bd",
        "arm3_dense_engram": "#ff7f0e",
        "arm4_hero_dualspine": "#d62728",
    }
    for key, label in ARMS_ORDER:
        mpath = logs_dir / f"s1_{key}_metrics.jsonl"
        if not mpath.is_file():
            continue
        rows = [json.loads(line) for line in mpath.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        rows = [r for r in rows if "abort_reason" not in r and isinstance(r.get("step"), int)]
        if not rows:
            continue
        toks_b = [r["tokens_seen"] / 1e9 for r in rows]
        losses = [r["train_loss"] for r in rows]
        # Downsample smoothed train loss by stride 50
        stride = max(1, len(rows) // 180)
        win = 25
        sx: list[float] = []
        sy: list[float] = []
        for idx in range(0, len(rows), stride):
            lo = max(0, idx - win + 1)
            sx.append(toks_b[idx])
            sy.append(sum(losses[lo : idx + 1]) / (idx - lo + 1))
        axes[0].plot(sx, sy, label=label, color=palette[key], lw=1.6)

        vx = [r["tokens_seen"] / 1e9 for r in rows if r.get("val_bpb") is not None]
        vy = [r["val_bpb"] for r in rows if r.get("val_bpb") is not None]
        if vx:
            axes[1].plot(vx, vy, "o-", label=label, color=palette[key], lw=1.8, markersize=3.5)

    axes[0].set_title("Smoothed Train Loss (CE nats)")
    axes[0].set_xlabel("Tokens Seen (B)")
    axes[0].set_ylabel("Train Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Held-Out Validation BPB")
    axes[1].set_xlabel("Tokens Seen (B)")
    axes[1].set_ylabel("Val BPB")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig2_training_curves.{ext}")
    plt.close(fig)


def _plot_fig3_m13_popqa(logs_dir: Path, out_dir: Path) -> None:
    m13 = _load_json(logs_dir / "eval" / "m13_arm0_vs_arm1_eval.json")
    popqa = _load_json(logs_dir / "eval" / "popqa_arm0_vs_arm1.json")

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1), dpi=150)
    if m13:
        cats = ["lambada_openai\n(acc)", "lambada_std\n(acc)", "hellaswag\n(acc_norm)",
                "Needle 8K\n(EM)", "Factual\n(EM)", "Manip\n(EM)"]
        a0 = m13["arm0_dense_adamw"]
        a1 = m13["arm1_dense_muon"]
        v0 = [
            a0["lm_eval"]["primary"]["lambada_openai"]["acc,none"],
            a0["lm_eval"]["primary"]["lambada_standard"]["acc,none"],
            a0["lm_eval"]["primary"]["hellaswag"]["acc_norm,none"],
            a0["needle"]["dist_gt_128_exact_match"],
            a0["factual_vs_manipulation"]["factual"]["greedy_exact_match"],
            a0["factual_vs_manipulation"]["manipulation_mean_exact_match"],
        ]
        v1 = [
            a1["lm_eval"]["primary"]["lambada_openai"]["acc,none"],
            a1["lm_eval"]["primary"]["lambada_standard"]["acc,none"],
            a1["lm_eval"]["primary"]["hellaswag"]["acc_norm,none"],
            a1["needle"]["dist_gt_128_exact_match"],
            a1["factual_vs_manipulation"]["factual"]["greedy_exact_match"],
            a1["factual_vs_manipulation"]["manipulation_mean_exact_match"],
        ]
        x = list(range(len(cats)))
        w = 0.36
        axes[0].bar([i - w / 2 for i in x], v0, w, label="Arm 0 (AdamW)", color="#1f77b4")
        axes[0].bar([i + w / 2 for i in x], v1, w, label="Arm 1 (Polar5)", color="#2ca02c")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(cats, fontsize=8)
        axes[0].set_ylim(0, 1.12)
        axes[0].set_ylabel("Score / Exact Match")
        axes[0].set_title("M13 Primary & Open-Gap Probes")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="y", alpha=0.3)

    if popqa:
        tiers = ["High-Freq\n(top 500)", "Long-Tail\n(bot 500)", "Overall\n(n=1000)"]
        p0 = popqa["arms"]["arm0_dense_adamw"]
        p1 = popqa["arms"]["arm1_dense_muon"]
        pv0 = [p0["high_freq"]["mean_logprob"], p0["long_tail"]["mean_logprob"],
               p0["overall"]["mean_logprob"]]
        pv1 = [p1["high_freq"]["mean_logprob"], p1["long_tail"]["mean_logprob"],
               p1["overall"]["mean_logprob"]]
        x = list(range(len(tiers)))
        w = 0.36
        axes[1].bar([i - w / 2 for i in x], pv0, w, label="Arm 0 (AdamW)", color="#1f77b4")
        axes[1].bar([i + w / 2 for i in x], pv1, w, label="Arm 1 (Polar5)", color="#2ca02c")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(tiers, fontsize=8.5)
        axes[1].set_ylabel("Mean Target Log-Prob (higher = better)")
        axes[1].set_title("PopQA Stratified by s_pop (n=1,000)")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig3_m13_popqa_bars.{ext}")
    plt.close(fig)


def _plot_fig4_sv_vs_m12(logs_dir: Path, out_dir: Path) -> None:
    sv = _load_json(logs_dir / "eval" / "sv_spectrum_arm0_vs_arm1.json")
    m12 = _load_json(logs_dir / "eval" / "m12_arm0_vs_arm1_quant.json")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), dpi=150)
    if sv:
        a0 = sv["arms"]["arm0_dense_adamw"]["per_layer"]
        a1 = sv["arms"]["arm1_dense_muon"]["per_layer"]
        r0 = [v["effective_rank"] for v in a0.values()]
        r1 = [v["effective_rank"] for v in a1.values()]
        axes[0].hist(r0, bins=20, alpha=0.65, label="Arm 0 (AdamW)", color="#1f77b4")
        axes[0].hist(r1, bins=20, alpha=0.65, label="Arm 1 (Polar5)", color="#2ca02c")
        axes[0].set_title("Effective Rank Across 112 Linears\n(excl. wte)")
        axes[0].set_xlabel("Effective Rank exp(H)")
        axes[0].set_ylabel("Layer Count")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)

    if sv and m12:
        labels = ["Arm 0\n(AdamW)", "Arm 1\n(Polar5)"]
        rtn = [
            m12["arms"]["arm0_dense_adamw"]["quant_results"]["rtn"]["delta_bpb"],
            m12["arms"]["arm1_dense_muon"]["quant_results"]["rtn"]["delta_bpb"],
        ]
        gptq = [
            m12["arms"]["arm0_dense_adamw"]["quant_results"]["gptq_1step"]["delta_bpb"],
            m12["arms"]["arm1_dense_muon"]["quant_results"]["gptq_1step"]["delta_bpb"],
        ]
        x = [0, 1]
        w = 0.34
        b1 = axes[1].bar(
            [i - w / 2 for i in x], rtn, w, label="INT4 g128 RTN ΔBPB", color="#d62728"
        )
        b2 = axes[1].bar(
            [i + w / 2 for i in x], gptq, w, label="INT4 g128 GPTQ-1step ΔBPB", color="#2ca02c"
        )
        for bars in (b1, b2):
            for b in bars:
                v = b.get_height()
                axes[1].text(b.get_x() + b.get_width() / 2, v + 0.0008, f"{v:.4f}",
                             ha="center", va="bottom", fontsize=8)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels)
        axes[1].set_ylim(0, max(rtn) * 1.25)
        axes[1].set_ylabel("ΔBPB vs FP32 (lower = better)")
        axes[1].set_title("M12 INT4 Sensitivity vs Effective Rank\n(345.4 vs 410.7)")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig4_sv_rank_vs_m12_quant.{ext}")
    plt.close(fig)


def _build_tables(logs_dir: Path) -> tuple[str, str]:
    m12 = _load_json(logs_dir / "eval" / "m12_arm0_vs_arm1_quant.json") or {}
    m13 = _load_json(logs_dir / "eval" / "m13_arm0_vs_arm1_eval.json") or {}
    popqa = _load_json(logs_dir / "eval" / "popqa_arm0_vs_arm1.json") or {}
    sv = _load_json(logs_dir / "eval" / "sv_spectrum_arm0_vs_arm1.json") or {}

    md_rows: list[str] = []
    tex_rows: list[str] = []
    for key, label in ARMS_ORDER:
        summ = _load_json(logs_dir / f"{key}_summary.json")
        if summ is None:
            md_rows.append(
                f"| {label} | `PENDING_MONTH_2` | `PENDING_MONTH_2` | `PENDING_MONTH_2` | "
                f"`PENDING_MONTH_2` | `PENDING_MONTH_2` | `PENDING_MONTH_2` | `PENDING_MONTH_2` |"
            )
            tex_rows.append(
                f"{label} & \\texttt{{PENDING\\_MONTH\\_2}} & -- & -- & -- & -- & -- & -- \\\\"
            )
            continue
        ema_bpb = summ.get("ema_val_bpb", "n/a")
        m13_a = m13.get(key, {})
        lam_ppl = (
            f"{m13_a['lm_eval']['primary']['lambada_openai']['perplexity,none']:.2f}"
            if m13_a else "n/a"
        )
        needle = f"{m13_a['needle']['dist_gt_128_exact_match']:.4f}" if m13_a else "n/a"
        pq_a = popqa.get("arms", {}).get(key, {})
        pq_s = (
            f"{pq_a['high_freq']['mean_logprob']:.2f} / {pq_a['long_tail']['mean_logprob']:.2f}"
            if pq_a else "n/a"
        )
        sv_a = sv.get("arms", {}).get(key, {}).get("aggregate", {})
        erank = f"{sv_a['mean_effective_rank']:.2f}" if sv_a else "n/a"
        m12_a = m12.get("arms", {}).get(key, {}).get("quant_results", {})
        q_s = (
            f"+{m12_a['rtn']['delta_bpb']:.4f} / +{m12_a['gptq_1step']['delta_bpb']:.4f}"
            if m12_a else "n/a"
        )
        usd = f"${summ.get('est_usd', 0.0):.2f}" if key != "arm0_dense_adamw" else "~$8.55"
        md_rows.append(
            f"| {label} | `{ema_bpb}` | `{lam_ppl}` | `{needle}` | `{pq_s}` | `{erank}` | "
            f"`{q_s}` | `{usd}` |"
        )
        tex_rows.append(
            f"{label} & {ema_bpb} & {lam_ppl} & {needle} & {pq_s} & {erank} & {q_s} & \\{usd} \\\\"
        )

    md = "\n".join([
        "# Stage 1 `M15` Auto-Generated Summary Tables",
        "",
        "| Arm | EMA `val_bpb` | `lambada_openai` PPL | Needle `dist>128` | "
        "PopQA lp (`HF / LT`) | SV `eff_rank` | `M12` `ΔBPB` (`RTN / GPTQ`) | Est. USD |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *md_rows,
        "",
    ])
    tex = "\n".join([
        "% Auto-generated by scripts/build_m15_report.py",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Arm & EMA BPB & LAMBADA PPL & Needle & PopQA lp (HF/LT) & SV EffRank & "
        "M12 $\\Delta$BPB & USD \\\\",
        "\\midrule",
        *tex_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "",
    ])
    return md, tex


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
