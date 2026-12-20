# P01 — mHC: Manifold-Constrained Hyper-Connections

- **Source Type:** Primary Paper (arXiv:2512.24880v2, peer-review status not stated in primary)
- **Authors / Lab / Origin:** Zhenda Xie*, Yixuan Wei*, Huanqi Cao*, Chenggang Zhao, Chengqi Deng, Jiashi Li, Damai Dai, Huazuo Gao, Jiang Chang, Kuai Yu, Liang Zhao, Shangyan Zhou, Zhean Xu, Zhengyan Zhang, Wangding Zeng, Shengding Hu, Yuqing Wang, Jingyang Yuan, Lean Wang, Wenfeng Liang | DeepSeek-AI | China | Dec 2025 (arXiv v1 Dec 2025; v2 5 Jan 2026 [cs.CL], PDF p.1; *core contributors)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2512.24880 | `research/pdfs/P01_2512.24880_mhc.pdf` (635,294 B, 19 pp.; HTML snapshot `research/pdfs/P01_2512.24880_mhc.html`, 305,866 B; extracted text `research/pdfs/P01_extracted.txt` via pypdf 7.3.1)
- **Pillar(s):** Pillar 1 (Primary)
- **Project Stage Relevance:** Stage 1 (100M–150M from-scratch ablation candidate: macro-topology / residual-stream width) and Stage 2 (0.6B–4B) — as a *tested-at-3B+, untested-below-3B* hypothesis; see §5
- **Recency & Supersession Check:** Current Dec 2026 within its lineage: DeepSeek Dec-2025/Jan-2026 successor to Hyper-Connections (Zhu et al. 2024, cited §1–2). Successor verified 2026-12-13: DeepSeek-V4.1-Flash (arXiv:2609.19969, submitted 17 Sep 2026; HTML fetched 2026-12-13) upgrades “the original mHC (Xie et al., 2026) design to Single-Pass mHC” with a Mega-mHC kernel; HF card `deepseek-ai/DeepSeek-V4.1-Flash` README (fetched 2026-12-13) likewise lists “Single-Pass mHC (revised residual-stream mixing with an efficient Mega-mHC kernel)” — see §7. Single-Pass details are from those successor sources, not this primary (which predates them).
- **Verification Status:** Full Text + Ablations Verified (local PDF + HTML read end-to-end: method §3–4, experiments §5, Appendix Table 5). All paper numbers below are **Self-Reported** (DeepSeek-AI, in-house, no independent replication in primary); derived arithmetic is tagged **Derived**; items absent from primary are tagged [UNVERIFIED — CHECK PDF].
  Successor Single-Pass mHC claim verified 2026-12-13 against arXiv:2609.19969 listing/HTML and the HF DeepSeek-V4.1-Flash README (see §7).

> **Specific questions answered up front**
> 1. **vs vanilla Hyper-Connections, what breaks / what fixes?** HC’s unconstrained `H^res` breaks the identity-mapping / mean-conservation property over depth (composite product amplifies signals, §3.1), and its `n`-stream design costs ~`n×` memory traffic (§3.2, Table 2). mHC fixes the first by projecting `H^res` onto the Birkhoff polytope (doubly stochastic, §4.1–4.2) and mitigates the second with fused kernels + recompute + DualPipe overlap (§4.3) — it does **not** remove the `n×` stream; it makes it affordable at large scale.
> 2. **Sinkhorn cost at n=4?** Fixed `t_max=20` iterations, no tolerance criterion stated (§4.2, Table 5). Per token per sublayer: `exp` on 4×4 + 20×(row-norm + col-norm) on 16 elements ≈ 640 elementwise rescalings — FLOP-trivial vs the `C`-wide matmuls, but launch-/autograd-bound in unfused PyTorch (§3 below, Derived).
> 3. **Any small-scale (<4B) evidence?** Yes but narrow: a **2.97B-total / 612M-active MoE** (§5.1, Table 5) in compute- and token-scaling curves (Fig. 6), **no <3B run, no dense (non-MoE) run, no single-GPU/4GB run** in primary.

---

## 1. Executive Verdict (Why This Made the Cut)

**Adopt as a Stage-1 ablation arm, not as a default.** mHC is the principled repair of Hyper-Connections: keep HC’s `n`-stream topology (which the paper’s own ablation credits mostly to `H^res`, Table 1) but force `H^res` to be doubly stochastic so the cross-layer composite stays mean-preserving and non-expansive (§4.1, Eq. 6). Self-Reported evidence is large-scale only: 27B MoE final loss −0.021 vs baseline (§5.2, Fig. 5) with 8/8 downstream benchmarks above baseline (Table 4), at a claimed 6.7% extra training time for `n=4` — **only with** TileLang fused kernels, selective recompute, and DualPipe overlap (§4.3). That 6.7% figure will not transfer to unfused PyTorch on a 4GB GTX 1650 Ti; budget the stream/recompute cost honestly (§5).

For this project the value is concentrated in one testable claim: *constraining the residual mixing matrix restores depth-stable signal propagation without giving up HC’s gain*. That claim is mechanistically sound (closure of doubly stochastic matrices under multiplication, §4.1) and directly measurable at 100M–150M by logging forward/backward Amax gain (paper’s metric, §3.1/Fig. 3, §5.4/Fig. 7). The risk is systems cost at `n=4` on 4GB and zero published evidence below 3B total params.

- **Verdict:** CONDITIONAL ABLATION (Stage 1), `n∈{2,4}` vs vanilla residual vs unconstrained HC control; do not ship as Stage-2 default until small-scale + VRAM/tok·s data exist (§8).

## 2. First-Principles Mechanism (Zero Buzzword Soup)

Standard residual (Eq. 1, §1): `x_{l+1} = x_l + F(x_l, W_l)`, `x∈R^C`. Unrolled (Eq. 2): `x_L = x_l + Σ_{i=l}^{L-1} F(x_i,W_i)` — the bare `x_l` term is the **identity mapping**: shallow signal reaches depth unmodified, which He et al. (2016b, cited §1) link to stable large-scale training.

HC widens the stream to `n` copies, `x_l∈R^{n×C}` (§3), and replaces Eq. 1 with (Eq. 3, §1):

```
x_{l+1} = H^res_l x_l + (H^post_l)^T F(H^pre_l x_l, W_l)
H^res_l ∈ R^{n×n}   (mix streams)      H^pre_l, H^post_l ∈ R^{1×n}  (read / write)
```

Unrolled (Eq. 4, §1), the shallow→deep path becomes the product `∏_{i=1}^{L-l} H^res_{L-i} x_l` plus per-layer writes carried through suffix products. **Breakage:** unconstrained learnable `H^res` need not preserve the cross-stream mean, so this product can amplify or attenuate without bound in both forward (row sums) and backward (column sums) directions (§1, §3.1). The paper’s diagnostic is the **Amax Gain Magnitude** — max absolute row sum (forward) / column sum (backward) of the composite, averaged over tokens (§3.1, Fig. 3 caption). In HC this reaches peaks of ~3000 (§3.1 text; Fig. 3b, 27B) vs the ideal 1, and HC shows a loss surge “around the 12k step” correlated with grad-norm instability (§3.1; Fig. 2, 27B: loss gap vs mHC up to ~0.012 on the plotted axis).

**Fix (§4.1):** constrain `H^res_l ∈ M^res`, the Birkhoff polytope of doubly stochastic matrices (Eq. 6):

```
M^res = P_{M^res}(H^res_l) ≔ { H ∈ R^{n×n} | H·1_n = 1_n,  1_n^T·H = 1_n^T,  H ≥ 0 }
```

Three stated properties (§4.1): (1) **norm preservation** — spectral norm `‖H^res_l‖₂ ≤ 1`, non-expansive, mitigates gradient explosion; (2) **compositional closure** — products of doubly stochastic matrices are doubly stochastic, so the full-depth composite keeps the conservation property; (3) **geometry** — Birkhoff polytope = convex hull of permutation matrices, so `H x` is a convex combination of stream permutations, monotonically mixing streams. At `n=1` the constraint degenerates to scalar 1, recovering the original identity mapping (§4.1). Additionally (§4.1, end): `H^pre, H^post` are constrained **non-negative** to prevent signal cancellation from composing ± coefficients.

Caveat carried through §5.4: practice uses 20 Sinkhorn iterations (§4.2), so the constraint is only approximate — composite Amax gain deviates from 1 but stays bounded (max ≈1.6, §5.4/Fig. 7b) vs HC’s ~3000.

## 3. Exact Method, Math & Implementation Spec

### 3.1 Parameterization (mHC, §4.2 Eq. 7–8) — differs from HC Eq. 5

HC (Eq. 5, §3) computes dynamic+static maps as `α·tanh(θ·RMSNorm(x_l)^T)+b` per map, with `θ^pre,θ^post∈R^{1×C}`, `θ^res∈R^{n×C}`, static biases `b^pre,b^post∈R^{1×n}`, `b^res∈R^{n×n}`, gating scalars `α` “initialized to small values” (§3). Table 5 (App. A.1) pins **α init = 0.01** for mHC/HC runs.

mHC flattens the stream first (§4.2): `x̂_l = vec(x_l) ∈ R^{1×nC}`, then (Eq. 7):

```
x̂'_l = RMSNorm(x̂_l)
H̃^pre_l  = α^pre_l · (x̂'_l φ^pre_l)  + b^pre_l        φ^pre_l : [nC, n]
H̃^post_l = α^post_l · (x̂'_l φ^post_l) + b^post_l       φ^post_l: [nC, n]
H̃^res_l  = α^res_l · mat(x̂'_l φ^res_l) + b^res_l       φ^res_l : [nC, n²], mat(·): R^{1×n²}→R^{n×n}
```

then constrains (Eq. 8):

```
H^pre_l  = σ(H̃^pre_l)                      σ = sigmoid → (0,1)
H^post_l = 2·σ(H̃^post_l)                   → (0,2)
H^res_l  = Sinkhorn-Knopp(H̃^res_l)         → doubly stochastic (approx., see below)
```

Note two deviations from HC that matter for reimplementation: **no `tanh`** in mHC Eq. 7 (HC Eq. 5 has it), and dynamic projections read the **flattened full stream** `vec(x_l)` (§4.2: “to preserve full context information”), not a single-copy `x_l`. Fused-kernel form consolidates all three projections into one matrix `φ_l : float32 [nC, n²+2n]` and bias `b_l : float32 [1, n²+2n]` (Eqs. 10–13, §4.3.1); RMSNorm weight is absorbed into `φ_l`, and inputs are `x̂_l: bfloat16 [1,nC]`, `α: float32 scalars` (Eqs. 10–13).

**Init (what is / is not stated):** α init 0.01 (Table 5). Init of `φ`, `b^pre/post/res`, and of the `n` initial stream copies (repeat of embedding? §3 only says `x_l=(x_{l,0}^T,…,x_{l,n-1}^T)^T` is “expanded by a factor of n”) — **[UNVERIFIED — CHECK PDF/code]**: no init scheme for these appears in §3–4/App. A.1. This is the largest replication gap.

### 3.2 Birkhoff projection via Sinkhorn-Knopp (§4.2 Eq. 9, Table 5)

```
M^(0) = exp(H̃^res_l);   M^(t) = T_r(T_c(M^(t−1)))     T_r/T_c = row / column normalization
H^res_l = M^(t_max),  t_max = 20  (§4.2: “We choose t_max = 20 as a practical value”)
```

- **Iterations:** fixed `t_max=20` (also Table 5: “mHC Sinkhorn-Knopp tmax 20”). **Tolerance / early-stop criterion: none stated anywhere in §4.2/§5.4/App. A.1** — 20 is a budget, not a convergence threshold. §5.4 confirms the consequence: forward gain ≈1, backward gain deviates slightly (single layer, Fig. 7a), composite max ≈1.6 (Fig. 7b).
- **Cost at n=4 (Derived):** per token, per sublayer (attn and FFN are separate `l`, Fig. 3 caption): 16 `exp` + 20 rounds × (16 row divisions + 16 column divisions + reductions) ≈ **640 elementwise ops + 16 exps**, on float32 (§4.3.1: `H^res_l: float32`, Eq. 19). Backward is a custom kernel that *recomputes intermediates on-chip and retraverses the whole iteration* (§4.3.1, Eq. 19 bullet) — i.e. Sinkhorn is paid ~2× (fwd+bwd) but not stored. FLOPs are negligible next to `φ_l` projection and `F`; in eager PyTorch the cost is 20 Python-loop iterations × ~4 tensor ops × 2×axes × sublayers×steps of kernel launches — that, not FLOPs, is the small-scale tax (§8 gives the fused/checkpointed workaround).
- The `exp` start (Eq. 9) is overflow-prone if `H̃^res` grows (α is learnable, init 0.01, Table 5 — no bound stated). Paper does not discuss log-domain stabilization [UNVERIFIED — CHECK PDF]. A reimplementation should consider log-domain Sinkhorn and flag it as a deviation.

### 3.3 Shapes, stream expansion, complexity

| Item | Shape / scaling | Source |
|---|---|---|
| Stream | `x_l ∈ R^{n×C}`, expansion rate `n=4` in all experiments (§5.1, Table 5) | §3, §5.1 |
| Maps | `H^pre,H^post ∈ R^{1×n}`; `H^res ∈ R^{n×n}` | Eq. 3 (§1) |
| Dynamic proj | consolidated `φ_l [nC, n²+2n]`; `b_l [1, n²+2n]` | Eqs. 10–13 (§4.3.1) |
| φ params / sublayer (n=4) | `4C×24 = 96C` weights + 24 biases (Derived) | Eqs. 10–13 |
| Param overhead example | C=2560 (27B, Table 5): 245,760/sublayer ×60 sublayers ≈ 14.7M vs 27.0B total (Derived) | Table 5 + Fig. 3 caption (2 sublayers/block) |
| FLOP overhead claim | HC maps “incurs negligible computational overhead” as `n ≪ C` (§3); mHC at `n=4` = 6.7% extra *time* at large scale with full infra (§4.3 head, §1) | §3, §4.3 |

### 3.4 Systems design (§4.3) — required to believe the 6.7%

1. **Kernel fusion (§4.3.1):** RMSNorm division reordered after the matmul (Eqs. 14–15, mathematically equivalent); three mHC kernels for `H^pre/post/res` (Eqs. 14–19) + two apply kernels (`F^pre=H^pre x`, `F^post,res=H^res x+(H^post)^T F(·)`). Fusing post/res/merge cuts that kernel’s reads `(3n+1)C → (n+1)C` and writes `3nC → nC` (§4.3.1 text). Most kernels (except Eqs. 14–15) implemented in **TileLang** (Wang et al. 2025, cited §4.3.1); mixed precision `bfloat16` stream in, `float32` coefficients (§4.3.1, Eqs. 10–13).
2. **Recomputing (§4.3.2, Table 3):** discard mHC intermediates after forward; recompute on-the-fly in backward without `F`. Per token (Table 3): stored every `L_r` layers `x_{l0}: nC`; stored every layer `F(H^pre x,W): C`; transient inside block `x_l: nC`, `H^pre x: C`, `RMSNorm(H^pre x): C`. Total ≈ `nC·⌈L/L_r⌉ + (n+2)C·L_r`, minimized at `L*_r ≈ √(nL/(n+2))` (Eq. 20); in practice aligned to pipeline-stage boundaries (§4.3.2).
3. **DualPipe overlap (§4.3.3, Fig. 4):** `n`-stream multiplies pipeline communication (§3.2); they run MLP `F^post,res` on a high-priority stream, avoid persistent kernels in attention, and decouple recompute from PP communication (stage-entry activation cached locally).

### 3.5 Memory-access accounting (Table 2, §3.2) — the unfused baseline

Per token, per residual layer, forward only, excluding `F` internals (Table 2 caption): vanilla residual = read `2C`, write `C`. HC total = **read `(5n+1)C + n²+2n`, write `(3n+1)C + n²+2n`** — at `n=4`: read `21C+32`, write `13C+32` (Derived from Table 2). Paper’s gloss (§3.2): access cost scales “approximately proportional to n”, plus saved-for-backward intermediates of the three maps force gradient checkpointing, plus `n×` pipeline-parallel communication. This is the honest unfused starting point for §5.

## 4. Verified Empirical Evidence & Ablations

All entries **Self-Reported** (DeepSeek-AI; no external replication, seeds, or error bars in primary). “Loss gap” = absolute loss difference vs the named comparator.

| # | Claim | Number | Cite |
|---|---|---|---|
| 1 | HC component ablation: enabling `H^res` alone / +`H^pre` / +`H^post` (disabled map replaced by fixed 1/n, ones, or I) | loss gap 0.0 (none) → **−0.022** (`H^res` only) → **−0.025** (+pre) → **−0.027** (all three) | Table 1 (§3) [rows verified via HTML table; PDF text layer garbles checkmarks] |
| 2 | HC instability at 27B: loss surge ~12k step, grad-norm divergence vs mHC | surge “around the 12k step” | §3.1 text; Fig. 2 (§3.1) |
| 3 | HC propagation blow-up (Amax gain, composite, 27B) | peaks **~3000** (vs ideal 1) | §3.1 text; Fig. 3b |
| 4 | mHC propagation stability (Amax gain, composite, 27B, `t_max=20`) | max **≈1.6**; “three orders of magnitude” below HC | §5.4 text; Fig. 7b |
| 5 | mHC 27B final loss vs baseline | **−0.021** (reduction) | §5.2 text; Fig. 5a (27B) |
| 6 | mHC vs HC downstream (27B, text-highlighted) | **BBH +2.1, DROP +2.3** pts | §5.2 text under Table 4 |
| 7 | Training-time overhead, `n=4`, large scale | **6.7%** additional time | §1 (intro) and §4.3 head — with §4.3.1–4.3.3 infra |
| 8 | Compute scaling 3B→9B→27B; token scaling 3B→1T | advantage “robustly maintained… only marginal attenuation”; Fig. 6 axes: 10²¹–10²² FLOPs, rel. loss ratio 98–101% | §5.3 text; Fig. 6. **Exact per-point values: [UNVERIFIED — CHECK PDF]** (graph only, no data table) |

**Table 4 (§5.2) — 27B downstream, all 8 benchmarks (Self-Reported).**
mHC ≥ baseline on 8/8; mHC ≥ HC on 7/8 (MATH 26.0 vs HC 26.4 is the exception).

| Bench (shots) | Baseline | HC | mHC |
|---|---|---|---|
| BBH (3-shot EM) | 43.8 | 48.9 | **51.0** |
| DROP (3-shot F1) | 47.0 | 51.6 | **53.9** |
| GSM8K (8-shot EM) | 46.7 | 53.2 | **53.8** |
| HellaSwag (10-shot Acc) | 73.7 | 74.3 | **74.7** |
| MATH (4-shot EM) | 22.0 | 26.4 | 26.0 |
| MMLU (5-shot Acc) | 59.0 | 63.0 | **63.4** |
| PIQA (0-shot Acc) | 78.5 | 79.9 | **80.5** |
| TriviaQA (5-shot EM) | 54.3 | 56.3 | **57.6** |

**Qualitative (Fig. 8, §5.4):** HC single-layer/composite `H^res` entries reach hundreds (e.g. composite entries −489.0, 509.1 in the extracted figure labels) while mHC composites stay ~[0, 1.5] with row/col sums ≈1.0–1.11 — consistent with §5.4’s “general instability across all propagation paths” for HC vs stable mHC. Figure-label numbers are **[UNVERIFIED — CHECK PDF]** at cell level (dense label extraction); the bounded-vs-hundreds contrast is the reliable reading.

**What is NOT ablated in primary:** no `t_max` sweep (20 only, Table 5/§4.2); no `n` sweep (4 only, §5.1); no sigmoid-vs-tanh isolation for pre/post (§4.2 Eq. 8 vs HC Eq. 5 changed together); no dense-model, no <3B, no inference-latency/KV numbers. The 6.7% (§4.3) is a single in-house figure, no hardware/baseline-throughput table in §5.

**Appendix hyperparameters (Table 5, §A.1; Self-Reported).** MoE, DeepSeek-V3-inspired (§5.1), MLA + RoPE(θ=10000, dim 64), RMSNorm ε=1e-20, vocab 129,280, seq 4096, AdamW β=(0.9,0.95) ε=1e-20 wd=0.1, warmup 2000, step LR decay ratio [0.8×,0.9×] rate [0.316,0.1]:

| Variant | Total / Active params | Layers | Dim C | FFN | Heads | Routed/Active/Shared experts | Batch | Steps | Tokens | LR |
|---|---|---|---|---|---|---|---|---|---|---|
| 3B | 2.97B / 612M (vocab 331M) | 12 | 1280 | 896 | 16 | 64 / 6 / 2 | 320 | 30,000 | 39.3B | 8.6e-4 |
| 9B | 9.18B / 1.66B (vocab 496M) | 18 | 1920 | 1280 | 24 | 64 / 6 / 2 | 512 | 50,000 | 105B | 5.9e-4 |
| 27B | 27.0B / 4.14B (vocab 662M) | 30 | 2560 | 1536 | 32 | 72 / 6 / 2 | 1280 | 50,000 | 262B | 4.0e-4 |
| 3B-1T | 2.97B / 612M | 12 | 1280 | 896 | 16 | 64 / 6 / 2 | 2560 | 100,000 | 1.05T | 9.0e-4 |

Shared across variants (Table 5): KV rank 512, attention dim 128, loss-free load balancing (Wang et al. 2024), `n=4`, α init 0.01, `t_max=20`. Some Table 5 cells are merged/blank in extraction (e.g. “Leading Dense Layers 1”) — **[UNVERIFIED — CHECK PDF]** for those merged cells; values above are only the explicitly placed ones.

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)

**Tested scales (primary):** 2.97B / 9.18B / 27.0B-total MoE (612M–4.14B active), 39.3B–1.05T tokens (§5.1, Fig. 6, Table 5). Smallest evidence is the 3B (12 layers, C=1280, 612M active) compute/token-scaling trajectory — Fig. 6 only, no downstream table at 3B. **No <3B, no dense, no looped, no single-GPU evidence exists in this paper.** Vanilla-HC comparison at scale is 27B Fig. 2/3/5 + Table 4.

**Expected at target scales (Derived — my arithmetic from Table 2/3 + Eq. 20, NOT paper-reported):**

- **Stage 1, 100M–150M dense** (illustrative C=768, 12 blocks = 24 sublayers, `n=4`): φ params = 96·768×24 ≈ **1.77M** (~1–2% of model). Residual state = `4C` elements = 3,072/token live stream (vs 768 vanilla) — inference KV-cache is *inside* `F`, so mHC does not multiply KV bytes/token per se; it multiplies the inter-layer activation stream and training saved activations.
- **Training activations, no recompute (Derived):** per sublayer saved ≈ `(n+2)C` (Table 3-ish, excl. `F` internals) = 6C elements/token. At 16,384 tokens/batch × 24 sublayers × 6×768 × 2B (bf16) ≈ **3.6 GB just for stream-side saves** — already over a 4GB card before weights/optimizer/`F` internals. With Table 3 recompute at `L*_r≈√(nL/(n+2))=√(96/6)=4` sublayers (Eq. 20): stored ≈ `nC·⌈24/4⌉ + C·24 + (n+2)C·4 ≈ C(24+24+24)=72C`/token ≈ 1.8 GB at 16k tokens (bf16, Derived, excl. `F` internals) — still heavy; micro-batch/grad-accum + checkpointing of `F` remains mandatory on 4GB. Weights+AdamW for 150M in bf16/fp32-master ≈ 150M×(2+4+8) ≈ 2.1GB before activations — mHC’s stream overhead is a *second-order but non-trivial* slice once checkpointed, first-order if not.
- **0.6B–4B (Stage 2):** same formulas; at C=2048, 28 blocks (56 sublayers), `n=4`: φ ≈ 96·2048×56 ≈ 11.0M params; unfused forward traffic (Table 2) read `21C+32` + write `13C+32` elements/token/sublayer ≈ 34C vs vanilla 3C — an ~11× stream-traffic multiplier *before* fusion (§4.3.1 fusion cuts the post/res kernel to `(n+1)C` read / `nC` write). On a memory-bound 4GB consumer card this is the tok/s risk, not Sinkhorn FLOPs.
- **tok/s:** paper reports **none** (only “6.7% additional time” at 27B with TileLang+DualPipe, §4.3). Any tok/s number for GTX 1650 Ti / 4GB is **[UNVERIFIED — CHECK PDF]** in primary; measure, don’t extrapolate: expect unfused eager PyTorch `n=4` to cost far more than 6.7% (20-iteration Python Sinkhorn × 2 sublayers × blocks, plus 4× stream copies in every RMSNorm/matmul), and fused/checkpointed to approach it. `n=2` halves stream traffic (Table 2: read 11C, write 7C at n=2, Derived) at unknown quality cost — no `n`-ablation exists (§4).

**4-axis read:** (1) Capability — Self-Reported gains at 27B (Table 4) and loss-gap persistence 3B→27B (Fig. 6, §5.3); unproven ≤150M. (2) Params — total/active unchanged by mHC except +φ (Derived above, small); host-offload unaffected. (3) VRAM/KV — KV/token unchanged by construction (`F` still sees C-dim input, Eq. 3); activation/VRAM traffic ↑ ~n× unfused (Table 2), mitigated only by §4.3 infra. (4) Output tokens/wall-clock — no verbosity effect claimed; wall-clock only via the 6.7% large-scale figure (§4.3), not transferable as-is.

## 6. Failure Modes, Gotchas & Benchmaxxing Risks

1. **Approximate projection (documented):** fixed 20 iterations, no tolerance (§4.2); backward gain deviates from 1 and composite gain reaches ≈1.6 (Fig. 7, §5.4). Deeper stacks / looped reuse would compound this — untested in primary. [Derived concern] Looped models reapplying the same `H^res` per loop resemble the composite-product setting of Eq. 4; the closure argument (§4.1) protects only the exact-doubly-stochastic limit.
2. **Expressivity ceiling of the manifold (design trade-off):** doubly stochastic = convex combinations of permutations (§4.1) — streams can be mixed/permuted but never amplified, sign-flipped (in `H^res`), or selectively gated to zero. `H^pre∈(0,1)`, `H^post∈(0,2)` via sigmoid (§4.2 Eq. 8) likewise cannot cancel. If a task needs destructive interference in the residual, mHC forbids it by construction; paper offers no ablation of this restriction.
3. **Systems failure without infra:** unfused HC/mHC pays Table 2 traffic ((5n+1)C read) + saved intermediates forcing checkpointing + `n×` PP communication (§3.2). The 6.7% number (§4.3) silently assumes TileLang kernels, recompute, and DualPipe overlap; a naive port inherits the worst of Table 2. On one 4GB GPU there is no DualPipe to hide anything (§4.3.3 inapplicable).
4. **Numerical:** `exp(H̃^res)` start (§4.2 Eq. 9) has no stated stabilization; α learnable from 0.01 (Table 5) with no stated bound. Log-domain Sinkhorn is the standard guard but is a deviation from Eq. 9 [Derived recommendation].
5. **Scale/evidence gaps:** all-Moe+MLA (§5.1), ≥2.97B total, `n=4` only, `t_max=20` only; HC’s own Table 1 ablation (which motivates `H^res`) is at unspecified scale in §3 [UNVERIFIED — CHECK PDF]. Transfer to dense 100M–150M, to looped depth, and to `n=2` is extrapolation, not evidence.
6. **Init ambiguity:** φ/bias/stream-copy initialization unspecified (§3.3 above) — wrong inits (e.g. `b^res=0` ⇒ uniform mixing after Sinkhorn vs identity-like `b^res`) change early-training geometry materially; paper does not pin this down.

## 7. Interactions & Conflicts With Other Pillars

- **Hyper-Connections (predecessor; Zhu et al. 2024, arXiv:2409.19606):** mHC is explicitly “a flexible and practical extension of HC” (Abstract; §1, §6). HC Eq. 3/5 (§1/§3 of this paper) → mHC Eq. 7/8 changes: flatten stream, drop `tanh`, sigmoid-constrain pre/post, Sinkhorn-project res onto Birkhoff (§4.2). HC’s Table 1 (§3) shows `H^res` carries most of HC’s gain (−0.022 of −0.027 total), which is why mHC constrains exactly that matrix and only adds non-negativity to pre/post (§4.1). Other macro-designs named as sharing HC’s identity flaw: RMT, MUDDFormer et al. (§2.2) — Self-Reported framing, no head-to-head numbers in primary.
- **Qwen gated residuals (GR):** **Not mentioned in this primary** (full-text search: no Qwen/GR content). Manifest pointers (B02 Qwen4 card: “4-branch Gated Residual rank-256”; P22: Qwen3.8-Next GR/n-gram ablations) describe a *different* mechanism — gating branch contributions rather than projecting a stream-mixing matrix onto a manifold. Conceptually orthogonal (GR could gate `F`’s write while mHC mixes streams), but **no joint evidence exists in either primary as fetched here** [UNVERIFIED — CHECK PDF of B02/P22 dossiers]. Do not cite P01 for GR claims.
- **Single-Pass mHC in DeepSeek-V4.1:** **Verified successor (not in this primary, which predates it).** Checked 2026-12-13: arXiv:2609.19969 listing (DeepSeek-V4.1-Flash, submitted 17 Sep 2026) and its HTML — “we upgrade the original mHC (Xie et al., 2026) design to Single-Pass mHC, with an accompanying Mega-mHC deployment kernel that halves activation memory traffic relative to the original four-kernel implementation”; §-text: “Single-Pass mHC … revises residual-stream mixing to enable more efficient kernel fusion”; Mega-mHC implements mHC with `(3n+2)d` and Single-Pass mHC with `(2n+2)d` activation reads/writes. Cross-checked same day on the HF card `deepseek-ai/DeepSeek-V4.1-Flash` README: “Additional architectural components include Single-Pass mHC (revised residual-stream mixing with an efficient Mega-mHC kernel)”. Relevance here: it targets exactly the §4.3.1 four-kernel/memory-traffic cost noted in this dossier; quality/stability parity of Single-Pass vs this paper’s 20-iteration design is a V4.1 claim (see P08), not evidence in P01.
- **Internal neighbors:** DeepSeek-V3 MoE/MLA/DualPipe substrate (§5.1, §4.3.3) — mHC results are conditioned on that stack; RMSNorm reordering (§4.3.1 Eqs. 14–16) assumes pre-norm `F`.

## 8. Actionable Takeaways for Our Open-Source Build

**Verdict:** Worth one controlled Stage-1 ablation arm (`n=4` faithful + optionally `n=2` cost probe) because the mechanism targets a real, measured failure (HC composite gain ~3000 → ~1.6, §3.1/§5.4) and the fix is mathematically closed under depth (§4.1). Not a default: zero <3B/dense/4GB evidence, and the headline efficiency (6.7%, §4.3) is infra-dependent.

**PyTorch implementation notes (Derived from §3–4; deviations flagged):**

1. **Structure per sublayer (attn and FFN separately, cf. Fig. 3 caption):** state `x:[B,T,n,C]`; `x̂=vec → [B,T,nC]`; one fused projection `φ:[nC, n²+2n]`, `b:[1,n²+2n]` (Eqs. 10–13) → split `H̃^pre[n], H̃^post[n], H̃^res[n,n]` after RMSNorm (apply norm to `x̂` per Eq. 7; the divide-after-matmul trick Eq. 14–16 is a kernel optimization — skip it in eager code, note as deviation-free equivalence only if fused).
2. **Constraints:** `Hpre=sigmoid(·)`, `Hpost=2·sigmoid(·)`, `Hres=Sinkhorn(exp(H̃res), t=20)` (Eqs. 8–9), all in **float32** even under bf16 autocast (Eqs. 10–13/17–19 dtypes). Prefer **log-domain Sinkhorn** (subtract logsumexp per row/col) for stability — explicitly *not* Eq. 9 verbatim; log the deviation. No early-stop tolerance exists in paper; if you add one (e.g. row-sum err <1e-3), report it as your hyperparameter, sweep `t∈{5,10,20}` since paper ablates none.
3. **Init (paper-silent, §3.3):** α=0.01 (Table 5, verified). For `b^res`, identity-biased init (large diagonal) reproduces “start at identity mapping” (§4.1 degenerate case logic) vs `b^res=0` ⇒ uniform permutation-average — pick one, document it, ablate if budget allows. φ init unspecified: small init keeps `H̃≈b` early.
4. **Performance on 4GB:** wrap the whole mHC block in `torch.utils.checkpoint` (mirrors §4.3.2 recompute, Table 3) — store only block input `nC`. Keep Sinkhorn inside the checkpointed region so its 20 iterations aren’t autograd-saved 20×. Batch the `[B*T, n, n]` Sinkhorn as tensor ops (no per-token loop). Expect launch overhead ∝ sublayers×20 iterations; if tok/s matters, fuse via `torch.compile` before reaching for TileLang (paper’s choice, §4.3.1, is not available on SM75 consumer setups without porting effort).
5. **Diagnostics to replicate the paper’s claim:** log Amax gain (max |row sum| fwd / max |col sum| bwd of single `H^res` and of the depth-composite, §3.1/Fig. 3 method) — target ≈1, alarm ≫2; log loss/grad-norm vs vanilla-residual and unconstrained-HC controls at identical tokens/FLOPs. This is the cheapest falsifiable test at 100M–150M.
6. **Ablation matrix (minimal):** {vanilla residual, HC-unconstrained, mHC} × {`n=2,4`} at fixed params/FLOPs, plus `t_max∈{10,20}` probe. Report peak VRAM, tok/s, and tokens-to-loss alongside loss — the paper’s Table 2/Table 3 accounting (§3.2/§4.3.2) predicts the VRAM ordering even where quality is unknown.

**Unresolved items:** φ/bias/stream-copy init [UNVERIFIED — CHECK PDF]; Fig. 6 per-point values [UNVERIFIED — CHECK PDF]; Table 5 merged cells [UNVERIFIED — CHECK PDF]; Fig. 8 cell-level values [UNVERIFIED — CHECK PDF]; Qwen-GR interaction [UNVERIFIED — CHECK PDF of B02/P22].
(V4.1 Single-Pass mHC: resolved — verified 2026-12-13, see §7.)
