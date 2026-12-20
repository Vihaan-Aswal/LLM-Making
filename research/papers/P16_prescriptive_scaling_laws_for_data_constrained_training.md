# P16 Prescriptive Scaling Laws for Data Constrained Training
- **Source Type:** Primary Paper
- **Authors / Lab / Origin:** Justin Lovelace, Christian Belardi, Srivatsa Kundurthy, Shriya Sudhakar, Kilian Q. Weinberger | Cornell University | US | May 2026 (arXiv:2605.01640); version read: v2, 4 Nov 2026, COLM 2026 [cs.LG] (PDF p.1)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2605.01640 | `research/pdfs/P16_2605.01640_prescriptive.pdf` (682,472 B, 29 pp.) | HTML `research/pdfs/P16_2605.01640_prescriptive.html` (504,201 B) | abs `research/pdfs/P16_2605.01640_abs.html` | extracted text `research/pdfs/P16_extracted.txt` (pypdf, read end-to-end incl. Appendices A–H)
- **Pillar(s):** Pillar 3 (Primary), Pillar 4 (Secondary — weight-decay prescription)
- **Project Stage Relevance:** Both — Stage 1 (100M–150M from scratch) sits *inside* the fitted sweep (125M config, Table 5) so the penalty law is directly calibrated at our scale, subject to the §5 caveats (seq 512, cosine, LR fixed); Stage 2 (0.6B–4B) partly in-sweep (≤1B fit, Table 5) and partly extrapolation-only (1B–5B trained prescriptively on laws fitted ≤1B, Tables 1–2/6)
- **Recency & Supersession Check:** Current Dec 2026 lineage: supersedes the Muennighoff et al. 2023 effective-data form (REF R27 in manifest) as the data-constrained scaling-law *form*, and Appendix A traces their opposite allocation advice to a transferred Chinchilla baseline (see §7). It does not supersede Chinchilla in the single-epoch/fresh-data regime — all three penalty forms reduce exactly to Chinchilla at R_D=0 (§4). No independent replication; all fits/runs **Self-Reported**.
- **Verification Status:** Full Text + Ablations Verified (PDF via pypdf + HTML equation cross-check, §§1–7, Appendices A–H, Tables 1–28, Figs. 1–10). All results **Self-Reported** (author pretraining on FineWeb/FineWeb-Edu + refits of Muennighoff's published C4 runs; OLMES eval by authors). Thresholds/costs recomputed this run are tagged **Derived**; items the paper does not state are tagged NOT STATED.

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** Replace Muennighoff's saturating effective-data count with an **additive overfitting penalty** added to Chinchilla (Eqs. 6–8, §4): repeated tokens still reduce the data term `B/(U_D(1+R_D))^β` but simultaneously add a penalty `P·R_D^δ·(N/U_D^γ)^κ` that grows superlinearly in repetitions (δ>1) and in model-size-relative-to-unique-data. Because the penalty can outrun the data benefit, loss can *rise* with epochs and the compute-optimal frontier *turns back* — past a data-dependent compute threshold, scale the model and cut epochs instead of repeating more (§5, Fig. 5). The single coefficient P per training configuration (e.g. per weight decay) turns "repetition robustness" into one comparable number (§6).
- **Why an ML Researcher Cares:** It is the first data-constrained law here that (a) fits multi-epoch loss near-perfectly at student scale (4-param R²_multi=0.9945 vs 0.5825 for Muennighoff's form on the authors' own sweep, Table 13, **Self-Reported**), (b) is *prescriptively* validated — training the exact (N, epochs) each law recommends, the additive law wins perplexity in every cell of Tables 1–2 (**Self-Reported**), and (c) explains a counterintuitive production fact quantitatively: λ=1.0 weight decay cuts the overfitting coefficient ~70% and only pays off past a computable FLOPs crossover (§6, Table 21/22).
- **Supersedes / Competes With:** Supersedes Muennighoff et al. (2023) `D̂,N̂` exponential-saturation forms (Eqs. 2–5) as a *descriptive and prescriptive* law — Appendix A shows their "smaller model, more epochs" advice flips once their Chinchilla base is refit on their own runs (§7). Competes with plain Chinchilla (Eq. 1) whenever tokens repeat; reduces to it exactly at 1 epoch. Cites, does not test: Ni et al. 2025 (objective-dependent repetition tolerance) and Baek et al. 2026 (upsampled-subset overfitting) (§2).

## 2. First-Principles Mechanism (Zero Buzzword Soup)
- **Baseline failure (Fig. 1, §4):** Chinchilla assumes every token unique, so treating repeats as fresh (`D=U_D(1+R_D)`) monotonically predicts lower loss. Muennighoff's `D̂` saturates at `U_D(1+R*_D)` (§2, Eq. 2) — diminishing returns, but loss still never *rises* with R_D at fixed N. Observed loss rises at high epochs, and the miss grows with both repetitions and model-size-relative-to-data (§4, Fig. 1: N=50M–500M at U_D=200M). Two missing ingredients: an explicit *cost* term, and its interaction with N/U_D.
- **Residual diagnosis (§4, Fig. 2):** fit Chinchilla to single-epoch runs only, predict multi-epoch loss as if repeats were fresh; the residual isolates repetition damage. At fixed (N,U_D) the residual is a power law in R_D; a shared-exponent fit `P_i·R_D^δ` over all cells gives **δ=1.84, R²=0.996** (Fig. 2 caption, exploratory fit — distinct from the final 4-param δ in Table 13). Steeper for larger N, smaller U_D. I.e. each extra epoch damages more than the last, and capacity-relative-to-data sets the slope.
- **The additive fix (§4, Eqs. 6–8):** repeats do double duty — they keep shrinking the data term (not wasted) while a separate penalty grows. The ladder trades parameters for fit: **1p** linear in R_D and N/U_D; **2p** adds capacity exponent κ>1 (penalty superlinear in N/U_D); **4p** adds δ>1 on R_D and decouples the data exponent γ from κ. At R_D=0 all reduce *exactly* to Chinchilla (penalty = 0 for the first epoch — overfitting is defined as a repetition phenomenon, §4).
- **Why weight decay enters (§6):** strong λ raises the single-epoch floor E (a tax paid even at 1 epoch, Table 20) but shrinks P ~70% at λ=1.0 (Table 21). Net winner depends on how much repetition the budget forces — hence a computable crossover Cˣ, not a universal λ (§3.4).

## 3. Exact Method, Math & Implementation Spec
### 3.1 Laws being compared (§2, Eqs. 1–5)
Chinchilla (Eq. 1), `N`=params, `D`=tokens, `C≈6ND`:
```
L(N,D) = E + A/N^α + B/D^β                                                    (1)
```
Muennighoff effective-data/effective-parameter (Eqs. 2–5), `U_D`=unique tokens, `R_D`=epochs−1 (0=seen once), `R*_D,R*_N` fit constants, `R_N=(N/U_N)−1` if N>N_opt else 0, `U_N=min{N_opt,N}`:
```
D̂(U_D,R_D) = U_D·(1 + R*_D·(1 − e^{−R_D/R*_D}))        → ceiling U_D(1+R*_D) (2)
N̂(U_N,R_N) = U_N·(1 + R*_N·(1 − e^{−R_N/R*_N}))                                       (4)
L = E + A/N̂^α + B/D̂^β                                                                  (5)
```
Small-R_D behaviour `D̂≈U_D(1+R_D)`; saturation as R_D→∞. Monotone: cannot represent loss rising with epochs (§2, §4).
### 3.2 Additive overfitting penalty — P16's law (§4, Eqs. 6–8)
```
1p:  L(N,U_D,R_D) = E + A/N^α + B/(U_D(1+R_D))^β + P·R_D·(N/U_D)                    (6)
2p:  L(N,U_D,R_D) = E + A/N^α + B/(U_D(1+R_D))^β + P·R_D·(N/U_D)^κ                  (7)
4p:  L(N,U_D,R_D) = E + A/N^α + B/(U_D(1+R_D))^β + P·R_D^δ·(N/U_D^γ)^κ              (8)
```
Symbols: `R_D=epochs−1`; `P`=overfitting coefficient (per configuration — the paper fits a separate sweep per λ, §6/App. F); `δ>1` superlinear repetition exponent; `κ` capacity-ratio exponent; `γ` data-budget exponent inside the penalty (`γ=κ` tie-out is *not* assumed in 4p — Eq. 8 keeps them separate). Training FLOPs (App. D.5, Eq. 9): `C_train ≈ 6·N·U_D·(1+R_D)`; allocation search sweeps epoch counts, sets `N=C/(6·U_D·epochs)`, picks predicted-loss minimum.
- **Units gotcha (Derived, verified):** Phase-1 coefficients A,B and the 4p term assume **raw counts** (params/tokens, not millions): Eq. 8 with Table 13's 4p params at N=250M, U_D=200M, 8 epochs gives penalty 0.1349 nats, matching the paper's stated 0.135±0.014 nats (App. D.1) — recomputed this run. The 1p ratio N/U_D is dimensionless, so Eq. 6 is unit-safe; Eq. 8 is not.
### 3.3 Fitted parameters — exact values (Tables 12–15, 17, 20–21; **Self-Reported** fits)
Phase 1 (single-epoch only, locked during Phase 2 — App. D.1):

| Sweep | E | A | α | B | β | R² (n) |
|---|---|---|---|---|---|---|
| FineWeb λ=0.1 (Table 12) | 1.8383 | 216.58 | 0.2999 | 4,964.42 | 0.4274 | 0.9977 (n=60) |
| FineWeb λ=1.0 (Table 12) | 2.0457 | 232.72 | 0.2973 | 25,509.95 | 0.5254 | 0.9949 (n=53) |
| FineWeb-Edu λ=0.1 (Table 16) | 1.6857 | 601.04 | 0.3622 | 8,775.68 | 0.4593 | 0.9976 (n=53) |
| Muennighoff C4 refit (App. D.4) | 1.9031 | 432.63 | 0.3362 | 5,360.24 | 0.3868 | — |

Phase 2 repetition fits (penalties on locked Phase 1):

| Data (n, n_multi) | Exp. decay R²_multi | 1p: P, R²_multi | 2p: κ, R²_multi | 4p: δ, κ, γ, R²_multi |
|---|---|---|---|---|
| FineWeb λ=0.1 (153, 81) Tab. 13 | R\*=7.752±0.954, 0.5825 | P=0.02305±0.00204, 0.9503 | κ=1.051±0.188, 0.9533 | δ=1.675±0.156, κ=1.345±0.0715, γ=0.6355±0.0512, 0.9945 |
| FineWeb λ=1.0 (138, 85) Tab. 14 | R\*=13.97±1.88, 0.9476 | P=0.007071±0.000527, 0.9888 | κ=1.332±0.161, 0.9936 | δ=1.571±0.0943, κ=1.371±0.0631, γ=1.039±0.0897, 0.9959 |
| Muennighoff C4 ≤64ep (158) Tab. 15 | R\*=23.82, 0.8442 | P=0.002857, 0.9426 | κ=0.582, 0.9549 | δ=1.040, κ=0.803, γ=0.526, 0.9617 |
| FineWeb-Edu λ=0.1 (135, 82) Tab. 17 | R\*=7.455±2.21, 0.6274 | P=0.02182±0.000372, 0.9500 | κ=1.028±0.120, 0.9512 | δ=1.719±0.107, κ=1.381±0.0418, γ=0.6055±0.0388, 0.9922 |

Fitting protocol (App. D.1): Huber loss in log-space (δ_Huber=10⁻³), L-BFGS + strong-Wolfe, grid search (324 inits Phase 1 = 4×3×3×3×3 over E,A,α,B,β; 7–320 for Phase 2 by form), uncertainties = 1.4826×MAD over 250 bootstrap resamples (resample within model size, Phase 1 held fixed). R²_multi restricts to epochs>1 runs. Identification warnings in-paper: R\*_N is undetermined (correction vanishes as R\*_N→∞); 4p's P is not separately identified (scale at N=U_D=1, far outside data) — the *penalty value* is pinned, the bare P co-varies with exponents (App. D.1).
### 3.4 Weight-decay prescription — exact, regime-dependent (§6, App. F, Tables 20–22)
1p coefficient P by λ (Table 21, own runs; ratio column is the paper's):

| λ | P (± scaled MAD) | P/P(λ=0.1) | R²_multi |
|---|---|---|---|
| 0.1 | 0.02305 ± 0.0020 | 1.000× | 0.9503 |
| 0.5 | 0.01286 ± 0.00044 | 0.558× | 0.9737 |
| 1.0 | 0.007071 ± 0.00053 | 0.307× (−69.3% **Derived**) | 0.9888 |
| 3.0 | 0.000806 ± 0.00020 | 0.035× (−96.5% **Derived**) | 0.9716 |

Single-epoch tax (Table 20): E climbs 1.8384 → 1.9111 → 2.0457 → 2.7879 nats for λ=0.1/0.5/1.0/3.0; B grows >100× across the range. Strong WD is *worse at every compute budget* in the single-epoch regime (Fig. 6 left, §6) — it only wins when repetition is forced. Crossover budgets Cˣ above which the stronger λ overtakes (Table 22, 4p law):

| Transition | U_D=100M | U_D=200M | U_D=400M |
|---|---|---|---|
| λ=0.5 over 0.1 | 3.5×10¹⁷ | 9.0×10¹⁷ | 2.7×10¹⁸ |
| λ=1.0 over 0.5 | 1.1×10¹⁸ | 3.8×10¹⁸ | 1.4×10¹⁹ |
| λ=3.0 over 1.0 | 3.0×10¹⁸ | 1.6×10¹⁹ | — (never optimal in range) |

Rule as stated (§6/App. F.3): optimal λ rises with compute budget and with tighter data constraint; there is **no single best λ** — given (U_D, C) the law names λ and the budget where the answer changes. λ is fitted per-setting, *not* modelled continuously; recommending λ outside {0.1,0.5,1.0,3.0} requires interpolating between fits (Limitations).
### 3.5 Experimental spec (all **Self-Reported**, §3/App. B–C)
- Models: Llama-2 decoder-only, MHA + RoPE + SwiGLU + RMSNorm pre-norm, vocab 32,000, FlashAttention-2 + torch.compile (App. B.1). Nine sizes 15M–1B (Table 5; exact totals 15.87M…1,128.98M — total params incl. embeddings used in all fits, App. D.1). Eleven validation-only configs 280M–5B (Table 6; exact 284.14M…5,029.22M) used *only* for held-out prescriptive runs in Tables 1–2.
- Data: FineWeb sample-10BT, packed 512-token chunks with EOS separators (App. B.4). Grid: U_D ∈ {50M,100M,200M,400M,800M,1.5B,3B,6B} (8 budgets, banded — larger models fewer budgets, Tables 8/10), epochs ∈ {1,2,4,8,12,16} i.e. R_D ∈ {0,1,3,7,11,15} (§3). Coverage is incomplete in places (Tables 9/11 tick grids; authors state missing cells had no meaningful fit impact, App. C). Replication sweep on FineWeb-Edu at λ=0.1 (App. E, Tables 16–19). External data: Muennighoff C4 runs, n=158 after their filtering, ≤64 epochs (§5/App. D.4).
- Training (Table 7): AdamW, LR 2×10⁻⁴ **for every size** (held constant across WD arms to isolate λ, §3), β=(0.9,0.95), cosine decay to 10% of peak, 1% linear warmup, grad-clip 1.0, seq 512, batch 128 sequences (=65,536 tok/step **Derived**), bf16. **No WSD anywhere in P16** (see §7). Eval: final val loss on 1,000 held-out docs truncated to 512, no early stopping (App. B.5); downstream = OLMES average bits-per-byte over 19 tasks at max-len 512 (App. G, Table 23). Infra: 1×B200 or A6000 per run (App. B.6); wall-clock/GPU-hours NOT STATED.
```
repeat token:  data term B/(U_D·epochs)^β ↓   +   penalty P·R_D^δ·(N/U_D^γ)^κ ↑
fixed N,U_D:   loss(epochs) U-shaped once penalty slope > data slope  (§5 frontier "turns back")
fixed C:       sweep epochs → N=C/(6·U_D·epochs) → argmin predicted L          (Eq. 9, App. D.5)
```

## 4. Verified Empirical Evidence & Ablations
All **Self-Reported**. Fit quality (Fig. 4, Tables 13–15/17): on the authors' FineWeb λ=0.1 sweep, R²_multi = 0.5825 (exp. decay) / 0.5823 (exp. decay + eff. params) → **0.9503 (1p) / 0.9533 (2p) / 0.9945 (4p)**, Huber 0.003453 → 0.001723 → 0.000976 (Table 13). Even under strong WD, where the exponential baseline improves markedly (R²_multi 0.9476, Table 14 — less overfitting to miss), additive forms still lead (0.9888–0.9959).
Prescriptive validation — train each law's recommended config at fixed (U_D, C), Table 1 (**Self-Reported**; params are Table 5/6 labels):

| U_D | C (FLOPs) | Law | Params | Epochs | Val PPL ↓ | OLMES BPB ↓ |
|---|---|---|---|---|---|---|
| 250M | 5×10¹⁸ | Chinchilla | 280M | 12 | 25.31 | 1.52 |
| 250M | 5×10¹⁸ | Eff. Param. | 500M | 7 | 23.91 | 1.50 |
| 250M | 5×10¹⁸ | **Ours (Eq. 8)** | **700M** | **5** | **22.90** | **1.45** |
| 500M | 1×10¹⁹ | Chinchilla | 390M | 8 | 18.95 | 1.35 |
| 500M | 1×10¹⁹ | Eff. Param. | 550M | 6 | 18.65 | 1.36 |
| 500M | 1×10¹⁹ | **Ours** | **700M** | **5** | **18.48** | **1.30** |
| 500M | 2×10¹⁹ | Chinchilla | 700M | 10 | 20.44 | 1.38 |
| 500M | 2×10¹⁹ | Eff. Param. | 950M | 7 | 19.34 | 1.40 |
| 500M | 2×10¹⁹ | **Ours** | **2.2B** | **3** | **17.73** | **1.34** |

Derived gaps: at U_D=250M/C=5×10¹⁸ ours beats Chinchilla by 2.41 PPL (−9.5%); at U_D=500M/C=2×10¹⁹ by 1.61 PPL vs Eff. Param. (−8.3%). Note the pattern the paper stresses (§5): ours always picks a *larger model, fewer epochs*; at high C the frontier turns back (Fig. 5 right, C=2×10¹⁹/U_D=500M panel).
Weight-decay prescriptive validation (Table 2, Eq. 8 recommendations per λ; **Self-Reported**):

| U_D | C | λ | Params | Epochs | PPL ↓ | BPB ↓ |
|---|---|---|---|---|---|---|
| 250M (Cˣ≈3×10¹⁸) | 3×10¹⁸ | 0.1 / 1.0 | 350M / 350M | 6 / 6 | 23.38 / 22.93 | 1.46 / 1.47 |
| 250M | 5×10¹⁸ | 0.1 / 1.0 | 700M / 550M | 5 / 6 | 22.91 / 21.66 | 1.47 / 1.41 |
| 250M | 1×10¹⁹ | 0.1 / 1.0 | 3B / 1B | 2 / 6 | 23.13 / 20.34 | 1.52 / 1.36 |
| 500M (Cˣ≈1×10¹⁹) | 1×10¹⁹ | 0.1 / 1.0 | 700M / 830M | 5 / 4 | 18.52 / 18.75 | 1.36 / 1.32 |
| 500M | 3×10¹⁹ | 0.1 / 1.0 | 5B / 2.5B | 2 / 4 | 18.16 / 16.63 | 1.35 / 1.30 |

Near Cˣ the arms tie (as predicted); ~3× past it at U_D=250M/C=10¹⁹ strong WD wins by 2.79 PPL (**Derived** from Table 2; paper states 2.8 points, §6). Per-task BPB breakdowns: Tables 24–28 (App. G) — ours wins most but not all of 19 tasks per cell (e.g. loses qasper/sciq/drop rows in Table 24); BPB gaps are smaller than PPL gaps (Table 1: 1.45 vs 1.50/1.52 at the tightest cell).
Ablations / what drove gains: (i) **the penalty term itself** — 1 extra parameter (Eq. 6) already lifts R²_multi 0.58→0.95 (Table 13); (ii) **δ>1** — 4p vs 2p is the big second jump (0.9533→0.9945), the superlinear-in-epochs shape; κ alone (2p) adds little on FineWeb (κ=1.051±0.188, consistent with ~linear — strangely, on Muennighoff data κ=0.582 <1, Table 15: exponent values are dataset/setup-dependent, only the *form* transfers); (iii) **effective-params term adds ~nothing** once refit (R\*_N→∞, Tables 13/App. A). Generalization: form fitted on held-out Muennighoff C4 data beats their own forms on their own runs (R²_multi 0.9617 vs 0.8670 best baseline, Table 15) and the ranking reproduces exactly on FineWeb-Edu (Table 17: baselines 0.627, 1p 0.9500, 4p 0.9922), with P moving only ~5% between corpora at fixed λ (0.02305→0.02182, App. E.3) vs ~29× across λ (Table 21).

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** Yes — unusually direct: the fit sweep *is* 15M–1,128.98M params (Table 5), so Stage-1's 100M–150M (125M config: d_model 768, 12L, 12H×64, d_ff 2048) is an interpolated cell, not an extrapolation. But token budgets are small: U_D ≤6B single-epoch, multi-epoch cells ≤800M unique ×16 epochs (Tables 8–9); seq len fixed 512, LR fixed 2×10⁻⁴ at all sizes (Table 7). Stage-2's 1B–4B is *fit-extrapolation*: exponents "cannot be confirmed at frontier scales" (Limitations), though the law's own >1B recommendations (2.2B/2.5B/3B/5B, Table 6) were actually trained and won (Tables 1–2) — prescriptive evidence, not fit evidence.
- **Repetition-harmful thresholds (paper's qualitative rule + Derived marginal condition):** the paper states no universal epoch cap; the frontier turns back past a (U_D, C)-dependent budget (§5, Fig. 5). The analytic condition (**Derived** this run from Eq. 6 + Table 12/13 params, fixed N/U_D, varying epochs): loss rises once `P·N/U_D > βB·U_D^{−β}(1+R_D)^{−β−1}`, i.e. epochs\* = [βB·U_D^{1−β}/(P·N)]^{1/(β+1)}. Values at λ=0.1: 125M/100M → **10.3 ep**; 125M/200M → 13.7; 150M/50M → 6.9; 150M/100M → 9.1; 150M/200M → 12.0; 250M/100M → 6.4; 250M/200M → 8.4; 500M/200M → 5.2; 1B/200M → 3.2. Cross-check with the 4p form (numeric argmin of data+penalty terms, **Derived**): 125M/100M ≈10.5 ep, 125M/200M ≈12, 250M/100M ≈7, 250M/200M ≈8 — same neighbourhood. Penalty magnitudes (1p, **Derived**): 125M on 100M unique pays 0.086 nats @4ep, 0.202 @8ep, 0.432 @16ep; doubling N doubles the 1p penalty, doubling U_D halves it. Practical reading: a Stage-1 run repeating a 100M-token pool on a 125M model is still on the good side at 4–8 epochs, marginal ~10, harmful beyond — **provided** our LR/schedule resemble theirs (§6).
- **Repeats vs fresh data on a student budget (Derived examples, labelled):** at *equal training FLOPs* (Eq. 9, `C=6ND_total`) fresh tokens strictly dominate in this law — same data term, zero penalty (§4: forms reduce to Chinchilla at R_D=0). Repeats are only rational when fresh data is unavailable, too slow, or costs more than its loss-equivalent. Convert penalty→perplexity (**Derived**, loss in nats per App. D.1): the verified cell N=250M/U_D=200M/8ep pays 0.135 nats ≈ ×1.145 perplexity vs the same tokens fresh. So the student decision rule is: buy fresh tokens while marginal acquisition+cleaning cost < compute cost of compensating that PPL gap (bigger model / more epochs), else repeat up to epochs\* with strong-ish WD. Worked scale (**Derived** from Eq. 9): 125M × 2B total tokens ≈ 1.5×10¹⁸ FLOPs; 150M × 3B ≈ 2.7×10¹⁸ — i.e. Paper-scale crossovers (Table 22: 3.5×10¹⁷–1.4×10¹⁹) sit *inside* a student Stage-1/early-Stage-2 budget range, so the λ choice is a live decision even at our scale, not a frontier-only concern. Paper's own Table 1 cells (5×10¹⁸–2×10¹⁹) are ~2–7× a 3B-token/150M run (**Derived** ratios).
- **4-axis:**
  - *Capability:* fewer-epochs/bigger-model wins PPL in all prescriptive cells (Tables 1–2, **Self-Reported**); BPB wins are narrower (1.45 vs 1.50 at tightest cell).
  - *Params (total vs active):* dense MHA models — total=active; paper's prescription *increases* params at fixed training FLOPs (700M vs 280M at U_D=250M/C=5×10¹⁸, Table 1 = 2.5× **Derived**). Inference cost per token rises accordingly (≈2N FLOPs/token, standard Kaplan accounting the paper uses in Eq. 9) — a real Stage-2 serving/vRAM tax the paper never prices.
  - *KV-cache / VRAM / host RAM:* **NOT STATED** anywhere (no KV bytes, no peak VRAM, no tok/s). Architecture is stock Llama-2 MHA (App. B.1), so KV/token is unchanged per-parameter vs baseline; **Derived** illustration (bf16, MHA, Table 5 125M: 12L×12H×64d): 2·12·12·64·2 = 36,864 B/token KV; the 700M validation config (24L×11H×128d, Table 6): 135,168 B/token. On a 4GB-VRAM laptop both fit trivially at ≤4K ctx (KV 147 MB / 541 MB **Derived**), but this is our arithmetic on their configs, not paper evidence. Nothing here offloads to host RAM.
  - *Verbosity / wall-clock:* output verbosity N/A (base pretraining study; no generation eval). Training wall-clock NOT STATED (1 GPU/run, B200/A6000, App. B.6 — no hours/GPU-$ totals). Repeats cost identical FLOPs/token to fresh (Eq. 9) — any saving is data-acquisition cost, unpriced in the paper.
- **Expected at 100M–150M (Stage 1):** apply Eq. 6 with their Table 12/13 coefficients as a *prior*, not a constant: expect repetition to pay up to ~4–8 epochs depending on N/U_D, harmful ~10+ at N/U_D≈1.25 (Derived above); if our unique pool forces >8 epochs, shift budget to (a) larger N, (b) λ toward 1.0 per Table 22 crossovers interpolated at our (U_D, C), in that order — capacity and WD are the paper's two levers (§6 "Practical implications").

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **Law's own stated limits (Limitations, §6):** fitted ≤1B params, ≤16 epochs (primary sweep); exponents unconfirmed at frontier scale; form may not extrapolate to extreme repetition; **does not encapsulate double descent** (Nakkiran et al. 2020); λ enters only as four separately-fitted sweeps, not a continuous input. (External refit reaches 64 epochs on Muennighoff data, Table 15 — but with materially different exponents δ=1.040/κ=0.803/γ=0.526 vs FineWeb's 1.675/1.345/0.636: refit per setup, don't transplant constants.)
- **Identification traps (App. D.1):** 4p's bare P is meaningless alone (co-varies with δ/κ/γ; anchored at N=U_D=1 raw count); R\*_N→∞ means "effective-params mechanism off", not a measured constant. Report *penalty values at stated (N,U_D,epochs)* with bootstrap MADs (e.g. 0.135±0.014 nats), never bare 4p P.
- **Units trap:** Eq. 8 / Phase-1 A,B assume raw counts (§3.2, Derived-verified). Plugging millions silently breaks 4p by orders of magnitude.
- **Schedule/scale confounds:** LR 2×10⁻⁴ fixed for 15M–1B, seq 512 fixed, cosine-to-10% fixed (Table 7) — thresholds are conditional on that regime. A tuned-per-size LR or longer context shifts E/A/B/α/β and hence P; the paper isolates λ by holding everything else constant (§3), which is good experimental design and a portability caveat.
- **Baseline-error trap (App. A):** Muennighoff's published Chinchilla (fit on Hoffmann C4 isoFLOPs) scores R²=0.711 on their own single-epoch runs vs 0.989 refit (Table 3); their `N̂` term mostly absorbed that error (ΔR² +0.346 published-base vs +0.070 refit-base, Table 4; R\*_N 5.31→3,294). Lesson for us: never fit a repetition penalty on a borrowed Chinchilla base — Phase-1-locked-on-own-runs (App. D.1) is the method.
- **Benchmaxxing risks:** (i) R² on *fit* sweeps (0.99+) is descriptive; only Tables 1–2 are prescriptive and even they are author-trained/author-evaluated (**Self-Reported**), single-seed as far as stated (seeds NOT STATED for prescriptive runs). (ii) BPB advantages are thin and task-mixed (Tables 24–28) — a PPL-only claim would overstate downstream gain. (iii) "Strong WD = 70% less overfitting" quoted without the single-epoch E-tax (Table 20) is exactly backwards at low epochs/compute.
- **Hidden assumptions:** unique pool is a *hard* constraint (U_D fixed, §1 framing); fresh-data cost/quality gradient is unmodelled (a repeat of FineWeb-Edu vs fresh FineWeb are treated only via different E fits, Tables 16–17 — P barely moves, App. E.3); no dedup/contamination treatment of the pool itself; validation is 512-token-truncated loss (App. B.5).

## 7. Interactions & Conflicts With Other Pillars
- **Muennighoff et al. 2023 (REF R27) — reconciliation, not just replacement (App. A, Tables 3–4, Fig. 9):** with *their published* base, `D̂,N̂` allocates to smaller models/more epochs (at U_D=25B/C=10²²: 7.0B/9ep vs Chinchilla-published 9.2B/7ep); with the base *refit on their own 29 single-epoch runs* (R² 0.711→0.989, Huber 0.0331→0.0115), R\*_N→3,294 disables `N̂` and the refit law allocates larger-models/fewer-epochs (6.3B/11ep), agreeing with P16 (§5 fn 1). Cross-study use: cite Muennighoff for the ≤64-epoch existence proof and the saturation intuition; cite P16 for the form and allocation. Do not stack both penalties.
- **WSD / cooldown (P17, KEEP; pattern in SmolLM3 B04 dossier: WSD, decay over final 10%, WD=0.1):** P16 tests **cosine-to-10% only** (Table 7) and reports *final* annealed loss. **Derived interaction, untested in P16:** under WSD the stable-phase checkpoints are un-annealed, so a P-coefficient fit on final losses does not transfer numerically to mid-stable checkpoints; penalty-vs-epoch curves must be re-measured post-cooldown per epoch cell (extra decay cost per cell — the exact inefficiency P17's reusable-stable-run argument tries to avoid). Synergy if handled that way: WSD stable runs + short cooldowns give cheap epoch-sweeps to fit our own P at Stage-1 scale; conflict if ignored: comparing a WSD stable checkpoint's loss against Eq. 6 predictions will misread annealing deficit as overfitting penalty.
- **Overtraining regimes (Olmicro B08: 275M–2.7B, ~423B–5.07T pretrain tokens per manifest notes; SmolLM3 B04: 3B on 11.2T tokens, WD=0.1, WSD):** these succeed by *fresh-token* overtraining (tokens/param ≫20) — in P16's variables that is the R_D=0 corner where the penalty vanishes and Chinchilla-fit E/A/B govern. **Derived warning:** P16 forbids simulating their tokens/param by repeating a small curated pool: 16 epochs over U_D with N/U_D≈1 already incurs ~0.43 nats penalty (**Derived**, §5) vs 0 for the same token count fresh. Whether Olmicro/SmolLM3 pools were truly unique at that scale is NOT STATED in the sources read for this dossier — their headlines can't be converted via P16 without a unique-token audit. Conversely P16 *supports* their design centre: spend on capacity+fresh data, not epochs.
- **Weight decay × optimizer pillar (Pillar 4):** P16's λ is AdamW decoupled WD at LR 2×10⁻⁴, β=(0.9,0.95) (Table 7). It says nothing about Muon-family WD semantics (Moonlight/NorMuon dossiers) — effective regularization per unit λ differs by optimizer; porting "λ=1.0" across optimizers is unsupported. The transferable object is the *method*: fit P per optimizer setting with Phase-1 locked, read off crossover.
- **Corpus quality (FineWeb vs FineWeb-Edu, App. E):** heavier filtering lowers E (1.8383→1.6857, Table 16) but moves 1p P by only ~5% (0.02305→0.02182) while λ moves it ~29× (App. E.3). Repetition tolerance is mostly a regularization/capacity property, not a corpus-quality property — don't expect a cleaner pool to licence more epochs; expect it to lower the floor.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict: Adopt as Default Fundamental for data-constrained allocation** (Stage 1 planning law), with coefficients refit on our own runs per App. D.1 protocol before quoting absolute thresholds. Prime Stage-1 ablation: epochs × size at fixed unique pool.
- **Stage 1 (100M–150M) concrete protocol:** fix U_D (e.g. 100M unique tokens from our FineWeb-Edu-style pool); train the {125M} shape (their Table 5 cell is our scale) at epochs {1,2,4,8,12,16} × λ {0.1, 1.0} with *everything else frozen* (their Table 7 is the template: AdamW β 0.9/0.95, clip 1.0 — but record that our LR/schedule/seq-len differ and refit Phase 1 on our single-epoch cells first). Fit Eq. 6 (report P ± bootstrap MAD) before touching Eq. 8; publish penalty-at-cell values, not bare 4p P. Decision rule: if our fitted epochs\* < planned epochs, move compute into N (next Table-5-style size up) rather than epochs, per §5.
- **Implementation notes:** (i) units = raw counts in Eqs. 1/8 (§3.2); (ii) Phase-1-locked two-stage fit, Huber log-space δ=10⁻³, multi-init grid — borrow their approach (code: `github.com/justinlovelace/data-constrained-scaling`, Abstract) rather than single-init fits, cf. App. A baseline-error lesson; (iii) allocation search = Eq. 9 sweep over epochs (App. D.5); (iv) if we run WSD, cooldown every epoch cell before fitting P (§7) — budget that decay cost explicitly; (v) quote PPL *and* BPB-style downstream in prescriptive cells (Tables 1–2 template), since BPB gaps shrink vs PPL (**Self-Reported** pattern, Table 1).
- **Stage 2 (0.6B–4B):** use P16 as the repeats-vs-fresh governor for any mid-training/specialist pool that is smaller than the token budget: compute (U_D, C) → epochs\* (Derived marginal formula, §5) and λ crossover (Table 22 pattern, refit). Fresh-token overtraining (Olmicro/SmolLM3 pattern) remains preferred when pool supply allows — P16 quantifies exactly how much repetition costs when it doesn't.
- **Unresolved (explicit):** independent replication (none); exponents >1B and >16 epochs (primary fit) / >64 epochs (any data); continuous-λ model; WSD/GQA/hybrid/seq>512 transfer; per-scale LR tuning effects; Muon-family WD interaction; fresh-data $/token vs compute $/FLOP breakeven (paper prices FLOPs only); seeds/CIs for Tables 1–2 prescriptive cells NOT STATED.
