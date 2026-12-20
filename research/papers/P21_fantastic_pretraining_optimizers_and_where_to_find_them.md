# P21 Fantastic Pretraining Optimizers and Where to Find Them
- **Source Type:** Primary Paper ICLR2026
- **Authors / Lab / Origin:** Kaiyue Wen, David Hall, Tengyu Ma, Percy Liang | Stanford University (Marin Project) | US | ICLR 2026 (PDF p.1: "Published as a conference paper at ICLR 2026")
- **Primary URL / Local PDF:** https://proceedings.iclr.cc/paper_files/paper/2026/file/ea4f0a6ad7088c9b93f22d74c0c9e8c2-Paper-Conference.pdf | `research/pdfs/P21_fantastic_optimizers_iclr2026.pdf` (1,686,336 B, 108 pp.; fetched 2026-12-13 via `curl.exe -fsSL`, exit 0; full text incl. Appendices A–M / Tables 1–184 extracted with pypdf and read)
- **Pillar(s):** Pillar 4 (Primary — optimizers/pretraining algorithms), Pillar 3 (Secondary — pretraining scaling protocol)
- **Project Stage Relevance:** Both — Stage 1 (100M–150M from-scratch): directly tested at 130M (§3.1, Table 4); Stage 2 (0.6B–4B specialist): tested at 520M and 1.2B, extrapolated beyond 1.2B only by the authors' own fit (§D.3), which predicts crossover by 7B
- **Recency & Supersession Check:** Current Dec 2026 SOTA benchmark for pretraining optimizers (ICLR 2026). It does not supersede the Muon-family successors it predates/coexists with — NorMuon (P20) and Polar Express (P19) postdate its plain-NS5 Muon baseline and are not tested here (see §7); within "plain Muon/SOAP/Kron vs tuned AdamW" it supersedes the 1.4–2× claims of Sophia/MARS/Muon-clip/Cautious/SWAN/DION/SPlus setups catalogued in §I (all numbers Self-Reported by those papers, re-evaluated here)
- **Verification Status:** Full Text + Ablations Verified (main text §§1–4, Appendices A–M, Tables 1–184, Figs. 1–13 read — REVISE loop1: Apps. K–M incorporated §§3.3/5/6/8). All benchmark numbers are **Self-Reported** (authors' own TPU pretraining runs; no independent replication in primary). Recomputed winners/deltas are tagged **Derived**. Items the paper does not state are tagged NOT STATED; internal inconsistencies are flagged in §6.

> **Specific questions answered up front**
> 1. **Is the headline 1.4×@0.1B → 1.1×@1.2B real?** Yes as a *token-efficiency* (not wall-clock/$) claim against coordinate-descent-tuned AdamW: "speedup does not exceed 1.4×" at 130M–520M (Abstract, §4.1, Fig. 4) and "diminishes to ≈1.1× for all these optimizers" (NAdamW, Muon, SOAP) at 1.2B (§4.1, Fig. 5). Exact final-loss tables are in §4.
> 2. **Which optimizer wins where?** Muon at 1×–2× Chinchilla (all of 130M/300M/520M, and all 1.2B cells); SOAP/Kron take over at 8× (130M: Kron 3.239; 300M: SOAP 3.030; 520M: SOAP 2.899) and SOAP edges Muon at 16× by 0.001 loss (§4, **Derived** from Tables 7–36, 161–184; Self-Reported source data). Scalar variance-reduced variants (NAdamW/Mars/Cautious) never win a cell.
> 3. **Why did prior papers claim 2×?** Weak AdamW baselines: tuning only AdamW's LR in the GPT-3 recipe (6e-4 → 8e-3) alone gives ~2× on 130M (Fig. 1 top-left, §3.2), and fixing shared hyperparameters (e.g. weight decay) across optimizers is unfair — Lion's optimum ≈0.6–0.7 vs AdamW's ≈0.1 (Fig. 1 top-right; Table 48). (§§1, 4.2, I)

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** This is a methodology paper, not a new optimizer: after coordinate-descent tuning *every* contender (and AdamW) separately, the claimed 1.4–2× (up to 3× for DION) pretraining speedups collapse to ≤1.4× at 130M–520M and ≈1.1× at 1.2B, matrix-preconditioned optimizers (Muon, SOAP, Kron, Scion) consistently beat scalar ones, and rankings flip both with data-to-model ratio and mid-training (LR-decay) checkpoints (Abstract; §§4.1–4.2). Its deliverable is the honesty baseline the whole subfield was missing.
- **Why an ML Researcher Cares:** It is the only Dec-2026 primary source that (a) tunes the baseline as hard as the challenger, (b) reports the full per-scale × per-data-ratio loss grid (Tables 7–36) plus the exact per-optimizer hyperparameters behind every cell (Appendix E–H, Tables 37–184), and (c) fits a hyperparameter scaling law `h(N,D)` validated at 1.2B (§3.4) — i.e. a reusable tuning recipe, not just a ranking. Any Stage-1 optimizer ablation we publish without this protocol will not be credible.
- **Supersedes / Competes With:** Re-evaluates Sophia (claimed 2×), SOAP (1.4×), Muon/Kimi Muon-clip (2×), MARS (2×), Cautious AdamW (2×), Block-wise LR Adam (2×), FOCUS (2×), SWAN (2×), DION (3×), SPlus (2×) — see §2/§I catalogue. Competes with concurrent Semenov et al. (2025), who find Mars/AdEMaMix > Muon in a small-batch GPU regime (§2, App. B; §7 here).

## 2. First-Principles Mechanism (Zero Buzzword Soup)
The paper's "mechanism" is about why optimizer comparisons lie, in three parts (all Self-Reported):

1. **Unequal tuning manufactures speedups.** The GPT-3-recipe AdamW baseline recycled by Sophia/MARS/Muon/Cautious/FOCUS papers uses peak LR 6e-4; retuning that one knob to 8e-3 gives ≈2× on a 130M model (Fig. 1 top-left; §3.2). Symmetrically, Muon recipes transferred an AdamW LR of only 8e-4–9e-4 (400M–1.5B, Kimi scaling expts) where AdamW wants far more (§I.4). A challenger tuned against a crippled baseline inherits a fake 2×.
2. **Shared hyperparameters are not neutral.** LR and weight decay sit in different places for different update geometries: for Lion on 130M the loss-vs-WD curve bottoms near WD≈0.6 vs AdamW's ≈0.1 (Fig. 1 top-right; Table 48 optimum λ=0.7 at 130M/1×), and Kron needs λ≈0.5 vs the conventional 0.1 — "crucial for Kron to outperform AdamW" (§4.2). Fixing λ=0.1 for everyone handicaps exactly the optimizers with non-Adam update scales.
3. **Two scaling axes move the answer.** (i) *Model size:* matrix-preconditioner advantage decays with N (1.4×→1.1×, Figs. 1/4/5) — authors conjecture the landscape-adaptation benefit shrinks at 1.2B where noise dominates, leaving Muon ≈ NAdamW (§4.1). (ii) *Data ratio:* at 1× Chinchilla Muon wins; by 8×–16× the second-order-momentum methods (SOAP, Kron) win — authors conjecture adaptivity to per-direction heterogeneity pays off with more tokens (§4.1). And (iii) *time:* during LR decay loss curves cross multiple times, so intermediate checkpoints can reverse the final ranking (Fig. 6 right; §§1, 4.2) — evaluating before decay compares mostly the decay schedule, not the optimizer.

Matrix vs scalar intuition (§§1, 3.1, 4.1): scalar optimizers rescale each coordinate independently (`m/√v`); matrix optimizers precondition the whole gradient matrix (orthogonalize it — Muon/Scion — or rotate into a Shampoo eigenbasis and apply Adam there — SOAP — or maintain Kronecker-factored/triangular preconditioners — Kron). After proper tuning *all* scalar methods cluster within ~1.2× of AdamW, while the matrix family clusters at ~1.3× (small models, §1) — suggesting the win comes from exploiting matrix structure, not from the specific brand.

## 3. Exact Method, Math & Implementation Spec

### 3.1 The ten (eleven) optimizers — exact list
Count reconciliation (flagged, not paper-stated explicitly): Abstract/Figs. 2–4 benchmark **ten** optimizers *including* AdamW; §3.1/Table 1 list **eleven** by adding Sophia, which is run only as a Phase-I supplement and deferred to §D.4 ("We defer the result of Sophia to Section D.4," §3.1 fn2). Table 1 (§3, p.4) groups them as:

| # | Optimizer | Class (Table 1) | Alg. (App. C) | State (App. C, verbatim) | Update essence |
|---|---|---|---|---|---|
| 1 | **AdamW** (baseline) | Baseline | Alg. 1 | `m, v` | `w ← w − η·m̂/(√v̂+ε) − ηλw` |
| 2 | **Nesterov AdamW (NAdamW)** | Variance-reduced AdamW | Alg. 2 | `m, v` | AdamW with `m̃ = β1·m + (1−β1)·ĝ` lookahead |
| 3 | **MARS** | Variance-reduced AdamW | Alg. 5 | `m, v, g_{t−1}` | AdamW on variance-reduced gradient `c_t = g_t + γ·β1/(1−β1)·(g_t − g_{t−1})` |
| 4 | **Cautious (AdamW)** | Variance-reduced AdamW | Alg. 7 | `m, v` | AdamW update masked to coordinates where `u·ĝ > 0`, rescaled by `1/mean(mask)` |
| 5 | **Lion** | Memory-efficient | Alg. 3 | `m` only | `w ← w − η·sign(β1·m + (1−β1)·ĝ) − ηλw` |
| 6 | **Adam-mini** | Memory-efficient | Alg. 6 | `m` (full shape), `v` = one scalar per parameter block | AdamW with per-block scalar second moment `v_b = β2·v_b + (1−β2)·mean(g²_b)` |
| 7 | **Muon** | Matrix-based | Alg. 8 | `m` (matrices); AdamW `m,v` on embedding/head/LayerNorm | `u = NS5(β·m + ĝ)`; `w ← w − η·u − ηλw` |
| 8 | **Scion** | Matrix-based | Alg. 9 | `m` | Muon update on transformer matrices; `sign`-GD (ηSignGD) on embedding/head |
| 9 | **Kron (PSGD)** | Matrix-based | Alg. 10 | per block ℓ: `µ` (full shape) + lower-triangular `Q_ℓ^i` per mode i | Kronecker-factored preconditioner, prob.-`pupd(t)` updates, balance every 100 steps |
| 10 | **SOAP** | Matrix-based | Alg. 11 | `m, v, G_A, G_B, Q_A, Q_B` | Adam in Shampoo eigenbasis: rotate `ĝ ← Q_A·ĝ·Q_B`, Adam-step, rotate back `Q_Aᵀ(·)Q_Bᵀ`; `Q` refreshed by QR every k steps |
| 11 | **Sophia(-H)** *(supplementary only)* | Hessian-approximation | Alg. 4 | `m, h` (diag. Hessian est., updated every k steps via Hutchinson probes) | clipped Newton: `θ ← θ − η·clip(m/max(γh,ε),1) − ηλθ` |

Muon Newton–Schulz detail (Alg. 8, App. C): 5 steps, `A = XXᵀ`, `B = −4.7750·A + 2.0315·A²`, `X ← 3.4445·X + B·X` (transpose if rows>cols), preceded by `X ← X/(‖X‖+ε)`; update rescaled by `s = √(max(1, rows(w)/cols(w)))` as printed. SOAP memory control: parameters partitioned into `block_size × block_size` blocks ("As in Anil et al. (2021)", Table 3 caption); at 1.2B SOAP additionally uses bf16 momentum (§I.3). Kron setup merges small dims / partitions into blocks per its `merge_small_dims`/`partition_grads_into_blocks` flags (Alg. 10).

**Memory-states table:** the paper gives **no single bytes/param table**; the State lines above (App. C, Algs. 1–11) are the primary source. **Derived** fp32-state cost (params stored fp32, §3.1): AdamW/NAdamW/Cautious/MARS ≈ 2 states/param (+1 for MARS `g_{t−1}` = 3); Lion/Muon-matrices/Scion ≈ 1 (+AdamW states on embed/head for Muon); Adam-mini ≈ 1 + (#blocks scalars); Sophia ≈ 2; Kron ≈ 1 + triangular factors per block; SOAP ≈ 2 + 2 gradient-covariance + 2 rotation matrices per block (the heaviest — hence blocking). Common overhead claim: matrix-optimizer step cost "can be reduced to under 10% through proper implementation" (§1, citing Vyas et al. 2025; Liu et al. 2025a) — but the benchmark compares **by tokens, not wall-clock** (§1, §3.1), so token-speedup ≠ $/FLOP-speedup (see §5–6).

### 3.2 Protocol — exact
- **Architecture:** Llama-2 (Touvron et al. 2023; Grattafiori et al. 2024), 32 layers for every size, seq len 4096, differing only in width/heads (Table 4, §D.1): 130M (d512, f2048, 8 heads), 300M (d768, f3072, 12), 520M (d1024, f4096, 16), 1.2B (d1536, f6144, 24).
- **Data:** OLMo-2-style mix — DCLM-baseline (3.8T tok) + StarCoder (0.25T) + ProofPile-2 (55B), Llama-3 tokenizer (§3.1). Chinchilla unit = **20 × non-embedding params** (Hoffmann et al. 2022). Realized token budgets (Tables 7–36 headers): 130M → 2/5/10/21B; 300M → 6/12/24/48B; 520M → 10/21/42/85B at 1×/2×/4×/8×; 1.2B 8× = 193B (Table 6).
- **Regimes:** 1×, 2×, 4×, 8× Chinchilla for 130M/300M/520M (Phase I+II = 12 settings); 1.2B at 1×–8× and 130M/300M at 16× in Phase III case studies (§3.4) — only AdamW/NAdamW/Muon/SOAP are run in Phase III (1.2B @1–8× T161–176; 130M/300M @16× T177–184), incl. SOAP @1.2B (T169–172) and @16× (T181–182); no 1.2B/16× run exists, **not** all ten everywhere.
- **Precision/hardware:** JAX on TPU v5 (v5lite for the Semenov comparison, App. B: 128 chips ≈ 12 H100s); params fp32, activations bf16 (§3.1). Batch sizes are tuned per regime (BSZ column, Tables 37–184; typically 128 seqs ≈ 0.52M tok at 130M, 256 in both 1.2B tables (T161–176) and 16× tables (T177–184; exception T183 Muon 130M/16× BSZ=128)) and are *not* <0.4M tokens (App. B).
- **Metric:** final C4-EN validation loss (primary; proxy per Bhagia et al. 2024), plus ARC-E/C, BoolQ, COPA, CommonsenseQA, HellaSwag, LAMBADA, OpenBookQA, PIQA, WSC273, Winogrande (acc + bits-per-byte) (§3.1; Tables 6–36). HellaSwag tracks loss gains (Fig. 2 bottom).

### 3.3 Tuning budget — exactly what was spent (per optimizer available)
Three phases (§3.2–3.4). **Total tuning/compute budget (Appendix M.1, pp.103–104, Self-Reported): 150 unique tuples, 4,281 runs, 7,542.52 tracked hours, 186.42T GFLOPs (as printed), 52,359.48 H100-equivalent hours using 989 TFLOPS as 1 H100 throughput (=2,181.64 H100-equivalent days / 5.98 years); no $ conversion is given in primary and none is added here.** Phase split (App. M.2–M.4): Phase I 61 tuples / 3,772 runs / 5,456.01 h / 22,275.52 H100-equiv. h; Phase II 54 tuples / 407 runs / 1,749.34 h / 19,936.05 H100-equiv. h; Phase III 32 tuples / 102 runs / 337.17 h / 10,147.90 H100-equiv. h (final normalized tally: 147 tuples — App. M, p.108). Phase I coordinate descent therefore dominates run count (3,772/4,281). What else is exact:

- **Phase I (§3.2):** full coordinate descent (CD) per optimizer at **6 settings** (130M/300M/520M @1×; 130M @2×/4×/8×). Every hyperparameter gets a discrete grid (AdamW example: LR, WD, warmup, β1, β2, ε, grad-clip, batch size); one-at-a-time sweeps from the paper/common init, accept a change only if val loss improves > Δ1=3×10⁻³, repeat passes to convergence. Appendix E (Tables 37–100) lists each single-knob deviation run for 130M@1×–8×, 300M@1×, 520M@1× — e.g. AdamW/Muon/SOAP tables carry 19–34 deviation rows per setting (**Derived** count from Tables 37/77/83). Result: a coordinate-wise local optimum per optimizer × regime.
- **Phase II (§3.3):** identify *scaling-sensitive* hyperparameters (definition: no single value within Δ2=6.4×10⁻³ of best loss `L*_r` works across all Phase-I regimes) and re-sweep only those at 6 more settings (300M/520M @2×/4×/8×) → 12 near-optimal settings total. Appendix F (Tables 101–160).
- **Phase III (§3.4):** fit `h(N,D) = α·N^(−A)·D^(−B) + β` per scaling-sensitive hyperparameter on the 12 (N,D,h) triples (nonlinear least squares); validation: predicted vs full Phase-I sweep at 1.2B/1× for AdamW agree within 3×10⁻³ final loss. Then extrapolate (1.2B runs; 16× runs). Appendix G/H (Tables 161–184).

Scaling-sensitive knobs carried into Phase II (Table 5, §D.2; subset in Table 3) — exact:

| Optimizer | Scaling-sensitive hyperparameters (Table 5) |
|---|---|
| AdamW | learning rate, warmup, weight decay, batch size |
| Nesterov AdamW | learning rate, warmup |
| Lion | learning rate, beta2 |
| Adam-mini | learning rate, weight decay, warmup |
| Cautious | learning rate, batch size |
| MARS | learning rate, warmup, beta1 |
| Scion | learning rate, beta1, # decay steps in WSD |
| Muon | learning rate |
| SOAP | learning rate, warmup, block size |
| Kron | learning rate |

(i.e. most non-LR knobs transfer across scale once set at ≤520M — the practical tuning shortcut, §3.3.) Representative converged optima at 130M/1× (first row, Link 0, of each Appendix-E table; Self-Reported):

| Optimizer (130M, 1×) | Key optimum (Table) | Loss |
|---|---|---|
| AdamW | η=0.008, λ=0.1, warmup 2000, BSZ 128, β1/β2=0.9/0.98 (T37) | 3.529 |
| NAdamW | η=0.008, λ=0.1, β1=0.95 (T60) | 3.531 |
| Lion | η=0.002, λ=0.7, β2=0.95 (T48) | 3.552 |
| MARS | η=0.016, λ=0.1, γ=0.025, β2=0.95 (T54) | 3.537 |
| Cautious | η=0.008, λ=0.1, β1=0.95 (T43) | 3.535 |
| Adam-mini | η=0.008, λ=0.1 (T65) | 3.542 |
| Kron | η=0.002, λ=0.7, blocksize 256 (T71) | 3.492 |
| SOAP | η=0.016, λ=0.1, blocksize 256, β1/β2=0.95/0.98 (T77) | 3.483* |
| Muon | η=0.016 (ηAdam=0.0032), λ=0.1, βμ=0.95, linear decay (T83) | 3.464 |
| Scion | η=0.016 (ηAdam=0.0032), λ=0.1 (T89) | 3.477 |
| Sophia | η=0.004, λ=0, γ=0.0125, warmup 4000 (T95) | 3.544 |

*SOAP Table 77 optimum (3.483) differs by 0.004 from Table 28's 3.487 for the same cell — see §6 anomalies. At 1.2B (Tables 161–176): AdamW η=0.002 λ=0.2 BSZ256; NAdamW η=0.004 λ=0.1; Muon η=0.004 ηAdam=0.0012 — alt run η=0.008 is better **only at 1×** (2.886 vs 2.891, T173) and worse at 2× (2.833 vs 2.827, T174) and 4× (2.793 vs 2.780, T175); no η=0.008 alt row is printed at 8× (T176, Link 0 only: 2.748); SOAP η=0.004, blocksize 512, fpc=10, βshampoo=0.9. **Schedule note (App. L, Fig. 13):** Muon here uses a linear LR schedule (Tables 83–88/173–176 "linear"); swapping to cosine at 130M/1× differs by <2e-3 in final loss — schedule shape (within these two) is not the ranking driver.

Speedup definition (§3.3): fit AdamW loss-vs-data `L̂_N(D) = α_N·D^(−B_N) + β_N` per model size; an optimizer reaching loss L at D_opt gets speedup `D_AdamW(L)/D_opt` (equivalent-data ratio, Figs. 3–5). This is the sole basis of the "1.4×/1.1×" headlines — token-equivalence, not measured speedup (tokens/step identical by construction).

## 4. Verified Empirical Evidence & Ablations
All values **Self-Reported** (authors' runs). Final C4-EN loss (lower better), optimal config per cell (Tables 7–36; data sizes §3.2). Sophia excluded here (supplementary, §D.4/Fig. 8: underperforms AdamW at small compute, "doesn't offer significant speedup," λ*=0 Table 95).

**130M** (2B/5B/10B/21B tok):

| Optimizer | 1× | 2× | 4× | 8× |
|---|---|---|---|---|
| AdamW (T31) | 3.529 | 3.409 | 3.322 | 3.262 |
| NAdamW (T16) | 3.531 | 3.394 | 3.319 | 3.251 |
| MARS (T7) | 3.537 | 3.396 | 3.323 | 3.247 |
| Cautious (T25) | 3.535 | 3.403 | 3.334 | 3.253 |
| Lion (T13) | 3.552 | 3.409 | 3.331 | 3.252 |
| Adam-mini (T34) | 3.542 | 3.416 | 3.328 | 3.266 |
| Muon (T10) | **3.464** | **3.369** | 3.296 | 3.240 |
| Scion (T22) | 3.477 | 3.379 | 3.302 | 3.246 |
| Kron (T19) | 3.492 | 3.389 | 3.307 | **3.239** |
| SOAP (T28) | 3.487 | 3.376 | **3.295** | 3.240 |

**300M** (6B/12B/24B/48B):

| Optimizer | 1× | 2× | 4× | 8× |
|---|---|---|---|---|
| AdamW (T32) | 3.264 | 3.166 | 3.094 | 3.043 |
| NAdamW (T17) | 3.248 | 3.160 | 3.090 | 3.039 |
| MARS (T8) | 3.249 | 3.158 | 3.097 | 3.040 |
| Cautious (T26) | 3.260 | 3.165 | 3.094 | 3.043 |
| Lion (T14) | 3.268 | 3.170 | 3.100 | 3.046 |
| Adam-mini (T35) | 3.272 | 3.178 | 3.103 | 3.049 |
| Muon (T11) | **3.224** | **3.143** | **3.079** | 3.032 |
| Scion (T23) | 3.232 | 3.152 | 3.086 | 3.039 |
| Kron (T20) | 3.244 | 3.151 | 3.083 | 3.031 |
| SOAP (T29) | 5.437† | 3.147 | 3.082 | **3.030** |

†Anomaly: Table 29 prints 5.437 (with LAMBADA 0.001 — a diverged/broken run) for SOAP 300M/1×, contradicting Table 81's tuned optimum of 3.231 for the identical cell. Treated as a printed error; the valid-run winner at 300M/1× is Muon either way (§6).

**520M** (10B/21B/42B/85B):

| Optimizer | 1× | 2× | 4× | 8× |
|---|---|---|---|---|
| AdamW (T33) | 3.110 | 3.023 | 2.958 | 2.913 |
| NAdamW (T18) | 3.100 | 3.013 | 2.955 | 2.907 |
| MARS (T9) | 3.101 | 3.015 | 2.955 | 2.906 |
| Cautious (T27) | 3.100 | 3.017 | 2.956 | 2.910 |
| Lion (T15) | 3.108 | 3.029 | 2.965 | 2.915 |
| Adam-mini (T36) | 3.112 | 3.027 | 2.966 | 2.912 |
| Muon (T12) | **3.073** | **3.002** | **2.945** | 2.900 |
| Scion (T24) | 3.080 | 3.007 | 2.952 | 2.904 |
| Kron (T21) | 3.084 | 3.009 | 2.946 | 2.900 |
| SOAP (T30) | 3.079 | 3.004 | 2.957 | **2.899** |

**Winners per cell (Derived** from above**;** bold = cell winner**):** Muon sweeps every 1× and 2× cell and 520M/4×; SOAP wins 130M/4×, 300M/8×, 520M/8×; Kron wins 130M/8× (3.239 vs Muon/SOAP 3.240 — a 0.001 tie). Matrix-vs-AdamW loss gaps shrink in *relative* terms with size: e.g. best-vs-AdamW Δ=0.065 (130M/1×) → 0.040 (300M/1×) → 0.037 (520M/1×) (**Derived**). Converted through the AdamW scaling fit (Figs. 3–4, §3.3 method): **speedup ≤1.4× everywhere, ≈1.3× for matrix methods <520M, <1.2× average for scalar methods; matrix speedup *grows* with data budget within a size but *falls* with model size** (§4.1 patterns 1–3). Downstream (table-verified, Self-Reported): HellaSwag 0-shot at 8× — 130M: AdamW 0.391 (T31) → best Muon 0.407 (T10), full 10-optimizer range 0.390 (Adam-mini, T34)–0.407 (T7–T36); 520M: AdamW 0.578 (T33) → Muon 0.587 (T12), full range 0.571 (Lion, T15)–0.587 (T9/T12–T18/T20–T36). [REVISE loop1 correction: earlier "≈0.32→0.40 / ≈0.52–0.58" were Fig. 2 axis limits, not data ranges — replaced with table values above.]

**1.2B Phase-III losses** (Tables 161–176; hyperparameters extrapolated by the §3.4 law, then rounded to grid):

| Optimizer | 1× | 2× | 4× | 8× |
|---|---|---|---|---|
| AdamW (T161–164) | 2.905 | 2.836 | 2.787 | 2.752 |
| NAdamW (T165–168) | 2.902 | 2.833 | 2.785 | 2.749 |
| SOAP (T169–172) | 2.940 | 2.829 | 2.783 | 2.749 |
| Muon (T173–176) | 2.891 | 2.827 | 2.780 | **2.748** |

(Muon η=0.008 alt: 2.886@1× better than η=0.004's 2.891 (T173), but worse @2× 2.833 vs 2.827 (T174) and @4× 2.793 vs 2.780 (T175).) At 1.2B the gaps collapse to 0.003–0.014 (**Derived**); SOAP/1× is *worse* than AdamW. Authors' equivalent-data speedup: "≈1.1× for all these optimizers" and "no longer leads to downstream improvements" (Fig. 5 mid; §4.1; Table 6 below). Fig. 5 caption: Muon/SOAP "no longer significantly speed up over NAdamW."

**Downstream at 1.2B/8× (193B tok), Table 6 (Self-Reported; SOAP row absent from printed table — §6):** Avg over 10 benchmarks — AdamW **67.15**, Muon 66.98, NAdamW 66.70 (e.g. HellaSwag 67.56/67.67/67.40; PIQA 76.12/77.09/77.15; ARC-E 74.49/73.53/73.61). I.e. tuned AdamW is statistically indistinguishable from Muon/NAdamW downstream at 1.2B.

**16× case studies** (Tables 177–184, Fig. 5 right, Fig. 9): 130M — SOAP 3.191, Muon 3.192, NAdamW 3.200, AdamW 3.207; 300M — SOAP 2.990, Muon 2.991, NAdamW 2.998, AdamW 3.001. SOAP "outperforms Muon" at 16× by exactly 0.001 loss in both sizes (**Derived**) — directionally as claimed in §4.1, magnitude is a tie for practical purposes.

**Scaling-law fits (§D.3, Eq. 1 `L(N,D)=αN^(−A)+βD^(−B)+γ`):** AdamW α=21.4289, A=0.1555, β=276.4235, B=0.2804, γ=1.7324 (RMS 3×10⁻³); Muon α=32.7458, A=0.1864, β=59.0221, B=0.2074, γ=1.8063 (RMS 5×10⁻³). Authors' extrapolation: at 7B/1× Muon yields *higher* loss than AdamW (Self-Reported fit, §D.3) — treat as a warning shape, not a measurement.

**Ablations that drive the gains (§§4.1–4.3):** (1) matrix preconditioning — all of Muon/SOAP/Kron/Scion beat all scalar methods at every size/ratio (Fig. 2); (2) variance reduction within scalars — NAdamW/Mars/Cautious > AdamW "except for a small lag at the smallest experiment" (§4.1; visible: at 130M/1× all three lose to AdamW, 3.531–3.537 vs 3.529); (3) memory-savers — Lion/Adam-mini within ≤5% slowdown of AdamW despite 1-state memory, sometimes better (§4.1); Lion's deficit *widens* with scale, Adam-mini's *narrows*. Saturation: at 8× the three matrix methods "converge to a similar loss" (Fig. 1 caption). Common phenomena (§4.3, Fig. 7): param norms track LR decay under WD; grad norms *rise* during decay without loss rising; train/eval loss trends coincide for all optimizers — none of this is optimizer-specific.

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** Yes — this is a small-model paper: 130M–1.2B, 2B–193B tokens (§3.1, Table 4). No run ≥1.2B exists in primary; >1.2B claims are fit extrapolations (§D.3).
- **Expected Behavior at 100M–150M (Stage 1) and 0.6B–4B (Stage 2):**
  - *Stage 1 (100–150M):* **in-range.** At 130M expect matrix methods ≈1.3–1.4× token-equivalent at 1×–2× Chinchilla, decaying toward ≈1.2× at 8× in loss terms (Δ0.065→0.023, §4 **Derived**) — but realized speedup grows with data budget per Fig. 4 fit. Cheapest robust Stage-1 default from this evidence: Muon (1 scaling-sensitive knob: LR only, Table 5) or SOAP at high ratios; NAdamW is the zero-risk scalar fallback.
  - *Stage 2 (0.6B–4B):* expect only **≈1.1–1.3×** token-equivalent (520M: Δ0.037→0.014; 1.2B: Δ≈0.004–0.014, Tables 161–176) and possibly *no* downstream gain (Table 6). Beyond 1.2B the authors' own fit crosses over by 7B (§D.3). Budget accordingly: optimizer choice is a second-order lever at Stage-2 scale; do not pay SOAP's memory/complexity for a hoped-for 2×.
- **KV-Cache, Host RAM & Peak VRAM Impact:** Optimizer changes **inference KV-cache by 0 B/token** (same Llama-2 arch; §3 is training-only). Training-side: state counts in §3.1 table (Derived fp32 bytes/param: AdamW-family 8 B/param for m+v, Lion/Muon-matrix 4 B/param + AdamW-on-embed/head, MARS 12, SOAP heaviest with G_A/G_B/Q_A/Q_B per block — paper mitigates by blocking + bf16 momentum at 1.2B, §I.3). On a 4GB-VRAM/16GB-RAM laptop, optimizer state + fp32 master weights (not KV) is the binding training constraint at 100M–1.2B; Lion/Adam-mini/Muon(no-v) are the VRAM-cheap options, SOAP the expensive one. Exact peak-VRAM numbers: NOT STATED.
- **Verbosity & Wall-Clock Reality:** No output-token effect claimed or measured (pretraining loss study). Wall-clock: **NOT MEASURED** — comparisons are by tokens needed (§1); the "<10% step overhead" for matrix methods is imported from prior papers (§1), and SOAP's blocking/bf16 "may lead to slightly lower step-wise performance" (§I.3). Net $ speedups will be ≤ token speedups. Tuning cost is quantified in primary (App. M.1, Self-Reported): the full study behind §§3–4 cost **4,281 runs / 7,542.52 tracked hours / 52,359.48 H100-equivalent hours** (989 TFLOPS conversion; no $ conversion given or added here) — Phase I alone is 3,772 runs (App. M.2). No analogous $ figure exists for a single 130M run in primary; the transferable shortcut is therefore mandatory at student budget: Table 5 (retune only scaling-sensitive knobs) + published optima (App. E–H) + the `h(N,D)` law (§3.4), rather than replicating the 12-setting × 11-optimizer coordinate grids (Tables 37–160).
- **4-Axis summary:** (1) Capability: +0.01–0.07 loss at ≤520M, ~0 at 1.2B (Self-Reported). (2) Params: unchanged (0.1–1.2B as listed). (3) VRAM/KV: ΔKV=0; training-state cost varies 1–3+ fp32 states/param (§3.1). (4) Verbosity/wall-clock: unmeasured; token-equivalence only.

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **Ranking flips mid-training (the paper's central warning):** during LR decay curves cross repeatedly; WD variants (Muon WD=0/0.1/0.2, 520M/1×) show "misleading faster loss improvement but plateaus later" (Fig. 6 right; §4.2); early loss "exaggerates performance gaps… and can reverse the eventual ranking" (§4.2). Rule: compare only at end-of-training, fully decayed (§§1, 4.2).
- **Hyperparameter sensitivity is ranking-destroying:** "slight deviations… often lead to degradation large enough to flip the ordering" (§4.2). Concrete: 2× optimal LR "diminishes Soap's loss improvement over Mars" on 520M/8× (Fig. 6 left; SOAP η=8e-3 vs 4e-3 runs cross); one-knob deviations move Muon/Mars/SOAP losses across a 0.02 band where order shuffles arbitrarily (Fig. 6 mid). Appendix tables show cliff edges: SOAP β1=0.8 → loss 4.87 (T77)/4.63 (T82); SOAP η=0.016 at 300M/1× → 5.559 (T81); SOAP blocksize 128 at 520M/1× → 5.395 (T82); SOAP warmup=0 at 520M/1× → 6.106 (T82); AdamW η=0.008 at 1.2B/1× → 7.347 (T161). (All Self-Reported ablation rows.)
- **Benchmaxxing anatomy of prior 2× claims (§I, each item Self-Reported diagnosis):** Sophia/MARS/Cautious/Blockwise/FOCUS reused a 6e-4-LR AdamW (Sophia also non-random data order in Levanter — "complete random shuffling is crucial for large LR"); Kimi Muon: AdamW LR 8–9e-4 too low + MoE comparison at non-decayed LR favored Muon (independent Essential-AI re-eval: Muon only 1.1–1.2×); SWAN/DION compared <1× Chinchilla (where matrix speedup is largest) and DION's communication saving is *outside* this study's scope; SPlus used constant LR. SOAP (1.4× claimed) is the honest exception — "one of the few works that conduct independent hyperparameter sweeping for the baseline" (§4.1) and its reproduced 1.2–1.3× (300M/520M) is closest to claim (§I.3).
- **Regime fragility (batch size is a ranking variable):** concurrent Semenov et al. (small-batch GPU, 0.02–0.1M-token batches) find Mars/AdEMaMix > Muon; authors attribute the flip to their ≥0.4M-token TPU batches favoring matrix methods and variance-reduction dominating in noise-dominated small-batch regimes (App. B). **App. K batch sweep (130M @1×–8×, 300M @1×–2×, 1.2B @1× in Figs. 11–12; batch 128/256/512, LR re-swept per batch, Self-Reported): (i) minimum achievable loss *increases* with batch size for both AdamW and Muon; (ii) Muon's loss increases *slower* than AdamW's, so Muon's speedup over AdamW *grows* with batch size.** Authors' practice rules (App. K): scale LR as `LR_new = LR_base·√(B_new/B_base)` (√-scaling until a critical batch, then constant optimal LR); larger batches (≤512 tested) usable without loss *if* LR is rescaled; for fastest decent loss use Muon at largest batch (also amortizes its step overhead), for best loss at fixed data use Muon at smallest batch. **Direct risk:** a student single-GPU Stage-1 run at small batch may reproduce Semenov's ranking, not P21's (§7) — always disclose batch size/tokens-per-batch alongside any optimizer ranking.
- **Printed anomalies / internal inconsistencies (do not silently "fix"):** (i) SOAP 300M/1× final loss 5.437 in Table 29 vs tuned optimum 3.231 in Table 81 — unresolved; (ii) SOAP 130M/1× 3.487 (T28) vs 3.483 (T77); (iii) Table 6 omits the SOAP row its caption implies (only AdamW/NAdamW/Muon printed, p.30); (iv) "ten" (Abstract) vs "eleven" (§3.1) optimizer count — reconciled in §3.1 here as 10 main + Sophia supplementary; (v) Kron optimal WD "approximately 0.5" (§4.2) vs λ=0.7 optimum at 130M/1× (T71) — regime-dependent, both printed; **(vi) CORRECTION (REVISE loop1): an earlier draft of this dossier stated total run count/TPU-hours were "NOT STATED" — that was wrong: Appendix M.1 (pp.103–104) states 150 unique tuples, 4,281 runs, 7,542.52 tracked hours, 186.42T GFLOPs (as printed), 52,359.48 H100-equivalent hours at 989 TFLOPS (Self-Reported); corrected figures are used in §§3.3/5/8 and no $ conversion beyond the paper's H100-equivalent hours is introduced.**
- **Hidden assumptions:** large tuned batches (≥0.4M tok), TPU-v5 JAX, fp32 params, fully-decayed schedules, C4-EN loss as downstream proxy (HellaSwag-checked, Fig. 2); no wall-clock, no energy/$, no distributed-communication accounting (DION's selling point explicitly excluded, §I.6); coordinate descent assumes near-separable hyperparameter effects (validity argued App. J, Thm. 4 — under stated smoothness/no-saddle assumptions).

## 7. Interactions & Conflicts With Other Pillars
- **Muon family — P18 (Moonlight/Muon scaled):** P21's Muon (Alg. 8: NS5 + momentum `β`, rescale `√max(1, rows/cols)`, WD λ, AdamW only on embed/head/LN) is *not* P18's exact recipe (P18: decoupled WD + `0.2·√max(A,B)` RMS-matching to AdamW, enabling LR transfer). P21's verdict disciplines P18's headline: the Kimi/Moonlight-lineage "2×" traces to under-tuned AdamW (LR 8–9e-4) and non-decayed comparisons (§I.4); with both tuned, Muon ≈1.3–1.4×@130M→1.1×@1.2B token-equivalent, and §D.3's fit predicts Muon *loses* to AdamW by 7B/1×. P18's MoE/16B-scale evidence is outside P21's dense ≤1.2B scope — conflict is about the *dense small-model* claim, not MoE throughput.
- **P19 (Polar Express):** replaces Muon's NS5 quintic with an optimal matrix-sign iteration at equal FLOPs. P21 uses classic NS5 (coeffs in §3.1) and never tests Polar Express; since P21 finds matrix methods cluster tightly (Muon≈SOAP≈Kron≈Scion within ~0.01–0.02 loss at 8×), a better orthogonalization is unlikely to overturn the 1.4×→1.1× decay, but P19's NS-quality gain is *additive headroom on top of* P21's Muon numbers.
- **P20 (NorMuon):** adds neuron-wise second-moment adaptivity *after* orthogonalization — precisely the adaptivity P21's Muon lacks (matrix path has no `v`) and whose absence P21 blames for Muon's 8×–16× loss to SOAP/Kron ("second-order momentum… adaptivity to heterogeneity," §4.1). NorMuon is therefore the natural candidate to recover the high-ratio regime while keeping Muon's 1-state memory; P21 provides the tuned baseline (Tables 83–88, 173–176) any NorMuon claim must beat. (Hypothesis framing is this dossier's, tagged as such; P21 does not test NorMuon.)
- **SOAP lineage:** P21 confirms SOAP's own paper was the most honest baseline (§4.1) yet still infers SOAP's blocking+bf16-momentum implementation shaves its step-wise edge (§I.3). SOAP wins only at high data ratios (8×: 300M/520M; 16×: by 0.001) — pair SOAP with overtrained Stage-1/Stage-2 runs, not 1× Chinchilla budgets.
- **Pillar 3 (data/scaling):** the `h(N,D)` hyperparameter law (§3.4) and `L(N,D)` fits (§D.3) couple optimizer choice to data-ratio policy: retuning need is mostly LR (+warmup/WD/BSZ for AdamW-family, Table 5), so data-mixture experiments can hold optimizer HPs fixed across ratios *except* LR. Conversely §3.1's ≥0.4M-token batches + App. B's batch-size interaction warn that data-parallel/batch decisions (Pillar 3/7) change which optimizer wins.
- **Pillar 1/2 (architecture):** matrix optimizers presuppose large dense weight matrices (Muon/Scion skip embed/head/LN — Alg. 8/9); hybrid/looped/linear-attention architectures with many small or shared matrices are outside tested scope (Llama-2 dense only, Table 4) — transfer is an assumption, §5.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict:** Adopt as Default Fundamental (evaluation protocol) + Prime Stage 1 Ablation (Muon vs tuned AdamW/NAdamW). Not a default optimizer mandate: at Stage-2 scale the gain is ~1.1× token-equivalent and downstream-nil (Table 6).
- **Stage-1 protocol (copy exactly):** Llama-style 130M-class ablation with (a) coordinate-descent tune *each* optimizer separately (acceptance Δ>3×10⁻³, §3.2) starting from P21's published optima (§3.1 table; full grids Tables 37–100), (b) compare only fully-decayed end-of-training C4 loss (never mid-training checkpoints — Fig. 6), (c) report ≥2 Chinchilla ratios (1× and 8×) because the winner flips (Muon→SOAP/Kron), (d) tune batch size too (AdamW/Cautious scaling-sensitive, Table 5) and disclose tokens/batch + hardware (App. B regime warning).
- **Optimizer shortlist for our ablations:** Muon (best ≤2×, single sensitive knob = LR, 1-state matrices) vs NAdamW (captures most of the 1.2B gain at AdamW memory, §4 Table 161–176) vs SOAP (only if training ≥8× Chinchilla; budget its G/Q state + blocking, §3.1). Include Lion/Adam-mini as the memory-cheap controls (≤5% token penalty, §4.1) for the 4GB-VRAM story. Skip Sophia (no significant speedup, §D.4) and treat MARS/Cautious as optional scalar arms.
- **PyTorch implementation notes:** Muon path = momentum (`β·m+g`, Nesterov form Alg. 8) → NS5 (coeffs 3.4445/−4.7750/2.0315, 5 iters, transpose trick) → scale `√max(1,rows/cols)` → `−η·u −ηλw`; keep embedding/head/LayerNorm on AdamW with its own ηAdam (P21 tunes it separately: 0.0032@130M, 0.0012@1.2B — App. B credits part of Muon's edge to this). SOAP path needs blocking (`block_size` 256@130M → 512@1.2B) to fit student VRAM. Schedule: P21's Muon runs use a linear schedule (App. E/G tables); App. L (Fig. 13) shows cosine vs linear at 130M/1× differs <2e-3 final loss, so either is defensible if fully decayed — do not compare a decayed run against a non-decayed one (Fig. 6). No verified code link is given in primary for the benchmark harness (Marin Project acknowledged, p.11 — Link column in Tables 37–184 points to runs, not a repo); implement from App. C Algs. 1–11 verbatim.
- **$ expectations (honest):** Stage 1 at 130M: budget for tuning first — P21's full benchmark cost 4,281 runs / 52,359.48 H100-equivalent hours (App. M.1, Self-Reported; 989 TFLOPS conversion, no $ conversion in primary or added here), so do **not** replicate it: use P21's shortcut Table 5 + published optima + `h(N,D)` law (validated within 3×10⁻³ @1.2B, §3.4); expect ≤1.4× *tokens*, less in wall-clock/$ (step overhead unmeasured in primary, §5). Stage 2 at 0.6–4B: expect ≈1.1× tokens and no reliable downstream delta (Table 6); spend the $ on data/tokens, keep tuned AdamW/NAdamW as the bar any Muon-family (P18/P19/P20) variant must clear under this protocol.
