# P15 Scaling Laws with Vocabulary: Larger Models Deserve Larger Vocabularies
- **Source Type:** Primary Paper
- **Authors / Lab / Origin:** Chaofan Tao (Univ. of Hong Kong; Sea AI Lab internship, p.1 fn), Qian Liu, Longxu Dou, Min Lin (Sea AI Lab), Niklas Muennighoff (Contextual AI / Stanford), Zhongwei Wan (Ohio State), Ping Luo, Ngai Wong (HKU) | Sea AI Lab + HKU et al. | Global | Jul 2024 (arXiv:2407.13623v1; v3 read, 1 Nov 2024, PDF p.1; NeurIPS 2024)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2407.13623 | `research/pdfs/P15_2407.13623_vocab.pdf` (3,640,181 B, 33 pp. incl. appendices + NeurIPS checklist) | HTML `research/pdfs/P15_2407.13623_vocab.html` (474,699 B, v3) | extracted text `research/pdfs/P15_extracted.txt` | linked code fetched this run (code is **not** the paper; labelled "code/repo" wherever used): `research/pdfs/P15_repo_optimal_Nv_predict.py`, `P15_repo_approach1_isoflops.py`, `P15_repo_approach2_derivative.py`, `P15_repo_approach3_isoloss.py`, `P15_repo_utils.py`, `P15_repo_model.py`, `P15_repo_README.md` | recomputation scripts `research/pdfs/check_p15b.py`, `check_p15d.py`, `check_p15e.py`, `check_p15f.py`, `check_p15h.py`
- **Pillar(s):** Pillar 3 (Primary)
- **Project Stage Relevance:** Stage 1 (100M–150M from-scratch): prime vocab-sizing ablation, with the 100–150M numbers in §5/§8 available **only as labelled Derived extrapolations** from the fitted laws (the paper's fit rows bracket this range — 85M and 151M non-vocab params, Table 4 — but it never runs or names a 100–150M recommendation); Stage 2 (0.6B–4B): directly verified at 2.87B non-vocab params (§5, Tables 2–3), but a Stage-2 base's tokenizer is normally inherited, so this applies to from-scratch tiny specialists, not vocab surgery.
- **Recency & Supersession Check:** **Bedrock single-vocab sizing law, scope-limited (Dec 2026):** still the cleanest compute-optimal vocab prediction for a dense, English, BPE, single-tokenizer transformer (its own stated scope, §6/App. B). It is challenged, not superseded, by the 2025 REF **Over-Tokenized Transformer** (R26, §7: decoupled input/output vocabularies), and its compute-optimal values are routinely exceeded by 2025–26 production tiny models trained far past compute-optimality on multilingual/code mixes (§7). Paper version read: v3 (1 Nov 2024).
- **Verification Status:** Full Text + Ablations Verified (PDF extracted and read end-to-end, §§1–7 + Appendix A.1–A.12, B.1–B.4, Tables 1–5, Figs. 1–14, checklist). All results **Self-Reported** (author pretraining on SlimPajama + lighteval zero-shot downstream, §5; no independent replication; checklist Q7: downstream SDs reported in Tables 2–3, pretraining runs have no error bars/seeds because of cost). Recomputations this run are tagged **Derived**; figure-only values are tagged NOT STATED/[UNVERIFIED].

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** Vocabulary size is a scaling variable, not a constant: three independent estimators (IsoFLOPs power-law fits, a FLOPs-derivative, and a parametric loss fit, §4) converge on `N_v^opt ∝ N_nv^γ` with γ ≈ 0.83 < 1 (Abstract, §1, Fig. 1), i.e. `N_v ∝ C^0.42` while `N_nv ∝ C^0.50` (§4.1). Most LLMs under-allocate vocabulary at compute-optimality — e.g. Llama2-70B "should have been at least 216K, 7× its 32K" (Abstract; Table 1: 212K/231K/218K by approach, §5). **Self-Reported verification at 2.87B non-vocab params:** at a fixed 2.3e21 FLOPs (overtrained regime) moving 32K→43K lifts ARC-Challenge 29.1→32.0 and 7-task average 50.3→51.6 (Table 3).
- **Why an ML Researcher Cares:** It replaces copying Llama's 32K (or Qwen's 152K) with a computable allocation `(N_nv, N_v, H)` from a FLOPs budget (§4.1), and it is the only paper in the corpus that prices vocabulary in the same units (params, FLOPs, characters) as body size and data. The effect is small but consistent (+0.6 to +1.3 avg points across under/compute-opt/overtrain, Tables 2–3, **Self-Reported**) — exactly the size of win a Stage-1 ablation can detect or refute.
- **Supersedes / Competes With:** Kaplan et al. and Hoffmann et al. (Chinchilla) scaling laws that fix/ignore `V` (§1, §2, §6) — P15 extends their `(N, D)` allocation to `(N_nv, N_v, H)` jointly. It does **not** settle the decoupled-vocabulary question: Over-Tokenized (R26 REF, 2025) scales input vocabulary alone and claims log-linear gains "regardless of model size" (abstract, §7), which P15's single-`V` design cannot see.

## 2. First-Principles Mechanism (Zero Buzzword Soup)
Baseline failures the paper targets (§1, §2.1–2.2, §3):
- **Scaling laws that fix V:** prior laws allocate only parameters `N` and tokens `D`; with `V` fixed implicitly, `N` and `D` are not comparable across tokenizers. Raw LM loss (Eq. 2) is also invalid across `V` — larger vocabularies mechanically have higher per-token loss (more classes to predict) even when the model is better (§2.2, App. A.10/Fig. 13: raw loss correlates *positively* with downstream accuracy across `V`).
- **Too-small V:** poor tokenization fertility — the same text needs more tokens (`D = H·f(V)`, `f` decreasing in `V`, §2.2), so at fixed FLOPs the model sees fewer characters and wastes sequence positions/compute re-encoding the same text (§3 Analysis 1).
- **Too-large V:** `N_v = V·d` params (embedding + output head) divert compute from the transformer body, and rare-token rows are updated too seldom to learn: embeddings cluster ("representation degeneration"), quantified at `N_nv`=85M by mean pairwise embedding distance `D_avg` = 1.067 (4K) / 1.011 (16K) / 0.952 (64K) — larger `V` is more clustered, worst for low-frequency tokens (App. A.3/Fig. 9).
- **The fix:** treat `N = N_nv + N_v`, measure data in **characters** `H` (vocab-invariant), evaluate with unigram-normalized loss `L_u` (Eq. 4), and minimize `C ≈ 6(N_nv + Vd)·H·f(V)` (Eq. 5). `f(V)` falls with diminishing returns while `(N_nv+Vd)` rises linearly, so per-fixed-loss FLOPs and per-fixed-FLOPs loss are both U-shaped in `V` with an interior optimum that moves right as `C` grows (Fig. 3, §3; App. A.1/Fig. 8).

## 3. Exact Method, Math & Implementation Spec

### 3.1 Symbols (§§1–2, App. A.7.1–A.7.2)
| Symbol | Meaning (paper's definition) |
|---|---|
| `C` | training compute budget (FLOPs) |
| `N` | total model parameters in the paper's FLOPs accounting, `N = N_nv + N_v` (§2.2) |
| `N_nv` | non-vocabulary parameters (transformer body; what Table 4 lists) |
| `N_v` | vocabulary parameters, defined as `N_v = V·d` (§2.2; see tied/untied §3.9) |
| `V` | vocabulary size (distinct tokens); `d` | embedding dimension, **fixed given `N_nv`** by Table 5 (below), not tuned jointly |
| `H` | training data in **characters**; `D` | training tokens, `D = H·f(V)` |
| `f(V)` | tokenizer compression ratio `D/H` (tokens/char), Eq. 3 |
| `L_u` | unigram-normalized loss, Eq. 4 (the fit/eval metric throughout) |

`d(N_nv)` used for every prediction (Table 5, §A.7.2; repo `utils.py` L39–69 identical): ≤50M→512, 50M–200M→768, 200M–500M→1024, 500M–1B→1536, 1B–2B→2048, 2B–5B→3200, 5B–10B→4096, 10B–20B→5120, 20B–50B→6048, 50B–100B→8192, 100B–200B→12288, 200B–500B→16384, 500B–1000B→20480.

### 3.2 Vocabulary-insensitive loss (Eq. 4, §2.2; App. A.5, A.10)
```
L_u = -(1/T) Σ_i log[ p(w_i | w_1:i-1, V) / p(w_i | V) ]          (4)
```
`p(w_i|V)` is the token's corpus unigram frequency under that tokenizer. `L_u` can be negative (it is a per-token log-ratio vs a unigram model). Cross-check metric BPC (bits/character) tracks `L_u` with Pearson ρ = 0.9888, linear-fit RMSE e = 0.0683 over final checkpoints (App. A.5/Fig. 11); Fig. 13 (App. A.10) shows `L_u` correlates negatively (correctly) with downstream accuracy across `V` where raw loss correlates positively.

### 3.3 Tokens-per-character law `f(V)` (Eq. 3, §2.2; App. A.8–A.9)
```
f(V) = a·log²(V) + b·log(V) + c,   D = H·f(V)                    (3)
a = 0.0064,  b = -0.1581,  c = 1.2047        (printed, §2.2)
```
`log` is natural (App. A.1 derivative). Repo precise values (code `utils.py` L24, labelled code): `a=0.00639222, b=-0.15811069, c=1.20470122`. Fit: 25 BPE tokenizers, `V` = 1K…1024K (list App. A.8), trained on sampled SlimPajama, compression measured on its validation set, `scipy.optimize.curve_fit`. Fig. 12 (App. A.9): BPE RMSE 3.8e-4 / R²=0.99; Unigram 5.2e-4 / 0.98; word-based 3.6e-5 / 0.99 (the A.9 text also quotes RMSE 1.5e-6, R²=0.99 for "the quadratic" — subset unstated, minor inconsistency, §6). **Cap:** the quadratic turns up beyond `V > exp(-b/2a)` (paper: ≈218K, §A.9; **Derived** from printed rounded coefficients: 231K; from repo precise: 235K), so the paper/code use `min(V, 200K)` inside `f` (App. A.9; code `utils.py` L23). Saturation example (§A.9): on ~2.3B validation chars, 1K→2K vocab saves 140M tokens but 256K→257K saves only 0.7M.

**Derived** `f(V)` values this run (printed coefficients, capped): 4K→0.332 tok/char (3.01 char/tok), 8K→0.300 (3.34), 16K→0.273 (3.66), 32K→0.253 (3.96), 43K→0.246 (4.06), 96K→0.233 (4.29), 128K→0.231 (4.34). I.e. 16K→32K buys +8.1% chars/token, 32K→43K only +2.6% (Derived ratios).

### 3.4 Compute accounting (Eqs. 1, 5, 9)
```
(N_opt, D_opt) = argmin_{N,D} L(N,D)  s.t. FLOPs(N,D) = C       (1)
C ≈ 6·N·D ≈ 6·(N_nv + V·d)·H·f(V)                              (5)/(9)
```
6ND (Kaplan) with `N` counting **one** `V·d` matrix — see §3.9.

### 3.5 Approach 1 — IsoFLOPs power laws (§4.1, paper-printed)
Fit on compute-optimal points (lowest `L_u` per FLOPs budget, Fig. 4–5), exponents for `N_nv` and `H` tied at 0.5 (Chinchilla equal scaling, §4.1):
```
N_nv = 0.08 · C^0.50,    N_v = 0.20 · C^0.42,    H = 6.42 · C^0.50     (§4.1, p.6)
γ = 0.42/0.50 = 0.84 < 1                                                  (§4.1)
```
Repo precise coefficients (code `optimal_Nv_predict.py` L5–24, labelled code — use these, §4.3 verification):
```
N_nv = exp(-2.4846510161625193) · C^0.5          (= 0.083355·C^0.5, Derived)
N_v  = exp(-1.589031299255507)  · C^0.4163622634135234   (= 0.204123·…, Derived)
FLOPs_from_Nnv(N_nv) = (N_nv / exp(-2.4846510161625193))²
```
The unrounded `H`-law coefficient is **NOT STATED** anywhere in paper or predict-code (only printed 6.42) [UNRESOLVED, §8]. Fig. 5's numeric RMSE/R² are figure-only ("low RMSE and high R²", §4.1) [UNVERIFIED].

### 3.6 Approach 2 — FLOPs derivative (§4.2, App. A.1)
Fix a loss level `L_u(N_nv,V,H)=ℓ`, minimize `C` over `V` (Eq. 6), solve `∂C/∂V = 0` (Eqs. 7/9):
```
∂C/∂V = 6H·[ (N_nv+Vd)·(2a·logV + b)/V + (a·log²V + b·logV + c)·d ] = 0    (7)
```
(`H` cancels — the root depends only on `N_nv, d, a, b, c`.) Paper usage (§4.2): fit `N_v ∝ N_nv^γ` across derivative roots, then **anchor** to an empirically optimal small model (`N_v^0` at e.g. `N_nv^0`=33M):
```
N_v^opt = N_v^0 · (N_nv / N_nv^0)^γ,    γ = 0.83 (printed, §4.2; §1: γ≈0.83)  (App. 2 formula)
```
Repo precise (code `optimal_Nv_predict.py` L26–32; `approach2_derivative.py` L12–13, L181–186, labelled code): `γ = 0.8353974035228025`, anchor `N_v^0 = 3,145,728` at `N_nv^0 = 33,000,000` (the empirical best 33M vocab at 2.7e17 FLOPs in code; **Derived**: `V^0 = 3,145,728/512 = 6,144`). The paper text never gives the numeric anchor [UNRESOLVED in paper].

### 3.7 Approach 3 — Parametric loss fit (§4.3, App. A.2/A.7.4)
Chinchilla form extended with a vocabulary term, `D = H·f(V)`, constraint `α1 = β` (Muennighoff, §4.3):
```
L_u = -E + A1/N_nv^α1 + A2/N_v^α2 + B/D^β                                   (8)/(13)
printed fit: A1=1.831, A2=0.196, B=2.124, E=5.533, α1=β=0.447, α2=0.671      (§4.3)
repo precise: A1=1.8313851559554126, A2=0.19584238398665638,
  B=2.1241123120064955, E=5.5327846803337435,
  α1=β=0.44660634152009615, α2=0.6707374679896795   (code L52–53, labelled code)
```
Prediction at given `(N_nv, C)`: substitute `D := C/(6(N_nv+N_v))` (Eq. 10, App. A.2) and solve `∂L_u/∂V = 0` numerically (`scipy.optimize.fsolve`, §4.3/App. A.2). Correct derivative (Derived expansion of Eq. 10, matches repo `dl_dv`):
```
∂L_u/∂V = -α2·A2·d/(V·d)^(α2+1)  +  β·B·d·D^(-β)/(N_nv+V·d),   D = C/(6(N_nv+V·d))
```
**Unit lock (critical):** the printed coefficients reproduce Tables 1–3 only in the paper's raw-count form above (or the repo's exact internal normalization: fit code normalizes `N_nv/1e6, V/1000, d/1000, H/1e9` — `approach3_isoloss.py` L65–69 — and its predictor normalizes `N_nv/1e6, d/1000, F/1e15` — `optimal_Nv_predict.py` L58–62, labelled code). Rescaling `N, D` to billions inside Eq. 8 with printed coefficients moves the root to ~400K (Derived check, `check_p15e.py`) — copy one system exactly and unit-test against §4.3's roots in §4 below.

### 3.8 Fitting & training spec (App. A.7)
- **Models:** Llama architecture except `V` (§A.7.1), seq len 2048. Table 4 (N_nv / layers / heads / d / FFN / train chars): 33M/8/8/512/2048/4.3B; 85M/12/12/768/2048/11.1B; 151M/16/12/768/3072/19.6B; 302M/18/16/1024/4096/43.0B; 631M/20/24/1536/4800/101.6B; 1130M/22/32/2048/5632/201.3B; 2870M/24/32/3200/8192/509.3B chars.
- **Vocab grid:** only `V` varies within a family: 4096, 6144, 8192, 10240, 16384, 24576, 32768, 48128, 64512, 96256 (all ÷128 for tensor cores, §A.7.1). Fit range for laws: 4K–96K (§4.1, §A.4); chars/FLOPs budgets set from `V`=16384 (except 2870M: 32K) (§A.7.1).
- **Data:** uniform-domain SlimPajama sampling (§4.1); BPE tokenizers for all main experiments (§2.2).
- **Optimization:** AdamW, peak LR 4e-4 → 4e-5, bf16 mixed precision, global batch 512, 40GB A100s; <1130M on one 8-GPU node, larger via Megatron-LM multi-node; 2870M run ≈120 h on 64 GPUs for >500B chars (§A.7.3). Fitting: Huber δ=0.001, LBFGS, multi-start grids (§A.7.4); Approach-1 points augmented by log-scale interpolation of `(N_nv, N_v, H)` triplets (§A.7.4; repo `utils.py` uses cubic `griddata` + quadratic `interp1d`, labelled code).

### 3.9 Tied vs untied — what the paper does and doesn't say
- **Paper text:** never states `tie_word_embeddings` (full-text checked; the sole "tied" hit is the NeurIPS checklist). Accounting choice is explicit (§2.2 + fn 1, p.4): `N_v = V·d` **rather than** `2Vd`, "for clarity and analytical simplicity… the main computational burden, as measured in FLOPs, is associated with the output layer, but not the word embedding layer." App. A.6 describes vocab params as "word embeddings and language model heads" (both roles, one matrix counted).
- **Linked code (labelled code):** `experiments/light_train/lit_gpt/model.py` L28 vs L31 defines a separate `lm_head = nn.Linear(n_embd, padded_vocab_size, bias=False)` and `wte = nn.Embedding(...)` with no tying in the fetched file; `utils.py` L6–9 defines each family's `N_nv = N_named − 2·16384·d` (e.g. "50M" family: 50M − 2·16384·512 = 33.2M ≈ paper's 33M row). So the physical experiments are **untied (2Vd stored params)** while the FLOPs law counts one `Vd` (the per-token output matmul; embedding lookup is a gather, ~0 FLOPs).
- **Derived consequences for us:** the law's `N_v=Vd` is a FLOPs unit. Physical vocab share = `N_v/(N_nv+N_v)` if we **tie**, `2N_v/(N_nv+2N_v)` if **untie**; optimizer/VRAM follow the physical count (§5). Per-token head FLOPs (`2Vd` forward) are identical tied or untied. P15 provides **no** tied-model evidence — transferring its optimum to a tied Stage-1 model is our extrapolation, not its result.

```
C ─► Approach1: (N_nv, N_v, H) = (0.083·C^.5, 0.204·C^.4164, 6.42·C^.5)   [repo precise / paper printed]
  └► Approach3: solve ∂L_u/∂V=0 at (N_nv, C)  ─►  V^opt = N_v^opt / d(N_nv)
D = H·f(V)  (tokens seen) ;  C = 6·(N_nv+Vd)·D  (check every config against this)
```

## 4. Verified Empirical Evidence & Ablations
All **Self-Reported**. "(Derived)" = recomputed this run from cited printed/repo coefficients (`check_p15*.py`).

### 4.1 Scale and headline predictions
Fit runs: `N_nv` 33M–1.13B × `V` 4K–96K (§4.1); verification `N_nv`=2.87B (§5); abstract range 33M–3B on up to 500B chars. Table 1 (compute-optimal training, §5) — paper values:

| N_nv | d | FLOPs | V^opt App1 | App2 | App3 |
|---|---|---|---|---|---|
| 3B | 3200 | 1.3e21 | 39K | 43K | 37K |
| 7B | 4096 | 7.1e21 | 62K | 67K | 60K |
| 13B | 5120 | 2.4e22 | 83K | 91K | 81K |
| 30B | 6048 | 1.3e23 | 142K | 154K | 142K |
| 70B | 8192 | 7.1e23 | 212K | 231K | 218K |
| 130B | 12888* | 2.4e24 | 237K | 258K | 248K |
| 300B | 16384 | 1.3e25 | 356K | 389K | 383K |

\*Table 1 prints d=12888 for 130B; Table 5's bucket gives 12288. **Derived:** repo-precise App1/App2/App3 reproduce this table (and its FLOPs column) within ~1% at every row **except** 130B, which matches (236K/258K/247K) only with d=12288 — printed 12888 is almost certainly a typo (§6).

### 4.2 Verification recomputations (Derived, this run) — read before copying coefficients
- **Approach 1, printed rounded** (0.08/0.20/0.42) at Table-1 `C`: overpredicts `V^opt` by **14–21%** (e.g. 3B: 46K vs 39K; 70B: 254K vs 212K). Cause: exponent rounding is lethal at `C~1e21` (repo precise α=0.41636, §3.5). **Do not implement the printed rounded App1 law.**
- **Approach 1/2, repo precise:** match Table 1 within 0.0–1.1% (130B/d12288 caveat above).
- **Approach 3, printed rounded (raw units):** roots reproduce the paper's empirical choices — Table 2 (`N_nv`2.87B, C=1.2e21, d=3200): **35,257** vs paper 35K; Table 3 under (2.8e20): **23,790** vs 24K; over (2.3e21): **42,060** vs 43K; Table 1 3B/70B: 36,548 vs 37K, ~218K vs 218K. Repo-precise mixed-unit roots are within ~0.5% of these (35,388 / 23,885 / 42,211).
- **Approach 2, derivative-only (Eq. 7 verbatim):** roots at Table-4 scales are **1.8–2.2× the App3 roots** (Derived: 33M→10,259; 302M→32,512; 2870M→65,300), but their fitted slope is γ=0.824 (Derived), matching paper 0.83 / repo 0.8354. The paper's Table-1 App2 column is the **anchored** scaling (§3.6), not raw Eq. 7 roots — implement the anchor, or you will overshoot `V` ~2×.
- **Flatness warning (Derived):** in raw printed units Eq. 8's `V`-dependent terms at 2.87B scale are ~1e-4 against `E`=5.533, so predicted `L_u` varies by only ~1e-6 across `V` — the root is a balance of two tiny terms and the formula does **not** predict the magnitude of the downstream gains below. (Repo's fit-time normalization makes terms O(0.1–1) — code §3.7; the paper text omits this normalization.) Trust the root location (verified above), not raw-Eq. 8 loss differences.

### 4.3 Empirical verification at 2.87B (Tables 2–3, §5; lighteval zero-shot, length-normalized likelihood; **Self-Reported**)
| Regime (FLOPs) | V | N_v | D (tok) | H (chars) | ARC-C | ARC-E | Hella. | OBQA | WG | PIQA | BoolQ | **Avg** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Compute-opt 1.2e21 (T2) | 32K | 0.10B | 67.3B | 266.6B | 28.5±1.3 | 49.2±1.0 | 47.5±0.5 | 31.6±2.1 | 50.4±1.4 | 71.4±1.1 | 56.4±0.9 | 47.9 |
| | **35K (opt)** | 0.11B | 67.1B | 268.2B | 29.1±1.3 | 50.6±1.0 | 48.1±0.5 | 31.6±2.1 | 51.9±1.4 | 71.4±1.1 | 57.1±0.9 | **48.5** |
| Undertrain 2.8e20 (T3) | 32K | 0.10B | 15.7B | 62.2B | 23.6±1.2 | 40.8±1.0 | 34.4±0.5 | 29.0±2.0 | 49.7±1.4 | 64.9±1.1 | 59.8±0.9 | 43.2 |
| | **24K (opt)** | 0.08B | 15.8B | 60.8B | 24.2±1.3 | 42.2±1.0 | 36.0±0.5 | 28.6±2.0 | 50.0±1.4 | 64.9±1.1 | 61.5±0.9 | **43.9** |
| Overtrain 2.3e21 (T3) | 32K | 0.10B | 128.5B | 509.1B | 29.1±1.3 | 53.5±1.0 | 53.0±0.5 | 33.0±2.1 | 52.0±1.4 | 72.0±1.1 | 59.5±0.9 | 50.3 |
| | **43K (opt)** | 0.14B | 127.0B | 517.5B | 32.0±1.4 | 54.7±1.0 | 54.1±0.5 | 33.0±2.1 | 52.8±1.4 | 72.6±1.0 | 61.9±0.9 | **51.6** |

(Derived check: `6·(2.87B+N_v)·D` reproduces 1.20e21 / 2.80e20 / 2.29e21 from the rounded table inputs.) Gains: +0.6 (opt), +0.7 (under), +1.3 (over) average points; ARC-C +2.9 in the overtrain cell that the abstract headlines. Per-task SDs (±0.5–2.1, paper-reported) overlap for most single tasks — the evidence is the consistency across all three regimes × 7 tasks, from single pretraining runs each (no seeds, §6).

### 4.4 Supporting ablations (all Self-Reported)
- **Data-amount shift (Fig. 7, §5):** at fixed `N_nv`=302M, best `V` among {8,10,16,24,32,48K} moves **16K→10K** when data is the bottleneck and **16K→24K** with excessive data (text §5; heatmap is figure-only). IsoFLOPs is preserved by training larger-`V` models on fewer tokens (Fig. 7 right).
- **Wide-range check (App. A.4/Fig. 10):** at `N_nv`=33M, extending `V` to 0.5K–512K still degrades loss monotonically past the optimum (figure-only, no table).
- **Why-optimum-stays-bounded (App. A.1/Fig. 8):** at fixed `N_nv`/loss, FLOPs minimize at the Eq. 7 root, where training characters per FLOPs budget is maximal (example `N_nv`=302M, `H`=43B).
- **Metric audits:** `L_u`–BPC ρ=0.9888 (App. A.5); raw-loss vs `L_u` sanity (App. A.10/Fig. 13). Main ablations: `V` is the *only* varied axis within each family (§4.1) — clean attribution, `d`/body/LR/data fixed.

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** Yes — the only vocab law in the corpus fitted *at* student scale: fit 33M–1.13B, verified 2.87B (Tables 2–3), ≤500B chars (Abstract, §4.1, §5). **But** all fits are compute-optimal-ish single-pass English BPE on SlimPajama (§4.1). A Stage-1 run that overtrains (typical: 10–30B tokens at 125M = 80–240 tok/param), repeats data, mixes code/multilingual text, or uses a looped/hybrid body is **outside** the fitted regime — numbers below for those cases are Derived extrapolations, labelled as such.
- **Axis 1 — Capability (Derived, repo-precise laws, compute-optimal `C` from App1):**

  | N_nv (d=768) | App1 V^opt | App2 V^opt | App3 V^opt | implied D |
  |---|---|---|---|---|
  | 100M | 9,658 | 10,342 | 8,092 | ~2.2B tok (~21 tok/param) |
  | 125M | 11,630 | 12,461 | 9,810 | ~2.8B tok (~21 tok/param) |
  | 150M | 13,537 | 14,511 | 11,483 | ~3.4B tok (~21 tok/param) |

  If "100–150M" means **total physical** params, self-consistent App1 (Derived) gives: untied 100M→V=8,585 (N_nv=86.8M), tied 100M→9,093; untied 150M→12,123, tied 150M→12,795 (App3 sits ~15% below App1, App2 ~6% above, same pattern). **Overtrained shift (Derived, App3, N_nv=125M):** D=10B tok→V^opt≈13.9K, 20B→17.0K, 30B→19.0K. Paper's own advice cuts the other way (§5, p.9): "recommend using the optimal vocabulary size corresponding to a given N_nv, assuming optimal allocation of training data, **even in scenarios where overtraining may occur**," because larger `V` raises inference compute — i.e. don't chase the App3 overtrain optimum (43K) by default.
- **Axis 2 — Params (Derived shares; paper-count `N_v/(N_nv+N_v)` vs untied-physical `2N_v/(N_nv+2N_v)`):** at compute-optimum, vocab share is only **5.6–6.9%** (paper-count) / **10.5–12.9%** (untied) across 100–150M (App1/App3 rows above). Contrast copying V=32K at `N_nv`=125M, d=768: `N_v`=25.2M → **16.8%** paper-count / **28.7%** untied-physical, and total physical size inflates to 175M untied vs 140M at App3-optimum. At the paper's own 151M row (Table 4): V=16K→14.3% untied share, V=32K→25.0% (Derived).
- **Axis 3 — KV-cache, RAM & peak VRAM:** `V` does **not** change KV bytes/token (layers × KV-heads × head-dim × context-in-tokens; paper states no KV/VRAM numbers — NOT STATED). Indirect effect only: for a fixed *character* span, tokens needed scale as `f(V)` — 16K→32K needs ~7.5% fewer positions (Derived, §3.3), 32K→43K ~2.5% fewer; for a fixed *token* context (e.g. 2048), KV is unchanged. Weight/optimizer memory (Derived examples, `N_nv`=125M, d=768): V=16,384 → tied 275MB / untied 300MB bf16 weights; V=32,768 → 300MB / 351MB. Training-state composite at a labelled 14 B/param assumption (bf16 2 + fp32 master 4 + AdamW fp32 moments 8; **not** paper-stated): V=16K tied 1.79 GiB / untied 1.96 GiB vs V=32K untied 2.29 GiB — all fit a 4GB card before activations/logits. The binding `V`-dependent memory is **logits**: materialized bf16 logits = microbatch_tokens × V × 2B (Derived: 500K tokens → 11.4 GiB at V=12,288, 15.3 GiB at 16K, 30.5 GiB at 32K, before fp32 softmax) — on 4GB VRAM, fused/chunked cross-entropy is mandatory at any of these vocabs (the linked repo ships `experiments/light_train/lit_gpt/fused_cross_entropy.py`, per repo tree listing, labelled code).
- **Axis 4 — Verbosity & wall-clock:** paper measures **no** generation lengths, decode tok/s, or latency (classification-style zero-shot only, Tables 2–3) — NOT STATED. Derived expectations only: tokens-to-encode fixed text falls as `f(V)` (§3.3 ratios), so a larger-`V` model *should* emit fewer tokens per character of answer, but each token costs a `V·d` head matmul (vocab share of per-token FLOPs ≈ paper-count share above: ~6% at optimum vs ~17% at 32K/125M). Net tok/s on consumer hardware is unmeasured by P15 and must be benchmarked by us; training throughput is likewise unreported (only FLOPs accounting + A100-40GB hardware, §A.7.3).

**Expected behavior:** Stage 1 (100–150M): `V` in the high-8K to mid-teens-K (Derived, §8) should match or beat a copied 32K at equal FLOPs if we train near compute-optimality on English-like text; the advantage shrinks/ shifts up under heavy overtraining and disappears as a *prediction* for multilingual/code mixes (App. B.4). Stage 2 (0.6–4B): at 3B the paper's verified range is 24K (under) / 35K (opt) / 43K (over) — far below production 128K+ tokenizers (§7); treat production vocabs as ecosystem/overtraining choices, not P15 optima.

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **Over-tokenization (P15's own evidence):** loss rises monotonically past `V^opt` out to 512K at 33M (App. A.4/Fig. 10); mechanisms are rare-row undertraining/embedding clustering (App. A.3, `D_avg` 1.067→0.952 from 4K→64K at 85M) and `N_v` params + head FLOPs starving the body (§3). `f(V)` itself breaks beyond ~200K (cap, §3.3) while saturation makes further `V` pure cost (256K→257K saves 0.7M tokens per 2.3B chars, §A.9).
- **Paper-stated limits (App. B):** App1 — granularity/range of runs + fitting compute (B.1); App2 — accuracy hostage to the FLOPs equation and `f(V)`, cannot independently allocate `N_nv`/`H` (B.1); App3 — same granularity/range limits (B.1). Verified only ≤3B and only dense transformers; larger/other architectures explicitly future work (B.2). Loss-form interactions beyond the separable Eq. 8 are unexplored (B.3); multilingual/multimodal explicitly future work (B.4) — despite App. A.12 noting larger vocabs help multilingual/low-resource settings, which pushes *against* the English-BPE optimum.
- **Precision/unit traps (Derived this run, §4.2):** (i) printed rounded App1 exponents misplace `V^opt` by 14–21%; use repo-precise coefficients or refit. (ii) Eq. 8 coefficients are unit-locked (paper raw-count vs repo normalized forms, §3.7) — billions-rescaling silently gives ~400K. (iii) Eq. 7 roots alone overshoot the paper's App2 predictions ~2×; the anchor is load-bearing and its numeric value (3,145,728 at 33M → V^0=6,144, Derived) exists only in code. (iv) Table 1's 130B `d`=12888 is inconsistent with Table 5/code (12288) — matches tables only with 12288.
- **Statistical thinness:** single pretraining run per cell, no seeds; checklist Q7 states pretraining error bars were omitted for cost. Table 2/3 gains (+0.6/+0.7/+1.3 avg) are within per-task SDs individually; the abstract's ARC-C +2.9 (29.1±1.3→32.0±1.4) is one cell of 21. Interpolation-augmented fit points (§A.7.4) are not independent runs — App1/App3 smoothness is partly manufactured by log-interpolation.
- **Scope traps:** English SlimPajama + BPE only (§2.2, §4.1, §6) — `f(V)` coefficients are corpus/tokenizer-specific (fit yours, §8); fit-range `V` was 4K–96K (§A.4), so Table 1's 212K–389K recommendations are law-extrapolations, verified empirically only via the smaller 24K/35K/43K choices at 2.87B. Fig. 5 fit quality and Fig. 7 heatmap values are figure-only [UNVERIFIED beyond text]. Following the App3 overtrain optimum blindly contradicts the paper's own inference-cost advice (§5, §5 above).
- **Benchmaxxing risks:** quoting 70B/300B Table-1 vocabs as "verified"; quoting +1.3 avg as a general capability gain (7 length-normalized classification tasks, English); comparing raw LM loss across vocabs in our own ablations (use `L_u`/BPC, §3.2); claiming P15 supports tied embeddings (§3.9: no tied evidence).

## 7. Interactions & Conflicts With Other Pillars
- **R26 Over-Tokenized Transformer (REF_ONLY, arXiv:2501.16975v2; abstract fetched this run, not deep-read here):** decouples input vs output vocabularies, scales *input* vocab with multi-gram tokens, and claims (abstract) a log-linear input-vocab/loss relationship "regardless of model size" reaching "performance comparable to double-sized baselines with no additional cost." Direct conflict: P15 couples in/out at one `V` and prices the output head in FLOPs (`N_v=Vd`), which *creates* the interior optimum; R26 makes the cheap side (input lookup: params/VRAM/optimizer, ~0 matmul FLOPs) large and the expensive side (output head) small. P15's bounded optimum may therefore be an artifact of coupling. Unresolved at tiny scale: what R26's "no additional cost" includes (input-embedding params/optimizer/VRAM at 8–32× vocab are Derived-large at 100M scale — §5 Axis 2/3 arithmetic applies with `V_in` in place of `V`). This is Stage-1 Ablation #2 in §8, not a citation.
- **Production tiny vocabs (this corpus's manifest/dossiers, §8 reconciliation required):** SmolLM2 REF (R23) 49,152 at ≤1.7B; SmolLM3 KEEP (B04) tied 128,256 at 3B; Qwen3 REF (R30) tied 151,936 at 4B; MiniCPM5-1B REF (R31) untied 130,560. All sit far above P15 compute-optimal predictions (3B→37–43K, Table 1) because they are massively overtrained, multilingual/code, and ecosystem-bound — regimes P15 explicitly does not fit (App. B.2/B.4). P15's counter-argument is its §5 inference-cost recommendation; the honest synthesis is an overtraining-regime ablation (§8), not picking a side by citation.
- **Pillar 1 (tied embeddings):** P15's models are untied in code (§3.9). If Stage 1 ties (saving `Vd` params/optimizer), the FLOPs law's `Vd` head term is unchanged (Derived, §3.9) but total-param targets shift by `Vd` — §5's tied/untied self-consistent table prices both.
- **Pillar 3 internal:** within-corpus, P15 is the sizing law that FineWeb-Edu/DCLM-style data choices (B05/P14 KEEPs) must be tokenized under: `f(V)` must be refit on our corpus (App. A.8 method), and code/multilingual fractions push `V^opt` up qualitatively (App. A.12) by an amount P15 does not quantify.
- **Pillars 2/7 (inference):** KV/token is `V`-invariant (§5); the real Stage-1 constraints from `V` are logits memory (fused CE mandatory on 4GB) and head-matmul share. No synergy/conflict with KV-compression work — `V` and KV-cache bytes multiply only through tokens-per-character (`f(V)`, §5).

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict:** **Stage-1 prime ablation (vocab sizing), theory-complete — not a default vocab.** Adopt the *method* (isoFLOPs `(N_nv, N_v, H)` allocation + `L_u`/BPC evaluation + `f(V)` refit on our corpus); do not adopt any single `V` from the paper, and do not copy production 128K+ vocabs into a 100M from-scratch run on P15's authority.
- **Stage-1 vocab recommendation — Derived extrapolation ONLY (caveats in §5/§6; repo-precise laws, d=768):** at compute-optimal training, `V^opt` ≈ **8.1–10.3K at N_nv=100M, 9.8–12.5K at 125M, 11.5–14.5K at 150M** (App3 low → App2 high; App1: 9.7K/11.6K/13.5K). Rounded to the paper's ÷128 grid (§A.7.1) for a ~125M-`N_nv` run: **grid {8,192; 12,288; 16,384; 24,576; 32,768}**, with **12,288 as the compute-optimal centre**. If the run is overtrained to 10–20B tokens at 125M, Derived App3 shifts the centre to ~14–17K → **16,384** is the justified overtrain+inference compromise (and the paper's own §5 advice argues against going higher for inference reasons). Every number in this bullet is a Derived extrapolation from English-BPE SlimPajama fits — none is a P15 recommendation for our corpus/architecture.
- **Ablation shape it licenses (isoFLOPs, not iso-token):** fix body `N_nv` and `d` (paper's clean design, §2.2/§4.1); vary `V` over the grid above; for each `V` set tokens from `C = 6·(N_nv+Vd)·D` at 2–3 budgets (compute-opt ≈20 tok/param paper-count, plus our planned overtrain budget) and data chars via our refit `f(V)`. Run a second arm at fixed *physical* total (tied: `N_nv+Vd`; untied: `N_nv+2Vd` — state which; P15 code is untied, §3.9) to price embedding share. Ablation #2 (from §7): one decoupled in/out arm (large `V_in`, small `V_out`) à la R26, budgeted by physical params, to test P15's coupling assumption at 100M scale.
- **Measure what P15 didn't:** `L_u` **and** BPC on held-out data (§3.2), downstream length-normalized accuracy, tokens/char on our mix, rare-token embedding-norm/clustering spot-check (App. A.3 method), plus Axis-3/4 on the 4GB target: peak VRAM with fused CE, decode tok/s, output tokens/task. Use ≥2 seeds for the centre-vs-16K/32K comparisons — P15's single-run deltas (+0.6–1.3) are the size of seed noise it never measured (§6).
- **Implementation notes:** implement from repo-precise coefficients (§3.5–3.7) **or** refit on our runs; unit-test the solver against the paper's roots before training (Derived harness: N_nv=2.87B, d=3200 → 35K @1.2e21, 24K @2.8e20, 43K @2.3e21; §4.2). Keep `V` ÷128 (§A.7.1), cap `f` at `min(V,200K)` (§A.9), and never compare raw LM loss across `V`.
- **What not to do:** don't use printed rounded App1 (0.08/0.20/0.42 — 14–21% off, §4.2); don't use Eq. 7 roots without the empirical anchor (~2× overshoot, §4.2); don't rescale Eq. 8 units ad hoc (§3.7); don't quote Table 1's 70B–300B vocabs (212K–389K) or the 43K ARC-C cell as verified general gains; don't claim P15 evidence for tied embeddings, multilingual/code mixes, looped/hybrid bodies, or consumer-GPU tok/s — all NOT STATED in P15.
- **Open-source links (from paper/code fetched):** paper code https://github.com/sail-sg/scaling-with-vocab (fit scripts + `optimal_Nv_predict.py` with precise coefficients; README fetched); demo https://hf.co/spaces/sail/scaling-with-vocab-demo (Abstract, p.1).
- **Unresolved items:** (1) Paper-vs-repo gaps: numeric App2 anchor, App1 `H`-law unrounded coefficient, and Eq. 8 normalization are code-only (§§3.5–3.7); Fig. 5 RMSE/R² and Fig. 7/10 values are figure-only [UNVERIFIED]; Table 1 130B `d` typo (12888 vs 12288, §4.1). (2) Tied-vs-untied NOT STATED in paper text (code untied, §3.9) — tied transfer is our extrapolation. (3) No run at exactly 100–150M, no overtrained/repeated-data/multilingual/code/hybrid verification — §5/§8 numbers are Derived extrapolations from the 85M/151M fit rows and 2.87B verification. (4) No wall-clock, VRAM, KV, decode-tok/s, or output-length measurements anywhere in P15. (5) R26 decoupled-vocab challenge (§7) unresolved at tiny scale; P15's single-`V` optimum may not survive decoupling. (6) `f(V)` must be refit for our tokenizer/corpus — SlimPajama-BPE coefficients (§3.3) are not transferable constants.
