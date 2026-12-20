# P20 — NorMuon: Making Muon more efficient and scalable
- **Source Type:** Primary Paper (arXiv:2510.05491v1, 7 Oct 2025 [cs.LG], PDF p.1; official repo README snapshot fetched 2026-12-13 states “Accepted as a Spotlight at ICML 2026” — repo claim, not in the arXiv PDF read here)
- **Authors / Lab / Origin:** Zichong Li* (Georgia Tech) | Liming Liu*† (Georgia Tech) | Chen Liang (Microsoft) | Weizhu Chen (Microsoft) | Tuo Zhao (Georgia Tech) | China/US (Georgia Tech + Microsoft) | Oct 2025 (*equal contribution, †correspondence, PDF p.1)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2510.05491 | `research/pdfs/P20_2510.05491_normuon.pdf` (552,179 B, 19 pp.) | HTML `research/pdfs/P20_2510.05491_normuon.html` (191,268 B) | extracted text `research/pdfs/P20_extracted.txt` (pypdf, read end-to-end incl. Appendices A–C) | official repo snapshot `research/pdfs/P20_normuon_repo.py` (13,062 B) + `research/pdfs/P20_normuon_README.md` (2,872 B), https://github.com/zichongli5/NorMuon, fetched 2026-12-13
- **Pillar(s):** Pillar 4 (Primary — Optimizers, Training Algorithms & Speedrun Breakthroughs)
- **Project Stage Relevance:** Stage 1 (100M–150M from-scratch: directly tested at 124M in the modded-nanoGPT setting, §4.2/App. C) and Stage 2 (0.6B–4B: bracketed by tested 1.1B and 5.4B runs, §4.1) — both
- **Recency & Supersession Check:** Current Dec 2026 as the adaptive-Muon upgrade in the Muon lineage (Jordan 2024 → Moonlight P18 Feb 2025 → NorMuon Oct 2025). It does **not** in the primary text supersede or even mention Polar Express (P19, matrix-sign subroutine) or Moonlight's `0.2√max(m,n)` scaling by name (verified: 0 occurrences of “Polar”/“Moonlight” in PDF/HTML) — stacking with either is untested in P20 (§7).
- **Verification Status:** Full Text + Ablations Verified (PDF pp.1–19 incl. §4.1.3, §4.1.4/Table 2, §4.2, App. A–C; HTML cross-checked for Algorithm 1). All paper numbers below are **Self-Reported** (authors' runs; no independent replication in primary). Recomputed quantities are tagged **Derived**; unstated items are tagged NOT STATED. Repo-only facts are labelled “repo snapshot”.

> **Specific questions answered up front**
> 1. **Exact mechanism?** Second moment is taken **after** NS5, on the orthogonalized update, **row-wise (per neuron)**: `v_t = β₂v_{t−1} + (1−β₂)·mean_cols(O_t⊙O_t) ∈ R^m`, then `Ô_t = O_t ⊘ (√V_t + ε)` with `V_t = ExpandRows(v_t)` (Algorithm 1 lines 7–9, §3.1). ε's **numeric value is NOT STATED anywhere in the paper** (PDF+HTML searched); the official repo hard-codes `1e-10` (§3.3).
> 2. **Table 2 memory (5.4B) verified?** Yes, exactly as scouted: AdamW 40.56 GB, Muon 21.14 GB, Muon+Adam 40.56 GB, **NorMuon 21.19 GB**; training step times 28.73 / 29.56 (+2.8%) / 29.58 (+3.0%) / **29.57 s (+2.9%)** (§4.1.4, Table 2, PDF p.12). The +2.9% **is verified** (Derived recomputation: (29.57−28.73)/28.73 = 2.92%).
> 3. **modded-nanoGPT evidence?** Muon needs **+6% iterations (124M)** and **+15% iterations (350M)** vs NorMuon to reach the same validation loss (“Muon-rescale”, §4.2, Fig. 5). No exact final losses are tabulated (figure-only).

---

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** Muon orthogonalizes the momentum matrix (good singular-value conditioning) but leaves large **per-neuron (row-)norm variance** in the resulting update, so some neurons dominate (Fig. 1b, §1). NorMuon keeps Muon intact and adds one Adam-mini-style statistic **after** orthogonalization: an EMA second moment of the *squared orthogonalized update*, averaged over columns per row (`v_t ∈ R^m` — one scalar per neuron, §3.1). Dividing each row by `√v_t` equalizes neuron contributions at ~1/n extra state vs Muon (§3.3), an effect the paper argues is complementary to — not competing with — orthogonalization (Abstract; §5).
- **Why an ML Researcher Cares:** It is the cheapest possible adaptivity graft onto Muon (one `R^m` buffer vs Adam's full `R^{m×n}` second moment) with evidence at exactly our scales: **Self-Reported** 21.74% (1.1B) / 13.91% (5.4B) fewer steps than Adam to Adam's final loss (Table 1), and 6%/15% fewer iterations than Muon itself at 124M/350M (§4.2). Cost is quantified, not hand-waved: +0.05 GB state vs Muon and +2.9% step time at 5.4B (Table 2, verified above).
- **Supersedes / Competes With:** Supersedes vanilla Muon as the default hidden-matrix optimizer for new runs (same NS5 core, strictly more state-efficient than coordinate-wise “Muon+Adam”, §4.1.3). Competes/composes at a different layer than Polar Express (P19, the orthogonalizer itself) and Moonlight (P18, update-scale/WD recipe) — neither stacking is tested in P20 (§7).

## 2. First-Principles Mechanism (Zero Buzzword Soup)
- **Muon recap (§2.2, Eqs. 1–5):** momentum `M_t`, NS5 orthogonalization `O_t = NS5(M_t) ≈ polar(M_t) = UVᵀ`, step `W_t = W_{t−1} − η_tO_t`. Orthogonalization flattens the singular-value spectrum (Fig. 1a: raw momentum and AdamW updates have high condition numbers; Muon/NorMuon are balanced) — no direction dominates *spectrally*.
- **The residual pathology (Fig. 1b, §1/§3.1):** spectral balance ≠ per-neuron balance. After NS5, the L2 norm of individual **rows** (neurons) of `O_t` still varies widely (sorted row norms span ~0.5–2.5 in Fig. 1b's 1.1B layer-8 MLP up-projection probe), whereas AdamW's update has much more uniform row norms. Neurons with large row norms monopolize the step; others are under-trained relative to their capacity.
- **Why row-wise, why after NS (the design logic):** (i) Adam-mini (Zhang et al. 2025, §2.1) showed one learning rate per *neuron/block* captures most of AdamW's benefit at half the memory — NorMuon borrows the per-row reduction but applies it to the **orthogonalized** update's magnitude, not the raw gradient. (ii) Positioning matters empirically: normalization **before** orthogonalization (“NorMuon (Front)”) still beats Muon but underperforms post-NS NorMuon, and coordinate-wise Adam-after-NS (“Muon+Adam”) also underperforms neuron-wise (§4.1.3, Fig. 3). The statistic must describe the update actually applied, row by row.
- **The exact-orthogonalization caveat (§3.1, p.7 — load-bearing):** “in the idealized case where `O_t` is strictly orthogonalized (i.e., not approximated by NS5), the per-neuron norm would be strictly 1 for full-rank matrix with `m≤n`. On these matrices, the neuron-wise normalization would not be beneficial.” NS5 is only an approximation (its output singular values land in ~[0.5,1.5], repo docstring), so row-norm variance survives in practice; §4.1.3 validates that normalizing even `m≤n` matrices helps (universal > `m>n`-only). **Derived implication:** a *better* orthogonalizer (e.g. Polar Express, P19) shrinks the very variance NorMuon exploits — stacking may be sub-additive. Untested in P20 (§7).

## 3. Exact Method, Math & Implementation Spec
### 3.1 NorMuon update (Algorithm 1, §3.1, pp.6–7 — verbatim structure)
Symbols: weight `W ∈ R^{m×n}` (m = rows = output neurons), loss `L`, LR `η`, momentums `β₁,β₂`, perturbation `ε`, decoupled WD `λ` (Algorithm 1 line 1). States: first moment `M₀ ∈ R^{m×n} ← 0`, second moment `v₀ ∈ R^m ← 0` (line 2).

```
G_t  ← ∇_W L(W_t)                                            (line 4)
M_t  ← β₁·M_{t−1} + (1−β₁)·G_t                               (line 5)   # EMA form
O_t  ← NS5(M_t)                                              (line 6)   # post-orthogonalization
v_t  ← β₂·v_{t−1} + (1−β₂)·mean_cols(O_t ⊙ O_t)              (line 7)   # ∈ R^m, per-row mean square
V_t  ← ExpandRows(v_t)                                       (line 8)   # broadcast R^m → R^{m×n}
Ô_t  ← O_t ⊘ (√V_t + ε)                                      (line 9)   # row-wise division
η̂    = 0.2·η·√(mn) / ‖Ô_t‖_F                                 (line 10)  # RMS renormalization
W_{t+1} ← W_t − ηλ·W_t − η̂·Ô_t                              (line 11)  # WD uses η, step uses η̂
```

Key properties to implement exactly:
- **Statistic placement:** `mean_cols` is over the **n columns of `O_t`** (the NS5 output), one scalar per row i: `v_t[i] = β₂v_{t−1}[i] + (1−β₂)·(1/n)Σ_j O_t[i,j]²` (**Derived** expansion of line 7). It is *not* the gradient's second moment (that is “Muon+Adam”, §4.1.3) and *not* pre-NS (“Front”, §4.1.3).
- **ε placement:** inside the denominator as `√V_t + ε`, added **after** the square root, broadcast per row (line 9). **Numeric ε: NOT STATED in the paper** (see §3.3 for the repo value).
- **No bias correction:** neither `M_t` nor `v_t` gets a `1−β^t` correction in Algorithm 1 (contrast repo AuxAdam, §3.3). (**Derived** note: the line-10 Frobenius renormalization cancels the *global* early-step scale error of the uncorrected `v_t`, but not per-row estimation noise when `v₀=0`.) 
- **LR renormalization (line 10):** §3.1 (p.7) motivates it as following Jordan et al. (2024b) “to keep a similar RMS norm to match Adam's RMS norm” because row normalization inflates the update norm. Algebra (**Derived**): applied update RMS `= η̂·‖Ô_t‖_F/√(mn) = 0.2η` exactly, independent of `O_t` — i.e. every matrix's post-norm update is RMS-matched to `0.2η` (the same 0.2 target family as Moonlight P18, §3.3/§4.2 therein; P20 cites Jordan 2024b for it, p.7).
- **Weight decay (line 11):** decoupled term is `−ηλW_t` (plain `η`, **not** `η̂`), applied inside the same step as `−η̂Ô_t`. Do not fold WD into `Ô_t` or scale it by the row statistics.
- **β₁ convention inconsistency in-paper:** §2.2 Muon Eq. 1 uses the un-normalized recurrence `M_t = µM_{t−1} + ∇L(W_{t−1})`, while Algorithm 1 line 5 uses the EMA form `β₁M_{t−1} + (1−β₁)G_t`. Since NS5 input is Frobenius-normalized (`X₀=M_t/‖M_t‖_F`, Eq. 5), the `(1−β₁)` global factor is immaterial to `O_t` (**Derived**); the β₁ *value* is what transfers. The repo additionally applies **Nesterov** lookahead (§3.3) — P20's Algorithm 1 has none. Flagged in §6.

### 3.2 NS5 subroutine as specified in P20 (§2.2, Eqs. 4–5)
`O_t=X_N`, `X₀=M_t/‖M_t‖_F`, `X_k = aX_{k−1} + b(X_{k−1}Xᵀ_{k−1})X_{k−1} + c(X_{k−1}Xᵀ_{k−1})²X_{k−1}`, N=5 typically. **The paper never prints (a,b,c)** (verified: no `3.4445`/`4.7750`/`2.0315` in PDF or HTML; §2.2 says only “carefully chosen”). The repo snapshot supplies them (§3.3). Application scope (§2.2, p.6): “only to 2D weight matrices in hidden layers, while scalar parameters, bias vectors, embeddings, and unembedding layers continue to use standard optimizers such as Adam.” For the 1.1B/5.4B runs orthogonalization is applied to the **concatenated QKV** matrix, not per-Q/K/V (§4.1.1).

### 3.3 Official repo implementation — divergences from Algorithm 1 (repo snapshot, fetched 2026-12-13)
`research/pdfs/P20_normuon_repo.py` (`normuon_update`, lines 35–57; classes lines 61–273) is **not** a line-for-line Algorithm 1. Material differences, each of which changes numerics:

| Aspect | Paper Algorithm 1 | Repo snapshot |
|---|---|---|
| Momentum input to NS5 | plain EMA `M_t` (line 5–6) | **Nesterov**: `momentum.lerp_(grad,1−β)`; `update=grad.lerp_(momentum,β)` (lines 36–37; note this mutates `grad` in place) |
| NS5 coefficients | NOT PRINTED | `(a,b,c)=(3.4445,−4.7750,2.0315)`, bf16, `X/(‖X‖_F+1e-7)`, tall-transpose, `steps=5` (lines 5–31, copied from KellerJordan/Muon) |
| Row statistic | `mean_cols(O⊙O)` EMA, `β₂` (line 7) | same (`mean(update²,dim=−1)`, `lerp_` by `1−beta2`, lines 49–50) |
| ε | **NOT STATED** | `1e-10`, added to `√v` (line 51: `1/second_momentum.sqrt().add_(1e-10)`) |
| Rescaling after division | `η̂=0.2η√(mn)/‖Ô‖_F` (line 10, sets RMS=0.2η) | **Preserve pre-norm Frobenius norm**: `update *= ‖O‖_F/‖Ô‖_F` (lines 48,53–54; README: “rescaled so that the overall update norm matches Muon's”), then Jordan scale `max(1,m/n)^0.5` (line 56), external LR (default 0.02) |
| Defaults | experiments §3.4/§4.1.1/App. C | `lr=0.02, momentum=0.95, beta2=0.95, wd=0` (line 62); AuxAdam `lr=3e-4, betas=(0.9,0.95), eps=1e-10` (lines 157–159) |

**Reproduction rule:** the 1.1B/5.4B headline numbers (§4.1) follow the paper's setup section; the modded-nanoGPT numbers (§4.2) follow Jordan et al.'s Muon setting (App. C), whose code convention is the repo's. P20 does not state which rescaling (line-10 RMS-0.2 vs repo norm-preservation) produced Table 1 vs Fig. 5 — **UNRESOLVED** (§6). For our build, pick one and ablate the other (§8); do not stack both rescalings (double RMS matching).

### 3.4 Distributed NorMuon (Algorithm 2, §3.2, p.8; overhead §3.3)
FSDP2 (ZeRO-3-style sharding). Two ideas: (1) **orthogonalization work distribution** — sort matrices by `Numel`, round-robin assign each to one rank (`i mod world == rank`); only that rank all-gathers the full momentum and runs NS5 (lines 5–8), then scatters the update shard back (line 9). This eliminates the replicated NS5 of the Moonlight-style ZeRO-1 approach (§3.2 text). (2) **Shard-local row normalization** — FSDP2 shards row-wise, so each rank holds complete rows and `v` (§3.4 step: `v^{(i)}_shard ← β₂v + (1−β₂)mean_cols(O_shard⊙O_shard)`, line 10) needs no communication. ⚠️ **Algorithm 2 line 13** computes `η̂=0.2η√Numel(Ô_shard)/‖Ô_shard‖_F` **per shard**, which equals the global line-10 rule only if shards have equal Frobenius mass per element; with uneven row shards each gets a slightly different effective scale (§6).
- **Memory (§3.3, element counts per `W∈R^{m×n}`):** Adam `2mn`, Muon `mn`, NorMuon `m(n+1)` (first moment + `m` row scalars). Extra vs Muon = fraction `1/n` (negligible for hidden widths); ≈50% saving vs Adam (**Self-Reported** formula claims).
- **Communication (§3.3):** FP32 AdamW-through-FSDP = 4+4+4 = 12 B/param/step; NorMuon = 12 + 2 (BF16 momentum gather) + 2 (BF16 update scatter) = **16 B/param/step → +33% volume** (+50% if params are BF16). Paper claims overlap hides most latency; measured step overhead is the +2.9% in Table 2 (§4).

### 3.5 Exact hyperparameters used (all **Self-Reported**)
| Setting | Optimizer HPs | LR / schedule | Other |
|---|---|---|---|
| 1.1B & 5.4B (§4.1.1) | Adam `(β₁,β₂)=(0.9,0.95)`; Muon `β₁=0.95`; **NorMuon `(β₁,β₂)=(0.95,0.95)`** | base LR `4×10⁻⁴` at base depth 16, Depth-μP scaling `∝1/√d`; 1B-token warmup then linear decay to 0 | WD 0.1 on 2D hidden params, 0 elsewhere; batch 2M tokens, seq 4096; SlimPajama 50B tokens (§3.4) |
| 124M modded (App. C) | Adam `(0.9,0.95)`; Muon/NorMuon `β₁∈{0.9,0.95}` grid-searched (best reported), **NorMuon `β₂=0.95`** | Adam LR `3.6×10⁻³`; Muon/NorMuon LR `3.6×10⁻⁴`; WSD schedule | batch 512, seq 1024, 6,200 iters ≈3.2B tokens (paper; **Derived** check 6200·512·1024=3.25B) |
| 350M modded (App. C) | Adam `(0.8,0.95)`; Muon/NorMuon `β₁∈{0.9,0.95}` by val loss, **`β₂=0.95`** (implied by “β₂ is set to 0.95” for NorMuon pattern; App. C p.18–19 states it explicitly only for 124M — treat 350M β₂=0.95 as paper-implied, flag §6) | Adam emb LR 0.3 (as printed), output `3×10⁻³`; hidden Muon/NorMuon `7.5×10⁻⁴`; WSD | batch 512, seq 1024, 7,500 iters ≈4B tokens (**Derived**: 3.93B) |
| ε (all settings) | **NOT STATED in paper** | — | repo snapshot: `1e-10` (§3.3) |

Notes: (i) §4.1.1 calls the baseline both “Adam” (HP sentence) and “AdamW” (Baselines sentence) — whether decoupled WD applies to the Adam baseline is ambiguous (§6). (ii) (**Derived**) 5.4B Depth-μP LR = `4×10⁻⁴·√(16/28)≈3.02×10⁻⁴` under the stated `1/√d` rule. (iii) Hardware (App. B): 1.1B/5.4B on **2 nodes × 8×A100-80GB** NVLink (≈2 days / ≈7 days); modded 124M/350M on **1 node × 8×A100**. No single-GPU run anywhere in P20.

## 4. Verified Empirical Evidence & Ablations
All **Self-Reported**. No downstream benchmarks (MMLU etc.), no seeds/error bars, and no tabulated final losses for the main runs — validation-loss *curves* (Figs. 2,3,5) and step-efficiency percentages (Table 1; §4.2 text) are the evidence. Exact curve values are **[UNVERIFIED — figure-only]**.

### 4.1 Large-scale pretraining: 1.1B / 5.4B (§4.1, Table 1, Fig. 2)
Setup: Llama-3-derived shape rule (§4.1.1) — depth `d`, hidden `128d`, query heads `d`, KV heads `d/4`, MLP intermediate `4·128d`; 1.1B ↔ `d=16` (hidden 2048, 16 Q-heads/4 KV, MLP 8192), 5.4B ↔ `d=28` (hidden 3584, 28/7, MLP 14336) (**Derived** from the rule). SlimPajama, 50B tokens, 2M-token batches (**Derived**: 25,000 steps), seq 4096. Baselines: AdamW, Muon, Dion (1.1B only). QKV orthogonalized concatenated (§3.2).

Table 1 (verified transcription, §4.1.2): **efficiency gain = % reduction in training steps to reach the same final validation loss as Adam**:

| Optimizer | 1.1B | 5.4B |
|---|---|---|
| Muon | 10.43% | 6.08% |
| Dion | 10.43% | – (excluded: resources; “similar performance with Muon on 1.1B”, Table 1 caption) |
| **NorMuon** | **21.74%** | **13.91%** |

- Abstract phrasing (p.1): “21.74% better training efficiency than Adam and 11.31% improvement over Muon on 1.1B” — the 11.31 is **percentage points vs the Adam baseline** (21.74−10.43). (**Derived**) Relative to Muon itself: NorMuon uses `78.26/89.57 = 87.4%` of Muon's steps at 1.1B (≈12.6% fewer) and `86.09/93.92 = 91.7%` at 5.4B (≈8.3% fewer), holding Adam's final loss fixed.
- Fig. 2 (§4.1.2): val-loss curves (1.1B range ~2.1–2.4; 5.4B ~1.9–2.4 in-figure) show NorMuon below Muon/Dion below AdamW throughout — exact values figure-only **[UNVERIFIED]**.

### 4.2 modded-nanoGPT: 124M / 350M (§4.2, Fig. 5, App. A.2/C) — the Stage-1 evidence
Protocol: Jordan et al. (2024a/b) modded-nanoGPT setting, GPT-2 architecture shapes, FineWeb, WSD (App. C, §3.5). “Muon-rescale” = Muon retrained on a lengthened schedule until it reaches NorMuon's final val loss (§4.2):
- **124M: Muon needs +6% more iterations than NorMuon** to match NorMuon's val loss.
- **350M: Muon needs +15% more iterations** — “this efficiency gap increases substantially” (§4.2). Exact iteration counts/val losses are figure-only **[UNVERIFIED]** (Fig. 5 axes: 124M ~3,000–6,000 steps, loss 3.30–3.50; 350M ~4,000–8,000 steps, loss 3.2–3.4).
- No Adam comparison here (omitted as established elsewhere, §4.2 p.13).

### 4.3 Ablations — what drives the gain (§4.1.3 Fig. 3 @1.1B; App. A.2 Fig. 7 @350M)
| Ablation | Result (**Self-Reported**, figure-only exact values) | Cite |
|---|---|---|
| Muon+Adam (coordinate-wise Adam normalization **after** NS5; cf. concurrent AdaMuon, Si et al. 2025, sign-stabilization removed by authors) | Beats Muon, **underperforms NorMuon** across the trajectory; requires full second-order state → **doubles memory** (§4.1.4/Table 2: 40.56 GB) | §4.1.3, Fig. 3 |
| NorMuon (Front) — row normalization **before** orthogonalization | Beats Muon, **slightly underperforms** post-NS NorMuon | §4.1.3, Fig. 3 |
| NorMuon (m>n only) — normalize only wide-output matrices | **Underperforms full NorMuon** ⇒ normalizing `m≤n` matrices helps despite the §3.1 ideal-case argument | §4.1.3, Fig. 3 |
| Muon w/ normalization (update rescaled to exact `√(mn)` norm, no adaptivity) @350M | Slightly > Muon early, **eventually surpassed by Muon** ⇒ NorMuon's gain is *not* mere norm rescaling | App. A.2, Fig. 7 |
| NorMuon ablation @350M (NorMuon only on `m>n` = MLP up-projections, plain normalized Muon elsewhere) | Only **marginal** > Muon ⇒ gain is distributed across matrix types, not concentrated in up-projections (“only a small portion of the model”) | App. A.2, Fig. 7 |

**Driver verdict:** the row-wise second moment computed on the post-NS update, applied universally — not the rescaling, not coordinate-wise adaptivity, not front placement, not up-projection-only. β₂, ε, NS-steps, and the 0.2 constant are **never ablated** in P20 (β₂=0.95 everywhere; §6).

### 4.4 Overhead: Table 2 exact (5.4B, §4.1.4 p.12) — scout numbers VERIFIED
Step time includes forward+backward+optimizer; % vs AdamW train step (**Self-Reported** measurements; % recomputed = Derived):

| Optimizer | Optimizer state (GB) | Optimizer step (s) | Training step (s) |
|---|---|---|---|
| AdamW | 40.56 | 0.02 | 28.73 |
| Muon | 21.14 | 0.83 | 29.56 (+2.8%) |
| Muon+Adam | 40.56 | 0.85 | 29.58 (+3.0%) |
| **NorMuon** | **21.19** | **0.84** | **29.57 (+2.9%)** |
| NorMuon w/o orthogonalization distribution (row label truncated in PDF text layer; §4.1.4 text + value identify it) | – | 2.29 | 31.04 (+8.1%) |

(**Derived** checks: NorMuon−AdamW state saving = 19.37 GB = 47.8% ≈ “nearly 50%” (§4.1.4) ✓; NorMuon−Muon = +0.05 GB (+0.24%) ✓ negligible per §3.3's `1/n`; no-distribution optimizer step = 2.29/0.84 = 2.73× NorMuon's, matching §4.1.4's “approximately 2.7×” ✓.) Fig. 4 (§4.1.4): 5.4B val loss vs wall-clock (0–200 h axis) — NorMuon dominates AdamW in time-to-loss despite the +2.9%/step (exact hours figure-only **[UNVERIFIED]**). §4.1.4 also states the distributed strategy “can and has been applied to Muon for fair comparison” — i.e. Table 2's Muon row is the *distributed* Muon, so +2.9% is NorMuon-vs-AdamW, only +0.03% (29.57 vs 29.56, **Derived**) vs Muon.

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** **Yes, at both project scales:** 124M and 350M in the modded-nanoGPT setting (FineWeb, ~3.2B/4B tokens, App. C) — Stage 1 (100–150M) is *directly* bracketed; and 1.1B (inside Stage 2's 0.6–4B) with 5.4B above it (§4.1). Token budgets: 124M ≈26 tok/param, 350M ≈11 tok/param (**Derived** from App. C), 1.1B/5.4B ≈45/≈9 tok/param (**Derived** from 50B tokens) — i.e. the small-model evidence is at *short* (compute-optimal-ish) horizons, not the heavily-overtrained regime.
- **Expected Behavior at 100M–150M (Stage 1) and 0.6B–4B (Stage 2):** Stage 1: expect the §4.2 ordering (NorMuon < Muon in iterations-to-loss, +6% at 124M) to transfer qualitatively; the gain *grows* with width (6%→15% from 124M→350M, §4.2), so a 100M model may see less than 6%. Stage 2: 1.1B Table 1 (21.74% vs Adam; **Derived** ≈12.6% vs Muon) is direct evidence; no run in 1.5–4B — interpolate between 1.1B and 5.4B, do not extrapolate linearly.
- **KV-Cache, Host RAM & Peak VRAM Impact:** **Zero inference impact** — optimizer-only; KV bytes/token unchanged vs the same architecture (P20 reports no KV figures; architecture-independent, **Derived**). Training optimizer state (element formulas §3.3; Table 2 absolute GB only at 5.4B). (**Derived examples**, explicit assumption: fp32 states, *all* params under the optimizer — hybrid AuxAdam for emb/head/norms shifts absolute totals up for Muon-family rows; bf16 states halve everything):
  | Scale | AdamW (2 states) | Muon (1 state) | NorMuon (≈Muon + Σmᵢ row scalars) |
  |---|---|---|---|
  | 124M (Stage 1) | 0.99 GB | 0.50 GB | ≈0.50 GB |
  | 350M | 2.80 GB | 1.40 GB | ≈1.40 GB |
  | 1B (Stage 2 low) | 8.00 GB | 4.00 GB | ≈4.00 GB |
  | 3B | 24.0 GB | 12.0 GB | ≈12.0 GB |
  | 4B (Stage 2 high) | 32.0 GB | 16.0 GB | ≈16.0 GB |
  Row-scalar overhead is `Σ_matrix m` floats — fraction `1/n` of the `mn` momentum per matrix (§3.3), i.e. <0.4% at hidden width ≥256 (**Derived** bound). On a 4GB-VRAM laptop: Stage-1 *training* at 124M is feasible state-wise (~0.5 GB states + ~0.5 GB fp32 weights + grads/activations — tight but plausible; P20 itself used 8×A100, so **no** 4GB evidence exists in-primary). Stage-2 *training* (≥0.6B) does not fit 4GB under any of the three optimizers without offload/quantized states — NorMuon's saving vs AdamW (~4 GB at 1B, **Derived**) helps but does not cross the threshold alone. Peak *total* VRAM (weights+grads+activations+states) is NOT STATED in P20 at any scale.
- **Verbosity & Wall-Clock Reality:** No output-token/verbosity effect (training-only). Wall-clock: **+2.9% per training step vs AdamW, +0.03% vs Muon** at 5.4B on 16×A100 (Table 2, verified); net time-to-loss still strongly favors NorMuon (Fig. 4; Table 1 step savings 13.91% ≫ 2.9%). (**Derived** caveat: on a single consumer GPU the FSDP2 distribution machinery vanishes (no comm, no gather/scatter) but so does its load-balancing; the row-stat computation itself is `O(mn)` elementwise vs NS5's `O(5)` Gram matmuls — expect NorMuon≈Muon step time locally, to be measured, not assumed (§8).) Without orthogonalization distribution in the multi-GPU setting, optimizer step balloons 2.7× (Table 2) — the distribution *is* the scalability claim.

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **ε is unspecified in the paper (reproduction blocker, partially mitigated by repo):** Algorithm 1 takes “perturbation parameter ε” as input but no experiment section gives its value (PDF+HTML verified). Repo uses `1e-10` added to `√v` (§3.3) — four-plus orders below typical row-RMS magnitudes after NS5, so ε likely only guards `v_i=0` rows (dead neurons); but a reimplementation using Adam-style `1e-8` inside/outside the sqrt will differ measurably early in training. State your ε; ablate `{1e-10, 1e-8}`.
- **Rescaling ambiguity (paper vs repo):** Algorithm 1's `η̂=0.2η√(mn)/‖Ô‖_F` (RMS pinned to 0.2η) vs repo's norm-preservation × `√max(1,m/n)` (§3.3) are different effective-LR conventions. P20 never says which produced Table 1/Fig. 2 vs Fig. 5. Mixing them (repo update + line-10 η̂, or Moonlight's `0.2√max(m,n)` on top of either) double-counts RMS matching. This is the single biggest reproduction risk.
- **Nesterov discrepancy:** repo `normuon_update` applies Nesterov lookahead (`grad.lerp_(momentum,β)`) and mutates `grad` in place; paper Algorithm 1 does not mention Nesterov. Which one the §4 numbers used is **UNRESOLVED** from the primary text.
- **β₂ never swept:** β₂=0.95 in every NorMuon run (1.1B/5.4B §4.1.1; 124M App. C; repo default). Rows whose `O_t` magnitude drifts (e.g. under LR decay, loss-scale changes, or looped/shared weights) may need β₂∈{0.9,0.95,0.99} — budget a sweep; the paper gives no sensitivity curve. Same for β₁ in the 5.4B setting (fixed 0.95; only modded runs grid {0.9,0.95}).
- **Ideal-orthogonalization failure mode (paper's own caveat, §3.1):** with exact polar factors and `m≤n`, row norms are identically 1 and normalization is a no-op in theory. NorMuon's measured gain therefore partly monetizes NS5's *approximation error*. If we swap in Polar Express (P19) or raise NS steps, expect the NorMuon increment to shrink (test, §8) — P20's NS5-only evidence cannot promise additivity.
- **Shard-local η̂ in distributed Algorithm 2 (line 13)** vs global Algorithm 1 (line 10): uneven FSDP2 row shards make per-shard RMS targets differ from the global one. Single-GPU student runs avoid this entirely; multi-GPU reproductions must decide the convention explicitly.
- **Naming/HP ambiguities:** “Adam” vs “AdamW” used interchangeably for the baseline (§4.1.1 — decoupled-WD status of the baseline unclear; baseline β₂=0.95 is itself nonstandard vs the usual 0.999, so Table 1 gains are vs a β₂=0.95 Adam); 350M β₂ stated only for 124M (App. C); Muon Eq. 1 vs Algorithm 1 β₁ recurrence forms differ (§3.1).
- **Evidence-quality limits:** no seeds, no error bars, no tabulated final val losses (Figs. 2/3/5/7 curve-only), no downstream evals, heterogeneous baselines (Dion absent at 5.4B), gains defined against *Adam's final loss* (Table 1) and *NorMuon's final loss* (Muon-rescale) — i.e. iteration-efficiency at a matched endpoint, not leaderboard quality. “11.31% over Muon” (Abstract) is percentage-points-vs-Adam (**Derived** relative saving ≈12.6%, §4.1) — quote carefully.
- **Benchmaxxing risks:** (i) Headline % are steps-to-loss, not wall-clock (wall-clock needs the +2.9% step tax and the distribution machinery; Fig. 4 supports it at 5.4B/16 GPUs only). (ii) The modded-nanoGPT +6%/+15% are at fixed Jordan-tuned LRs with β₁ best-of-grid reported for *both* optimizers — fair, but β₂=0.95 was untuned, so the gap could widen or narrow under joint tuning. (iii) Communication +33–50% (§3.3) is FSDP2-specific and hidden by overlap claims; on slower interconnects (student cloud) it may surface. (iv) All runs are A100-80GB, multi-GPU — nothing in P20 licenses a single-16GB/4GB-GPU wall-clock claim.

## 7. Interactions & Conflicts With Other Pillars
- **Moonlight base (P18) — cited but not adopted:** P20 cites Liu et al. 2025a (Moonlight) solely as the prior **ZeRO-1/Megatron distributed-Muon** implementation that its FSDP2 design improves on (§1 p.3; §3.2 p.7; References p.14). The words “Moonlight” and its `0.2√max(m,n)` scale (P18 Eq. 4) **do not appear in P20** (verified). P20's own scaling is Algorithm 1 line 10 (`0.2η√(mn)/‖Ô‖_F`, citing Jordan 2024b) for the large runs and the Jordan/Muon-repo convention (`√max(1,m/n)`, LR-carried) in code. **Conflict risk (Derived):** stacking P18 Eq. 4 *and* P20 line 10 double-applies the 0.2 RMS target. Our stack must pick exactly one RMS convention (§8); P18 remains the alternative control, not a tested-in-P20 base.
- **Polar Express stacking (P19) — mechanically composable, empirically open:** “Polar” occurs 0 times in P20; no Polar×NorMuon ablation exists in either primary. Composition is interface-clean (**Derived**: Polar replaces the NS5 subroutine, lines 6/§3.2; NorMuon's statistic consumes whatever orthogonalizer output it is fed) but §2's caveat predicts **sub-additivity**: better orthogonalization ⇒ lower row-norm variance ⇒ less for the row normalizer to fix. Also note P19's loss-insensitivity finding (singular values <10⁻³σmax barely matter) cuts the other way — NS5's residual error may be loss-irrelevant yet row-norm-relevant. Budget the 2×2 {NS5,Polar}×{Muon,NorMuon} ablation (§8); do not assume gains add.
- **modded-nanogpt Track 3 “NorMuon-lite dropped” (scout note) — NOT in P20:** P20 contains no mention of Track 3, “NorMuon-lite”, or any dropped variant (verified by full-text search). Per tasking, this is cited via the B06 dossier pointer instead: `research/blogs_and_repos/B06_modded_nanogpt_track_1_speedrun_track_3_optimization_benchma.md` (manifest entry B06, audit pending at read time; its notes record “NorMuon-lite dropped” among Track-3-stack separations). Treat the Track-3 drop as **B06-sourced, playbook-specific evidence** (a lite/row-stat variant allegedly failing to survive speedrun-objective selection) — it neither confirms nor refutes P20's full NorMuon, and the mechanism of the lite variant must be read in B06, not inferred here. (Repo README separately notes a modded-nanogpt integration PR #141 and nanochat usage — repo-snapshot claims, §3.3.)
- **Muon+Adam / AdaMuon (concurrent, Si et al. 2025):** P20's §4.1.3 ablation is the coordinate-wise competitor; NorMuon beats it at half the state (Table 2: 21.19 vs 40.56 GB). If a future variant normalizes *coordinates* of `O_t`, it inherits the full `mn` second state — the exact cost NorMuon exists to avoid.
- **Dion (baseline, §4.1):** low-rank orthonormalization ties Muon at 1.1B (both 10.43%, Table 1) and is excluded at 5.4B; no NorMuon×Dion combination is tested. Dion is the low-communication alternative if the +33–50% FSDP2 comm (§3.4) binds.
- **Adam-mini lineage:** NorMuon's row statistic is Adam-mini's block reduction transplanted from gradients to orthogonalized updates (§2.1/§3.1); P20 Fig. 1/App. A.1 show Adam-mini's update geometry ≈ AdamW's. No conflict; the transplant is the contribution.
- **Other pillars:** optimizer-only change ⇒ no KV-cache (Pillar 2), data (Pillar 3), or RL (Pillar 6) interaction; embeddings/head/norms/biases remain Adam-family in every P20 configuration (§2.2 scope rule; repo `NorMuonWithAuxAdam` “Recommended”, README) — do not feed 1-D or embedding matrices to NorMuon. Depth-μP LR scaling (§4.1.1) is the only HP-transfer machinery P20 uses at 1.1B/5.4B; looped/shared-weight spectra (Pillar 1) are untested — row statistics on shared matrices accumulate across loops by construction (**Derived**), worth a probe run.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict:** **Adopt as Default Fundamental (hidden-matrix optimizer) for Stage 1, with vanilla Muon as the control arm** — direct 124M evidence (+6% iterations, §4.2), 1.1B/5.4B scaling (Table 1), and a verified negligible state/step tax vs Muon (Table 2: +0.05 GB, +0.03% step, **Derived**). Stage-2 pretraining inherits it via the 1.1B bracket; Stage-2 SFT/RL on public bases stays Adam-family (P20 scope rule, §2.2).
- **Implementation spec (single-GPU-first, from §3):**
  1. Start from the repo's `SingleDeviceNorMuonWithAuxAdam` shape (hidden 2-D → NorMuon; emb/head/1-D → AdamW `(0.9,0.95)`, eps `1e-10`) but **fix the two ambiguities explicitly in config**: (a) rescaling = paper line-10 RMS-0.2 **xor** repo norm-preservation+`√max(1,m/n)` — implement both behind a flag, default to the repo convention for modded-style runs (it is what the 124M/350M LRs were tuned against, App. C) and ablate; (b) Nesterov on/off (repo default on).
  2. NS5: `(3.4445,−4.7750,2.0315)`, 5 steps, bf16, `X/(‖X‖_F+1e-7)`, tall-transpose (repo lines 5–31 — paper prints no coefficients, §3.2). Keep this isolated as a function so Polar Express (P19) can be swapped in for ablation.
  3. Row statistic: `v += (1−β₂)·mean_cols(O²)` EMA in the param's dtype (follow repo `lerp_` semantics; store `v` as `p[...,0:1]`-shaped `[m,1]`), divide by `√v + 1e-10`, apply `β₂=0.95` initially. No bias correction (paper+repo agree).
  4. WD decoupled `p.mul_(1−lr·wd)` on the NorMuon group (repo line 92) — equivalent to paper line 11's `−ηλW` term; never scale WD by row statistics or `η̂`.
  5. Beware repo `normuon_update` mutates `grad` via `lerp_` (line 37) — clone or restructure before composing with clipping/accumulation.
- **Stage-1 ablation protocol (fills P20's gaps):** 124M-class GPT-2 shape, FineWeb(-Edu), fixed token budget (~3B, App. C scale): arms = {AdamW, Muon, NorMuon} × {paper-rescale, repo-rescale} × {Nesterov on/off} at matched LR (start `3.6×10⁻⁴` hidden / Adam `3.6×10⁻³` per App. C; β₁∈{0.9,0.95}), then NorMuon β₂∈{0.9,0.95,0.99} × ε∈{1e-10,1e-8}. Report iterations-to-fixed-val-loss (the §4.2 metric), final val loss, measured single-GPU step time + peak VRAM (P20 gives neither at student scale), and a Fig.-1-style probe (singular spectrum + row-norm spread of `O_t`) to confirm the mechanism fires on our shapes. Extend the winner +6%-check to 350M before claiming the scaling trend.
- **Stacking tests (open, §7):** (i) {NS5, Polar-5}×{Muon, NorMuon} 2×2 at 124M — watch for sub-additivity (§2 caveat); (ii) Moonlight P18 `0.2√max(m,n)` vs P20 line-10 vs repo scale — exactly one RMS convention per arm; (iii) Cautious-WD/modded-stack interactions per B06 dossier (Track-3 “NorMuon-lite dropped” note lives there, §7 — read B06 before importing any speedrun variant).
- **Code links (verified fetches 2026-12-13):** official implementation https://github.com/zichongli5/NorMuon (`research/pdfs/P20_normuon_repo.py`, README `research/pdfs/P20_normuon_README.md`); NS5/Muon base credited in-repo: https://github.com/KellerJordan/Muon; README pointers (not fetched here): Dion FSDP2 PR, modded-nanogpt PR #141, karpathy/nanochat usage.
