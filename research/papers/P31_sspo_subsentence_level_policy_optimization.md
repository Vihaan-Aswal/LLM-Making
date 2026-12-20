# P31 SSPO: Subsentence-level Policy Optimization
- **Source Type:** Primary Paper
- **Authors / Lab / Origin:** Kun Yang*, Zikang Chen*, Yanmeng Wang, Zhigen Li, Ning Cheng, Shaojun Wang, Jing Xiao (*equal contribution, PDF p.1) | Ping An Technology; TJUNLP Lab, Tianjin University | China | Nov 2025 (`arXiv:2511.04256v2 [cs.CL] 10 Apr 2026`, PDF p.1 footer)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2511.04256 | https://arxiv.org/pdf/2511.04256 | https://arxiv.org/html/2511.04256 | `research/pdfs/P31_2511.04256_sspo.pdf` (6,899,671 B, 12 pp.) | HTML `research/pdfs/P31_2511.04256_sspo.html` (241,412 B) | extracted text `research/pdfs/P31_extracted.txt`
- **Pillar(s):** Pillar 6 (Primary — modern reasoning RL / post-training)
- **Project Stage Relevance:** Stage 2 (Tiny Specialist, 0.6B–4B) — directly tested at 1.5B, plus 7B (§5, Table 1); Stage 1 (100M–150M from scratch) not applicable directly: SSPO is an RLVR fine-tuning loss on already-trained Qwen2.5-Math checkpoints with verifiable math rewards (§5.1–5.2), transferable to Stage 1 only if the from-scratch model later gets an RL phase
- **Recency & Supersession Check:** Current Dec 2026 candidate. On the authors' evidence it supersedes GRPO, GSPO, Dr. GRPO, clip-high GRPO and CLIP-Cov on average at both tested scales (Table 1), but **all numbers are Self-Reported, best-checkpoint-selected (§6.1), single-seed as far as stated (no seeds/variance anywhere), and four internal table/text inconsistencies are unresolved (§4.4)**. Concurrent LPO (sentence-level ratio, fixed clip) is distinguished in §2.2. SSPO is **never compared against SAPO (P30) or ScaleRL (P29) anywhere in this primary** (word search of extracted text: SAPO/ScaleRL = 0 hits). No code link is stated in the primary (no GitHub/HF URL in extracted text; veRL framework named only, §5.2).
- **Verification Status:** Full Text Verified (12-page PDF extracted via pypdf and read §§1–7 + Appendix A.1–A.3 + Eqs. 1–20 + Tables 1–5 + Figs. 1–3; HTML curl-fetched and cross-checked — tables identical in HTML and PDF, including the inconsistencies flagged in §4.4). All benchmark/training numbers **Self-Reported** (Ping An author-run; Dr. GRPO row explicitly imported from its own paper, Table 1 footnote "*"). Figure-only claims (Figs. 2–3) are qualitative only — no axis values are quoted because the primary states none numerically. Items absent from the primary are tagged NOT STATED.

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** SSPO moves the PPO importance ratio off both extremes of the granularity spectrum — instead of GRPO's per-token ratio (Eq. 2) or GSPO's per-response ratio (Eq. 6), all tokens inside one **subsentence** (in the final configuration: text split on double line breaks `\n\n`, §6.2.2/Table 3) share one length-normalized geometric-mean ratio `si,j` (Eq. 9), and clipping bounds for that segment are widened/narrowed by the segment's mean old-policy token entropy `Hi,j` (Eqs. 12–15, final objective Eq. 16). The stated aim is to keep GSPO's variance reduction while fixing GSPO's near-zero clipping fraction — extreme tokens diluted inside a whole response are no longer retained for free, because only their segment is clipped (Abstract; §2.2; §6.3.2/Fig. 3b).
- **Why an ML Researcher Cares:** It is one of the very few post-GRPO RL variants with **direct evidence at student scale**: Qwen2.5-Math-1.5B average **46.72** vs GRPO **43.01** / GSPO **44.42** / CLIP-Cov **46.17** across five math benchmarks (Table 1; metric = greedy Avg@1, best checkpoint every 10 steps, §6.1), and the best average at 7B too (**56.00**, Table 1). That is exactly the ≤4B evidence the SAPO paper (P30) lacks.
- **Supersedes / Competes With:** GRPO (token ratio, Eq. 1) and GSPO (sequence ratio, Eq. 4; manifest R60 REF_ONLY, evidence carrier remains P30 for the gate idea, here for the granularity idea) — beaten on average at both scales (Table 1, Self-Reported, best-checkpoint protocol §6.1). CLIP-Cov is the real runner-up (46.17 @1.5B, 55.52 @7B, Table 1) and beats SSPO on MATH at both scales. **Unresolved against SAPO (P30, token-level soft gate) and ScaleRL (P29)** — no head-to-head in either primary (§7).

## 2. First-Principles Mechanism (Zero Buzzword Soup)
- **GRPO failure — token-ratio outliers compound with length (Abstract; §2.2):** per-token ratios `wi,t` (Eq. 2) each get their own clip decision; a few extreme tokens dominate/mislead the update, variance is high, and "these effects compound with increasing response length, which may eventually trigger unstable learning dynamics or even training collapse" (§2.2). Empirically in their runs GRPO has the largest clipped-token fraction of the three methods (Fig. 3b, §6.3.2) and its training reward "deteriorates sharply in the mid-to-late stage, eventually collapsing to near-zero" (Fig. 3a, §6.3.3) — qualitative claims, no numbers stated.
- **GSPO failure — the opposite pole, dilution (Abstract; §2.2 p.3; §6.3.2):** one length-normalized ratio `si` (Eq. 6) for the whole response means "extreme token-level deviations can be washed out when aggregated, causing the clipping fraction to approach zero and effectively retaining whole responses even when parts of them are unreliable" (§2.2). §6.3.2/Fig. 3b: GSPO's clipped fraction "remains at (or extremely close to) zero across all training steps" in their runs. **Internal contradiction to flag:** the Introduction (p.1) and §4.1 additionally claim the reverse failure — a few extreme tokens push `si` out of band so many good tokens are clipped and sample utilization falls ("a large proportion of clipped tokens", §4.1). Both cannot be the dominant regime at once; the paper's own Fig. 3b supports the near-zero-clipping story for its runs, and the Introduction's version is asserted without evidence. Quote only the dilution version as evidenced.
- **Why an intermediate granularity should work (§2.2, §4.1, Eqs. 9–11):** averaging log-ratios over a segment (geometric mean, Eq. 9) suppresses single-token outliers like GSPO, but a segment is short enough that a genuinely off-policy stretch can still push its own ratio out of `[blow, bhigh]` and be clipped without condemning/retaining the whole response. Gradient-wise the segment weight is shared by all its tokens (Eq. 10 vs GRPO's per-token weights Eq. 11): "eliminating noise interference between tokens, reducing the variance of the policy gradient" (§4.1).
- **Why entropy-adaptive bounds (§4.2, Eqs. 12–15):** fixed PPO clipping "will inhibit the probability growth of low-probability tokens and tend to maintain the original high-probability tokens, resulting in rapid model fitting and entropy collapse" (§4.2). So segments the (old) policy is uncertain about (high `Hi,j`) get a wider clip interval — more gradient, more exploration — and confident segments (low `Hi,j`) get a tighter interval, limiting pointless updates. Fig. 2 (§6.3.1) is offered as evidence: SSPO's entropy decays "slower and smoother", staying higher longer than GRPO/GSPO (qualitative; which curve is SSPO-w/o-EC vs SSPO is in the figure only).

## 3. Exact Method, Math & Implementation Spec

### 3.1 GRPO / GSPO baselines and notation (§3, Eqs. 1–6)
Query `x∼𝒟`, group of `G` responses `{yi}∼πθold(·|x)`, rewards `r(x,yi)`, shared group advantage (`Âi,t = Âi`, Eqs. 3/5/8 — **std-normalized, i.e. GRPO/GSPO advantage biases are retained, unlike Dr. GRPO**):
```
Âi = ( r(x,yi) − mean_j r(x,yj) ) / std_j r(x,yj)                                          (3)(5)(8)
wi,t(θ) = πθ(yi,t|x,yi,<t) / πθold(yi,t|x,yi,<t)                                            (2)
JGRPO = E[ 1/G Σi 1/|yi| Σt min( wi,t·Âi,t , clip(wi,t,1−ε,1+ε)·Âi,t ) ]                   (1)
si(θ) = ( πθ(yi|x)/πθold(yi|x) )^(1/|yi|) = exp( 1/|yi| Σt log wi,t )                     (6)
JGSPO = E[ 1/G Σi min( si·Âi , clip(si,1−ε,1+ε)·Âi ) ]                                     (4)
```

### 3.2 Subsentence segmentation — exact rule (the load-bearing detail)
- **Mechanism: plain text delimiter, NOT punctuation in the final config, NOT a model.** §4.1 verbatim: "We segment the samples into multiple fragments **by line break or double line break (which we regard as the smallest semantic unit)** and calculate the importance ratio for each fragment." No learned/discourse segmenter is used; the Limitations section confirms "our current response segmentation relies on simple heuristic delimiters (e.g., line breaks)" and proposes dedicated segmentation models only as future work (pp.8–9).
- **Delimiter selection is empirical (1.5B only):** Table 3 (§6.2.2) compares splitting on period `.` vs single `\n` vs double `\n\n` (SIR-only config, see §4.2): Avg **43.71 / 45.27 / 45.54**. Authors' conclusion: "double line breaks yield the best overall performance … Therefore, we use double line breaks as the delimiter for sentence segmentation" (§6.2.2), hypothesized to match blank-line-separated reasoning steps. **So the final SSPO config splits decoded responses on `\n\n`.**
- Segment notation (§4.1): `yi,j` = j-th segment of response i, `Nseg(yi)` segments, `|yi,j|` its token count, `Li,j,t` = global token index of the t-th token of segment j (used in Eq. 9 only).
- **NOT STATED (implementer must decide):** how segments map back to token indices after detokenization (decode → split on `\n\n` → re-encode risks token-boundary mismatch vs splitting on the tokenized `\n\n` token id during decoding); handling of responses with no `\n\n` (whole response = 1 segment ⇒ exactly GSPO), empty segments between consecutive delimiters, or a trailing segment without terminator. None of these edge cases is discussed in the primary.

### 3.3 Subsentence importance ratio and objective (Eqs. 7–11; gradient derivation App. A.1, Eqs. 17–20)
```
si,j(θ) = ( πθ(yi,j|x) / πθold(yi,j|x) )^(1/|yi,j|)
        = exp( 1/|yi,j| Σt log [ πθ(yi,j,t|x,yi,<Li,j,t) / πθold(yi,j,t|x,yi,<Li,j,t) ] )  (9)
JSSPO (no clip) = E[ 1/G Σi 1/|yi| Σj |yi,j| · si,j(θ) · Âi,j ]                               (7)
∇θJSSPO = E[ 1/G Σi 1/|yi| Σj |yi,j| · si,j(θ) · Âi · 1/|yi,j| Σt ∇θlogπθ(yi,j,t|…) ]       (10)
```
Reading: segment contribution is token-length-weighted inside a response and responses are equally weighted (`Σj|yi,j| = |yi|`, §2.2's "response-level aggregation … consistent with GSPO", contrasted there with concurrent LPO's token-level aggregation). Every token in a segment receives the **same** scalar weight `si,j` (Eq. 10), vs GRPO's token-specific `wi,t` (Eq. 11) — this is the variance-reduction claim.

### 3.4 Entropy-adaptive clipping — exact rules (Eqs. 12–16)
Per-token entropy under the **old** policy over vocab `𝒱` (Eq. 12), averaged over the segment's tokens (Eq. 13), then segment-specific bounds (Eqs. 14–15) inserted into the clipped surrogate (Eq. 16):
```
Ht  = − Σv∈𝒱 πθold(v|x,y<t) · log πθold(v|x,y<t)                          (12)
Hi,j = 1/|yi,j| Σt Ht                                                    (13)
bhigh = min( 1 + α + Hi,j , γ )                                          (14)
blow  = max( 0 , min( 1 − Hi,j , β ) )                                   (15)
JSSPO = E[ 1/G Σi 1/|yi| Σj |yi,j| · min( si,j·Âi ,
                    clip(si,j, blow, bhigh)·Âi,j ) ]                    (16)
```
(Eq. 16 writes `Âi,j` in the clipped term and `Âi` in the first term; by Eq. 8 they are the same shared advantage — notation slip, no second advantage exists.)
**Derived bound behaviour** (from Eqs. 14–15 at §5.2 hypers; arithmetic verified by script):
| `Hi,j` | 1.5B cfg `α=0,β=0.8,γ=1.75` → `[blow,bhigh]` | 7B cfg `α=0.1,β=0.8,γ=2.2` (§5.2) |
|---|---|---|
| 0.0 | [0.80, 1.00] | [0.80, 1.10] |
| 0.2 | [0.80, 1.20] | [0.80, 1.30] |
| 0.5 | [0.50, 1.50] | [0.50, 1.60] |
| 0.8 | [0.20, 1.75] (γ saturated) | [0.20, 1.90] |
| ≥1.0 | [0.00, 1.75] | [0.00, ≥2.10] (γ saturated ≥1.1 entropy) |
So `blow` is pinned at `β=0.8` for `Hi,j≤0.2`, then falls linearly `1−Hi,j` to 0 at `Hi,j≥1`; `bhigh` rises linearly until `γ` saturates (1.5B at `Hi,j≥0.75`). High-entropy segments are effectively almost unclipped on the low side. The pilot-run entropy distribution used to pick ranges is described qualitatively only ("analyzing the empirical distribution of subsentence entropy Hi,j from a short pilot run … referencing ε=0.2", §6.2.3) — **no numeric distribution is stated**.
Note the clip is still a **hard** `min/clip` (Eq. 16), unlike CISPO's soft gradient noted in §2.3: a clipped segment contributes no gradient through the clipped branch (**Derived** from Eq. 16 form).

### 3.5 Dataflow
```
rollout yi ~ πθold (G per query, rewards r(x,yi))
  → Âi = (r − mean)/std                                    (8) [unchanged GRPO/GSPO]
  → decode yi, split on "\n\n" → segments yi,j             (§6.2.2) [final config]
  → per-token log-ratio logπθ − logπθold (already computed for GRPO)
  → si,j = exp(mean_t∈seg log-ratio)                       (9)
  → Hi,j = mean_t∈seg Ht(old policy)                       (12)(13) [needs old-policy entropy/token]
  → [blow,bhigh] from Hi,j, α,β,γ                         (14)(15)
  → J = 1/G Σi 1/|yi| Σj |yi,j|·min(si,j·Âi, clip(si,j,blow,bhigh)·Âi)   (16)
```

### 3.6 Exact training hypers stated — and NOT STATED
| Knob | Value (primary) |
|---|---|
| Train data | MATH Levels 3–5, **8,523 problems** (§5.2, "following Dr. GRPO") |
| Rollouts / query | **8** (§5.2) |
| Response length (train) | **3,000 tokens** (§5.2) |
| Batch size | **128** (§5.2; prompts vs sequences NOT clarified) |
| Framework / template | **veRL** (Sheng et al. 2024); Qwen-Math template for train + eval (§5.2) |
| Entropy-clip hypers (§5.2) | 1.5B: **`α=0, β=0.8, γ=1.75`**; 7B: **`α=0.1, β=0.8, γ=2.2`** — but see §4.4 item 4: Tables 1/2/5 headline 7B cells match `α=0.15`, not 0.1 |
| Clip-high baseline | `εhigh=0.28` (Table 1 label; DAPO-style, Yu et al. 2025) |
| Eval protocol | **greedy decoding, Avg@1** ("basically", §6.1); evaluate every 10 steps on both models, **best score taken as final** (§6.1) |
| Fixed ε for SSPO-w/o-EC ablation (`+SIR` row) | **NOT STATED** (only "fixed clipping bounds", §6.2.1; ε=0.2 mentioned solely as a reference for choosing search ranges, §6.2.3) |
| LR, optimizer, ε for GRPO/GSPO baselines, rollout temp, epochs/total steps, KL/ref-model, reward verifier details, hardware/GPU-hours, dtype, seeds | **NOT STATED anywhere** in the 12-page primary — do not cite values for these runs |

## 4. Verified Empirical Evidence & Ablations
All values **Self-Reported**. Headline metric verified: **Avg@1 (greedy) per benchmark, "Avg" = mean over the five benchmarks** (MATH-500, AMC23, AIME24, Minerva, OlympiadBench; sizes 500/83/30/272/675 per §5.4), with the §6.1 best-checkpoint-every-10-steps selection applied to all methods. *Dr. GRPO rows are imported from Liu et al. 2025 (Table 1 `*` footnote), not rerun under this protocol.*

### 4.1 Main results (Table 1, §6.1) — the numbers in the task verified
| Model / Method | AIME24 | AMC23 | MATH | MIN. | OLY. | **Avg** |
|---|---:|---:|---:|---:|---:|---:|
| **1.5B GRPO** | 16.67 | 54.20 | 72.60 | 32.35 | 39.67 | **43.01** |
| **1.5B GSPO** | 20.00 | 51.49 | 74.60 | 34.56 | 41.16 | **44.42** |
| 1.5B Dr. GRPO* | 20.00 | 53.00 | 74.20 | 25.70 | 37.60 | 42.10 |
| 1.5B GRPO (εhigh=0.28) | 13.30 | 53.01 | 73.20 | 33.09 | 37.89 | 42.10 |
| 1.5B CLIP-Cov | 20.00 | **56.63** | **78.0** | 35.66 | 40.56 | 46.17 |
| **1.5B SSPO** | **23.33** | 55.42 | 76.00 | **36.42** | **42.50** | **46.72** |
| 7B GRPO | 33.30 | 67.47 | 79.00 | 40.07 | 45.91 | 53.15 |
| 7B GSPO | 33.30 | 65.06 | 80.80 | 42.28 | 47.10 | 53.75 |
| 7B Dr. GRPO* | **43.30** | 62.70 | 80.00 | 30.10 | 41.00 | 51.40 |
| 7B GRPO (εhigh=0.28) | 33.30 | 68.67 | 82.2 | 44.49 | 49.18 | 55.57 |
| 7B CLIP-Cov | 36.67 | 67.47 | **84.60** | 41.91 | 46.95 | 55.52 |
| **7B SSPO** | 40.00 | **69.88** | 81.20 | 41.54 | 47.40 | **56.00** |

So the abstract's "46.72 vs GRPO 43.01 / GSPO 44.42" (§6.1 text) is the **5-benchmark greedy Avg@1 mean** on Qwen2.5-Math-1.5B — confirmed against Table 1 cells. Margins: +3.71 over GRPO, +2.30 over GSPO, +0.55 over CLIP-Cov @1.5B; @7B +2.85 / +2.25 / +0.48 over GRPO/GSPO/CLIP-Cov, but only **+0.43 over clip-high GRPO (55.57)** — at 7B the "best average" claim rests on <0.5 pt over two distinct baselines, with no variance reported.
**Derived arithmetic check:** simple mean of the printed rounded cells reproduces most stated Avgs within ≤0.02, but deviates for 1.5B GRPO (43.10 vs stated 43.01), 1.5B GSPO (44.36 vs 44.42) and 7B GSPO (53.71 vs 53.75) — larger than rounding of the cells allows; treat Avg column as author-computed from unrounded scores or containing small typos. Headline SSPO Avgs reproduce (46.73≈46.72; 56.00 exact).

### 4.2 Ablations — what drove gains (Tables 2–3, §6.2.1–6.2.2)
Table 2 progressive (`GSPO → +SIR (subsentence ratio, fixed clip) → +EC (SIR + entropy clip)`):
| Model | Stage | AIME24 | AMC | MATH | MIN. | OLY. | Avg |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.5B | GSPO | 20.00 | 51.49 | 74.6 | 34.56 | 41.16 | 44.42 |
| 1.5B | +SIR | 20.00 | 56.63 | 75.00 | 34.19 | 41.90 | 45.54 |
| 1.5B | +EC (=SSPO) | 23.33 | 57.83† | 75.40† | 36.40 | 42.50 | 46.72 |
| 7B | GSPO | 33.30 | 65.06 | 80.8 | 42.28 | 47.1 | 53.75 |
| 7B | +SIR | 33.30 | 65.06 | 81.61 | 42.28 | 47.70 | 53.99 |
| 7B | +EC (=SSPO) | 40.00 | 69.88 | 81.2 | 41.54 | 47.40 | 56.00 |
† disputed cells — see §4.4 item 1 (Table 1/4 give AMC 55.42, MATH 76.00 for the same run).
Reading: SIR alone = +1.12 @1.5B but only **+0.24 @7B**; entropy clip adds the rest (+1.18 stated @1.5B; +2.01 @7B per table, +0.86 per prose — §4.4 item 3). On the authors' numbers, **EC, not SIR, is the larger driver at 7B**, and segment granularity `.`→`\n\n` (Table 3, 1.5B, SIR-only config since the `\n\n` row is cell-identical to Table 2 `+SIR`): `.` 43.71 / `\n` 45.27 / `\n\n` **45.54** — the `\n` vs `\n\n` gap (+0.27) is within any plausible seed noise; the period-split penalty (−1.83) is the only clear segmentation effect, and it is at 1.5B only. No seed/variance reported for any ablation.

### 4.3 Hyperparameter sweeps (Tables 4–5, §6.2.3) — sharp peaks, coordinate-wise only
1.5B (Table 4; best cell repeated across blocks): vary `γ` (α=0,β=0.8): 1.5→45.20, 1.6→44.68, 1.7→44.60, **1.75→46.72**, 1.8→45.52. Vary `α` (β=0.8,γ=1.75): **0→46.72**, 0.05→45.00, 0.1→45.78, 0.15→44.76, 0.2→45.77. Vary `β` (α=0,γ=1.75): 0.7→44.84, **0.8→46.72**, 0.9→45.08.
7B (Table 5): vary `γ` (α=0,β=0.8): 2.0→53.78, 2.1→53.52, **2.2→55.24** (at α=0). Vary `α` (β=0.8,γ=2.2): 0→55.24, 0.1→54.89, **0.15→56.00**, 0.2→55.12. Vary `β` (α=0.15,γ=2.2): 0.7→53.56, **0.8→56.00**, 0.9→54.32.
Every coordinate move of ±0.05–0.1 away from the chosen point costs ~0.8–2.4 Avg pts, non-monotonically (e.g. 1.5B α: 45.00→45.78→44.76→45.77). With best-checkpoint selection (§6.1) and no replicates, these "optima" are as consistent with selection noise as with true sensitivity — the Limitations section itself asks for "a more rigorous hyperparameter search protocol … interaction-aware search, and statistically grounded selection criteria" (pp.8–9). Do not import `α,β,γ` as constants; import the Eq. 14–15 form and re-sweep.

### 4.4 Internal inconsistencies (unresolved — use Table 1 for headlines, flagged here honestly)
1. **Table 1 vs Table 2 (1.5B SSPO cells):** Table 1/T4: AMC 55.42, MATH 76.00, MIN 36.42. Table 2 `+EC`: AMC 57.83, MATH 75.40, MIN 36.40. Table 2's cells average to **47.09**, not its stated 46.72 (**Derived**). Table 4's best row matches Table 1, so Table 2's AMC/MATH cells are the outliers; per-benchmark 1.5B final-run values for AMC/MATH are uncertain between the two tables.
2. **"Best on four of five" claim vs Table 1:** Abstract ("state-of-the-art on four datasets") and §6.1 ("best on AIME24, AMC23, MIN., OLY") — but Table 1 has CLIP-Cov AMC23 **56.63 > SSPO 55.42**, so under Table 1 SSPO wins **3/5** (AIME24, MIN., OLY.). It would be 4/5 only under Table 2's disputed AMC 57.83.
3. **§6.2.1 prose vs Table 2 (7B EC effect):** prose says EC raises 7B Avg "53.99 → 54.85, AIME24 33.30→36.67, AMC23 65.06→66.27"; Table 2 says 53.99 → **56.00**, AIME24 **40.00**, AMC **69.88**. Neither matches Table 5's α=0.1 row (54.89) cell-wise either. Likewise 1.5B prose MIN/OLY gains "(32.72→36.40)" / "(39.52→42.50)" start from Table 3's `\n` row, not Table 2's `+SIR` row (34.19/41.90). The magnitude of the EC contribution at 7B is therefore uncertain between +0.86 and +2.01 Avg.
4. **§5.2 vs Tables 1/2/5 (7B α):** §5.2 states 7B uses `α=0.1,β=0.8,γ=2.2`, but the headline 56.00 cells in Tables 1–2 are cell-identical to Table 5's **`α=0.15`** row; α=0.1 gives 54.89. Which α produced the headline 7B run is unresolved in the primary. (Minor: Table 4 α=0 row AIME24 prints 23.30 vs 23.33 elsewhere; MIN 36.40 vs 36.42.)

### 4.5 Observational study (Figs. 2–3, §6.3, App. A.2–A.3) — qualitative only
- **Entropy (Fig. 2a 7B / 2b 1.5B):** SSPO entropy decays slower/smoother, held higher longer than GRPO/GSPO (§6.3.1). No numeric values stated.
- **Training reward (Fig. 3a, captioned 1.5B):** SSPO "sustained and nearly monotonic increase throughout training"; GRPO collapses to near-zero mid-to-late; GSPO slower with late oscillations/drops (§6.3.3). Step counts/horizon NOT STATED in text.
- **Clipping fraction (Fig. 3b):** GRPO largest throughout; SSPO "substantially fewer tokens [clipped], with intermittent spikes"; GSPO ≈0 at all steps (§6.3.2). This is the sole empirical support for the dilution story — no percentages are stated anywhere, so **no "% clipped" number may be quoted from this paper**.

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** **Yes at 1.5B** — Qwen2.5-Math-1.5B is run through full RL (8,523 MATH L3–5 problems, 8 rollouts, ≤3,000-token responses, §5.2) with GRPO/GSPO/CLIP-Cov comparisons under the same veRL protocol (Table 1). That is direct Stage-2-scale evidence (0.6B–4B band), unlike P30. **No run below 1.5B** (nothing at 0.6B/1B), and 7B is above the Stage-2 band. Training-token budget / total steps / GPU-hours: **NOT STATED** (only eval-every-10-steps, §6.1).
- **Expected behavior at 0.6B–4B (Stage 2):** Mechanistically scale-free — Eqs. 9/14–15 are functions of log-ratios and entropies only; nothing references model size. Two scale-dependent risks (**Derived**, untested in primary): (i) smaller/less-Math-specialized students may not emit `\n\n`-separated reasoning traces — if a response has no blank line it degenerates to GSPO (1 segment), if blank lines are very frequent segments shrink toward token-level variance; segment-length distribution must be logged locally. (ii) Entropy scale `Hi,j` will differ for a general 0.6B base vs Qwen2.5-Math, shifting where `β/γ` saturate (§3.4 table) — `α,β,γ` need a local pilot sweep exactly as §6.2.3 describes, not import.
- **Expected behavior at 100M–150M (Stage 1):** Not a pretraining method; presumes a trained checkpoint + verifiable-reward rollouts. A 100M from-scratch model asked for 8×3,000-token math rollouts per prompt is far outside anything tested. No Stage-1 claim may be made from this primary.
- **Axis 1 — Capability:** Self-Reported Avg gains +3.71/+2.30 (vs GRPO/GSPO) @1.5B and +2.85/+2.25 @7B (Table 1), but under a **best-checkpoint** protocol (§6.1) that inflates absolute scores for every method, on math-only benchmarks, dominated by small-n sets (Derived: AIME24 n=30 ⇒ 1 problem = 3.33 pts, so SSPO's 23.33 vs GSPO 20.00 @1.5B is exactly **one** additional solved problem; AMC n=83 ⇒ ~1.2 pts/problem). `*`Dr. GRPO rows are imported, not rerun. Independent replication: none cited.
- **Axis 2 — Total vs active vs offloaded params:** **Zero added parameters (Derived**, Eqs. 7–16 are loss-only). Deployed artefact = the policy; no teacher/reference model is introduced by SSPO itself (reference/KL model, if any in their veRL setup: NOT STATED). No offload scheme discussed.
- **Axis 3 — Peak VRAM / KV-cache bytes-per-token:** Inference KV/token unchanged (base-model property; SSPO does not touch architecture) — **no B/token or GB figure is stated anywhere**. Training-side extra state (**Derived**): per-token old-policy entropy scalar + segment id per token (O(tokens) scalars — trivial), **but** computing `Ht` (Eq. 12) needs the full old-policy distribution per token position; naively materializing batch×seq×vocab logits for entropy is the one genuinely expensive new operation on a student GPU, and the primary **never states how entropy was computed/stored** (rollout-time scalar capture is the sane route, §8). Binding constraint on a 4GB-VRAM laptop remains the RL stack itself (veRL-class distributed training is assumed in §5.2; no single-GPU evidence).
- **Axis 4 — Output tokens / wall-clock / length effects:** **Output-length and wall-clock effects are NOT MEASURED** (no tokens/task, no tok/s, no hours anywhere; §5.2 caps training responses at 3,000 tokens but eval lengths are never reported). Length *handling* in the objective: per-segment geometric mean (Eq. 9) is length-normalized like GSPO, and segments are token-weighted within an equally-weighted response (Eqs. 7/16); §2.2 motivates this by GRPO's length-compounding variance. Whether SSPO lengthens or shortens outputs vs GRPO is unknown from this primary — measure locally (§8), especially given Pillar-6 length-control concerns (Dr. GRPO P32 / ALP P33 in manifest; SSPO retains the std-normalized advantage Eq. 8, so it is **not** a length-bias fix, Derived).
- **Compute overhead of the loss itself (Derived):** segment means are scatter-reductions over log-ratios already computed for GRPO — negligible FLOPs. Real costs are systems costs: decode→split→segment-tag per response inside a distributed rollout pipeline, plus old-policy entropy capture (above). The primary reports **no timing**, so any "SSPO is faster/cheaper" claim would be fabrication; the only efficiency evidence offered is the qualitative clipping-fraction/reward curves (Fig. 3, §6.3).

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **Best-checkpoint selection inflates everything (§6.1):** "We evaluate all approaches in five datasets every 10 steps … and choose the best score as our final score." Absolute Table 1 numbers are peaks over a training trajectory, not final-checkpoint scores; combined with coordinate-wise hyper sweeps selecting peaks (Tables 4–5) the reported optima are selection-biased upward (no seeds/error bars to bound this). Any local rerun must report fixed-step/final scores alongside best.
- **Hyper surfaces look like noise peaks (Tables 4–5):** non-monotonic ±0.05 `α` moves swing Avg by ~1 pt (e.g. 1.5B α=0.15 → 44.76 between 45.78 and 45.77 neighbours). Authors concede the search protocol is exploratory (Limitations). Treat `α=0/0.1–0.15, β=0.8, γ=1.75@1.5B/2.2@7B` as a starting neighbourhood, and note the §5.2-vs-Table-5 `α` conflict for 7B (§4.4 item 4).
- **Segmentation is formatting-dependent:** `\n\n` works insofar as Qwen2.5-Math (Qwen-Math template, §5.2) emits blank-line-separated steps. Code, tool-use, or non-math reasoning with different formatting (or a student that never emits `\n\n`) silently degenerates to GSPO or to micro-segments. Limitations explicitly flag heuristic delimitation as a weakness. Log `Nseg`/segment-length histograms; ablate delimiter locally (Table 3 protocol).
- **GSPO failure story is told both ways (Abstract/§2.2 vs Introduction/§4.1, §2 above):** quote the near-zero-clipping/dilution version (Fig. 3b) as the evidenced one; the "large proportion clipped" version is contradicted by the paper's own Fig. 3b.
- **Entropy term can disable clipping:** for `Hi,j≥1`, `blow=0` and `bhigh=γ=1.75–2.2` (Derived, §3.4) — high-entropy segments are barely trust-regioned at all. If a local model's entropies run >1 routinely, EC quietly reverts to unclipped segment GRPO; monitor the `Hi,j` distribution vs the saturation points (0.2 / 0.75–1.0), not just Avg.
- **Retained GRPO advantage biases:** `Âi` is std-normalized (Eq. 8) — difficulty-std and length biases Dr. GRPO (P32) targets are untouched (**Derived**). SSPO ≠ Dr. GRPO; composing them is untested (§7).
- **Scope limits (authors', Limitations pp.8–9):** math-only models/benchmarks, unclear generalization "to other domains, model families, or training setups"; heuristic segmentation; exploratory hyper tuning. Plus unstated: LR/optimizer/seeds/hardware/code — a faithful rerun must choose and record all of these.
- **Small-benchmark noise (Derived):** AIME24 (n=30) and AMC23 (n=83) per-benchmark "wins" in Table 1 can flip on 1–2 problems; only the 5-benchmark Avg and MATH-500/Olympiad (n=500/675) carry much signal, and even there no variance is reported.

## 7. Interactions & Conflicts With Other Pillars
- **Granularity spectrum (the organizing picture):** GRPO token ratio `wi,t` (Eq. 2) → **SSPO subsentence ratio `si,j` (Eq. 9)** → GSPO sequence ratio `si` (Eq. 6), with LPO (concurrent, §2.2) also at sentence level but token-aggregated + fixed clip. SSPO's segment is a text-formatting unit, not a learned one — its effective granularity **varies with the model's output formatting**, unlike the fixed token/sequence poles.
- **GSPO (manifest R60, REF_ONLY; Zheng et al. 2025, arXiv:2507.18071 in Refs):** SSPO is GSPO with Eq. 6 applied per segment (Eq. 9) plus entropy bounds (Eqs. 14–15); gradient form (Eq. 10) is GSPO-shaped. Project tagging stays as in P30: R60 REF_ONLY, cite GSPO for the sequence-ratio idea, SSPO/P30 for the successor gates. (Minor citation fog in this primary: §1 attributes GSPO to "Zhao et al. 2025" — the Refs list both Zheng et al. GSPO 2507.18071 and Zhao et al. geometric-mean 2507.20673; do not propagate the §1 attribution.)
- **SAPO / P30 (Soft Adaptive Policy Optimization, token-level soft gate Eq. 6 there):** **no comparison in either primary** (SSPO text: SAPO 0 hits; P30 §7 likewise). The mechanisms are orthogonal in design — SSPO changes *what the ratio/clip unit is* (segment, hard clip with entropy bounds, Eqs. 9/14–16), SAPO changes *the gate shape* (smooth σ(τ(r−1))·4/τ per token, no hard clip). An untested composition (segment ratio + soft gate) risks double attenuation; the resolving experiment is a ≤1.5B bake-off {GRPO, GSPO, SSPO, SAPO} at fixed steps with final (not best) scoring — P30's §8 matrix plus SSPO as an arm, now with SSPO's 1.5B numbers as the SSPO-side prior. SSPO's evidence is at exactly the scale P30 lacks; P30's theory (its Eqs. 16–23) is cleaner at 30B-A3B only. Neither supersedes the other on current evidence.
- **Dr. GRPO / P32:** SSPO keeps the std-normalized advantage (Eq. 8) that Dr. GRPO removes; the Table 1 Dr. GRPO row is imported (`*`) and is the weakest Avg at both scales despite that — but it was not rerun under this protocol, so no SSPO>Dr.GRPO conclusion beyond the authors' table is safe. Orthogonal composition (debiased advantage + segment ratio/EC) is plausible and untested.
- **Clip-family neighbours (all inside this primary):** clip-high (`εhigh=0.28`, DAPO Yu et al. 2025 — the strongest 7B baseline at 55.57) widens only the upper bound fixedly; SSPO widens/shrinks both bounds by segment entropy (Eqs. 14–15) — same exploration intent, data-driven knob. CLIP-Cov (Cui et al. 2025, entropy-covariance clipping, §2.3 context) is the closest competitor conceptually and empirically (46.17/55.52, wins MATH at both scales). CISPO (soft clipped-token gradients, §2.3) is contrasted implicitly: SSPO's hard `min/clip` (Eq. 16) still zeroes clipped segments (**Derived**).
- **LPO (Li et al. 2025, §2.2, "10 days before our submission", validated at 1T scale per authors):** same sentence-level ratio idea; authors distinguish SSPO by response-level (vs LPO token-level) aggregation and entropy-adaptive (vs fixed) clipping. No LPO numbers are run here — cite as concurrent-work positioning only.
- **ScaleRL / P29:** not mentioned in this primary; complementary axis (how much RL compute / scaling recipes, P29) vs SSPO's per-step surrogate. A ScaleRL-style budget study could adopt SSPO's loss as its objective component — untested in either primary.
- **Length control (P33 ALP lineage, manifest):** SSPO reports no output lengths (§5 Axis 4) and retains std-normalized advantages; if verbosity is a Stage-2 failure mode locally, SSPO does not solve it — pair with a length method and measure tokens/task.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict:** **Stage 2 Core Method candidate — prime ablation arm (not default-adopt) for the ≤4B RL stack**, conditional on a local fixed-step rerun that resolves §4.4's inconsistencies. It is the only granularity variant with direct 1.5B evidence (Table 1), which earns it an arm in the P30 bake-off matrix; its hard-clip + formatting-dependent segmentation keeps it from "adopt as default" sight-unseen. Not a Stage-1 method.
- **Minimal faithful implementation (from Eqs. 9/12–16 + §5.2):**
  - In an existing GRPO/GSPO (veRL-style) stack: keep rollouts, `Âi` (Eq. 8), and per-token new/old log-probs. Add (a) **segment tags**: split decoded responses on `\n\n` (final config chosen in Table 3) — prefer detecting the `\n\n` token span during decoding over decode→re-split→re-encode, and assert token coverage (segments partition the response exactly once); (b) **per-segment ratio** `si,j=exp(scatter_mean(log-ratio))` (Eq. 9) via segment-id reductions (autograd through the mean reproduces Eq. 10's shared-weight gradient); (c) **per-segment entropy** `Hi,j` (Eqs. 12–13) captured as a per-token scalar under the old policy at rollout time (chunked over vocab; never materialize seq×vocab just for entropy on a student GPU); (d) bounds (Eqs. 14–15) and loss (Eq. 16), segment-length-weighted, response-meaned.
  - Starting hypers (re-sweep locally per §6.2.3's pilot-distribution method, do not import blindly): 1.5B `α=0, β=0.8, γ=1.75` (§5.2, Table 4 best); 7B `β=0.8, γ=2.2`, `α∈{0.1 (§5.2 text), 0.15 (Tables 1/2/5 headline)}` — run both, this is a recorded ambiguity (§4.4 item 4). Training shape to mirror first rerun: MATH L3–5-style verifiable set, 8 rollouts/query, ≤3,000-token responses, batch 128 (§5.2) — with your own LR/optimizer/seeds recorded (NOT STATED in primary).
- **Logging the paper doesn't give you (all cheap, all load-bearing):** segment count/length distribution per response (degeneracy check §6); `Hi,j` percentiles vs `β/γ` saturation thresholds (§3.4); fraction of **segments** clipped (not tokens — Fig. 3b is token-fraction, state your definition); entropy trajectory; **fixed-step and final-checkpoint Avg@1 alongside best-checkpoint** (the §6.1 protocol inflates — report both or your comparison to Table 1 is meaningless); mean output tokens/task.
- **First Stage-2 experiment matrix:** student {0.6B?, 1.5B, 3B-class dense Math/chat checkpoint available to the project} × {GRPO, GSPO, SSPO(\n\n), SSPO(\n), SAPO(P30: τpos=1.0/τneg=1.05)} on one verifiable-reward family, ≥2 seeds if budget allows, fixed step budget, success = SSPO ≥ best baseline on **final-checkpoint** Avg@1 (not best-checkpoint) at matched steps, with length reported. Include the `\n\n` vs `\n` arm — Table 3's +0.27 gap is the cheapest possible falsification test of the segmentation story.
- **What not to copy blindly:** Table 2's 1.5B `+EC` AMC/MATH cells (disputed, §4.4 item 1); the "best on four datasets" claim (3/5 under Table 1); `α=0.1` for 7B without checking α=0.15; any "% clipped" quantification (none exists); the imported Dr. GRPO `*` rows as if rerun.
- **Verified open-source links (this run):** paper https://arxiv.org/abs/2511.04256 (PDF `research/pdfs/P31_2511.04256_sspo.pdf`, HTML `research/pdfs/P31_2511.04256_sspo.html`, text `research/pdfs/P31_extracted.txt`). **Code: no URL stated in the primary** (searched extracted text: no GitHub/HF link; veRL framework paper Sheng et al. 2024 cited §5.2 is the named implementation substrate, not an SSPO release) — implementation must be written from Eqs. 9/12–16 above. Baselines referenced: GSPO arXiv:2507.18071, Dr. GRPO arXiv:2503.20783, DAPO/clip-high arXiv:2503.14476 (Refs).
