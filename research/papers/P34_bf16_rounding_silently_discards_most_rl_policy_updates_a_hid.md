# P34 bf16 Rounding Silently Discards Most RL Policy Updates: A Hidden Training-Inference Mismatch and an Unbiased One-Line Fix
- **Source Type:** Primary Paper
- **Authors / Lab / Origin:** Andrew Gao, William Gao | Stanford University (PDF p.1) | Global (manifest origin) | Oct 2026 (`arXiv:2610.41073v1 [cs.LG] 29 Oct 2026`, PDF p.1; 15 PDF pages incl. References/App. A–B)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2610.41073 | https://arxiv.org/pdf/2610.41073 | https://arxiv.org/html/2610.41073 | `research/pdfs/P34_2610.41073_bf16.pdf` (2,316,695 B, 15 pp.) | `research/pdfs/P34_2610.41073_bf16.html` (165,362 B) | `research/pdfs/P34_extracted.txt` (49,029 B, pypdf full-text, read §§1–10 + App. A–B + Refs). Code link printed p.1/Abstract: https://github.com/andrewgcodes/faircast (not fetched/inspected this run — §8 unresolved)
- **Pillar(s):** Pillar 6 (Primary — modern reasoning RL / RLVR post-training precision), Pillar 7 (Secondary — bf16 serving/export format consequences for the deployed checkpoint)
- **Project Stage Relevance:** Stage 2 (Tiny Specialist, 0.6B–4B) as a **default export rule for full-parameter low-LR RL with a separate bf16 sampler** — directly trained at Qwen3-0.6B/1.7B/4B (§6, Table 2); Stage 1 (100M–150M from scratch) only indirectly (checkpoint-vs-served-copy lesson + low-LR fine-tune/QAT export; no ≤0.6B or pretraining run, §5)
- **Recency & Supersession Check:** Current Dec 2026 precision-fix successor (v1, 29 Oct 2026). Manifest tags it the newest precision fix; Qi et al. FP16-switch (`arXiv:2510.26788`, REF R64) is the lineage root it partially supersedes in mechanism (shrink-vs-remove the dead zone, §7.7/§8), while ScaleRL FP32 logits (P29) operate at a distinct layer (§7). No venue line in the arXiv v1 PDF. All benchmark numbers below are **Self-Reported** (author-run, one H100 implementation/arm, §6/§9; no independent replication reported).
- **Verification Status:** Full Text + Ablations Verified (15-page PDF via `pypdf` + arXiv HTML cross-checked; §§1–10, Eqs. 1–6, Tables 1–3, Figs. 1–9 captions, App. A Table A1 read). Figure-internal curve points beyond values quoted in captions/text are NOT STATED here (no figure-image reading this run). Recomputed aggregates are tagged **Derived**; author aggregates that cannot be exactly reconstructed from printed tables are flagged, never silently repeated.

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** Standard LLM RL keeps an fp32 master `θ` in the optimizer and serves rollouts from a bf16 copy `q = R(θ)` produced by round-to-nearest (RTN); at the common RL learning rate `η ≈ 10⁻⁶` almost every per-step update `|Δ| < u/2 ≈ |w|/256` (bf16 spacing `u ≈ |w|/128`) falls in the RTN dead zone and is discarded — on Qwen3-1.7B only **0.4–0.5% of served weights change per step** and the sampling policy lags the optimizer by **50–150 steps** (Abstract; §1; §3). **Fair Cast** replaces the export rounding with an unbiased rule (stochastic rounding or error feedback, so `E[q] = θ` per sync or zero-mean over time) **and** computes the training loss on the exact served copy `q` (straight-through to `θ`) — one line at the export call, no new hyperparameters, **22–38 ms per 1.7B-parameter export** on H100 (§5; §7.7). Across 25 matched seed-pairs on Qwen3-0.6B–4B the authors report Fair Cast ahead on 18, tied/within 1 pt on 6, behind on 1, mean **+6.1 pts** (Abstract/§1/§7.3, Table 2 — see the recomputation caveat in §4), and it eliminates the zebra-puzzle collapse (`0.57 ± 0.16`, n=4, vs RTN `0.33 ± 0.10`, n=3).
- **Why an ML Researcher Cares:** It names a mismatch that every mainstream diagnostic is structurally blind to: PPO clipping, TIS, IcePop, and bf16-autocast checks all compare the trainer against the sampler — two copies *downstream of the same rounding* — so the visible ratio stays `|log ρ| ≈ 0.01`/token while the hidden master-vs-served ratio grows to `0.10–0.45` (§2–§4, Fig. 4c). It also breaks the assumption that the saved fp32 checkpoint is the model that was trained: under RTN the master can score **12–50 points below its own bf16 export**, and any finer-than-bf16 deployment (fp16/FP8-via-fp16/resumed training) inherits that untested residual (§7.4, Table 3).
- **Supersedes / Competes With:** Competes with/remedies the prior "make the trainer agree with the stale sampler" line — bf16-autocast training (Dirhoussi et al. [1]), FP16-throughout (Qi et al. [3], REF R64), and rounding-location alignment (Ke et al. [4]) — which close the visible ratio and leave the hidden one unchanged (§8–§9). It is explicitly complementary to TIS-style kernel/version-lag corrections (§7.7/§9) and orthogonal to loss-level fixes (Dr. GRPO P32, SAPO P30, CISPO-via-ScaleRL P29 — composition with the latter two is NOT STATED in this primary, §7).

## 2. First-Principles Mechanism (Zero Buzzword Soup)
- **The split that creates the bug (§1–§2, Fig. 2):** modern LLM RL separates optimizer from sampler. The optimizer holds fp32 master weights `θ`; vLLM/SGLang holds a bf16 copy `q = R(θ)` and generates rollouts. The authors state every open-source framework they examined (verl, TRL, OpenRLHF, slime, prime-rl, AReaL) produces `q` by RTN conversion (§1). Samples come from `q`, the gradient is evaluated at `q`, but the update lands on `θ` where optimizer state lives.
- **Dead zone, mechanically (§3, Fig. 3):** bf16 has a 7-bit significand, so spacing near `w` is `u(w) = 2^(⌊log₂|w|⌋−7) ≈ |w|/128`. RTN maps an update to zero served change whenever `|Δ| < u/2 ≈ |w|/256`. Because the fp32 master starts exactly on the bf16 grid, "this condition is operative from the first step" (§3). The master accumulates sub-`u/2` motion invisibly and the served value jumps only when a midpoint is crossed (Fig. 3 left).
- **Why MFLOPS-scale intuition fails (§9 Discussion):** rounding one weight by `≤ |w|/256` is negligible in a single forward pass — which is why bf16 serving works for inference. In a training loop RTN applies that perturbation *coherently*: the same weights are held back in the same direction for 50–150 steps, so the served policy is a *stale copy*, not a noisy one, and the staleness compounds over long responses (per-token ESS falls to 0.2–0.35 at 2,000-token responses, §4). Fair Cast changes both facts: the perturbation becomes zero-mean/independent across steps, and the gradient is computed on the copy that generated the data (§9).
- **Why existing corrections cannot see it (§2, Eq. 3 vs Eq. 4):** frameworks form `ρ_loss = π_trainer/π_sampler`. When the trainer forward is itself bf16 (autocast or evaluating the served copy), numerator and denominator are both functions of `q_t` alone, so `ρ_loss ≈ 1` regardless of `‖θ_t − q_t‖`. The quantity that governs learning, `ρ = π_{θt}/π_{qt}` (Eq. 4), is never formed. Lower LR *reduces* the visible ratio (as reported in [8]) while *increasing* the hidden one, because fewer updates clear the dead zone (§4) — the two observations are consistent only once Eq. 3 and Eq. 4 are distinguished.
- **Controlled isolation (§3, Fig. 4a):** on the same 64 knights-and-knaves problems, a single optimizer step at `η = 10⁻⁶` moved an fp32 sampler `0.17 → 0.84`; the RTN bf16 sampler stayed at `0.19` across three successive steps. Message: the optimizer's step was real; the export withheld it.

## 3. Exact Method, Math & Implementation Spec
```
Notation (§2):  θt ∈ R^d  fp32 master after t steps;   qt = R(θt)  bf16 sampler copy;  R = export rule
Policy gradient (§2, Eq. 1):
  J(θ) = E_{y∼πθ(·|x)}[r(x,y)],   ∇J(θ) = E_{y∼πθ}[ ∇log πθ(y) · A(y) ]          (1)
  A = advantage (GRPO [16]: within-group normalized reward)
Importance weight from behaviour μ (§2, Eq. 2):
  ρ(y) = πθ(y)/μ(y) = Πk πθ(yk|y<k)/μ(yk|y<k)                                    (2)
Ratio actually formed in loss (§2, Eq. 3) — the VISIBLE ratio:
  ρloss(y) = πtrainer(y)/πsampler(y)                                             (3)
  (TIS [6] / IcePop [7] reweight/mask by (3): kernel-level mismatch only)
Ratio relevant to (1) (§2, Eq. 4) — the HIDDEN ratio, never formed under RTN:
  ρ(y) = πθt(y)/πqt(y)                                                          (4)

Dead zone (§3):  u(w) = 2^(⌊log2|w|⌋−7) ≈ |w|/128
  RTN discards Δ iff |Δ| < u/2 ≈ |w|/256
  per-step changed fraction = Pr[ η·|m̂/√v̂| > |w|/256 ]
    → 0.3–0.7% at η=10⁻⁶ (Qwen3-1.7B, measured |m̂/√v̂| distribution);
       0.13% at η=3×10⁻⁷;  scaling ≈ η/|w|
  boundary-crossing time  τ ≈ u/(2|Δ̄|)  = 50–200 steps at these values (§3);
  τ → ∞ under LR decay ⇒ sampler freezes while optimizer moves (§3)

ESS diagnostic (§4, Eq. 5), ρ = per-token hidden ratio (4), batch-normalized:
  ESS = (Σi ρ(yi))² / Σi ρ(yi)²                                                 (5)
  → 0.2–0.35 @ 2,000-token responses; ≈0.9 @ 500-token responses (§4)

Fair Cast (§5) = unbiased export R′  +  loss on served copy qt (STE to θt). BOTH required (Table 1, §7.1).

Stochastic rounding (SR, default) (§5):
  θ between bf16 neighbours ⌊θ⌋ and ⌊θ⌋+u ⇒ export upper value w.p. p = (θ−⌊θ⌋)/u
  E[q(θ)] = θ exactly;  Δ shifts export probability by Δ/u
  implementation (sr_cast_bf16): add 16 uniformly distributed random bits to the
  fp32 bit pattern and truncate

Error feedback (EF) (§5): residual r per weight
  qt = round(θt + r_{t−1}),   rt = θt + r_{t−1} − qt,   |rt| ≤ u/2
  Σ_{s≤t} (qs − θs) = r_{−1} − rt                                              (6)
  ⇒ accumulated export error bounded by u for all time (telescoping);
  deterministic first-order sigma-delta dither; ef_cast_bf16; +1 fp32 tensor/param

EMA export variant (§7.5):  mt = (1−α)·m_{t−1} + α·θt, exported with same unbiased
  rounding; lag ≈ 1/α steps (α=0.05 ≈ 20 steps, α=0.01 ≈ 100 steps — lag formula stated §7.5)

Objective under Fair Cast (§5):  J(θ) = E_q[ J(q) ]  — reward of the exported/served model
```
- **Dataflow:**
```
fp32 master θt ──RTN──► bf16 q ──► sampler (rollouts)        [status quo: 50–150-step lag]
              └─SR/EF─► bf16 q ──► sampler (rollouts)        [Fair Cast]
trainer forward:  on q (Fair Cast, STE ⇒ θ)  vs  on bf16(θ)=RTN(θ) (status quo)
```
- **Training on the served copy — two implementations (§5, App. A):** (i) substitute `q_t` for the parameters during the forward call [main runs]; or (ii) write `q_t` into parameter storage for the step and restore the master before the optimizer update. With activation checkpointing (ii) is exact (recomputed backward also sees `q_t`); (i) evaluates the backward at the nearest rounding of the master, within one grid spacing of `q_t`. On Qwen3-0.6B seed 0, (ii) vs (i): knights-and-knaves `0.977 vs 0.967`, GSM8K `0.756 vs 0.742` (App. A Table A1, single seed).
- **What is/is not guaranteed (§5, items i–iii):** (i) rollouts are exactly on-policy for `q_t`, the policy in the loss — no importance-weighting error at `q_t`; (ii) `E[q]=θ` does **not** imply `E[πq]=πθ` (network nonlinear) — SR's perturbation is zero-mean/independent so the first-order term `∇π·(q−θ)` vanishes in expectation, leaving a second-order Jensen term `½·tr(HΣ)`, `Σ ⪯ (u²/4)I`; RTN's is sign-coherent and accumulates over the lag; (iii) the STE gradient at `q_t` replaces the gradient at `θ_t`, bias bounded by the rounding width [23,24]. Measured residual under Fair Cast: mean per-token `|log(πθ/πq)| ≈ 0.01` throughout (= the trainer–sampler ratio) vs `0.10–0.45` under RTN (Fig. 4c, §4–§5). Per sync, SR/EF perturb by up to `u` (RTN `≤ u/2`) with variance `≤ u²/4` — the difference is zero-mean-ness/correlation, not perturbation size (§5).
- **Exact experimental configuration (§6, App. A Table A1):**

| Item | Exact value |
|---|---|
| Models | Qwen3-0.6B, Qwen3-1.7B (default), Qwen3-4B; plus OLMoE-1B-7B and Qwen2.5-1.5B-Instruct (§6) |
| Optimizers | AdamW `η=10⁻⁶`, wd 0.01 (default); Muon `η=10⁻⁶` where indicated. App. A: AdamW β=(0.9, 0.999); Muon momentum 0.95, RMS-matched `0.2·√max(m,n)` on 2-D hidden weights, AdamW `10⁻⁶` for embeddings/norms/head |
| Objective/schedule | GRPO-style clipped PG, group size 8, clip 0.2, 24 prompts/step (192 rollouts), 150 steps (500 Countdown long run; 300 cosine→`10⁻⁷` for the 1.7B MATH-3–5 pair) |
| Hardware/stack | 1×H100/arm; vLLM bf16 sampler (sleep mode) + HF trainer co-located, lag 1; rollout budget 2,048 tok (6,144/4,096 synthetic games), temperature 1.0 |
| Tasks | Reasoning Gym knights-and-knaves/zebra/list-functions/string-manipulation/Countdown; MBPP+/HumanEval+; MATH (L3–5 or L5); GSM8K; exact-solver games (Nim, subtraction, Kuhn poker) (§6) |
| Evaluation | Greedy held-out every 10 steps; 512 problems where available (HumanEval+ 164; 128 for 1.7B MATH/Countdown; MBPP+ scored on 224 problems disjoint from the MBPP training split — 154/378 task ids overlap, §6). All curves/endpoints = **served copy** unless stated |
| Seeds | Seed sets trainer RNG + rollout sampler; training-prompt sequence fixed across runs — multi-seed variance = sampling/optimization, *not* data order (§6) |
| Arms | Nearest (default); Fair Cast SR (default) / EF, both + train-on-served; fp32-sampler oracle (no rounding); controls: nearest+truncation penalty, TIS, IcePop mask, FP16 sampler, nearest at tuned LR, lag 2/8. One seed/arm unless stated (§6) |

## 4. Verified Empirical Evidence & Ablations
All results **Self-Reported** (author-run; single shared implementation, §9). Endpoints are served-copy held-out accuracy after 150 steps unless noted.

### 4.1 The 0.4–0.5% figure — exact context (§3–§4, Fig. 4b)
- **Measured** per-step fraction of changed served weights on **Qwen3-1.7B at `η = 10⁻⁶` is 0.4–0.5%** (§3 Measurements; Abstract; §1). The analytic prediction (§3) is 0.3–0.7% at `10⁻⁶` and 0.13% at `3×10⁻⁷`, scaling `≈ η/|w|`; boundary-crossing `τ ≈ 50–200` steps (§3) vs the Abstract/§1 lag statement of **50–150 steps** (both ranges as printed, by context). Muon's per-element updates are nearly uniform in magnitude, so at `η=10⁻⁶` almost none cross a boundary (§3). Under Fair Cast the changed fraction is **2–15%** per step (§9 Discussion) — the denominator for the delta-sync trade-off in §5/§6.
- Early-training freeze in accuracy terms (§3, knights-and-knaves): RTN held-out `0.12 → 0.15 → 0.22` at steps 0/9/19 vs Fair Cast `0.12 → 0.51 → 0.79`.

### 4.2 Both halves are necessary (Table 1, §5, §7.1)
Crossing export rule × trainer-forward location: the two *aligned* configurations are stable, the two *crossed* ones are not.
- **Unbiased export WITHOUT train-on-served collapses:** EF → `0.00` held-out in **4/4 long runs**; SR on Qwen3-0.6B degenerated (GSM8K `0.61 → 0.13` by step 19, token loops `\boxed{\boxed{...`; MATH → `0.002`, unterminated reasoning) with clip fraction rising in step with flipped-weight fraction and gradient norm → 0 once every GRPO group was uniformly incorrect (§5; §7.1; Table 1).
- **RTN + train-on-served ≈ RTN alone** (both downstream of the same rounding): 0.6B knights-and-knaves `0.889 vs 0.865` (train-on-served vs default), GSM8K `0.705 vs 0.742` (Table 1) — i.e. adding the second half alone changes nothing, as expected.
- SR vs EF choice: equal on knights-and-knaves and HumanEval+; EF stronger only on the 500-step Countdown run (§7.7).

### 4.3 Main endpoints — Table 2 reproduced exactly (§7.3, Table 2)
`Qwen3-1.7B + AdamW unless noted; Δ in accuracy points; mean ± s.d. when n>1.`

| Task | Model | n (RTN/FC) | Nearest | Fair Cast | Δ |
|---|---|---|---|---|---|
| Zebra puzzles | 1.7B | 3 / 4 | 0.33 ± 0.10 | 0.57 ± 0.16 | **+24** |
| Knights-and-knaves | 0.6B | 1 | 0.865 | 0.967 | **+10.2** |
| Knights-and-knaves | 1.7B | 1 | 0.959 | 0.996 | **+3.7** |
| Knights-and-knaves, Muon | 1.7B | 2 | 0.907 ± 0.016 | 0.988 ± 0.003 | **+8.2** |
| Knights-and-knaves | 4B | 1 | 0.988 | 0.992 | +0.4 |
| Nim | 1.7B | 1 | 0.570 | 0.580 | +1.0 |
| MBPP+ (held-out 224) | 1.7B | 4 | 0.595 ± 0.007 | 0.618 ± 0.017 | +2.3 |
| HumanEval+ | 1.7B | 2 | 0.613 ± 0.039 | 0.625 ± 0.013 | +1.2 |
| String manipulation | 1.7B | 1 | 0.352 | 0.363 | +1.2 |
| MATH, level 5 | 1.7B | 1 | 0.492 | 0.523 | +3.1 |
| MATH, levels 3–5 | 1.7B | 1 | 0.664 | 0.656 | **−0.8** |
| MATH, levels 3–5 | 0.6B | 3 | 0.506 ± 0.025 | 0.533 ± 0.015 | +2.7 |
| GSM8K | 0.6B | 3 | 0.713 ± 0.025 | 0.764 ± 0.024 | +5.1 |

Table 2 notes (verbatim scope): zebra = 3 RTN / 4 FC runs (seed 0 twice); MBPP+ on the 224 disjoint problems; 1.7B MATH-3–5 is a 300-step cosine run reported at its final step — at step 150 it stood at `0.727 vs 0.672` (**+5.5**, FC first) before ending −0.8 (Table 2 caption). Training reward (Fig. 6) tells the same story (§7.3).

**Author aggregate (Self-Reported):** "Across the 25 matched seed-pairs in Table 2 and §7.5, Fair Cast ends ahead by more than one point on 18, within one point on 6, and behind on 1 (list functions, which §7.5 addresses), with a mean endpoint difference of **+6.1 points**" (§7.3). Thresholds: §1 Contribution 3 defines ahead = `>1 pt`, tied = `within 1 pt`, behind = the complementary `>1 pt` loss (Abstract drops the thresholds).
**Recomputation this run (Derived, from the printed Table 2 row means):** unweighted mean of the 13 row Δs = **+4.79 pts** (median +2.7); seed-weighted by RTN-side `n` (Σn=24 slots, zebra counted ×3) = **+5.93 pts**. Neither exactly reproduces +6.1, and per-seed deltas needed to recount 18/6/1 are not printed (only row means ± s.d.). The author's 25-pair aggregate evidently uses per-seed endpoints plus §7.5 pairs (e.g. list-functions EMA arms), which the tables do not itemize — treat **+6.1 / 18-6-1 as author-reported, approximately corroborated in magnitude (+5.9 seed-weighted) but NOT exactly reconstructible from Table 2 alone** (unresolved, §6).

### 4.4 Task-by-task dynamics (§7.2, §7.5–§7.6, Figs. 5, 9)
- **Zebra (the collapse exhibit, §7.2/Fig. 5):** RTN learns normally ~20 steps (peak `0.57 ± 0.01`), then collapses on *every* seed to `0.33 ± 0.10`: steps 30–60 responses lengthen into the 2,048-token cap (held-out truncation 0.47–0.89) while training reward falls. A DAPO-style truncation penalty on RTN does **not** prevent it (final 0.45) — so the cause is not penalty structure. 3/4 Fair Cast runs end 0.62–0.70 tracking the fp32 oracle (0.69); the 4th (seed-0 repeat) held 0.53–0.63 for 130 steps then fell to 0.34 in its last 15 — hence the 4-run mean `0.57 ± 0.16` (Table 2).
- **Knights-and-knaves (§7.2):** AdamW 1.7B — FC `0.88` at step 9, `≈0.97` by step 40; RTN needs ~40 more steps and ends −3.7 pts. Muon 1.7B — FC leads at **every one of 15 checkpoints on both seeds** (`0.988 ± 0.003 vs 0.907 ± 0.016`); 0.6B gain +10.2 (larger weights vs updates ⇒ deeper dead zone); 4B both at ceiling (`0.992 vs 0.988`, +0.4).
- **Nim (delay, not destination, §7.2):** both exports ~double response length and gain ~38 pts from step 0; FC leads by 10–30 pts through step 100, peaks `0.736 vs 0.596`, then converges (`0.580 vs 0.570` at step 150; Table 2 Δ=+1.0 hides the mid-training lead).
- **List functions — where removing the lag hurts (§7.5/Fig. 9):** FC-no-lag commits to answer-only outputs by step 29 (median 13 characters, every sample a bare `\boxed{...}`) and plateaus at **0.523**; RTN keeps ~600-token derivations and reaches **0.668**. FC + EMA export `α=0.05` reaches **0.707 / 0.709** (two seeds, above RTN); `α=0.01` gives 0.666 (≈RTN). This is the single "behind" pair in the 18/6/1 count.
- **Transfer (§7.6, Self-Reported, avg@16, temp 1, 8,192 tok, 1.7B MATH-trained checkpoints):** cosine-schedule pair — AIME24 `0.204 vs 0.152`, AMC23 `0.548 vs 0.495`, MATH-500 `0.790 vs 0.754`, GSM8K `0.83` both. Level-5 pair: within noise (AIME24 `0.163 vs 0.165`; 30 problems, SE 0.03–0.04/cell). Conclusion as printed: transfer ≥ RTN, no GSM8K forgetting either way.
- **Hidden-ratio magnitudes (§4, Fig. 4c):** Qwen3-1.7B @ `η=10⁻⁶` — visible `|log ρ_loss| ≈ 0.01` entire run; hidden `|log ρ|` grows `≈0 → 0.10–0.16` (MATH), `≈0.45` (knights-and-knaves) under RTN; under FC the same quantity stays `≈0.01`.

### 4.5 Checkpoint ≠ model, and which exports inherit the drift (§7.4, Fig. 8, Table 3)
Under RTN, evaluating the fp32 master vs its own served export on the same held-out set: gaps up to **50 pts** on HumanEval+ (served 59.8 vs master 9.1 at step 99) and 20–30 pts on MBPP+; non-monotone (residual flushes at boundary crossings). Across 9 RTN runs with master evals, **5 show a gap ≥12 pts at some checkpoint, 2 at the final one**. Under Fair Cast, master and export agree **within 3 pts at every checkpoint across 12 runs** (§7.4).

Table 3 — same saved fp32 master, four export formats, greedy decoding, accuracy % (§7.4):

| Arm | bf16 | fp16 | FP8 via bf16 | FP8 via fp16 |
|---|---|---|---|---|
| HumanEval+, RTN-trained | 58.5 | **16.5** | 60.4 | 28.1 |
| Countdown (500 steps), RTN-trained | 21.9 | 10.2 | 20.3 | 10.2 |
| HumanEval+, Fair Cast | 64.6 | 62.2 | 61.0 | 61.0 |

Rule (§7.4): any format **at or coarser than bf16** discards the same residual the sampler never saw and reproduces the training score; any format **finer than bf16** (fp16, fp32/tf32 eval, continued training, quantization calibrated from fp16) inherits it — a pipeline can ship a model **30–40 pts worse** than its training curve with no signal. The fp16 export of the HumanEval+ RTN master averaged 1,679-token responses vs 344 for bf16 (§7.4).

### 4.6 Ablations & controls (§7.7) — what was tested vs merely listed
- **SR vs EF:** equal on knights-and-knaves/HumanEval+; EF stronger only on 500-step Countdown (§7.7).
- **Composes with TIS:** TIS corrects version lag, Fair Cast rounding lag; effects additive (§7.7; §9).
- **FP16 sampler (Qi [3]):** shrinks the dead zone **eightfold** but does not remove it, and "adds overflow risk" (§7.7). No FP16-sampler endpoint/table is printed — the 8× figure is the analytic fp16-vs-bf16 significand ratio (10-bit vs 7-bit), stated without a learning curve in this primary. Distinct from the Table 3 post-hoc fp16 *export* failure above.
- **Raising RTN LR:** closes part of the speed gap, but at `3×10⁻⁶` and `10⁻⁵` produced **two MATH collapses** (§7.7).
- **Truncation penalty (DAPO-style):** RTN zebra final 0.45 vs 0.33 unpenalized — mitigates, does not prevent (§7.2).
- **Other models:** OLMoE-1B-7B and Qwen2.5-1.5B-Instruct (MATH, 128 problems) — within noise, Fair Cast never worse; **no numeric endpoints printed** (§7.7).
- **Listed but unreported (§6 arms):** IcePop-mask arm, lag-2/lag-8 arms — named as controls; no numeric results in the text (NOT STATED beyond the §7.7 TIS sentence).
- **Cost (§5, §7.7):** H100, Qwen3-1.7B (1.72B params), mean of 10 full exports — RTN **4.3 ms**, SR bit-kernel **21.7 ms**, EF **37.2 ms** (+6.9 GB fp32 residual), naive 7-op SR kernel 136.6 ms; vs 31–130 s/optimizer step (Abstract rounds SR/EF to 22–38 ms). Wall-clock/step identical where output lengths match (knights-and-knaves reported pair 56.2 vs 56.0 s); FLOPs identical by construction (§7.7).

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** **Yes — exactly the Stage-2 range:** Qwen3-0.6B, 1.7B, 4B (§6, Table 2), AdamW and Muon, 150-step runs of 192 rollouts/step (§6/App. A). Rollout-token upper bound per 150-step run ≈ `150 × 192 × 2,048 ≈ 59M` tokens at the cap (**Derived** multiplication of §6/App. A settings; actual tokens lower with early EOS — total NOT STATED). Plus OLMoE-1B-7B / Qwen2.5-1.5B-Instruct within-noise ablation (§7.7). **Not tested:** >4B (authors' stated limit, §9), any ≤0.6B/100M model, any pretraining run.
- **Expected Behavior at 100M–150M (Stage 1) and 0.6B–4B (Stage 2):**
  - Stage 2 (0.6B–4B, full-param RL, bf16 sampler, `η ~ 10⁻⁶`): the paper's regime verbatim — expect RTN lag of tens–hundreds of steps and Fair Cast gains concentrated on long-rollout tasks (§7.3). At ceiling (4B knights-and-knaves +0.4) or on short-answer tasks, expect ≈no difference (§7.3).
  - Stage 1 from-scratch pretraining: **Derived (untested)** — the mechanism requires a separate sampler fed by periodic bf16 export of an fp32 master at small `η`; single-process bf16-autocast pretraining at pretrain LRs does not instantiate the θ→q export loop studied here, so no Stage-1 gain is claimed. The transferable Stage-1 lessons are (a) never treat the fp32 checkpoint as the bf16-deployed model (§7.4), and (b) any later low-LR fine-tune/QAT stage with a bf16 generation export re-enters the dead zone (§3 scaling `≈ η/|w|`; cf. the ternary-QAT observation the authors cite at [26], §8).
  - LoRA-served adapters: authors predict separately served LoRA adapters "would largely escape" the dead zone, because LoRA's optimal RL LR is consistently ~10× FullFT's and RL needs O(1) bits/episode ([14], §8) — **Derived/author-inference, not tested here**.
- **KV-Cache, Host RAM & Peak VRAM Impact:** **Zero inference change** — the served model remains the same bf16 Qwen3; no architecture, KV/token, or tok/s change is introduced (FLOPs identical by construction, §7.7; exact KV B/token NOT STATED in this primary — do not import numbers from other Qwen3 dossiers as this paper's claim). Training-side memory: **SR adds no per-parameter tensor** (random bits generated in-kernel, §5) — student-default choice. **EF adds one fp32 residual per parameter: 6.9 GB at 1.7B** (§5/§7.7) ⇒ **Derived** linear scaling `4 B/param`: 0.6B→2.4 GB, 1.7B→6.9 GB (matches), 4B→16.0 GB. On a 4GB-VRAM laptop EF is therefore infeasible on-device at ≥1B without host offload, whose per-export transfer cost is NOT STATED (H100 timings are device-resident). SR export time scaled **Derived** (linear in params from §7.7's 21.7 ms/1.72B): 0.6B ≈ 7.6 ms, 1.5B ≈ 18.9 ms, 4B ≈ 50.5 ms — **Derived extrapolations of an H100 measurement; timing on GTX 1650 Ti-class hardware is NOT STATED** (kernel availability/timing at student scale unresolved, §6). As a share of step time (Derived from §7.7's 31–130 s/step): SR ≈ 0.017–0.07%, EF ≈ 0.03–0.12% at 1.7B.
- **Verbosity & Wall-Clock Reality:** No inference tok/s gain is claimed or possible (same bf16 weights/kernels). Training wall-clock changes only *via policy length*: Fair Cast prevents the RTN zebra length-collapse into the token cap (truncation 0.47–0.89, §7.2), which removes wasted rollout tokens, while the authors note step-time differences on list-functions/Countdown "reflect policy length" (§7.7) — i.e. verbosity is an *outcome* the fix can stabilize in either direction (FC-no-lag on list-functions collapses to 13-char answers, §7.5: shorter, faster, and worse). Delta-sync interaction: Fair Cast flips 2–15% of weights/step vs RTN's 0.4–0.5%, so a delta-sync scheme shipping only changed elements ([25]) compresses **5–30× less** — still ≪ full model (§9).

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **Half-implementation collapse (the #1 gotcha, Table 1/§7.1):** unbiased export *without* train-on-served is worse than doing nothing (EF 0.00 in 4/4 long runs; SR GSM8K→0.13, MATH→0.002 on 0.6B). The rounding perturbation then enters the visible ratio (3) as noise the loss cannot attribute. Do not ship "SR export only."
- **Removing the implicit regularizer (§7.5):** RTN's lag is an uncontrolled low-pass filter — sometimes load-bearing. On list-functions, lag-free Fair Cast loses −14.5 pts to RTN (0.523 vs 0.668) and needs explicit EMA lag (`α=0.05`, +3.9/+4.1 over RTN). Authors: "We have not characterized in advance which tasks need the explicit lag" (§9) — so EMA-α is a per-task knob to validate, not a default.
- **When it doesn't matter (§5, §7.3, §7.7):** (i) LR large enough that updates clear the dead zone unaided — Fair Cast is "inert" (§5); (ii) short-answer tasks and near-ceiling configs "learn the same policy at the same speed" (§7.3; 4B knights-and-knaves +0.4); (iii) MATH-3–5 @1.7B endpoint actually favors RTN (−0.8) despite a +5.5 lead at step 150 (Table 2 caption) — endpoint/step-budget choice flips the sign; (iv) OLMoE-1B-7B / Qwen2.5-1.5B-Instruct MATH within noise (§7.7).
- **Statistical thinness (§9 Limitations, verbatim scope):** ≤4B models, one shared implementation, several single-seed configs; endpoint SE ≈ **3 pts at 512 problems, 6 pts at 128** — so most Table 2 deltas of +1–3 pts (MBPP+ +2.3, HumanEval+ +1.2, MATH-L5 +3.1) are **not individually significant** on their own; only the aggregate pattern (and zebra/K&K-Muon) carries weight. Prompt sequence is fixed across seeds (§6), so seed-pair spread understates data-order variance. Per-seed deltas behind the 18/6/1/+6.1 aggregate are not printed (Derived recomputation in §4.3 lands at +5.93 seed-weighted — close, not exact).
- **Post-hoc export trap (§7.4/Table 3):** training with RTN then deploying fp16, FP8-via-fp16, fp32-eval, or resuming from the fp32 master can silently cost 30–50 pts. Conversely, shipping **bf16 or FP8-calibrated-on-bf16** reproduces the training score (§9 "What to change in practice"). This is a deployment-audit failure mode, not a training-curve failure.
- **Cheaper-looking alternatives that fail (§7.2/§7.7/§8):** DAPO truncation penalty (zebra still collapses, 0.45); LR raise (2 MATH collapses at `3×10⁻⁶`/`10⁻⁵`); FP16 sampler (8× smaller dead zone, not zero, overflow risk — and still inherits §7.4's trap if training was RTN-bf16); bf16-autocast trainer-agreement (visible ratio →1, hidden unchanged, §8); TIS/IcePop/rounding-location alignment (downstream of the same export, §8).
- **Unresolved this run:** (1) exact reconstruction of +6.1 pts / 18-6-1 from printed tables (per-seed endpoints NOT STATED); (2) SR bit-kernel timing/availability on student GPUs (GTX 1650 Ti SM75) — only H100 measured (§7.7); (3) repo code `github.com/andrewgcodes/faircast` linked p.1 but not fetched/inspected — kernel semantics taken from §5 text only, and whether the released repo still matches v1 text is unverified; (4) figure-internal curve values (Figs. 1, 4b/4c, 5, 7, 9) beyond caption/text-quoted numbers are NOT STATED here; (5) FP16-sampler and IcePop/lag-2/lag-8 control endpoints (§6 arms) have no printed numbers; (6) EF host-offload cost and >4B behavior NOT STATED (§9 limit).

## 7. Interactions & Conflicts With Other Pillars
- **ScaleRL FP32 logits (P29) — distinct layer, complementary:** P29's FP32-precision fix (generator+trainer at the LM head/logits; forward-ablation asymptote `A 0.520→0.610`, negligible inside combined ScaleRL) concerns *logit computation precision given the weights*, whereas Fair Cast concerns *which bf16 weights exist to compute with* (θ→q export). They compose in principle — FP32 logits cannot resurrect updates the export discarded, and unbiased export does not fix head-kernel mismatch — but **composition is NOT STATED/tested in either primary**. Note the tension (**Derived**): P29's recipe uses constant LR `5×10⁻⁷` (P29 App. A.3), deeper in the §3 dead zone (`0.13%` changed at `3×10⁻⁷`) than P34's `10⁻⁶` — if a ScaleRL-style stack serves bf16 RTN rollouts, P34 predicts a larger hidden lag; P29 does not state its weight-export rule, so this is a testable hypothesis, not a finding.
- **Qi FP16 switch (REF R64, `arXiv:2510.26788`) — lineage root, partially superseded:** P34 §7.7 credits the FP16 sampler with an 8× smaller dead zone + overflow risk and §8/§9 classify "FP16 throughout" with the trainer-agreement remedies. Fair Cast's claim to supersede: it removes the systematic withholding at bf16 (no overflow/range change, no fp16 serving needed). But Table 3 adds the symmetric warning Qi-lineage users must heed: fp16 *deployment of an RTN-bf16-trained master* is the worst cell in the table (16.5 vs 58.5) — FP16 helps only if used *throughout training*, never as a post-hoc upgrade.
- **TIS / IcePop / PPO clipping (visible-ratio stack):** correct kernel/version mismatch downstream of the export (§2 Eq. 3, §8); Fair Cast composes additively with TIS (§7.7). IcePop masking is listed as a control arm (§6) with no printed result.
- **Loss-level Stage-2 methods (Dr. GRPO P32, SAPO P30, SSPO P31, CISPO/GSPO, ALP P33):** orthogonal axes (advantage normalization / surrogate gating / length reward). P34's own loss is plain GRPO-style clipped PG (group 8, clip 0.2, App. A) — no interaction with any of them is stated or tested in this primary; composition is plausible (**problem-level Derived assessment**, untested).
- **Optimizers (Pillar 4, Muon lineage P18–P20):** Muon is the worst case for RTN (near-uniform per-element updates, almost none cross `u/2` at `10⁻⁶`, §3) and shows the cleanest FC win (`+8.2`, leads all 15 checkpoints ×2 seeds, §7.2). Any NorMuon/Polar-Express/Muon Stage-2 RL run with a bf16 sampler inherits the same exposure — Fair Cast is optimizer-agnostic (export-side only, §5).
- **Delta weight sync / sparse transfer ([25], §9):** direct trade-off — FC's 2–15% flip rate vs RTN's ~1%-class sparsity (delta-sync ships "only the changed 1%… with zero approximation", §1/§8) costs 5–30× compression of the sync payload. Not a conflict in correctness; a bandwidth budget item for co-located vs networked sampler topologies (P34's own stack is single-H100 sleep-mode, lag 1, §6 — delta compression value there is NOT STATED).
- **OPD/QAT echoes (§8, prior-work observations, not this paper's experiments):** multi-teacher OPD [27] — 97% of fp32 master weights move while only 7–11% of bf16 images do; ternary QAT fine-tuning [26] — bf16 export reverts most low-LR gains, SR/compensated writes recover them. Both suggest the dead zone bites Stage-2 OPD/student fine-tunes identically; neither is evidence *from* P34's RL experiments.
- **Checkpointing/eval hygiene (cross-pillar):** "Evaluate the served copy, not the fp32 checkpoint" (§9). Any Pillar-5 model-card score or Pillar-7 deployment number quoted from an fp32 master trained under RTN export is suspect by up to 50 pts (Table 3) until the export format is stated.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict: Stage 2 Core Method — adopt as the default weight-export rule for full-parameter RL (and any low-LR fine-tune/OPD) served from a separate bf16 sampler.** It is the rare zero-hyperparameter, ~0.02–0.1%-overhead (**Derived** share, §5) change with 0.6B–4B evidence across AdamW+Muon and logic/math/code/game tasks (Table 2). Not a Stage-1 pretraining default (no pretraining run; mechanism needs the sampler-export loop) — Stage 1 adopts only its checkpoint-eval lesson.
- **Implementation spec (from §5/App. A, verbatim semantics):**
  1. At the trainer→sampler export call, replace RTN with `sr_cast_bf16` (default: add 16 uniform random bits to the fp32 pattern, truncate) — or `ef_cast_bf16` (+1 fp32 residual tensor) only where its Countdown-class determinism matters and VRAM allows (§5, §7.7).
  2. **In the same change**, compute the loss forward on the served `q` (parameter substitution; or storage-write/restore if using activation checkpointing for exactness), gradients to `θ` via STE (§5). Shipping (1) without (2) is a known collapse (§7.1) — gate it with a smoke run.
  3. Keep TIS/version-lag corrections on top if present — additive, §7.7. Keep serving bf16 (or FP8 calibrated on bf16); **never** deploy fp16/FP8-via-fp16/resume-train from an RTN-trained fp32 master without re-evaluation (§7.4, §9).
  4. Log the hidden ratio `|log πθ/πq|` (Eq. 4) and per-step changed-weight fraction as training diagnostics (target ≈0.01 and 2–15% respectively, §4/§9) — the visible ratio alone is a blind instrument.
  5. If a task shows early-commitment/short-circuit behavior under FC (list-functions pattern), restore lag *explicitly* with EMA export `α ∈ {0.05, 0.01}` and tune it as a named hyperparameter (§7.5) — do not revert to RTN to get smoothing accidentally.
- **Student-scale plan (Derived, to validate locally):** SR first (no extra memory; ≈8–19 ms/export at 0.6–1.5B by linear extrapolation of the H100 figure — measure on target hardware before quoting). EF only with host-offloaded residual + measured transfer cost, or not at all under 4GB VRAM. Re-verify on one 0.6B log/table task (knights-and-knaves-class, where P34's effect is +10.2 pts and single-step isolation is cleanest, Fig. 4a) with per-seed endpoints published — precisely the artifact P34's aggregate tables omit (§4.3).
