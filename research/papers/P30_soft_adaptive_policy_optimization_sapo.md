# P30 Soft Adaptive Policy Optimization (SAPO)
- **Source Type:** Primary Paper
- **Authors / Lab / Origin:** Chang Gao*, Chujie Zheng, Xiong-Hui Chen, Kai Dang, Shixuan Liu, Bowen Yu*, An Yang*, Shuai Bai, Jingren Zhou, Junyang Lin | Qwen Team, Alibaba Inc. | China | Nov 2025 (`arXiv:2511.20347v2 [cs.LG] 1 Dec 2025`, PDF p.1 footer; PDF header dated 2025-12-02)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2511.20347 | https://arxiv.org/pdf/2511.20347 | https://arxiv.org/html/2511.20347 | `research/pdfs/P30_2511.20347_sapo.pdf` (905,224 B, 9 pp.) | HTML `research/pdfs/P30_2511.20347_sapo.html` (207,345 B) | extracted text `research/pdfs/P30_extracted.txt`
- **Pillar(s):** Pillar 6 (Primary — modern reasoning RL / post-training)
- **Project Stage Relevance:** Stage 2 (Tiny Specialist, 0.6B–4B) as a candidate drop-in replacement for the GRPO/GSPO surrogate objective — unproven at that scale in this primary (§5); Stage 1 (100M–150M from scratch) not applicable directly (RL fine-tuning method on already cold-start/instruct-tuned checkpoints, §5.1–5.2), transferable only as a loss-design hypothesis for any later RL phase
- **Recency & Supersession Check:** Current Dec 2026 candidate in the group-RL lineage. On the authors' evidence it supersedes GSPO (manifest R60, REF_ONLY: "superseded by SAPO KEEP") and outperforms GRPO-R2 (GRPO + routing replay), but **neither claim is independently verified** and the primary contains **no results tables** — all evidence is Figures 1–6 (§4). Not compared against SSPO (P31) or ScaleRL (P29) anywhere in the primary (§7). No code link is stated in the primary (no GitHub/HF URL in extracted text).
- **Verification Status:** Full Text Verified (9-page PDF extracted via pypdf and read §§1–6 + Eqs. 1–24 + Figs. 1–6; HTML curl-fetched and cross-checked against PDF equations/text). All benchmark/training numbers **Self-Reported** (Qwen Team author-run; no independent replication cited). Figure-only values are tagged **Figure-read (Derived, ±~0.005–0.01)**; items absent from the primary are tagged NOT STATED.

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** SAPO replaces the hard clipping band of GRPO (per-token) and GSPO (per-sequence) with a smooth sigmoid gate on the importance ratio, `f(r)=σ(τ(r−1))·4/τ` (Eq. 6), whose gradient weight `w=4p(1−p)=sech²(τ(r−1)/2)` peaks at exactly 1 on-policy and decays continuously (Eq. 8). Because the gate is token-level but concentrates to a sequence-level gate under mild conditions (Eqs. 21–23), SAPO claims GSPO's sequence coherence without GSPO's failure mode — a few off-policy tokens pushing the sequence ratio outside the hard band and zeroing the gradient of every near-on-policy token in that sequence (Abstract; §3, p.3; §4.1). In the authors' runs the GSPO and GRPO-R2 baselines collapse early while SAPO keeps improving (§5, Figs. 4–6, Self-Reported).
- **Why an ML Researcher Cares:** It is a two-hyperparameter, loss-only change (`τpos=1.0, τneg=1.05`, §5.1) to the exact GRPO/GSPO machinery a tiny-RL stack already has — same group advantage (Eq. 2), same ratios, no extra model, no routing replay (§5.1) — yet it changes *which sequences contribute any gradient at all*. That is the sample-efficiency question for a student budget: hard clipping silently discards whole sequences; a soft gate keeps attenuated signal instead.
- **Supersedes / Competes With:** GSPO (Zheng et al. 2025, manifest R60 REF_ONLY) — SAPO reduces to a GSPO-like *soft*-gated sequence update under assumptions (A1)–(A2) (Eq. 23) and beats it in Figs. 4/6 (Self-Reported, figure-only). GRPO (manifest X39 REJECT as Stage-2 default) — beaten only in its routing-replay form GRPO-R2, not vanilla GRPO, and only before/at collapse points (§4.1 caveat). **Competes unresolved with SSPO/P31 and ScaleRL/P29** — no head-to-head in this primary (§7).

## 2. First-Principles Mechanism (Zero Buzzword Soup)
- **Baseline failure 1 — token-ratio variance (Abstract, §1):** Token-level importance ratios `ri,t` have high variance, worsened in MoE models by expert-routing heterogeneity and by long responses. GRPO's hard clip (Eq. 1, gate Eq. 24) is all-or-nothing: inside `[1−ε, 1+ε]` the gradient is the unclipped gradient; outside it is exactly zero. Tight ε starves the batch of valid samples; loose ε admits noisy off-policy gradients (§1).
- **Baseline failure 2 — GSPO kills the whole sequence for a few tokens (Abstract; §3 p.3; §4.1):** GSPO clips the *length-normalized sequence ratio* `si` (Eq. 4, geometric mean of token ratios). Its per-token gating function is literally token-invariant within a sequence (Eq. 14, §4: "GSPO's `fi,t` is token-invariant"). The authors' quantified-in-words problem: "when a few off-policy tokens push `si` beyond GSPO's hard band, GSPO suppresses gradients for the many near-on-policy tokens in that sequence, hurting sample efficiency" (§3). **Quantification honesty:** the primary never states a percentage of sequences/tokens zeroed by GSPO's band. The only quantitative handles it gives are (i) the gate bound `Di ≤ τ²/4·Vari` (Eq. 21) under (A1)–(A2), and (ii) the empirical dispersion stats — per-sequence log-ratio variance `Vari` typically `<0.02` (MoE) / `<0.006` (dense, axis ranges, Figs. 2–3) over `>10⁵` sequences and `10⁹` tokens (§4.1). Any "% of tokens wasted" number would be fabricated; §6 flags this.
- **Failure the fix must avoid — negative-token diffusion (Eq. 9, §3 "Why Different Temperatures"):** Differentiating `log πθ(sampled token)·Â` w.r.t. logits gives `(1−π(sampled))·Â` on the sampled token and `−π(v)·Â` on every unsampled token `v` (Eq. 9). A positive advantage raises one logit and lowers the rest; a negative advantage raises *many* logits — in a vocabulary of "often hundreds of thousands of tokens" with few desirable actions per state, negative gradients diffuse to numerous irrelevant tokens and destabilize, especially off-policy. Hence `τneg > τpos`: larger τ decays faster away from `r=1`, so negative-token gradients are attenuated sooner (Abstract; §1–2).
- **Why the soft gate is coherent anyway (Eqs. 16–23):** `f′SAPO = sech²(τ(r−1)/2)` (Eq. 16). Under (A1) small-step (`ri,t≈1`, so `r−1≈log r`) and (A2) low intra-sequence dispersion (`Vari` small), the average token gate Taylor-concentrates to the sequence gate `gτ(log si)=sech²(τ/2·log si)` with uniform error bound `Di ≤ τ²/4·Vari` (Eqs. 17–21); the SAPO gradient then equals a GSPO-shaped sequence update with a smooth gate (Eq. 23). When (A1)/(A2) fail (heterogeneous/outlier tokens), SAPO falls back to per-token gating and down-weights only offenders (§4.1 "Advantages over GSPO" (2)).

## 3. Exact Method, Math & Implementation Spec

### 3.1 GRPO baseline (token-level hard clip), §2 Eqs. 1–2
Notation: query `q∼𝒟`, group of `G` responses `{yi}` sampled from behavior policy `πθold`, rewards `{Ri}`, token ratio `ri,t(θ)=πθ(yi,t|q,yi,<t)/πθold(yi,t|q,yi,<t)`, shared group-normalized advantage `Âi,t=Âi=(Ri−mean{Rj})/std{Rj}` (Eq. 2).
```
JGRPO(θ) = E[ 1/G Σi 1/|yi| Σt min( ri,t(θ)·Âi,t , clip(ri,t(θ),1−ε,1+ε)·Âi,t ) ]        (1)
```

### 3.2 GSPO baseline (sequence-level hard clip), §2 Eqs. 3–4
```
JGSPO(θ) = E[ 1/G Σi min( si(θ)·Âi , clip(si(θ),1−ε,1+ε)·Âi ) ]                            (3)
si(θ) = ( πθ(yi|q)/πθold(yi|q) )^(1/|yi|) = exp( 1/|yi| Σt log ri,t(θ) )                    (4)
```
`si` is the geometric mean of token ratios; length normalization "reduces variance and places it on a consistent numerical scale across responses" (§2). In the unified view (§4, Eq. 11) GSPO is reparameterized tokenwise via a stop-gradient sequence ratio `si,t = sg[si]·πθ(token)/sg[πθ(token)]`, giving the token-invariant hard gate (Eq. 14): `min(si,t,1+ε)` if `Âi>0`, `max(si,t,1−ε)` if `Âi≤0`. GRPO's gate is the same form on `ri,t` (Eq. 13) and its derivative is the binary 1/0 trust region (Eq. 24) — the object SAPO replaces.

### 3.3 SAPO objective and gate, §3 Eqs. 5–8 (the drop-in)
```
J(θ) = E[ 1/G Σi 1/|yi| Σt fi,t(ri,t(θ)) · Âi,t ]                                            (5)
fi,t(x) = σ(τi,t·(x−1)) · 4/τi,t ,   σ(x)=1/(1+e^-x)                                       (6)
τi,t = τpos if Âi,t > 0 else τneg
∇θJ = E[ 1/G Σi 1/|yi| Σt wi,t(θ)·ri,t(θ)·∇θlogπθ(yi,t|q,yi,<t)·Âi,t ]                    (7)
wi,t(θ) = 4·pi,t(1−pi,t) = sech²( τi,t/2 · (ri,t−1) ),  pi,t = σ(τi,t(ri,t−1))              (8)
```
Verified properties (§3 text under Eq. 8; Fig. 1): `wi,t` peaks at `ri,t=1` with value exactly 1 **for any τ** (the `4/τ` factor exists precisely to make the on-policy gradient equal the unclipped `ri,t·Âi,t`); it decays smoothly, ~exponentially in `|ri,t−1|`. Objective asymptotes (positive advantage, Fig. 1 left): `fi,t→4/τ` as `r→∞` (τ=1→4, τ=2→2, τ=3→4/3) and `→0` as `r→0`. Unified-surrogate equivalence (§4, Eqs. 10–15): SAPO/GRPO differ only in `fi,t`; gradient `f′i,t·ri,t·∇logπ·Âi` (Eq. 15).

Gate weights (**Derived**, Eq. 8; matches Fig. 1 right panel at τ=1/2/3, ε=1.0 illustration only):

| τ | r=0 | r=0.5 | r=0.8 | r=1.0 | r=1.2 | r=1.5 | r=2.0 | r=3.0 | r=5.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 0.786 | 0.940 | 0.990 | 1.000 | 0.990 | 0.940 | 0.786 | 0.420 | 0.071 |
| 1.05 | 0.768 | 0.934 | 0.989 | 1.000 | 0.989 | 0.934 | 0.768 | 0.389 | 0.058 |
| 2.00 | 0.420 | 0.786 | 0.961 | 1.000 | 0.961 | 0.786 | 0.420 | 0.071 | 0.001 |
| 3.00 | 0.181 | 0.597 | 0.915 | 1.000 | 0.915 | 0.597 | 0.181 | 0.010 | 0.000 |

Note the asymmetry is *small near on-policy* (τ=1.05 vs 1.00 differ by ≤0.03 in `w` for `r∈[0.5,2]`) and grows only far off-policy — yet §5.1/Fig. 5 shows it decides collapse vs survival (§4.2). Do not "fix" τpos/τneg to a large ratio on intuition; the paper trains only τ≈1 (τ=2/3 appear solely in Fig. 1's illustrative curves).

### 3.4 SAPO→GSPO reduction and its empirical check, §4.1 Eqs. 16–23, Figs. 2–3
- (A1) `ri,t≈1 ⇒ log ri,t≈ri,t−1`; (A2) `Vari := 1/|yi|Σt(zi,t−µi)²` small, `zi,t=log ri,t`, `µi=log si` (§4.1).
- Bound: `Di(θ)=|avg token gate − gτi(µi)| ≤ τi²/4 · Vari(θ)` (Eq. 21, from `sup|g″τ|=τ²/2`, Eq. 20). **Derived at τ=1:** MoE `Vari<0.02 ⇒ Di≤0.005`; dense `Vari<0.006 ⇒ Di≤0.0015` — i.e. the average token gate matches the sequence gate to <0.5% in the typical case the authors measure.
- Check (§4.1, Figs. 2–3): statistics over `>10⁵` sequences / `10⁹` tokens from off-policy mini-batches; MoE = cold-start **Qwen3-30B-A3B**, dense = cold-start **Qwen3-4B**. Token ratios sharply concentrated at 1 (Fig. 2 x-range 0.6–1.4; Fig. 3 x-range 0.8–1.2); `Vari` wider for MoE (routing heterogeneity), tighter for dense. Conclusion stated by authors: (A1)–(A2) hold "in the majority of cases, especially for dense architectures" (§4.1) — relevant to Stage-2 tiny dense models (§5).

### 3.5 Dataflow (loss-only change)
```
rollout yi ~ πθold (group G, rewards Ri)
  → Âi = (Ri−mean)/std                      (2)   [unchanged from GRPO/GSPO]
  → ri,t = πθ/πθold per token               (2)   [already computed for GRPO]
  → τi,t = τpos if Âi>0 else τneg           (6)
  → fi,t = σ(τi,t(ri,t−1))·4/τi,t           (6)   [replaces min/clip surrogate]
  → J = mean_i mean_t fi,t·Âi ;  ∇J via w=sech²(τ(ri,t−1)/2)   (5)(7)(8)
```
No sequence ratio `si` needs to be formed for the SAPO loss itself (it appears only in the §4.1 analysis); no extra forward pass, reference model, or replay buffer is introduced (Eqs. 5–8; §5.1 routing-replay remark).

### 3.6 Exact training hypers stated in the primary (§5) — and NOT STATED
| Knob | Value (primary) |
|---|---|
| Gate temps (all trained SAPO runs) | **`τpos=1.0`, `τneg=1.05`** (§5.1, Eq. 6) |
| Temp ablation (§5.1, Fig. 5) | three configs only: `1.05>1.0`, `1.0=1.0`, `0.95<1.0` (`τneg` vs `τpos=1.0`) |
| Mini-batches / rollout batch | controlled: rollout batch split into **4 mini-batches**; Qwen3-VL: **large batch split into 2 mini-batches**, fixed per-task sampling ratio per batch (§5.1, §5.2; ratio value NOT STATED) |
| Baselines | GSPO and **GRPO-R2 = GRPO + routing replay**, "using the same hyperparameter configurations as in Zheng et al. (2025)" (§5.1) — ε, LR etc. inherited, not restated |
| Validation protocol | controlled: avg Pass@1 over **16 samples** (AIME25/HMMT25/BeyondAIME, §5.1); VL: AIME25 Pass@1×32, LiveCodeBench v6 Pass@1×8, ZebraLogic, MathVision (§5.2) |
| ε (clip, baselines), LR, optimizer, G, epochs/steps budget, rollout temp, max len, reward def., hardware, dtype, seeds | **NOT STATED** anywhere in the 9-page primary — do not cite values for these runs |

## 4. Verified Empirical Evidence & Ablations
**There are no tables in this paper.** Every number below is **Self-Reported** and **Figure-read (Derived)** from Figs. 4–6 axis scales (±~0.005–0.01); treat the second decimal as approximate. Training curves are plotted against gradient steps, not wall-clock.

### 4.1 Controlled experiment (Fig. 4, §5.1) — cold-start Qwen3-30B-A3B-Base, math RL
Final plotted points (SAPO survives to ~1,825 steps; GSPO/GSPO curves end at collapse ~1,525; GRPO-R2 collapses ~1,400):

| Metric (Fig. 4 panel) | SAPO (final, ~1825 steps) | GSPO (final, ~1525) | GRPO-R2 (end, ~1425) |
|---|---:|---:|---:|
| Training reward | ~0.815 | ~0.675 (falling) | collapsed 0.80→~0.43 |
| AIME25 Pass@1 | ~0.814 | ~0.772 | ~0.752 (peak ~0.806 @ ~1350) |
| HMMT25 Pass@1 | ~0.637 | ~0.585 | ~0.549 (peak ~0.627 @ ~1300) |
| BeyondAIME Pass@1 | ~0.581 | ~0.523 | ~0.500 |

Authors' claim (§5.1): SAPO "consistently improves … higher stability and stronger final performance"; GSPO and GRPO-R2 show "early-stage training collapse"; SAPO "does not rely on routing replay" (Fig. 4 caption; §5.1). **Reading caveat (Derived from the same curves):** at matched steps *before* collapse (~1,250–1,400) the three methods are close and GRPO-R2 transiently leads on HMMT25 (~0.627 vs SAPO ~0.61) and ties on AIME25 (~0.80) — SAPO's final margin is substantially a *survival* margin (it is the only curve still training at 1,825 steps). §1/§2 state this honestly: "While all methods may ultimately exhibit signs of instability, SAPO sustains coherent learning for a longer duration" (p.2).

### 4.2 Temperature ablation (Fig. 5, §5.1) — the load-bearing ablation
Same Qwen3-30B-A3B-Base cold-start; only `τneg` varies (`τpos=1.0` fixed):
- **`τneg=1.05` (blue):** stable to ~1,825 steps (identical setting to Fig. 4 SAPO; finals ≈ §4.1 SAPO column).
- **`τneg=τpos=1.0` (orange):** tracks SAPO until ~1,400 steps (training reward even peaks higher, ~0.835 @ ~1,350), then collapses by ~1,525 steps (train reward →~0.575; HMMT25 0.642→~0.548; BeyondAIME →~0.498; AIME25 →~0.694).
- **`τneg=0.95<τpos` (green):** collapses earliest, by ~975 steps (train reward ~0.76→~0.637 falling; HMMT25 peak ~0.59 @ ~750 →~0.556; BeyondAIME ~0.548 @ ~850 →~0.499; AIME25 peak ~0.797 @ ~850 →~0.767; values Figure-read).

Authors' conclusion (§5.1): most stable at `τneg>τpos`, most unstable at `τneg<τpos`; "gradients associated with negative tokens contribute more strongly to training instability." A ±0.05 change in `τneg` (5%) flips survival — sensitivity this sharp, on a single seed/model (no variance reported), is a gotcha (§6), not a robustly swept optimum.

### 4.3 Qwen3-VL experiment (Fig. 6, §5.2) — the only named VL training run
All three algos from a preliminary cold-start **Qwen3-VL-30B-A3B** checkpoint; 500 gradient steps plotted; tasks = math/coding/logical reasoning, text+multimodal (AIME25, LiveCodeBench v6, ZebraLogic, MathVision; per-benchmark curves NOT shown — only training reward + one aggregated validation score):

| Fig. 6 panel (@500 steps) | SAPO | GSPO | GRPO-R2 |
|---|---:|---:|---:|
| Training reward | ~0.670 | ~0.655 | ~0.667 |
| Aggregated validation | ~0.757 | ~0.749 | ~0.749 |

§5.2 claim: SAPO "achieves steady performance gains throughout training and outperforms both baselines under equal compute budgets"; no collapse of any method occurs within 500 steps in Fig. 6 — the VL margin (~+0.008 aggregated, Figure-read) is far smaller than the controlled-experiment survival margin. **Model-size honesty (critical):** §5.2/Abstract/Conclusion assert SAPO was used to train "the Qwen3-VL model series … across models of varying sizes and across both MoE and dense architectures" and "different model scales" — but the primary **never enumerates those sizes**; the only VL checkpoint named anywhere is Qwen3-VL-30B-A3B (§5.2, Fig. 6 caption). The dense Qwen3-4B appears only for ratio statistics (Fig. 3), never as an RL-trained comparison. Cite sizes exactly as: trained/compared = Qwen3-30B-A3B-Base (controlled) and Qwen3-VL-30B-A3B (VL, 500 steps); everything else is an unenumerated claim.

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** **No — not for RL training.** Every trained comparison uses a 30B-A3B checkpoint (name implies 30B total / 3B active, **Derived from the name; the paper never expands "A3B"**). The ≤4B model in the paper, dense Qwen3-4B, is used only to measure ratio/variance histograms (Fig. 3, §4.1). There is no 0.6B/1.5B/3B/4B SAPO-vs-GRPO/GSPO result in this primary — the single most important gap for Stage-2 adoption.
- **Expected behavior at 0.6B–4B (Stage 2):** Mechanistically scale-free — Eq. 6 is a per-token function of the ratio and the sign of the advantage; nothing in it references model size, experts, or vocabulary except the Eq. 9 motivation (negative-token diffusion grows with vocab, which tiny Qwen-class tokenizers still have). Two favourable signs at small dense scale: (i) dense `Vari` is ~3× tighter than MoE (Figs. 2–3), so assumption (A2) and the sequence-gate reduction hold better; (ii) routing-replay (GRPO-R2's stabilizer) is moot for dense models, removing the baselines' extra machinery. Against: no trained evidence, and small models' ratios after a large LR step may violate (A1) more often — the token gate then still applies, but its behaviour is exactly the untested regime. Must be measured locally (§8).
- **Expected behavior at 100M–150M (Stage 1):** Not a pretraining method; SAPO presumes group rollouts + verifiable/group rewards from a cold-start checkpoint (§5.1). Only relevant if the from-scratch model later gets an RL phase. No 100M evidence; do not claim Stage-1 validation.
- **Axis 1 — Capability:** Self-Reported gains are stability/survival gains first (Fig. 4: baselines collapse, SAPO doesn't within budget) and small accuracy margins second (Fig. 6: ~+0.008 aggregated @500 steps). At matched pre-collapse steps the accuracy ordering is mixed (§4.1 caveat). No independent eval.
- **Axis 2 — Total vs active vs offloaded params:** **Zero added parameters** (**Derived**, Eqs. 5–8 are loss-only). Deployed artefact = the policy itself; no teacher/reference/replay model added. Training-resident set is unchanged from GRPO/GSPO (policy + behavior-policy rollouts). No offload scheme discussed.
- **Axis 3 — Peak VRAM / KV-cache bytes-per-token:** **NOT STATED** (no GB, no B/token anywhere; SAPO does not touch inference architecture, so KV/token is whatever the base tiny model already is). Training overhead vs GRPO (**Derived** from Eqs. 5–8): one sigmoid + elementary ops per token on ratios/log-probs that GRPO already computes — negligible next to rollout/forward cost, but unmeasured in the primary; on a 4GB-VRAM laptop the binding constraint remains the RL rollout/training stack itself, which the paper does not describe (hardware NOT STATED).
- **Axis 4 — Output tokens / wall-clock / length effects:** **Output-length and wall-clock effects are NOT MEASURED** (no tokens/task, no tok/s, no hours; x-axes are gradient steps). Length *handling* in the objective: `1/|yi|` token-mean (Eq. 5, same as GRPO) and the `si` geometric-mean analysis (Eq. 4) keep the gate's scale length-consistent; for long sequences the SAPO advantage is structural — with a few outlier tokens among many near-on-policy ones, only offenders are down-weighted (w from Eq. 8 table: at τ=1, `r=3` already attenuates to 0.42, `r=5` to 0.07, while `r≈1` tokens keep w≈1) whereas GSPO zeroes the whole sequence (Eq. 14). But the advantage `Âi` remains std-normalized (Eq. 2), so GRPO's known length/std biases are retained (**Derived**) — SAPO is not a length-control method; pair with P32/P33 if verbosity matters (§7).
- **Implementability (drop-in verdict):** Highest of the RL-surrogate family — replace `min(r·Â, clip(r)·Â)` (GRPO) / `min(si·Â, clip(si)·Â)` (GSPO) with `σ(τi,t(r−1))·4/τi,t·Âi,t` (Eqs. 5–6), keep advantage/ratio/old-policy plumbing identical, set `τpos=1.0, τneg=1.05` (§5.1). In code: `tau = torch.where(A>0, 1.0, 1.05); loss = -(4/tau)*torch.sigmoid(tau*(r-1))*A` token-meaned per sequence then group-meaned. No routing replay needed per §5.1 (dense tiny models wouldn't have routing anyway).

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **Everything eventually diverges — SAPO included.** Stated in §1 ("While all methods may ultimately exhibit signs of instability, SAPO sustains … longer … before divergence") and visible in Fig. 5: equal temps collapse ~1,525 steps, inverted temps ~975 steps. SAPO at the paper's setting is shown stable only to the plotted ~1,825 steps; no longer-horizon result exists. Budget a collapse detector + checkpoint-selection rule locally.
- **τneg sensitivity is a cliff, swept at only 3 points.** `τneg∈{0.95,1.0,1.05}` with `τpos=1.0` fixed (§5.1, Fig. 5): a 0.05 step changes survival by ~550–850 steps. No sweep of `τpos`, no τ>1.05 training runs (Fig. 1's τ=2/3 are illustrations), no second model/seed. Treating `1.05` as a universal constant for a 0.6B student would be extrapolation; treat `τneg>τpos, both ≈1` as the finding and sweep locally.
- **Survival-biased comparisons + figure-only reporting.** No tables, no error bars, no seeds, no per-benchmark VL breakdown (Fig. 6 aggregates 4 benchmarks into one score). Final-point margins (Fig. 4) confound "better optimizer" with "only survivor"; pre-collapse matched-step readings are mixed (§4.1). Benchmaxxing shape: author-team (Qwen) runs, author-chosen cold-start checkpoints and inherited baseline hypers (Zheng et al. 2025, §5.1) — favourable-baseline risk cannot be excluded from the primary.
- **Reproducibility gaps (NOT STATED):** LR, ε for baselines, group size G, rollout temperature/length, reward functions, data mixes/ratios (VL task ratio unnamed), optimizer, hardware, dtype, init checkpoints beyond names ("cold-start", "preliminary cold-start"), and code. A faithful rerun must choose and record all of these; results will not be directly comparable to Figs. 4–6.
- **Assumptions (A1)/(A2) break exactly where MoE/long/off-policy stress lives** (§4.1, Figs. 2–3): wider `Vari` for MoE; the Eq. 21 bound grows as `τ²·Vari/4`, so larger τ both tightens the gate *and* loosens the reduction guarantee — the token-level fallback is by design, but sequence-coherence claims should not be quoted for high-dispersion batches. Log `Vari` and gate-weight histograms locally (the paper's own Fig. 2/3 diagnostics).
- **Negative-token dampening trades against exploration.** Authors themselves note negative tokens are "crucial for exploration and for preventing overfitting" (§3); `τneg>τpos` deliberately attenuates them faster off-policy. On tasks where suppressing wrong modes *is* the learning (e.g. avoiding degenerate/repetitive continuations), too-large `τneg` could preserve bad behaviour — untested in the primary (no repetition/length audit).
- **Retained GRPO biases.** Advantage is still `(R−mean)/std` per group (Eq. 2) — SAPO changes the gate, not the advantage estimator. Length-inflation and difficulty-std pathologies addressed by Dr. GRPO (P32) are orthogonal and unaddressed here (**Derived**).
- **Length effects unmeasured.** No output-token counts on any benchmark (§5 Axis 4); a method whose selling point is rescuing gradients in long sequences provides zero evidence on whether rescued training lengthens or shortens outputs.

## 7. Interactions & Conflicts With Other Pillars
- **GSPO (manifest R60, REF_ONLY — the "supp'd" predecessor):** SAPO is explicitly positioned as GSPO's soft successor: same sequence-level intent (Eq. 23 reduction to `sech²(τ/2·log si)` gate), token-adaptive fallback where GSPO's token-invariant hard gate (Eq. 14) zeroes whole sequences. Project decision (manifest): R60 stays REF_ONLY, evidence carrier = this P30. Cite GSPO for the sequence-ratio idea (Eq. 4), SAPO for the gate.
- **SSPO / P31 (Subsentence-level Policy Optimization, competitor — not in this primary):** Both attack the same granularity problem from opposite ends: SAPO gates per *token* smoothly (Eq. 6), SSPO (per its manifest abstract note: subsentence-level ratio + entropy-adaptive clipping; Qwen2.5-1.5B-Math 46.72 vs GRPO 43.01 / GSPO 44.42, manifest-abs lead, P31 dossier pending) gates per *subsentence*. SSPO's cited evidence is at 1.5B — exactly the scale P30 lacks — while P30 has the cleaner theory (Eqs. 16–23) at 30B-A3B only. No head-to-head exists in either primary as read here; a Stage-2 bake-off (SAPO vs SSPO vs GSPO at 0.6–1.7B) is the resolving experiment (§8).
- **ScaleRL / P29 (compute-scaling principles — not in this primary):** Complementary axis, not a competitor mechanism: P29 (manifest: ICLR2026, >400k GPU-h ablations, sigmoidal scaling curves) studies *how much RL compute* and recipe scaling; SAPO changes the *per-step surrogate* those recipes optimize. A ScaleRL-style run could adopt SAPO's gate as its objective component — plausible synergy, **untested in either primary read here**; do not cite P30 for scaling-curve claims or P29 for gate claims.
- **GRPO vanilla (manifest X39 REJECT as default) / Dr. GRPO (P32) / ALP (P33):** SAPO retains GRPO's group-normalized advantage (Eq. 2), so it inherits the biases P32/P33 exist to fix. Orthogonal-composition hypothesis (**Derived**, untested in primary): Dr.-GRPO-style advantage (no std/length bias) + SAPO gate (soft trust region) addresses both failure families; the interaction to watch is that debiased advantages change the pos/neg token mix that `τpos/τneg` gates. Length control (P33) remains necessary since SAPO reports no length data (§5–6).
- **GRPO-R2 / routing replay (MoE systems):** SAPO's §5.1 claim — no routing replay needed for stability/strong performance — matters only for MoE Stage-2 candidates; for dense 0.6–4B students it is irrelevant (nothing to replay). GRPO-R2 in Figs. 4/6 is a *stronger* baseline than vanilla GRPO, which cuts in SAPO's favour as a comparison — but also means "beats GRPO" claims must say "beats GRPO-R2 (with routing replay), Figs. 4/6".
- **Precision (P34 bf16-rounding KEEP, 0.6B–4B exact range):** SAPO's gate is most active precisely where `ri,t` deviates from 1 (Eq. 8) — the regime where bf16 rounding of log-probs/updates (P34's subject) can silently zero small updates. Any tiny-scale SAPO implementation should adopt P34's precision fix/diagnostics alongside; interaction unmeasured in P30 (dtype NOT STATED there).

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict:** **Stage 2 Core Method candidate — adopt as the default surrogate objective to beat GRPO/GSPO in our RL stack, conditional on a local ≤4B head-to-head** (none exists in the primary). Not a Stage-1 method. Evidence grade: Self-Reported, figure-only, single-model-per-setting, 30B-A3B only.
- **Minimal faithful implementation (from Eqs. 5–8 + §5.1):**
  - Keep the existing GRPO/GSPO plumbing: group rollouts from `πθold`, rewards, `Âi=(Ri−mean)/std` (Eq. 2), per-token ratios `ri,t`.
  - Replace the clipped surrogate with `fi,t=σ(τi,t(ri,t−1))·4/τi,t`, `τi,t=τpos (Â>0) / τneg (Â≤0)`, token-mean within sequence, group-mean over `G` (Eqs. 5–6). Gradient weight `w=sech²(τi,t(ri,t−1)/2)` (Eq. 8) — automatically 1 at `r=1`.
  - Start at **`τpos=1.0, τneg=1.05`** (§5.1); mini-batch the rollout batch (paper: 4 mini-batches controlled / 2 for VL multitask) so off-policy drift inside a batch resembles the paper's regime.
  - Log what the paper doesn't: mean/`P(w<0.5)` gate weight, pos/neg separate; `Vari` per sequence (Eq. §4.1) and `Di` bound `τ²Vari/4`; clip-equivalent fraction outside `[0.8,1.25]`; output tokens/task; collapse step. All are cheap (ratios already computed).
- **First Stage-2 experiment matrix (the P30 gap):** dense student 0.6B and 1.7B (extend to 4B if budget allows) × {GRPO, GSPO, SAPO(1.0/1.05), SAPO(1.0/1.0)} on one verifiable-reward task family, ≥2 seeds, reporting (i) peak and final Pass@1 (never final-only — §4.1 survival bias), (ii) collapse step or survival horizon, (iii) mean output length vs base. Add SSPO (P31) as a fifth arm if its implementation is available — that is the real competitor comparison (§7). Success criterion: SAPO ≥ best baseline on *peak* Pass@1 at matched steps **and** longer survival — survival alone is not a quality claim.
- **τ guidance:** sweep `τneg∈{0.95,1.0,1.05,1.1}` around `τpos=1.0` locally; do not import Fig. 1's τ=2/3 (illustration only) or assume the 1.05 cliff (Fig. 5) sits at the same place for a 0.6B dense model. If `τneg≤τpos` ever wins locally, that falsifies the Eq. 9 diffusion story at tiny scale — report it, don't tune it away.
- **What not to copy blindly:** the unenumerated "Qwen3-VL series … varying sizes" claim (§4.3 — only 30B-A3B is evidenced); any numeric result beyond ±0.01 (figure-only); the inherited Zheng-et-al. baseline hypers (NOT STATED here — set your own ε/LR/G and record them).
- **Verified open-source links (this run):** paper https://arxiv.org/abs/2511.20347 (PDF `research/pdfs/P30_2511.20347_sapo.pdf`, HTML `research/pdfs/P30_2511.20347_sapo.html`, text `research/pdfs/P30_extracted.txt`). **Code: no URL stated in the primary** (searched extracted text: no GitHub/HF link) — implementation must be written from Eqs. 5–8 above; baselines referenced: GSPO `arXiv:2507.18071` (Zheng et al. 2025, §2/Refs), GRPO origin DeepSeekMath `arXiv:2402.03300` (Refs).
