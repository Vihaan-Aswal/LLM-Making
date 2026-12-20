# P10 Memory-Efficient Looped Transformer: Decoupling Compute from Memory in Looped Language Models (MELT)
- **Source Type:** Primary Paper
- **Authors / Lab / Origin:** Victor Conchello Vendrell*, Arnau Padrés Masdemont*, Niccolò Grillo, Jordi Ros-Giralt, Arash Behboodi, Fabio Valerio Massoli (*equal contribution) | Qualcomm AI Research | Global | May 2026 (arXiv v1); v3 28 Sep 2026 [cs.CL] (PDF p.1)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2605.07721 | `research/pdfs/P10_2605.07721_melt.pdf` (941,825 B, 22 pp., v3) | HTML `research/pdfs/P10_2605.07721v3_melt.html` (421,646 B)
- **Pillar(s):** Pillar 2 (Primary), Pillar 1 (Secondary), Pillar 7 (Secondary)
- **Project Stage Relevance:** Stage 2 (0.6B–4B looped specialist / post-training adaptation) and, speculatively, Stage 1 only as a future from-scratch ablation — paper adapts a pretrained looped checkpoint and explicitly defers pretraining integration to future work (§5)
- **Recency & Supersession Check:** Current Dec 2026 SOTA within its lineage: v3 (28 Sep 2026) gated constant-depth-memory adaptation of Ouro; cross-checked Dec 2026 against REF R77 DLA / R78 GALA (§7, abstracts only)
- **Verification Status:** Full Text + Ablations Verified (PDF via pypdf, 22 pp., + v3 HTML for Table 3/10/Fig.1; all metrics Self-Reported unless marked DERIVED)

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** MELT replaces Ouro's append-only per-loop KV cache with one shared KV entry per token/layer whose underlying latent state `h` is updated across the `T=4` loops by a learned element-wise gate (Eq.1, §3.2), plus exact per-loop KV only for the last `W=50` tokens. Memory therefore grows with sequence length `L` but (outside the window) not with reasoning depth `T` — `M_MELT ∝ O(N·L + W·L·T)` vs `M_LoopLM ∝ O(N·L·T)` (§3.2) — and a chunk-wise + all-loop-KD post-training from Ouro recovers Ouro-level reasoning at ~1/4 the 32k-token KV footprint (Fig.1, Table 3; Self-Reported).
- **Why an ML Researcher Cares:** It is the first (authors' claim, §6) demonstration that a looped model can beat same-size standard transformers at an equal KV footprint, converting a depth-vs-memory trade-off into a compute-only cost. The failure of *untrained* sharing on Ouro (0.0 on every benchmark, Table 6, App.B) is equally valuable: it proves gated *training*, not cache reuse tricks, is doing the work.
- **Supersedes / Competes With:** Ouro-1.4B/2.6B-Thinking (arXiv:2510.25741, ref [1]) — strictly dominates its KV growth; competes with Qwen3-1.7B / Gemma4-E2B / Qwen3.5-2B / DeepSeek-R1-1.5B at matched size (Table 1); orthogonal-but-competing constant-memory schemes in §7 (R77 DLA, R78 GALA).

## 2. First-Principles Mechanism (Zero Buzzword Soup)
- **Why Ouro fails:** A looped transformer re-runs the same `N`-layer stack `T` times per token (§3.1). Standard KV caching appends a *new* K/V row per loop, so cache ∝ `N·L·T`: reasoning depth is paid for in bytes, and at `T=4`, 32k tokens Ouro needs 23.71 GB KV vs ~3–6 GB for non-looped peers (Table 3).
- **Why naive fixes fail (App.B, Fig.3, Table 6):** Reusing first- or last-loop KV across loops (Geiping et al. [12]; Zhu et al. [1]) creates a depth mismatch — early-loop queries attend to final-loop keys — whose error compounds token-by-token over long generations until output degenerates into garbled loops (Fig.3 qualitative trace). All four untrained variants score **0.0** on AIME24/25, AMC23, MATH-500 for Ouro-1.4B-Thinking (Table 6), contradicting short/few-shot results on weaker models.
- **Why MELT works:** (i) Evolve a *latent* `h` per token/layer across loops and project to K/V only from `h` — preserving QK alignment while one cache row/token suffices; (ii) let a learned gate decide, per dimension, whether to keep the old latent or absorb the new hidden state, so cross-loop information is *compressed into h* rather than stored; (iii) keep exact per-loop KV for the last `W` tokens, where loop-specific detail matters most. During prompt prefill each loop builds its cache from same-loop previous-token states, preserving parallelism (§3.2); the sequential dependency only bites in training/generation, handled by chunk-wise training (§3.3).

```text
token n, layer l:        x_t^l ──gate(z_t)──► h_t^l ──W_K,W_V──► k_t^l , v_t^l ──► shared cache row (1/token/layer)
                              ▲ memorize/overwrite per-loop      outside window W: use h_T^l (final loop)
last W=50 tokens:             └─ use current-loop h_t^l (per-loop KV retained) ──┘
```

## 3. Exact Method, Math & Implementation Spec
**Setup (§3.1):** `N` distinct layers, hidden `d`, sequence `L`, loops `T`. Non-looped `M = T_θN∘…∘T_θ1`; looped `F^(T) = lmhead ∘ M^{∘T} ∘ emb(·)`.

**Gated shared-KV mechanism (§3.2, Eq.1, p.4; identical form App.F Eq.2) — per layer `l`, loop `t`:**
```text
z_t^(l) = σ( x_t^(l) W_z^(l) + h_{t-1}^(l) U_z^(l) + b_z^(l) )          # element-wise gate in (0,1)^d
h_t^(l) = z_t^(l) ⊙ h_{t-1}^(l) + (1 − z_t^(l)) ⊙ x_t^(l)              # gated-momentum latent update
k_t^(l) = h_t^(l) W_K^(l) ,  v_t^(l) = h_t^(l) W_V^(l)                 # W_K,W_V ∈ R^{d×d}
K_t^(l) = [K^(l), k_t^(l)] , V_t^(l) = [V^(l), v_t^(l)]                # append only at t=1 per new token
x_t,attn^(l) = Attn^(l)(q_t^(l), K_t^(l), V_t^(l)) + x_t^(l)
x_t+1^(l)     = FFN^(l)(x_t,attn^(l)) + x_t,attn^(l)
```
Symbols: `x_t^(l)` hidden state at layer `l`, loop `t`; `h` latent KV state (same `d`); `W_z,U_z` gate input/recurrent matrices. Crucially the gate updates `h`, *not* K/V directly — motivated by QK-alignment/semantic-integrity (§3.2). A new cache row is added only at the first loop; later loops overwrite the latent behind that row.

**Per-loop small window (§3.2, Fig.2):** Tokens inside the last `W` generated tokens attend with current-loop `h_t`; tokens outside use final-loop `h_T`. **W = 50 in all experiments** (§4.1; Table 7). Paper states total `M_MELT ∝ O(N×L + W×L×T)`, per-layer outside-window `O(L)` (i.e. `O(1)` in depth `T`), `M_LoopLM ∝ O(N×L×T)` (§3.2).

**Constant-memory "proof" scope (App.F, Prop.F.1 + F.2):** If gate saturates `z→1` on a dimension, Jacobian `J_t = ∂h_t/∂h_{t-1} = diag(z_t) + diag(h_{t-1}−x_t)∂z_t/∂h_{t-1} + diag(1−z_t)∂x̃_t/∂h_{t-1} → I`, spectral radius `→1`; product over `T` loops `≈1` ("Gradient Superhighway", `‖∂L/∂h_0‖≈‖∂L/∂h_T‖`). Authors explicitly limit this to saturated dimensions and the gated update only — *not* a stability proof for the full transformer recurrence (p.20). The memory claim itself is an accounting identity (one `h` row/token/layer), supported empirically by Table 3/Fig.1 measurements rather than a theorem.

**Post-train-from-Ouro protocol (§3.3, §4.1, Table 7/App.C — all Self-Reported):**
- **Init:** All Ouro weights copied; only new gate params random → initially incoherent outputs (§4.1). MELT-1.6B ← Ouro-1.4B-Thinking; MELT-3.1B ← Ouro-2.6B-Thinking, same recipe, "without any model-specific modifications" (§4.3).
- **Gating params (DERIVED check vs Table 7):** `24 layers × 2048² × 2 ≈ 0.20B` — exactly the 1.4B→1.6B growth (Table 7 formula verbatim); do NOT apply 0.20B to MELT-3.1B: 2.6B→3.1B is Δ≈0.5B by name and Table 7 notes gate count architecture-adjusted, not computed here. Non-trivial at Stage-1 scale: cost ∝ `2·N·d²`.
- **Chunk-wise training (§3.3, Fig.4):** Split sequences into chunks of **500 tokens** (Table 7); parallel within chunk using current-loop latent, sequential across chunks propagating final latent — interpolates between prohibitively slow fully-autoregressive and inference-mismatched fully-parallel.
- **Knowledge distillation on all loops (§3.3):** Initial LoopLM (Ouro) as teacher, supervision at *every* loop. Exact KD loss/temperature/weighting **not stated** — `[UNVERIFIED — CHECK PDF]`.
- **Hyperparameters (Table 7):** 24 layers, `d=2048`, recurrent steps `T=4`, data 50% AceReason-1.1-SFT + 50% OpenThoughts3 (math/code), **1000 steps, batch 320K tokens, seq len 10K, 320M training tokens**, Adam `(β1,β2)=(0.9,0.95)`, LR `8e-6` cosine+warmup, **gate LR `5e-4`** (≈60× base), wd `1e-4`, grad-clip `1.0`.
- **Compute (§4.1/App.C):** Main MELT-1.6B run 90 h × 8×H100-80GB = **720 GPU-h**; authors frame this as "<5% of Ouro's final-stage time" based on 32K samples vs Ouro-final-stage 16.4M tokens (§4.1/§6). Note unit ambiguity: 320M tokens ÷ 10K seq = 32K sequences, consistent with "32K samples" only under that reading. Ablations 3×60 h, eval ~500 GPU-h, preliminary ~15,000 GPU-h, project total ~17,000 GPU-h (App.C).
- **Eval protocol (§4.1, Tables 8–9):** LightEval v0.8.1 defaults; vLLM `temp=1.0, top-p=0.7, max_new=32768, bf16, TP/PP/DP=1`; AIME/AMC 16 completions (pass@1/10), MATH-500/Olympiad/GPQA/HLE(300-sample subset)/MMLU-Redux/HumanEval+ single completion.

## 4. Verified Empirical Evidence & Ablations
All numbers below **Self-Reported** (authors' LightEval/vLLM runs; App.E states they could not reproduce Ouro's published numbers and use only their own measurements throughout).

**Table 1 — MELT-1.6B vs Ouro-1.4B vs non-looped SOTA (pass@1; ±SE in paper):**

| Benchmark | Ouro-1.4B | MELT-1.6B | Qwen3-1.7B | Gemma4-E2B | Qwen3.5-2B | R1-1.5B |
|---|---|---|---|---|---|---|
| AIME24 p@1/p@10 | 50.2/81.5 | **50.4**/77.5 | 43.1/76.2 | 40.6/68.5 | 19.0/47.0 | 32.1/75.7 |
| AIME25 p@1/p@10 | 36.7/69.0 | 35.8/**76.0** | 33.1/58.6 | 26.5/50.1 | 16.9/37.1 | 20.4/46.0 |
| AIME26 p@1/p@10 | 44.0/73.2 | **45.0/78.9** | 31.7/61.5 | 36.0/58.3 | 16.0/46.7 | 19.8/48.7 |
| AMC23 p@1/p@10 | 81.2/96.6 | 77.2/96.5 | 79.2/**97.8** | **82.7**/95.0 | 64.4/92.0 | 70.9/96.1 |
| MATH-500 | 94.4 | 93.4 | 90.6 | 87.6 | 79.4 | 84.2 |
| OlympiadBench | 67.5 | 67.3 | 63.5 | 62.7 | 48.4 | 54.2 |
| **Avg math p@1** | **62.3** | 61.5 | 56.9 | 56.0 | 40.7 | 46.9 |
| GPQA / HLE / MMLU-R / HE+ | 40.8/2.7/74.2/76.8 | 42.9/1.3/**77.2/84.8** | 37.3/1.3/73.8/71.3 | 39.1/2.0/75.3/61.6 | 45.1/1.7/75.3/26.2 | 31.9/0.8/53.3/57.3 |
| **Avg non-math** | 48.6 | **51.6** | 45.9 | 45.5 | 37.1 | 36.1 |

Reading: MELT ≈ Ouro on math (−0.8 avg) and +3.0 on non-math (authors: "average improvement of 3%", §4.2); beats every non-looped baseline on avg-math and avg-non-math. Exceptions: AMC23 (Gemma4/Qwen3/Ouro all > MELT) and GPQA (Qwen3.5-2B 45.1 > 42.9).

**Table 2 — Scale-up:** MELT-3.1B vs Ouro-2.6B-Thinking — avg-math p@1 70.4 vs 71.9 (AIME24 56.7 vs 60.8 p@1 but 86.7 vs 81.9 p@10; AIME25 p@1 42.7 vs 44.0, p@10 63.3 vs 76.9 — largest regression), avg-non-math 71.9 vs 71.4 (HE+ 86.0 vs 79.3; GPQA 46.2 vs 50.0). Comparable, not uniformly dominant (§4.3).

**Matched-KV / memory-accuracy curve (Fig.1 caption + §4.4 — the only tabulated anchors; curve points themselves are graphical, `[UNVERIFIED]` beyond caption):** At ~6.5 GB KV footprint MELT improves AIME26 by ~15.5% over Ouro; at equal performance MELT uses ~×4.0 less memory than Ouro. §4.4: capping max sequence length under a fixed memory budget, MELT "occupies most of the Pareto frontier" and surpasses Qwen3-1.7B at comparable budgets in low/mid regimes. No per-point table is published.

**Table 4 — Gate ablation (avg = mean p@1 over AIME24/25, AMC23, MATH-500):** Mean 55.6 < EMA-0.2 62.2 ≈ Single-gated (scalar) 62.3 < Last-loop-only 63.3 < full element-wise MELT **64.2**. Element-wise gating wins by ≥1 pt avg, but "Last" (zero extra params) is close — paper itself flags it as a credible simpler alternative (§4.5.1).

**Table 5 — Component removal (AIME24 p@1 / MATH-500):** Full MELT 50.4/93.4 → −KD-all-loops 45.8/91.4 → −chunk-wise (fully parallel) **10.6/55.0** → −all training (Ouro + random gates) 14.2/58.0. Fully-parallel training is *worse than no training at all* — sequential KV dynamics during training are load-bearing (§4.5.2).

**Table 6 (App.B):** Untrained first/last-loop sharing on Ouro-1.4B: **0.0 on all 7 reported metrics** (all variants, ±prefill preservation).

**What drove gains:** chunk-wise removal is catastrophic and ≫ the KD-all-loops removal drop (Table 5 progressive/cumulative ablation — deltas not independent); both ≫ gate-form differences (Table 4: full MELT 64.2 vs Last 63.3, ≈0.9pt on rounded avgs). Qwen gap is architectural (GQA, §4.4), not loop-related.

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** Yes but narrowly: **1.6B and 3.1B only**, both *post-trained* from pretrained Ouro-Thinking checkpoints (320M tokens each, T=4, §4). No ≤1B, no from-scratch, no T≠4, no general-domain (non-math/code SFT data only) evidence. Quality-per-FLOP from scratch is unproven (§5 admits pretraining integration is future work).
- **Expected Behavior at 100M–150M (Stage 1) and 0.6B–4B (Stage 2):** Stage 2 adaptation is directly demonstrated (change cache, add gates, 1k-step KD post-train). Stage 1 is speculative: gate overhead `2·N·d²` (DERIVED: e.g. N=12,d=768 → ~14M params, ~10% of a 140M budget, before counting W-window buffers) and chunk-wise training's ~9.5× tok/s penalty (Table 11 below) argue for testing MELT only as a late ablation arm, not the default scratch recipe. Transfer to non-Ouro looped bases (Huginn/middle-cycle) untested.
- **KV-Cache, Host RAM & Peak VRAM Impact (Table 3, 1×H100, 200-token prompt + 32k generation; Self-Reported):**

| Model | Peak (GB) | Weights (GB) | KV @32k (GB) | Avg KV/token (MB) | KV bytes/token |
|---|---|---|---|---|---|
| Ouro-1.4B-Thinking | 26.58 | 2.87 | 23.71 | 0.759 | 759,000 B decimal / 795,869 B binary — **DERIVED** from stated MB |
| **MELT-1.6B** | **9.23** | 3.27 | **5.96** | **0.191** | **191,000 B decimal / 200,278 B binary — DERIVED** from stated MB |
| Qwen3-1.7B | 6.74 | 3.44 | 3.30 | 0.106 | 106,000 B decimal — **DERIVED** |

DERIVED cross-check: `24 layers × 2048 (K) × 2 (K+V) × 2 B (bf16) = 196,608 B/token` for one shared row — matches MELT's stated 0.191 MB/token; ×4 loops = 786,432 B ≈ Ouro's 0.759. So MELT's per-token cost is still ~1.8× Qwen3's (no GQA) and still **linear in L** — "constant" means constant-in-T only. Peak-memory reduction vs Ouro ×2.88, KV ×3.98 (Table 3). On a 4 GB-VRAM laptop: bf16 weights alone (3.27 GB) nearly saturate VRAM; DERIVED headroom ≈ 0.7 GB ÷ 0.191 MB/tok ≈ 3.6k tokens before offload/quantization (neither evaluated). No host-RAM offload story in paper. Max-batch column is internally inconsistent (Table 3: Ouro 11 / MELT 3; Table 10: Ouro 3 / MELT 11 — see §6).
- **Verbosity & Wall-Clock Reality (Table 10, 1×H100, batch-1 decode @32k; Self-Reported):** TTFT 0.089s (Ouro 0.111, Qwen3 0.029); prefill 2254.5 tok/s (Ouro 1795.7, Qwen3 6973.9); **decode only 8.5 tok/s** (Ouro 13.5, Qwen3 41.6) — MELT *saves memory at the cost of slower batch-1 decode* (App.D.1), and training throughput collapses to 2168 tok/s vs Ouro-distillation 20,645 tok/s (~9.5× slower, 295.2 vs 31.0 s/step; Table 11). Output-length/verbosity per task is **not reported** (eval caps at 32k completions, §4.1) — looped latent compute does not inherently inflate tokens, but token/task inflation is `[UNVERIFIED]`.

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **Silent dependency on Ouro:** Results are post-training adaptations of a specific pretrained looped checkpoint; from-scratch behaviour, other looped bases, and non-reasoning domains are untested (§5). Code/models "will be released soon" (§1) — no MELT artifact link in v3 text `[UNVERIFIED]`.
- **Training fragility is the method:** Remove chunk-wise training → collapse below random-gate baseline (Table 5); remove all-loop KD → consistent drops. Anyone implementing MELT as "Ouro + shared cache + parallel SFT" will reproduce the 10.6/55.0 failure, not the headline.
- **Untrained sharing = 0.0 (Table 6, Fig.3):** Deployment trap — first/last-loop cache reuse that "works" in short/few-shot evals degenerates catastrophically on long traces; short-context smoke tests will miss it.
- **Fixed loop depth (inherited, §5):** T=4 always; no adaptive/early-exit compute saving. App.E.2 further notes Ouro's own early-exit gate is effectively disabled in released config and doesn't skip loop compute — MELT inherits this limitation (early exit flagged as future work).
- **No GQA (§5):** MELT still pays full-MHA KV (0.191 MB/tok vs Qwen3-GQA 0.106); headline "comparable to standard LLMs" (§4.4) rests on vs-Ouro framing, and MELT remains ~2.5 GB KV-heavier than Qwen3 at 32k (Table 3).
- **Internal inconsistency + reproducibility caveats:** Table 3 max-batch (Ouro 11/MELT 3) contradicts Table 10 (Ouro 3/MELT 11) at @32k — one is swapped; treat max-batch claims as `[UNVERIFIED]`. App.E.1: authors could not reproduce Ouro's published scores from released artifacts and report all numbers from their own (lower) measurements; MELT-vs-Ouro deltas are internally consistent under their harness but Ouro-vs-literature comparisons are not.
- **Benchmaxxing risks:** Math/code-heavy SFT mix (AceReason/OpenThoughts3) evaluated mostly on math + pass@k with 16 samples at temp 1.0/top-p 0.7; HLE is a 300-sample subset; GPQA/AMC23/HLE regressions vs some baselines are easy to miss in avg-only reads. 5%-of-Ouro cost claim compares against Ouro's *final stage only*, not full pretraining (§4.1).

## 7. Interactions & Conflicts With Other Pillars
- **Synergies:** Stacks conceptually with GQA/MLA KV-head sharing (authors' own top future-work item, §5 — would close most of the remaining Qwen gap), FP8/FP4 KV quantization (orthogonal bytes/token cut on the shared row), adaptive loop depth/early exit (constant-in-T memory makes variable T safe, §5), and Pillar-1 looped bases (Ouro-class) plus Pillar-6 OPD-style post-training (chunk-wise KD protocol is directly reusable).
- **Conflicts / redundancy:** Redundant with other KV-sharing schemes below — pick one constant-memory mechanism, don't stack unaware (double compression of the same cross-loop redundancy). Chunk-wise sequential training conflicts with high-throughput parallel SFT/RL pipelines (~9.5× slower, Table 11) — a real cost for Stage-2 RL loops. Full-MHA (no GQA) conflicts with Pillar-7 4 GB-VRAM deployment goals.
- **REF R77 DLA (arXiv:2612.02990, REF abstract only, fetched `research/pdfs/R77_2612.02990_abs.html`):** DLA stores the full-dim cross-loop *mean* KV plus low-dim contrast codes and reconstructs per-loop KV on demand (DLA-SW: exact recent window + compressed distant codes), trained with task loss only; abstract claims −23.5% resident memory vs LLA and +2.29 pts avg over 12 paired settings on Ouro-1.4B/Huginn-3.5B (MATH-500/MBPP+/QASPER). Contrast MELT: gated latent `h` update trained via chunk-wise all-loop KD, retaining W=50 exact window — DLA's mean+code decomposition may buy back per-loop fidelity MELT discards, at reconstruction compute cost; neither is verified against the other.
- **REF R78 GALA (arXiv:2612.10105, REF abstract only, fetched `research/pdfs/R78_2612.10105_abs.html`):** GALA encodes one shared global base at the first full-attention visit plus compact FP8 quantization-conditioned stage residuals across visits, on a 26.40B looped-MoE pilot (390M tokens) claiming FP8 KV payload cut 8.0× to 2.25 KiB/tok with 99.1% accuracy retained (−0.71 pp). Contrast MELT: unquantized gated latent at 0.191 MB/tok (≈190 KiB/tok DERIVED) on a ~16.5× smaller (DERIVED 26.4/1.6) dense model — GALA's per-token bytes are ~80× lower (DERIVED ratio) but at 26B-MoE scale with quantization baked in; combining GALA-style residuals/FP8 with MELT's shared row is the obvious unexplored composition.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict:** Prime Stage 1 Ablation (Stage-2 post-training adaptation demonstrated; from-scratch use unproven — do not adopt as default fundamental).
- **Stage-2 recipe to replicate first:** Take a pretrained looped checkpoint → add per-layer element-wise gates (`W_z,U_z,b_z`, init random, LR 5e-4 vs base 8e-6) → chunk-wise training (chunk 500 tok) + all-loop KD from the frozen parent → W=50 window, seq 10k, batch 320k tok, 1k steps. Budget ~720 H100-GPU-h per 1.6B-scale adaptation and ~9.5× Ouro-distillation wall-clock (Tables 7, 11); student-budget variant: 100–150M looped base, fewer steps, expect proportionally similar ratios (untested).
- **Implementation notes (PyTorch):** Cache stores one `h` row/token/layer outside window; K/V projected from `h` at read time; prefill must build per-loop caches from same-loop hidden states to stay parallel; decode needs the T-loop latent recurrence per token (the 8.5 tok/s batch-1 decode cost, Table 10). Add GQA from day one — paper's full-MHA choice is its acknowledged weak spot (§5). Instrument gate saturation `z→1` fraction to sanity-check the App.F gradient-superhighway regime.
- **Ablations worth running (from Tables 4–5):** (1) element-wise gate vs "Last-loop-only" zero-param update — if Last matches at our scale, skip 0.2B-scale gate params; (2) chunk size sweep {50, 500, 2000} tracing the fidelity/throughput frontier; (3) W ∈ {0, 50, 256} × T ∈ {2,4,8} memory/accuracy grid to test the constant-in-T claim directly; (4) untrained-sharing control (expect ≈0 on long traces — a good negative control).
- **Open questions to resolve before committing:** exact KD loss form; per-point Fig.1 curve data; mean output tokens/task; Table 3-vs-10 max-batch discrepancy; MELT code/checkpoint availability ("released soon", §1); behaviour below 1B and from scratch.
