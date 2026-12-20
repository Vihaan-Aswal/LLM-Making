# B01 Introducing Inkling 2 Mini (+ R49 Inkling 2 Mini Base)
- **Source Type:** Vendor Blog (paired dossier; focus strictly on middle-block looping placement & efficiency claims)
- **Authors / Lab / Origin:** Thinking Machines Lab (TML) | US | Individual byline [NOT STATED on page]
- **Primary URL / Local PDF:** https://thinkingmachines.ai/news/inkling-2-mini/ (Nov 20, 2026; modified 2026-12-11) and https://thinkingmachines.ai/news/inkling-2-mini-base/ (Dec 11, 2026; modified 2026-12-11) | `research/pdfs/B01_inkling2_mini.html` (458,236 B) and `research/pdfs/B01_inkling2_mini_base.html` (116,897 B), fetched 13 Dec 2026 via `curl.exe -fsSL`; text extracted to `*_extracted.txt` (html.parser; no webfetch fallback needed)
- **Pillar(s):** Pillar 1 (primary — looped architecture), Pillar 5 (secondary — Mini Base release, R49)
- **Project Stage Relevance:** Transferable placement lesson only for Stage 1 (100–150M dense, from-scratch twin test) and Stage 2 (0.6–4B specialist) — see §5 scale mismatch; the 26.4B model itself is not a target recipe
- **Recency & Supersession Check:** R49 Mini Base (Dec 11, 2026) is the end-of-healing checkpoint from which Mini was post-trained, not a new architecture (§4.4). Mini page modified the same day (2026-12-11). No newer Mini post superseding either page was found in-page; footer cross-links Inkling 2 Small / Mini / Mini Base.
- **Verification Status:** Full HTML text extracted and read (Capability table, Looping-design chart text/caption, and monitorability captions present as DOM text). All performance/efficiency claims **Self-Reported (vendor blog)**; no peer review or independent replication on-page. Ablations/equations/loss tables largely [NOT STATED] — see §8 unresolved.

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** Mini loops only the middle 12 of 24 layers ×3 (first/last blocks once), giving 48 layer applications/token from 24 stored layers, and claims on its internal scaling ladder that this placement beats looping the last 12, and that looping is ">50% more compute-efficient" (>1.5× training compute for the non-looped model to match held-out loss). Mini Base (Dec 11) changes nothing architecturally — it is the pre-SFT/pre-RL checkpoint of the same 26.4B looped MoE.
- **Why an ML Researcher Cares:** It is a rare production-scale, open-weights existence proof for *where* to loop (middle, not last/everywhere), with a stated placement ablation (27/28 evals; compute-equivalent 1.51–1.91× middle vs 1.24–1.36× last at step 2,000) and a zero-init gated inter-pass "message" that stabilizes introducing loops mid-training.
- **Supersedes / Competes With:** Competes with full-stack looping (all layers ×N) and last-block looping on compute-efficiency; does not claim knowledge-capacity gains ("knowledge is mostly a function of total parameter count", Mini/Capabilities). Gains concentrate in multi-hop/long-context/serial reasoning, not closed-book recall.

## 2. First-Principles Mechanism (Zero Buzzword Soup)
Early layers translate embeddings→representations and late layers translate back; middle layers do the abstract serial reasoning that benefits from extra sequential steps. So: keep prelude (block 1) and final block (block 4) single-pass and unique, and spend repeated compute only where serial depth pays. Each pass re-starts from the prelude output; passes 2–3 additionally read the previous pass's middle-block output (the "message") through attention residuals, merged by a learned gate that starts at zero (message fully blocked = non-looped start) and opens over training — looping is thus introduced stably rather than shocking a pretrained stack. Extra serial depth per token lets the model reason without verbalizing it in CoT, which is the stated monitorability trade-off the post probes.

## 3. Exact Method, Math & Implementation Spec

### 3.1 Placement and pass count (Mini/Looping design; Mini Base/About)
> "Inkling 2 Mini has 24 layers, divided into four blocks of six layers each. The two middle blocks run three times, while the first and last blocks each run once." (Mini, Architecture and training → Looping design)

- Looped span: blocks 2–3 = layers 7–18 (chart labels "Middle layers (7–18)"), ×3 passes. Blocks 1 (1–6) and 4 (19–24) run once.
- Executed depth: "Blocks 2 and 3 share weights across three passes, giving 48 layer applications per token from 24 stored layers." (6 + 12×3 + 6 = 48; arithmetic consistent.)
- Comparison placement in the ablation: "Last layers (13–24)" ×3 — i.e. blocks 3–4 — same executed count, worse (§4.1).

### 3.2 Params, precision, footprint (Mini intro + Capabilities table + NVFP4 section)
- "a Mixture-of-Experts model with 26.4B total parameters, 3.4B active, and 5.4B weight activations per token to account for looping." Table row: Params activated/total **5.4/26.4**. Mini Base restates identically: "3.4B active parameters per token, with 5.4B total active across the three passes." Interpretation [Derived from text]: 3.4B unique-active/token; 5.4B counts repeated middle-block reads across passes. Per-pass active breakdown [NOT STATED].
- Native low-bit training/deployment: "We use 4-bit NVFP4 precision in the expert layers on all forward passes from pretraining through RL" on a "dedicated kernel … on NVIDIA's GB300 platform"; "The final 4 layers' forward passes ran in 8-bit (MXFP8)" → "20 layers in NVFP4 and 4 in MXFP8—so there is no conversion loss". Expert/layer counts per precision beyond that [NOT STATED].
- "The total memory footprint of Inkling 2 Mini is ~20GB" (weights); launch local path needs "at least 32GB RAM" (Mac via Ollama). KV bytes [NOT STATED] (§5).

### 3.3 Inter-pass message, gate, attention residuals (Mini/Looping design)
> "Every pass starts with the output of the prelude (the first block). The second and third passes through the middle blocks also read the middle blocks' outputs from the previous pass, which we call the message."
> "The previous loop's message is merged with the prelude's output via a gate that scales these along with the output of the previous layers in the block. This gate is learned during training: it initially blocks the entire message … and increases the gain on the message over time."

- Attention residuals (citing Kimi Team 2026): "each layer reads the outputs of the earlier blocks and learns its own mix of them. This allows richer information to pass between loops."
- Gate equation, dims, parameterization, and message shape: **[NOT STATED]** (no equations anywhere in either post). Whether the message is hidden-state only (per-token, within-forward) vs any KV-cache object: not described — §5/[NOT STATED].

### 3.4 How the shipped model was built (Mini/Pruning and healing, Training; Base/About)
- Start: sparsity 48, "8 experts being chosen out of 384"; mid-training pruned two-thirds → "the 128 experts that were most used in each layer".
- Healing: "trained on 1T tokens distilled from a larger internal Inkling model" to recover pre-prune performance.
- Post-training (Mini only): SFT (mix similar to Inkling 2 Small) then RL "2.2T tokens over 2,000 steps" incl. on-policy distillation. Token totals for pretraining, LR/batch/data mix for the loop ladder: [NOT STATED].

```
per token:  [Block1 prelude ×1] → [Blocks 2–3 ×3, weights shared, +message from prev pass via zero-init gate]
            → [Block4 final ×1]        24 stored layers → 48 applications
```

## 4. Verified Empirical Evidence & Ablations
All numbers **Self-Reported (vendor blog)**. Charts are SVG/DOM text (0 `<img>` tags, no alt text in either page — see §6); only text/caption values are cited here, no image content guessed.

### 4.1 Placement: middle-12 vs last-12 (Mini/Looping design + chart caption)
> "looping the middle 12 layers resulted in larger gains in accuracy than looping the last 12 on 27 out of 28 different evaluations."
> "At training step 2,000, the no-loop baseline was estimated to need 1.51–1.91× as much compute to match the middle loop's loss, compared with 1.24–1.36× for the last loop. Each segment spans the lowest and highest estimates across the same three evaluations. Both looped runs used three passes and equal training compute."

| Loop position (Self-Reported) | Compute-equivalent gain vs no-loop @ step 2,000 | Cite |
|---|---|---|
| Middle layers (7–18) ×3 | 1.51–1.91× | Looping design chart |
| Last layers (13–24) ×3 | 1.24–1.36× | Looping design chart |

The 28 evaluations are unnamed in the extracted text [NOT STATED]; the 3 evaluations behind the ranges are unnamed [NOT STATED].

### 4.2 Headline loop efficiency claim (Mini/Looping design)
> "we compared an unpruned looping version to the unpruned non-looping model on our scaling ladder. The non-looping model cost 7.5% less compute to train, but the looping version was over 50% more compute-efficient: the non-looping scaling law predicts it would take over 1.5× the looping version's training compute to match its held-out loss."

Caveats on-page by omission: unpruned ladder models ≠ shipped pruned Mini (384→128 experts, §3.4); ladder sizes, loss values, held-out set, and scaling-law fit [NOT STATED]. Treat >1.5× as a vendor scaling-law extrapolation, not a measured iso-loss run.

### 4.3 Variable-loop probe (Mini/Monitorability — depth effect only)
Separate research model `TML-d24-varloop-research` (trained 1–5 passes, primarily 3; RL at 3 only; Mini itself is fixed-3):
- No-CoT Think Fast horizon: 16s @1 pass → 37s @3 passes, "roughly flat" beyond; runs at 10 passes (never trained >5) without significant degradation; N-Hop Lookup keeps improving "out to ten loops".
- "more loop passes primarily benefit multi-hop reasoning rather than recall": largest gains long-context (GraphWalks BFS, MRCR v2); closed-book factual QA "nearly invariant" (AA-Omniscience, SimpleQA Verified, SimpleVQA, WorldVQA).
- CoT compression at matched correctness (GPQA): mean reasoning tokens 3,703 @1 → 1,731 @3 → 1,661 @5; words/sentence 8.9→8.7; dictionary fraction 94.6%→94.4% ("no less legible" on these proxies). Final Mini vs a non-looped control on tokens/task: [NOT STATED].

### 4.4 Mini Base delta vs Mini (R49, Dec 11)
- Same architecture: "shares the same 26.4B-parameter looped Mixture-of-Experts architecture as Inkling 2 Mini. It uses 3.4B active parameters per token, with 5.4B total active across the three passes."
- Different checkpoint: "the base checkpoint from which Inkling 2 Mini was post-trained" / "the checkpoint at the end of healing", i.e. after pretraining + prune + 1T-token healing distillation, **before** SFT/midtaining and RL. No chat template; raw-text continuation ("autocomplete", not assistant).
- No new loop placement, efficiency, or benchmark numbers on the Base page [NOT STATED — none given]. License/access: Apache 2.0 weights on HF; Tinker/LoRA for fine-tuning. Caveat stated: distribution "partly reflects that of the larger teacher" from healing distillation.

### 4.5 Efficiency-adjacent claims NOT to conflate with looping (Mini intro/Capabilities)
- Frontier chart caption: "Decoding speed is a theoretical ceiling at 614 GB/s with BF16 weights and batch size one, including repeated reads across loops. Evaluation setups vary by model." → a bandwidth ceiling, not measured tok/s, and at BF16 (not the deployed NVFP4/MXFP8).
- Intelligence-per-joule (Stanford Hazy/Scaling Intelligence, as reported): Mini 0.703 on DGX Spark "at MXFP8 precision with low reasoning effort" vs Qwen3.6-35B-A3B 0.430, Gemma-4-26B-A4B 0.159, Qwen3.5-27B 0.036 (latter at NVFP4/INT4) — cross-model, mixed precision/effort; not a loop ablation.
- Capability table (HTML table, Self-Reported): e.g. DeepSWE v1.1 48.2%, Vals Index v2.2 46.5%, SWE-bench Pro v2 Hard 77.9% — confirms the shipped (post-trained, pruned) model is strong, but isolates no loop effect.

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Axis 1 — Scale mismatch (tested at ≤1B / ≤4B?):** **No.** Shipped model 26.4B total / 5.4B activated-incl-loops; placement/efficiency comparisons run on an internal "scaling ladder" (sizes, tokens, losses [NOT STATED]) and the >50% claim on *unpruned* variants. vs Stage 1 (100–150M) that is ~175–260× total params; vs Stage 2 (0.6–4B) ~7–44× (DERIVED: 26.4B ÷ 0.10–0.15B / 0.6–4B). The only transferable content is the *placement hypothesis* (loop middle, keep first/last unique) + zero-init gated message — both unpriced at student scale. Quoting 1.51–1.91× or >1.5× for a 150M or 3B run would be extrapolation, not evidence.
- **Axis 2 — KV-cache, host RAM & peak VRAM:** KV implications are **[NOT STATED] on both pages** — the word "cache" and "KV" never appear; no bytes/token, no per-pass KV sharing/recompute policy, no context-scaling. This is the dossier's largest systems gap: ×3 middle passes could in principle triple middle-layer KV traffic if cached per pass, or cost recompute if shared — the blog says neither. Weight side is stated (~20GB footprint; ≥32GB RAM local) — still ≫ a 4GB-VRAM budget, so any student adoption needs quantization/offload the blog does not price for small GPUs. NVFP4 kernel is GB300-targeted; an SM75/GTX-1650-Ti path is [NOT STATED].
- **Axis 3 — Compute / wall-clock:** Training overhead of looping is small on the ladder ("non-looping model cost 7.5% less compute to train") — the claim is loss-per-compute, not cheaper steps. Inference cost is acknowledged only via repeated weight reads in the 614 GB/s BF16 ceiling; no measured tok/s, latency, or memory-bandwidth utilization for Mini on any named device (MacBook flight anecdote gives no tok/s). Expect looped middle blocks to raise per-token FLOPs ~ (48 vs 24 applications, minus single-pass blocks) — FLOP/token at student scale must be measured, not imported.
- **Axis 4 — Verbosity / quality trade-off:** Directionally favorable in the variable-loop probe (fewer reasoning tokens, flat legibility proxies, no sabotage-trend with passes — preliminary, RL-only-at-3 confound), but no final-Mini tokens/task vs non-loop control is given. Knowledge/capacity does **not** improve with passes (blog's own boundary) — looping buys serial reasoning depth, not params-as-memory.

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **Opaque scaling-law claim:** ">50% more compute-efficient" rests on an unpublished fit ("non-looping scaling law predicts…") with no losses, ladder sizes, or fit quality on-page. The 1.51–1.91× range spans 3 unnamed evals at a single step (2,000).
- **Config mismatch:** efficiency/placement evidence is from unpruned ladder models and a 1–5-pass research variant (RL at 3 passes only); the shipped Mini is pruned (384→128 experts), healed, SFT+RL'd. None of the loop deltas is re-measured on the shipped config in isolation.
- **Benchmark-table risk:** Capability table mixes harnesses per row (mini-swe-agent/pi/bash-only/openhands…) and the chart itself warns "Evaluation setups vary by model." Cross-model "leads every open-weights <100B" claims are vendor-assembled.
- **Precision confounds:** speed ceiling at BF16 vs deployment NVFP4/MXFP8; intelligence/watt comparison at mismatched precisions/efforts. Do not read either as loop-caused.
- **Monitorability (blog's own concern):** more unverbalized compute per token; blog finds no meaningful CoT-monitorability loss *at this scale* preliminarily (CoT-control rates ≤0.1% for Mini — too low to distinguish pass counts). Larger pass counts/RL-at-depth untested.
- **Images:** both pages contain 0 `<img>` tags (Mini: 32 SVG, 2 `<video aria-label>`; Base: 22 SVG, 0 video) — there is no alt text to mine. Chart numbers above come from DOM text/captions only; any purely-visual series (e.g. per-eval points in the 27/28 claim) is [NOT VERIFIED from visual content] and was not guessed.
- **KV silence as gotcha:** any adoption decision needs the per-pass KV policy (§5 Axis 2); assuming "looping is free on memory" (weights shared) ignores activation/KV traffic, which the pages never state.

## 7. Interactions & Conflicts With Other Pillars
- **Pillar 1 (looped transformers — Ouro/MoR/Nanbeige/Dory dossiers):** Mini is the large-scale, middle-only placement datapoint those small-scale from-scratch/full-loop results lack. Conflict to test, not assume: middle-only ×3 at 26B vs full-loop ×2 at 3B (Nanbeige) — placement ranking may interact with depth/width and with from-scratch vs ladder-derived training.
- **Pillar 2 (KV/attention/long-context):** Direct unresolved interaction. Gains are largest on long-context tasks (GraphWalks BFS 256K, MRCR v2 256K–512K in the table) exactly where per-pass KV costs would bite; shared-KV looped designs (P09/P10/P11 lineage) are the natural pairing, but Mini states no KV mechanism to pair against.
- **Pillar 5 (tiny-model/base releases):** R49 Mini Base is a clean pre-post-training starting point for character/midtaining science — useful as a study artifact, too big (26.4B) and distillation-shaped ("partly reflects … the larger teacher") to serve as a student base.
- **Quantization touchpoint:** native NVFP4 (expert layers, all passes) + MXFP8 last-4 with train/deploy precision matched is a co-design claim worth noting separately from looping; no small-GPU kernel path is stated.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict:** **Placement lesson only — prime Stage 1 ablation hypothesis, not an adoptable recipe.** Evidence is vendor-blog, 26.4B-scale, unpruned-ladder; the transferable kernel is "loop the middle, keep prelude/final unique, gate the inter-pass message from zero".
- **Stage 1 experiment (cheap, decisive):** same-budget twins — (a) no-loop, (b) middle-third ×3, (c) last-third ×3, (d) all-layers ×2 — at iso *executed* compute (report both stored-param and per-token-FLOP budgets; blog's loop overhead was ~7.5% training compute), fixed data/order. Measure held-out loss vs compute (re-derive the compute-equivalent ratio at our scale), multi-hop/N-Hop-style serial-reasoning vs closed-book recall split (blog predicts gains only in the former), and CoT tokens/task.
- **Measure what the blog didn't:** per-pass KV policy and bytes/token (cache-per-pass vs share vs recompute — pick explicitly, report B/token), batch-1 tok/s and peak VRAM on target hardware, and sensitivity to pass count 1/2/3/5 trained *at* each depth (avoid Mini's RL-at-3-only confound).
- **Implementation fragments worth copying:** 4-block partition with middle blocks shared; pass input = prelude output (+ gated previous-pass message, gate zero-initialized so step-0 = non-looped); attention-residual reads across blocks if already in stack. Gate/message shapes must be designed by us — blog gives no equation.
- **Unresolved / [NOT STATED]:** gate & message parameterization/dims; attention-residual formulation; ladder sizes/tokens/losses and the 3 evals behind 1.51–1.91× / 28 evals behind 27/28; scaling-law fit behind >1.5×; per-pass active-param split (3.4B→5.4B accounting); KV-cache policy & bytes/token; measured tok/s/latency on any device; NVFP4 path below GB300-class hardware; loop deltas re-measured on the shipped pruned+post-trained config; any Mini Base benchmark numbers.
