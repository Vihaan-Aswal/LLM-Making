# P04 Dory1.0-4B: A Looped Normalized-GPT
- **Source Type:** Primary Paper + Official Model Card/config.json
- **Authors / Lab / Origin:** Maxim Fishman*, Simeng Sun*, Shantanu Acharya, Faisal Ladhak, Brian Chmiel, Santiago Akle Serano, Ron Banner, Boris Ginsburg, Krishna C. Puvvada (*equal contribution, p.1) | NVIDIA | US | Nov 2026 (arXiv:2611.03998v1, 4 Nov 2026 (PDF p.1 stamp); HF GA 16 Oct 2026, HF README Model Summary)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2611.03998 | `research/pdfs/P04_2611.03998_dory.pdf` (19 pp., v1) ; HF card https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 | `research/pdfs/P04_dory_README.md`, `research/pdfs/P04_dory_config.json` ; nGPT source fetched for §3.1 mapping: `research/pdfs/P04_ngpt_2410.01131.pdf` (arXiv:2410.01131)
- **Pillar(s):** Pillar 1 (Primary), Pillar 2 (Secondary), Pillar 5 (Secondary), Pillar 7 (Secondary)
- **Project Stage Relevance:** Both — Stage 1 as an elastic-loop + nGPT + TBPTL ablation *design* (untested by Dory below 4B); Stage 2 as a direct 4B elastic-depth checkpoint pattern with last-loop KV, self-speculation, and QAD-quantized variants
- **Recency & Supersession Check:** Current Dec 2026 SOTA for a fully post-trained open looped model (Abstract; §1, p.2: "first open looped language model in the Nemotron Labs family"). Latest version checked here is arXiv v1 (4 Nov 2026 (PDF p.1 stamp)); HF card GA 16 Oct 2026 predates it. The paper itself rests on Loshchilov et al. nGPT (arXiv:2410.01131, cited §2, References p.18) and Ladhak et al. elastic recurrence (arXiv:2610.12582, cited §1/§6.1) — mechanisms not re-derived in Dory are flagged below, not invented.
- **Verification Status:** Full Text + Ablations Verified (PDF read end-to-end §§1–7 + References, Tables 1–7, Figs. 1–6, Eqs. 1–2; **no appendix exists in arXiv v1** — paper ends at References p.19). HF README + `config.json` also read. All benchmark/speed numbers **Self-Reported** (NVIDIA-measured under one NeMo Gym/Evaluator harness, §4.3, Table 2 caption; the single † value is an externally self-reported score, Table 2 caption). No independent replication is reported in either primary. KV/VRAM figures in §5 are **DERIVED-labelled** from `config.json`, as the paper states no byte counts.

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** Dory1.0-4B is a 4B normalized-GPT (nGPT) rebuilt as an elastic-depth looped model: a 16-layer input block and 16-layer output block run once around a **shared 40-layer recurrent block applied k times (k∈{1,2,3,4} served from one checkpoint, default recommended k=2)**, with the input-block output re-injected before every loop (§1, Fig.2; §3.2). It was pretrained NVFP4-first on ~4.5T tokens, loop-trained in BF16, context-extended to 256K, then heavily SFT'd + lightly GRPO-RLVR'd with a difficulty-aware loop curriculum (§§3–4). Two inference systems mechanisms make looping deployable: **last-loop KV caching** (§6.1) and **self-speculative decoding k=1→k=4** (§6.2); **quantization-aware distillation (QAD)** (§5.3) recovers NVFP4/Q5_K_M accuracy.
- **Why an ML Researcher Cares:** It is (to Dec 2026) the only fully post-trained, open-weights example (§1) that (a) trains one checkpoint for variable latent depth via TBPTL-depth-1 + loop-count sampling (§§3.2–3.3), (b) shows the 2nd loop captures most of the gain at only 1.03–1.25× the estimated generation compute of 1 loop (§4.4), and (c) couples looping to *fewer generated tokens* (1.3–2.5× at k=4 on agentic tasks, Table 3/§4.4) rather than more verbose token-space reasoning.
- **Supersedes / Competes With:** Competes with fixed-depth dense models at equal weights (Table 2: at k≥2 it beats Qwen3.5-9B, Gemma 4 12B, Gemma 4 26B-A4B on the 12-benchmark average, Abstract/§1 — but not per-task, §6 below), token-routed recurrent-depth models (MoR/Ouro are *not* used here: k is fixed per request/worker, §4.2), and per-loop KV caching (§6.1). It does **not** supersede larger models on knowledge/reasoning (Table 2, GPQA/HLE/Omniscience gaps, §4.1).

## 2. First-Principles Mechanism (Zero Buzzword Soup)
**Problem 1 — test-time compute spent in token space.** Scaling compute by generating longer traces grows latency, KV footprint, and serving cost per token (§1). Looping spends compute *per token in latent space*: the same recurrent block re-applied k times deepens the effective network (72→192 layer applications, §3.2) with zero new parameters, so one checkpoint can trade accuracy for latency per request (§1, Abstract).

**Problem 2 — norm drift in deep/reused stacks.** nGPT (arXiv:2410.01131) constrains every representation to the unit hypersphere so dot products are bounded cosines and each sublayer is a small geodesic step, not an unbounded residual addition (§3.1 below). Dory retains that update rule (§2) — important when the same block is re-applied, since blending toward a *normalized* block output with a small learned rate (init effective α=0.05, §2) prevents loop iterations from blowing up the stream; Fig.2e renders this mechanically as `Norm((1−a)·Norm(x) + a·Norm(sublayer))`.

**Problem 3 — looping naively multiplies KV memory.** Standard per-loop caching stores a separate KV cache per loop, so recurrent KV grows linearly in k (§1, §6.1). Last-loop caching overwrites: one cache per recurrent attention layer always holds the *final* loop's K/V, so footprint is k-independent (§6.1) — at the price of a train/inference mismatch analysed in §6.

**Problem 4 — draft models for speculation.** Variable depth gives a free draft/verifier pair: same weights at k=1 draft, k=4 verify (§6.2), no separate draft model.

**Evidence the mechanism is latent, not verbal (Self-Reported):** k=1→4 raises the 12-benchmark average 35.17→40.60 (Table 2) while *cutting* agentic output tokens/attempt 1.3–2.5× (Table 3) — gains come from fewer agent turns and shorter turns (§4.4), i.e. compute moved into latent passes. But knowledge does not deepen: AA-Omniscience accuracy is flat 10.03 at all k (Table 2; §4.3 text) — depth buys composition/agentic steps, not stored facts.

## 3. Exact Method, Math & Implementation Spec

### 3.0 Mandatory Checkpoint Extractions — verdicts up front
| # | Extraction | Present in primary? | Exact cite |
|---|---|---|---|
| 1 | nGPT hypersphere update equations | **FOUND** in Dory §2/Fig.2 (retained rule + Dory additions); full derivation in cited arXiv:2410.01131 §§2.1–2.6, fetched and read separately | Dory §2 p.4, Fig.2 pp.3–4; nGPT Eqs.1–3,6–11,15–16,20–21, Table 1 |
| 2 | Last-Loop KV Caching + memory math | **FOUND** mechanism + accuracy-vs-per-loop table; **byte math NOT STATED** in paper (derived here from config, §5) | Dory §6.1, Table 6, §1 text; `config.json` |
| 3 | Self-Speculative Decoding | **FOUND** | Dory §6.2, Fig.6, Table 7 (§6 intro: evaluated separately, per-loop caches) |
| 4 | Quantization-Aware Distillation (QAD) | **FOUND** (distinct from NVFP4 *pretraining*, §3.1) | Dory §§1,5.1–5.3 Eq.2, Table 4–5 |

### 3.1 (1) nGPT hypersphere equations — source (arXiv:2410.01131) and Dory mapping
**Source formulation (Loshchilov et al., arXiv:2410.01131 §§2.1–2.6 — fetched primary, not Dory text):** all embedding/matrix rows live on the unit hypersphere; logits are bounded cosines rescaled by a learnable scale:
```
z = E_output · h                                   (nGPT Eq.1)   z ← z ⊙ s_z     (Eq.3)
SLERP(a,b;α) = sin((1−α)θ)/sinθ · a + sin(αθ)/sinθ · b,  θ=arccos(a·b)   (Eq.6)
a ← a + α(b−a)   ⇒   h ← Norm(h + α_A(h_A − h))    (Eqs.8,10)
                     h ← Norm(h + α_M(h_M − h))    (Eq.11)
  with h_A = Norm(ATTN(h)), h_M = Norm(MLP(h)), α_A,α_M ∈ R^{d_model}_{≥0} learned per-channel "eigen learning rates"
q ← Norm(q)⊙s_qk,  k ← Norm(k)⊙s_qk                (Eqs.15–16)  [softmax scale 1/√d_k → √d_k, §2.3.2]
u ← u⊙s_u,  ν ← ν⊙s_ν/√d_model   (SwiGLU(u,ν)=u·SiLU(ν), Eq.18)   (Eqs.20–21)
```
Recipe summary in nGPT Table 1/§2.6: delete RMSNorm/LayerNorm, normalize all matrices/embeddings along the embedding dim after each step, α_init=0.05 with α_scale=1/√d_model, s_qk/s_z init 1 scale 1/√d_model, no weight decay/warmup. Norm(·) = unit L2, no elementwise gain — the "retraction" back to the sphere (§2.2.2).

**Dory's version (§2 + Fig.2, citing Loshchilov et al. 2025):**
- *Retained:* the residual-update rule verbatim. Fig.2e mechanical form: `x → L2-Norm → blend with L2-Norm(sublayer out) via learned per-channel a=|α̂| at weights (1−a)/a → L2-Norm → next layer`, footnoted "L2: unit norm (FP32, ε=10⁻⁶), σ₀=0.0177" (Fig.2e). Algebraically identical to nGPT Eq.10/11 when the incoming stream is already unit-norm (true after the previous Norm), since `(1−a)x+a·b = x+a(b−x)`.
- *Init change:* raw residual-rate, QK-scale and logit-scale parameters initialized at **0.0177 (=σ₀) instead of the paper's 1/√d_model, while retaining initial effective residual rate α=0.05** (§2). Corroborated by config: `ngpt_alpha_init: 0.05`, `initializer_range: 0.0177`. Fig.2 labels the learned scales as `ŝ²_qk` (Q scale), `ŝ²_g` (gate scale), SwiGLU `ŝ_uv,g`/`ŝ_uv,u`, and LM-head logit scale `s_z/σ₀` (Fig.2a,c,d). ⚠️ The exact raw→effective transform for the hatted variables is **figure-only**; Dory's text states only the init/effective-α fact above — the transforms are not algebraically expanded in the paper.
- *Additions vs nGPT (§2 text):* (i) L2-normalize the **concatenated, gated attention outputs** (over all heads h_q·d_h) before the output projection (Fig.2c); (ii) L2-normalize **SwiGLU activations** over MLP channels m before the down-projection (Fig.2d) — both fused Triton kernels. (iii) Input-dependent **sigmoid attention-output gate** (`Gate proj → sigmoid ⊙`, Fig.2c) and GQA 16 query heads / 4 KV heads (§2). Q/K are RoPE'd then L2-normalized over head-dim d_h (Fig.2c); Fig.2c prints the causal-GQA softmax scale as d_h^(−1/2) alongside the learned Q scale — combined effective scale is figure-only (see above caveat).
- *Matrix/embedding normalization:* Dory §2 says "based on nGPT, retaining its residual-update rule" and Fig.2e applies Norm at every sublayer boundary; the per-step renormalize-all-matrices step of the source (§2.6 item 2) is **not re-stated in Dory** — [NOT STATED in Dory primary; do not assume].

### 3.2 Architecture stack (paper §1–2/Fig.2 + `config.json`)
- **72 physical entries** = 36 attention sublayers + 36 MLP sublayers (§2: "36 MLP-only layers interleaved with 27 sliding-window and 9 full-attention"). Partition: **input block 16 entries, shared recurrent block 40 entries, output block 16 entries** (§1, §3.2; config `n_input_layers:16, n_recurrent_layers:40, n_output_layers:16, num_hidden_layers:72`). ⚠️ HF README's architecture caption ("Input and Output blocks have 8 layers each, Recurrent block has 20 layers") counts **attention+MLP pairs**: ×2 patterns input/output, ×5 recurrent, each pattern = 3 SWA-pairs + 1 full-pair = 8 entries (Fig.2b), i.e. 8/20/8 pairs ≡ 16/40/16 entries. Both are the same stack; config `layer_types` (72 entries: 27 `sliding_attention`, 9 `full_attention`, 36 `mlp`) confirms the paper counting.
- **Pattern:** repeating 8-entry unit `3×(SWA→SwiGLU) + 1×(full→SwiGLU)` ⇒ attention ratio **3:1 SWA:full** (Fig.2 caption). SWA window **W=1024**, RoPE θ_S=10⁴; full RoPE θ_F=10⁷ (Fig.2 caption; config `sliding_window:1024`, `rope_parameters`: sliding θ=10000 partial_rotary_factor=1.0, full θ=10000000). RoPE on **all** Q/K dims (Fig.2 caption).
- **Config dims** (`config.json`, HF BF16): hidden d=2560, intermediate m=7168, vocab 131072, **untied** embeddings (`tie_word_embeddings:false` — Embed and LM head are separate tables), 16 Q heads / 4 KV heads, head_dim d_h=256, `hidden_act:silu`, no attn/MLP bias, max_position_embeddings 262144, dtype bfloat16. Total params **4B** (Abstract; README Model Summary) — no exact integer count is stated in either primary.
- **Loop dataflow (§3.2, unnumbered recurrence; Fig.2a):** let x = input-block output, F_θ = shared recurrent block, N = per-token L2 norm:
```
s_0 = x,   u_t = N(s_{t−1} + x),   s_t = N(F_θ(u_t)),   t = 1..k
```
Same x re-injected before **every** pass; all recurrent weights *and nGPT scales* shared across invocations; **no learned adapter, no outer residual addition** (§3.2). Effective depth = **32+40k = 72 (k=1) … 192 (k=4)** layer applications (§3.2). Input/output blocks run once.
- **Elastic k:** train k∈{1,2,3,4} p=0.25 each + rank-level 0.1 override forcing ~9.9% of replicas (19/192) to k=1, rotating (§3.2) ⇒ realized mixture is *not* uniform. Inference k∈{1,2,3,4} (README QuickStart: set 1/2/3/4); base-model probing to k=6,8 is extrapolation only (§3.5). **Default k=2**: config ships `n_recurrent_loops:2`; paper §4.4 "k=2 a good default"; README "recommend two loops as the default starting point."

```
tokens ─► Embed ─► [Input ×16] ─► x ─┬─► N(x+s) ─► [Recurrent ×40 shared ΘR] ─► N(·) ─┐ repeat k× (s0=x)
                                    └──────────────────────────────────────────────────┘
                              s_k ─► [Output ×16] ─► LM head (logit scale s_z/σ0) ─► next-token
```

### 3.3 Pretraining (§3) — scale and recipe
| Stage | Tokens / seq / batch | Precision & optimizer | Cite |
|---|---|---|---|
| NVFP4 pretrain, k=1 | ~4.535T tok, ends iter 720,750; phase-1 ~3T @ seq 8192 → phase-2 @ seq 32768; 6,291,456 tok/step (768→192 seqs) | NVFP4 E2M1 matmuls, BF16 weights, FP32 master/moments; Adam β=(0.9,0.95), clip 1.0, **no WD, no warmup**; LR 3.2e-4 held to 4.5T; no first/last-layer NVFP4 exemption; ~20% speedup vs BF16 | §3.1 |
| Loop-training continuation | +~1.465T tok (→6T), seq 32768, batch 192 seqs, 192 GPUs/48 nodes, microbatch 1, no TP/PP/CP; checkpoint restart (optimizer/RNG/data state preserved) | BF16; minus-square-root LR decay 3.2e-4→1e-5 spanning both stages (§3.1); k sampled §3.2 above | §3.2 |
| Long-context extension | +~300B tok (→~6.3T total), seq 32768→**262144**, 47,683 steps, batch 24 seqs (same tok/step), 192 GPUs, 8-way CP × 24-way DP | BF16, weights-only restart (optimizer reset), const LR 1e-5 no warmup; full-attn RoPE θ 5e5→1e7, SWA θ=1e4/W=1024 kept (§3.4) | §3.4 |
Data: Nemotron 3 Ultra pretraining blend, two-phase diversity→quality curriculum (§3.1, citing Feng et al. 2024); long-context blend "similar to Nemotron 3.5 Super" (§3.4). README adds: English + 43 programming languages, Megatron-LM.

**TBPTL (§3.3):** truncated backprop depth **1** — earlier recurrent invocations run *without* gradient tracking; only final invocation + input/output blocks train (input block gets gradient via final invocation's residual input). Loss = next-token CE **only after final sampled invocation**; no intermediate-exit/auxiliary losses.

### 3.4 Post-training (§4)
- **SFT (§4.1):** from long-context ckpt, BF16 Megatron, packed 262144-token seqs, global batch 128, LR 1e-5 const (Adam 0.9/0.95, no WD/warmup, clip 1.0), 8-way CP, 128×GB300/32 nodes, loop sampler + 0.1 k=1 override, TBPTL-1. **4.15M packed sequences** (Fig.3); checkpoint at iter 32,400 (=9 epochs per §4.1 text/Fig.3 context) initializes RLVR. Blend = Nemotron 3.5 Super text post-training blend; thinking (`<think>…</think>`) + non-thinking (empty think block) mixed; loss on assistant tokens only (incl. reasoning + closing tag), system/user/tool masked.
- **RLVR (§4.2):** 200 steps async GRPO (NeMo RL), 384 prompts × 16 rollouts = 6,144/step, Adam β=(0.9,0.999) LR 4e-6 const, no WD/warmup, rollouts temp 1.0/top-p 1.0 @ 65,536 ctx, 23 environments. Mixture ≈47% agentic, 27.5% reasoning+coding, 8.1% long-ctx QA, 17.4% instruction-following/safety/other. LLM judge where used = Qwen3-235B-A22B-Instruct-2507. Prompts pre-profiled at k=1 with 8 responses; only mean-reward ∈(0,1) kept; profiled pass rate reused for routing.
- **Difficulty-aware loop curriculum (Eq.1, §4.2/Fig.4):** per-batch midpoint quantile q_i of profiled score, interpolated with uniform u_i: `s_i = α·q_i + (1−α)·u_i`, **α=0.3**; lower s_i fills deeper-k slots first under fixed quotas **4:1:1:1 for k=1:2:3:4** (all 16 rollouts of a prompt share its k). Ablation (early SFT ckpt, Fig.5): curriculum improves all 6 benchmarks at k=1 and k=4; at k=4: Terminal-Bench 14.0→**21.4%**, GDPval **+98 Elo**, τ³-Banking **+4.9 pts** (§4.2 text, Fig.5).

### 3.5 (4) Quantization: PTQ → QAD (§5) — and NVFP4 *pretraining* is a different thing
- **Form (§5.1):** weight-only MXFP8 / NVFP4 / Q5_K_M (GGUF). PTQ (custom ModelOpt, §5.2) applied to all weight matrices **except token embeddings + LM head**; QAD only "if the quantized model falls short"; learned vectors/scalars stay high precision. MXFP8 = PTQ-only (matches BF16); NVFP4 & Q5_K_M needed QAD (§5.2, Table 4). README lists the four public checkpoints BF16 (W16A16) / MXFP8 (W8A16) / NVFP4 (W4A16) / GGUF Q5_K_M.
- **QAD setup (§5.3):** frozen BF16 teacher = student init; student = PTQ weights with quantizer in *every* forward; same SFT sequence + same k for both. Data: 10B raw input tokens subsampled from §4.1 SFT blend (~3B assistant-mask tokens). NVFP4 global/block scales recomputed per forward from current weights; all params unfrozen (incl. embeddings/head); TBPTL-1 *"matrix-normalization after each optimizer update"* (§5.3 — the hypersphere retraction); AdamW β=(0.9,0.95), cosine+warmup, peak LR 1e-5, global batch 128 packed seqs, 256K ctx, 8-way CP × 16-way DP, **128×GB300 for 12 h per candidate**.
- **Loss (Eq.2) — full-vocabulary forward KL at T=1:**
```
L_KD = (1/Σ_t m_t) · Σ_t m_t · Σ_{v∈V} p_T(v|x_≤t,k) · log[ p_T(v|x_≤t,k) / p_S(v|x_≤t,k) ]
```
m_t=1 only for valid assistant next-token targets (prompt/system/user/doc/padding/boundary masked, though their context still conditions predictions).
- **NVFP4 pretraining (§3.1) ≠ QAD:** the former is native low-precision *pretraining* (mixed-precision recipe, +20% speed); QAD is *post-hoc* accuracy recovery for the released weight-only checkpoints. Conflating them is the main reading trap in this paper.

### 3.6 (2) Last-Loop KV Caching (§6.1)
Per-loop (baseline): each recurrent attention layer keeps a separate cache per loop; a loop-i query attends to earlier tokens' loop-i K/V; input/output blocks keep one cache each ⇒ recurrent KV ∝ k (§6.1). **Last-loop:** single cache per recurrent attention layer, **overwritten each loop**; after each step it holds final-loop K/V; queries attend to final-loop entries for cached tokens and current-loop entries for same-step tokens ⇒ attention KV = one-loop footprint ∀k, no retraining (§6.1). Mechanism is imported from Ladhak et al. 2026 (cited §1/§6.1) — Dory contributes the k=4, post-trained-checkpoint evaluation (Table 6, §4). **Shipped default is per-loop** (config `recurrent_kv_cache_mode:"per_loop"`; README vLLM/llama.cpp examples default per-loop, last-loop is an opt-in override `"last_loop"`). Byte math: paper states none — see DERIVED §5.2.
Interaction constraint (§6 intro): last-loop and self-speculation are **evaluated separately**; self-speculation uses per-loop caches. Combined-mode behaviour: [NOT STATED in primary].

### 3.7 (3) Self-Speculative Decoding (§6.2, Fig.6, Table 7)
Same checkpoint drafts at **k=1**, verifies at **k=4**, draft length **γ=4** tokens autoregressively, verifier scores them in one batched forward; rejection sampling with both distributions preserves the k=4 verifier distribution in exact arithmetic, no draft model (§6.2). With per-loop caching, draft/verify **share input-block + first-recurrent-loop KV** and reuse draft activations for already-processed positions; execution is sequential, so speedup = multi-token acceptance + avoided recompute (§6.2). No absolute tok/s is stated anywhere (see §5.4).

## 4. Verified Empirical Evidence & Ablations
All **Self-Reported** (NVIDIA NeMo Gym/Evaluator, §4.3; Table 2 caption). Baselines share the identical harness except † (externally self-reported).

### 4.1 Post-training main results (§4.3, Table 2) — 12-benchmark equal-weight average
GDPval Elo normalized (Elo−500)/20 inside the average (Table 2 caption). Averages: **Dory k=1 35.17 · k=2 39.67 · k=4 40.60** vs Qwen3.5-4B 28.53 · Qwen3.5-9B 32.21 · Gemma 4 12B 32.59 · Gemma 4 26B-A4B 36.73 · Qwen3.6-35B-A3B 42.30 (Table 2).

| Task (Self-Reported) | Dory k=1 | k=2 | k=4 | Best baseline in Table 2 | Cite |
|---|---|---|---|---|---|
| SciCode | 27.3 | 34.94 | 35.11 | Gemma 26B 40.32 | Table 2 |
| SWE-Bench Verified | 50.3 | 59.5 | 61.8 | Qwen3.6-35B 73.4† (external) | Table 2 |
| Terminal-Bench v2.1 | 12.5 | 18.1 | 22.2 | Qwen3.6-35B 43 | Table 2 |
| τ³-Banking | 11.6 | 12.89 | 14.69 | — (Dory k=4 leads all) | Table 2, §4.3 text |
| GDPval-AA v2 (Elo) | 815 | 946 | 967 | Qwen3.6-35B 987 | Table 2 |
| GPQA Diamond | 69.19 | 72.41 | 72.16 | Qwen3.6-35B 85.35 | Table 2 |
| HLE (text) | 8.25 | 10.89 | 10.43 | Qwen3.6-35B 19.18 | Table 2 |
| IFBench | 74.29 | 77.94 | 79 | — (Dory k=4 leads all; Gemma 26B 77.89) | Table 2 |
| AA-LCR | 63 | 71 | 73 | — (Dory k=4 leads all) | Table 2 |
| GDP.pdf all-pass | 3.4 | 6.2 | 6.0 | Qwen3.5-9B 4.6 | Table 2 |
| AA-Omniscience acc | 10.03 | 10.08 | 10.03 | Gemma 26B 21.13 | Table 2 |
| AA-Omniscience non-halluc. | 76.42 | 79.74 | 79.38 | Qwen3.6-35B 65.25 | Table 2 |

Headline deltas k=1→4 (§4.3 text): GDPval 815→967 Elo, SWE-Bench 50.3→61.8%, Terminal-Bench 12.5→22.2%; at k=4 Dory leads τ³-Banking/IFBench/AA-LCR among *all* Table-2 models and is within 1.7 avg points of Qwen3.6-35B-A3B (~9× params, §1). HF card table reproduces these (rounded; omits Gemma-12B, GDP.pdf, non-hallucination) — same Self-Reported source, not independent.

### 4.2 Base-model loop scaling (§3.5, Table 1) — saturation is the ablation result that matters
Same weights at k∈{1,2,4,6,8} (training sampled only 1–4): gains are front-loaded and saturate by k=4. Examples: MMLU 68.20→70.77→71.19→71.22→71.17; MATH-500 60.60→65.00→69.40→68.40→69.40; HumanEval 58.33→62.34 (k=4) then 60.52/61.90 at k=6/8; GSM8K 86.43→89.99 (k=2) flat thereafter (Table 1). Paper's own conclusion: "performance tends to saturate after four loops, we restrict post-training results to at most four loops" (Table 1 caption). **Depth extrapolation to k=6–8 buys nothing** — a hard ceiling for elastic-depth claims.

### 4.3 Output-token reduction (§4.4, Table 3; Fig.1b) — the verbosity axis
Output tokens/attempt (incl. reasoning, all turns): GDPval **212k→140k→85k**, Terminal-Bench **109k→78k→54k**, SWE-Bench **33.6k→26.4k→24.8k**, τ³-Banking **23.0k→18.5k→17.6k** at k=1/2/4 (Table 3) ⇒ **1.3–2.5× fewer at k=4** (exact ratios 2.49/2.02/1.35/1.31, Table 3 arithmetic). Decomposition (§4.4): GDPval saves via turns 116→49 (tokens/turn −5% only); Terminal turns −39%, tok/turn −20%; SWE turns −17%, tok/turn −11%; τ³ turns −7% (simulated-user-bound), tok/turn −18%. Compute proxy (tokens × layer-apps 72/112/192, §4.4): **k=2 costs only 1.03–1.25× k=1** yet recovers 86% of the k=4 GDPval gain, 80% SWE, 58% Terminal, 42% τ³; **k=4 costs 1.07–2.04×**. Hence default k=2 (§4.4). ⚠️ Absolute verbosity remains enormous (85k tok/attempt at k=4 on GDPval) — reduction is relative, Table 3.

### 4.4 Last-loop ablation (§6.1, Table 6; k=4, final ckpt, per-loop vs last-loop)
Δ score range **−2.12 to +0.42 pts**; output-token ratio 0.99–1.03×. Worst: AA-LCR 72.94→70.81 (−2.12), Terminal-Bench 22.19→20.22 (−1.97); best: AA-Omniscience acc +0.42; SciCode +0.26; GPQA −0.06. Text (§6.1): "−1.0% tokens (GPQA) to +3.4% (Terminal-Bench)" vs per-loop.

### 4.5 Self-speculation (§6.2, Fig.6, Table 7)
Decode throughput vs autoregressive k=4: **1.37–1.71×** across measured configs (with KV+activation reuse); gains shrink with batch size, persisting to batch 256 (short prompts) / 64 (16K prompts). Mean prefill+decode duration speedups (Table 7): τ³-Banking 1.11×, Terminal-Bench 1.17×, GPQA 1.34×, SciCode 1.35×, AA-LCR 1.44×, AA-Omniscience 1.53× ⇒ **1.11–1.53×** (§6.2 text). γ=4, k=1→k=4 throughout.

### 4.6 Quantization (§5.4, Tables 4–5)
Table 4 (subset, k=1/2/4 each): MXFP8-PTQ ≈ BF16 (e.g. SciCode k=4 33.98 vs 35.11; GDPval k=4 985 vs 967 — PTQ sometimes *above* BF16, within run noise the paper does not quantify). QAD variants "largely preserve" BF16 with task-dependent gaps (§5.4): worst observed NVFP4-QAD AA-LCR k=1 **57.5 vs BF16 63.06**, GDPval k=1 759 vs 815; Q5_K_M-QAD Terminal-Bench k=4 18.26 vs 22.2. Speed on DGX Spark vs BF16 (Table 5): MXFP8 **1.69×** (ISL 2560/OSL 300) / **1.84×** (128/1024); NVFP4 **2.17× / 2.44×** (batch 1). No absolute tok/s stated.

### 4.7 What drove gains vs what saturated
Driver = 2nd loop (most accuracy per added compute, §4.4) + long SFT (iter 3,600→32,400 at k=1: SciCode 13.11→18.14%, Terminal 4.2→13.5%, GPQA 43.13→54.95%, MATH-500 60.2→75.2%, §4.1) + difficulty curriculum at k=4 (Fig.5). Saturated/marginal: k>4 (§3.5), knowledge accuracy vs k (Table 2), self-speculation at large batch (§6.2).

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
### 5.1 Tested scales
**Only 4B / ~6.3T pretraining tokens** (+SFT/RLVR) in Dory itself (§§3–4). No ≤1B Dory ablation exists in the primary. (Cross-source only: the *original* nGPT paper trained 0.5B/1B models, arXiv:2410.01131 §3 — that evidences nGPT-the-backbone at student scale, **not** Dory looping/elastics.) Expected at 100–150M (Stage 1, *hypothesis, untested by Dory*): loop-sampling + TBPTL-1 + reinjection (§§3.2–3.3) is cheap to ablate and nGPT's bounded updates plausibly stabilize reuse, but Dory gives no scaling law, no small-model stability data, and its k-saturation point (≥4) may shift when the recurrent block is thinner — must be measured, not extrapolated.

### 5.2 KV-cache bytes/token — DERIVED from `config.json` (paper states none)
Per attention layer per token (BF16): `2(K+V) × 4 KV heads × 256 head_dim × 2 B = 4,096 B`. Distinct attention layers 36 = 16 non-recurrent (12 SWA + 4 full) + 20 recurrent (15 SWA + 5 full) per `layer_types` partition (input entries 0–15, recurrent 16–55, output 56–71).
- **Naive (every position cached, seq ≤1024):** per-loop k=1 **147,456 B/tok (144 KiB)** · k=2 **229,376 (224 KiB)** · k=4 **393,216 (384 KiB)**; **last-loop = 147,456 B/tok at any k**.
- **SWA-bounded (seq≫1024; SWA caches cap at W=1024, only full layers grow):** asymptotic marginal = full-layers only: last-loop **36,864 B/tok** (9 full × 4096) + fixed SWA cap 27×1024×4096 = 113,246,208 B (~108 MiB); per-loop k=2 **57,344 B/tok** + 176,160,768 B cap; per-loop k=4 **98,304 B/tok** + 301,989,888 B cap. E.g. at 4K ctx (bounded): last-loop ≈264 MB, per-loop k=2 ≈411 MB, k=4 ≈705 MB (DERIVED). Note the paper's "footprint equal to a non-looped model" (§6.1) means equal to *this* 36-attention-layer stack at k=1 — still 144 KiB/tok naive, which is large in absolute terms.

### 5.3 4GB-VRAM feasibility — DERIVED, not stated in any primary
Weight bytes (DERIVED sanity: 36 pairs × ~91.75M [attn incl. gate proj + MLP, from config dims] + 671M untied embed/head ≈ 3.97B ≈ stated 4B; embed/head = 131072×2560×2 tables): (assumes gate proj 2560→4096 per Fig.2c; dim NOT in config — see §8)
- BF16 ≈ **7.9 GB** decimal — alone exceeds 4GB.
- MXFP8-PTQ (embed/head exempt per §5.1, kept BF16): ≈3.30B×1B + 0.671B×2B ≈ **4.65 GB** — exceeds 4GB before KV.
- NVFP4-QAD (same exemption accounting): ≈3.30B×0.5B + 0.671B×2B ≈ **2.99 GB** + scales — nominally <4GB, leaving ≲1GB for KV/activations/runtime. (assumes PTQ embed/head exemption carries into QAD accounting)
- **Q5_K_M GGUF (authoritative file size, README): 3,673,288,864 B = 3.42 GiB** — already 86–92% of a 4GB budget before KV.
Verdict (DERIVED): **BF16/MXFP8 do not fit 4GB VRAM; NVFP4/Q5_K_M are borderline-only** and need last-loop caching + short context (≤4K, cf. README llama.cpp example `--ctx-size 4096`) and/or host-RAM partial offload to be practical. The primaries give **no SM75/GTX-1650-Ti support claim**: README lists test hardware Hopper H100 / Blackwell B200, B300, DGX Spark and Linux-preferred; vLLM support was PR-stage (#60149), llama.cpp PR-stage (#30306) at card time (README QuickStart). NVFP4/MXFP8 kernels on SM75: [NOT STATED in primary — treat as unavailable until demonstrated]. Feasibility tok/s on 4GB hardware: [NOT STATED].

### 5.4 Verbosity & wall-clock (Axis 4)
Verbosity: Table 3 absolute levels remain 17.6k–85k output tok/attempt at k=4 (§4.3) — looping mitigates, does not solve, agentic verbosity. Wall-clock: **no absolute tok/s, latency, or peak-VRAM number is stated in the paper or card** — only relative speedups: self-speculation 1.37–1.71× decode / 1.11–1.53× request duration vs k=4 autoregressive (§6.2), NVFP4/MXFP8 up to 2.44×/1.84× vs BF16 on DGX Spark batch-1 (Table 5), and the §4.4 compute proxy (k=2 ≈1.03–1.25× k=1). The §4.4 proxy also *ignores* that per-loop KV traffic grows with k (§6.1) — last-loop or self-speculation configs change the real cost; combined-mode cost: [NOT STATED].

### 5.5 4-axis summary
| Axis | Dory1.0-4B (all Self-Reported unless DERIVED) |
|---|---|
| Capability | 12-bench avg 35.17/39.67/40.60 @k=1/2/4 (Table 2); base saturates k≥4 (Table 1) |
| Params | 4B total = active (dense shared block; looping adds FLOPs, not params — Abstract, §3.2). No MoE/offload tables. |
| KV B/token | DERIVED §5.2: 144 KiB/tok naive last-loop; 36 KiB/tok asymptotic (SWA-bounded) |
| VRAM (DERIVED) | §5.3: BF16 ≈7.9 GB ✗4GB; MXFP8 ≈4.65 GB ✗; NVFP4 ≈2.99 GB / Q5_K_M 3.42 GiB borderline |
| Verbosity / tok/s | 1.3–2.5× fewer agentic output tok @k=4 (Table 3); **absolute tok/s NOT STATED**; relative speedups only (§§5.4, 6.2) |

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **Last-loop train/test mismatch (stated, §6.1):** earlier-loop queries attend to final-loop K/V they never saw in training (training used same-loop entries) ⇒ up to −2.12 pts (AA-LCR) / −1.97 (Terminal-Bench) at k=4 (Table 6). Long-horizon/agentic tasks pay most; short factual (GPQA −0.06) least — consistent with compounding across agent turns.
- **Depth saturation (stated, Table 1 caption):** k=6–8 base evals are flat/non-monotonic (e.g. HumanEval k=4 62.34 → k=6 60.52). Any "just loop more" scaling claim beyond 4 is contradicted by Dory's own Table 1.
- **Knowledge does not loop (Table 2):** AA-Omniscience accuracy flat vs k and ~half of Gemma-26B; GPQA (72.41 max) and HLE (10.89 max) trail Qwen3.5-9B/Gemma/Qwen3.6-35B by 8–16 pts. Average wins are carried by agentic/IF/long-ctx + the non-hallucination metric (76–80 vs baselines' 16–65, Table 2) — read per-task, not the average.
- **Absolute weakness retained:** Terminal-Bench 22.2% @k=4 vs Qwen3.6-35B 43 (Table 2); GDP.pdf all-pass ≤6.2% for every model incl. Dory (Table 2). SWE-Bench 73.4† for Qwen3.6-35B is an *external self-reported* score under a different provenance (Table 2 caption †) — not same-harness comparable.
- **Self-speculation decay (stated, §6.2):** gains fall with batch size (gone beyond bs 256 short-prompt / 64 @16K); sequential draft→verify means low acceptance at k=1 on hard prompts could erase gains — acceptance rates are **not reported** [NOT STATED].
- **QAD gaps are task-dependent (Table 4):** NVFP4-QAD AA-LCR k=1 −5.56 vs BF16; Q5_K_M Terminal k=4 −3.94 vs BF16. "Preserves accuracy" (§5.4) is on-average language; per-task regressions exist and no CIs are given.
- **Scale non-transferability (hidden compute):** 6.3T tokens, 192-GPU pretraining, 128×GB300 SFT/QAD, 235B judge model for RLVR rewards (§§3–5). Nothing in Dory validates any ingredient at 100M–4B-student budgets except the 4B endpoint itself. NVFP4 pretraining speedup is only ~20% over BF16 (§3.1) — low bit-width alone is not the win; the BF16 loop continuation (1.465T) is where looping is actually learned.
- **TBPTL-1 bias:** gradients never flow through earlier loops (§3.3) — early-loop representations are trained only as *inputs* to the final pass (via reinjection x). Whether this caps k-scaling (cf. saturation ≥4) is untested in-paper [NOT STATED as a limitation by authors; flagged here].
- **Serving immaturity at card time (README):** vLLM support = unmerged PR #60149, llama.cpp = PR #30306 pinned fork; recommended sampling temp 1.0/top-p 0.95, reasoning always-on in vLLM example. Reproducing Table 2 numbers requires the NVIDIA harness (§4.3), not stock inference.

## 7. Interactions & Conflicts With Other Pillars
- **Pillar 1 (looped depth):** Dory's fixed-k-per-request + uniform/TBPTL training is the *simplest* elastic scheme — conflicts/compares with token-adaptive recursion (MoR P06, Ouro P05) and with Nanbeige looped-from-scratch (P03: KV-sharing variant tested/rejected there; Dory instead *supports* both per-loop default and last-loop opt-in, config + §6.1). Input reinjection every loop (§3.2) is Dory's specific stabilizer — ablate it before adopting plain weight-sharing.
- **Pillar 2 (KV compression):** Dory stack is 3:1 SWA(1024):full GQA-4KV (Fig.2) — SWA-bounding already caps 27/36 attention caches (§5.2 DERIVED), so last-loop's *marginal* saving is concentrated in the 5 recurrent full layers at long context. Complements (does not replace) P09/P10/P11-style shared-KV mechanisms; last-loop is orthogonal and stackable in principle — combined compatibility [NOT STATED].
- **Pillar 4 (training):** Adam everywhere (no Muon — §3.1 β=(0.9,0.95), no WD/warmup inherited from nGPT recipe §2.6 of source); neg-sqrt LR decay is bespoke (§3.1). nGPT hypersphere (§3.1) is the Pillar-4-relevant transferable primitive (source-tested at 0.5–1B, arXiv:2410.01131 §3).
- **Pillar 5/6 (post-training):** heavy-SFT (9 epochs, iter-32400 selection) + 200-step GRPO is a *light-RL* template; difficulty-aware k-routing (Eq.1) is a Stage-2-usable idea but its Fig.5 ablation uses an *early* SFT checkpoint, not the final model — gain size at final scale is [NOT STATED]. Judge dependence on a 235B model (§4.2) is a hidden-cost conflict for student budgets.
- **Pillar 7 (inference):** self-speculation (internal k=1→4 draft, §6.2) is a zero-extra-model alternative to MTP/EAGLE-style drafters — but it only exists because the checkpoint is elastic (§3.2); it *requires* per-loop caches per §6 intro, conflicting with last-loop memory savings. QAD (Eq.2) is the Pillar-7 quantization-recovery template; NVFP4 *pretraining* (§3.1) must not be cited as QAD evidence.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict:** Watchlist → Prime Stage-1 Ablation (design pattern only). Adopt the *recipe skeleton* as a controlled ablation, not the 4B numbers: nGPT residuals + 3:1 SWA:full + input-reinjection loop + TBPTL-1 + loop-sampling, at 100–150M, measuring where k saturates at student scale.
- **Concrete Stage-1 ablation (from §§3.1–3.3):** (i) dense nGPT baseline vs looped variant (shared middle block, reinject x each pass per §3.2 recurrence); (ii) k sampled {1,2,3,4} p=0.25 + 0.1 k=1 override, TBPTL depth 1, CE on final pass only; (iii) init raw scales σ₀=0.0177 w/ effective α₀=0.05 (§2), L2 (FP32, ε=1e-6) at Fig.2e boundaries + gated-attn-output & SwiGLU L2 additions (§2); (iv) report quality *and* output-tokens/task vs k — Dory's headline is token reduction (Table 3), so measure attempts-to-solve, not just loss.
- **Concrete Stage-2 checklist (from §§5–6):** ship/evaluate `recurrent_kv_cache_mode` both ways (config default per-loop; last-loop −2.12..+0.42 pts @k=4, Table 6); try self-speculation γ=4 k=1→4 only with per-loop caches (§6 intro) and measure acceptance rate (unreported by Dory); for 4GB targets prefer Q5_K_M/NVFP4-class weights (GGUF file 3.67GB) + last-loop + ≤4K ctx + RAM offload, and *benchmark tok/s on SM75 yourself* — no primary states it (§5.3 DERIVED).
- **QAD replication note (§5.3):** frozen BF16 teacher, quantizer-in-forward student, full-vocab forward-KL Eq.2 on assistant-masked SFT tokens, same-k pairing, hypersphere renormalization after each update — the same-k condition is Dory-specific and easy to miss.
- **Do not copy:** 6T-token scale, 235B judge, 128×GB300 stages, k>4 (Table 1 saturation), or the 12-bench average as a target metric (Table 2 composition caveats, §6).
- **Unresolved (explicit):** (1) hatted-scale raw→effective transforms are figure-only (§3.1); (2) whether Dory renormalizes all matrices per optimizer step as in nGPT source §2.6 [NOT STATED in Dory]; (3) exact parameter count beyond "4B" and gate-projection dim (config gives no field; §5.3 count is DERIVED); (4) absolute tok/s, peak VRAM, SM75 kernel support, NVFP4/MXFP8 checkpoint file sizes [NOT STATED in primaries read]; (5) last-loop × self-speculation combined behaviour [NOT STATED]; (6) any sub-4B scaling evidence for elastic looping (§5.1); (7) self-speculation acceptance rates [NOT STATED].
