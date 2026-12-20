# P24 LFM3-1.7B Technical Report + LiquidAI/LFM3-1.7B-Base card (merged)
- **Source Type:** Primary Paper / Official Lab Tech Report + Official Model Card (merged study — report and Base card/config/API/LICENSE read together)
- **Authors / Lab / Origin:** Liquid AI Team | Liquid AI | US | Nov 2026 (report: `arXiv:2612.00514v1 [cs.LG] 30 Nov 2026`, PDF p.1, "Publication Date: November 30, 2026"; HF API `createdAt: 2026-10-26T16:28:49.000Z`, `lastModified: 2026-12-02T22:32:58.000Z`)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2612.00514 | https://arxiv.org/pdf/2612.00514 | https://huggingface.co/LiquidAI/LFM3-1.7B-Base | `research/pdfs/P24_2612.00514_lfm3.pdf` (1,870,488 B, 88 pp.) | HTML `research/pdfs/P24_2612.00514_lfm3.html` (2,299,213 B) | `research/pdfs/P24_lfm3_readme.md` (12,255 B) | `research/pdfs/P24_lfm3_config.json` (1,454 B) | `research/pdfs/P24_lfm3_api.json` (15,116 B) | `research/pdfs/P24_lfm3_license.txt` (10,574 B) | extracted text `research/pdfs/P24_lfm3_extracted.txt`
- **Pillar(s):** Pillar 5 (Primary), Pillar 2 (Secondary — hybrid attention/KV), Pillar 3 (Secondary — 22T pretraining/mid-training), Pillar 7 (Secondary — 4-bit edge deployment)
- **Project Stage Relevance:** Both — Stage 1 (100M–150M from scratch) as a *tri-hybrid architecture ablation pattern by extrapolation* (report validates it only at 1.73B/22T tokens, §5 below); Stage 2 (0.6B–4B) as an edge-specialist base candidate, **license-gated** (§6 legal blocker — do not treat the weights as permissively adoptable)
- **Recency & Supersession Check:** Current Dec 2026 SOTA for its niche (2B-class on-device hybrid, Nov 30 2026 report). Supersedes Liquid's own LFM2/LFM2.5 backbones on context/KV (Table 3: 262,144 vs 32,768 tokens; §3, compare Table 3 rows) and is presented as the backbone for all six LFM3 releases (Table 1, Fig. 1). No superseding Liquid backbone is named in the sources read this run.
- **Verification Status:** Full Text + Ablations Verified (88-page PDF extracted via pypdf and read, §§1–13 + Tables 1–12/27–28/Figs. 1–11 in detail; README, `config.json`, HF API JSON and `LICENSE` curl-fetched and cross-checked field-by-field). All benchmark/inference numbers **Self-Reported** (Liquid-evaluated, Table 12 caption §7.6; §3.2 edge/serving measurements). Recomputed byte counts are tagged **Derived**. Items absent from all four primary sources are tagged NOT STATED.

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** LFM3-1.7B-Base is a 24-layer *tri-hybrid* backbone — 13 gated short convolutions (kernel 7), 5 sliding-window GQA layers (window 256), 6 global GQA layers with partial RoPE (report §3.1, Table 2, Table 3, Fig. 2) — so only 6 of 24 layers keep a KV cache that grows with context: 12 KiB/token at 16-bit (**Derived**, §5 below; = Table 3), i.e. 1.61 GB decimal at 128K tokens. It was hardware-in-the-loop search-selected (§2) and pre-trained on ~22T tokens with the last ~3.5T as curated mid-training extending context 4K→256K (§5, Table 8). The exact 1.73B claim verifies against the HF API safetensors total (`1,728,801,536`, §3).
- **Why an ML Researcher Cares:** It is the clearest Dec-2026 public example of designing the *layer-type budget itself* around KV growth: conv (fixed state) + SWA (bounded state, W=256) do most local work, global attention is rationed to 1 in 4 layers. That pattern — plus sandwich norm, QK-norm, head-wise output gates and partial RoPE — is directly ablatable at Stage-1 scale, unlike its 22T-token training budget.
- **Supersedes / Competes With:** Liquid LFM2-1.2B/2.6B backbones (Table 3: 16L/10-conv+6-global and 30L/22-conv+8-global, 32K context, 65,536 vocab — LFM3 adds SWA layers, 256K context, 128,000 vocab); competes on quality-per-parameter with Qwen3.5-9B (Self-Reported average 49.37 vs 47.24 over 29 scores, Table 12 — but see §6: this is the *post-trained* text model, not Base, and Liquid ran all evaluations).

## 2. First-Principles Mechanism (Zero Buzzword Soup)
- **Baseline failure 1 — full attention everywhere:** KV cache grows as `2 · n_layers · n_kv_heads · d_head · bytes · L`. At 24 dense GQA layers with this model's head geometry that would be 4× the LFM3 figure (**Derived:** 24 layers × 2,048 B/token/layer = 49,152 B/token = 48 KiB/token, vs 12 KiB/token actual). Long agent contexts (tool outputs, traces) blow a 4GB laptop before 64K tokens.
- **Baseline failure 2 — convolution/recurrence everywhere:** a fixed-size state (gated conv here) is O(1) memory and fast, but cannot retrieve exact distant tokens; the report's own eval still shows long-context retrieval as a weakness even *with* 6 global layers (RULER@128K 65.56 vs Qwen3.5-4B/9B 84.63/87.11, Table 12, Self-Reported).
- **The fix (§§2–3):** automated hardware-in-the-loop search (§2: compile candidates to deployment runtimes, measure speed/peak memory on 14 device/backend combos from Galaxy S26 Ultra/OnePlus 15/Raspberry Pi 5 to cloud CPUs, GPUs, Qualcomm Hexagon NPU; train survivors at proxy scale; iterate) selected gated short convolutions for most layers, then Liquid *replaced some conv layers with SWA* because SWA "gave the best trade-off between quality and speed among the sub-quadratic sequence operators … that we compared" (§3, opening paragraph). Global attention is kept sparse (6/24) and alternating with SWA so no two attention layers are adjacent (§3.1). Head-wise gates, partial RoPE and sandwich norm were retained "only where they improved quality or stability without a meaningful cost in speed" (§3). **Caveat:** no ratio-ablation table (e.g. 13/5/6 vs 16/0/8 vs 10/6/8 at matched params) is stated in the report — the search outcome is asserted, not isolated (§6).
- **Mechanically:** conv layers cache only the last `k−1 = 6` inputs (§3.1); SWA layers cache at most `W = 256` tokens (§3.1 Eq. 2); only global layers attend/cache unboundedly. Hence KV/token is set by the global-layer count alone, while local modelling is offloaded to the other 18 layers.

## 3. Exact Method, Math & Implementation Spec

### 3.1 Tri-hybrid composition — verified in 4 independent places (scout claim: 13 + 5 + 6)
| Source | Statement |
|---|---|
| Report §3.1 + Fig. 2 (bottom pattern) | "gated short convolutions in 13 layers, sliding-window GQA in 5, and global GQA in 6" of 24 |
| Report Table 2 (search targets) | "24 layers: 13 gated short convolutions (k=7), 5 sliding-window GQA layers (W=256), 6 global GQA layers with partial RoPE, head-wise output gates, sandwich normalization" |
| Report Table 3 | `Layers (conv / SWA / global) 24 (13 / 5 / 6)` |
| Card README "Model details" table | "24 layers: 13 gated short convolutions, 5 sliding-window attention, 6 global attention" |
| `config.json` `layer_types` (counted this run) | **conv ×13, sliding_attention ×5, full_attention ×6** = 24 = `num_hidden_layers` |

Exact `layer_types` sequence (config order, layer 1 first; C=conv, S=sliding, G=global/full):
```
C C G C S C G C S C G C S C G C S C G C S C G C
```
i.e. positions: G at layers 3,7,11,15,19,23; S at 5,9,13,17,21; conv elsewhere, including layers 1–2. This matches Fig. 2's printed pattern and §3.1 ("Convolutions occupy the first two positions and every second position after them, so no two attention layers are adjacent. The attention layers alternate between global and sliding-window"). Report p.1 abstract paraphrases this as "only a quarter of its layers keep a cache that grows with context" (6/24).

### 3.2 SWA window size — scout flag resolved: W = 256 tokens (NOT on the card; in report + config)
- Report Table 2: `W=256`; §3.1 Eq. 2: sliding set `{s : t−W < s ≤ t}` "with window W = 256"; Table 3 row `Sliding window W — 256`; Fig. 2 caption `S sliding-window GQA, W=256 (5)`.
- `config.json`: `"sliding_window": 256`.
- Card README: **no window value stated** (scout flag correct for the card alone) — the 256 figure comes from the report/config, not the card.

### 3.3 Sequence operators (report §3.1, Eqs. 1–4, Fig. 2)
Each of the 24 layers = sequence operator + SwiGLU FFN, each wrapped in sandwich RMSNorm with residual (Eq. 4 below). `d_model = 2048`, FFN dim `7680` (Table 3; config `hidden_size: 2048`, `intermediate_size: 7680`).

**Gated short convolution (Eq. 1)** — the LFM2 block with longer kernel, `k=7` (up from LFM2's `k=3`):
```
(B, C, h̃) = Linear_in(h)          Linear_in: R^d → R^{3d}, applied at every position
z = Conv_k(B ⊙ h̃)                causal depthwise convolution, kernel k=7
o = Linear_out(C ⊙ z)
```
Decoding caches only the last `k−1 = 6` inputs per conv layer (§3.1). Config: `conv_L_cache: 7`, `conv_bias: false`. (⊙ = element-wise multiplication; `B`, `C` are input-dependent gates.)

**Gated GQA, global or sliding (Eq. 2 + Eq. 3):** `H=16` query heads, `G=4` KV heads, `d_h=128` (Table 3; config `num_attention_heads: 16`, `num_key_value_heads: 4`, `head_dim: 128`). Q/K per-head RMSNorm (QK-Norm). Head `h`, group `g(h)`:
```
a_t^(h) = Σ_{s∈S(t)} softmax_s( ((R_t q_t^(h))^T (R_s k_s^(g(h)))) / √d_h ) · v_s^(g(h))
S(t) = {s : s ≤ t}                    global
     | {s : t−W < s ≤ t},  W = 256    sliding window
```
Head-wise output gate (Eq. 3), computed from the layer input `x_t`, one sigmoid scalar per head, `+d·H` params/layer:
```
o_t = W_O [ γ_t^(1) a_t^(1), …, γ_t^(H) a_t^(H) ],    γ_t^(h) = σ(w_h^T x_t)
```
Rationale stated in report: a head can switch itself off (`γ→0`) instead of attending to an uninformative token — linked to fewer activation outliers for low-bit deployment and improved training stability (§3.1, citing Bondarenko et al. 2023; Qiu et al. 2025).

**Partial RoPE:** global layers rotate only half of each head (config `rope_parameters.full_attention: {partial_rotary_factor: 0.5, rope_theta: 1000000.0}`; Table 3 `ρ = 0.5, b = 10^6`): "The 32 highest-frequency pairs keep the frequencies of full-dimension RoPE, and the 32 lowest-frequency pairs are left unrotated" (§3.1). SWA layers use full RoPE, base `10^4` (Table 3; config `rope_parameters.sliding_attention: {rope_theta: 10000}`, no partial factor ⇒ full). Report text-extraction renders bases as `106`/`104` (superscript loss); config values above are authoritative.

**Sandwich normalization (Eq. 4):** each sublayer normalized at input *and* output, each `N_j` an RMSNorm with its own scale:
```
u = h + N_2(Mixer(N_1(h))),    h′ = u + N_4(FFN(N_3(u)))
```
Config: `use_sandwich_norm: true`, `norm_eps: 1e-05`. Final RMSNorm before the LM head (§3.1).

```
input ─► Embedding ─► [×24:  N1─►(conv k=7 | gated GQA)─►N2─►+res ─► N3─►SwiGLU FFN─►N4─►+res] ─► final RMSNorm ─► Linear (tied)
pattern: C C G C S C G C S C G C S C G C S C G C S C G C        (C=conv×13, S=SWA W=256×5, G=global partial-RoPE×6)
```

### 3.4 Parameters, vocabulary, tying — 1.73B verified three ways
- **API safetensors (exact):** `safetensors.parameters.BF16 = 1728801536`, `safetensors.total = 1728801536` (`P24_lfm3_api.json`) ⇒ **1,728,801,536 params = 1.7288B**, rounded to 1.73B on the card/report/Table 1.
- **Report §3.1 breakdown:** "Of the 1.73B parameters, 262M are in the tied embedding matrix, 1.13B in the FFNs, 218M in the convolution operators, and 116M in the attention operators" (components round to 1.726B, **Derived** sum — rounding, not a discrepancy with the exact API total).
- **Derived embedding check:** `128,000 × 2,048 = 262,144,000` ≈ report's 262M — consistent *only because embeddings are tied* (one matrix serves input+output).
- **Vocab/tied config verify:** `config.json` `"vocab_size": 128000`, `"tie_word_embeddings": true`; Table 3 `Vocabulary 128,000`; card "Vocabulary: 128,000 tokens"; §3.1 "final RMSNorm … before the language-model head, whose weights are tied to the input embeddings"; Table 3 caption "Both LFM3 and LFM2 use QK-Norm and tied embeddings."
- **Tokenizer (§3.1):** 128K-entry byte-level BPE from LFM2.5-8B-A1B, "built by continuing the merges of the 65K LFM2 tokenizer on a multilingual corpus"; claimed 2.4× fewer tokens for Hindi, 4.0× fewer for Thai vs LFM2 tokenizer (Self-Reported, no table). 16 text languages listed (English, Arabic, Chinese, French, German, Italian, Japanese, Korean, Portuguese, Spanish, Vietnamese, Thai, Indonesian, Hindi, Russian, Polish) — matches card `language` frontmatter and API `cardData.language`.
- Context: `max_position_embeddings: 262144` (config) = Table 3 `Context length 262,144` = card "256K tokens (input + output)".

### 3.5 Pre-training: 22T tokens, last 3.5T curated mid-training to 256K — verified
Report §5 + Fig. 9 + Table 8 (card README "Training" section states the same stages in its figure alt-text and bullets):

| Phase | Stage/data emphasis | Tokens | Context |
|---|---|---:|---:|
| Main pre-training | Web and synthetic data | ~15T | 4,096 |
| Main pre-training | Code, mathematics, science | 3T | 4,096 |
| Mid-training | Curated, higher-quality data, agentic traces + tool calls | 3T | 32,768 |
| Extension | (long-context) | 500B | 131,072 |
| Extension | (long-context) | 50B | 262,144 |
| **Total** | | **~22T** | |

- §5: "about 22T tokens in two phases. The main phase covers about 18T tokens, all at a 4K-token context. The mid-training phase covers the last 3.5T tokens and extends the context window from 4K to 256K tokens."
- §5.2: mid-training "includes chat data with and without thinking traces, formatted with the same chat template as the post-trained LFM3-1.7B" — so Base already follows the chat template and starts a `<think>` trace by default when prompted through it (card README "Inference" repeats this; `enable_thinking=False` prefills an empty trace).
- Context extension detail (§5.2): three steps — 3T@32K, 500B@128K, 50B@256K; global-layer RoPE base *not* changed during extension; "Only the six global layers see the full context, while the sliding-window and convolution layers work on the same local spans at every context length."
- Data emphasis delta vs LFM2 (§5.1): more scientific papers, repository-level code, math, wider knowledge sources; multilingual covers the 16 languages.
- **NOT STATED for Base pre-training:** optimizer, peak LR/schedule, batch size, warmup, data proportions per source, dedup/decontamination recipe. §5 is ~1 page with no hyperparameter table. (Muon/AdamW/LR values elsewhere in the report belong to vision/audio mid-training and to *post-training* of LFM3-1.7B — e.g. SFT AdamW β₂=0.95, wd 0.1, Table 9 — and must not be cited as the Base pre-training recipe.) Token stages sum to ~21.55T (**Derived**) vs the stated "~22T"/"about 22T" — Fig. 9 caption explicitly says counts are approximate and "sum to about 22T".
- Post-trained text model (for §4 context, Fig. 1/§7): Base → SFT → Mixed RL → MOPD (multi-domain on-policy distillation from 6 specialist RL teachers) → Agentic RL = `LFM3-1.7B`. Card: "Post-training from this checkpoint (SFT, mixed RL, multi-domain on-policy distillation, and agentic RL) produces LFM3-1.7B."

## 4. Verified Empirical Evidence & Ablations
All numbers below **Self-Reported** (author-run; Table 12 caption: "All models are evaluated by Liquid AI and served the same way (vLLM, BF16, full context length)"). No independent replication is cited in the sources read. **Critical scope note: every quality benchmark in §4 is the post-trained `LFM3-1.7B`, not `LFM3-1.7B-Base`. The Base card/report §5 state no Base quality-benchmark table** (mid-training checkpoints were evaluated with/without reasoning per §5.2, but no scores are printed there).

### 4.1 Text quality (Table 12, §7.6; vLLM BF16, temp 0.6/top-p 0.95 unless noted; unweighted mean of 29 scores)
| Model | Params (Table 12) | Average (29) |
|---|---:|---:|
| **LFM3-1.7B (final, Agentic RL)** | 1.7B | **49.37** |
| ↳ its SFT checkpoint | — | 30.08 |
| ↳ + Mixed RL | — | 43.37 |
| ↳ + MOPD | — | 46.69 |
| Qwen3.5-9B | 9.7B | 47.24 |
| MiniCPM5-2B | 2.5B | 39.19 |
| Qwen3.5-4B | 4.7B | 39.27 |
| Gemma 4 E4B | 8B | 31.74 |
| LFM2.5-2.6B | 2.6B | 31.55 |

Highlights (Self-Reported, Table 12/§7.6 text): agents avg 44.4 vs Qwen3.5-9B 37.9; AutomationBench 41.29 vs 15.10; leads BFCL V4 + ToolSandbox, best on all 4 instruction-following scores; GPQA Diamond 63.37 vs 80.40 (knowledge still scales with size); RULER@128K 65.56 vs 84.63 (Qwen3.5-4B) / 87.11 (9B), up from LFM2.5's 1.15; AA-Omniscience index +0.50 (only positive) but accuracy 7.07 (lowest of six) with 92.93 non-hallucination rate — i.e. it abstains rather than guesses (§7.6). Stage attribution (§7.6, Self-Reported): Mixed RL brought most IF/tool gains (IFBench 48.16→72.45, BFCL 58.52→68.22); MOPD brought LiveCodeBench Pro 6.29→30.54, τ³-bench 56.36→68.19, RULER 60.55→67.47; Agentic RL then improved agentic coding/tool use.

### 4.2 Edge inference (llama.cpp, QAD-Q4_0 GGUF of post-trained LFM3-1.7B, batch 1, 100 gen tokens — §3.2, Tables 4–5, Fig. 3; Self-Reported)
- 32K context (Table 4): LFM3-1.7B prefill/decode/peak-mem = 3,799 tok/s, 129.7 tok/s, 2.75 GB (AMD Ryzen AI Max+ 395); 8,025 / 230.5 / 2.25 GB (Apple M5 Max); 1,054 / 43.7 / 1.90 GB (iPhone 17 Pro) — highest throughput + lowest memory on all three; vs best baseline per metric: prefill 2.51–2.80×, decode 1.85–2.77×, memory 1.40–1.66× less. Baselines (MiniCPM5-2B, Qwen3.5-4B/9B, Gemma 4 E4B) are all larger (2.5B–9.7B).
- 128K prompt (Table 5): still fastest decode at every length; baselines killed (signal 9) on iPhone at 128K; LFM3-1.7B ran full 262,144-token prompts at 5.24 GB peak (§3.2). Build confound stated in report: LFM3 used Liquid's llama.cpp fork (commit `03b8373`, later merged upstream b11960); baselines used release b11744.
- Architecture speed claim (§3 opening): normalized by parameter count, "decodes as fast as LFM2-1.2B on short prompts and about 25% faster with 8K tokens in context, averaged over seven CPU and on-device GPU targets … (llama.cpp, Q4 0, batch size 1)" (Self-Reported).
- GPU serving (Fig. 4a, §3.2): 1× NVIDIA B300, SGLang 0.5.22 BF16, 1,024-in/256-out: 41,710 output tok/s at 1,024 concurrent requests vs 32,170 (MiniCPM5-2B), 16,050 (Gemma 4 E4B), 14,160 (Qwen3.5-4B), 10,140 (Qwen3.5-9B). Fig. 4b–c latency panels explicitly compare *systems* (LFM3 via Liquid RIPL vs baselines via vLLM) — Liquid discloses this confound.

### 4.3 Quantization (Table 28, §12; post-trained LFM3-1.7B on 4 benchmarks, Self-Reported)
| File | Size | Avg (GPQA-D, IFBench, IFStruct, MATH-500) | Δ vs BF16 |
|---|---:|---:|---:|
| BF16 | 3.47 GB | 81.8 | — |
| Q8_0 | 1.85 GB | 81.4 | −0.4 |
| Q5_K_M | 1.26 GB | 80.9 | −0.9 |
| Q4_K_M | 1.10 GB | 79.2 | −2.6 |
| Q4_0 PTQ (not released) | — | 77.9 | −3.9 |
| **QAD-Q4_0** | **1.05 GB** | **80.4** | **−1.4** |

QAD (§12): student simulates Q4_0 linears (incl. attention gates), Q6_K tied embedding, Q8_0 activations; STE gradients; forward-KL loss on SFT mixture; 20B tokens, AdamW peak LR 1×10⁻⁵→1×10⁻⁷. Report: QAD "closes about 64% of the quality gap from naive PTQ" for LFM3-1.7B. Table 27 formats: **LFM3-1.7B-Base is released BF16-only** (no GGUF/FP8/NVFP4 in Table 27) — any 4-bit Base file is user-quantized, unlike the post-trained model's released QAD-Q4_0.

**4-bit ~1GB claim — source attribution (both, but different referents):**
- *Card (Base):* README line: "**Designed for the edge:** at 4-bit precision, it takes about 1 GB of memory, so it fits on any phone or laptop." This is a card-level claim about the Base checkpoint at 4-bit; no Base 4-bit file is listed in Table 27.
- *Report (post-trained model):* Table 28 QAD-Q4_0 file = **1.05 GB** — the measured file behind the "~1 GB" figure for LFM3-1.7B (not Base). Pure weight arithmetic (**Derived**): 1,728,801,536 params × 0.5 B = 0.864 GB, + scales/metadata/Q6_K embedding ⇒ ~1 GB plausible.
- Do not cite "1.05 GB" as a measured Base file size; cite card quote for Base claim + Table 28 for the post-trained QAD file.

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)

- **Tested at ≤1B / ≤4B?** Yes at exactly one scale: 1.73B (API total 1,728,801,536), ≤4B ✓ — but on **~22T tokens ≈ 12,700 tokens/param (Derived: 22×10¹²/1.7288×10⁹)**, i.e. ~600× Chinchilla-optimal. Nothing in the report validates the tri-hybrid ratio, W=256, k=7, sandwich norm, or partial RoPE at 100M–150M, nor at student token budgets (≤100B). The hardware search (§2) trained candidates "at proxy scale" but proxy scale/results are NOT STATED.
- **Expected behavior at 100M–150M (Stage 1):** the *pattern* (majority fixed-state mixers + rationed global attention) should transfer as an ablation hypothesis — its KV advantage is arithmetic, not scale-dependent (see below). But three LFM3 choices do **not** scale down naively: (1) **vocab 128,000 tied is untenable at 100M** — at `d=2048` the embedding alone is 262M params (15% of the 1.73B); at Stage-1 widths a 128K tied matrix would dominate the parameter budget (cf. P15 vocab laws) — use 32–64K vocab for the Stage-1 ablation and treat vocab as a separate axis; (2) head geometry 16×128 with only 4 KV heads was co-designed with `d=2048` — re-derive heads/width at 100M rather than copying; (3) 22T-token overtraining quality effects (knowledge, IF) will not appear at ≤100B tokens — expect the *efficiency* ordering (KV/tok, tok/s) to transfer, not the Table 12 capability ordering.
- **Expected behavior at 0.6B–4B (Stage 2):** this is the model's native regime; a 1.7B-class tri-hybrid base is directly usable for CPT/SFT specialization (card positions Base exactly for "heavy fine-tuning… language-specific or domain-specific assistants, training on proprietary data"). Subject to §6 license gate.

**KV-cache — exact recompute (Derived, cross-checked against report):**
```
KV/token (growing cache) = n_global_layers × 2 (K+V) × n_kv_heads × d_head × 2 bytes (16-bit)
                         = 6 × 2 × 4 × 128 × 2
                         = 12,288 B/token = 12 KiB/token
```
- Matches Table 3 `KV cache per token (16-bit) 12 KiB` and §3.1 "12 KiB per token at 16-bit precision, the same as LFM2-1.2B despite eight more layers (Table 3)"; Table 3 caption: "counts keys and values of all layers whose cache grows with context, at 2 bytes per element."
- **128K check (the scout "~1.6GB" claim):** 12,288 × 131,072 = **1,610,612,736 B = 1.61 GB decimal (1.50 GiB)** — report §3.1/Abstract/§1 round this to "1.6 GB" ✓ (decimal GB, not GiB — an auditor quoting GiB must say 1.5 GiB). Comparators in same sentence (§3.1, computed from public configs): Qwen3.5-4B 4.3 GB, MiniCPM5-2B 5.6 GB at 128K.
- **256K (full context):** 12,288 × 262,144 = 3,221,225,472 B = **3.22 GB decimal (3.00 GiB)**. The "~1.6GB" headline is a 128K figure; at the model's full 256K context the growing KV alone is ~3.2 GB.
- SWA bounded cache (**Derived**, not in the 12 KiB/token growing figure): 5 layers × 256 tokens × 2 × 4 × 128 × 2 B = 2,621,440 B ≈ 2.50 MiB fixed. Conv fixed state: 13 layers × last 6 inputs (§3.1; config `conv_L_cache: 7`) — byte total implementation/dtype-dependent, NOT STATED in report; do not fold it into KV/token.
- Measured overhead (§3.1, Fig. 3): on Apple M5 Max (llama.cpp), peak memory grows **14.1 KiB/token** between 32K–128K for LFM3-1.7B — 2.1 KiB/token above the 12 KiB KV (**Derived** difference; report: "in each case 2.1 to 2.2 KiB more than the KV cache"). Budget with the 14.1 slope for real serving, not 12.0.

**4GB VRAM / 16GB RAM laptop feasibility (GTX 1650 Ti axis):**
- BF16 weights alone: 3.47 GB file (Table 28, post-trained; Base BF16 safetensors ≈ 1.7288B×2 B = 3.46 GB **Derived**) — leaves <0.6 GB under 4GB before KV/activations ⇒ **BF16 at long context does not fit 4GB VRAM**. At 128K: 3.47+1.61 = 5.08 GB weights+KV (**Derived**) before overhead.
- Q4_0 (1.05 GB file, Table 28) + KV: 32K ⇒ ~1.45 GB, 128K ⇒ ~2.66 GB, 256K ⇒ ~4.27 GB (**Derived** sums) + runtime overhead (~2.1 KiB/token measured slope) + activations. Consistent with measured peaks (Table 4, 32K: 1.90–2.75 GB across devices; Table 5, 128K: 3.33–4.47 GB, Q4_0, includes weights+KV+overhead on those devices). Laptop verdict: Q4_0 fits 4GB up to ~128K context; 256K context does not fit alongside Q4 weights in 4GB VRAM (use 16GB host RAM offload / shorter context). Note Table 27: Base has **no released GGUF** — the 4GB path for Base requires your own PTQ/QAD and validation (§4.3 recipe is for the post-trained model).
- Device support for GTX 1650 Ti (SM75): **NOT STATED** anywhere in report/card for LFM3 — tested devices are Ryzen AI Max+ 395, Apple M5 Max/Pro, iPhone 17 Pro, Galaxy S26 Ultra, B200/B300, H100/MI325X (Tables 4–5/15/26). Do not claim SM75 llama.cpp performance from this source.
- Host-RAM offload tables: none (no lookup/conditional-memory component — embeddings are tied dense, §3.4).

**Verbosity & wall-clock (Axis 4):**
- Base: output-length behavior NOT STATED (no Base generation-length table). Base *does* emit a thinking trace by default through its chat template (§5.2/card) — budget for think-token overhead unless `<think></think>` is prefilled, and note §6: "the model follows this less consistently on reasoning-heavy tasks" (report §6, post-trained models).
- Post-trained model (cautionary, Self-Reported): MOPD raised mean response length ~30% (Fig. 11: 7.4K→9.6K mean tokens over AIME/GPQA/IFBench/MMLU-Pro; math responses +64% with +18.78 AIME points, §7.6). Mixed RL's length bonus cut GPQA responses ~⅓. If Stage 2 copies MOPD-style distillation, length-control (length bonus / Dr.GRPO-style) is not optional.
- Repetition loops are a documented failure of the SFT stages: ~20.5% of sampled responses looped pre-Antidoom, 0.4% after (§7.1) — a Base-derived chat model needs an anti-loop check, not just benchmark scores.

## 6. Failure Modes, Gotchas & Benchmaxxing Risks

### 6.1 LEGAL BLOCKER — license is *not* permissive (read before any adoption decision)
**HF API field verbatim** (`P24_lfm3_api.json` → `cardData`; also tags contain `license:other`, README frontmatter lines 3–5 identical):
```
license: other
license_name: lfm1.0
license_link: LICENSE
```
Card Model-details table: `License: LFM Open License v1.0` (linking the `LICENSE` file, fetched as `P24_lfm3_license.txt`, 71 lines).

Key clauses quoted from that LICENSE file (line numbers = fetched file):
- §1 definitions (L27, L33): `"Commercial Use" shall mean any use of the Work for direct or indirect commercial advantage or monetary compensation.` / `"Threshold" shall mean annual revenue of 10 million United States dollars ($10,000,000) or more.`
- §2 Copyright grant (L35): `Subject to the terms and conditions of this License, including the Commercial Use limitation set forth in Section 5, each Contributor hereby grants to You a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable copyright license to reproduce, prepare Derivative Works of, publicly display, publicly perform, sublicense, and distribute the Work…` (§3 patent grant carries the same §5 condition.)
- §5 Commercial Use Limitation (L51–57), verbatim:
  > `(a) The rights granted under this License for Commercial Use are conditioned upon You or Your Legal Entity not exceeding the Threshold.`
  > `(b) Any Commercial Use of the Work or a Derivative Work by a Legal Entity that exceeds the Threshold is not licensed under this Agreement.`
  > `(c) The Threshold shall not apply to a Qualified Non-Profit Organization's use of the Work or a Derivative Work for Non-Commercial or Research Purposes.`
- §4 Redistribution (L39–49): must give recipients a copy of the License, mark modified files, retain copyright/patent/trademark/attribution notices, include NOTICE attributions if present.
- §8 (L63): Work provided `"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND`.
- §11 Termination (L69): `This License will terminate automatically and immediately if You fail to comply with any of its terms and conditions. Upon termination, You must cease all use of the Work and any Derivative Works and delete all copies in Your possession.`

**Blocker analysis (not legal advice — flag for human legal review):** commercial use by an entity (including controlled affiliates per the §1 "Legal Entity"/control ≥50% definition, L11) exceeding the $10M-annual-revenue Threshold is *not licensed at all* (§5b) — i.e. a >$10M-revenue company (or anyone commercializing through one) needs a separate agreement with Liquid AI, Inc. This is incompatible with treating Base as an Apache/MIT-style default Stage-2 base for unrestricted open-source redistribution. Edge ambiguity **[UNRESOLVED]**: §1 defines Threshold as revenue "of $10,000,000 or more" (≥) while §5a conditions on "not exceeding the Threshold" — treatment of an entity at exactly $10.0M revenue is ambiguous on the text. The Qualified Non-Profit carve-out (§5c) applies only to Non-Commercial or Research Purposes (§1, L29–31). **Architectural adoption (re-implementing the tri-hybrid pattern from scratch at Stage 1) carries none of this weight-license risk; weight adoption does.** Manifest note "LICENSE lfm1.0 (other) - legal check manual queue" is confirmed and remains open.

### 6.2 Technical/benchmaxxing risks
- **Headline average is post-trained-model, Liquid-evaluated:** 49.37 (Table 12) reflects SFT+MixedRL+MOPD+AgenticRL on top of Base, evaluated by Liquid itself on vLLM/BF16 with temp 0.6/top-p 0.95 and *no output limit*. It is not a Base-model capability claim and not independently verified in these sources. The unweighted 29-score mean mixes agent/tool/IF/code/knowledge/long-context groups.
- **Knowledge/retrieval ceilings are explicit:** GPQA-D 63.37 vs Qwen3.5-9B 80.40; HLE (no tools) 7.17 (lowest-quartile); RULER@128K 65.56 vs 84.63/87.11; agentic coding avg 26.4 vs 34.7 (Qwen3.5-9B) (§7.6). Report's own recommendation: "not for agentic coding or complex multi-step reasoning"; use retrieval/search for knowledge-heavy tasks (§7.6). AA-Omniscience "win" is an abstention artifact (accuracy 7.07, lowest; index +0.50 via non-hallucination 92.93).
- **Serving comparisons are partly system comparisons:** Fig. 4b–c (RIPL vs vLLM) and §3.2 (Liquid llama.cpp fork `03b8373` vs upstream b11744 for baselines) are disclosed confounds — tok/s ratios (2.51–2.80× prefill etc., Table 4) are not pure architecture effects.
- **No isolating ablation for the tri-hybrid itself:** the report documents the hardware-search *outcome* (§2/Table 2) and states SWA beat other sub-quadratic operators on quality/speed trade-off (§3, citing Fichtl et al. 2026), but prints no matched-parameter 13/5/6-vs-alternatives table, no W sweep (e.g. 256 vs 512/1024), no k sweep, and no partial-RoPE/gate/sandwich ablation numbers at 1.7B. Each ingredient's individual contribution is **NOT STATED** quantitatively — Stage-1 must measure them, not inherit them as proven.
- **Replication gaps:** Base pre-training optimizer/LR/batch/data mix NOT STATED (§3.5); search proxy scale/budget NOT STATED (§2); tokenizer compression gains (Hindi/Thai) asserted without a table (§3.1).
- **Looping/verbosity traps:** SFT repetition loops ~20.5%→0.4% only after the Antidoom/FTPO step (§7.1, LoRA rank 512, ~12K pairs, stop at 35% chosen-win — past that "makes the model loop more"); MOPD +30% response length (§7.6/Fig. 11). A from-Base chat model inherits template/think behavior (§5.2) without these fixes.
- **Context ≠ usable context:** 256K is supported (262,144, config) and extension-trained with only 50B tokens at 256K (Table 8), yet RULER@128K (65.56) trails Qwen3.5 models by ~20 points (Table 12) — headline context length overstates effective retrieval.
- **Custom code dependency:** card requires `trust_remote_code=True` (config `auto_map` → `configuration_lfm3.py`/`modeling_lfm3.py`, `transformers_version 5.12.1`); pinned to Liquid's modeling code — budget for porting `layer_types` semantics into our own stack rather than importing weights blindly (also the license-safe path, §6.1).

## 7. Interactions & Conflicts With Other Pillars
- **Pillar 2 (hybrid/KV):** LFM3's conv+SWA+global rationing is a third hybrid family beside GDN-based hybrids (P12 Gated DeltaNet theory; Olmicro/Qwen 3:1–4:1 GDN layouts in B02/B03 dossiers). LFM3 uses *gated depthwise conv* (Eq. 1), not a delta-rule recurrence — do not conflate "gated" operators. Its KV/token (12 KiB, Derived §5) is the clean comparator for Stage-1 dense/GDN/tri-hybrid ablations. MiMo-style 5:1 SWA:GA (REF R18) is a cousin pattern (SWA-heavy) — LFM3 adds conv as the majority operator instead.
- **Pillar 1 (architecture fundamentals):** sandwich norm (Eq. 4, Ding et al. 2021 lineage), QK-Norm RMS, tied embeddings, head-wise sigmoid output gates (d·H params/layer), partial RoPE (ρ=0.5 global / full SWA) — each is a separable Stage-1 toggle; none is ablated individually in the report (§6.2), so adopt as hypotheses, not defaults.
- **Pillar 3 (data/curriculum):** two-phase pretrain (~18T@4K) → curated mid-train with agentic traces/tool calls + chat-format data → 3-step context extension (32K/128K/256K) with *unchanged* global RoPE base (Table 8, §5.2). The "mid-train as capability+context phase" lesson transfers to student scale even though token counts do not; WSD/cooldown analog: extension stages are anneal-like, but no LR schedule for Base is stated to copy.
- **Pillar 5:** this dossier is the P5 tiny-report exemplar for Liquid lineage (LFM2→LFM3); Table 3 gives the exact LFM2→LFM3 deltas (+8 layers, half the heads at 2× width, FFN 8192→7680, vocab 65,536→128,000, ctx 32,768→262,144).
- **Pillar 6 (OPD/RL):** post-trained model's MOPD-from-6-teachers + GRPO-style mixed/agentic RL (§7, Tables 9–12) is Stage-2-relevant, but its +30% verbosity (§7.6) and Antidoom loop fix (§7.1) are required companions, not optional extras. Base itself is pre-chat-template only via mid-training data (§5.2).
- **Pillar 7 (quantization):** QAD recipe (§12: simulated Q4_0/Q6_K embedding/Q8_0 activations, STE, forward-KL, 20B tokens) closes ~64% of PTQ gap at 1.05 GB (Table 28) — the template for making a Stage-2 specialist fit 4GB; note Base ships BF16-only (Table 27), so QAD must be run by us (and license-checked, §6.1).
- **Conflicts:** (i) 128K tied vocab vs P15 vocab-scaling laws at small scale (§5); (ii) LFM Open License §5 vs any permissive-redistribution plan for weights (§6.1) — architecture re-implementation avoids the conflict, weight reuse does not; (iii) SWA W=256 + conv locality vs retrieval-heavy tasks — only 6 global layers carry long-range memory (RULER gap, Table 12).

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict:** **Prime Stage 1 Ablation** (architecture pattern, re-implemented from scratch) / **Watchlist for Stage 2 weights** — do NOT adopt `LFM3-1.7B-Base` weights as the default open Stage-2 base until the §6.1 license gate is cleared by a human (>$10M-revenue commercial use "not licensed", LICENSE §5b). The *pattern* is adoptable today; the *checkpoint* is license-encumbered.
- **Stage-1 ablation (from-scratch, student scale):** implement the tri-hybrid as a controlled axis at 100M–150M — e.g. (a) dense GQA baseline, (b) conv+global only (LFM2-style), (c) conv+SWA(256)+global at LFM3-like ratios scaled to depth (13:5:6 proportions, alternating, no adjacent attention, first two layers conv), (d) GDN-hybrid comparator (P12) — with vocab reduced to 32–64K (128K tied is a 1.73B-scale choice, §5; report §3.1 breakdown 262M embedding). Hold params/FLOPs/tokens fixed; measure ppl + retrieval (needle/RULER-subset) + KV B/token + tok/s at 4K/32K. Report-derived expectations to test: KV/token ∝ global-layer count only (12 KiB/token at 6 globals, §5 formula); SWA W and conv k as independent sweeps (report states neither sweep — §6.2).
- **Implementation notes (PyTorch, from report equations/config — no weights copied):**
  - Gated conv block (Eq. 1): `Linear_in: d→3d` → split `(B, C, h̃)` → causal depthwise `Conv1d(k=7, groups=d)` on `B⊙h̃` → `Linear_out(C⊙z)`; cache last 6 inputs in decode. Config anchors: `conv_L_cache=7`, `conv_bias=False`.
  - GQA block (Eqs. 2–3): 16Q/4KV heads, `d_h=128` at 1.73B (re-derive at Stage-1 width), QK RMSNorm, per-head sigmoid gate `σ(w_hᵀx_t)` before `W_O` (+`d·H`/layer), SWA mask `t−256 < s ≤ t`, global layers partial RoPE ρ=0.5 base 10⁶, SWA layers full RoPE base 10⁴ (config `rope_parameters`).
  - Sandwich norm (Eq. 4) around *both* mixer and FFN with separate RMSNorm scales, `norm_eps=1e-5`; final RMSNorm → tied head (`tie_word_embeddings=True`).
  - Layer pattern string to encode as config: `C C G C S C G C S C G C S C G C S C G C S C G C` (config `layer_types` vocab: `conv`/`sliding_attention`/`full_attention`, `sliding_window=256`, `max_position_embeddings=262144` at full scale).
  - Training-curve lesson (Table 8/§5.2): reserve a curated mid-training slice + staged context extension (4K→32K→128K→256K in report) with RoPE base unchanged and only global layers seeing full context — replicate the *staging* at student tokens, ignore the 22T counts.
- **Stage-2 path if license clears:** CPT/SFT from Base per card positioning (domain/language specialization, proprietary-data training), then our own QAD pass following §12 (simulated Q4_0 + Q6_K tied embedding, forward-KL, ~20B-token-scale budget scaled down) targeting ≤1.05 GB Q4_0 weights (Table 28) + 12 KiB/token KV ⇒ ~128K context within 4GB VRAM (**Derived**, §5), with Antidoom-style loop check (§7.1) and length control (§7.6) before any MOPD. Validate SM75/GTX 1650 Ti ourselves — NOT STATED in report.
- **Verified open-source links (this run):** report https://arxiv.org/abs/2612.00514 (PDF `research/pdfs/P24_2612.00514_lfm3.pdf`); Base card/config/API/LICENSE under `research/pdfs/P24_lfm3_*`; HF repo `LiquidAI/LFM3-1.7B-Base` (custom code `modeling_lfm3.py`/`configuration_lfm3.py`/`lfm3_conv.py` in API sibling list — read as spec reference only; weight reuse gated by §6.1).
