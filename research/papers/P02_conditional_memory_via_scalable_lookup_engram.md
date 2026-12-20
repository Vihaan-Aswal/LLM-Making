# P02 Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models (Engram)
- **Source Type:** Primary Paper
- **Authors / Lab / Origin:** Xin Cheng, Rui Tian, Wangding Zeng, Damai Dai, Qinyu Chen, Bingxuan Wang, Zhenda Xie, Kezhao Huang, Xingkai Yu, Chengqi Deng, Shangyan Zhou, Chenggang Zhao, Zhewen Hao, Yukun Li, Han Zhang, Zhengyan Zhang, Yixuan Wei, M. Y Xu, Huishuai Zhang, Dongyan Zhao, Wenfeng Liang | DeepSeek-AI (2) and Peking University (1) | China | Jan 2026 (arXiv v1 12 Jan 2026; v2 12 Jul 2026, PDF p.1)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2601.07372 | `research/pdfs/P02_2601.07372_engram.pdf` (v2, 35 pp.; HTML snapshot also fetched to `research/pdfs/P02_2601.07372_engram.html`)
- **Pillar(s):** Pillar 1 (Primary), Pillar 2 (Secondary), Pillar 5 (Secondary), Pillar 7 (Secondary)
- **Project Stage Relevance:** Both — Stage 1 as a controlled from-scratch ablation (dense vs. MoE vs. Engram at iso-active-params), Stage 2 as a host-RAM-offloadable capacity axis for a 0.6B–4B specialist on 4GB VRAM
- **Recency & Supersession Check:** Current Dec 2026 SOTA for conditional memory / n-gram lookup; the paper itself positions Engram against OverEncoding, SCONE, Per-Layer Embeddings (Gemma), and STEM/L3/DeepEmbed (§7, pp.19–20). Checked 13 Dec 2026 against the arXiv listing (https://arxiv.org/abs/2601.07372, submission history: v1 12 Jan 2026, v2 12 Jul 2026); latest version as of Dec 2026 is v2 (12 Jul 2026), the version downloaded and verified here (`research/pdfs/P02_2601.07372_engram.pdf`).
- **Verification Status:** Full Text + Ablations Verified (PDF text extracted and read end-to-end, §§1–8 + Appendices A–C, Tables 1–6, Figs. 1–8). All benchmark numbers **Self-Reported** by the authors; no independent replication is reported in the paper. Code link given in Abstract: https://github.com/deepseek-ai/Engram

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** Engram adds a second sparsity axis — *conditional memory* (sparse hashed n-gram embedding lookup, O(1) per token) — alongside MoE's *conditional computation*, and shows the two are complements, not substitutes. Under a fixed total-parameter and per-token-FLOP budget, allocating ~20–25% of the inactive ("sparse") parameter budget to a hashed 2/3-gram table instead of routed experts (allocation ratio ρ≈75–80% to MoE, §3.1) beats a pure-MoE model on knowledge, reasoning, code/math, and long-context retrieval; the table can additionally be offloaded to host DRAM with <3% throughput penalty on H800 because its indices are known from input IDs before the forward pass (§§2.5, 6.4).
- **Why an ML Researcher Cares:** It is one of the few papers that (a) treats an n-gram/memory table as a first-class capacity axis with a *quantitative allocation law* (U-shaped curve, §3.1/Fig.3) rather than an add-on embedding trick, (b) proves iso-parameter *and* iso-FLOP wins over MoE at 27B scale (Table 1), and (c) couples the architecture to a concrete systems story — deterministic addressing → prefetch → host-RAM offload (Fig.2, Table 4) — which maps directly onto our 4GB-VRAM + 16GB-RAM constraint.
- **Supersedes / Competes With:** Competes with OverEncoding (n-gram averaging at input embedding; fails to help MoE backbones even non-iso-parameterically, §7), SCONE (inference-focused, extra FLOPs, §3.2/§7), input-layer-only n-gram embeddings (Layer-0 serialization, §7), and prior massive-table capacity scaling (Per-Layer Embeddings/Gemma, STEM, L3, DeepEmbed, §7). It does **not** claim to supersede MoE — the allocation law explicitly keeps ρ≈75–80% in experts.

## 2. First-Principles Mechanism (Zero Buzzword Soup)
Transformers have no lookup primitive, so static, local, stereotyped patterns ("Alexander the Great", named entities, formulaic phrases, §1/§6.5) must be *reconstructed by computation*: multiple early attention+FFN layers progressively compose the entity's features before later layers can use them (§1, Table 3 — "Diana, Princess of Wales" only resolves at ~layer 6 in the cited PatchScope example). That wastes sequential depth — the scarcest resource — on what is effectively a fixed dictionary lookup.

Engram splits the job by signal type:
- **Static/local → memory:** the suffix n-gram ending at token *t* is a *key*; hash it (O(1)), fetch a learned embedding row. No FLOPs scale with table size.
- **Dynamic/global → compute:** the backbone hidden state *hₜ* (already global-context-aware) *gates* the retrieved row, so a polysemous or collision-corrupted memory vector is suppressed when it disagrees with context (§2.3). A short depthwise conv then mixes neighbouring gated values.
- **Placement is the systems trick:** because indices depend only on input token IDs, they are known *before* the forward pass. Injecting Engram at layer ≥2 (not layer 0) creates a compute window (earlier blocks) during which the host can prefetch rows over PCIe, overlapping communication with computation (§2.5, Fig.2b). Layer-0 placement (OverEncoding/SCONE style) serializes fetch-then-compute (§7).

Mechanistic evidence offered (Self-Reported): LogitLens KL divergence descends faster in early layers (§6.1.1, Fig.4a) and CKA shows Engram layer *j* aligns with a deeper MoE layer *aⱼ > j* (e.g. Engram-27B layer 5 ≈ MoE layer ~12, §6.1.2, Fig.4b–c, Eq.9) — i.e. lookup "deepens" the network for compositional reasoning. Suppressing the Engram output at inference collapses factual knowledge to 29–44% retained while reading comprehension retains 81–93% (§6.3, Fig.6), consistent with the table acting as the parametric-knowledge store.

## 3. Exact Method, Math & Implementation Spec

### 3.1 Sparse retrieval via hashed n-grams (§2.2, Eq.1–2)
Tokenizer compression first. A precomputed surjective map collapses raw token IDs to canonical IDs by normalized textual equivalence (NFKC, lowercasing, etc.):
`P : V → V′`, `x′ₜ = P(xₜ)`, suffix n-gram `gₜ,ₙ = (x′ₜ₋ₙ₊₁, …, x′ₜ)` (§2.2). This shrinks effective vocab by 23% for the 128k tokenizer (§2.2; 23.43% in Appendix C, Table 6 — top merges are whitespace variants, then case/accent variants of a/e/i/o).

Multi-head hashing (Eq.1–2). For each order *n* and head *k* (K distinct heads, prime-sized table `Eₙ,ₖ` of size `Mₙ,ₖ`, deterministic multiplicative-XOR hash `φₙ,ₖ`):
```
zₜ,ₙ,ₖ ≜ φₙ,ₖ(gₜ,ₙ),   eₜ,ₙ,ₖ = Eₙ,ₖ[zₜ,ₙ,ₖ]                    (1)
eₜ ≜  ∥_{n=2..N} ∥_{k=1..K} eₜ,ₙ,ₖ   ∈ R^{d_mem}                  (2)
```
Concatenation over orders and heads gives one memory vector per token per Engram layer. Large-scale config (Appendix A, Table 5): n-grams [2,3], 8 heads, `d_mem=1280`, Engram vocab size 2,262,400 (Engram-27B) / 7,239,680 (Engram-40B), layers [2,15]. **Dimensional convention adopted in this dossier — option (a), demo logic (labelled demo/non-production):** the paper's Eq.2 writes the concatenation as `e_t ∈ R^{d_mem}`, but the official demo code (`engram_demo_v1.py`, a self-described demonstration/mock, not the production stack) implements `D_per_head = n_embed_per_ngram // n_head_per_ngram` and `engram_hidden_size = (max_ngram_size − 1) × n_embed_per_ngram`. Substituting the paper's 1280 as `n_embed_per_ngram`: per-head dim = 1280 / 8 = **160**, orders = 2 (n=2,3), so concat dim = 2 orders × 8 heads × 160 = **2,560** (not 1280). All fetch arithmetic in this dossier (§5) uses this 2,560-dim demo-logic concat. *(Param-count reconciliation [UNVERIFIED — CHECK PDF/code]: the product 2,262,400 × 1280 × 2 layers ≈ 5.79B ≈ reported 5.7B (and 7,239,680 × 1280 × 2 ≈ 18.53B ≈ 18.5B) is **not** claimed consistent under the demo per-head split — at 160/head the same vocab figure gives 2,262,400 × 160 = 362M per unit it denotes, and Table 5 does not define whether "Engram Vocab Size" is per-head, per-order, or total slots. Exact per-(n,k) prime sizes `Mₙ,ₖ` likewise remain [UNVERIFIED — CHECK PDF/code] beyond §2.2's "prime size".)*

### 3.2 Context-aware gating + short conv (§2.3, Eq.3–5)
Static rows are context-free and noisy (hash collisions, polysemy). Gate them with the hidden state as Query, memory as Key/Value:
```
kₜ = W_K eₜ,   vₜ = W_V eₜ                                       (3)
αₜ = σ( RMSNorm(hₜ)ᵀ RMSNorm(kₜ) / √d )  ∈ (0,1)                 (4)
ṽₜ = αₜ · vₜ
Y = SiLU( Conv1D(RMSNorm(Ṽ)) ) + Ṽ                                (5)
```
Conv1D = depthwise causal convolution, kernel `w=4`, dilation `δ = max n-gram order`, SiLU (§2.3). Integration is residual: `H⁽ℓ⁾ ← H⁽ℓ⁾ + Y`, *before* that block's Attention and MoE/FFN (§2.3, p.5). Standard input embedding and LM head are left intact (Fig.1 caption).

### 3.3 Multi-branch (mHC) integration (§2.4, Eq.6)
Default backbone is multi-branch with `M=4` Manifold-Constrained Hyper-Connections branches (Xie et al. 2025, cited §2.4; this is the paper's P01 lineage). One embedding table and one shared `W_V` serve all branches; each branch gets its own key projection `W⁽ᵐ⁾_K`:
```
α⁽ᵐ⁾ₜ = σ( RMSNorm(h⁽ᵐ⁾ₜ)ᵀ RMSNorm(W⁽ᵐ⁾_K eₜ) / √d )           (6)
u⁽ᵐ⁾ₜ = α⁽ᵐ⁾ₜ · (W_V eₜ)
```
The `1 W_V + M W_K` projections are fused into a single dense **FP8 matmul** (§2.4) — note: FP8 is used for the *projections*, not stated for the embedding tables themselves.

### 3.4 Placement, training system, inference prefetch (§2.5, Fig.2)
- **Not every layer.** Large-scale: layers 2 and 15 of 30 (§4.1, Table 5). Ablation reference: layers 2 and 6 of 12 (§6.2). Rationale: early enough to offload local reconstruction, late/deep enough that `hₜ` is contextualized for gating and that preceding-block compute can hide prefetch latency (§§2.5, 6.2).
- **Training:** tables sharded across GPUs (model parallelism); All-to-All gathers active rows forward and dispatches gradients backward; capacity scales linearly with accelerator count (Fig.2a, §2.5).
- **Inference:** indices known pre-forward → async prefetch from host DRAM over PCIe, overlapped with preceding blocks' compute (Fig.2b, §2.5).
- **Cache hierarchy (proposed, not benchmarked):** Zipfian n-gram frequency ⇒ hot rows in GPU HBM / host DRAM, cold tail on NVMe SSD (§2.5). The §6.4 benchmark deliberately does *not* use this; all fetches cross PCIe (conservative baseline).

### 3.5 Sparsity-allocation formalism (§3.1, Eq.7)
`P_tot` = total params excl. vocab embedding/LM head; `P_act` = activated/token (sets FLOPs); `P_sparse = P_tot − P_act` = free/inactive budget. Allocation ratio ρ = MoE share of the sparse budget:
```
P_sparse^MoE = ρ·P_sparse,   P_Engram = (1−ρ)·P_sparse           (7)
```
ρ=1 is pure MoE. Iso-parameter + iso-FLOP protocol: hold `P_tot` and `P_act` fixed, only move params between routed experts and Engram slots (§3.1).

### 3.6 Large-scale training spec (Appendix A, Table 5; §4.1)
30 blocks, hidden 2560, MLA attention (32 heads), mHC expansion rate 4, RoPE θ=10000, seq len 4096, vocab 129,280 (DeepSeek-V3 tokenizer), batch 1280, 50,000 steps, 262B tokens, base LR 4e-4 (step decay), backbone optimizer **Muon**, embedding optimizer **Adam with LR ×5 and weight decay 0.0**, conv zero-init (identity at start), weight decay 0.1 (backbone), loss-free load balancing for MoE (Table 5). *(Derived sanity check: 1280 × 4096 × 50,000 ≈ 262B tokens ✓.)*

```
X (input IDs) ──► suffix 2/3-grams (canonicalized) ──hash──► E[n,k] rows ──concat──► e_t (2560 demo-logic: 2×8×160)
                                                                              │
H^(l) (hidden) ──► RMSNorm ──dot──► α_t ──► α_t·W_V e_t ──► depthwise causal conv+SiLU ──► Y
H^(l) ─────────────────────────────────────────────────────────────────── + ──► Attention ──► MoE/FFN   (per mHC branch, own W_K)
Indices known from X alone ⇒ prefetch e_t from HOST DRAM during blocks < l (inference, Fig.2b)
```

## 4. Verified Empirical Evidence & Ablations
All numbers **Self-Reported** (author-run pretraining/eval; evaluated on standard public benchmarks per §4.1 protocol, but not independently replicated in-paper).

### 4.1 Sparsity allocation — the U-shape (§3.1, Fig.3 left)
Fixed sparsity `P_tot/P_act ≈ 10`. Two regimes: `C=2×10²⁰` FLOPs (`P_tot≈5.7B`, `P_act=568M`, pure-MoE baseline 106 experts) and `C=6×10²⁰` FLOPs (`P_tot≈9.9B`, `P_act=993M`, 99 experts).

| Finding (Self-Reported) | Value | Cite |
|---|---|---|
| Optimum allocation (MoE share ρ) | ≈75–80% (i.e. 20–25% of sparse budget → Engram), stable across both compute regimes | §3.1, Fig.3 |
| Validation loss at optimum, 10B regime | 1.7248 (ρ=100%) → 1.7109 (ρ≈80%), Δ=0.0139 | §3.1 |
| Degradation point | Engram still matches pure-MoE at ρ≈40% (46 experts @5.7B / 43 @9.9B) | §3.1 |
| Both extremes worse | ρ→100%: static patterns rebuilt by compute; ρ→0%: loses conditional computation for dynamic reasoning | §3.1 |

### 4.2 Infinite-memory regime (§3.2, Fig.3 right)
Fixed backbone `P_tot≈3B`, `P_act=568M`, 100B tokens; sweep slots `M` from `2.58×10⁵` to `1.0×10⁷` (adding up to ≈13B params). Validation loss follows a log-linear power law in slot count — Engram gives a predictable scaling knob at zero extra per-token FLOPs, and unlocks far more from the same memory budget than OverEncoding's averaging scheme. *(Exact per-slot losses are figure-only: [UNVERIFIED — CHECK PDF Fig.3].)*

### 4.3 Large-scale pretraining (§4, Table 1; §4.1)
Identical 262B-token curriculum; all sparse models matched at `P_act=3.8B`. Dense-4B: 4.1B total. MoE-27B: 26.7B total, 2 shared + 72 routed (top-6). Engram-27B: 26.7B total (iso-param/iso-FLOP vs MoE-27B), 2+55 experts (top-6) + **5.7B Engram** (ρ=74.3%). Engram-40B: 39.5B total, same active budget, **18.5B Engram**.

| Metric (Self-Reported) | Dense-4B | MoE-27B | Engram-27B | Engram-40B | Cite |
|---|---|---|---|---|---|
| Pile loss / Val loss | 2.091 / 1.768 | 1.960 / 1.634 | 1.950 / 1.622 | 1.942 / 1.610 | Table 1 |
| MMLU (5-shot) | 48.6 | 57.4 | 60.4 | 60.6 | Table 1 |
| MMLU-Pro (5-shot) | 21.1 | 28.3 | 30.1 | 31.3 | Table 1 |
| CMMLU (5-shot) | 47.9 | 57.9 | 61.9 | 63.4 | Table 1 |
| BBH (3-shot) | 42.8 | 50.9 | 55.9 | 57.5 | Table 1 |
| ARC-Challenge (25-shot) | 59.3 | 70.1 | 73.8 | 76.4 | Table 1 |
| DROP (1-shot F1) | 41.6 | 55.7 | 59.0 | 60.7 | Table 1 |
| HumanEval (0-shot) | 26.8 | 37.8 | 40.8 | 38.4 | Table 1 |
| GSM8K (8-shot) | 35.5 | 58.4 | 60.6 | 62.6 | Table 1 |
| MATH (4-shot) | 15.2 | 28.3 | 30.7 | 30.6 | Table 1 |

Headline Engram-27B vs MoE-27B deltas (Table 1 arithmetic; §4.2 text): MMLU +3.0, MMLU-Pro +1.8, CMMLU +4.0, BBH +5.0, ARC-Challenge +3.7, DROP +3.3, HumanEval +3.0, MBPP +1.6, GSM8K +2.2, MATH +2.4. ⚠️ The Abstract states "MMLU +3.4" — inconsistent with Table 1's 60.4−57.4=+3.0 and with §4.2's "+3.0"; flagged as an internal discrepancy, Table 1/+3.0 treated as authoritative here. Engram-40B improves most tasks further but *regresses* on HumanEval (38.4<40.8), MBPP, MATH vs 27B — authors attribute to under-training, loss gap still widening at 262B tokens (§4.2).

### 4.4 Long context (§5, Table 2)
After pretraining, YaRN extension to 32k, 5,000 steps / 30B tokens (§5.1). Controlled comparisons (iso-loss: Engram@46k steps vs MoE@50k, both val loss 1.63; iso-FLOPs: both @50k; ~82% compute: Engram@41k):

| Setting (Self-Reported) | Multi-Query NIAH | Variable Tracking | LongPPL (×4 domains) | Cite |
|---|---|---|---|---|
| MoE-27B (50k, 1.63) | 84.2 | 77.0 | 4.38 / 2.91 / 2.49 / 14.16 | Table 2 |
| Engram-27B iso-loss (46k, 1.63) | **97.0** | **87.2** | 4.19 / 2.84 / 2.45 / 13.59 | Table 2 |
| Engram-27B iso-FLOPs (50k, 1.62) | **97.0** | **89.0** | 4.14 / 2.82 / 2.44 / 13.41 | Table 2 |
| Engram-27B (41k, 1.66) ≈82% FLOPs | 89.5 | 83.2 | ≈matches MoE | Table 2 |

Lesson the authors stress: long-context ability is coupled to base-model quality, so iso-*loss* (not iso-steps) is the honest architectural comparison (§5.2).

### 4.5 Structural ablation & layer sensitivity (§6.2, Fig.5)
Backbone: 12-layer 3B MoE (0.56B active), 100B tokens. Reference: {2,3}-grams at layers 2+6, fixed 1.6B Engram → val loss **1.768** vs MoE baseline **1.808** (Δ=0.04) (§6.2).

- **Layer sweep (single module, 1.6B):** layer 2 best (1.770), degrading deeper; layer 1 worse (gate query not yet contextualized). Splitting the same budget into two modules at layers 2+6 (1.768) beats the best single placement (§6.2, Fig.5). Exact losses for other layers/components are plotted only: [UNVERIFIED — CHECK PDF Fig.5].
- **Component ranking:** removing (i) branch-specific multi-branch fusion, (ii) context-aware gating, or (iii) tokenizer compression causes the largest regressions. Removing the short depthwise conv is marginal. Adding 4-grams at fixed budget is slightly suboptimal (dilutes frequent 2/3-grams) (§6.2).
- **Sensitivity (§6.3, Fig.6):** zeroing Engram output at inference → factual tasks retain only 29–44% (TriviaQA 29%), reading comprehension retains 81–93% (C3 93%). Caveat (authors'): post-hoc suppression induces train/inference mismatch, so extremes are the reliable signal.

### 4.6 System efficiency (§6.4, Table 4, Fig.2)
nano-vLLM harness (vLLM prototype), **NVIDIA H800**, 512 sequences, seq len Uniform(100,1024). A **100B-parameter** Engram table inserted at block 2 of Dense-4B/8B, table resident entirely in host DRAM, all fetches traverse PCIe (no HBM hot cache):

| Backbone (Self-Reported) | Baseline tok/s | +100B Engram offloaded tok/s | Penalty (Derived) |
|---|---|---|---|
| Dense-4B | 9,031.62 | 8,858.28 | −1.92% |
| Dense-8B | 6,315.52 | 6,140.02 | −2.78% (paper: "peaking at only 2.8%", §6.4) |

Key systems claim: communication volume scales with *activated slots*, not table size (§6.4). **No PCIe generation, bandwidth (GB/s), or per-lookup latency numbers are given anywhere in the paper [UNVERIFIED — CHECK PDF].**

### 4.7 What drove gains vs. what saturated
- Drove gains: allocation hybrid (ρ≈75–80%); gating + branch-specific fusion + tokenizer compression (ablation ranking, §6.2); two-site (early+mid) injection (§6.2).
- Marginal/saturating: short conv; 4-grams at small budget; scaling 27B→40B table at fixed 262B tokens (under-trained, non-uniform task gains, §4.2).

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** **No — not at our scales.** Scales actually run: allocation sweeps at 5.7B/9.9B total (568M/993M active); infinite-memory at ~3B backbone (568M active, +up to ~13B table); structural ablation at 3B total / 0.56B active / 100B tokens; headline at 26.7B–39.5B total / 3.8B active / 262B tokens (§§3–4, Table 5). The 0.56B-active ablation backbone is the closest to Stage 1, but its *total* (3B+1.6B) and token budget (100B) are far above a 100–150M from-scratch run. **Transfer to 100–150M dense and to 0.6–4B specialists is extrapolation, not measured** — especially the ρ≈75–80% optimum, which was derived under `P_tot/P_act≈10` MoE sparsity (§3.1), a regime Stage 1 (dense) does not even inhabit.
- **Expected Behavior at 100M–150M (Stage 1) and 0.6B–4B (Stage 2):**
  - *Stage 1 (from scratch, dense):* Most plausible win is the §6.2 mechanism at small scale — one Engram at ~layer 2 relieving early layers of entity/formula reconstruction (testable cheaply: 100B-token ablation used 0.56B active; we can run a scaled-down twin). But with a 150M budget the table must be tiny (see RAM math below) and may be starved: the paper's own ablation needed 1.6B table params on a 0.56B-active backbone to show Δ=0.04 (§6.2) — i.e. table ≫ backbone. Whether a 0.3–0.5B table on a 150M backbone helps, or just memorizes the training corpus's frequent n-grams, is **[UNVERIFIED]**.
  - *Stage 2 (0.6B–4B specialist + OPD/RL):* Adding Engram post-hoc to a pretrained base is **not** what the paper does (Engram is pretrained jointly from scratch, §4); bolting a randomly-initialized table onto a distilled backbone mid/post-training is untested here and risks the gate learning to ignore it. Joint-from-scratch or mid-training-stage insertion would be required — a cost the paper never budgets for small models.
- **KV-Cache, Host RAM & Peak VRAM Impact:**
  - *KV cache:* **+0 bytes/token (Derived from mechanism).** Retrieval keys come from input token IDs, not from recurrent/KV state (§2.2); Engram adds no per-token KV entries. The paper reports no KV byte counts, so treat this as mechanism-derived, not a quoted spec.
  - *VRAM saved by offload (Derived arithmetic, 1 param = 2B FP16 / 1B FP8 / 0.5B INT4):* Engram-27B's 5.7B table = **11.4GB FP16 / 5.7GB FP8 / 2.85GB INT4**; Engram-40B's 18.5B = 37.0 / 18.5 / 9.25GB; the 100B Table-4 test table = 200 / 100 / 50GB. So offloading the full 27B table saves ~11.4GB VRAM at FP16 — but **does not fit a 16GB-RAM laptop alongside OS + backbone + KV at FP16**; FP8 (5.7GB) does, INT4 comfortably. The paper quantifies none of this laptop-side (H800 + host DRAM, §6.4); precision of stored tables is unspecified in §2.5/§6.4 [UNVERIFIED].
  - *Stage-1-sized feasibility (Derived):* a hypothetical 0.5B-param table = 1.0GB FP16 / 0.5GB FP8, trivially fits 16GB RAM next to a 150M backbone (~0.3GB FP16). Even the paper's 1.6B ablation table = 3.2GB FP16 fits RAM easily. RAM capacity is **not** the binding constraint at our scales — latency is (next bullet).
- **Verbosity & Wall-Clock Reality:**
  - *Verbosity:* no output-token inflation mechanism or measurement in the paper; all Table 1 evals are short-answer/loglikelihood style (§4.1). Tokens/task is **[UNVERIFIED — not reported]**.
  - *Wall-clock on GTX 1650 Ti-class (Derived, NOT paper-measured):* Paper's <2.8% penalty is on H800 with batch=512 sequences and a large dense block providing the prefetch window (Table 4, §6.4). Bandwidth is a non-issue at decode: per token per Engram layer only the concatenated vector is fetched — demo-logic concat (§3.1, option (a), labelled demo/non-production) = 2 orders × 8 heads × (1280/8 = 160) = **2,560 floats/layer**, so at 2 Engram layers FP16 ⇒ 2,560 × 2 layers × 2 B = **10,240 bytes/token** (Derived), i.e. ~0.2MB/s (10,240 × 20 = 204,800 B/s) at 20 tok/s single-stream — conclusion unchanged (latency/launch overhead, not bandwidth, is the laptop risk). The risk at batch=1 on a laptop is **per-prefetch latency/launch overhead within a tiny compute window**: Engram at layer 2 of a 12–30-layer tiny model leaves only embedding+block-1 compute to hide a host→GPU transfer, vs. an H800 block of a 4–8B dense model at batch 512. Expect synchronous fetch to stall decode; mitigations (all ours, untested by paper): single pinned-memory transfer per layer per step, hot-row HBM cache (§2.5's Zipf hierarchy — on 4GB VRAM keep only the Zipf head resident), deeper placement for a longer window (but §6.2 shows deeper hurts modelling — the exact tension §2.5 names), or FP8 tables to halve bytes. **1650 Ti tok/s for Engram: [UNVERIFIED — no such measurement exists in the paper].**

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **Hash collisions & polysemy (named by authors):** distinct n-grams colliding into one prime-sized slot share a vector; static rows also misfire on polysemous contexts. Mitigations in-design: K=8 heads with distinct primes (§2.2), context gate αₜ→0 on mismatch (§2.3). Residual risk: gate quality depends on `hₜ` being contextualized — layer-1 injection measurably worse (§6.2).
- **Domain shift (not tested):** unseen-domain n-grams hash to rows trained on other contexts; the gate must suppress them, but gate behaviour off-distribution is unmeasured. Frequent-in-training-but-rare-in-deployment patterns also waste slot capacity under Zipf (§2.5). No OOD/shift experiment in the paper.
- **Silent dependency / catastrophic ablation:** zeroing Engram at inference destroys factual performance (29–44% retained, §6.3) — a deployed model whose table fails to load/prefetch would degrade into a much weaker backbone, not gracefully. Any serving stack needs a load-failure fallback check.
- **Under-training at large table sizes:** Engram-40B already fails to dominate 27B on code/math at 262B tokens (§4.2) — table capacity without proportional tokens saturates/regresses per-task. Student-budget runs (≪100B tokens) face this earlier.
- **Allocation law is regime-bound:** ρ≈75–80% derived at `P_tot/P_act≈10`, MoE backbones, 2×10²⁰–6×10²⁰ FLOPs (§3.1). Quoting it for a dense 150M or a lightly-sparse 3B is benchmaxxing-by-extrapolation.
- **Hidden compute/data assumptions:** headline models cost 262B tokens + 30B long-context tokens at 3.8B active params (Table 5, §5.1) with Muon + per-table Adam×5 segregated optimizers; the <3% offload claim requires batch-512, H800/PCIe server topology and a block-2 placement in a *dense* 4–8B (Table 4) — none of which hold on a laptop at batch 1.
- **Tokenizer compression side-effects:** merging case/accent/whitespace variants (Table 6) aids density but merges tokens that can be semantically load-bearing (e.g. case-sensitive code identifiers, accented names); paper reports only the 23.43% compression win (Appendix C).
- **Internal inconsistency:** Abstract MMLU +3.4 vs Table 1/§4.2 +3.0 (see §4.3 note). Minor, but audit-relevant.
- **Code maturity:** paper links https://github.com/deepseek-ai/Engram (Abstract). The fetched demo (`engram_demo_v1.py`, repo README) self-describes as a demonstration mocking Attention/MoE/mHC and "requir[ing] further optimization… custom CUDA kernels, distributed training" — i.e. the repo is a logic demo, not the production training/offload stack behind Tables 1–4. Treat implementation effort accordingly.

## 7. Interactions & Conflicts With Other Pillars
- **Pillar 1 (primary) — mHC/multi-branch:** Engram was co-designed with M=4 mHC (shared table + `W_V`, per-branch `W⁽ᵐ⁾_K`, Eq.6, §2.4). The "w/o multi branch" ablation is among the most damaging (§6.2), so Engram-on-vanilla-single-stream should expect a smaller gain; conversely our P01 (mHC) adoption strengthens the Engram case. Layer-2(+6/15) injection also synergizes with looped-depth questions (effective-depth claim, §6.1) but is untested in looped backbones.
- **Pillar 2 — attention/KV/long context:** Engram's claimed mechanism (offload local patterns → free attention for global context, §§5–6.1) pairs with MLA (used throughout, Table 5) and YaRN extension; it is orthogonal to KV compression (adds no KV, §5 above) and could *reduce* needed KV pressure only indirectly via better long-context modelling (Table 2). No interaction with GDN/hybrid attention is studied.
- **Pillar 5 — tiny-model reports:** Engram is the conditional-memory instance for P5's host-RAM-offload thesis. Conflict to watch: P5 models (Qwen4/Gemma4-class) may already spend parameters on their own n-gram/PLE capacity — stacking Engram allocations on top double-counts the sparse budget unless total params are re-balanced per Eq.7.
- **Pillar 7 — quantization (incl. GateRQ REF, "Let the Gate Decide"):** *Not studied in this paper.* The paper uses FP8 only for fused gate/value projections (§2.4); table storage precision is unspecified (§6.4). GateRQ-style gate-weighted quantization is the natural complement — αₜ magnitude and Zipf access frequency (§§2.3, 2.5) give a principled per-row importance for mixed-precision table compression (e.g. hot rows FP16 in VRAM, cold rows INT4 on host) — but this is our inference, **[UNVERIFIED in P02]**; the 4GB-VRAM viability math in §5 depends on it.
- **Qwen4 n-gram embeddings (project cross-ref, not in paper):** per project tracking, Qwen4 uses n-gram embeddings as a capacity axis. Where Qwen4-style n-grams sit at the input embedding (the Layer-0 pattern P02 criticizes in OverEncoding/SCONE, §7), Engram's differentiators are deeper gated injection + allocation law + prefetchability. Adopting both without re-deriving ρ would likely double-spend on local-pattern capacity; treat as substitutes to be A/B'd, not stackable wins. *(Qwen4 specifics not verified from P02 — [UNVERIFIED in this source].)*
- **Gemma Per-Layer Embeddings / PLE (cited §7):** P02 groups PLE with STEM/L3/DeepEmbed as "massive table" capacity scaling, distinct from its own *compositional n-gram key* line (§7). PLE keys are (per-token, per-layer) unigram embeddings; Engram keys are suffix n-grams shared across mHC branches and context-gated. They compete for the same "free sparse budget" (Eq.7) — a principled combined allocation is an open question neither paper answers.
- **Optimizer pillar (P4) touchpoint:** segregated optimizers — Muon backbone, Adam×5-LR/no-WD embeddings, zero-init conv (Table 5) — are part of the recipe; replicating Engram with a single AdamW may not reproduce Table 1.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict:** **Prime Stage 1 Ablation** (and Stage 2 Watchlist pending GateRQ-class table quantization). Do not adopt as default fundamental: evidence is MoE-regime, ≥3B-total, ≥100B-token.
- **Stage 1 experiment (cheap, decisive):** dense 100–150M baseline vs. +Engram (single module, {2,3}-grams, layer 2, `d_mem` sized so table ≈0.3–0.5B params — Derived: ≤1GB FP16 host-resident) vs. iso-active-param wider/deeper dense control. Reuse paper's recipe fragments: tokenizer compression map P (NFKC+lowercase, §2.2), multiplicative-XOR multi-head hash into prime-sized tables (Eq.1), RMSNorm-QK scalar gate (Eq.4), depthwise causal conv w=4/δ=max-N zero-init (Eq.5), embeddings on separate Adam (LR×5, no WD) if backbone is Muon (Table 5).
- **Measure what the paper didn't:** batch-1 decode tok/s and time-to-first-token on GTX 1650 Ti with/without host prefetch (sync vs. pinned-async vs. hot-row VRAM cache); output tokens/task; factual-vs-reading-comprehension split under table ablation (replicate §6.3 protocol at our scale); collision rate sensitivity (vary K heads / table prime size).
- **Allocation discipline:** if we later go MoE at Stage 2, start from ρ≈75–80% MoE share of the sparse budget (Eq.7, §3.1) and re-derive at our scale rather than importing the number; keep total params fixed when comparing.
- **Serving design (Stage 2):** implement Engram fetch as *one* pinned-memory transfer per Engram layer per step, issued right after input-ID hashing (indices known pre-forward, §2.5); place first Engram no earlier than layer 2 (paper optimum, §6.2) and accept the modelling/latency trade-off explicitly; budget table bytes from §5 math (FP8 ≤5.7GB for a 5.7B table) and gate any INT4 table storage behind a GateRQ-style importance study (Pillar 7), since P02 provides no table-quantization evidence.
- **Code note:** start from https://github.com/deepseek-ai/Engram demo for hashing/gating logic (Abstract link), but budget for writing the host-prefetch/caching path ourselves — demo explicitly omits production kernels/distributed support (§6 above).
- **Unresolved / to verify against PDF pages if challenged:** exact Fig.3 (per-slot losses) and Fig.5 (per-component losses) values — figure-only; per-(n,k) prime table sizes and stored-table precision; Abstract-vs-Table-1 MMLU delta (+3.4 vs +3.0); any PCIe bandwidth/latency figures (none found in full-text extraction). Dimensional note (option (a) adopted, §3.1): fetch arithmetic uses the demo-logic concat 2,560 floats/layer (2×8×160, FP16 = 10,240 B/token over 2 layers, labelled demo/non-production); production concat dim behind Eq.2's `R^{d_mem}` and the Table 5 vocab-size→param-count reconciliation remain [UNVERIFIED — CHECK PDF/code].
