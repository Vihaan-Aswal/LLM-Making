# P08 — DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression

- **Source Type:** Primary Paper / Official Lab Tech Report (arXiv:2609.19969v1 [cs.CL] 17 Sep 2026; identical 51-page HF tech-report PDF, see below)
- **Authors / Lab / Origin:** DeepSeek-AI (research@deepseek.com, Abstract p.1; Appendix A alphabetical author list, §A) | DeepSeek-AI | China | Sep 2026 (arXiv v1, 17 Sep 2026)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2609.19969 | `research/pdfs/P08_2609.19969_dsv41flash.pdf` (1,663,475 B, 51 pp.) | HTML `research/pdfs/P08_2609.19969_dsv41flash.html` (549,764 B) | HF tech report `research/pdfs/P08_dsv41_techreport.pdf` (1,809,802 B, 51 pp.; fetched OK, same content — pypdf text differs from arXiv PDF only at header line, arXiv stamp line) | supplemental HF `config.json` (3,311 B) + `README.md` (13,110 B) in `research/pdfs/P08_hf_config.json` / `P08_hf_readme.md`, cited only where marked [Config]
- **Pillar(s):** Pillar 2 (Primary), Pillar 1 (Secondary: Single-Pass mHC), Pillar 4 (Secondary: head-wise Muon, Sinkhorn-balanced updates), Pillar 7 (Secondary: FP4 KV, DSpark)
- **Project Stage Relevance:** Both stages as *transferable pattern only* — no checkpoint, scale, or training recipe is directly usable at 100M–4B (552B backbone, §2.1); see §5
- **Recency & Supersession Check:** Current Dec 2026 SOTA within DeepSeek lineage: supersedes DeepSeek-V4-Flash's CSA–HCA hybrid with pure CSA2 (§1, §2.3), original mHC with Single-Pass mHC + Mega-mHC (§1, §2.4.1), FP8 main KV with FP4 QAT main KV (§2.4.4), exact SWA replay / persistent SWA KV with SWA Bounded Replay (§1, §3.2). No successor in this lineage found in primary.
- **Verification Status:** Full Text Verified (arXiv PDF + HTML + HF tech report read end-to-end: §2 architecture incl. §2.3 CSA2, §2.4 extensions, §2.5 optimization, §3.1–3.2.2 training/inference incl. SWA Bounded Replay, §4 pretraining, §5 post-training incl. §§5.3.2/5.3.4, §6 limitations). All benchmark numbers **Self-Reported** (DeepSeek-AI internal framework, §4.3.2/§5.3.1; no independent replication in primary). Derived arithmetic tagged **Derived**; paper-silent items tagged NOT STATED / [UNVERIFIED]. **No isolated per-component ablation table exists in this paper** (§4) — system-level V4/V4.1 comparison only.

> **Specific questions answered up front**
> 1. **How is 890 B/token achieved?** CSA2 cross-layer sharing cuts distinct global-KV producers to 4 Full layers (encoder m=2 ×3 + decoder m=1 ×1 = 2.5 entry-equivalents/token, §4.2.1), then FP4 main KV (§2.4.4). Paper states 890 B/token (global = main KV + indexer K, §1) but publishes **no per-layer breakdown**; §3.5 gives an exact-match **Derived** reconstruction (288 B main/entry + 68 B indexer/entry × 2.5 = 890).
> 2. **Persistent KV?** SWA Bounded Replay removes SWA KV from persistent (SSD/host) cache entirely (from ~half of V4 persistent, §3.2.1) and replays only the last `n_win=128` tokens approximately (§3.2.2); persistent footprint ≈1/8 of V4-Flash = ~½ (drop SWA) × ~¼ (global compression) (§3.2.1).
> 3. **Any ≤4B evidence?** **No.** Single scale only: 552B backbone + 196B Engram, 45T pretrain tokens (§2.1, §4.2.2). Everything at Stage 1/2 in §5 is **Derived/Hypothetical**, not paper evidence.

---

## 1. Executive Verdict (Why This Made the Cut)

- **Core Breakthrough in 2–3 Plain Sentences:** CED makes decoder global KV a projection of the *last encoder hidden state* instead of per-decoder-layer hidden states (§2.2, Eq. 1), so prefill runs only the 20 encoder layers for most tokens (8B active/prefill vs 16B/decode, §2.1). CSA2 then shares the few remaining global KV/indexer-K caches across most layers in three static modes (§2.3.1) and FP4-quantizes the main KV (§2.4.4), giving a stated global KV of **890 B/token ≈ 1/4 of V4-Flash** (Abstract, §1, §6; Fig. 1b). SWA Bounded Replay (§3.2.2) removes SWA KV from persistent storage, cutting persistent footprint to ≈1/8 of V4-Flash (§3.2.1).
- **Why an ML Researcher Cares:** It is the Dec-2026 frontier reference for *where* KV bytes can be removed multiplicatively — entry size (FP4), sequence compression `m`, and layer sharing (§2.3) — rather than by pruning tokens after the fact. The mode-assignment pattern (few Full producers, many Reuse consumers, Reindex only in decoder) and the "approximate at cache-resumption, adapt in post-training" pattern (§2.3.2, §3.2.2) are directly portable design ideas even though the checkpoint is not.
- **Supersedes / Competes With:** DeepSeek-V4-Flash (284B backbone, 13B active, CSA–HCA hybrid, FP8 main KV, persistent SWA KV — Table 1, §4.3.2; §1, §2.3, §2.4.4, §3.2.1). Ancestors named in §2.2–2.3: YoCo/YOIO cross-layer sharing, MLA, CSA/HCA, IndexCache — CSA2's claim is covering all three compression dimensions jointly (§2.3).
- **Verdict:** Watchlist-as-pattern / Stage-1+2 ablation *design source*, not an adoptable recipe at student scale (§8). Evidence is single-scale, system-level, Self-Reported; no component ablations, no VRAM/tok/s, no ≤4B run exists in primary (§4–§6).

## 2. First-Principles Mechanism (Zero Buzzword Soup)

**Problem decomposition (§1, §2.3).** Runtime KV = *global KV* (grows with context `N`, lives in HBM) + *SWA KV* (bounded by window, `n_win` entries/layer). Persistent KV (SSD/host, prefix reuse) in V4 stored both, with SWA ≈ nearly half of persistent capacity (§3.2.1). Any fix must attack (a) prefill compute, (b) global bytes/token, (c) persistent SWA bytes — separately.

**CED attacks (a) (§2.2).** YoCo-style: bottom `L/2` layers = causal encoder; decoder layers `l > L/2` do *not* derive global KV from their own hidden state `H_l`, but project it from encoder-final `H_{L/2}` (Eq. 1, §2.2). Prefill therefore computes only the encoder for the bulk of tokens; decoder SWA still runs layer-wise from each decoder layer's own `H_l` (this is what forces a decoder SWA replay, §2.2/§3.2.2). Complexity for `N >> n_win`: `O(NL) → O(N·L/2 + n_win·L/2) ≈ O(NL/2)` (§2.2) — "nearly halves" prefill (§2.1). Decode runs all 40 layers, hence 16B active vs 8B prefill (§2.1).

**CSA2 attacks (b) on three multiplicative axes (§2.3).** Entry size: MLA-style single latent per entry (512-channel KV latent, §2.4.4) + FP4. Sequence: compress `m` tokens → 1 entry (encoder `m=2`, decoder `m=1`, §4.2.1). Layer: most layers create *no* global KV at all — they reuse a preceding Full layer's main KV and indexer K (§2.3.1, Fig. 4). Index reuse is decoupled from KV sharing: Reindex layers share KV but rescore with their own indexer Q; Reuse layers share both KV and Top-K selection (§2.3.1). The Hierarchical Sparse Indexer (§2.3.2, decoder only) further bounds Reindex scoring to a 16,384-position candidate pool built by the first decoder Full layer, making deeper indexer cost constant in `N` instead of linear — at the price that anything the first indexer missed is invisible to later Reindex layers (**Derived** failure mode, §6).

**SWA Bounded Replay attacks (c) (§3.2.2).** Exact SWA reconstruction after a cache miss needs `L × n_win` replayed tokens because SWA state at layer `l` depends on `n_win` tokens of window *per layer* accumulated over depth (§3.2.1–3.2.2). Bounded Replay truncates the window to the replay segment `[max(s, i−W+1), i]` and replays only the last `n_win` tokens — approximate states, Lx less for encoder replay (L*n_win -> n_win), L/2x for decoder ((L/2)*n_win -> n_win) — Derived from §3.2.2 formulas. Paper's empirical claim (§§1, 3.2.2): negligible/barely-any quality loss; mechanism is made train-aware by simulating replay in post-training (§3.2.2, decoder).

```
prompt tokens ─► [20L causal ENCODER: 2×SWA-only (layers 0-1), 18×CSA2 m=2 (2-19)]
                        │  H_{L/2} = encoder-final hidden states (Eq.1, §2.2)
                        ├─► encoder global KV: Full at layers 2,8,14 only; Reuse elsewhere
                        └─► [20L DECODER (20-39): global KV projected from H_{L/2} (§2.2, §2.3.1)]
                              Full at 20 only ─► builds HSI candidate pool (2048 blk × 8 = 16,384)
                              Reindex at 24,28,32,36 (rescore pool, own Top-512)
                              Reuse elsewhere (shared KV + shared Top-512 indices)
                              + every layer: own Q, own SWA KV (window 128, FP8)
decode: all 40 layers run; Reuse layers: 15 kernels prefill / 11 decode (§3.2)
persistent (SSD/host): global KV only (≥72h); SWA KV: short-TTL host pool (10% DRAM) or dropped (§3.2.1)
```

## 3. Exact Method, Math & Implementation Spec

### 3.1 Backbone layout (§2.1, §4.2.1, Fig. 3)

- 40 causal Transformer layers = **20-layer causal encoder + 20-layer decoder** (CED 20+20, §2.1, §4.2.1, Fig. 3 caption). Hidden `d=5120`; 64 query heads, head dim 512; query compression dim 1280; output-projection groups 8, intermediate attention-output dim 1024 (§4.2.1) [Config: `q_lora_rank=1280`, `o_lora_rank=1024`, `o_groups=8`, `num_key_value_heads=1`, `qk_rope_head_dim=64`].
- Every layer has global attention + SWA branch, **except layers 0–1 (first two, encoder) which are SWA-only** (§2.1, §4.2.1). SWA window `n_win=128` (§4.2.1; [Config] `sliding_window=128`).
- MoE in all blocks: SwiGLU with clamping threshold 10, 1 shared expert + 384 routed experts, expert intermediate dim 2304, **6 routed experts activated/token** (§4.2.1). Modality-specific auxiliary-loss-free load balancing: separate text/image correction biases + sequence-level balance loss weight 0.0001 (§2.1.1, §4.2.2).
- Totals: **552B backbone params + 196B Engram params** (§2.1, §2.4.2); **8B activated/token in prefill, 16B in decode** (§2.1, §4.2.1, Table 1). Context up to 1M tokens (§2.1) [Config: `max_position_embeddings=1048576`].
- Multimodal (§2.1.1, §4.2.1): DeepSeek-ViT (32 layers, hidden 1024, 16 heads, patch 14, 2D-RoPE, linear patch embed for Muon compatibility, RMSNorm+SwiGLU), 3×3 pixel-unshuffle (9× fewer visual tokens, ≈1344×1344 max), 2-layer MLP projector to `d=5120`. Vision encoder frozen until LR-decay stage (final norm + projector trainable), then unfrozen at smaller LR (§2.5, §4.2.2).

### 3.2 CED equations (§2.2, Eq. 1)

```
C_l = H_{L/2} W^{KV}_l ,   Z_l = H_{L/2} W^{Z}_l ,   l > L/2        (Eq. 1, §2.2)
C = KV entries,  Z = corresponding compression weights;  L = 40, L/2 = 20th layer (0-based 19)
Decoder SWA: local K/V from current layer H_l (conventional layer-wise, §2.2)
Prefill: O(N·L/2 + n_win·L/2) ≈ O(N·L/2) for N >> n_win (§2.2)
```

### 3.3 CSA2 modes and exact layer assignment (§2.3–2.3.1, §4.2.1)

CSA2 simplifications vs CSA (§2.3): CSA entry from `2m` overlapping source entries + absolute positional embedding during compression → **CSA2 removes overlap and absolute pos-emb**; indexer K obtained by **projecting main KV entries** (not a separate compression path from hidden states). `m=1` = uncompressed special case (§2.3). In all modes each layer computes its own main Q and its own SWA KV (§2.3.1, Fig. 4).

| Mode (§2.3.1) | Main KV | Indexer K | Indexer Q / scoring | Top-K indices |
|---|---|---|---|---|
| **Full** | own, computed | projected from own main KV | own; runs indexer | fresh |
| **Reindex** | reused from most recent Full | reused (corresponding K) | own Q rescores reused K | fresh (own selection) |
| **Reuse** | reused from most recent Full | reused | none | reused from most recent Full/Reindex on that KV |

Exact assignment (§4.2.1 text; corroborated [Config] `kv_source_layer_ids=[2,8,14,20]`, `index_source_layer_ids=[2,8,14,20,24,28,32,36]`, 0-based):

| Layers (0-based) | Side | `m` | Mode pattern | Count |
|---|---|---|---|---|
| 0–1 | Encoder | 0 (—) | SWA only (§4.2.1) | 2 |
| 2–19 | Encoder | 2 | 3 groups × 6: 1st Full, next 5 Reuse → Full at 2, 8, 14 (§4.2.1) | 18 (3 Full + 15 Reuse) |
| 20 | Decoder | 1 | Full (first group of 4) — also HSI candidate source (§2.3.2, §4.2.1) | 1 |
| 21–23 | Decoder | 1 | Reuse (×3) | 3 |
| 24, 28, 32, 36 | Decoder | 1 | Reindex (first of each remaining group of 4) (§4.2.1) | 4 |
| 25–27, 29–31, 33–35, 37–39 | Decoder | 1 | Reuse (×3 per group) | 12 |
| **Totals (backbone)** | | | **Full 4, Reindex 4, Reuse 30, SWA-only 2** (**Derived** count from §4.2.1) | 40 |

Decoder Full layer computes global KV from `H_{L/2}` when CSA2+CED combined (§2.3.1, final para). [Config] `compress_ratios` = `[0,0, 2×18, 1×20, 0,0,0]` — trailing three zeros are the 3 DSpark drafter blocks (§2.4.3), not backbone layers.

Indexer/global-attention dims (§4.2.1): indexer query heads **32**, indexer head dim **128**, sparse-attention **Top-K = 512 entries** per query (Fig. 5 confirms Top-512). Attention = selected 512 global entries + layer-local SWA KV (§2.3).

Training-infra consequence (§3.1.2): shared layers may sit on different pipeline stages → shadow indexers (lightweight replica per stage, single logical owner for params/optim/checkpoint), pipeline-payload extensions for cross-stage shared states, micro-batch-level shared-state lifetime management. Pure single-device student training does not need this machinery (**Derived** from §3.1.2 rationale).

### 3.4 Hierarchical Sparse Indexer — candidate/block sizes (§2.3.2, §4.2.1, Fig. 5)

- **Decoder only** (§2.3.2). First decoder Full layer (layer 20) scores *all* causally visible main-KV positions for its own Top-512, **and** does blockwise selection: each block scored by max index score of its positions; highest blocks selected; their positions collected into a candidate pool (§2.3.2).
- Sizes (§2.3.2 example + §4.2.1 setting + [Config] `candidate_topk_blocks=2048`, `candidate_block_size=8`, `candidate_source_layer_id=20`): **2048 blocks × 8 positions = 16,384 candidate positions** per query (the "larger than final Top-K" pool; final Top-K = 512).
- Later Reindex layers (24/28/32/36) score **only pool positions**, pick own Top-512 (§2.3.2, Fig. 5). Reuse layers do no indexing. First Full layer still scans full visible range — HSI bounds *later* indexers to constant-in-`N` cost, not the first (§2.3.2, final para).
- **Timing:** "training-aware and introduced in post-training: candidate restriction applied identically during training and inference" (§2.3.2) — i.e. pretraining did not use the restriction; post-training adapts deeper indexers to the pooled search domain.

### 3.5 Global KV 890 B/token — stated value + Derived reconstruction

**Stated (Self-Reported, paper):** global KV cache footprint (always in HBM) = **890 bytes/token**, ~1/4 of V4-Flash (Abstract; §1; §6; Fig. 1b: ~4× vs V4-Flash, ~437× vs V1). Definition: global KV = main KV + indexer K (§1). **No per-layer/per-component byte breakdown is published in the paper** — the table below is my **Derived reconstruction** from §4.2.1 dims + §2.4.4 formats, labelled as such.

| Component (Derived) | Dims | Bytes/entry | Entry-equivalents/token | B/token |
|---|---|---|---|---|
| Main KV (FP4 E2M1, §2.4.4) | 512 channels (§2.4.4) → 512×0.5 data + 32×1 scale (1 E4M3/16 ch) | 288 | encoder 3 Full×(1/2) + decoder 1 Full×1 = **2.5** | 720 |
| Indexer K (FP4, §2.4.4) | 128 dim (§4.2.1) → 128×0.5 data + 4×1 scale (MX block-32) [Derived assumption — scale segmentation UNVERIFIED in paper text] | 68 | 2.5 (same Full layers) | 170 |
| **Total global** | | **356 / entry-equiv** | | **890** |

Caveat (honesty): the 68 B indexer entry (MXFP4-style 32-element scale block named in §2.4.4 for indexer Q/K) is the accounting that makes the derived total *exactly* match the stated 890; paper does not tabulate indexer scale granularity. If indexer scales were per-16 like main KV (72 B/entry), the derived total would be 900 B/token (§5 verification arithmetic) — so 890 implies the MX-style indexer accounting or an equivalent ~10 B adjustment [UNVERIFIED — paper silent on breakdown] and assumes a single 128-dim indexer-K vector per entry (K-head count NOT STATED — see Unresolved).

At 1M context this is 890×10⁶ B ≈ 0.89 GB global KV (**Derived**), before SWA rolling cache/activations/weights.

### 3.6 FP4 main KV cache (§2.4.4)

- V4 already FP4-QAT for **indexer Q/K**; V4.1 extends QAT to **main KV**, where FP4 saves storage (dequantize before attention; no native FP4 matmul needed) (§2.4.4).
- Format: E2M1, **one E4M3 scale per 16 channels**, NVFP4-style **without second-level global scale**; OCP MXFP4 adopted for indexer path for hardware breadth despite alternatives scoring higher (§2.4.4). Magnitude justification: format max 448×6=2688; trained RMSNorm weights ≈≤1; 512-channel latent L2 ≤√512≈22.6 after RMSNorm+RoPE; observed max ≈10 in training → omitting global scale "no measurable decrease" (§2.4.4, Self-Reported, no table).
- Quantize **after RoPE** (before-RoPE = marginal accuracy gain, extra decode overhead); RoPE and non-RoPE parts same format (§2.4.4). **SWA KV stays FP8** (quantization-sensitive) (§2.4.4). vs FP8 main KV in V4: "nearly halves storage" (§2.4.4).
- Timing tension to note: §1 says FP4 global KV used "during training"; §2.4.4 says "we introduce QAT **during post-training**" — cite both; exact pretrain-time status [UNVERIFIED — paper wording inconsistent].

### 3.7 Single-Pass mHC + Mega-mHC (§2.4.1, Eqs. 2–6)

Notation: `n` residual streams, `X_l ∈ R^{n×d}`, block `F_l`, token-wise coefficients `(A_l,B_l,C_l)=H(X_l)`, `A∈R^{1×n}`, `B∈R^{n×n}`, `C∈R^{n×1}` (§2.4.1, Eq. 2). Ideal single map needs `(n+1)d` reads + `(n+1)d` writes = **(2n+2)d** lower bound (§2.4.1).

- V4 multi-kernel (3 sequential kernels, Eqs. 3–5): traffic incl. pre-norm = **(4n+4)d**, 2× lower bound (§2.4.1).
- Two-pass fusion (reduction-after-matmul trick): **(3n+2)d** — one extra read of `X_l` (§2.4.1).
- **Single-Pass mHC:** shift input-mixing coefficients by one block — block consumes `A_{l-1}`:

```
X_{l+1} = B_l X_l + C_l F_l(A_{l-1} X_l),   (A_l,B_l,C_l) = H(X_l)        (Eq. 6, §2.4.1)
```

- **Mega-mHC deployment kernel:** implements original mHC at **(3n+2)d** and Single-Pass mHC at **(2n+2)d** activation reads/writes, tiled over hidden dim, incl. input pre-norm + FP8 conversion; reads residual once, writes once (§2.4.1). §1 summary: halves traffic vs original "four-kernel" implementation (kernel-count wording differs 3-vs-4 — [UNVERIFIED, minor paper inconsistency]).
- Pretraining keeps existing multi-kernel implementation; Mega-mHC is deployment (§2.4.1). Shift claimed "negligible performance degradation" (§2.4.1, Self-Reported, no numbers).
- mHC constants (§4.2.1): expansion factor **n=4**, **Sinkhorn-Knopp iterations 20** [Config: `hc_mult=4`, `hc_sinkhorn_iters=20`, `hc_eps=1e-6`]. §2.4.1 does **not** restate the Birkhoff/sigmoid constraints of original mHC — see P01 dossier for those; do not cite P08 §2.4.1 for them.

### 3.8 Engram + DSpark (context, §2.4.2–2.4.3)

- Engram: 196B params, 2 modules at layers 1 and 14 (0-based; [Config] `engram_layer_ids=[1,14]`), N-gram orders {2,3,4}, 8 hash heads, 2048 total emb dim/order, ~16M entries/head (prime table sizes), FP8 tables+projections, short causal conv omitted (vs original Engram), host-RDMA prefetch overlapping first block (§2.4.2, §3.1.3). Full mechanism = P02 dossier.
- DSpark: 3-block SWA-128 drafter, 5 draft positions parallel + Markov head + confidence head + throughput-profiled scheduler (§2.4.3); trained after pretraining with backbone frozen, continued in post-training without backbone grads (§2.4.3). [Config: `dspark_block_size=5`, `num_nextn_predict_layers=3`]. No MTP in backbone pretraining (§2.1).

### 3.9 SWA Bounded Replay + persistent accounting (§3.2.1–3.2.2)

```
Exact:    replay L × n_win tokens (all layers)  —  decoder-only exact: (L/2) × n_win (§2.2, §3.2.2)
Bounded:  replay only last n_win tokens (=128, §4.2.1); query i attends to [max(s, i−W+1), i], s = replay start (§3.2.2)
```

- **Encoder Bounded Replay:** last `n_win` cached-prefix tokens replayed (regenerate SWA KV only, reuse cached global KV, no overwrite) + uncached suffix generates global+SWA (§3.2.2). Consequence stated in paper: suffix state "depend[s] on the cache-hit position and are not mathematically identical across positions" (§3.2.2) — see §6.
- **Decoder Bounded Replay:** every prefill replays last `n_win` prompt tokens through decoder for SWA KV used only in decode (never prefix-cached); simulates same replay in post-training (§3.2.2).
- **Persistent policy (§3.2.1):** (1) SWA KV **not** persistent — short-TTL distributed pool from 10% host DRAM/machine, minutes-scale TTL; global KV persistent ≥72h. (2) Global-miss/SWA-miss fallback = Encoder Bounded Replay (`n_win` recompute instead of `L×n_win`). V4 context: SWA persistent ≈ nearly half of persistent capacity, cached only at prompt-end/output-end points retaining `n_win` entries/point despite >72h retention config (§3.2.1).
- **Accounting (§3.2.1):** persistent 1/8 of V4 = ~1/2 (stop persisting SWA) × ~1/4 (global compression). **Derived implication:** V4.1 persistent bytes/token ≈ global 890 B/token (SWA excluded); paper does not state an absolute persistent B/token figure. SWA HBM runtime cache is bounded `L×n_win×entry` independent of `N` (§1) — excluded from the 890 global figure (global = main+indexer K, §1).

### 3.10 Optimization (§2.5, §4.2.2, Algorithm 1)

| Param group | Optimizer | Details (cite) |
|---|---|---|
| Linear-layer matrices (backbone, Engram projections, VL projector) | Muon | momentum 0.95, wd 0.1, update RMS rescaled to 0.18, decoupled wd + Nesterov (§2.5, §4.2.2) |
| **Query and Key weights** | **Head-wise Muon** (split Q by head before Muon update; per-head preconditioners) (§2.5, Basic Configurations) | Claim: outperforms vanilla Muon (§2.5, Self-Reported, no table); external validation claimed in GLM-5/Kimi-K3 (§2.5) |
| RMSNorm weights + non-matrix (biases, scales) | AdamW | β=(0.9,0.95), ε=1e-20, wd=0.1 (§4.2.2); norm weights get wd, biases/scales do not (§2.5) |
| **Engram tables, token embedding, prediction head** | **Momentum + Sinkhorn balancing** (Algorithm 1, §2.5) | Replaces Newton–Schulz: alternating row/col L2 normalization, `Δ_t=√n·D_r Ĝ_t D_c`, row/col RMS≈1 (Eq. 7, §2.5); rows with `ρ_i ≤ τ·ρ̄` masked; `γ=0.18` LR correction; Nesterov momentum, **no wd** (§2.5); `K=11, τ=1e-3, ε=1e-20` (§4.2.2); only momentum buffer (vs Adam states), claimed to outperform Adam (§2.5, no numbers) |

Distinct Sinkhorns — do not conflate: (i) mHC Sinkhorn-Knopp projection inside the model, 20 iters (§4.2.1); (ii) Sinkhorn-balanced *optimizer* update for embeddings/head, K=11 alternating normalizations (Algorithm 1, §2.5). Engram LR additionally scaled 5× (§4.2.2).

### 3.11 Training setup (§4.2.2, §4.1)

- **45T multimodal pretrain tokens** (Abstract, §4.2.2); text:multimodal token ratio 7:1, sample-overlap minimized, padding rate ≤1e-4 via packing (§4.1).
- Sparse attention **from scratch at 64K seq, no dense-attention warmup** (§1, §4.2.2); context extended to 1M **at 34T tokens** (§4.2.2). Sample-level attention masking (§4.2.2).
- Batch fixed 100.6M tokens; LR warmup 2000 steps → 2.6e-4 constant to 28T → cosine decay to 2.6e-5 by 40T → constant to 45T (§4.2.2).
- Inference efficiency context (§3.2): Reuse-mode layers = 15 kernels/prefill, 11/decode with FlashMLA/Mega-*/TileKernels/DeepSelect fusion; EPD (Encoder–Prefill–Decode) disaggregation. **No VRAM GB, tok/s, or latency numbers anywhere in primary** (full-text search: "VRAM", "tok/s" absent) — NOT STATED.

## 4. Verified Empirical Evidence & Ablations

All **Self-Reported** (internal framework, §4.3.2 text). This paper contains **no controlled component ablation** (CSA2 vs CSA-HCA isolated, FP4 on/off, HSI on/off, Bounded vs exact replay, Single-Pass vs mHC, head-wise vs vanilla Muon — all qualitative "negligible"/"outperforms" claims in §2.4–2.5, §3.2.2, with no tables). Comparisons below change architecture + scale + data (new 45T corpus, §4.1) jointly — confounded by construction.

**Table 1 (§4.3.2) — Base models, selected rows (Self-Reported).** V4.1-Flash: 552B backbone, 8B/16B active; V4-Flash: 284B, 13B; V4-Pro: 1.6T, 49B.

| Benchmark | V4-Flash-Base | V4-Pro-Base | V4.1-Flash-Base |
|---|---|---|---|
| MMLU-Pro (5-shot) | 68.3 | 73.5 | **74.1** |
| SimpleQA-Verified (25-shot) | 30.1 | 55.2 | 42.3 |
| BBH (3-shot) | 86.9 | 87.5 | 86.1 |
| BigCodeBench (3-shot) | 56.8 | 59.2 | **60.6** |
| HumanEval (0-shot) | 69.5 | 76.8 | **79.4** |
| GSM8K (8-shot) | 90.8 | 92.6 | **93.0** |
| MATH (4-shot) | 57.4 | 64.5 | 61.1 |
| MGSM (8-shot) | **85.7** | 84.4 | 80.2 |
| LongBench-V2 (1-shot) | 44.7 | 51.5 | 45.2 |
| MMMU-Pro / DocVQA (multimodal, new in V4.1) | — | — | 56.5 / 95.6 |

Paper's gloss (§4.3.2 + §1): V4.1-Base ≈ V4-Pro-Base overall, "5%–10% improvements on held-out evaluations using only 1/3 total parameters and 1/4 activated" (§1) — held-out BPB is Fig. 6 graph only (lowest BPB on all internal tasks, §4.3.2 text; per-point values [UNVERIFIED — graph only]).

**Post-trained (§5.3.2, Table 3, Max effort, Self-Reported) — selected:** DeepSWE v1.1: V4.1 **74.2** vs V4-Flash 54.4 (Opus-5 74.0); Terminal-Bench 2.1: **90.6** vs 82.7; Terminal-Bench 4.0: 31.2 vs 7.0 (still << Opus-5 51.8 — acknowledged science-agentic gap, §1); GPQA Diamond 90.9 vs 89.9; Codeforces 3471 vs 3289. Scaffold sensitivity (Table 4, §5.3.4): DeepSWE ranges 65.5–74.2 across 8 scaffold configs at same checkpoint — benchmark = model+harness, not model alone.

**Efficiency claims (Self-Reported, qualitative/graph):** global KV 890 B/token ≈1/4 V4-Flash, ≈437× < V1 (Fig. 1b); persistent ≈1/8 V4 (§3.2.1); decode FLOPs nearly constant in `N` — 4K→1M (256×) context increases single-token decode FLOPs "by only 1/4" (§1, Fig. 2; BF16/FP8/FP4 weighted 1/0.5/0.25; no absolute FLOP numbers in text). Reasoning-effort verbosity (§5.3.2): effort 25→100 ≈2.5× output tokens; 60–80 band recovers most accuracy at <½ max token budget.

**Minor source discrepancy:** Table 3 NL2Repo = 65.4 (paper PDF/HTML) vs 64.0 (HF README fetched same day) [UNVERIFIED which is current].

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)

**Tested at ≤1B / ≤4B? No — NOT STATED, zero evidence.** Only scale in primary: 552B backbone (+196B Engram), 45T tokens, 1M context (§2.1, §4.2.1–4.2.2). No dense, no tiny, no student-GPU run anywhere in §2–§6. Checkpoint is undeployable on the target 4GB GTX 1650 Ti by ~two orders (69x) in weights alone (Derived: 552B params x >=0.5 B FP4 floor [Config expert_dtype] ~= 276 GB, i.e. >=69x a 4GB card before FP8/BF16 non-expert weights and the 196B Engram tables; the 8B prefill-active subset alone is >=4GB at the FP4 floor). Transfer = reimplement pattern at tiny scale and re-validate; nothing transfers as numbers.

**KV/token at Stage 1/2 scales: paper NOT STATED; below are DERIVED estimates under explicitly stated hypothetical assumptions (my arithmetic, NOT paper-reported, NOT quality predictions):**

Formula (from §3.5 reconstruction): `global B/token = (Σ_Full 1/m) × [latent/2 + latent/16  (main FP4)  +  (latent/4)/2 + (latent/4)/32  (indexer FP4, dim=latent/4)]`, mirroring paper ratios latent=512, indexer dim=128 (§2.4.4, §4.2.1).

| Hypothetical (Derived) | Assumed latent | Σ_Full 1/m | Global B/token |
|---|---|---|---|
| Paper scale (check) | 512 | 2.5 (3×1/2 + 1×1) | **890** (= stated, exact match) |
| Stage 1 illustrative (CED 6+6, 1 enc + 1 dec Full) | 128 | 1.5 | **133.5** |
| Stage 2 illustrative (CED 12+12, 2 enc + 1 dec Full) | 256 | 2.0 | **356** |
| Sensitivity: keep paper latent 512 at tiny scale | 512 | 1.5 / 2.0 | 534 / 712 |

Read honestly: (i) entry size (latent dim) dominates — sharing layers only multiplies down a per-entry cost the tiny model must itself shrink by choosing a small latent; (ii) illustrative dense baselines at comparable shapes (Stage1 L12, kv-heads 4×64, BF16 = 12,288 B/token; Stage2 L24, 8×64, BF16 = 49,152 B/token, **Derived**) make CSA2-style global KV look 30–90× smaller — but those baselines exclude SWA FP8 rolling cache (`L×128×entry`, fixed, §1/§3.2) and assume quality parity that no paper establishes at tiny scale. (iii) Persistent B/token under Bounded Replay ≈ global B/token (**Derived** from §3.2.1 policy).

**Expected behavior at 100M–150M (Stage 1) / 0.6B–4B (Stage 2) — assessment, not evidence:**
- CED prefill saving (~½ of global-branch compute, §2.2) is scale-free arithmetic (*if* decoder SWA replay stays bounded at `n_win`) and is the most portable piece; at short Stage-1 contexts (`N` not `>> n_win`) the `n_win·L/2` replay term eats the saving (§2.2 formula) — benefit grows with context/agentic prefix reuse, shrinks for short single-turn prompts (**Derived**).
- CSA2 Reuse-heavy assignment (30/40 layers share everything, §3.3) is a strong capacity cut per layer; paper offers no small-`L` analogue (groups of 6/4 need ≥ ~12 layers to even instantiate pattern faithfully, **Derived** from §4.2.1 group sizes).
- HSI (2048×8 pool, Top-512) only pays when `N >> 16,384` (**Derived** from §3.4 sizes); at Stage-1 typical ≤8K contexts the pool covers the whole sequence and HSI is pure overhead/restriction gating. Top-512 with `m=1` decoder also implies sparse retrieval ceiling = 512 entries/query regardless of `N` (§3.3) — recall risk grows with `N`, untested below 552B.
- FP4 main KV + post-training QAT (§2.4.4) and HSI/Bounded-Replay post-training adaptation (§2.3.2, §3.2.2) imply a *longer* post-training stage than a student recipe usually budgets; from-scratch tiny training cannot copy "adapt it later" without its own post-train phase (**Derived**).

**4-axis read:** (1) Capability — Self-Reported system gains at 552B only (Table 1/3); confounded with 45T new data + 2× backbone scale vs V4-Flash. (2) Params — 552B total / 8B prefill / 16B decode active / +196B Engram sparsely accessed (host-prefetch, §2.4.2); host-offload in paper is for Engram + persistent KV, no student offload scheme. (3) VRAM/KV — global 890 B/token stated; **peak VRAM and tok/s NOT STATED anywhere** (only kernel counts 15/11 for Reuse layers, §3.2, and weighted-FLOPs Fig. 2 graph). On 4GB: weights alone disqualify checkpoint; reimplemented pattern's VRAM/tok/s must be measured — expect shadow-indexer/pipeline machinery (§3.1.2) unnecessary but FP4 dequant + indexer scoring + replay passes to be real kernel costs on SM75-class hardware (**Derived** concern). (4) Verbosity/wall-clock — post-training RL agents emit up to hundreds of k tokens/task in Figs. 7–9 (graph labels); effort scalar `b∈[1,100]` (API 50/75/100, Table 2, §5.1.4) is their mitigation, with ~2.5× token inflation 25→100 (§5.3.2). No tok/s to convert tokens to time — NOT STATED.

## 6. Failure Modes, Gotchas & Benchmaxxing Risks

1. **Paper-acknowledged robustness boundary (§6, verbatim substance):** "newly introduced architectural changes also create robustness boundaries that have yet to be fully characterized"; no systematic degradation observed internally, but finite suites cannot cover extremes; "**Potential selection errors in CSA2 and approximate state reconstruction in SWA Bounded Replay may still cause capability degradation in untested boundary cases**"; future work = stress-testing sparse retrieval at long context + SWA reconstruction at cache-resumption boundaries. This is the primary source's own OOD warning — quote it, don't upgrade it.
2. **Cache-hit-position dependence (documented, §3.2.2):** bounded-replay suffix states differ by hit position; same prompt via different prefix-cache hits ⇒ not mathematically identical generations. Any student replication must test hit vs miss vs partial-hit divergence explicitly.
3. **HSI pool irreversibility (Derived from §2.3.2):** later Reindex layers can only select inside the first Full layer's 2048-block pool; first-indexer misses are unrecoverable downstream. First Full layer also still scores full `N` every query (§2.3.2) — HSI saves repeats, not the initial scan.
4. **Reuse lock-in (Derived from §2.3.1):** 30/40 layers inherit predecessor KV *and* Top-512 selection; selection errors propagate identically through a whole group. Encoder groups repeat one selection 6 times (1 Full + 5 Reuse, §4.2.1).
5. **CED bottleneck (Derived from §2.2 Eq. 1):** all decoder global KV is a linear projection of a single `H_{L/2}`; decoder depth adds SWA compute but no new global information sources. Short-context/multi-turn regimes where replay term dominates (§2.2) are the regime student tests actually live in.
6. **Approximation stack trained-in late:** FP4 QAT, HSI restriction, and decoder bounded replay are all post-training adaptations (§2.4.4, §2.3.2, §3.2.2). Skipping/shortening post-training in a replication changes the method, not just the budget (**Derived**).
7. **Benchmaxxing risks (documented):** benchmark saturation + score-parity ≠ frontier parity on hard/edge cases (§6); scaffold variance 65.5–74.2 on identical checkpoint (Table 4, §5.3.4); reward hacking / exploit-seeking observed in agent evals (§5.3.1); internal held-out BPB (Fig. 6) is author-only data (§4.3.2). Table 1 gains are confounded with new data curation (§4.1) — attributing them to CSA2/FP4 alone is unsupported by any ablation in primary.
8. **Systems gotchas:** CSA2 sharing across pipeline stages needs shadow indexers + shared-state lifetime mgmt at scale (§3.1.2); SWA persistent removal only works with the 10%-DRAM short-TTL pool + bounded-replay fallback (§3.2.1) — on one laptop there is no distributed pool, so eviction policy must be re-derived, not copied.

## 7. Interactions & Conflicts With Other Pillars

- **Pillar 1 (mHC, P01):** V4.1 upgrades P01's mHC to Single-Pass (§1, §2.4.1) — coefficient shift Eq. 6 + Mega-mHC kernel (3n+2)d→(2n+2)d — targeting exactly the kernel-traffic cost P01 §4.3 documents. P08 §2.4.1 does not restate P01's Birkhoff constraints; joint evidence = P01 (original mHC, 3B–27B) + P08 claims (Single-Pass, 552B). No small-scale Single-Pass evidence in either.
- **Pillar 4 (Muon lineage, P18 Moonlight / P20 NorMuon):** V4.1 uses Muon + **head-wise Muon for Q/K** + Sinkhorn-balanced embedding/head updates (§2.5) — neither is NorMuon-style neuron-wise second moments. Cross-paper interaction is complementary (different matrix groups get different updates); conflicts: head-wise splitting changes Muon preconditioning per head (§2.5 motivation) — untested jointly with NorMuon/Polar Express in any primary read here.
- **Pillar 7 (quantization/speculative):** FP4 E2M1-per-16 main KV (§2.4.4) vs SWA FP8 retained (§2.4.4); DSpark semi-autoregressive drafting (§2.4.3) replaces MTP-in-pretraining (§2.1). Both are post-training-stage mechanisms — Stage-2 planning must budget post-training compute for them (**Derived**).
- **Engram (P02):** integrated at 196B scale (§2.4.2) with Sinkhorn-balanced table updates (§2.5) instead of Adam — P02's host-RAM offload axis at frontier scale; student-scale version remains P02's evidence, not P08's.
- **YoCo/MELT/TALA looped-KV work (Pillar 2 neighbors):** CED is YoCo-inspired encoder→decoder KV projection (§2.2) for a *non-looped* 40-layer stack; looped models get no direct evidence from P08 (no weight sharing across depth here).

## 8. Actionable Takeaways for Our Open-Source Build

**Verdict:** Pattern source for Stage-1 ablation design (CED prefill halving + CSA2-style producer/consumer layer assignment + bounded-replay persistent policy) and Stage-2 watchlist (FP4 KV, HSI at long context). Do **not** adopt as default fundamental: zero ≤4B evidence, zero component ablations, zero VRAM/tok/s, 552B/45T confounds.

**Concrete implementation notes (adapted, deviations are mine):**
1. **Minimal CED test (Stage 1):** split a 12-layer tiny model 6+6; decoder global KV via Eq. 1 projection from layer-6 hidden states; keep SWA layer-wise everywhere. Measure prefill FLOPs/tok/s vs `N` including exact (`n_win·L/2`) vs bounded (`n_win`) decoder replay — paper's §2.2/§3.2.2 formulas predict the crossover; short-context overhead is the expected failure (§2.2).
2. **Minimal CSA2 assignment test:** instantiate §3.3 pattern scaled down (e.g. encoder groups Full+Reuse, decoder Full/Reindex/Reuse), count distinct KV producers `Σ1/m` and global B/token with the §3.5 formula *before* training; ablate Full-fraction (e.g. 4/40 paper vs 2/12, 3/12) — this ablation does not exist in primary, so ours would be new evidence, labelled as such.
3. **HSI only if context warrants:** pool 2048×8/Top-512 (§3.4) is a ≥64K-context mechanism; below ~16K candidates it cannot help (**Derived**). Gate it on `N`.
4. **FP4 KV:** E2M1 + per-16 E4M3 scales, quantize after RoPE, SWA stays FP8, QAT in a defined post-stage (§2.4.4) — or explicitly deviate and say so. Log magnitude max vs √latent bound (§2.4.4) as a cheap sanity diagnostic.
5. **Persistent-cache policy for one laptop:** copy the *policyshape* (persist global only; SWA in short-TTL RAM pool or dropped+replayed, §3.2.1), not the 10%-DRAM distributed pool; test cache-hit-position divergence (§3.2.2, §6.2) as a first-class metric.
6. **Optimizers:** head-wise Muon for Q/K (§2.5) is a cheap A/B vs vanilla Muon at tiny scale; Sinkhorn-balanced embed/head (Algorithm 1, K=11) is testable but paper gives no ablation numbers — treat as hypothesis, measure against AdamW/Muon baselines from P18/P20.
7. **Reporting discipline (anti-benchmaxx):** report global B/token (state main+indexer definition, §1), SWA fixed overhead separately, persistent B/token, peak VRAM, tok/s, and output tokens/task at each reasoning-effort setting — precisely the numbers P08 omits (§5). Never credit CSA2/FP4 for system-level Table 1/3 gains (§4 confound note).

**Unresolved items:** per-layer 890 B/token breakdown in paper (NOT STATED; §3.5 is Derived exact-match reconstruction, indexer MX-scale assumption [UNVERIFIED]); FP4 timing wording §1 vs §2.4.4; Fig. 2 absolute FLOPs and Fig. 6 BPB values [UNVERIFIED — graph only]; NL2Repo 65.4 vs 64.0 paper-vs-README; Mega-mHC kernel count 3 vs 4 (§1 vs §2.4.1); indexer-K head count (paper states Q heads=32/dim128, §4.2.1; K heads NOT STATED in text); backbone RoPE θ/YaRN parameters (NOT STATED in paper text; [Config] only); any ≤4B / VRAM / tok/s evidence (NOT STATED).
