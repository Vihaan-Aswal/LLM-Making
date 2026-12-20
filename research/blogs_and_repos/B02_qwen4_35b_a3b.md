# B02 Qwen4-35B-A3B
- **Source Type:** Official Model Card (+config)
- **Authors / Lab / Origin:** Qwen Team | Alibaba Group | China | Model card Dec 2026 (README Citation L301–307: `@misc{qwen4-35ba3b, month=December, year=2026}`); cited tech report Aug 2026 (L293–299) is a separate source (P22), not merged here
- **Primary URL / Local PDF:** https://huggingface.co/Qwen/Qwen4-35B-A3B | `research/pdfs/B02_qwen4_readme.md` (16,181 B, 308 lines), `research/pdfs/B02_qwen4_config.json` (3,831 B, 146 lines), `research/pdfs/B02_qwen4_generation_config.json` (201 B), `research/pdfs/B02_qwen4_score.png` (1,953,797 B, README L73 benchmark image), fetched 13 Dec 2026 via `curl.exe -fsSL`. README contains **no tech-report PDF href** (only the L293–299 citation); the P22 canonical URL `https://raw.githubusercontent.com/QwenLM/Qwen4/main/tech_report.pdf` was also curled to `research/pdfs/B02_tech_report_try.pdf` (2,366,146 B, `%PDF-` verified) for provenance only — **no P22 content is imported into this card dossier**
- **Pillar(s):** Pillar 2 (primary — hybrid/sparse attention + KV cache), Pillar 1 (secondary — Gated Residual, n-gram lookup), Pillar 3 (secondary — 248,320 padded vocab), Pillar 5 (secondary — large-model pattern source only)
- **Project Stage Relevance:** Pattern-transfer only for Stage 1 (100–150M from-scratch) and Stage 2 (0.6–4B specialist): 3:1 GDN:QSA layout, 4-branch gated residual shape, layer-2 n-gram lookup, sparse-indexer budget. The 35B/57B model itself is not a student recipe (§5)
- **Recency & Supersession Check:** Current Dec 2026 frontier card. Card note L14: "Update (2026/12/07): The Multi-Token Prediction (MTP) module has been updated to improve generation speed; the main model weights remain unchanged" — snapshot read here includes that update note. No small Qwen4 weights are claimed anywhere in the card; Qwen4-Max / Qwen3.8-Flash-Next are named as relatives (L22–26), not supersessions of this checkpoint
- **Verification Status:** Full README + full `config.json` + `generation_config.json` read; benchmark PNG downloaded and read visually (legend: first/dark-blue bar = Qwen4-35B-A3B). All benchmark/efficiency numbers are **Self-Reported (card-reported)** unless a README footnote says cited from Artificial Analysis / Mercor (still not independently re-fetched here). Card contains **no equations, no ablations, no training tokens/data/optimizer** — see §4/§6

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** Qwen4-35B-A3B is a 40-layer hybrid MoE whose layout is verified in `config.json` as exactly 10×(3 Gated DeltaNet + 1 full/sparse-attention layer), so only 10/40 layers carry a conventional KV cache, with a 1,048,576-token native context stated. On top of that sit three card-stated add-ons: a 4-branch gated residual (bottleneck rank 256), a 10M-entry bigram/trigram n-gram embedding at layer 2 ("plus 20B" params, README L43/L46), and a Qwen Sparse Attention indexer budgeted at 512 blocks / 2048 tokens (L58).
- **Why an ML Researcher Cares:** It is one of the few production cards that exposes a complete, config-checkable efficiency stack — hybrid linear/sparse attention + sparse indexer + lookup table + gated residual + MTP — with exact dims in `config.json`, making each piece separately ablatable at student scale even though the shipped model is ~10–100× too large.
- **Supersedes / Competes With:** Competes with dense full-attention MoE on long-context cost (card claims "faster inference and a drastically reduced cache footprint", L32 — qualitative, no numbers in card) and with plain residual stacks via Gated Residual. **Card-honesty:** the QSA training recipe and any GR/QSA/n-gram ablation deltas are **[NOT STATED in card — see P22 tech report]**; nothing below imports them from secondary blogs.

## 2. First-Principles Mechanism (Zero Buzzword Soup)
Baseline problem (card's own framing, L32): full attention over 1M tokens is inference-expensive and cache-heavy. Card-stated response, nothing more:
1. **Make 3/4 of layers linear-attention (Gated DeltaNet)** so most depth does not grow a per-token KV cache, and keep full attention only every 4th layer (L48 layout; config `layer_types` verified §3.1). The 10 surviving full layers use sparse attention: an MQA indexer (4 query heads, 1 shared key head, head dim 128) selects a budgeted subset (512 blocks / 2048 tokens, L58) instead of attending everywhere.
2. **Move some memorisation out of compute:** n-gram embeddings (bigrams/trigrams at layer 2, L46) are pure lookups. Card claims this "improves model quality without extra compute or accelerator memory overhead" (L32). *Where* the 20B-entry table physically resides during inference is **[NOT STATED in card — see P22 tech report]** (§5/§6 tension).
3. **Gate the residual merge:** 4-branch Gated Residual with bottleneck rank 256 (L63–65) replaces the single residual add. Branch/gate equations: **[NOT STATED in card — see P22 tech report]**.
Everything deeper (delta-rule recurrence maths, indexer scoring/loss, GR gating, n-gram injection point/shape) is **[NOT STATED in card — see P22 tech report]**.

## 3. Exact Method, Math & Implementation Spec
All values verbatim from README Model Overview (L40–68) and/or `config.json` text_config fields (cited as `config:<field>`). Derived arithmetic is labelled **[Derived]**.

### 3.1 Architecture layout — verified against `layer_types`
- README L47–48: "Number of Layers: 40"; "Hidden Layout: 10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))".
- `config:layer_types` (L27–68), counted programmatically in this run: **40 entries = 30×`linear_attention` + 10×`full_attention`**, pattern `LLLA` repeated 10× exactly; full-attention layers (1-based) at **4, 8, 12, 16, 20, 24, 28, 32, 36, 40**. `config:full_attention_interval=4` (L14) and `config:num_hidden_layers=40` (L95) agree. **Answer to the brief's question: yes — 40L = 10×(3 GDN + 1 QSA/full) is config-verified.**
- Type: "Causal Language Model with Vision Encoder" (L40); `config:language_model_only=false` (L6), `architectures:["Qwen4MoeForConditionalGeneration"]` (L2–4). Vision tower present in config (`vision_config`: depth 27, hidden 1152, intermediate 4304, 16 heads, patch 16, spatial_merge 2; L128–143) — its parameter share/count is **[NOT STATED in card]** (§6 ambiguity).
- Hidden size 2048 (L44; `config:hidden_size` L20); activation `silu` (`config:hidden_act` L19); `rms_norm_eps=1e-06` (L106); `initializer_range=0.02` (L26).

### 3.2 Gated DeltaNet (linear-attention) layers ×30
- README L49–51: 32 V heads / 16 QK heads, head dimension 128. Config agrees separately: `linear_num_value_heads=32`, `linear_num_key_heads=16`, `linear_value_head_dim=128`, `linear_key_head_dim=128` (L70–73); `linear_conv_kernel_dim=4` (L69); `mamba_ssm_dtype="float32"` (L75).
- Delta-rule equation, state layout, and the 16-QK vs 32-V head mapping: **[NOT STATED in card — see P22 tech report]** (do not derive GDN state bytes from these fields alone; mapping undefined in card).

### 3.3 Qwen Sparse Attention (full-attention) layers ×10
- README L52–58: 16 Q heads / 2 KV heads; head dim 256; RoPE dim 64; indexer = MQA with 4 query heads + 1 shared key head, head dim 128; "Budget: 512 blocks or 2048 tokens". Config: `num_attention_heads=16` (L92), `num_key_value_heads=2` (L96), `head_dim=256` (L17), `indexer_n_heads=4`, `indexer_kv_heads=1`, `indexer_head_dim=128`, `indexer_budget=2048`, `indexer_compress_ratio=4` (L21–25).
- **[Derived]** 2048 tokens ÷ compress_ratio 4 = 512 blocks — consistent with README's "512 blocks or 2048 tokens" pairing; card does not define block membership beyond this.
- Indexer scoring, block selection rule, training loss/recipe (incl. any index warm-up): **[NOT STATED in card — see P22 tech report]**.
- `config:output_gate_type="sigmoid"` (L97) exists verbatim; which gate it parameterises is **[NOT STATED in card text]**.

### 3.4 RoPE
- README L55: "Rotary Position Embedding Dimension: 64". Config: `partial_rotary_factor=0.25` (L100 and L114) × `head_dim=256` = **64 rotary dims [Derived]**, i.e. 192/256 dims unrotated [Derived].
- `rope_parameters` (L107–117): `rope_theta=10000000`, `rope_type="default"`, `mrope_interleaved=true`, `mrope_section=[11,11,10]` (sum 32 = 64/2 [Derived]); same theta in MTP block (L86). Which mRoPE sections apply per modality in text serving: **[NOT STATED in card]**.
- Context: "Context Length: 1,048,576 natively" (L68); `config:max_position_embeddings=1048576` (L76). No YaRN/scaling fields in config; no long-context ablation in card (§4).

### 3.5 MoE (every counted layer per README layout L48)
- README L59–62: 256 experts; 8 routed + 1 shared activated; expert intermediate 512. Config: `num_experts=256` (L93), `num_experts_per_tok=8` (L94), `moe_intermediate_size=512` (L78), `shared_expert_intermediate_size=512` (L119), `router_aux_loss_coef=0.001` (L118), `output_router_logits=false` (L98). Shared-expert *count* (1) is README-only; no `num_shared_experts` field in config.
- Router type, load-balancing method beyond the 0.001 aux coef, expert placement: **[NOT STATED in card — see P22 tech report]**.

### 3.6 Gated Residual — 4 branches, rank 256 (verified)
- README L63–65: "Number of Branches: 4", "Bottleneck Rank: 256". Config numeric match: `hc_count=4` (L15), `hc_lowrank=256` (L16). Mapping `hc_*`→Gated Residual is **[Derived by exact numeric match]**; card never expands "hc".
- Gate equations, branch topology (which streams, order, norm placement), init: **[NOT STATED in card — see P22 tech report]**. GR ablation (vs plain residual / mHC): **[NOT STATED in card — see P22 tech report]**.

### 3.7 N-gram embeddings + config `ple_*` fields
- README L43: "plus 20B n-gram embedding"; L46: "N-gram Embedding: 10,000,000 (bigrams/trigrams at layer 2)"; L32 claims no extra compute/accelerator-memory overhead.
- Config: `ngram_size=3` (L90), `ngram_vocab_size_base=10000000` (L91), `make_ngram_vocab_size_divisible_by=512` (L74), `heads_per_ngram=8` (L18), `split_ngram_parts=128` (L120).
- **[Derived consistency check]** 10,000,000 entries × 2048 (hidden/`ple_embed_dim`) = 20.48B ≈ card's rounded "20B" (L43) — consistent *if* one hidden-dim vector per entry; how bigram vs trigram entries are formed/combined, and what `heads_per_ngram=8` / `split_ngram_parts=128` partition, is **[NOT STATED in card — see P22 tech report]**.
- **PLE question (brief):** config contains `ple_embed_dim=2048`, `ple_conv_kernel_size=4`, `ple_layer_ids=[2]` (L101–105) — layer id 2 coincides with README's n-gram layer (L46). But README **never uses the term PLE** and never states these `ple_*` fields *are* the n-gram mechanism, nor describes any Gemma-style per-layer embedding. Verdict: **PLE-as-separate-mechanism [NOT STATED in card]**; the `ple_*`↔n-gram identification is an unresolved config-name inference, owned by P22/code, not asserted here.

### 3.8 Vocab, embeddings, LM head
- README L45/L66: Token Embedding 248320 (Padded); LM Output 248320 (Padded). `config:vocab_size=248320` (L123); `tie_word_embeddings=false` at both levels (L121, L125) → untied tables.
- **[Derived]** each table = 248,320 × 2048 = 508,559,360 params ≈ 0.509B (≈1.02 GB at bf16, config `dtype=bfloat16` L12); untied pair ≈ 1.017B [Derived]. True unpadded BPE size and padding amount: **[NOT STATED in card/config fetched]** (tokenizer files out of scope here; README L105 says original BPE vocabulary released with reference tokenizer).
- `bos_token_id=248044`, text `eos_token_id=248044` (L11/L13); `generation_config.json`: eos `[248046, 248044]`, pad/bos 248044, `temperature=1.0, top_k=20, top_p=0.95` (matches README Thinking sampling L116; Non-thinking differs L117).

### 3.9 Parameters, MTP, license — stated vs derived
- README L43 (verbatim): "Number of Parameters: 35B with 3B activated, plus 20B n-gram embedding and 2B MTP". L67: "MTP: 1 layer, trained with multi-steps". Config: `mtp_num_hidden_layers=1` (L88), `mtp_use_dedicated_embeddings=false` (L89), mtp block `layer_types:["full_attention"]`, `num_hidden_layers=1`, `rope_theta=10000000` (L79–87).
- **[Derived]** stated-component sum 35 + 20 + 2 = **57B physical params excl. any uncounted vision-tower share**; activated ≈3B (README) plus n-gram lookups/MTP not counted in "activated" by the card's wording. Whether "35B" includes the 27-layer vision tower (config L130) is **[NOT STATED in card]** — all counts are round numbers (35/3/20/2B).
- Safetensors inventory / file sizes: **[NOT STATED in README or config.json fetched]** (repo file list not fetched in this task; do not infer absence).
- License: frontmatter `license: apache-2.0` (README L3) — **Apache-2.0 verified in card**. No license text fetched.
- Training: only "Training Stage: Pre-training & Post-training" (L41). **Pretrain token count, data mix/curriculum, optimizer, LR, batch: [NOT STATED in card]** (full-text checked; no such fields in config). MTP multi-step training detail beyond L67: **[NOT STATED in card — see P22 tech report]**.

```
README L48 layout == config layer_types (verified):
10 × [ GDN→MoE , GDN→MoE , GDN→MoE , QSA(full)→MoE ]   = 40 layers
        linear ×30 (no growing KV)      full ×10 at layers 4,8,...,40 (KV kept)
+ n-gram embedding (10M entries, "20B") injected at layer 2 (L46)
+ Gated Residual: 4 branches, bottleneck rank 256 (L63–65; config hc_count/hc_lowrank [Derived mapping, §3.6])
+ MTP: 1 full-attention layer, multi-step trained (L67)  [outside the 40]
```

## 4. Verified Empirical Evidence & Ablations
**No ablations exist in this card.** GR vs plain residual, QSA vs dense, n-gram on/off, 3:1 ratio sweep, indexer-budget sweep: all **[NOT STATED in card — see P22 tech report]**. The only quantitative evidence is the benchmark PNG (README L73, footnotes L75–79) plus two unquantified highlight claims: faster inference / "drastically reduced cache footprint" (L32) and "Improved token efficiency… fewer interaction rounds… thinking markedly more concise" (L36) — no throughput, cache bytes, or tokens/task numbers anywhere in card text.

Benchmark values for **Qwen4-35B-A3B** (first/dark-blue bar per PNG legend; comparators in chart: Qwen3.8-Flash-Next, Qwen3.8-27B, Inkling2 Mini — values omitted here, chart is the cite). Tagging per README footnotes L76–79:

| Benchmark (Self-Reported / card-reported) | Qwen4-35B-A3B | Source tag in card |
|---|---|---|
| DeepSWE v1.1 | 61.8 | card-reported (no footnote) |
| Terminal Bench 4.1 | 21.2 | cited from Artificial Analysis (L76) |
| FrontierCode-AA 2.0 | 16.1 | cited from Artificial Analysis (L76) |
| NL2Repo | 51.7 | card-reported (no footnote) |
| Work360 | 42.9 | card's built-in benchmark (L78) |
| APEX Agents v1.1 | 59.0 | cited from Mercor leaderboard (L77) |
| AA-Briefcase v1.1 (Elo) | 1486 | cited from Artificial Analysis (L76) |
| AutomationBench-AA | 57.9 | cited from Artificial Analysis (L76) |
| HealthBench Professional | 47.4 | card-reported (no footnote) |
| GPQA | 86.9 | card-reported (no footnote) |
| Chartography | 27.8 | card-reported, `min_pixels=4096×32×32` (L79) |
| VideoIndex | 52.9 | card-reported (no footnote) |

Caveats: image-only presentation (no table text to machine-check); harness/effort settings for non-footnoted rows **[NOT STATED in card]**; "cited from" rows were not independently re-fetched in this task, so they remain card-reported citations, not Independent verification. No long-context-specific benchmark (needle/RULER-style) appears in the chart despite the 1,048,576 claim (L68).

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Axis 1 — Capability @ student scale:** **No test at ≤1B / ≤4B in card.** Shipped scale is 3B *activated* but 35B+20B+2B stated params [Derived sum 57B, §3.9] — ~380–570× a 100–150M Stage-1 model's total params, ~14–95× a 0.6–4B Stage-2 model's. Transferable content is *shape only*: 3:1 GDN:full ratio, indexer budget concept, layer-2 lookup, 4-branch rank-256 residual shape (scale rank down for student widths — card gives no scaling rule). Quoting any §4 score for a tiny model would be fabrication.
- **Axis 2 — Total vs active vs host-offloaded / 4GB-VRAM reality:** Card states 35B total / 3B activated + 20B n-gram + 2B MTP (L43). **[Derived, bf16]** resident weights ≈ 70 GB for 35B alone, ≈114 GB for the 57B stated sum, ≈6 GB for the 3B active slice, ≈40 GB for a 20.48B-entry n-gram table if resident at bf16 — every figure ≫ 4 GB VRAM and ≫ 16 GB host RAM, so *this checkpoint* cannot run on the project target and the card never claims it can. The only honest transfer is the **pattern**: sparse activation (8/256 experts routed, L61) + lookup table whose residence the card claims costs no "accelerator memory overhead" (L32) — i.e. a host-offload-shaped design, but the actual offload/prefetch mechanism is **[NOT STATED in card — see P22 tech report]**. Student version must price table placement itself (quantised host table, sharded lookup, or drop the table); do not import a 4 GB feasibility claim from this card.
- **Axis 3 — Real KV bytes/token [Derived, labelled]:** Only the 10 full-attention layers keep KV (config-verified §3.1). Per token: 10 layers × 2 KV heads × 256 head_dim × 2 (K+V) × 2 B (bf16, `config:dtype`) = **20,480 B/token main-model KV [Derived]**. → 2,048 tok ≈ 40 MiB; 32k tok ≈ 640 MiB; 256k tok ≈ 5 GiB; 1,048,576 tok = **20 GiB [Derived]** — "drastically reduced" is *relative* (a hypothetical all-40-full stack at same dims would be 81,920 B/token [Derived], 4× more), not small in absolute terms. Excluded/unknown: indexer key storage (1 head × 128 × 10 layers; cache policy **[NOT STATED in card]** — if the indexer caches a K per token/layer that adds 1,280 elements/token = 2,560 B/token at bf16 [Derived, conditional; indexer dtype/cache policy NOT STATED in card]), GDN recurrent state (fixed-size per layer, mapping **[NOT STATED]**, §3.2), MTP-layer KV (1 extra full layer exists in config L81–85; speculative-decode KV handling **[NOT STATED]**), and any QSA KV eviction/pruning to the 2048 budget (card states an *attention* budget L58, never a *cache-retention* policy). True serving B/token is therefore ≥20,480 and workload/framework dependent — card gives no measured figure.
- **Axis 4 — Verbosity / wall-clock:** Card claims improved token efficiency qualitatively (L36) and exposes `reasoning_effort` levels xhigh/high/low/off (L125–131, default high), but publishes **no tokens/task, tok/s, or latency** numbers. Counterweight in-card: Best Practices recommend allocating reasoning up to 262,144 + final-response 131,072 tokens within the 1M window (L262–267) — capacity, not measured consumption; adoption risk is verbose thinking by default (`generation_config` = Thinking sampling, §3.8). Zero measured wall-clock evidence in card for any hardware, let alone SM75-class student GPUs.

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **No training recipe at all:** tokens, mix, curriculum, optimizer/LR/batch, post-training stages beyond L41 **[NOT STATED in card]**. Any "Qwen4 recipe" claim sourced to this card alone is hollow; recipe-grade claims belong to P22.
- **No mechanism maths:** GDN recurrence, QSA indexer scoring/selection, GR topology/gating, n-gram combine rule, `hc_*`/`ple_*` field semantics — all **[NOT STATED in card — see P22 tech report]** (§3). Config field names invite confident guessing; resist it.
- **Param accounting is rounded and ambiguous:** 35B/3B/20B/2B (L43) vs vision-tower inclusion unstated; "activated" excludes n-gram/MTP by wording only. Safetensors sizes **[NOT STATED in README/config]** — download-size/VRAM planning cannot be done from this card alone.
- **Benchmark presentation risk:** image-only chart, mixed sourcing (vendor-built Work360 L78; AA/Mercor citations L76–77 not re-fetched here; no harness/effort for other rows), no long-context probe for the 1M claim, no efficiency measurements behind L32/L36 claims.
- **Version drift:** MTP module updated 2026/12/07 with main weights "unchanged" (L14, Self-Reported) — pin checkpoint/MTP version explicitly in any reproduction; generation_config shipped here is Thinking-mode defaults (§3.8).
- **Deployment gotchas in-card:** reference tokenizer requires `trust_remote_code=True` (L105) — supply-chain review needed before student use; serving guidance pushes production engines SGLang/vLLM/TokenSpeed (L90–98), no small-GPU path stated; multimodal surface (vision tower, video preprocessor L269–286) widens config beyond text-only assumptions (mRoPE L107–117).
- **Vocab padding waste:** 248,320 padded (L45) with untied head [Derived ≈0.509B/table] is a large fixed tax at student scale; unpadded size unstated in fetched files.

## 7. Interactions & Conflicts With Other Pillars
- **Pillar 1 (residual mixing / conditional memory):** Gated Residual (4-branch, rank-256, L63–65) is the card's hyper-connection-family datapoint (`hc_count/hc_lowrank` config L15–16 [Derived mapping]); vs mHC/single-pass variants, equations and ablations live in P22 — this card evidences *shape + existence at 35B scale only*, no small-scale stability claim.
- **Pillar 2 (attention/KV):** Directly feeds Stage-1 hybrid design: config-verified 3:1 GDN:full ratio (§3.1) + partial RoPE 0.25 (§3.4) + budgeted sparse indexer (L58) are the three transferable knobs. Conflict to price: GDN state + indexer overheads are unquantified in card (§5 Axis 3), so KV savings vs a YoCo/shared-KV or sliding-window design cannot be ranked from this source alone.
- **Pillar 3 (tokenizer/vocab):** 248,320 padded untied vocab (L45/L66) + layer-2 n-gram lookup (L46) is the card's vocab-scaling datapoint at 35B; at 100M–4B the padded embedding tax (§6) argues for much smaller vocabs — card offers no vocab-size ablation.
- **Pillar 5 (frontier reports):** Pattern-only donor for tiny models (like other >30B cards): 256-expert MoE, MTP layer (L67), and 1M-context claims do not transfer as recipes; each needs a student-scale re-derivation. Cross-ref P22 for all mechanism/training evidence.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict: Watchlist / pattern-only — prime Stage-1 ablation shapes, adopt nothing as default fundamental from this card.** Evidence carrier here is config-verified architecture + vendor benchmarks; mechanism maths and training recipe are **[NOT STATED in card — see P22 tech report]**.
- **Stage-1 experiments the card actually licenses (shape-only, iso-budget twins):** (a) 3:1 GDN:full hybrid vs dense-full vs 1:1 at 100–150M, measuring held-out loss vs *executed* FLOPs and measured B/token; (b) plain residual vs 4-branch low-rank gated residual (bottleneck ∝ width/8, mirroring 256@2048 [Derived ratio]) — gate eq. must come from P22/code, cited as such; (c) scaled-down n-gram table at layer 2 (e.g. 10M→0.1–1M entries) with explicit host-RAM-resident quantised table vs in-VRAM table vs none; (d) indexer budget sweep (attended-token cap) at 4k–32k context on the full layers only.
- **Measure what the card didn't:** true serving B/token including indexer + GDN state + MTP KV (card-derived floor is 20,480 B/token main-KV at this scale, §5), tokens/task under each `reasoning_effort`-equivalent setting (cap reasoning budget; card's 262k+131k recommendation L262–267 is a ceiling to beat, not a default), batch-1 tok/s and peak VRAM on target 4 GB hardware, and loss-vs-compute to replace L32/L36 qualitative claims.
- **Copy verbatim into config (student-scaled):** `layer_types` LLLA×10 pattern, `full_attention_interval=4`, `partial_rotary_factor=0.25` with `head_dim` accordingly, `indexer_budget`/`indexer_compress_ratio` pair, `hc_count=4`/`hc_lowrank` (hc->Gated Residual mapping [Derived, §3.6]; semantics per P22), `ngram_*` + `ple_layer_ids=[2]` (meaning per P22/code — unresolved §3.7), `tie_word_embeddings=false` only if vocab tax is intended.
- **Unresolved / [NOT STATED]:** pretrain tokens/mix/curriculum/optimizer/LR/batch; GDN delta-rule + QK/V head mapping; QSA indexer scoring, block definition, training recipe; GR equations/ablation; n-gram construction+combine rule and `heads_per_ngram`/`split_ngram_parts` semantics; `ple_*`↔n-gram identity and any separate PLE mechanism; vision-tower share of "35B" and safetensors inventory/sizes; unpadded BPE vocab size; indexer/GDN-state/MTP KV storage policies and true measured B/token; throughput/tok-s and tokens/task; harness settings for non-footnoted §4 rows; any ≤4B evidence.
