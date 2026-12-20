# 99 — Research Map: Cross-Study Synthesis (Phase 3, Dec 13 2026)

**Evidence base:** 54 unique KEEP dossiers, all Diamond-Auditor PASS (`research/papers/`, `research/blogs_and_repos/`); 184 manifest entries (56 KEEP / 78 REF_ONLY / 50 REJECT) in `research/manifest.json`; full triage in `research/01_TRIAGE_LOG.md`. Every number below traces to a PASS dossier section/table; derived values are labelled DERIVED. Where dossiers disagree, the disagreement is stated, not smoothed.

## 1. Master 7-Pillar Comparison Matrix

### Pillar 1 — Architecture / Residual / Looped Depth
| Study | Capability evidence (Self-Reported) | ≤4B viability | KV / VRAM cost | Host-RAM | Wall-clock |
|---|---|---|---|---|---|
| P01 mHC | 27B loss −0.021; BBH/DROP +2.1/+2.3 vs HC (Table 4) | Weak: smallest 2.97B-total MoE; no dense/<3B | Sinkhorn t=20, n=4 ≈640 ops/token/sublayer; traffic formulas Table 2 | — | +6.7% train time w/ fusion at 27B |
| P02 Engram | 27B: MMLU 57.4→60.4, BBH +5.0 iso-param/iso-FLOP (Table 1) | Allocation sweeps only; ≤1B untested | Table fetched 10,240 B/token (demo logic, 2 layers, FP16) | **Core strength**: 100B-param table host-offloaded, −1.9/−2.8% tok/s on H800 batch512 (Table 4) | PCIe latency on laptop UNVERIFIED |
| P03 Nanbeige 4.2+4.3 | 3B looped; OPD gains > RL gains on 6 benchmarks (4.3 Table 4) | 3B non-emb / 4.17B total direct | **DERIVED 180,224 B/token BF16** (22L×2 loops); KV-sharing rejected by authors | — | tok/s NOT STATED; verbosity: 131,072 max-new-token recommendation |
| P04 Dory 1.0 | 12-bench avg 39.67@k2, 40.60@k4; tokens/attempt −1.3–2.5× @k4 | 4B direct | DERIVED 147,456 B/tok naive last-loop; 36,864 SWA-bounded | — | Self-spec 1.37–1.71× decode (Table 7) |
| B01 Inkling 2 Mini | Middle-12 ×3 beats last-12 on 27/28 evals; >1.5× compute-equiv. claim (unpruned ladder) | No: 26.4B total | KV policy NOT STATED (0 mentions) | — | 614 GB/s BF16 theoretical ceiling only |
| P05 Ouro | 2.6B-R4 MATH500 90.85 vs Gemma3-12B 83.20; loses MMLU/ARC/HellaSwag (Tables 7–8) | 1.4B/2.6B direct | **DERIVED 786,432 / 1,572,864 B/token** (4-loop BF16); last-step reuse →1.06 GB@32k | — | tok/s NOT STATED; gate 66%@2.5 rounds ≈ untrained 64% |
| P06 MoR | Iso-FLOP mixed: 135M loses; 1.7B avg edge; Table 7 reversal @68.5e18 | **135M–1.7B exact Stage-1 range** | Sharing ×1/Nr (DERIVED 15,360 B/tok @360M/Nr3 FP16) | — | Up to 2.06× @B=Max (relative only) |
| P07 Loop-μP | η₀=1.25e-3 invariant N∈{1,2,4,8} (Fig. 4 text) | 183M–438M direct | Zero inference cost = DERIVED (foldable scalar); KV/compute ∝N unchanged | — | — |

### Pillar 2 — Attention / KV Compression
| Study | Evidence | ≤4B | KV cost | Wall-clock |
|---|---|---|---|---|
| P08 DeepSeek-V4.1-Flash | System-level only (Table 1/3 confounded); 890 B/token stated total | **None (552B)** — pattern only | 890 B/token global (paper); per-layer split = DERIVED reconstruction in dossier | NOT STATED |
| B02 Qwen4-35B-A3B | Card benchmarks (image, Self-Reported) | No (57B components) | DERIVED main 20,480 B/tok (10/40 KV layers) + indexer conditional | NOT STATED |
| P09 Shared Memory | LPT ppl −0.38…−1.09 vs full-cache LT; 76–79% less context memory (KV+GDN state, Table 1) | **151.9M–1.01B direct** | DERIVED S-R5 39,168 B/tok (MHA+bf16 assumed) | 3–8% slower than LT equal-batch (H100) |
| P10 MELT | Avg-math 61.5 vs Ouro 62.3 (Table 1) | Post-trained 1.6B/3.1B only | 0.191 MB/tok @32k stated (Table 3) | Decode 8.5 vs Ouro 13.5 tok/s (Table 10) — KV win, slower decode |
| P11 TALA | NLL 2.218 vs LT-MLA 2.245 @1.2B/100B tok (Table 3) | 450M/1.2B direct | 11.93× DERIVED (27,904 vs 332,928 B/tok @450M) | A100 batched 1,378 vs 4,941 tok/s MLA @matched KV (Table 24) |
| P12 GDN | Hybrid H1/H2 beat pure GDN/Mamba2 (Table 3); retrieval pure GDN ≪ Transformer (Table 4) | 400M/1.3B | DERIVED state 6.19–21.97 MiB/seq (code configs) | H100 training Fig. 3 only |
| B03 FLA | GB200 kernel tables (Self-Reported) | No quality evidence | NOT STATED | GB200 only; **SM75 NOT STATED** |
| P13 Partial RoPE | ≥10% dims ≈ full convergence (Table 4) | 1B–8B (nothing ≤150M) | **10× saving = sin/cos table only; KV unchanged** | NOT STATED |
| (REF) R77 DLA / R78 GALA | Abstract-only: DLA −23.5% mem vs LLA (Ouro-1.4B); GALA 8× KV @26.4B MoE | GALA no | Cross-ref in P10/P11 §7 | — |

### Pillar 3 — Data / Tokenization / Curriculum
| Study | Evidence | Small-scale | Notes |
|---|---|---|---|
| B04 SmolLM3 | 3B/11.2T headline (11.1T stage-sum flagged); WSD 2000 warmup, LR 2e-4, decay last 10% | 3B direct; mixes per stage verbatim | Apache-2.0; think tokens/task NOT STATED |
| B05 FineWeb-Edu | 1.3T tokens; dedup-null quote exact (1.8B/350B ablation) | Card evidence ≥1.8B | ODC-By; tokenizer unstated (samples=GPT-2 tokens) |
| P14 DCLM | fastText top-10% CORE 30.2 @1B-1x (Table 4); decontamination removal *raised* scores (Table 7) | 412M nearest | $ NOT STATED; 240T pool |
| P15 Vocab Laws | Compute-optimal vocab law Eq./App1–3; roots reproduce 35K/24K/43K | Fits 33M–3B; **no 100–150M run** (DERIVED Vopt ≈9.8–12.5K @125M) | Tied/untied NOT STATED in paper (code untied) |
| P16 Prescriptive | R² 0.9503 (1p)/0.9945 (4p) vs 0.5825 exp-decay (Table 13) | Fits ≤1B/≤16ep | Cosine-to-10% only — **WSD interaction DERIVED only** |
| P17 WSD Law | (1−sqrt) decay best (Table 4); reusable-run ratio 0.553 DERIVED | Suite 33M–360M direct | Fitted coefficients NOT STATED in paper |

### Pillar 4 — Optimizers / Speedruns
| Study | Evidence | Small-scale | Overhead/VRAM |
|---|---|---|---|
| P18 Moonlight | 0.519× FLOPs AdamW iso-loss (loss-dependent DERIVED 0.42–0.52) | ≥399M only | 1 vs 2 state buffers; opt latency 1–3% |
| P19 Polar Express | Small 3.588 vs Jordan 3.639 @124M/1B tok (Fig. 4) | **124M direct** | Identical matmul count to NS5 (3×5) |
| P20 NorMuon | +6%/+15% iters saved @124M/350M vs Muon (Fig. 5) | Direct | @5.4B: 21.19 vs 40.56 GB; step +2.9% (Table 2) |
| P21 Fantastic | Tuned-AdamW speedup cap **1.4×@130–520M → 1.1×@1.2B**; fake-baseline ~2× explained | 130M–1.2B direct | 4,281 runs / 7,542.52 tracked h (App. M.1) |
| B06 Modded-NanoGPT | Track1 #92 39.914s; Track3 #46 2,690 steps (20.8% ratio speedup = 17.2% reduction) | 124M but **8×H100-locked** | ANVIL pure update-rule leg only +0.33s net; hacks separated |
| B07 nanochat | #6 1.65h CORE 0.2626 (2026-03-14, latest) | `--depth` formula absent from fetched files | $48 claim = 8×H100 derivation, labelled |
| P22 Qwen3.8-Next | Muon+GR stress: AdamW 183 spikes/10k @4×LR vs Muon+GR zero (§3.3) | No (125B/6B-act) | Principles transfer only |

### Pillar 5 — Frontier Tiny Reports (Stage-2 base reality check)
| Model | Exact total (primary) | DERIVED KV B/token (BF16) | License | 4GB verdict (DERIVED) |
|---|---|---|---|---|
| B08 Olmicro-2.7B | 2.69B (API) | 24 KiB/tok | Apache-2.0 | Hybrid low-KV; best open-recipe Stage-1 proxy |
| B09 Aion-2.3B | 2,288,831,488 (API) | 28,672 growing + sliding cap 176,160,768 B | MIT (verified ×3) | BF16 4.58GB ✗; INT4+KV@32k ≈2.26GB (untested format) |
| B10 K2-Horizon-0.9B | 1,078,285,824 (API) | 57,344 (=56 KiB, Report Table 41) | Apache-2.0 (+TxT360 CC-BY data exception) | **Verbosity trap**: contract mandates ≥32,768 output tokens |
| B11 Granite-4.2-3B | 3,659,737,600 (API) | 81,920 (head_dim 64 assumption flagged) | Apache-2.0 | BF16 7.32GB ✗; scout Q6/NVFP4 claim NOT on card |
| B12 MiniCPM5-2B | 2,516,756,480 (API, recomputed) | 43,008 | Apache-2.0 (no LICENSE file in repo) | INT4 max ~70.6k ctx in 4GiB (weights+KV only) |
| B13→P03 Nanbeige4.3-3B | 4.17B total / 3B non-emb | 180,224 | Apache-2.0 | INT4 ≈2.09GB + room for only ~9–20k KV tokens |
| P23 Gemma4-E2B | 5,123,178,051 file total; 2.3B "effective" | 6,144 persistent slope (K≠V) — **2× band unresolved** (K=V contradiction) | Apache-2.0 | PLE table alone 4.70GB BF16/DERIVED — memory trap |
| P24 LFM3-1.7B | 1,728,801,536 (API) | 12,288 =12 KiB (matches Table 3) | **`lfm1.0`: commercial use ≥$10M revenue not licensed** | Architecture reusable; weights legally blocked for larger entities |

### Pillar 6 — OPD / RL
| Study | Load-bearing result | Student implication |
|---|---|---|
| P25 Survey | Taxonomy: states × signal × update separable; length sign recipe-dependent | No pooled effect sizes — do not cite survey as measurement |
| P26 OPD² | Δ-signal load-bearing (−4…−8pts ablation); +24–28% wall-clock vs OPD; **no GRPO baseline run** | Needs teacher+its base (2 teachers) — cost only justified if P37 conditions hold |
| P27 Synergy | Bigger teacher hurts (4B student: 32.70%→29.25% @8B→32B); SFT-warmup + teacher-RLVR 29.2→43.8% (prep excluded) | Compatibility > scale; smallest-teacher rule ties ρ⁺₀ metric |
| P28 Collapse | Γ=26.28 collapsed vs 0.074 successful; masking +3.08pp, SFT-init +6.22pp (confounded) | Mandatory unhealthy-response masking + length monitor for any OPD |
| P29 ScaleRL | CISPO A 0.595 vs DAPO 0.520; **FP32 logits verified in PDF** (near-redundant inside full recipe) | Recipe authority; ≥8B evidence only |
| P30 SAPO | τpos=1.0/τneg=1.05 exact; margin ≈ survival (30B-A3B) | **No ≤4B training evidence** — local head-to-head required |
| P31 SSPO | 1.5B Avg 46.72 vs GRPO 43.01/GSPO 44.42 (Table 1) | Direct ≤4B evidence; internal table conflicts flagged |
| P32 Dr. GRPO | Incorrect-answer length ~1.95k→~0.95k (figure-reads); AIME2024 43.3% | Length+std bias fix; SAPO/SSPO retain std-norm |
| P33 ALP | −47.5% tokens DERIVED mean @1.5B, parity-ish; Eq.2 `N` overloaded | β **not portable** until N-reading fixed locally |
| P34 bf16 | 0.4–0.5% weights change/step; Fair Cast 22–38ms/1.7B export | +6.1pts author aggregate NOT reconstructible (DERIVED +4.79/+5.93) |
| P37 Strong-Weak | External OPD **loses** to GRPO per-FLOP; self-GRPO teacher ~50× (G=1, math only; ~6× G=8); MOPD −42% total FLOPs (2-dom, inclusive) | Salesforce/UIUC confirmed p.1 |
| P39 Privileged Audit | Problem-only ≥ privileged (+15.21pp @4B Step100); gains track thinking-mode ("reasoning arbitrage") | OPSD privileged-solution premise fails Transmission/Expression; SDPO/OISD untested by P39 |

### Pillar 7 — Inference / Quantization / Evaluation
| Study | Result | 4GB/SM75 reality |
|---|---|---|
| B14 EXL3 | sm_75 floor printed verbatim; 2–8bit cache quant | FP16-fallback/INT8-prefill/1650Ti/tok-s all **[NOT STATED]** (grep-zero) |
| B15 llama.cpp | 24 GGUF quant types; −ngl offload; KV quant flags verbatim | **SM75 NOT STATED** anywhere fetched — smoke-test required |
| P35 Reasoning-QAT | W3 GPTQ 13.27→57.80 MATH-500 (+44.53**pp**); W2 LCB 0.00 floor | KD eq NOT STATED; EXL3 export untested |
| P36 Spec Illusion | Verification 42–95% runtime; EAGLE <1× by batch 64; oracle≠realized | DSpark/DFlash **untested** in P36; no ≤4B/consumer HW |
| B16 Eval (merged) | AA 4×25%, **60% private by weight (DERIVED sum)**; suites in §3.4–3.6 | GAPs honest (no HLE/tool-use/SWE open equivalents in harness) |
| P38 Quant Looped | Trajectory-GPTQ recovers bf16 (102% gap-closed Huginn); settling-loop controller +14.7pts | KV/tok-s NOT STATED; joint A+B untested |

## 2. Rock-Solid Fundamental Baseline Stack (Stage 1 non-negotiables)

Adopt-as-default (bedrock verified un-superseded in dossiers; REF items adopted without dossier slots as noted):
- **Norms/FFN**: Pre-norm RMSNorm (R01 REF-adopted), SwiGLU (R06 REF-adopted) or ReLU² ablation arm, RMS QK-Norm (modern form via B06/P12).
- **Position**: partial-RoPE/NoPE hybrid per Olmicro config (B08: `rope_theta:null`, 4:1 GDN:Full) vs full-RoPE control arm — P13 proves most rotary dims are dispensable, savings are sin/cos-table only.
- **Attention**: GDN hybrid via FLA (B03) with explicit SM75 smoke-test gate (support NOT STATED in fetched README).
- **Schedule**: WSD (P17) with SmolLM3-style production parameters (B04: 2000 warmup, decay last 10%, LR 2e-4 @3B — rescale, do not copy blindly); data repeats governed by P16 (≤16ep fits; WSD interaction DERIVED-only).
- **Optimizer**: Muon-family (P19 Polar coefficients drop-in + P20 NorMuon row-stats) on hidden matrices, AdamW on embed/head/scalars (P18 param groups partially NOT STATED — fill from B06/B07 code); expectations capped by P21 (1.4×@0.1B → 1.1×@1.2B vs *tuned* AdamW).
- **Data**: FineWeb-Edu (B05) + DCLM-filtering principle (P14 fastText top-10%); dedup-null (B05) ≠ skip decontamination (P14 protocol).
- **Vocab**: ablate P15-derived compute-optimal (~10–12K @125M DERIVED) vs frontier practice (100,352 Olmicro-275M untied / 128,256 SmolLM3 tied) — regime difference (compute-optimal vs overtrained) is the open question, §5.
- **Loops (if arm enabled)**: Loop-μP scaling (P07) is mandatory infra, not optional; MoR (P06) / Shared-Memory (P09) are the only looped designs with direct ≤1.7B/151.9M evidence.

## 3. Highest-Intrigue Stage-1 Ablation Designs (100–150M, student budget)

1. **Dense-RMSNorm/SwiGLU/RoPE vs Olmicro-style 4:1 GDN+NoPE hybrid** — same tokens/FLOPs, measure loss + DERIVED KV B/token + measured tok/s (B08/P12/B03; FLA SM75 gate first).
2. **MoR (P06) vs Shared-Memory LPT (P09) vs standard depth** at iso-FLOP 16.5e18-class budget scaled down — P06 itself reverses at higher FLOPs (Table 7); P09 recall untested → include needle/copy probe (its §6 gap).
3. **Engram host-RAM lookup (P02) vs plain** at ≤1B: allocation ρ≈80/20 (MoE/Engram) as starting point only; measure PCIe fetch latency on target laptop (paper: H800/batch512 only) — **this is the 4GB-laptop differentiator if it works**.
4. **NorMuon+Polar (P20+P19) vs tuned AdamW** with P21's tuning protocol (coordinate-descent LR) — success criterion is beating tuned AdamW by ≥1.2× steps, not untuned 2× folklore.
5. **Vocab arm**: P15-DERIVED ~12K vs 32K vs 100K tied at fixed non-emb params (Olmicro-275M is untied 100,352 — include untied arm).
6. **mHC residual (P01) vs Pre-norm** at 124M-class: P01 has no <3B evidence — this ablation *creates* the missing evidence; Sinkhorn t=20 cost measured unfused.
7. **WSD vs cosine under data repetition** (P16×P17 interaction, DERIVED-only today): 4 epochs × {cosine, WSD} cells, P16 4p penalty refit per schedule.

Each arm: B16 Stage-1 suite (MC-heavy core), fixed max-output caps, peak-VRAM + empirical KV B/token @L∈{512,2048,8192}, batch-1 tok/s — the B16 OUR-PROTOCOL formulas, not AA's Index.

## 4. Stage-2 Tiny-Specialist Blueprint (0.6–4B on 4GB VRAM)

**Base shortlist (primary-verified only):** MiniCPM5-2B (B12, Apache, KV DERIVED 43,008 B/tok) and Granite-4.2-3B (B11, Apache, 81,920 B/tok, think-budget flags exact) as dense defaults; Aion-2.3B (B09, MIT, 28,672 growing KV) if its custom-code modeling is acceptable; Olmicro-2.7B-base (B08) for hybrid experiments. **Exclude/flag:** LFM3 weights (P24 `lfm1.0` ≥$10M-revenue clause — architecture study only unless entity qualifies), K2-Horizon (B10 mandated ≥32,768-token reasoning contract = verbosity-by-design), Nanbeige4.3 (P03 derived 180,224 B/token + 131k cap; looped-quant only via P38 rules), Gemma4-E2B (P23 PLE 4.70GB DERIVED table — host-offload unproven).

**Post-training recipe (synthesized, each step dossier-backed):**
1. SFT warmup brief (P27: K=75–150 saturation; P28 SFT-init confound noted).
2. **Prefer GRPO-family RL over external-teacher OPD on FLOPs** (P37: external OPD loses per-FLOP even with GRPO-trained teacher; length inflation to cap). If OPD used: self-GRPO-checkpoint teacher (P37 ~50× G=1 math scope) or multi-teacher consolidation (inclusive −42% 2-domain), smallest-compatible teacher (P27), **OPD² only with teacher+base budget** (P26 +24–28% wall-clock), unhealthy-response masking + Γ-style monitor (P28). **Do not rely on privileged-solution OPSD** (P39: problem-only ≥ privileged; SDPO/OISD remain REF-watchlist, untested by P39).
3. RL algorithm: Dr.GRPO normalization removal (P32) as base; SAPO (P30) or SSPO (P31) gating only after local ≤4B head-to-head (P30 has none; P31 internal tables conflict — quote Table 1 only); ScaleRL component discipline (P29: CISPO clipping + FP32 logits — verified in PDF, near-redundant inside full recipe).
4. Length control: ALP-style difficulty-adaptive penalty (P33) **after fixing Eq.2 N-reading locally** (β unportable as printed); hard output-token caps per B16 protocol; think-mode budgets (B11 exact flags as template).
5. Precision: Fair Cast / SR export (P34) for sampler sync; FP32 LM-head/logits in RL (P29 §3.2).

**Inference on 4GB:** GGUF Q4_K_M via llama.cpp (B15) and/or EXL3 (B14) — both require local SM75 smoke tests (support statements insufficient: B14 prints sm_75 floor but fallback NOT STATED; B15 silent on SM75). Reasoning-QAT W3 (P35) if retraining budget exists (KD eq NOT STATED — re-derive from dossier §3). Speculative decoding: **bench-first gate** (P36: verification dominates 42–95%; no SM75/≤4B evidence for DSpark/DFlash/EAGLE — all REF). Looped bases only with P38 trajectory calibration + loop-entry protection.

**Evaluation:** B16 Stage-2 suite verbatim (tasks verified in harness listing; tool-use/HLE/SWE GAPs reported as gaps), `C_verb`/`C_perGB`/`TokPerCorrect` OUR-PROTOCOL adjustments, pinned SHA + seeds before any scored claim.

## 5. Contradictions, Benchmaxxing Traps & Open Gaps

**Live contradictions (dossiers disagree or internally conflict):**
- **OPD value**: P37 (external OPD loses per-FLOP; self-teacher wins narrowly) vs P26 (OPD² claims wins without GRPO baseline) vs P39 (privileged OPSD gains are thinking-mode arbitrage). Resolution: P37's FLOP ledger + P39's factorial isolation outrank P26's missing baseline.
- **Vocab size**: P15 compute-optimal law (DERIVED ~10–12K @125M) vs frontier practice 100K–262K at ≤2.7B (B08/B04/P23). Different regimes (compute-optimal vs 50–200× overtrained + tied/PLE tricks) — Stage-1 ablation #5 decides locally.
- **Muon speedups**: P18 0.519× FLOPs (loss-dependent DERIVED 0.42–0.52) vs P21 tuned-AdamW reality 1.4×→1.1×. P21's fake-baseline analysis (LR retune alone ~2×) explains the gap.
- **Looped KV accounting**: P09 context-memory (KV+GDN state) vs P11 latent B/token vs P10 MB/token — definitions differ; never compare headline ratios across papers.
- **Gemma4 K=V**: P23 documents report-vs-card-vs-config contradiction; KV slope uncertain ×2. Quote the band (3,072–6,144), never a point.
- **Scout-claim corrections (Phase-2 caught)**: B09 INT4-ONNX/low-verbosity/Phi-supersession NOT on card; B11 Q6/NVFP4 selector NOT on card; B14 FP16-fallback NOT in README; P29 FP32-head *is* in PDF (scout under-claimed). Lesson encoded in B16 protocol: primary fetch or it didn't happen.

**Benchmaxxing traps (4-axis violations found in the wild):**
- Verbosity-by-contract (B10 ≥32,768 mandated tokens), cap-inflation (P03 131,072 max-new-tokens), thinking-mode token blowups without tokens/task reporting (most cards).
- "Effective params" hiding tables (P23 PLE 45.8% of file; P03 4.17B vs "3B").
- Active-param residency bait (B02 57B components, MiniCPM5-15B REJECT, Nemotron-30B REJECT).
- Oracle/speculative theoretical speedups (P36), token-equivalence optimizer speedups without wall-clock (P21), FLOP-to-target vs total-run FLOPs (P11).
- Private-benchmark weight (AA 60% derived-by-addition, B16) and image-only benchmark charts (B02/B09).

**Open gaps (where the literature simply has no ≤150M/SM75 evidence):** direct ≤150M evidence exists only in P06 (135M), P09 (151.9M), P07 (183M+), P21 (130M), B06 (124M, 8×H100). Everything else is extrapolation — labelled DERIVED/hypothesis in dossiers. SM75 measured tok/s/VRAM: **absent for every KEEP** (B14/B15 statements only). DSpark/DFlash on Turing: unmeasured. Engram laptop latency: unmeasured. WSD×repetition: untested. OPSD at ≤1.7B: null (P39). These gaps *are* the Stage-1/2 research agenda (§3–4).

## 6. Final counts

- Manifest: 184 entries — **56 KEEP entries = 54 unique dossiers, all Diamond-AUDIT PASS** (19 via loop-1 revision, 1 via loop-2: P21) · 78 REF_ONLY · 50 REJECT.
- `research/pdfs/`: primary PDFs/HTML/configs for essentially every KEEP (curl-resolved; see §6 of each dossier).
- Remaining manual queue: `research/02_MANUAL_FETCH_QUEUE.md` (truly-blocked only: SSR, GLM-5.4 weights/blog capture, SiameseNorm/Group-Muon verification, Dolma3/Dolci cards, FrogNano license, SM75 bench gaps, DFlash2 objective).
