# P36 Speculative Decoding: Performance or Illusion?
- **Source Type:** Primary Paper
- **Authors / Lab / Origin:** Xiaoxuan Liu*, Jiaxiang Yu*, Jongseok Park, Ion Stoica, Alvin Cheung (*equal contribution, PDF p.1) | UC Berkeley (Sky Computing Lab affiliations in PDF p.1/Acknowledgements p.15; NVIDIA DGX gift disclosed p.15) | US / Global (manifest origin: Global) | **v1 submitted 31 Dec 2025; v2 last revised 18 Mar 2026 (arXiv abs submission history; PDF p.1 footer `arXiv:2601.11580v2 [cs.CL] 18 Mar 2026`) — manifest `year_month: 2025-12` is the v1 date, this dossier reads v2**
- **Primary URL / Local PDF:** https://arxiv.org/abs/2601.11580 | https://arxiv.org/pdf/2601.11580 | https://arxiv.org/html/2601.11580 | `research/pdfs/P36_2601.11580_specillusion.pdf` (15,767,655 B, 22 pp., metadata `/arXivID …2601.11580v2`) | `research/pdfs/P36_2601.11580_specillusion.html` (356,233 B) | `research/pdfs/P36_extracted.txt` (95,129 B, `pypdf` full-text; read Abstract, §§1–9, References, App. A–B, Tables 1–6, Figs. 1–14 captions/text; Fig. 9 heatmap cells coordinate-verified via PyMuPDF word positions, p.12). Code claimed Abstract/p.1 + App. B.3: https://github.com/orgs/SpecDecode-Bench/repositories (vLLM profiling suite + simulator; App. B.3.1 pins `SpecDecode-Bench/vllm` and `SpecDecode-Bench/simulator`).
- **Pillar(s):** Pillar 7 (Primary — speculative decoding / inference efficiency), Pillar 5/2 (Secondary — reasoning-workload serving, MTP deployment behaviour)
- **Project Stage Relevance:** Stage 2 (Tiny Specialist 0.6B–4B on 4GB VRAM) as **measurement guardrail only** — no target model ≤4B was tested (smallest targets are 8B; 0.6B/1B appear only as draft models, §3.1/Table 6); Stage 1 (100M–150M from scratch) **untested** except the general MTP-co-training caution in §7 below.
- **Recency & Supersession Check:** Current production-engine study (v2, Mar 2026). It does **not** propose a new proposer; it re-benchmarks existing variants (n-gram/EAGLE/EAGLE-3/Draft-Model/MTP) inside production **vLLM v0.10.1.1** (§3.1) and argues prototype/batch-1-only literature overstates deployable gains (§§1–2). It supersedes prototype-only speedup claims **as evidence**, not EAGLE-3/MTP/DSpark as methods: DSpark and DFlash are **not tested at all** in P36 (§3.1 method list) — their claims must be re-measured under P36's protocol (§8). No venue line in the v2 PDF. **All throughput/acceptance numbers are Self-Reported (study authors, UC Berkeley) measured on the production vLLM engine**; the engine is third-party production software, but no number in P36 is independently replicated by a third party. Oracle/combined numbers (§8) are **simulator/theoretical**, not hardware-measured (App. B).
- **Verification Status:** Full Text + Ablations Verified (22-page v2 PDF via `pypdf` + arXiv HTML cross-check for v1/v2 dates; §§1–9, Tables 1–6, Figs. 1–14 read). Figure-internal line points in Figs. 1, 3, 10, 12 are **not numerically transcribed** beyond values quoted in the paper text/captions; those points are marked `[UNVERIFIED — CHECK PDF PAGE]` where relevant. Fig. 9 heatmap cells were transcribed with PyMuPDF coordinates (batch-size axis verified, p.12).

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** This is the first systematic study of speculative decoding (SD) inside a production inference engine (vLLM), not a research prototype: across n-gram, EAGLE, EAGLE-3, draft-model and MTP proposers, **verification by the target model dominates runtime (42–95% of execution time, §5.1/Fig. 4)** while proposing is cheap for n-gram/EAGLE, so rejected tokens are pure wasted target-model compute — a cost that bites hardest as batch size and model size grow (§3.2). Acceptance is not a single dataset-level constant: it varies **within a request (by token position), across requests, and across datasets** (§6/Tables 4, Figs. 5–7), which is why EAGLE is stable, n-gram is heavy-tailed/bursty, and a draft model can win on 70B yet lose on 8B (§§3.2, 6). A simulator oracle that proposes exactly the accepted length reaches ~2.75× where the best fixed-k n-gram reaches ~2.1× (batch-1 InstructCoder, §8.1/Fig. 10), quantifying large but **theoretical** headroom — the honest deployable gains in this paper are the measured 1.2–2.0× range, not the oracle 4.9× (§8.2).
- **Why an ML Researcher Cares:** It gives the exact decomposition — speedup is governed by proposal-length `k`, relative draft cost `c`, and acceptance `α` (Eq. 1, §4.1) — and then measures each factor separately in production conditions (continuous batching, CUDA Graphs, chunked prefill, §3.1). That kills three common illusions: (i) batch-1 prototype speedups transfer to serving (they decay with batch, §3.2/Fig. 1); (ii) a wide draft tree is free (k=21 tree falls **below 1× by batch 64** on every workload, §3.2/Fig. 2); (iii) a single acceptance rate summarises a method (Table 4 medians/stds and Fig. 6 position curves show it does not).
- **Supersedes / Competes With:** Competes with every prototype-only SD speedup claim (authors cite Leviathan et al. 2023; Xia et al. 2024; Cai et al. 2024; Li et al. 2024/2025 at batch 1, §§1–2). It does **not** supersede EAGLE-3, MTP, DSpark or DFlash as methods — it is the **guardrail protocol** for judging them: REF dossiers R69 (DSpark), R71 (DFlash), R72 (EAGLE-3), R43/R73 (MTP) carry no P36 measurement; P36 directly measures only EAGLE/EAGLE-3/n-gram/Draft-Model/MTP(GLM) (§3.1, Table 5).

## 2. First-Principles Mechanism (Zero Buzzword Soup)
- **Why SD can win at all (§2):** Autoregressive decoding does one sequential target forward per token, but the target can score a *given* candidate sequence in parallel — P(can be evaluated for all positions in one pass). SD splits each step into **propose** (cheap draft/n-gram/head proposes `k` tokens) → **verify** (target scores all `k`+bonus positions in one forward) → **accept/reject** (rejection sampling keeps the longest matching prefix + 1 bonus/correction token, §6 fn.4). At small batch the GPU is memory-bound (weight streaming dominates), so a parallel verify pass costs ≈ one token step and accepted tokens are nearly free.
- **Why verification dominates (§5.1, Fig. 4):** Verification *is* a target-model forward over `k`+1 positions. Even when drafting is almost free (n-gram <2% of time), every step pays a full target forward; when the first proposed token is rejected, that entire forward produced 1 usable token at the cost of `k`+1 positions of compute/attention. As batch grows the system turns compute-bound, verify share rises toward 95%, and wasted rejects stop being hideable in idle memory bandwidth (§§3.2, 5.1). Sampling/rejection itself is negligible (<1.7%, §5.1) — the bottleneck is never the accept logic, it is paying for target forwards that mostly verify garbage.
- **Why acceptance varies (§§6–7):** Proposers fail for different reasons. Learned heads (EAGLE/EAGLE-3) model the target's distribution from hidden states, so acceptance is stable across positions/requests (Table 4 stds 0.21–1.07 on non-reasoning sets). N-gram/prompt-lookup succeeds only when the continuation literally recurs in prompt/history (code editing, repetitive reasoning traces), so it is bursty: long accepted spans where text repeats, ~1 token elsewhere (§6, Fig. 5). A separate draft model tracks the target only while the request stays in-distribution for it; early divergence caps the whole request (§6). MTP with a single released head reused autoregressively decays by draft position (0.92 → 0.68 → 0.38, §3.2).
- **The governing tradeoff (Eq. 1, §4.1):** `E[speedup] = (1 − α^(k+1)) / ((1 − α)(k·c + 1))`, where `α` = per-token acceptance rate, `k` = proposed length, `c` = draft/target single-forward time ratio. Only the *ratio* `c` matters, not absolute draft cost: a better proposer that raises `α` but also raises `c` can lose. Footnote 3 (§4.1): Eq. 1 assumes verifying `k`+1 positions ≈ 1 token step — true memory-bound, **breaks compute-bound**; the paper's measured batch decay is exactly that breakdown.
```
per step:  proposer ─k tokens─► target verify (k+1 logits) ─► rejection sample
           ├─ drafting: n-gram lookup | EAGLE head ×k | draft model ×k | MTP head ×k
           ├─ verification: target forward  [42–95% of time, §5.1]
           └─ sampling <1.7%; vLLM overhead 3–12%           [§5.1, Fig. 4]
           generated/step = accepted + 1 bonus token        [§6 fn.4]
```

## 3. Exact Method, Math & Implementation Spec
### 3.1 Production study design (the load-bearing part) — §3.1, Table 5, App. A/B
| Item | Exact spec (Self-Reported protocol) |
|---|---|
| Engine | **vLLM v0.10.1.1** unless stated (Table 5: Qwen3-8B Draft-Model and GLM-4.5-Air MTP rows on **v0.11.1rc1**); all default vLLM optimizations on: KV-cache management, continuous batching, chunked prefill, **CUDA Graphs** (§3.1). Tree study (§3.2): **SGLang v0.5.9**, FlashAttention-3 for chain, FlashInfer for tree, dynamic draft-tree policy default. |
| Hardware | **NVIDIA H100 80GB**: 1 GPU for 8B targets, **4 GPUs tensor-parallel=4** for 70B/106B targets (§3.1, Table 5, App. B.2). No consumer GPU, no ≤4B target, no quantized weights anywhere in main runs. |
| Targets | Llama3.1-8B-Instruct, Llama3-70B-Instruct (non-reasoning); Qwen3-8B (non-thinking) + Qwen3-8B-Thinking (reasoning); GLM-4.5-Air-106B (MTP reasoning only) (§3.1). `Qwen3-8B` = non-thinking mode, `Qwen3-8B-Thinking` = thinking mode (fn.1). |
| Proposers (§3.1, Table 6) | **n-gram** (training-free prompt lookup): k=3 default, k=5 variant on InstructCoder for Llama3.1-8B/Llama3-70B/Qwen3-8B; `prompt lookup max=7, min=3`. **EAGLE**: k=3, `yuhuili/EAGLE-LLaMA3.1-Instruct-8B` (0.25B, Table 3), `yuhuili/EAGLE-LLaMA3-Instruct-70B` (0.99B). **EAGLE-3**: k=3, `yuhuili/EAGLE3-LLaMA3.1-Instruct-8B` (0.425B), `AngelSlim/Qwen3-8B eagle3` (0.40B). **Draft-Model**: k=3, Llama3.2-1B-Instruct (1.23B) for 70B target, Qwen3-0.6B (0.596B) for Qwen3-8B. **MTP**: k=3, co-trained heads; measured **only on GLM-4.5-Air** reasoning (Table 5). Coverage gaps stated fn.2: no official EAGLE-3 weights for Llama3-70B, no EAGLE weights for Qwen3-8B, neither for GLM-4.5-Air → matrices in Table 5 are deliberately incomplete. **DSpark/DFlash: NOT in method list — untested.** |
| Workloads | 6 datasets (§3.1, App. A.1/Fig. 13): CNN/DailyMail (summarization), ShareGPT (multi-turn chat), InstructCoder (code editing), GSM8K (grade-school math), AIME22–24 + GPQA-Main (reasoning). Mean in/out lengths (Fig. 13): e.g. Qwen3-8B AIME in 115.9 / out 18,136.1 tok; GPQA in 239.3 / out 10,035.0; Llama3.1-8B ShareGPT out mean 706.7, CNN out 322.4. |
| Decoding | **temperature 0, top-p=1, top-k=−1** (pure greedy); max gen **8,192** tokens, extended to **32,768** for AIME/GPQA (§3.1). No sampling regime is measured — all acceptance/speedup numbers are greedy-only. |
| Metric | **Token throughput (tok/s)**; speedup = throughput(SD)/throughput(no-SD) at same batch (§3.1). Chosen because generation length is nondeterministic even greedy/no-SD (Table 1, below). |
| Batch regimes measured | Main end-to-end: **batch 1–128** (Fig. 1, Table 5) for non-reasoning; reasoning Qwen **1–16**, GLM **1–4** (Fig. 3, restricted to avoid KV-cache-full preemption, §3.2); time breakdown §5.1: **batch 1, 64, 128, 512** (500 CNN/DailyMail requests); acceptance §6: up to 200 requests/dataset, proposer allowed **up to 20 tokens/step** then discard all but one (oracle-length probe, not the k=3 deploy setting), non-reasoning capped 512 out, reasoning 32K. Requests replicated to fill target batch (§3.1). |
| Artifact (App. B) | vLLM profiling suite (Linux, Python 3.10, CUDA 12.8, H100-80GB ×1–4, ~500GB disk, `run-l3-8b.sh` 24–36h on 1×H100) + laptop simulator from pre-profiled traces (30–40 min, no GPU). Expected outputs: Fig. 1(a)–(d), Fig. 9, Fig. 11 trends (App. B.6). |

### 3.2 Math
- **Speedup model (Eq. 1, §4.1):** `E(speedup) = (1 − α^(k+1)) / ((1 − α)(k·c + 1))`. Symbols: `α` token acceptance rate, `k` proposed length, `c` draft/target per-forward time ratio. Measured `c` examples (§3.2): draft/target forward-time ratio ≈ **12.5%** (Llama3.2-1B→Llama3-70B) vs ≈ **37.5%** (Qwen3-0.6B→Qwen3-8B) — the single most important small-target warning in the paper.
- **Memory formulas (App. A.2):** static `M_static,GiB = (P_target + P_draft)·2 / 2^30` (FP16, 2 B/param; EAGLE draft params = head (+FC; EAGLE-3 also fusion FC + norm + own LM head, Table 3); Qwen3-0.6B LM head excluded, tied embeddings). Per-token KV `M_KV/token,KiB = L_h · 2 · n_kv · d_head · 2 / 2^10` (2 = K+V, last 2 = FP16 bytes). Worked: Llama3-70B 80·2·8·128·2/2^10 = **320 KiB/token**; +1B draft → 320+32 = **352 KiB**; EAGLE adds exactly 1 layer = **+4 KiB/token** (§5.2). Model specs Table 3: Llama3.1-8B 8.03B/L32/nkv8/d128; 70B 70.55B/L80; Qwen3-8B 8.19B/L36/nkv8/d128; EAGLE heads 1 layer each.
- **Oracle simulator (§8, App. B):** not an equation — trace-driven: at each position set proposed length = actual accepted length (oracle), or per-position max(EAGLE, n-gram) accepted length (Oracle Combine); ignores EAGLE-head KV partial-prefill cost on pause/resume (stated simplification, §8.2).

## 4. Verified Empirical Evidence & Ablations
All measured numbers below: **Self-Reported (study authors) on production vLLM/H100** (§3.1), greedy decoding. Oracle numbers: **simulator/theoretical (Self-Reported, trace-derived)**. Nothing here is Independent/third-party replicated.

### 4.1 Verification dominates — exact time breakdown (§5.1, Fig. 4; 500 CNN/DailyMail requests)
| Component | Exact reported size |
|---|---|
| **Verification (target forward)** | **42–95% of total time across all SD variants**, rising with model size and batch size; ≈72% at batch 1 for Llama3-70B+Draft-Model, ≈42% at batch 1 for Qwen3-8B+Draft-Model (draft share crowds it out) |
| Drafting — n-gram | **<2%** at all batch sizes (CPU-history lookup, §5.2) |
| Drafting — EAGLE/EAGLE-3 | **12–20% at batch 1 → 3–7% at batch 512** |
| Drafting — Draft-Model | Llama3-70B: **21% (bs1) → 3% (bs512)**; Qwen3-8B: **~47% (bs1) → 16% (bs512)**. ⚠ Text first summarizes draft-model drafting as “<40% across all batch sizes” then gives ~47% bs1 for Qwen3-8B — internal inconsistency in §5.1; quote the configuration-specific figures, not the summary. |
| Rejection sampling | **<1.7%** everywhere — negligible |
| vLLM overhead (scheduling etc.) | **3–12%**, falling with model/batch size (fixed cost amortized) |
| Implication stated (§5.1) | “runs of the large model on rejected tokens incur substantial wasted cost” hardest compute-bound; motivates §8 oracle |

### 4.2 Speedups claimed vs realized — measured (Figs. 1–3, §3.2; text-quoted points only)
| Claim / configuration | Exact number | Source |
|---|---|---|
| Every chain SD variant beats no-SD baseline (all workloads Fig. 1) | qualitative, with tree exception §4.3 | §1, §3.2 |
| Llama3.1-8B GSM8K EAGLE speedup, batch 1 → 128 | **1.73× → 1.21×** | §3.2 |
| ShareGPT EAGLE batch 1→32 decay: Llama3.1-8B vs Llama3-70B | 8B: **1.68×→1.61× (−4.3%)**; 70B: **1.96×→1.72× (−14.0%)** — larger model already compute-bound at small batch (4-GPU TP) | §3.2 |
| Draft-model paradox (GSM8K): acceptance 70B **75%** vs Qwen3-8B **81%**, yet gain **lower** on 8B | caused by `c`: 12.5% (70B setup) vs 37.5% (8B setup) | §3.2 |
| Reasoning Qwen3-8B-Thinking: EAGLE-3 / n-gram speedup on GPQA+AIME | EAGLE-3 **1.64–1.80×**; n-gram **1.50–1.58×** | §3.2, Fig. 3(e,f) |
| Reasoning GLM-4.5-Air MTP speedup GPQA-Main | **1.3–1.8×** (below its oracle bound); position acceptance **0.92 → 0.68 → 0.38** (draft positions 1→3) | §3.2, Fig. 3(g,h) |
| Best-method pattern (Fig. 1) | GSM8K/CNN/ShareGPT: EAGLE-3 or Draft-Model best; **InstructCoder: n-gram beats EAGLE/EAGLE-3 on Llama3.1-8B and Qwen3-8B** (prompt-copy workload) | §3.2, Fig. 1 |
| Fig. 1 curve points other than text-quoted above | `[UNVERIFIED — CHECK PDF PAGE 5]` (axes 1.0–2.0×, ≤2.5× InstructCoder panels; no numeric labels in text) | Fig. 1 |

### 4.3 Tree verification — wider is worse under load (§3.2, Fig. 2; SGLang, depth fixed 3)
| Setting | Batch-1 speedup | By batch 64 |
|---|---|---|
| Qwen3-8B GSM8K EAGLE-3: chain k=3 → tree k=6 (bf2) → tree k=21 (bf4) | **1.65× → 1.68× → 1.85×** | k=21 **<1× on all workloads, both models**; chain stays >1× throughout |
| Llama3-70B ShareGPT EAGLE | **1.81× → 1.90× → 2.03×** | same collapse |
| Accepted length (Qwen GSM8K) | 2.25 → 2.51 → 2.92 | acceptance **rate falls 0.415 → 0.300 → 0.095** (70B ShareGPT: length 2.29→2.55→2.93, rate 0.429→0.310→0.097) |

Lesson: tree width buys accepted length at batch 1 by spending verification on branches that are mostly rejected; under serving load verification cost collects the debt.

### 4.4 Acceptance variation — exact Table 4 (§6/App. A.3) + position/request breakdowns
`Generated length` = accepted + 1 bonus (§6 fn.4). Non-reasoning rows aggregate Llama3.1-8B + Llama3-70B; reasoning rows Qwen3-8B-Thinking only.
| Dataset | Method | Mean | Median | Std |
|---|---|---:|---:|---:|
| InstructCoder | n-gram | 7.27 | 6.57 | 4.19 |
| InstructCoder | EAGLE | 4.24 | 4.21 | 1.07 |
| InstructCoder | EAGLE-3 | 4.18 | 4.06 | 0.99 |
| CNN/DailyMail | EAGLE-3 | 3.08 | 2.97 | 0.61 |
| CNN/DailyMail | EAGLE | 2.32 | 2.31 | 0.21 |
| CNN/DailyMail | n-gram | 2.33 | 1.96 | 1.08 |
| ShareGPT | EAGLE-3 | 3.06 | 2.92 | 0.87 |
| ShareGPT | EAGLE | 2.82 | 2.68 | 0.80 |
| ShareGPT | n-gram | 2.02 | 1.37 | 1.87 |
| GSM8K | EAGLE-3 | 3.02 | 2.92 | 0.47 |
| GSM8K | EAGLE | 2.56 | 2.51 | 0.25 |
| GSM8K | n-gram | 1.41 | 1.28 | 0.45 |
| GPQA-Main | n-gram | 4.20 | 3.73 | 2.24 |
| GPQA-Main | EAGLE-3 | 2.78 | 2.49 | 0.87 |
| AIME22–24 | n-gram | 3.53 | 2.96 | 2.29 |
| AIME22–24 | EAGLE-3 | 2.62 | 2.50 | 0.54 |

- **By position (within request, §6/Fig. 6, GPQA Qwen3-8B-Thinking, 50 req/category; >13K panel n=22 EAGLE-3 / 26 n-gram):** short outputs (<4K): n-gram generated length rises ≈1.6→3.7 across the sequence; long outputs (>13K): n-gram ≈2.7–5 and rises faster; EAGLE-3 ≈2.1–2.5 (short) → ≈2.5–5.7 (long). N-gram **drops in the last position intervals** (final-answer/stop-token shift, less repetitive).
- **By request (§6/Fig. 7, box = 25–75th pct, whiskers 5–95th):** InstructCoder Llama3-70B per-request generation length EAGLE **2.7–7.4** vs n-gram **1.1–15.0** vs Draft-Model **5.6–18.3** tokens. Draft-Model has the longest median on most workloads but broad whiskers (early divergence per request); n-gram std ≈**2–5× EAGLE's**, heavy-tailed with bursts >15 tokens; EAGLE/EAGLE-3 compact symmetric, median typically **2–4**.
- **By dataset (§7/Fig. 9, InstructCoder BLEU-4 prompt↔output overlap):** n-gram beats EAGLE/EAGLE-3 only above BLEU-4 ≈**0.6** (Llama3.1-8B), by up to **+53%** relative speedup at k=3 and **+100%** at k=5 (text-quoted maxima). Coordinate-verified heatmap (Fig. 9a, Llama3.1-8B k=3 vs EAGLE; columns BLEU 0–0.2/0.2–0.4/0.4–0.6/0.6–0.8/0.8–1.0, bucket n=84/184/173/50/4): bs128 = −3/−3/+2/+8/+22%; bs64 = −11/−10/−1/+9/+28%; bs16 = −15/−14/−1/+13/+42%; bs1 = −15/−13/+1/+18/+53% (top bucket **n=4 only** — small-n tail, see §6). Same monotonic pattern for EAGLE-3/Qwen/70B panels (Fig. 9b–h); BLEU-1…10 checked same pattern (§7).
- **Nondeterminism control (Table 1, §3.1; ShareGPT Llama3.1-8B mean±std gen length):** even **no-SD** varies by batch (bs1 737±1048 → bs32 674±784 → bs128 714±930) and SD reshuffles it non-monotonically (bs128: no-SD 714±930, n-gram 739±1050, EAGLE/EAGLE-3 709±924) — authors attribute to kernel/float nondeterminism (He 2025), hence throughput metric. Any local bench must do the same (§8).

### 4.5 Oracle / simulator bounds — claimed vs realized (§8, Figs. 10–12; THEORETICAL, not deployed)
| Bound | Exact number | Status |
|---|---|---|
| Oracle-length n-gram, InstructCoder bs1 (Llama3.1-8B) | **≈2.75×** vs best fixed-k **≈2.1× (k=5)**; gap widens with batch (fixed-k decays faster) | Simulator upper bound (§8.1) |
| Oracle Combine (per-position best of EAGLE/n-gram, perfect predictor) | “up to **2.2× further** speedup” over best fixed strategy (§8.2); introduction claims adaptive combinations “improve end-to-end speedup **to 4.9×** vs no-SD” (§1) — Fig. 12a axis reaches 5.0. **These are not measured systems**: perfect method choice + perfect length + EAGLE KV pause/resume cost ignored (§8.2). GSM8K gains ≈0 (n-gram rarely long); InstructCoder largest. | Theoretical ceiling |
| Fig. 10/12 other curve points | `[UNVERIFIED — CHECK PDF PAGES 13–14]` beyond text-quoted values above | — |

### 4.6 Memory overhead (§5.2, Table 2; FP16, weights+KV only, activations excluded)
| Target | No-SD / n-gram static · per-token | EAGLE / EAGLE-3 | Draft-Model |
|---|---|---|---|
| Llama3.1-8B | 14.96 GiB · 128 KiB | EAGLE 15.43 · 132; EAGLE3 15.75 · 132 | — |
| Llama3-70B | 131.4 GiB · 320 KiB | EAGLE 133.3 · 324 | D-M 1B: 133.7 · 352 |
| Qwen3-8B | 15.25 GiB · 144 KiB | EAGLE3 16.00 · 148 | D-M 0.6B: 16.37 · **256** |

Static overhead: EAGLE +3.1% / EAGLE3 +5.3% (Llama3.1-8B), EAGLE +1.4% (70B), EAGLE3 +4.9% (Qwen3-8B); Draft-Model +1.8% (70B+1B) vs +7.3% (Qwen3-8B+0.6B). Per-token: EAGLE +4 KiB/token (+3.1% 8B, +1.3% 70B); Draft-Model on Qwen3-8B **144→256 KiB/token = 1.77×** — draft KV, not draft weights, is the small-target tax.

### 4.7 What drove gains vs marginal (authors' ablations)
- **Driver 1 — regime:** memory-bound (small batch) vs compute-bound (large batch/large TP model) decides whether verify cost is free or fatal (§3.2). Biggest single effect in the paper.
- **Driver 2 — `c` ratio:** draft-model wins on 70B (`c`=12.5%) and loses on 8B (`c`=37.5%) at equal/better acceptance (§3.2) — proposer *relative* cost, not acceptance alone.
- **Driver 3 — workload repetitiveness:** n-gram +0%→+53%/+100% purely from prompt overlap crossing BLEU≈0.6 (§7); reasoning length raises both methods' acceptance but n-gram's faster (§6).
- **Marginal/negative:** tree width beyond k=3 (batch-1 +0.03–0.22×, batch-64 <1×, §4.3); rejection sampling cost (<1.7%, never the issue); EAGLE vs EAGLE-3 drafting share (near-identical, §5.1) — their difference is acceptance (Table 4: EAGLE-3 mean > EAGLE on CNN 3.08 vs 2.32, GSM8K 3.02 vs 2.56).

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** **No target ≤4B.** Targets are 8B/70B/106B; ≤1B models appear only as proposers (Qwen3-0.6B, Llama3.2-1B, Table 6). No training-token budget exists (inference study; EAGLE heads are off-the-shelf fine-tuned checkpoints, §3.1).
- **Expected Behavior at 100M–150M (Stage 1) and 0.6B–4B (Stage 2):** **Unmeasured — do not extrapolate the 1.7–2.0× figures.** Two P36 results specifically warn against naive downward extrapolation: (i) draft-model economics invert as target shrinks because `c` grows (12.5%→37.5% from 70B→8B targets, §3.2) — at a 1–2B target a 0.6B draft would be prohibitive; (ii) an EAGLE-style 1-layer head is relatively cheaper (`c` small) but its acceptance at tiny scale is unknown. N-gram/prompt-lookup is the only variant here whose cost model (CPU lookup, 0 GPU memory, <2% time, §5) is scale-free by construction, and its gain is workload-copy-dependent (§7), not model-size-dependent in the paper's data.
- **KV-Cache, Host RAM & Peak VRAM Impact (paper hardware vs ours, honest):** Paper: H100-80GB FP16, static 14.96–16.37 GiB for 8B targets (Table 2) — **4–5× our entire 4GB budget before KV**. Per-token KV 128–256 KiB/token (Table 2) at FP16; at Stage-2 context (e.g. 8K tokens, batch 1) that formula (App. A.2) gives 1–2 GiB for an 8B-class GQA model — the paper never confronts a VRAM cap, never quantizes, and restricts reasoning batches to *avoid* KV-full preemption (§3.2), i.e. the exact failure a 4GB card hits first is designed out of their reasoning runs. For our 0.6–4B quantized targets the SD memory tax to budget is: EAGLE-head ≈ +1 layer KV (+4 KiB/token FP16 at d=128/nkv=8 — recompute per target config) and +0.25–0.43B×2B static; draft-model tax is the dangerous one (Qwen example 1.77× per-token KV, Table 2). N-gram adds **zero** GPU memory (CPU-resident history, §5.2). GTX 1650 Ti (SM75, 4GB, no TF32-class tensor paths of H100) + likely GGUF/llama.cpp-class engine ≠ vLLM FP16/CUDA-Graphs: **no P36 number is a prediction for our stack; §8 protocol exists precisely because of this.**
- **Verbosity & Wall-Clock Reality:** SD preserves the target distribution in theory; P36 measures throughput (tok/s), not tokens/task, and explicitly shows greedy output length itself jitters ±30% std across batch/SD (Table 1) — so “tokens/task” comparisons need length distributions, not point values. Wall-clock: realized chain speedups at batch 1 are ≈1.6–2.0× (text-quoted points, §4.2), decaying to ≈1.2× by batch 128; tree-k21 goes **negative** (<1×) by batch 64. Nothing in P36 inflates output length systematically (throughput metric removes length jitter, §3.1), but sampling-mode (temperature>0) behaviour is entirely unmeasured.

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **Compute-bound slowdown (the headline trap):** SD trades FLOPs for latency; once compute-bound, rejected-token verification makes SD *slower* than plain decoding — stated §1/§2 (citing Liu et al. 2024) and realized for tree-k21 (<1× by bs64, §3.2). Chain variants stayed >1× in Fig. 1, but the margin at bs128 is thin (EAGLE GSM8K 1.21×).
- **Small-target draft trap:** high acceptance ≠ speedup when `c` is large: Qwen3-8B/GSM8K 81% acceptance yet draft-model underperforms EAGLE-3 and sometimes n-gram (§3.2). Direct warning for any 0.6B-draft-for-1B-target Stage-2 idea.
- **Wide-tree verification debt:** k=21 acceptance rate collapses to 0.095–0.097 while accepted length only rises 2.25→2.92 (§3.2) — verifying 21 positions to gain 0.67 tokens. Any “block-parallel draft” claim (cf. DFlash REF) must publish its acceptance *rate* at serving batch, not just accepted length at batch 1.
- **Single-head MTP reuse decay:** GLM-4.5-Air ships only the first MTP module, reused for positions 2–3: acceptance 0.92→0.68→0.38 (§3.2). Native multi-head MTP (DeepSeek/Qwen style, REF R43) is **not** what was measured — do not transfer the 1.3–1.8× GLM number to other MTP implementations, nor the decay curve.
- **N-gram variance / small-n tail:** Fig. 9 top BLEU bucket for Llama3.1-8B is **n=4 requests** (0.8–1.0) — the headline “+53%/+100%” lives partly in tiny buckets; n-gram std is 2–5× EAGLE's (Table 4). Code-edit wins do not imply chat/math wins (GSM8K n-gram mean 1.41, worst in Table 4).
- **Nondeterminism masquerading as effect:** output length changes with batch size even without SD (Table 1); latency-per-request comparisons without throughput normalization and repeated requests are noise (§3.1).
- **Coverage gaps hidden in the matrix:** EAGLE-3@70B, EAGLE@Qwen3-8B, both@GLM unavailable (fn.2) — cross-model method rankings in Fig. 1 partly compare *different method sets*. Draft-Model/MTP rows also ran a different vLLM (v0.11.1rc1, Table 5).
- **Oracle is not a product:** Oracle Combine assumes perfect per-position method+length prediction and drops EAGLE-head KV re-prefill cost (§8.2). Quoting 4.9× as achievable is benchmaxxing; the paper frames it as headroom for a predictor that does not exist.
- **Greedy-only, FP16-only, H100-only, preemption-avoided:** temp=0 (§3.1), no quantization, no consumer GPU, reasoning batches capped to dodge KV-full preemption (§3.2). Temperature sampling, INT4/GGUF targets, and 4GB KV pressure are all outside the measured envelope.
- **Minor internal inconsistency:** §5.1 draft-model drafting “<40%” summary vs Qwen3-8B ~47%@bs1 specific figure (§4.1 above) — cite specifics.

## 7. Interactions & Conflicts With Other Pillars
P36 is the **guardrail dossier** for all REF speculative-decoding claims (manifest R69/R70/R71/R72, R43/R73). It directly measures none of DSpark/DFlash; mechanism-level transfer only, explicitly flagged:
- **DSpark (REF R69, confidence-scheduled semi-autoregressive):** UNTESTED in P36. Guardrail application: its draft cost `c` and per-position acceptance `α` must be measured in vLLM-class serving at batch 1 *and* batched (§8); a batch-1-only, prototype-engine claim is exactly what §§1–3 invalidate. Semi-autoregressive drafting lowers `c` vs full draft model — P36's Eq. 1 says that helps only if `α` holds at position 2–3 (cf. MTP decay 0.92→0.68→0.38).
- **DFlash (REF R71, block-diffusion parallel draft):** UNTESTED in P36. Parallel block drafting is the extreme of “cheap wide proposal” — P36's tree result (k=21 rate 0.095, <1× by bs64) is the cautionary analogue for verification-side cost, though DFlash's cost sits proposer-side; both sides must be time-broken-down (Fig. 4 format) before believing >6×-class lossless claims.
- **EAGLE-3 (REF R72):** DIRECTLY MEASURED here: stable acceptance (Table 4), best-or-tied on GSM8K/CNN/ShareGPT and reasoning (1.64–1.80×, §4.2), drafting 12–20%@bs1. This is the mature fallback baseline any DSpark/DFlash Stage-2 candidate must beat *locally*, at our batch sizes, not in its own abstract.
- **MTP (REF R43/R73):** PARTIALLY measured — only GLM-4.5-Air's single released head (§3.2). Interaction with Stage 1: co-trained MTP heads (DeepSeek-V3-style) are a *pretraining* loss design (Pillar 4/REF R73 warns SLMs struggle), whereas P36 measures MTP purely as inference proposer. Conflating the two is a category error this dossier exists to prevent.
- **Draft-Model (generic):** wins only when target≫draft (`c`≈12.5%@70B); loses at 8B (`c`≈37.5%). For Stage-2 0.6–4B targets, P36 predicts draft-model SD is the *least* promising variant unless the draft is a tiny head (i.e. EAGLE/MTP-like) — a prediction to test, not a citation.
- **N-gram ↔ EAGLE complementarity (Fig. 11, §8.2):** per-position winners alternate red/blue; hybrid/oracle routing is the paper's main research direction. Cheap Stage-2 version: prompt-lookup first (zero GPU cost), learned head fallback — routing heuristic itself must be benched, oracle numbers excluded from claims.
- **Quantization (P35/Pillar 7) × SD:** untested combination in both papers. Quantized target changes both `c` and verify-pass cost on SM75; SD acceptance under INT4 targets (draft/target mismatch) is unknown. Bench jointly (§8), never assume FP16 acceptance transfers to GGUF.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict: Watchlist as method / Adopt as Default Fundamental *measurement protocol* for Stage 2.** Do not adopt any SD variant as Stage-2 default on P36 evidence (wrong scale, wrong hardware, wrong precision); do adopt P36's decomposition (Eq. 1 variables + Fig. 4 time breakdown + Table 4 acceptance stats) as the mandatory reporting format.
- **Stage-2 bench protocol (recommendation, Derived from §§3–8 — our gates, not the paper's):**
  1. **Freeze baseline:** same target checkpoint + quantization + engine (llama.cpp-class on GTX 1650 Ti 4GB; record engine/version, SM75 limits, no CUDA-Graphs assumption from vLLM) with SD **off**; greedy (temp 0) primary, temp 0.7 secondary (P36 is greedy-only).
  2. **Batch regimes (both, always):** batch 1 (our real edge case) **and** batched 4/16/32-as-concurrency (or replicated requests, flagged as replicated per §3.1) — report speedup at every batch; a method <1.0× at any planned batch is rejected (tree-k21 lesson).
  3. **Variants ablated separately:** no-SD / prompt-lookup n-gram k∈{3,5} / native MTP head if shipped / EAGLE-3 only if a checkpoint exists for the exact target (else mark UNTESTED) / draft-model only with `c` measured (draft forward ÷ target forward on our GPU). DSpark/DFlash only if engine+checkpoint exist locally; otherwise blocked, not assumed.
  4. **Workloads:** code-edit (prompt-copy), chat, summarization, GSM8K-style math, long-CoT reasoning; bucket code-edit by BLEU-4 prompt↔output overlap (0–0.2…0.8–1.0, Fig. 9) and report bucket n (beware n=4 tails).
  5. **Mandatory metrics per cell:** tok/s + speedup vs no-SD (throughput, §3.1); acceptance `α` **per draft position** (1st/2nd/3rd) and generated-length mean/median/std (Table 4 format); time breakdown drafting/verification/sampling/overhead % (Fig. 4 format, via engine counters/profiler); peak VRAM; KV KiB/token recomputed via App. A.2 formula for our config; output tokens/task distribution (Table 1 format, ≥3 repeats — nondeterminism is real).
  6. **Oracle/simulator:** optional, labelled THEORETICAL; never in headline claims (4.9× lesson).
  7. **Adoption gates (ours):** batch-1 speedup ≥1.20× **and** no planned-batch regression <1.0× **and** verification share + `α`-by-position published **and** peak-VRAM fits 4GB with target KV at max context **and** gen-length distribution unchanged vs baseline. Anything failing a gate → REF/Watchlist, however good its abstract.
- **Stage 1 (from-scratch 100M–150M):** no SD adoption; only carry the MTP caution — if MTP heads are co-trained as an auxiliary loss, evaluate per-position acceptance decay (0.92→0.68→0.38 pattern) before claiming inference benefit, and keep it out of the Stage-1 pretrain ablation unless separately justified (REF R73).
- **Implementation pointers (verified in paper):** proposal/verification/sampling split and vLLM-side hooks are in the authors' SpecDecode-Bench vLLM fork + simulator (App. B.3.1 URLs in header); memory accounting formulas App. A.2/Table 3 are directly reusable for our VRAM budgeting. No PyTorch/Triton proposer code is given in the paper itself.
