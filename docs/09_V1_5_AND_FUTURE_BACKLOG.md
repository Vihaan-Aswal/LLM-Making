# 09 — Post-`v1.0` (`v1.5`) Future Upgrades & Frontier-Lab Option Menu

**STATUS: CANDIDATE BACKLOG — DECIDE AFTER `M15` `v1.0` SHIPS**  
**Freeze Notice:** Stage 1 (`docs/04`, `docs/05`, `src/`, `tests/`, `configs/`) is **100% FROZEN** for apples-to-apples scientific comparison against trained `Arm 0` & `Arm 1`. Nothing in this file alters `v1.0` Stage 1.

**Epistemic Tag Key (Strictly Enforced):**
- **`[PRIMARY VERIFIED]`** — Traced directly to audited dossiers (`research/100_COMPLETE_TECHNICAL_COMPENDIUM.md`, `research/updates/2026-12-hotfix/`) or primary-source Dec 2026 extracts (`research/updates/2026-12-dory2/dory2_extract.md`, `ling_hy_kimi_extract.md`).
- **`[VERIFIED PUBLIC SIGNAL]`** — Publicly observable model behavior, benchmarks, API specs, or release notes without full disclosed weights/recipes.
- **`[FIRST-PRINCIPLES DEDUCTION]`** — Architectural or training-physics deduction for closed proprietary labs (OpenAI, Anthropic, Google DeepMind). **Never cite deductions as leaked proprietary specifications.**

---

## Table of Contents
1. [Section 1 — `v1.5` Architecture & Looping Upgrades (From-Scratch Next-Gen Candidates)](#section-1--v15-architecture--looping-upgrades-from-scratch-next-gen-candidates)
2. [Section 2 — `v1.5` Scaling, Quantization & Compute Upgrades](#section-2--v15-scaling-quantization--compute-upgrades)
3. [Section 3 — Frontier Proprietary Lab Principles (OpenAI · Anthropic · Google DeepMind)](#section-3--frontier-proprietary-lab-principles-openai--anthropic--google-deepmind)
4. [Section 4 — `M15` Stage 1 Technical Report Must-Cite Frontier Validations](#section-4--m15-stage-1-technical-report-must-cite-frontier-validations)
5. [Section 5 — Post-`M15` Decision Protocol](#section-5--post-m15-decision-protocol)

---

## Section 1 — `v1.5` Architecture & Looping Upgrades (From-Scratch Next-Gen Candidates)

### 1.1 Elastic Looped Core + Zero-Init `256`-dim FiLM Loop Conditioning + Adaptive-Delta Gated Update
- **Tag:** `[PRIMARY VERIFIED]` (`dory2_extract.md` §§3.2–3.3, §5)
- **Origin / Source:** `NVIDIA Dory 2.0-4B` (`arXiv:2610.12582`, Dec 22, 2026; OpenMDW-1.1).
- **Exact Mechanism:** Input/Recurrent/Output partition with request-selectable loop count `k ∈ {1,2,3,4}` (`D_eff(k) = I + k·R + O`, zero extra parameters for looping). Each loop applies:
  - `s̃_i = s_{i-1} + h_in`, `r_i = R_θ(s̃_i; c_i)`, `s_i = s_{i-1} + β̂_i ⊙ (r_i − s_{i-1})`, where `β̂_i` combines per-token/per-channel gate `σ(W_β s̃_i + b_β) ⊙ softplus(γ)` with a loop-dependent exit gate.
  - MLP conditioner maps sinusoidal embeddings `[φ(τ_i); φ(κ)]` (`τ_i = i/k`, `κ = k/K`) to a **`256`-dim** vector `c_i` (FiLM/AdaLN scale+shift on RMSNorm input, gated rank-256 adapter, output scale; zero-initialized at grafting so `k=1` matches unconditioned base and later loops start as identity; `c_i` depends only on `(i, k)` and is precomputable for inference).
  - **Paired with our end-to-end trained `LPT (ω=128)` shared KV** instead of NVIDIA's per-loop default (`2.5×` KV @ `k=4`).
- **What Bottleneck It Solves:** Directly eliminates NVIDIA's documented untrained `last_loop` KV mismatch (`−1.4` avg, `−3.1` LiveCodeBench v6, **`−5.7` AA-LCR** at `k=4`) while unlocking dynamic per-request compute elasticity (`k ∈ {1..4}`) without extra GPU weights.
- **4 GB `sm_75` / Small-Scale Viability & Risk:** High viability at `62M–300M` scale (`c_i` is precomputable; adaptive-delta gate adds `d² + 2d ≈ 0.2%` params). Risk: loop-conditioning FiLM/adapter in Koi-4B adds `3.94%` (`155.6M` on `4B`) params and could shift INT4 sensitivity; must audit under `Trajectory-GPTQ` (`[P38]`).
- **Decision Trigger:** Pick this for `v1.5` IF `Arm 2`/`Arm 4` match Dense `BPB` within `≤ 0.02` and we want adaptive fast-vs-deep compute (`k=1..4`) on `4 GB` VRAM.

### 1.2 Delayed Mixed-Depth Pretraining
- **Tag:** `[PRIMARY VERIFIED]` (`dory2_extract.md` §4.1)
- **Origin / Source:** `NVIDIA Dory 2.0-4B` §4.1 (`arXiv:2610.12582`).
- **Exact Mechanism:** Train strictly at `k=1` for the first **`50%`** of tokens (e.g., `3.5T / 7T` in Dory 2.0), then zero-init graft loop conditioning and switch to mixed `k ~ Uniform{1,2,3,4}` with a rotating **`10%` `k=1` override** (`p_1 = 0.325`, mean `k̄ = 2.35`).
- **What Bottleneck It Solves:** Cuts total pretraining layer-execution compute to **`~1.31×`** of a 1-loop run (vs `2.35×` naive always-looping), while ensuring every optimizer step retains `k=1` gradients.
- **4 GB `sm_75` / Small-Scale Viability & Risk:** Viable in cloud pretraining (`1×` GPU can implement the `10%` `k=1` override across micro-batches instead of DP ranks). Risk: requires a clean mid-run graft step and careful LR schedule continuity (`WSD` plateau).
- **Decision Trigger:** Pick this for `v1.5` IF pairing with §1.1 elastic `k ∈ {1..4}` on a `≥ 10B`-token budget where full `k=4` pretraining exceeds free compute quota.

### 1.3 Self On-Policy Depth Distillation
- **Tag:** `[PRIMARY VERIFIED]` (`dory2_extract.md` §4.4, §7.2)
- **Origin / Source:** `NVIDIA Dory 2.0-4B` §4.4 (Dory 2.0 blog Fig. 6–7; post-RL stage absent in Koi-4B paper Table 6).
- **Exact Mechanism:** Self on-policy distillation (OPD) where student samples at loop `k` and the same model at `k′ = k+1` scores every token with advantage `δ_t^(k) = log p^(k′)(y_t | q, y_<t) − log p^(k)(y_t | q, y_<t)`. No gradient through teacher, no verifier, no external teacher. Depth ladder: `k=1,2,3` taught by `k+1`, with **`k′=4` frozen** at starting weights to anchor the ladder.
- **What Bottleneck It Solves:** Compresses deep-loop capability into cheaper shallow passes with **zero external teacher**: **`+12.5%` avg** (`38.5→43.3`) and **`+30.6%` Terminal-Bench 2.1** (`11.1→14.5`) at `k=1`; narrows `1↔4` gap `19.6 → 15.3` points.
- **4 GB `sm_75` / Small-Scale Viability & Risk:** Conceptually simple and GPU-light for small models. **Warning:** Dory 2.0 trained on math+code prompts only and suffered regressions on **`IFBench` (`−0.9%` to `−3.6%`)**, **`GDPval` (`−4.9%` at `k=4`)**, and **`τ³-Banking` (`−3.6%` `k=1` / `−2.5%` `k=4`)**. Must mix general/instruction-following prompts to avoid domain forgetting.
- **Decision Trigger:** Pick this for `v1.5` IF an elastic looped checkpoint (§1.1) ships and `k=1` latency/quality gap limits interactive laptop UX.

### 1.4 Zero-VRAM Self-Speculative Looped Decoding
- **Tag:** `[PRIMARY VERIFIED]` (`dory2_extract.md` §5)
- **Origin / Source:** `NVIDIA Dory 2.0-4B` §5 (`loop_draft` / `LoopMax` / `WaveFront` paradigm).
- **Exact Mechanism:** The same looped checkpoint drafts `3–4` tokens sequentially at `k=1` (`draft_loops: 1`) and verifies them jointly in parallel at `k=K` (`k=4`) via rejection sampling, preserving exact `k=K` output distribution. Input-block KV is shared between drafter and verifier (since input block is unconditioned).
- **What Bottleneck It Solves:** Delivers **`1.73×` @ 1K / `1.78×` @ 8K** batch-1 decode speedup vs plain `k=4` (batch 64: `1.29×` / `1.45×`) with **ZERO extra draft-model weights** in VRAM.
- **4 GB `sm_75` / Small-Scale Viability & Risk:** Ideal for `4 GB` VRAM where a separate draft model eats precious KV budget. Risk: requires custom `llama.cpp`/runtime support (upstream `llama.cpp PR #32766` still under review per HF README) and prefix-cache entries must be keyed per loop count.
- **Decision Trigger:** Pick this for `v1.5` IF elastic `k ∈ {1..4}` (§1.1) is trained and batch-1 decode at `k=K` is bandwidth-bound on `GTX 1650 Ti`.

### 1.5 Headwise Sigmoid Gated Attention
- **Tag:** `[PRIMARY VERIFIED]` (`[U06]`, `arXiv:2505.06708`, `Meta Muse-Glimmer-1.5-30B`)
- **Origin / Source:** `[U06]` (`arXiv:2505.06708`), independently converged on by `Meta Muse-Glimmer-1.5-30B`, `Qwen4`, `Olmicro`, and `LFM3`.
- **Exact Mechanism:** Multiplicative headwise sigmoid gate `Y_h = σ(W_{g,h} x) ⊙ Attn_h(x)` applied directly to each attention head's output before `W_O` projection (1 scalar gate per head).
- **What Bottleneck It Solves:** Eliminates attention sinks (`6.4×` reduction) and cuts extreme activation outliers **`10.7×` (`1053 → 98`)** at only **`+0.13%` params (`147K`)** and **`0.15%` FLOPs**—far cheaper than Elementwise `G1` (`+8.45%` params, excluded in `ADR-007`).
- **4 GB `sm_75` / Small-Scale Viability & Risk:** Trivial pure-PyTorch change with negligible memory/compute overhead and huge upside for `INT4` quantization stability. Low risk; needs 1-axis check under `Split-Muon` param routing (route tiny gate to AdamW or dedicated group).
- **Decision Trigger:** Pick this for `v1.5` IF `M12` INT4 quantization reveals outlier-driven degradation in attention blocks or `Arm 0–4` show massive-activation spikes.

### 1.6 Multi-Depth `Engram` (`L2 + L9`) + `GateRQ`
- **Tag:** `[PRIMARY VERIFIED]` (`ling_hy_kimi_extract.md` §2; `[P02]`; `arXiv:2610.35985`)
- **Origin / Source:** `Tencent Hy4.1-flash` (layers `[1, 11, 21, 31]`, 0-based; `63.4B`–`63.5B` params, `{2,3}`-gram, `K=8` hash heads/order) & DeepSeek `[2, 15]`, paired with `GateRQ` (`2610.35985`).
- **Exact Mechanism:** Split the Host-RAM `Engram` n-gram table budget across two depths (e.g., `L2 + L9` instead of single `L2`), optionally compressed with `GateRQ` 1-bit GPU sign-plane + selective Host-RAM bit-plane fetches.
- **What Bottleneck It Solves:** Tests whether mid-network factual recall (`L9`) improves knowledge injection over early-only (`L2`). `GateRQ` directly solves `Hy4.1-flash-INT4`'s lookup-table storage bottleneck (third-party analysis cited in extract claims `~59%` of the INT4 build is the uncompressed Engram table).
- **4 GB `sm_75` / Small-Scale Viability & Risk:** Major trade-off on `sm_75` PCIe Gen3 ×16: **2 PCIe prefetches vs 1** per token (doubles latency risk unless overlapped cleanly behind Stream-1 layers). Start with single `L2` numbers from `M14` before splitting depths.
- **Decision Trigger:** Pick this for `v1.5` IF `M11`/`M14` confirm `Arm 3/4` `Engram` wins on `PopQA`/factual recall AND `Pinned UVA` prefetch latency stays well hidden (`< 20 µs` / token).

### 1.7 Lightweight Multi-Stream Static Residuals
- **Tag:** `[PRIMARY VERIFIED]` (`ling_hy_kimi_extract.md` §2 for `iHC`; `Mistral 5` 3-stream static read/write/forget; `[P01]`)
- **Origin / Source:** `Mistral 5` (3-stream static read/write/forget) & `Tencent Hy4.1-flash` (4-stream **identity Hyper-Connections `iHC`**).
- **Exact Mechanism:** Widen the residual highway to `3–4` parallel streams using lightweight **Sinkhorn-free** static read/write/forget mixing coefficients instead of heavy dynamic `mHC` Sinkhorn iterations (`[P01]`).
- **What Bottleneck It Solves:** Expands residual bandwidth and cross-layer feature routing without `mHC`'s `~640` unfused ops/tok overhead.
- **4 GB `sm_75` / Small-Scale Viability & Risk:** High activation-traffic cost (**`3×–4×` residual read/write bandwidth**), which can hurt memory-bandwidth-bound `sm_75` decode and small-VRAM training. Must ablate cleanly at `112M` before any scale-up.
- **Decision Trigger:** Pick this for `v1.5` IF a quick `150M`-tok `112M` pilot beats `1`-stream baseline by `≥ 0.01 BPB` without regressing `GTX 1650 Ti` `tok/s` by `> 10%`.

### 1.8 Other Audited `v1.5` Candidates (Consolidated From `v2.1` Backlog)
All items below are `[PRIMARY VERIFIED]` unless tagged otherwise:

| Candidate | Origin / Source | Exact Mechanism | Bottleneck Solved | `4 GB sm_75` / Small-Scale Viability & Risk | Decision Trigger ("Pick IF...") |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`HelixLoop` + `AttnRes`** | `arXiv:2612.24497` (Dec 15, 2026) & `arXiv:2603.15031` | Pass-exit Loop Transition Block (`HelixLoop`); learned residual attention over prior layers (`AttnRes`). | Bridges depth-transition gap when looping lags Dense. | Small param overhead; risk of complicating `Loop-μP` folding and INT4 stability. | `P7a` / `Arm 2` lags Dense `BPB` by **`> 0.015`**. |
| **`ResFormer` + `Polar Switch`** | `[U03]` & `arXiv:2610.26742` | `+30` learnable value-residual scalars on dense arms (`ResFormer`); `Polar Switch` orthogonalization (`8–18%` faster than `Polar Express`). | Cheap dense expressivity & faster Muon step time. | Zero inference penalty for `Polar Switch`; `ResFormer` loses in looped/KV-tight layouts if unshared. | Training Muon step time is a bottleneck on larger `v1.5` (`≥ 500M`) dense arms. |
| **`3:1` Local SWA (`RoPE`) : Global (`NoPE`) + Asymmetric KV Quant** | `Meta Muse-Glimmer-1.5-30B` | Keep local SWA KV cache in `BF16`; quantize **only global KV** to `INT4 g=32`. | Preserves crisp local syntax/code precision while slashing global KV memory `4×`. | Very `4 GB`-friendly; requires hybrid SWA/global attention kernel support in `llama.cpp`. | Long-context (`≥ 16K–32K`) KV cache caps `v1.5` on `4 GB` VRAM. |
| **`TurboQuant` / `HLA` / `TALA` / `GALA`** | `arXiv:2504.19874` (`3.5`-bit KV), `arXiv:2610.07940` (`HLA`, `10.7×` looped KV cut), `[P11]` (`TALA`), `[R78]` (`GALA`, `FP8` residuals) | Low-bit KV compression (`TurboQuant`), cross-loop/latent KV sharing (`HLA`, `TALA`), and `FP8` residual stream (`GALA`). | Compresses KV cache & activation memory for looped/long-context models. | `FP8` residuals (`GALA`) require `sm_89+`/`sm_90+` — NOT `sm_75`. `TurboQuant`/`HLA` need custom decode kernels. | `LPT` `6,144 B/tok` is still too large for target `32K–64K` `4 GB` deployment. |
| **`MoR` (Mixture of Recursions)** | `[P06]` | Per-token dynamic loop-exit routing. | Saves compute on easy tokens. | **Lost at `135M` (`+0.106` NLL, `−4.04%` acc)** — strictly deferred to **`≥ 360M` scale**. | Scaling `v1.5` to `≥ 360M`–`1B` with token-level compute budgets. |
| **`3-Token MTP` + KV-Sharing Drafters** | `Mistral 5`, `[R73]` SLM curriculum; `DFly2.1` (`ling_hy_kimi_extract.md` §2: `5L, 0.85B`, top-`k` KV+Index share, `vllm method: dfly`), `DFlash-2`, `DSpark` (`Ling-3.3-flash-dspark`) | Predict 3 future tokens during pretraining (`MTP`) or train tiny block-parallel drafter sharing target KV. | Multi-token speculative decode with minimal/zero extra KV memory. | Watch `[P36]` `<1.20×` gate on `sm_75`: small models can invert draft overhead. | Batch-1 `tok/s` on `GTX 1650 Ti` needs `> 1.20×` boost without exceeding `3.5 GiB`. |
| **Linear-Attention Hybrids (`GDN`, `GDP`, `KDA+CSA`)** | `Olmicro` `GDN`, `Mistral 5` `GDP n_h=3`, `Ling 3.3-flash` `63 KDA + 9 CSA` (`4:1` indexer, `topk 2048`) | Fixed-size recurrent state replaces most quadratic attention layers. | Sub-quadratic memory/prefill at `64K–1M` context. | **ONLY for `≥ 64K` context / future non-`sm_75` kernels** — `FLA`/GDN lacks verified `sm_75` speedups and loses to FA2 below `T=4096` (`[B03]`). | Target context shifts to `≥ 64K` on `sm_80+`/`sm_90+`/`sm_120` hardware. |
| **SwiGLU / Logit Clamping** | `DeepSeek-V4.1`, `Ling-3.3-flash` (`SwiGLU-clip limit 10` on layers 65–72), `Mistral 5`, `Gemma 4` (`softcap=30`) | Hard/soft clamp extreme SwiGLU activations (`limit=10`) and final logits (`softcap=30`). | Prevents outlier explosions, stabilizes late-layer gradients & `INT4` quantization. | Near-zero FLOP/param cost; safe on `sm_75` and small scale. | Training spikes or `INT4` outlier clipping appear in `M12` or `≥ 500M` runs. |

---

## Section 2 — `v1.5` Scaling, Quantization & Compute Upgrades

### 2.1 Free Overtraining Scaling (`10B–15B` Tokens on Winning `v1.0` Hero)
- **Tag:** `[PRIMARY VERIFIED]` (compute strategy per `ADR-016` & Stage 1 scaling budget)
- **Origin / Source:** Kaggle free `20 hrs/wk` `TPU v5e-8` (`128 GB` HBM), **IndiaAI Compute Portal (`₹65/hr` via university)**, **Google TRC**, or **Modal Academic Grants**.
- **Exact Mechanism:** Take the winning `v1.0` architecture (`Arm 2`/`Arm 4`) and scale from `2.5B` tokens (`22.4×` Chinchilla) to **`10B–15B` tokens (`90×–135×` Chinchilla)** on verified permissive corpora.
- **What Bottleneck It Solves:** Moves past compute-optimal regime into **inference-optimal overtraining** where tiny `62M–150M` models gain massive `BPB`/reasoning headroom per deployed byte.
- **4 GB `sm_75` / Small-Scale Viability & Risk:** Identical `4 GB` deploy footprint (zero extra VRAM!). Risk: `TPU v5e-8` requires a JAX/XLA port (do not start until `v1.0` ships).
- **Decision Trigger:** Pick this for `v1.5` IF `v1.0` finishes and either free TPU/TRC quota or IndiaAI university compute is approved.

### 2.2 `QAD` (Quantization-Aware Distillation)
- **Tag:** `[PRIMARY VERIFIED]` (`Meta Muse-Glimmer-1.5-30B` & `Dory 1.0`; note: term **"QAD" does NOT appear** in `Dory 2.0` sources per `dory2_extract.md` §1.3 — Dory 2.0 names its stage "depth distillation")
- **Origin / Source:** `Muse-Glimmer-1.5-30B` & `NVIDIA Dory 1.0`.
- **Exact Mechanism:** Full-vocabulary forward-KL distillation from the frozen `BF16` twin checkpoint into an `INT4`-weight student checkpoint.
- **What Bottleneck It Solves:** Recovers quantization damage (reported `~2.0%` loss vs steeper PTQ degradation) without needing external teachers or massive RL sweeps.
- **4 GB `sm_75` / Small-Scale Viability & Risk:** Directly boosts `4 GB` `sm_75` quality per byte. Risk: requires storing both `BF16` teacher and `INT4` student logits in cloud GPU memory during the short recovery pass.
- **Decision Trigger:** Pick this for `v1.5` IF `M12` `Trajectory-GPTQ` still leaves `> 3%` `INT4` degradation relative to `BF16`.

### 2.3 Training Speedups for Larger `v1.5` Scales (`≥ 500M`)
- **Tag:** `[PRIMARY VERIFIED]` (`ling_hy_kimi_extract.md` §1 for `W4A8`; Blackwell `MXFP8`; `M14` deferred item)
- **Origin / Source:** `Ling-3.3-flash` (`W4A8` post-training), NVIDIA Blackwell (`MXFP8`), local `sm_75` kernel backlog (`Triton SPLIT_K`).
- **Exact Mechanism:**
  - `W4A8` during RL/post-training (`Ling-3.3-flash`) to cut rollout VRAM and raise batch size.
  - `MXFP8` training on Blackwell (`RTX PRO 6000` / `B200`) once `d_model ≥ 1024` justifies cast overhead.
  - Custom **`Triton` `SPLIT_K` W4A16 GEMV** kernel for `sm_75` (`GTX 1650 Ti`) batch-1 decode.
- **What Bottleneck It Solves:** Removes memory/throughput ceilings at `≥ 500M` scale and accelerates local `sm_75` decode.
- **4 GB `sm_75` / Small-Scale Viability & Risk:** `MXFP8` is Blackwell-only (never `sm_75`). `Triton SPLIT_K` is safe on `sm_75` but must beat `llama.cpp` `Q4_K_M` to justify maintenance.
- **Decision Trigger:** Pick this for `v1.5` IF scaling past `500M` params or if `M14` shows Python/pure-PyTorch `W4A16` GEMV lags memory-bandwidth ceiling by `> 2×`.

### 2.4 Additional `v1.5` Compute, Data & Archived Stage 2 Backlog Items
- **`sm_75` Mixed `BF16` GEMM + `FP32` `EFFICIENT` SDPA Inference Path:**
  - **Tag:** `[PRIMARY VERIFIED]` (from local `logs/gate0_hardware_baseline.txt` / Month 1 `M14`)
  - **Origin / Source:** Local `GTX 1650 Ti` Gate 0 baseline (`BF16` GEMM `1.64 TFLOP/s` vs `FP32` `1.69 TFLOP/s`, while `BF16` SDPA falls back to slow `MATH` `2.685 ms` vs `FP32` `EFFICIENT` `0.617 ms`).
  - **Exact Mechanism:** Keep weights/GEMMs in `BF16` to halve VRAM/bandwidth, cast Q/K/V into `FP32` strictly for `EFFICIENT` SDPA.
  - **Bottleneck Solved:** Halves GEMM memory traffic on `4 GB` `sm_75` without hitting `BF16` `MATH` SDPA's `4.3×` slowdown.
  - **Viability & Risk:** Purely local inference path; small cast overhead must be benchmarked against pure `FP32` at `M14`.
  - **Decision Trigger:** Pick IF `M14` shows `BF16` GEMM + `FP32` SDPA beats both pure `FP32` and `BF16` `MATH` on `GTX 1650 Ti`.
- **`CLIMB` Proxy Mixture-Search Method on Legal Pools:**
  - **Tag:** `[PRIMARY VERIFIED]` (`[U04]` method only — **corpus `nvidia/Nemotron-ClimbMix` remains HARD-BANNED `CC BY-NC 4.0`!**)
  - **Origin / Source:** `[U04]` `CLIMB` clustering/mixture-search algorithm applied strictly to legal `ODC-By`/Apache-2.0/`MIT` pools (`FineWeb-Edu`, `FineMath-4+`, `Cosmopedia-v2`, `opc-fineweb-code-corpus`).
  - **Exact Mechanism:** Embed + cluster documents, run cheap proxy-model mixture sweep to optimize domain weights before full `10B–15B` run.
  - **Bottleneck Solved:** Replaces hand-guessed `55/45` annealing ratios with empirically optimal data mixture weights.
  - **Viability & Risk:** Clean Apache-2.0 provenance; small upfront Modal CPU/GPU sweep cost.
  - **Decision Trigger:** Pick IF scaling to `10B–15B` tokens (§2.1) where mixture gains compound.
- **Local Inference-Time Best-of-`N` (`K=2–4`) with Live `pytest`/`bash` Verification:**
  - **Tag:** `[FIRST-PRINCIPLES DEDUCTION]`
  - **Origin / Source:** Local `4 GB` edge coding workflow extension.
  - **Exact Mechanism:** Generate `K=2–4` compact diffs/commands locally via `llama.cpp` and score them with live sandboxed `pytest`/`bash` execution on CPU.
  - **Bottleneck Solved:** Trades a few extra seconds of local compute for dramatic `Pass@1 → Pass@K` accuracy lift at zero extra VRAM.
  - **Viability & Risk:** Zero VRAM cost (sequential `K=2–4`); risk is `2×–4×` wall-clock latency if diffs are verbose.
  - **Decision Trigger:** Pick IF Stage 2 `Q4_K_M` `Pass@4` exceeds `Pass@1` by `≥ 15 pp` on the local CLI suite.
- **Archived Stage 2 `v2.1+` Backlog:**
  - **Tag:** `[PRIMARY VERIFIED]` (`ADR-019`, `ADR-020`, `ADR-021`)
  - **Items:** **(1) `Same-Origin MOPD` (`[P37]`)** (cut from `v2.1` core; revisit only if multi-domain RL causes forgetting); **(2) `W3 Reasoning-QAT` (`[P35]`)** (`GPTQ → KD → GRPO` order; `W2` coding stays permanently hard-banned); **(3) Layer-3 Offline Self-Pruning Skill Loop** (automated `SKILL.md` pruning deferred from `v2.1` hand-crafted 5–7 cards).
  - **Bottleneck Solved:** Multi-domain consolidation, sub-4-bit memory savings, and autonomous skill hygiene.
  - **Viability & Risk:** High engineering complexity relative to `v2.1` 1-GPU budget; evaluate individually only after `M22` ships.
  - **Decision Trigger:** Pick ONLY one item IF `M21`/`M22` exposes a concrete failure that simpler fixes cannot solve.

---

## Section 3 — Frontier Proprietary Lab Principles (OpenAI · Anthropic · Google DeepMind)

> **Epistemic Disclaimer:** None of OpenAI, Anthropic, or Google DeepMind disclose full proprietary weights/recipes for closed frontier models. Below we cleanly separate **`[VERIFIED PUBLIC SIGNAL]`** from **`[FIRST-PRINCIPLES DEDUCTION]`**—do **not** present deductions as leaked internal specs.

### 3.1 OpenAI (`GPT-6.3 Astra`) — Efficiency Principles
- **Token Conciseness & Adaptive Thinking Budgets:**
  - `[VERIFIED PUBLIC SIGNAL]` Frontier reasoning models expose tunable effort tiers (`low`/`medium`/`high`/`max`) and emphasize fewer output tokens per solved task across public benchmarks.
  - `[FIRST-PRINCIPLES DEDUCTION]` Cutting wasted reasoning tokens yields a **`3×–5×` effective efficiency multiplier** *before* any kernel tuning → directly informs our **Gated `ALP`** (`ADR-020`) and future `reasoning_effort` tiers.
- **Memory-Bandwidth-First Decode:**
  - `[VERIFIED PUBLIC SIGNAL]` At batch 1, autoregressive decode latency scales linearly with weight + KV bytes moved from memory.
  - `[FIRST-PRINCIPLES DEDUCTION]` Optimize `bytes_read / tok` first → aligns with `LPT (ω=128)` + `GateRQ` + `Q4_K_M`/`q8_0 KV` + `DSpark` / self-speculative drafting (§1.4).
- **Internal Mega-Teacher → Sleek Student Distillation:**
  - `[VERIFIED PUBLIC SIGNAL]` Multiple labs publicly separate heavy research flagships from fast "mini"/"flash"/"astra"-class serving tiers.
  - `[FIRST-PRINCIPLES DEDUCTION]` Ship small models distilled from strong verified teachers rather than attempting to serve unshippable flagships directly (in our Apache-2.0 repo, strictly via **open-weight MIT/Apache-2.0 teachers**, never closed APIs).

### 3.2 Anthropic (`Claude Fable 5.2`) — Quality & Taste Principles
- **Obsessive "Anti-Slop" Data Curation & Repo Structural Integrity:**
  - `[VERIFIED PUBLIC SIGNAL]` `Meta Muse-Glimmer-1.0 → 1.5` kept an identical 52-layer architecture yet jumped `DeepSWE 4.4 → 74.1` via data quality, distillation, conciseness, and abstention calibration.
  - `[FIRST-PRINCIPLES DEDUCTION]` Data curation and structural cleanliness dominate marginal architecture tweaks at fixed compute budgets.
- **Messy Real-World Multi-File / CLI RL Environments:**
  - `[VERIFIED PUBLIC SIGNAL]` Frontier coding agents are evaluated heavily on multi-file repo tasks and real terminal harnesses (`Terminal-Bench`, `SWE-bench`, `OSWorld`), not isolated LeetCode puzzles alone.
  - `[FIRST-PRINCIPLES DEDUCTION]` Ground RL strictly in realistic multi-file `git diff` + `pytest`/`bash` sandboxes (`SWE-smith`, `R2E-Gym`, `SWE-ReBench`).
- **Anti-Reward-Hacking, Minimal-Diff Taste & Honest Abstention:**
  - `[VERIFIED PUBLIC SIGNAL]` `Muse-Glimmer-1.5` achieved a `51%` decline rate on unanswerable queries, cutting hallucinations `84% → 34%`.
  - `[FIRST-PRINCIPLES DEDUCTION]` Combine separate read-only grading, `.git` history scrubbing, scope-overreach `git diff` boundary checks (`ADR-023`), explicit abstention tasks, and mandatory **50-sample human-eyes audits**.
- **Preserving Post-Training Entropy:**
  - `[VERIFIED PUBLIC SIGNAL]` Open literature (`[P25]` §5.3) confirms Forward-KL / JSD beats Reverse-KL post-RL (`14/20` tasks) by avoiding entropy collapse.
  - `[FIRST-PRINCIPLES DEDUCTION]` Avoid overly aggressive KL/mode-seeking distillation before RL so the student retains exploration diversity.

### 3.3 Google DeepMind (`Hydrogen → Carbon → Neon → Argon` Flywheel) — Smaller-Beats-Bigger Physics
- **`Pass@K → Pass@1` Verifier Search Amplification:**
  - `[VERIFIED PUBLIC SIGNAL]` Sampling `K = 4–64` verified attempts and filtering by executable verifiers produces training data exceeding a teacher's single-shot `Pass@1`.
  - `[FIRST-PRINCIPLES DEDUCTION]` Compressing verifier-filtered test-time search into a smaller student allows the student's `Pass@1` to **beat the teacher's own `Pass@1`** → adopted in `ADR-023` (`K=2–4` retry amplification at `M18`).
- **Dense Soft-Target Logit KD ("Dark Knowledge"):**
  - `[VERIFIED PUBLIC SIGNAL]` Full-vocab soft targets carry dramatically higher information density per token than 1-bit hard next-token labels.
  - `[FIRST-PRINCIPLES DEDUCTION]` Candidate for future **same-tokenizer `v1.5`** pretraining/annealing when a strong open-weight Apache-2.0/MIT teacher shares the student vocabulary (`~100×` richer signal per step).
- **Extreme Overtraining (`100×–300×` Chinchilla) + Mandatory `Distill → Fresh On-Policy RL` Cascade:**
  - `[VERIFIED PUBLIC SIGNAL]` Modern tiny open models routinely train far past Chinchilla (`20×`) and layer on-policy RL on top of distilled SFT checkpoints.
  - `[FIRST-PRINCIPLES DEDUCTION]` Never stop at distillation alone — always follow brief SFT/distillation with fresh on-policy RL (`SDPO + Dr. GRPO`), and target `100×+` Chinchilla when scaling `v1.5` (§2.1).
- **Vertical Silicon-to-Shape Co-Design:**
  - `[VERIFIED PUBLIC SIGNAL]` Production kernels run near peak efficiency only when tensor shapes match hardware tile sizes.
  - `[FIRST-PRINCIPLES DEDUCTION]` Keep aligning logical shapes to physical silicon (e.g., our `ω=128` ↔ `FlexAttention BLOCK_SIZE=128`, `192` ↔ `64`, `FP32`/`BF16` ↔ `sm_75`).

---

## Section 4 — `M15` Stage 1 Technical Report Must-Cite Frontier Validations

All items below are **`[PRIMARY VERIFIED]`** (except the third-party `59%` note, tagged explicitly):

1. **`NVIDIA Dory 2.0-4B` (Dec 22, 2026) Validates Our End-to-End Trained `LPT (ω=128)`:**
   - Per `dory2_extract.md` §5, Dory 2.0 **did NOT train away** the `last_loop` KV mismatch. Serving `k=4` with `recurrent_kv_cache_mode: "last_loop"` drops **`−1.4` avg** across 10 benchmarks (`56.2 → 54.8`), **`−3.1` on LiveCodeBench v6** (`77.4 → 74.3`), and **`−5.7` on AA-LCR** (`73.0 → 67.3`).
   - This directly validates our decision to train `LPT (ω=128)` **end-to-end with non-detached `C⁽¹⁾`** (`docs/04`, `ADR-005`).
2. **`Tencent Hy4.1-flash` (Dec 2026) Validates Our `Arm 3/4` `Engram` + `GateRQ` Hypothesis:**
   - Per `ling_hy_kimi_extract.md` §2, Tencent independently ships **`63.5B` (`63.4B` exact) `{2,3}`-gram `K=8` `Engram`** tables at layers `[1, 11, 21, 31]` inside a `220B` / `~12B` active flagship.
   - Third-party analysis cited in `ling_hy_kimi_extract.md` §2 notes that the uncompressed lookup table occupies **`~59%` of the INT4 build** (treat as third-party, not Tencent-stated) — directly motivating our `GateRQ` (`arXiv:2610.35985`) experiment in `M10`/`M12`.
3. **`Polar5` Quantization Paradox (`M12` Month 1 Discovery):**
   - Our original empirical finding to report in `M15`: **`1.95×` naive RTN loss vs `1.02×` GPTQ recovery on `Polar5`** compared to 6-point tuned `AdamW`.
   - **Required `M12` Cross-Check:** Explicitly test whether `Polar5`'s `1.95×` naive RTN sensitivity compounds with `[P38]` **Looped Feedback Exposure** on `Arm 2`/`Arm 4` and verify whether **`Trajectory-GPTQ` + `GateRQ`** fully rescues looped `Polar5` models.

---

## Section 5 — Post-`M15` Decision Protocol

1. **Freeze & Finish `v1.0` First:** Do not start any `v1.5` experiment until `M15` publishes all 5 arms (`0..4`) with real 4-axis logs.
2. **Diagnose Real Bottlenecks:** Inspect measured `BPB`, `2K–8K` Needle Recall, `PopQA` log-prob, `α_t = 0` unplug delta, `GateRQ` prefetch latency, and `[P38]` `Trajectory-GPTQ` / `Polar5` RTN gap.
3. **Select Strictly `1–2` Highest-ROI Upgrades:** Never stack 6 untested ideas at once — isolate variables so `v1.5` remains scientifically legible.
4. **Draft Fresh ADRs (`ADR-024+`):** Log exact tensor shapes, hypotheses, primary citations, and rollback criteria in `docs/02` before touching code.
5. **Re-Verify Budget & Legal Provenance:** Confirm every promoted corpus/teacher/runtime passes Apache-2.0/MIT compatibility and fits inside available free/grant compute.
