# 07 — Stage 2 Specialist RL, Quantization & 4 GB `sm_75` Serving Specification

**Version:** `v2.1 (Final Pre-Build Freeze, Dec 17 2026)` · **Status:** LOCKED (`ADR-009`, `ADR-013` pending `M16` gate; as amended by `ADR-020`, `ADR-021`, `ADR-023`)  
**Target Domain:** Coding & Terminal / Linux CLI Reasoning (formally confirmed at `M15`)  
**Budget:** Saved `$20–$30` personal cash + Month 2/3 free Modal `$30` credits (after `~$12–$14` Stage 2 data factory in `docs/06`)  
**Hard Serving Ceiling:** **`≤ 3.5 GiB` peak VRAM** (weights + KV + runtime) on **NVIDIA GTX 1650 Ti (`3,793 MiB` free, `sm_75`)** at `≥ 8K–16K` context.

---

## 1. Permissive Base Model Shortlist & Legal Audit Gate (`M16` → `ADR-013`)

### 1.1 Approved Candidate Shortlist (Verify Exact License & Live `sm_75` Speed Before Training!)
| Candidate | Exact Params (HF API) | BF16 KV Slope | License & Verification Gate | Engineering Profile |
| :--- | :---: | :---: | :--- | :--- |
| **`openbmb/MiniCPM5-2B-SFT`** (or `MiniCPM5-2B-Midtrain`) (`[B12]`) | `2,516,756,480` (`1.982B` non-emb) | `43,008 B/tok` (`q8_0` KV serving) | **`Apache-2.0` verified on `github.com/OpenBMB/MiniCPM`** | **PRIMARY TRAINING START (ADR-020):** Official `Q4_K_M` GGUF = **`1.56 GB` (`1.45 GiB`)** → `~2.20 GiB @ 16K`, `~2.55 GiB @ 32K`, `~2.90 GiB @ 48K` with `q8_0` KV (`≤3.5 GiB` fits). Unmodified **`openbmb/MiniCPM5-2B`** is **NEVER** the RL start — it is our **north-star evaluation baseline**. |
| **`allenai/olmicro-2.7b-base`** (`[B08]`) | `2.69B` (`2.53B` non-emb) | **`24,576 B/tok`** (`1.55 GiB` @ 64K incl. GDN) | **`Apache-2.0`** (verified) | **Top Hybrid Candidate:** Best long-context KV (`4:1` GDN:Full NoPE), clean base for RL-from-base; gated on `llama.cpp` / `sm_75` hybrid runtime smoke test. |
| **`microsoft/Aion-1.0-Instruct-2.3B`** (`[B09]`) | `2,288,831,488` (tied) | `28,672 B/tok` + `168 MiB` SWA cap | **`MIT`** (verified ×3) | Clean MIT license, lowest growing pure-attn KV; gated on auditing `modeling_aion_instruct.py` sliding eviction & GGUF export. |


`Olmicro-2.7B`/`Aion-2.3B` rows above are documented alternates ONLY if `M16` re-opens via new ADR. `MiniCPM5-15B-A2.5B` MoE probe **CUT** from v2.1 core (ADR-021). **Optional Reference Comparator (`ADR-023`):** `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B` (`OpenMDW-1.1`, `k=2/4`) may be used strictly as an evaluation reference alongside unmodified `MiniCPM5-2B` (check `llama.cpp PR #32766` merge status at `M21`).

### 1.2 Hard-Excluded Models (NEVER Select as Stage 2 Weights)
- **`LiquidAI/LFM3-1.7B` (`[P24]`):** `lfm1.0` §5b commercial-revenue ban (`≥$10M` not licensed).
- **`IFM/K2-Horizon-0.9B` (`[B10]`):** Mandated `≥32,768` output-token contract (verbosity trap).
- **`Nanbeige/Nanbeige4.3-3B` (`[P03]`):** `180,224 B/tok` BF16 KV (`4.17B` total leaves `<10K` KV in `4 GB`) + `131K` cap.
- **`google/gemma-4-E2B` (`[P23]`):** `4.70 GB` BF16 PLE table (`45.8%` of `5.12B` total) (`[B14]` serving audit).

---

## 2. Brief Warmup SFT & Pre-RL KD Discipline (`M18` — `[P25]`, `[P27]`, `[P28]`)

- **Training Input:** **Start checkpoint `openbmb/MiniCPM5-2B-SFT`** (or `MiniCPM5-2B-Midtrain`); `8,000–12,000` verified trajectories surviving the 5-Stage Funnel (`docs/06`), formatted with the single frozen `eval/chat_template.jinja`.
- **NON-NEGOTIABLE LOSS-MASKING INVARIANT (`docs/06` Trap #2):**
  - Compute Cross-Entropy loss **STRICTLY on `assistant` tokens** (reasoning, tool calls, final reply).
  - Assert via unit test: **`loss_mask == 0` on EVERY `system`, `user`, and `tool_response` (`stdout`/`stderr`/file) token!**
- **Brief Saturation Rule (`[P27]` Table 17):** Train briefly (**`K = 75–150` steps**) purely to lock in the 5 Atomic Tools, `load_skill`, minimal-diff format, and clean abstention. From the `MiniCPM5-2B-SFT` start, A/B test `K=75` SFT vs. direct RL on dev pass rate! **NEVER RLVR-warm a student before any distillation stage (`[P27]` Obs 4.1: dropped `38.5→28.4%`).**
- **Pre-RL White-Box Logit KD Rule (`[P25]` §5.3):** If optional same-tokenizer white-box logit KD is ever run before RL (same-family larger teacher → `MiniCPM5-2B-SFT` student), **MUST use Forward-KL or Generalized JSD (`β ∈ [0.5, 0.9]`), NEVER Reverse-KL** (`[P25]` §5.3 proved FKL/JSD beats RKL post-RL on `14/20` tasks because RKL crushes `Pass@16` exploration entropy!).

---

## 3. Verifiable Multi-Turn Tool-Integrated RL (`M19`–`M20` — `[P29]`–`[P34]`, `[P37]`, `[P39]`)

### 3.1 Multi-Turn REPL Environment & Reward Definition
- **Interactive Loop (`TIR`):** Student solves fresh held-out Coding & Terminal tasks (`~10,000` problems disjoint from SFT & final eval) inside zero-network **`bwrap`/`nsjail` parallel worker pool** in the Modal `RTX PRO 6000` (`96 GB`) GPU container with the 5 Atomic Tools (`≤ 4` tool turns/episode, `MAX_TOKENS = 2048` assistant tokens; `4096` for hard CLI); **`.git` scrubbed past base commit** (block `git log --all`/`git reflog`). RL harness locked to **`verl`/`TRL` + `andrewgcodes/faircast`** — NEVER hand-written distributed RL.
- **Exact Binary Ground Truth (`r_exec ∈ {0, 1}`):**
  - **Solvable Tasks (`~85–90%`):** `1` iff final `git diff` passes ALL hidden holdout `pytest`/shell tests inside a **separate read-only `bwrap`/`nsjail` grading sandbox** (`docs/06` Stage 2); exact `pytest`/`bash` `stderr` tracebacks feed the `SDPO` self-teacher (below).
  - **Abstention / Missing-Context Negative Tasks (`~10–15%`):** `1` iff model probes read-only / abstains cleanly requesting missing info; `0` if it fabricates bash flags, missing files, or fake outputs (`[P24]`/`[B16]` anti-hallucination).

### 3.2 Exact RL Objective (`SDPO` + `Dr. GRPO` Hybrid + `CISPO` + Zero-Var Filter + Gated `ALP` on `verl`/`TRL`)
Harness locked to **`verl` or `TRL` + `andrewgcodes/faircast`** on `RTX PRO 6000` (`96 GB`) with `bwrap`/`nsjail` execution — **NEVER** hand-write a distributed RL engine (ADR-020).
1. **Gated Adaptive Length Penalty (`[P33]`, gated to passing rollouts):**
   ```text
   p_solved(q)   = (1 / G) Σ_{g=1}^G r_exec(y_g, q)
   r_shaped(y, q) = r_exec(y, q) · max(0.2, 1 − β · |y_assistant| · max(p_solved(q), 1 / G))
   ```
   *(Length shaping applies ONLY when `r_exec == 1` (multiplicative gate, `0.2` floor); re-sweep `β ∈ {0, 1e-6, 1e-5, 1e-4}` locally.)*
2. **Unbiased Advantage + `SDPO` Self-Distillation (`[P32]` Dr. GRPO + `SDPO` `arXiv:2601.20802`):**
   ```text
   Â_i = r_shaped(y_i, q) − mean_g( r_shaped(y_g, q) )        # NO /std(r)!  NO 1/|o_i|!
   ```
   `SDPO` conditions the student/EMA self-teacher on the exact `pytest`/`bash` `stderr` traceback for dense per-token credit (zero external teacher, zero leaked gold answers — explicitly distinct from banned `[P39]` privileged-gold OPSD).
3. **Zero-Variance Prompt Filter (`[P29]`, FIXED) + `Dory 2.0` Pre-Filter & Difficulty Blend (`ADR-023`):**
   - Online: skip policy updates **ONLY where `mean_g(r_exec) == 0`**; **NEVER skip `mean == 1` when `β > 0`** (passing prompts still train length discipline); log zero-var fraction.
   - Pre-RL pool curation: run **8-rollout `(0,1)` pre-filter** keeping only prompts with mean reward strictly in `(0, 1)`.
   - Difficulty-aware sampling: score prompts with **`ρ_j = 0.3·q_j + 0.7·u_j`** (`q_j` = quantile of pre-RL mean reward, `u_j ~ Uniform(0,1)`).
4. **Truncated-IS Surrogate (`[P29]` CISPO + `[P32]` Constant Reduction + Strict Tool Masking):**
   ```text
   L_RL = − (1 / (G · MAX_TOKENS)) Σ_{i=1}^G Σ_{t ∈ assistant_only} clip(ρ_{i,t}, 1 − ε_low, 1 + ε_high) · Â_i · log π_q(y_{i,t})
   ```
   *(Locked defaults: `G = 8`, **`μ = 2` mini-batch epochs**, two-sided `CISPO` clip (`1 − ε_low, 1 + ε_high`) if `CISPO` is active, **`>2×` sequence-average importance-ratio drift masking** (`ADR-023`), `KL β = 0.0` `[P29]`/`[P32]`, `AdamW (0.9, 0.95)`, `LR = 1e-6`, `grad_clip = 1.0`. Optional local head-to-head vs `SAPO` `[P30]` ONLY via logged ADR.)*

### 3.3 Mandatory RL Precision Layer (`[P34]` Fair Cast + `[P29]` FP32 LM-Head)
- **FULL `Fair Cast` (`[P34]` Table 1 — half-implementation collapses to `0.00`!):**
  1. Export FP32 master weights `θ_t` → BF16 rollout sampler `q_t` using **Stochastic Rounding (`sr_cast_bf16`)**.
  2. Evaluate training forward/backward **strictly on served weights `q_t`** using Straight-Through Estimator (`STE`) back into `θ_t`.
- **FP32 Logits (`[P29]` §3.2):** Compute `lm_head` logits in **FP32** during both generation and policy update.
- **Hard Telemetry Gates (Verified in `M19` 10-Step Smoke Test):**
  - `hidden |log(π_θ / π_q)| ≈ 0.01` (catching silent bf16 drift).
  - `% weights changed per step ∈ [2%, 15%]` (catching RTN’s silent `0.4%` freeze `[P34]`).

### 3.4 Collapse Watchdogs, Consolidation & Hard Bans
- **Hard Abort Watchdogs (`[P28]`, `[P29]`, `[P37]`, `ADR-023`):** Abort/intervene if truncation exceeds **`10%`** (`[P29]` App. A.15) or n-gram repetition spikes (`[P28]`). **Mask sequences with `>2×` average probability-ratio drift** (`Dory 2.0`, `ADR-023`). Always log token lengths split by **correct vs. incorrect** AND difficulty bin. Select final checkpoint strictly on held-out **`Pass@1` + `C_verb`** (never KL/loss alone `[P27]`/`[P28]`).
- **Consolidation (v2.1 CUT):** Same-Origin `MOPD` **CUT** from v2.1 core (ADR-020, backlog). Retain only **`[P28]` Unhealthy-Response Masking** + **Preflight `Γ` / Decile Audit** + optional **Checkpoint Souping** verified on dev `Pass@1 + C_verb`.
- **HARD BANS (`ADR-009`):** **NEVER** run external-teacher OPD (`[P37]`) or privileged-trace OPSD (`[P39]`).

---

## 4. 4 GB `sm_75` Quantization, Constrained Grammar & `llama.cpp`-First Serving (`M21` — `[B14]`, `[B15]`, `[P35]`, `[P36]`)

1. **Live `GTX 1650 Ti (sm_75)` Serving — `llama.cpp`-First (Hard Cap: `V_peak ≤ 3.5 GiB` @ `≥ 8K–16K` ctx; ADR-021):**
   - **`llama.cpp` ONLY (`[B15]`):** Convert fresh from BF16 (NEVER re-quantize!) to **`Q4_K_M` GGUF** (official footprint **`1.56 GB` (`1.45 GiB`)** → `~2.20 GiB @ 16K` / `~2.55 GiB @ 32K` / `~2.90 GiB @ 48K` with `q8_0` KV) using a coding/CLI `--imatrix` calibration set + **`-ctk q8_0 -ctv q8_0`** KV quant + **GBNF grammar constraints** guaranteeing `100%` valid 5-Tool JSON/diff calls + **mandatory `--min-p 0.0`** (prevents OpenBMB-documented repetition loops)! Use default `-ngl` layer offload (**forbid experimental tensor-split mode**, which disables quantized KV `[B15]`). Benchmark official **`MiniCPM5-2B-DSpark`** draft model.
   - `EXL3` **CUT** from v2.1 core (ADR-021; backlog only).
2. **Low-Bit Quantization Boundaries (`[P35]`):**
   - Default = **W4 (`Q4_K_M`)**, acceptance gate **`≥ 95%` BF16 Coding/CLI Pass@1 retention**.
   - `W3 QAT` **CUT** from v2.1 core (ADR-021; backlog only — `[P35]` `GPTQ→KD→GRPO` order retained as backlog evidence).
   - **HARD BAN (`[P35]` Table 3):** **NEVER quantize a Coding specialist to `W2`** (`LiveCodeBench = 0.00` across `0.6B`, `1.5B`, and `4B`!) — `W2` coding hard-ban retained.
3. **Speculative Decoding Gate (`[P36]`):** Disabled by default (`verification = 42–95%`, draft cost inverts at small targets). Benchmark official **`MiniCPM5-2B-DSpark`**; enable (`DSpark`/`EAGLE-3`/`n-gram`) ONLY if local GTX 1650 Ti batch-1 benchmark proves **`≥ 1.20×` wall-clock speedup** inside `≤ 3.5 GiB` VRAM!

---

## 5. Stage 2 Pinned Open 4-Axis Evaluation Suite (`[B16]`)

Use pinned `eval/pins.yaml` + single frozen `eval/chat_template.jinja` (explicitly disclosing AA v5.0.2’s `60%` private benchmark gaps—NEVER equating our composite `C` to AA Index points!):
- **Capability Benchmarks:** `humaneval_instruct` / `humaneval_plus`, `mbpp_instruct` / `mbpp_plus`, `cruxeval_output`, `ifeval`, pinned **open sandboxed Bash/Git/Linux CLI multi-turn test suite**, and **Abstention / Anti-Hallucination Suite** (`1 − HallucinationRate`).
- **Mandatory 4-Axis Release Scorecard:** `{Pass@1, Abstention_Acc, C_verb, C_perGB, V_peak (≤ 3.5 GiB), Empirical KV B/tok @ L∈{512,2048,8192}, Mean/Median Output Tokens (correct vs incorrect), TokPerCorrect, Trunc%, Rep%, Batch-1 TTFT & decode tok/s on GTX 1650 Ti}` + full human audit notes on 50 random test outputs.