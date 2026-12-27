# 02 — Change Control Policy & Architecture Decision Records (ADRs)

**Status:** ACTIVE — GOVERNING LAW OF THIS REPOSITORY (`v2.1 (Final Pre-Build Freeze, Dec 17 2026)`)  
**ADR Index:** `ADR-001`–`ADR-010`, `ADR-012a`, & `ADR-014`–`ADR-023` (**LOCKED**) · `ADR-011`–`ADR-013` (**PRE-REGISTERED EXECUTION GATES**)

---

## 1. The Concrete-Evidence Change Law (ZERO EXCEPTIONS)

Every architectural equation, hyperparameter, dataset, teacher selection, quantization test, and evaluation rule in `<PROJECT_NAME>` traces directly to our **60 audited primary studies** (`research/100_COMPLETE_TECHNICAL_COMPENDIUM.md` + `research/updates/2026-12-hotfix/DELTA_COMPENDIUM_2026-12-hotfix.md`).

**No contributor—human or AI coding agent (Antigravity, OpenCode, or any LLM)—may alter, simplify, add, or drop ANY locked decision based on intuition, convenience, "best practice," or unverified memory.**

### Valid Concrete Evidence (At Least ONE Required)
1. **Primary-Source Literature Evidence:** A newly verified primary paper, official lab technical report, or official repo `config.json`/code inspection (full methodology + ablations read—never abstract-only, never secondary blog/tweet) demonstrating superiority or exposing a concrete flaw at our scale (`≤4B`) or hardware (`sm_75`).
2. **Controlled Empirical Evidence (Preferred):** A reproducible local micro-benchmark (`GTX 1650 Ti`) or controlled Modal pilot/ablation under matched FLOPs/tokens/seeds proving a measurable gain (or catching a bug/instability/hardware bottleneck) on our 4-axis scorecard.
3. **Hard Systems or Legal Blocker:** Verified hardware/compiler failure, OOM exceeding `3,793 MiB` free VRAM, or verified verbatim license/ToS conflict.

### Mandatory 4-Step Change Workflow
1. **STOP** before editing code or config.
2. Append a new `ADR-0XX` entry citing exact dossier IDs (`[P##]`/`[B##]`/`[U##]`) and/or logged run IDs, commit SHAs, and 4-axis metrics.
3. Update affected spec files (`docs/04_*`–`08_*`) in the **same commit** so docs and code never diverge.
4. Mark any replaced decision `SUPERSEDED BY ADR-0XX`—never erase history.

---

## 2. Monthly Research Evolution & The Freeze-Active-Stage Law

Monthly literature sweeps (`research/prompts/01_MONTHLY_DELTA_RESEARCH.md` → `02_MONTHLY_DELTA_COMPENDIUM.md` → `03_ARCHITECTURE_EVOLUTION_REVIEW.md`) MUST write non-destructive standalone reviews into **`docs/evolutions/EVOLUTION_YYYY-MM.md`** without mutating foundational `docs/01–08` until explicitly approved by ADR.

**Freeze-Active-Stage Law (Protects Iso-FLOP Scientific Integrity):**
- **Monthly research sweeps are frozen until `v1.0-stage1` ships** (`Amended by ADR-016`): no new monthly sweeps mutate `docs/01–08` before Stage 1 completion.
- Once Stage 1 `Arm 0` has trained (`M07`), core Stage 1 baselines (`Arm 0–4` tokenizer, data split, FLOP budget, core evals) are **FROZEN**. New monthly discoveries MUST be routed to **Bonus Arm 5+** or **Stage 2 / v2**—unless concrete proof exposes a fatal mathematical/implementation invalidation.
- Once Stage 2 RL (`M20`) launches, Stage 2 base model, chat/tool template, and verifier harness are **FROZEN**.

---

## 3. Locked Initial Architecture Decision Records

### ADR-001 — Two-Stage Build Strategy & Strict Scope Separation
- **Status:** LOCKED
- **Decision:** Execute Stage 1 (from-scratch `111.70M`/`62.14M` 5-arm iso-FLOP study on free Modal credits) BEFORE Stage 2 (`0.6B–4B` Coding & Terminal specialist on saved `$20–$30` + free Modal credits).
- **Concrete Evidence:** Pretraining a frontier `3B` general model requires `5T–28T` tokens (`[B04]` `11.2T`, `[B08]` `5.27T`, `[P03]` `28T`), mathematically impossible on `$30`. Stage 1 builds first-principles mastery and fills real `≤150M` + `sm_75` research gaps (`[P02]`, `[P07]`, `[P09]`, `[P21]`, `[P38]`); Stage 2 delivers real-world edge utility on `4 GB` VRAM.
- **Change Trigger:** Only if external compute grants (`≥$5,000+` H100/TPU quota) are obtained.

### ADR-002 — Stage 1 Fundamental Backbone (`16L, d=768, 12Q/3KV, d_ff=2048, V=16,384` Tied) + Near-Free Pilot Gates (Amended by ADR-016, ADR-017)
- **Status:** LOCKED (Amended by ADR-016, ADR-017)
- **Decision:** Lock Stage 1 Dense Baseline (`Arm 0`) to `16` executed layers, `d_model=768`, `d_ff=2048` (`8/3·d` SwiGLU `[R06]`, bias-free), Pre-Norm `RMSNorm` (`ε=1e-6`, `[R02]`), per-head-dim `RMS QK-Norm` (`[B06]`, `[P12]`, `[P13]`), `12 Q / 3 KV` (`4:1` GQA, `d_head=64`), `25%` Partial RoPE (`16/64` rotated dims `[P13]`, `[B02]`, **`RoPE θ = 100,000` from step `0`** per ADR-017), Weight-Tied custom Byte-Level BPE `V=16,384` with explicit **1–3 digit splitting & Python multi-space indent regex** (`111.70M` total, `99.12M` non-emb, `12,288 B/tok` BF16 KV), trained in **`BF16` + `torch.compile` + `FP32` CE logits**. **CUT from core:** `P8a`/`P8b` (`ResFormer`/`Headwise G1`) moved to post-v1.0 backlog per ADR-016 — **NEVER** in Stage 1 core forward spec.
- **Concrete Evidence:** `L=16` cleanly factorizes into `Loop-2+4×3+2` (`16` exact executed layers). `V=16,384` matches `[P15]`’s compute/overtrain optimum (`9.8K–14.5K` @ `100–150M`; avoids `98.5M` emb waste of `128K` `[B04]`). `25%` Partial RoPE avoids `[P13]`’s NoPE collapse and `10%` drift at `8192`. `[U03]`/`[U06]` findings retained as post-v1.0 backlog only (see ADR-016 cuts).
- **Change Trigger:** Only if Gate 0/M04 finds an SDPA/`FlexAttention` kernel issue with `n_kv=3` (ADR to `12Q/4KV`). (`P8` promotion path REMOVED to backlog per ADR-016.)

### ADR-003 — Stage 1 Data (`2.5001B` Fresh `FineWeb-Edu`, Hard-Banning `ClimbMix`), Legal Annealing, `RoPE θ=100K` Step-0 Lock & Tail-EMA (Amended by ADR-016, ADR-017)
- **Status:** LOCKED (Amended by ADR-016, ADR-017)
- **Decision:** Train every Stage 1 arm on identical `2.5001B` **1-epoch fresh** tokens (`R_D=0`, `22.4×` Chinchilla; `9,537` steps @ `B_tok = 262,144`) from `FineWeb-Edu sample-10BT` (`[B05]`, ODC-By v1.0), packed `seq_len=2048` with **strict intra-document causal masking & RoPE `pos_id` reset** (`[B04]`, `[P09]`), shards written by an **8-core Modal CPU job (`~$0.05`)** directly to Modal Volume (zero home-broadband upload; ADR-016). **`RoPE θ = 100,000` FROM STEP `0`** (zero frequency discontinuity; ADR-017). Use **WSD (`warmup → stable → (1-sqrt)` decay over final `15%`, `[P17]`)** with:
  1. Steps `0..7,629` (`80.0%` = `2,000.0M` tok): `T = 2048` (`B = 128`), `100%` `FineWeb-Edu`;
  2. Steps `7,629..8,106` (**final `5.0%` of STABLE plateau @ `1.0× η_max`** = `125.0M` tok): **`T = 8192` (`B = 32`)** genuine full-LR context extension (reusable pre-cooldown checkpoint at step `8,106`);
  3. Steps `8,106..9,537` (`15.0%` WSD `(1-sqrt)` cooldown = `375.1M` tok): **`50%` `T=2048` + `50%` `T=8192`**, mixture `55%` `FineWeb-Edu` + `45%` direct-text permissive math/code/synth (`FineMath-4+`, `Cosmopedia-v2`, **`common-pile/stackv2_edu_filtered` or `OpenCoder-LLM/opc-fineweb-code-corpus`** — **NO `HuggingFaceTB/stack-edu`**; exact licenses verified before `M02`),
  4. Zero-FLOP CPU-offloaded **Tail-EMA** across the final `15%` cooldown (`[B06]`, `[P14]`), evaluating ALL arms strictly at cooldown-finished step `9,537` (`[P17]`, `[P21]`).
  **Hard-ban `nvidia/Nemotron-ClimbMix` (`[U04]`) as a corpus.**
- **Concrete Evidence:** `[U04]` verified `Nemotron-ClimbMix` is **`CC BY-NC 4.0` + *"research and development only"*** (incompatible with Apache-2.0; community re-hosts cannot launder its license). `R_D=0` eliminates `[P16]` additive repetition overfitting. `[P14]` T33 proves `FineWeb-Edu` ties `DCLM` on CORE at `412M`.
- **Change Trigger:** Only if a new `ODC-By`/Apache-2.0 corpus demonstrates verified `≤4B` superiority + clean dedup/decontamination.

### ADR-004 — Honest Optimizer Protocol (Tuned AdamW vs. Shape-Batched Split-`Muon + Polar5 + CWD`) & Rejection of `torchao FP8` / Chunked `LCE` (Amended by ADR-016, ADR-017)
- **Status:** LOCKED (Exact Muon winner finalized via `ADR-010`; Amended by ADR-016, ADR-017)
- **Decision:**
  1. Coordinate-tune AdamW (`P1–P4`: `{6e-4, 1.5e-3, 3e-3, 6e-3}`) and Split Muon (`P5a–d` **symmetric 4-point** `{1.5e-3, 3e-3, 6e-3, 1.2e-2}` + `P6` `NorMuon + NS5 + CWD` at winning `η_muon`) on `150M`-tok cooldown-finished pilots (`[P21]` protocol—no strawman baselines!; 11 lean pilots total per ADR-016).
  2. Split fused QKV and SwiGLU gate/up matrices **before** Muon orthogonalization (`[P22]` §3.1); batch same-shaped hidden matrices into shape-batched `torch.bmm` groups inside `@torch.compile` (`[B07]`): Group 1 **`[N_1, 768, 768]`** (`W_Q, W_O`), Group 2 **`[N_2, 192, 768]`** (`W_K, W_V`), Group 3 **`[3L, 768, 2048]`** (`W_gate^T, W_up^T, W_down` merged), Group 4 **`[2, 768, 512]`** (`W_K_eng, W_V_eng` in Arms 3–4), plus mandatory unit test asserting `100%` of Muon params belong to a `bmm` group (ADR-017). Apply Muon ONLY to 2D hidden matrices; keep `wte` (`WD=0` `[B04]`), norms (`WD=0.1` `[P18]`), Conv1D (`WD=0`), and `Engram` tables (`5×LR, WD=0` `[P02]`) on AdamW.
  3. Lock ONE RMS-matching convention (`0.2·sqrt(max(m,n))` `[P18]`/`[P22]`) + `Polar Express` Table A 5-step applied coeffs w/ FP32 Frobenius norm (`[P19]`) + `Cautious WD` (`[R40]`).
  4. **REJECT blind adoption of `torchao` Float8 training and chunked `nn.LinearCrossEntropyLoss` (`[U05]`).** Only optional eager `LigerFusedLinearCrossEntropyLoss` may be benchmarked at `M06`.
- **Concrete Evidence:** `[P21]` (4,281 runs) proved untuned AdamW creates fake `2×` Muon claims (real `≤1.4×` @ `130M`). `[U05]` verified `torchao` is in maintenance mode with zero `d=768` speedups (cast-overhead risk on `768×192`), and PyTorch chunked `LCE` explicitly falls back to eager and breaks `torch.compile`/Inductor!
- **Change Trigger:** Finalized by lean Pilots `P1–P4` + `P5a–d` + `P6` (`ADR-010`) and `M06` `RTX PRO 6000` vs `H100` MFU benchmark (ADR-016).

### ADR-005 — Iso-FLOP Shared-Memory Looped Core (`Loop-2+4×3+2`, `FlexAttention` `LPT ω=128`, Non-Detached `C⁽¹⁾`, Zero Non-Residual Adapters) (Amended by ADR-017)
- **Status:** LOCKED (Transition variant finalized via `ADR-011`; Amended by ADR-017)
- **Decision:** Build Arm 2 & Arm 4 with **2 unique prelude + 4 shared middle × `R=3` loops + 2 unique coda** (`16` executed layers; `62.14M` stored GPU params = `−44.4%`; Arm 2 `2.218 EFLOPs` = `1.0108×` Dense per ADR-017). Enforce:
  1. `LPT` Shared Memory (`[P09]` Eq. 3): loop `1` writes full causal KV `C⁽¹⁾`; loops `2..3` attend inclusively to `C⁽¹⁾_≤i ∪ C⁽ᵗ⁾` window **`max(0, i − 127) ≤ j ≤ i`** (`ω = 128`, `128` exact tokens aligned 1:1 with `FlexAttention` `BLOCK_SIZE = 128`) via **compiled block-sparse `FlexAttention` `kernel_options={"BACKEND": "FLASH"}`** (FA4) on `RTX PRO 6000` (`H100` fallback) (deterministic CUDA backward in PyTorch `2.13+`; **FORBIDDEN** to run naive `2T` dense SDPA!). **NEVER `.detach()` `C⁽¹⁾`** (`[P09]` Table 6). True analytic KV slope = **`6,144 B/tok`** (exact `50.0%` of Dense `12,288 B/tok`); total average KV @ `L = 4096` = `24.75 MiB` = **`6,336 B/tok` (`−48.4%` vs. Dense `48.0 MiB`)**.
  2. **Strictly residual loop transitions** — **FORBIDDEN** to add non-residual loop-entry adapters (`W_s s_t + W_e e`, preventing `[P38]` INT4 Feedback Exposure collapse `10.5%` agreement!).
  3. Resolve transition scaling empirically in lean 2-way Pilot **`P7a–b`** only: `P7a` `Loop-μP` (`c_branch = 1/3`, init `W_O`/`W_down` with `L_unique = 8` — NO double-damping with `1/sqrt(2*16)`) vs. `P7b` `N_rec` (`RMSNorm`, `c_branch = 1.0`). (`P7c`/`P7d` `Loopback` CUT to backlog per ADR-016; `HelixLoop` `arXiv:2612.24497` strictly optional bonus ONLY if `P7a`/`P7b` lag Dense by `>0.015` BPB.)
  4. **Do NOT replace `LPT` with `ARLoop` (`[U02]`)** (pays full `R×` KV, sw without VE ties PreNorm, unshared VE eats `75.5M` params, cannot extrapolate `R`).
- **Concrete Evidence:** `[B01]` (middle loops beat late `27/28`), `[P07]`, `[P09]`, `[P38]`, `[U02]`; FA4/`ω=128` alignment per ADR-017/[03].
- **Change Trigger:** Pilot `P7a–b` locks exact transition via `ADR-011` (fallback `R=2` `2+6×2+2` if `R=3` diverges under Muon).

### ADR-006 — Layer-2 Contiguous `Engram` (`134.26M` Params: Cloud-GPU HBM Train / 4 GB Laptop Pinned UVA Zero-Copy Infer) (Amended by ADR-018)
- **Status:** LOCKED (Inference Overlap Verified at Gate 0 `M00`; Amended by ADR-018)
- **Decision:** For Arm 3 & Arm 4, inject `Engram` (`[P02]`) at **Layer 2** (after Prelude Layers `0..1`): **whitespace-preserving canonicalization** (`NFKC` + collapse non-leading whitespace only; preserve leading Python indents; log case-collision rate), `n ∈ {2,3}`, `K=8` prime hashes packed into **ONE contiguous `nn.Embedding(4_195_708, 32)`** (`134,262,656` params = `134.26M`, `~9,537` hits/slot @ `2.5B` tok), RMSNorm scalar gate `α_t`, and zero-init **document-safe** depthwise causal `Conv1D (w=4, δ=3, left_pad=9)` (4-shifted-slice masked form compiles cleanly under `torch.compile`).
  - **Training (`96 GB` `RTX PRO 6000`; `80 GB` `H100` fallback):** Keep `E_flat` directly in **GPU HBM** (`~2.15 GB` incl. AdamW states) trained with **`AdamW 5× backbone LR, WD=0.0`** (`[P02]` Table 5).
  - **Inference (4 GB GTX 1650 Ti):** Offload `E_flat` to **pinned Host RAM** (`256.09 MiB` FP16 / `128.04 MiB` INT8, `0` VRAM) and gather via **CUDA Pinned UVA Zero-Copy Triton/CUDA gather kernel (`<10 µs`)** on CUDA Stream 1 during Prelude Layers `0..1` over verified **PCIe Gen3 ×16** (replaces slow Python `cudaMemcpyAsync` `250–600 µs`, which fails to hide behind `165 µs` FP16 / `46 µs` INT4 Prelude; ADR-018). Add **`GateRQ` (`arXiv:2610.35985`)** 1-bit GPU sign-plane (`~16.8 MiB` VRAM) + selective Host-RAM bit-plane eval in `M10`/`M12`, plus `$0` **`α_t = 0` Engram-Unplug Ablation** on trained `Arm 3` & `Arm 4` (ADR-018).
- **Concrete Evidence:** Both `[P02]` and `[P22]` Table 7 independently confirm Layer 2 optimal; `[P22]` Table 8 proves capacity must be **added**, never traded from backbone compute; `262K` rows/table avoids `[P02]`’s 40B undertraining regression.
- **Change Trigger:** If Gate 0 WSL2 PCIe probe shows high `1 KB` async launch latency, test native Windows inference or `K=4` (`512 B/tok`) via ADR.

### ADR-007 — Explicit Stage 1 Exclusions (`mHC`, `MoR`, `FLA`/GDN, `SVFormer`, Elementwise `G1`, `modded-nanogpt` Hacks)
- **Status:** LOCKED
- **Decision:** Exclude `mHC` (`[P01]`), `MoR` (`[P06]`), `FLA`/GDN (`[B03]`/`[P12]`), `SVFormer` (`[U03]`), Elementwise `G1` (`[U06]`), and `modded-nanogpt` hacks (`[B06]`) from Stage 1 core Arms `0–4`.
- **Concrete Evidence:** `[P01]` zero `<3B` dense evidence + `~640` ops/tok unfused; `[P06]` lost at `135M` (`+0.106` NLL, `−4.04%` acc); `[B03]` unverified `sm_75` + loses to FA2 below `T=4096`; `[U03]` `SVFormer` loses to GQA2 at `seq=2048`; `[U06]` Elementwise `G1` costs `+8.45%` params & `~9.5%` FLOPs; `[B06]` hacks distort scientific comparability.
- **Change Trigger:** `4:1` GDN+NoPE (`[B08]`) allowed ONLY as post-v1.0 Bonus Arm 5 after `FLA` passes `sm_75` smoke tests.

### ADR-008 — 4-Axis Pinned Evaluation, `[P38]` Looped Quantization Audit & Anti-Benchmaxxing Standard (Amended by ADR-018)
- **Status:** LOCKED (Amended by ADR-018: low-variance primary metrics prioritized — `BPB`, `LAMBADA`, `HellaSwag`, `2K–8K` Recall, PopQA log-prob, manipulation + `$0` `α_t = 0` unplug; noisy small-`N` MC to Appendix)
- **Decision:** Freeze `eval/pins.yaml` (`lm-eval` SHA, task YAMLs, fixed seed `0,1234,1234,1234`) before scoring. Report all 4 axes (`BPB` + `LAMBADA PPL` + pinned open proxies + `2K–8K` Needle Recall + Factual-vs-Manipulation Split; exact GPU vs Host-RAM params; live GTX 1650 Ti `V_peak`, empirical `KV B/tok`, PCIe overlap; batch-1 `tok/s`, verbosity, `C_verb`, `C_perGB`). Mandate `[P38]` `Trajectory-GPTQ` vs. 1-step GPTQ INT4 + Settling Audit on all looped arms. Never equate open scores to private AA v5.0.2 points (`60%` private `[B16]`).
- **Concrete Evidence:** `[B16]`, `[P13]`, `[P14]`, `[P38]`.
- **Change Trigger:** Only add/pin open tasks via `eval/pins.yaml` + ADR; never drop memory/verbosity axes.

### ADR-009 — Stage 2 Specialist RL Stack (`SDPO + Dr. GRPO + Fair Cast + FP32 Head + Gated ALP`) & Hard Bans (Amended by ADR-019, ADR-020, ADR-021)
- **Status:** LOCKED (Amended by ADR-019, ADR-020, ADR-021)
- **Decision:**
  - **Training Start Checkpoint (Amended by ADR-020):** **`openbmb/MiniCPM5-2B-SFT`** (or **`MiniCPM5-2B-Midtrain`**, Apache-2.0 verified on `github.com/OpenBMB/MiniCPM`) is the Stage 2 start; unmodified **`openbmb/MiniCPM5-2B`** is **NEVER** the RL start — it is our **north-star benchmark baseline**. (`Olmicro-2.7B-base`/`Aion-1.0-Instruct-2.3B` remain documented alternates only if `M16` re-opens via new ADR.) **Hard-excluded:** `LFM3` (`[P24]`), `K2-Horizon` (`[B10]`), `Nanbeige4.3` (`[P03]`), `Gemma4-E2B` (`[P23]`). `MiniCPM5-15B-A2.5B` MoE probe **CUT** from v2.1 core (ADR-021).
  - **Training (Amended by ADR-020):** Brief SFT (`K=75–150` `[P27]`; if white-box pre-RL logit KD ever used on same-tokenizer teacher, mandate **Forward-KL / Generalized JSD**, never Reverse-KL `[P25]` §5.3) → **Multi-Turn Tool-Integrated RL (`TIR`)** via **`verl` or `TRL` + `andrewgcodes/faircast`** on `RTX PRO 6000` (`96 GB`) — **NEVER** hand-written distributed RL engine — using **`SDPO` (`arXiv:2601.20802`) + `Dr. GRPO` hybrid** (`[P32]`; student/EMA self-teacher conditioned on exact `pytest`/`bash` `stderr` tracebacks, zero external teacher, zero leaked gold answers, explicitly distinct from banned `[P39]` privileged-gold OPSD) + **FULL `Fair Cast`** (SR export + train-on-served STE `[P34]`) + `FP32` LM-head (`[P29]`) + Abstention calibration w/ `[P28]` masking & checkpoint souping. **Zero-Var Filter fixed:** skip **ONLY `mean_g(r_exec) == 0`** (NEVER skip `== 1` when `β > 0`). **Gated `ALP` (`[P33]`):** `r_shaped(y, q) = r_exec(y, q) · max(0.2, 1 − β · |y_assistant| · max(p_solved(q), 1 / G))` (length shaping gated strictly to passing rollouts). Specify **`μ = 2`** mini-batch epochs + **two-sided `CISPO` clip (`1 − ε_low, 1 + ε_high`)** if `CISPO` (`[P29]`) is active. Same-Origin `MOPD` **CUT** from v2.1 core (ADR-020).
  - **Serving & Hard Bans (Amended by ADR-021):** `llama.cpp`-first 4 GB serving (`Q4_K_M` + `q8_0` KV + GBNF + mandatory `--min-p 0.0`; official `Q4_K_M` = **`1.56 GB` (`1.45 GiB`)**) + benchmark official **`MiniCPM5-2B-DSpark`** draft model. **CUT from v2.1 core:** `EXL3`, `W3 QAT` (retain `W2` coding hard-ban). **Hard-ban:** external-teacher OPD (`[P37]`), privileged OPSD (`[P39]`), `W2` coding quant (`[P35]`), and unbenchmarked speculative decoding (`[P36]` `<1.20×` gate).
- **Concrete Evidence:** `[P25]`, `[P27]`–`[P39]`, `[B08]`–`[B15]`.
- **Change Trigger:** Controlled `≤4B` evidence via ADR.

### ADR-014 — Legally Clean MIT Native Hybrid Distillation Policy (`DeepSeek-V4.1-Flash-1214` + Teacher Quantization Law) (Amended by ADR-019, ADR-022)
- **Status:** LOCKED (Amended by ADR-019)
- **Decision:**
  - **Primary Teacher (`85%` of Stage 2 data; `15%` 2nd teacher deferred to `M18` per ADR-022; Stage 1 `Arm 4b` CUT per ADR-016):** **`DeepSeek-V4.1-Flash-1214`** (`MIT License`, live Dec 17 AA v5.0.2 **`41`** / Coding Agent **`49`**, `Terminal-Bench 4.1: 61.1`, `DeepSWE: 77.2`), run via MIT-weight open providers **outside peak windows (`01:00–04:00` & `06:00–10:00 UTC`)** to retain `$0.15/$0.60` off-peak pricing. Official MIT release is **hybrid `FP8` dense + `FP4` routed experts** — permit native hybrid MIT endpoints (ADR-019); still **HARD BAN post-hoc PTQ `INT4`/`Q4_K_M`** teachers. Pin **`temp = 1.0, top_p = 1.0`**, **`reasoning_effort = "low"`** default (`"high"` failover only), sequential repo batching for `$0.003/1M` prefix caching, explicit tool-call array schema alignment (single-vs-parallel).
  - **Optional Hard-Failover (`~5–10%` ONLY on tasks `DeepSeek-1214` fails):** Watchlist **`MiniMax-M4` (`AA 47`, pending open weights/license)** or **`Kimi K3.1 Pro` (`AA 47`, `TB 4.1: 68.2%`, native QAT `MXFP4`, verify custom license compatibility first)**.
  - **Teacher Quantization Rank Law (Amended by ADR-019):** Permit **native precision only** (`FP8` dense + `FP4` experts on `DeepSeek-1214`; `["fp8", "bf16"]` elsewhere matching native weight precision); **HARD BAN post-hoc PTQ `INT4`/`≤3-bit`** teachers (tail KLD collapse).
  - **Hard Bans:** Ban mixing weak open models (`MiMo-V2.6-Flash` AA `27`, `Qwen4-35B-A3B` AA `25`) into primary generation (quality dilution); ban closed APIs (`Meta Muse Ember 1.1`, `Google Gemini API`, `GPT-5.x`, `Claude 4.x`) from generating or rewriting training data. Stage 4 `Qwen4-35B-A3B` LLM judge **CUT** from v2.1 core (ADR-019; 5-Stage Deterministic + Human Funnel).
- **Concrete Evidence:** Live Dec 17, 2026 AA v5.0.2 & DeepSeek-1214 model card, Meta/Google API ToS checks, `[P08]`, `[P28]`, `[P35]`, `[P39]`.
- **Change Trigger:** Only if a new pure-OSI (MIT/Apache-2.0) teacher beats `DeepSeek-1214` (`AA > 41`, Coding Agent `> 49`) at comparable price.

### ADR-015 — Dynamic 3-Layer Tool/Skill/MCP Kit, 5-Stage Verification Funnel & Trap Defenses (Amended by ADR-019)
- **Status:** LOCKED (Amended by ADR-019)
- **Decision:** Lock Stage 2 agentic architecture and data pipeline to:
  1. **5 Universal Atomic Tools (`~250` tok):** `bash`, `read_file`, `edit_file`, `search_code`, `load_skill` (MCP servers wrapped as on-demand CLIs behind `bash`—**FORBIDDEN** to load >10 static MCP schemas into 4 GB KV cache!). `edit_file` returns closest-match ±5-line error feedback (ADR-019).
  2. **Progressive Skill Disclosure + Hand-Crafted Skill Cards (Amended by ADR-019):** `~150`-token Skill Index in prompt; dynamic `load_skill(name)` on demand; ship **5–7 hand-crafted `SKILL.md` cards + 1 simple `with` vs `without` A/B eval** (Layer-3 automated self-pruning loop deferred to v2.1+ backlog per ADR-019).
  3. **5-Stage Deterministic + Human Funnel & Mandatory Invariants (Amended by ADR-019):** Stage 0 anchored on named open corpora (**`SWE-smith` + `R2E-Gym` (`arXiv:2504.07164`) + `SWE-ReBench` + `KodCode` + `~300` custom Linux/Git CLI & Abstention tasks**) → decontaminate + student difficulty pre-filter → zero-network ephemeral **`bwrap`/`nsjail` parallel worker pool** inside the Modal GPU container (NO `docker run` inside Modal; `≤ 5` turns, `≤ 2,500` tok) → **separate read-only hidden-test grading** (zero test tampering!) with **`.git` history scrubbing (strip commits past base commit + block `git log --all`/`git reflog`)** → deterministic hygiene (`≤ 4` turns, `≤ 2,048` tok, `ruff`/`shellcheck`, n-gram loop kill, AST anti-cheat, `60/30/10` clean/recovery/abstention mix) → student tokenizer check + **50-sample human read** + **mandatory unit test asserting `loss_mask == 0` on all tool outputs**. (Stage 4 `Qwen4-35B-A3B` LLM judge CUT per ADR-019.) Trap defenses #1–#7 plus **Trap #8 (Git-History Mining & Weak-Test Reward Hacking)** per ADR-019.
- **Concrete Evidence:** `[P14]`, `[P27]`, `[P28]`, `[P32]`, `[P37]`, `[P39]`, and `3,793 MiB` GTX 1650 Ti KV ceiling.
- **Change Trigger:** Controlled empirical benchmark on `M17` dev suite via ADR.

### ADR-016 — Cloud GPU Re-Baseline (`Modal RTX PRO 6000` `$3.84/hr` All-In, Separate CPU/RAM Accounting, & Lean Stage 1 Cuts)
- **Status:** LOCKED
- **Decision:** Switch primary Modal GPU to **`1× RTX PRO 6000 Blackwell`** (`96 GB` GDDR7, `1,000` BF16 TFLOP/s; `$3.39/hr` GPU + `$0.445/hr` for 4 CPU + 32 GiB RAM = **`$3.84/hr` all-in**; `350 TFLOP/s` effective used for costing). Fallback comparator calibrated at `M06`: `1× H100 SXM5` (`$4.29/hr` GPU + `$0.445/hr` CPU/RAM = **`$4.74/hr` all-in**, `80 GB` HBM3). Kaggle free `20 hrs/wk` `TPU v5e-8` logged strictly as **optional post-v1.0 `10B`-tok bonus** (NEVER a Sprint-1 JAX/XLA detour). **CUT from Stage 1 core:** `P7c`, `P7d` (`Loopback`), `P8a` (`ResFormer`), `P8b` (`Headwise G1`), `Arm 4b` (branched distilled cooldown) — post-v1.0 backlog only. Lean Gate-1 pilots = **`11` total** (`150M` tok @ `T=2048` each, `~$0.38` ea on `RTX PRO 6000` = `~$4.18` total): `P1–P4` AdamW `{6e-4, 1.5e-3, 3e-3, 6e-3}`; `P5a–d` symmetric 4-point Split-Muon + Polar5 + CWD `{1.5e-3, 3e-3, 6e-3, 1.2e-2}`; `P6` `NorMuon + NS5 + CWD` at winning `η_muon`; `P7a–b` `Loop-μP` vs. `N_rec` (see ADR-017). Month 1 free Modal all-in `~$25.19 / $30.00` (`M02/M03/M06 $0.50` + pilots `$4.18` + Arms 0,1,2 `$20.51`); Month 2 `~$14.05 / $30.00` (Arms 3,4). If `M06` picks H100 (`$4.74/hr`), shift `Arm 2` to Month 2 (Month 1 `~$22.34`, Month 2 `~$26.15`, still `$0` cash). Sharding/code data: direct-text `common-pile/stackv2_edu_filtered` or `OpenCoder-LLM/opc-fineweb-code-corpus` replacing `stack-edu`, via 8-core Modal CPU job (`~$0.05`). **Monthly research sweeps frozen until `v1.0-stage1` ships.**
- **Concrete Evidence:** Verified Modal `RTX PRO 6000` all-in pricing (`$3.39 + $0.445 = $3.84/hr`) + `96 GB` headroom vs `80 GB` H100 at lower all-in cost; lean `11`-pilot design preserves `[P21]` honest-tuning protocol at `~$4.18` total.
- **Files Updated:** `docs/01`–`08`, `docs/README.md` (v2.1 freeze).

### ADR-017 — Stage 1 `RoPE θ=100K` Step-0 Lock, Stable-Phase `8K` Extension, & `FlexAttention` `ω=128` FA4 Alignment
- **Status:** LOCKED
- **Decision:** Lock **`RoPE θ = 100,000` FROM STEP `0`** (zero frequency discontinuity; NO mid-training ABF jump). Exact context schedule (`2.5001B` tok = `9,537` steps @ `B_tok = 262,144`): steps `0..7,629` (`T = 2048`, `B = 128`, `100%` `FineWeb-Edu`); steps `7,629..8,106` (final `5.0%` of STABLE plateau @ `1.0× η_max`, `125.0M` tok) **`T = 8192` (`B = 32`)** genuine full-LR extension (reusable pre-cooldown ckpt at step `8,106`); steps `8,106..9,537` (`15.0%` WSD `(1-sqrt)` cooldown, `375.1M` tok) **`50%` `T=2048` + `50%` `T=8192`**, `55%` `FineWeb-Edu` + `45%` permissive math/code/synth. Exact FLOPs (`350 TFLOP/s` effective, `RTX PRO 6000` `$3.84/hr` all-in): Arm 0 `2.194 EFLOPs` (`1.0000×`, `1.74 h`, `~$6.68`); Arm 1 `2.194 EFLOPs` (`1.0000×`, `1.78 h`, `~$6.84`); Arm 2 `2.218 EFLOPs` (`1.0108×`, `1.82 h`, `~$6.99`); Arm 3 `2.206 EFLOPs` (`1.0054×`, `1.80 h`, `~$6.91`); Arm 4 `2.230 EFLOPs` (`1.0162×`, `1.86 h`, `~$7.14`). **`LPT (ω = 128)`:** exact inclusive window **`max(0, i − 127) ≤ j ≤ i`** (`128` exact tokens, 1:1 with `FlexAttention` `BLOCK_SIZE = 128`; eliminates `3.6×` wasted block work), mandate **`kernel_options={"BACKEND": "FLASH"}`** (FA4). True analytic KV slope = **`6,144 B/tok`** (exact `50.0%` of Dense `12,288 B/tok`); total average KV @ `L = 4096` = `24.75 MiB` = **`6,336 B/tok` (`−48.4%` vs. Dense `48.0 MiB`)**. Shape-batched `bmm` Muon groups: `[N_1, 768, 768]` (`W_Q, W_O`), `[N_2, 192, 768]` (`W_K, W_V`), **`[3L, 768, 2048]`** (`W_gate^T, W_up^T, W_down` merged), **`[2, 768, 512]`** (`W_K_eng, W_V_eng`, Arms 3–4) + mandatory `100%` `bmm`-coverage unit test. `Loop-μP` init: `P7a` `c_branch = 1/3`, init `W_O`/`W_down` with `L_unique = 8` (NO double-damping with `1/sqrt(2*16)`); `P7b` `N_rec` (`RMSNorm`, `c_branch = 1.0`).
- **Concrete Evidence:** Step-0 `θ=100K` removes frequency discontinuity; full-LR `8K` leg genuinely trains `4K–8K` recall before cooldown mixing; `ω=128`/`BLOCK_SIZE=128` alignment removes tile waste; analytic slope `(V(L2) − V(L1)) / (L2 − L1) = 6,144 B/tok` verified.
- **Files Updated:** `docs/03` (FA4 traceability), `docs/04`, `docs/05`, `docs/08`.

### ADR-018 — `Engram` Pinned UVA Zero-Copy Kernel, `GateRQ` (`2610.35985`), Whitespace-Safe Canon, & `sm_75` W4A16 Replacement of `Marlin`
- **Status:** LOCKED
- **Decision:** Replace slow Python `cudaMemcpyAsync` Batch-1 inference (`250–600 µs`, fails to hide behind `165 µs` FP16 / `46 µs` INT4 Prelude) with **CUDA Pinned UVA Zero-Copy Triton/CUDA gather kernel (`<10 µs`)** on Stream 1 (`GTX 1650 Ti` `sm_75`). Add **`GateRQ` (`arXiv:2610.35985`)** 1-bit GPU sign-plane (`~16.8 MiB` VRAM) + selective Host-RAM bit-plane eval in `M10`/`M12`, plus `$0` **`α_t = 0` Engram-Unplug Ablation** on trained `Arm 3` & `Arm 4`. Canonicalization is **whitespace-preserving** (`NFKC` + collapse non-leading whitespace only; preserve leading Python indents; log case-collision rate). **REMOVE `Marlin`** (`sm_80+` only — invalid on `sm_75`): use pure-PyTorch fake-quant INT4 `Trajectory-GPTQ` (`g128`) + 50-line Triton W4A16 GEMV / GGUF on `sm_75`. Prioritize low-variance continuous metrics (`BPB`, `LAMBADA`, `HellaSwag`, `2K–8K` Recall, PopQA log-prob, manipulation) over noisy small-`N` MC (demoted to Appendix).
- **Concrete Evidence:** `cudaMemcpyAsync` latency (`250–600 µs`) exceeds Prelude hide window (`165 µs`/`46 µs`); Pinned UVA zero-copy (`<10 µs`) restores overlap. `Marlin` requires `sm_80+` (verified), inapplicable to `sm_75` `GTX 1650 Ti`.
- **Files Updated:** `docs/03`, `docs/04`, `docs/05`, `docs/08`.

### ADR-019 — Stage 2 Grounded Open Corpora (`SWE-smith`/`R2E-Gym`), `bwrap`/`nsjail`, Git Scrubbing, & `DeepSeek-1214` Hybrid Precision Config
- **Status:** LOCKED
- **Decision:** Lock Stage 2 task corpora to named open sets: **`SWE-smith` + `R2E-Gym` (`arXiv:2504.07164`) + `SWE-ReBench` + `KodCode`** + `~300` custom Linux/Git CLI & Abstention tasks. Execute grading via **`bwrap`/`nsjail` parallel worker pool** inside the Modal GPU container (NO `docker run` inside Modal, NO `3×` Modal Sandboxes); **scrub `.git` history past base commit + block `git log --all`/`git reflog`** (Trap #8: Git-History Mining & Weak-Test Reward Hacking). `DeepSeek-V4.1-Flash-1214`: permit native **hybrid `FP8` dense + `FP4` experts** MIT endpoints; still ban post-hoc PTQ `INT4`/`Q4_K_M`; pin **`temp = 1.0, top_p = 1.0`**, **`reasoning_effort = "low"`** default (`"high"` failover only), sequential repo batching for `$0.003/1M` prefix caching, explicit tool-call array schema alignment (single-vs-parallel), closest-match ±5-line error feedback in `edit_file`. **CUT from v2.1 core:** Stage 4 `Qwen4-35B-A3B` LLM judge (clean **5-Stage Deterministic + Human Funnel**) and Layer-3 automated skill-pruning loop (ship 5–7 hand-crafted `SKILL.md` cards + 1 simple `with` vs `without` A/B eval).
- **Concrete Evidence:** Named open corpora replace unnamed Docker tasks; `bwrap`/`nsjail` runs inside Modal GPU container without nested Docker; `.git` scrub closes `git log` reward-hacking channel; native `FP8+FP4` matches official MIT release precision.
- **Files Updated:** `docs/03`, `docs/06`, `docs/07`, `docs/08`.

### ADR-020 — Stage 2 Starting Checkpoint (`MiniCPM5-2B-SFT`), Fixed Gated-`ALP` + Zero-Var, & `SDPO` (`2601.20802`) Hybrid RL on `verl`/`TRL`
- **Status:** LOCKED
- **Decision:** Start Stage 2 RL from **`openbmb/MiniCPM5-2B-SFT`** (or **`MiniCPM5-2B-Midtrain`**, Apache-2.0 verified on `github.com/OpenBMB/MiniCPM`); already-RL-tuned **`openbmb/MiniCPM5-2B`** becomes the **north-star benchmark baseline** (NEVER the training start). **Zero-Var Filter:** skip **ONLY `mean_g(r_exec) == 0`** (NEVER skip `== 1` when `β > 0`). **Gated `ALP`:** `r_shaped(y, q) = r_exec(y, q) · max(0.2, 1 − β · |y_assistant| · max(p_solved(q), 1 / G))` (gates length shaping strictly to passing rollouts, `0.2` floor). **`SDPO` (`arXiv:2601.20802`) + `Dr. GRPO` hybrid:** condition student/EMA self-teacher on exact `pytest`/`bash` `stderr` tracebacks for dense per-token credit (zero external teacher, zero leaked gold answers; distinct from banned `[P39]` privileged-gold OPSD). Harness: **`verl` or `TRL` + `andrewgcodes/faircast`** on `RTX PRO 6000` (`96 GB`) — NEVER hand-write a distributed RL engine. Specify **`μ = 2`** mini-batch epochs + **two-sided `CISPO` clip (`1 − ε_low, 1 + ε_high`)** if `CISPO` is active. **CUT:** Same-Origin `MOPD` from v2.1 core.
- **Concrete Evidence:** `MiniCPM5-2B` is already RL-tuned (starting RL from it double-trains); `SFT`/`Midtrain` checkpoints are the correct pre-RL starts (Apache-2.0 verified). Ungated `ALP` penalizes failing rollouts; gating to `r_exec == 1` with `0.2` floor fixes incentive inversion.
- **Files Updated:** `docs/01`, `docs/03`, `docs/06`, `docs/07`, `docs/08`.

### ADR-021 — Stage 2 `llama.cpp`-First 4 GB Serving (`Q4_K_M 1.56 GB`, `--min-p 0.0`, `MiniCPM5-2B-DSpark`) & Cuts (`EXL3`, `W3 QAT`, MoE Probe)
- **Status:** LOCKED
- **Decision:** Standardize `sm_75` 4 GB serving strictly on **`llama.cpp`** (`Q4_K_M` + `q8_0` KV + GBNF + **mandatory `--min-p 0.0`** — prevents OpenBMB-documented repetition loops) and benchmark official **`MiniCPM5-2B-DSpark`** draft model. Official `Q4_K_M` GGUF = **`1.56 GB` (`1.45 GiB`)** → `~2.20 GiB @ 16K`, `~2.55 GiB @ 32K`, `~2.90 GiB @ 48K` with `q8_0` KV. **CUT from v2.1 core:** `EXL3`, `W3 QAT`, `MiniCPM5-15B-A2.5B` MoE probe (retain `W2` coding hard-ban).
- **Concrete Evidence:** Official `MiniCPM5-2B` `Q4_K_M` footprint verified at `1.56 GB` (`1.45 GiB`); `--min-p 0.0` required by OpenBMB docs to prevent repetition loops on this family.
- **Files Updated:** `docs/01`, `docs/06`, `docs/07`, `docs/08`.

### ADR-022 — Deferred `M18` Quality-First `15%` 2nd Teacher Gate (Amends `ADR-014`)
- **Status:** LOCKED (Selection executed at `M18`)
- **Decision:** Keep **`DeepSeek-V4.1-Flash-1214`** (`MIT`, `85%`, native hybrid `FP8+FP4`, off-peak `$0.15/$0.60`, `$0.003` cached, `TB 4.1: 61.1`, `DeepSWE: 77.2`) as the primary coding/terminal workhorse. Defer selection of the `15%` failover/diversity 2nd teacher strictly to `M18`, choosing whichever verified open-weight partner maximizes real Stage 2 quality live at `M18` from the audited shortlist:
  1. **`inclusionAI/Ling-3.3-flash`** (**pure `MIT`**, `560B/25B` MoE, native `FP8`, `TB 4.1: 61.1` exact tie, `SkillsBench: 78.2`, `Toolathlon: 77.2`, `DeepSWE v1.1: 74.3`, `AA-Omniscience` hallucination **`20.8%`** — **#1 pure-OSI 2nd teacher!** Note: no `LICENSE` file in HF repo; MIT declared in front-matter);
  2. **`meta-models/Muse-Glimmer-1.5-30B`** (**pure `Apache-2.0`**, synthetic data explicitly approved, `DeepSWE v1.1: 74.1`, `FrontierCode-AA 2.0: 26.2%`, `3×` more concise `66.2K` tok/task — concise Apache-2.0 backup);
  3. **Conditional `Mistral 5 Flash`** (`mistralai/NemoChonk-Flash-422B-A24B-Preview`, `AA v5.0.2: 40.4`, `Coding Agent v2.1: 43.1`, `AA Cyber v1: 65.0` [`+8.2` pts vs DeepSeek] — **legal flag:** verbatim §1(e)+§3(b) viral clause requires distilled Stage 2 weights to ship under `Mistral 5 Ecosystem License` [`<$1B`/non-MaaS], while Stage 1 stays pure `Apache-2.0`);
  4. **`MiniMax-M4` / `Kimi K3.2 Flash`** (pending open weights & license audit; note `Tencent Hy4.1-flash` is flagged with **`Tencent Hy License 1.0` §10 `>$50M` gross revenue / `>100M` MAU MaaS clause** requiring separate written license).
- **Concrete Evidence:** Live Dec 17–26, 2026 primary HF cards & extracts (`research/updates/2026-12-dory2/ling_hy_kimi_extract.md`, `meta-models/Muse-Glimmer-1.5-30B`, `mistralai/NemoChonk-Flash-422B-A24B-Preview` verbatim `LICENSE`), `dev.meta.ai/docs/muse-glimmer`, & AA v5.0.2/v5.1.1 standings.
- **Files Updated:** `docs/02`, `docs/06`, `docs/08`.

### ADR-023 — Stage 2 `M18`–`M20` Frontier Quality Hardening (Amends `ADR-009` & `ADR-015`)
- **Status:** LOCKED
- **Date:** 2026-12-27
- **Decision:** Harden Stage 2 `M18`–`M20` data & RL pipelines with four empirically validated mechanisms (Stage 1 `docs/04`–`05` untouched):
  1. **Google `Pass@K → Pass@1` (`K=2–4`) Verified Retry Amplification (`M18` Stage 1):** On hard failed tasks in `M18`, allow `K=2–4` independent teacher attempts verified by the isolated `bwrap`/`nsjail` hidden-test sandbox so the student compresses search into `Pass@1`.
  2. **`Kimi K3.2` Scope-Overreach `git diff` File-Boundary Filter & `≤150`-tok Trivial-CLI Cap (`M18` Stage 3):** Reject trajectories whose `git diff` modifies files outside the task's declared scope boundaries (`Trap #9`), and cap trivial one-sentence/single-command CLI replies at **`≤150` assistant tokens** to prevent Kimi-style essay over-explaining.
  3. **`Dory 2.0` RL Stability & Difficulty Sampling (`M19`–`M20`):** Adopt (a) **`>2×` sequence-average importance-ratio probability drift masking**, (b) **8-rollout `(0,1)` pre-filter** (keep only prompts whose 8-rollout mean reward is strictly in `(0, 1)` during pre-RL pool curation), and (c) **`ρ_j = 0.3·q_j + 0.7·u_j`** difficulty-aware prompt sampling (`q_j` = quantile of pre-RL mean reward, `u_j ~ Uniform(0,1)`).
  4. **Optional Reference Comparator (`M16`/`M21`):** Permit **`NVIDIA Dory 2.0-4B`** (`OpenMDW-1.1`, `k=2/4`) strictly as an optional evaluation reference comparator alongside unmodified `openbmb/MiniCPM5-2B` (check `llama.cpp PR #32766` merge status at `M21`).
- **Concrete Evidence:** `research/updates/2026-12-dory2/dory2_extract.md` §§4.3, 6–7 & `ling_hy_kimi_extract.md` §3 ("Known limitations": over-explaining, scope overreach).
- **Files Updated:** `docs/02`, `docs/06`, `docs/07`, `docs/08`.

### ADR-010 — Stage 1 Optimizer & Learning-Rate Lock (Tuned `AdamW` vs. Split-`Muon + Polar5` vs. `NorMuon + NS5`)
- **Status:** LOCKED
- **Date:** 2026-12-22
- **Decision:** Lock Stage 1 primary optimizer for Arms 1–4 to **`polar5` (Shape-Batched Split-`Muon + Polar5 + CWD`, `0.2 * sqrt(max(m, n))`)** with **`muon_lr = 1.5e-3`** and **`adamw_lr = 6.0e-4`** (used for `wte` `WD=0`, 1D norms `WD=0.1`, `Engram Conv1D` `WD=0`, and `Engram` table at `5× = 3.0e-3` `WD=0`). Lock Arm 0 baseline to **`adamw`** with **`adamw_lr = 6.0e-4`**. (`arm2`/`arm4` looped transition rules subsequently locked by `ADR-011`.)
- **Concrete Evidence:** 13 controlled `150M`-tok (`572`-step, `T=2048`, `FlexAttention`, `H100 80GB`) Gate-1 pilots (apps `ap-VXq6tyVNqTCyUIAdqrn7NZ`, `ap-88aCKqFffV99Ni29uyVglt`, `ap-JGbBtP3MkoyWEvyW0afTmT`, `ap-GwVTQo4YvfbG6Ka4ddiCOX`, `ap-h9t00fKlqSmUJuwUuFJ1ig`; `logs/pilots/*_summary.json`):
  - **Tuned `AdamW` (6-point interior bowl, `1.5e-4..6.0e-3`):** Winner `p1_adamw_6e4` (**`adamw_lr=6.0e-4`**, `val_bpb=1.313316`, `val_loss=3.916986`, `train_loss=4.047804`, `max_gn=8.46`, `3` spikes).
  - **Split-`Muon + Polar5 + CWD` (6-point interior bowl @ `adamw_lr=6.0e-4`, `3.75e-4..1.2e-2`):** Winner `p5a_muon_1p5e3` (**`muon_lr=1.5e-3`**, **`val_bpb=1.180360`**, `Δ=-0.132956` vs AdamW, `val_loss=3.520442`, `train_loss=3.636350`, `max_gn=8.43`, `20` benign init/warmup spikes).
  - **`NorMuon + NS5 + CWD` (`p6_normuon_ns5` @ `6.0e-4 / 1.5e-3`):** `val_bpb=1.182876` (`Δ=-0.130440` vs AdamW, **`+0.002516` worse than `Polar5`** — outside the `< 0.002` tie-break threshold), `val_loss=3.527946`, `train_loss=3.645753`, `max_gn=11.84`, `16` spikes, `380.6K tok/s`.
- **Files Updated:** `docs/02_CHANGE_CONTROL_AND_ADRS.md`, `docs/CLOUD_QUEUE.md`, `configs/arm0_dense_adamw.yaml`, `configs/arm1_dense_muon.yaml`, `configs/arm2_loop_lpt.yaml`, `configs/arm3_dense_engram.yaml`, `configs/arm4_hero_dualspine.yaml`, `tests/test_trainer_m03.py`.

### ADR-011 — Stage 1 Looped Core Transition Rule Lock (`Loop-μP` vs. `N_rec`)
- **Status:** LOCKED
- **Date:** 2026-12-23
- **Decision:** Lock Stage 1 looped core transition rule for **`Arm 2` (`arm2_loop_p7a`)** and **`Arm 4 Hero` (`arm4_hero_p7a`)** to **`P7a` `Loop-μP`** (`c_branch = 1/3`, `L_unique = 8` residual init, zero extra inter-loop `RMSNorm`, foldable into `w_o`/`w_down` via `fold_loop_mup_weights()` for zero extra inference FLOPs/params). Retain `polar5` (`muon_lr = 1.5e-3`, `adamw_lr = 6.0e-4`) from `ADR-010`.
- **Concrete Evidence:** Controlled `150M`-tok (`572`-step, `T=2048`, `FlexAttention`, `H100 80GB`, `ap-o02txfkO06aVIilQ5fpYtw`, `16m1s`, est. `$1.2302`, `logs/pilots/loop_summary.json`):
  - **`P7a` (`s1_pilot_p7a_loop_mup`, `62,142,208` params):** **`val_bpb=1.199715`** (`Δ=-0.000704` vs `P7b`, `Δ=+0.019355` vs Dense `P5a` `1.180360`), **`val_loss=3.578168`**, **`train_loss=3.695731`**, **`max_grad_norm=6.002911`** (`0` spikes), **`recursion_rms=[1.28436, 1.95340, 2.74198]`** (smooth `O(1)` growth), `c1_grad_norm_loops_2_3=0.002388` (finite & non-zero), `314.9K tok/s` (incl. cold compile), `$0.6263`.
  - **`P7b` (`s1_pilot_p7b_loop_nrec`, `62,142,976` params):** `val_bpb=1.200419`, `val_loss=3.580269`, `train_loss=3.702784`, `max_grad_norm=7.584531` (`0` spikes), `recursion_rms=[11.05663, 3.07265, 2.56664]`, `c1_grad_norm_loops_2_3=0.004119` (finite & non-zero), `326.6K tok/s`, `$0.6039`.
- **Files Updated:** `docs/02_CHANGE_CONTROL_AND_ADRS.md`, `docs/CLOUD_QUEUE.md`, `configs/arm2_loop_lpt.yaml`, `configs/arm4_hero_dualspine.yaml`.

### ADR-012a — Stage 1 Annealing Slice Verbatim License Lock
- **Status:** LOCKED
- **Date:** 2026-12-20
- **Decision:** Lock Stage 1 `M02` pretraining and cooldown data sources to the exact 4 pinned direct-text Parquet revisions audited in `logs/m02_anneal_licenses.md` and `configs/data_mix.yaml`:
  1. `HuggingFaceFW/fineweb-edu` (`sample-10BT`, rev `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, **`ODC-By v1.0`**) — train shards `000..012`, disjoint val shard `013`.
  2. `HuggingFaceTB/finemath` (`finemath-4plus`, rev `e92b25a616738fe95dc186b64dfb19f9c8525594`, **`ODC-By v1.0`**).
  3. `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`, rev `3ba9d605774198c5868892d7a8deda78031a781f`, **`ODC-By`** — **strictly excluding `python-edu`** S3-pointer config in the same repo).
  4. `OpenCoder-LLM/opc-fineweb-code-corpus` (`default`, rev `9e8e48e666c226294d6f9e6c2e13f2c84c1c06f3`, **`MIT`**).
  Explicitly **excluded** from `M02` default sharding: `smollm-corpus/python-edu` (S3 `blob_id` pointers), `HuggingFaceTB/stack-edu` (S3 pointers), `nvidia/Nemotron-ClimbMix` (`CC BY-NC 4.0`, `[U04]`), and `common-pile/stackv2_edu_filtered` (no repo-level SPDX tag, `.json.gz`, upstream license-laundering warning). Upstream CommonCrawl ToU applies to FineWeb/FineMath/opc-fineweb-code-corpus and is disclosed verbatim in the Model Card (`docs/01` §5).
- **Concrete Evidence:** Verbatim HF Hub API metadata & README audit saved in `logs/m02_anneal_licenses.md`.
- **Files Updated:** `docs/02_CHANGE_CONTROL_AND_ADRS.md`, `logs/m02_anneal_licenses.md`, `configs/data_mix.yaml`.

---

## 4. Pre-Registered Execution Gates (`STATUS: PENDING — LOCKED DURING BUILD`)

| ID | Gate Milestone | Exact Empirical / Legal Decision Locked Upon Completion |
| :--- | :---: | :--- |
| **`ADR-010`** | `M07` (`13` pilots: `6` AdamW + `6` Polar5 + `1` NorMuon) | **LOCKED (2026-12-22):** `adamw_lr = 6.0e-4` (`1.313316`), `muon_lr = 1.5e-3`, winner **`polar5`** (`1.180360` vs `NorMuon 1.182876`, `-0.002516` BPB). |
| **`ADR-011`** | `M09` (lean `P7a–b`) | **LOCKED (2026-12-23):** **`P7a` `Loop-μP`** (`c_branch=1/3`, `L_unique=8` init, `val_bpb=1.199715` vs `P7b` `N_rec` `1.200419`, `max_gn=6.00` vs `7.58`, `0` spikes, smooth `O(1)` `recursion_rms=[1.28, 1.95, 2.74]`). (`P7c`/`P7d` CUT per ADR-016.) |
| **`ADR-012`** | `M15` | Formal Stage 1→2 Coding/Terminal domain & bonus-arm verdict (Stage 1 annealing slice licenses already locked by **`ADR-012a`**). |
| **`ADR-013`** | `M16` | Verbatim LICENSE sign-off (Apache-2.0 on `github.com/OpenBMB/MiniCPM`) + Stage 2 start (`MiniCPM5-2B-SFT`/`Midtrain` per ADR-020; `MiniCPM5-2B` as north-star baseline) & `llama.cpp`-first `sm_75` serving (`--min-p 0.0`, `MiniCPM5-2B-DSpark` benchmark per ADR-021; `EXL3` CUT). |

---

## 5. Standard ADR Template (Copy for All Future Entries)

```markdown
### ADR-0XX — <Concise Title>
- **Status:** PROPOSED / LOCKED / SUPERSEDED BY ADR-0YY
- **Date:** YYYY-MM-DD
- **Supersedes:** ADR-0XX (if applicable)
- **Decision:** <Exact parameter, formula, base model, or rule change>
- **Concrete Evidence:** <Exact dossier [ID] + section/table OR exact run ID, Git SHA, and 4-axis measured metrics>
- **Files Updated:** <Spec & code files updated in the same commit>
```