# <PROJECT_NAME>

**Open-Source, Research-Grounded Tiny-LLM Engineering & 4 GB Consumer-GPU Research Suite**  
**Version:** `v2.1 (Final Pre-Build Freeze, Dec 17 2026)` · **License:** Apache-2.0 · **Research Base:** 60 Audited Primary Studies (`54` Core + `6` Hotfix) · **Target Edge Hardware:** NVIDIA GTX 1650 Ti (`4 GB` VRAM, `sm_75`, PCIe Gen3 ×16) + `16 GB` Host RAM

> **Governing Engineering Standard:** Every architectural equation, optimizer rule, data choice, distillation policy, quantization test, and evaluation metric in this repository traces directly to primary-source research audited in `research/100_COMPLETE_TECHNICAL_COMPENDIUM.md` and `research/updates/2026-12-hotfix/DELTA_COMPENDIUM_2026-12-hotfix.md`. **No contributor—human or AI coding agent—may alter any locked specification without a logged Architecture Decision Record (ADR) backed by verified primary-source or controlled empirical evidence** ([`docs/02_CHANGE_CONTROL_AND_ADRS.md`](docs/02_CHANGE_CONTROL_AND_ADRS.md)).

---

## 1. Core Scientific Thesis

Late-2026 primary literature (`[P02]`, `[P04]`, `[P05]`, `[B01]`, `[P22]`) independently exposes a fundamental split governing tiny language models:
1. **Reasoning & Manipulation scale with executed depth**—meaning **Looped Transformers** can cut GPU weight memory nearly in half without sacrificing depth, *provided* KV-cache explosion (`[P03]`, `[P05]`) and INT4 Feedback Exposure (`[P38]`) are engineered out via Shared-Memory LPT (`[P09]`) and strictly residual loop scaling (`[P07]`, `[U01]`).
2. **Factual Knowledge scales with raw parameter bits (`~2 bits/param`) and does NOT scale with looping** (`[P04]`, `[P05]`, `[P02]`)—meaning dense weights rapidly exhaust a `4 GB` consumer GPU while `16 GB` of Host System RAM sits idle behind a full **PCIe Gen3 ×16** bus.

**<PROJECT_NAME>** executes a disciplined, two-stage open-source program:
- **Stage 1 — From-Scratch Foundation & Controlled 5-Arm Iso-FLOP Study (`$0` Out of Pocket on Modal Free Credits):**  
  Build a rock-solid `111.70M` dense Transformer from zero in clean PyTorch (`BF16 + torch.compile + FP32 logits`), then execute a strictly controlled **iso-FLOP (`2.194`–`2.230 EFLOPs` across arms, `2.5001B` fresh `FineWeb-Edu` tokens + legal math/code annealing + `RoPE θ=100,000` from step `0` + stable-phase `8K` + CPU Tail-EMA)** 5-arm study isolating: **(a)** Split-Projection `Muon + Polar5 + CWD` vs. *honestly coordinate-tuned* AdamW (`[P21]`), **(b)** lean **11-pilot Gate-1** (`P1–P4` + `P5a–d` symmetric + `P6` + `P7a–b`, `~$4.18` on `RTX PRO 6000`), **(c)** `62.14M` Shared-Memory Looped Depth (`−44.4%` GPU weights, KV slope `6,144 B/tok` / avg `6,336 B/tok` @ 4K via `FlexAttention` `BACKEND="FLASH"` `LPT ω=128`), **(d)** Layer-2 Host-RAM Offloaded `Engram` (`134.26M` contiguous lookup params, `0` bytes VRAM at inference), and **(e)** the **Dual-Spine Hero Composition (`62.14M` VRAM Looped Spine + `134.26M` Host-RAM Factual Spine)**—closing the open `≤150M`, `2K–8K` Needle Recall (`[P09]`), `Trajectory-GPTQ` (`[P38]`), and live Turing `sm_75` / PCIe Gen3×16 gaps.
- **Stage 2 — 4 GB-Native Coding & Terminal Specialist (`$20–$30` Saved Budget + Free Modal Credits):**  
  Post-train from **`openbmb/MiniCPM5-2B-SFT`** (or `MiniCPM5-2B-Midtrain`, Apache-2.0 verified on OpenBMB GitHub; unmodified `MiniCPM5-2B` is the north-star baseline) on **`SWE-smith` + `R2E-Gym`** corpora using a **Tool-Equipped `DeepSeek-V4.1-Flash-1214` (MIT, native hybrid `FP8+FP4`; `temp=1.0`, `reasoning_effort="low"`)** data factory with a **3-Layer Dynamic Tool/Skill Kit** and **5-Stage Deterministic + Human Funnel**, followed by verifiable **Multi-Turn Tool-Integrated RL (`SDPO + Dr. GRPO + Fair Cast + Gated ALP` on `verl`/`TRL` + `faircast`)**, deployed at **`≤ 3.5 GiB` peak VRAM** on GTX 1650 Ti via `llama.cpp` (`Q4_K_M` `1.56 GB`, mandatory `--min-p 0.0`, `MiniCPM5-2B-DSpark` benchmark).

---

## 2. Stage 1 Iso-FLOP Experimental Matrix (`2.5001B` Fresh Tokens, `L_eff = 16`, Modal `RTX PRO 6000` `$3.84/hr` all-in)

| Arm | Configuration | GPU Params | Host-RAM Params | BF16 KV @ 4K | Exact FLOPs (Ratio) | Est. Modal Cost (Month) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Pilots** | **11 lean × `150M`-tok Gate-1** (`P1–P4` + `P5a–d` + `P6` + `P7a–b`) | `111.7M` / `62.1M` | `0` | — | — | `~$4.18` (Mo 1 Free) |
| **Arm 0** | **Dense Baseline** (`16L d768 V16K`) + Tuned AdamW | `111.70M` | `0` | `12,288 B/tok` (`48.0 MiB`) | `2.194 EFLOPs` (`1.0000×`) | `~$6.68` (Mo 1 Free) |
| **Arm 1** | **Arm 0** + Winning Split-`Muon` | `111.70M` | `0` | `12,288 B/tok` (`48.0 MiB`) | `2.194 EFLOPs` (`1.0000×`) | `~$6.84` (Mo 1 Free) |
| **Arm 2** | **Shared-Memory Looped** (`2 + 4×3 + 2`, `LPT ω=128`, `BACKEND="FLASH"`) | **`62.14M`** *(−44.4%)* | `0` | **`6,336 B/tok`** avg *(slope `6,144 B/tok`)* | `2.218 EFLOPs` (`1.0108×`) | `~$6.99` (Mo 1 Free) |
| **Arm 3** | **Arm 1 Dense** + Layer-2 Host-RAM `Engram` (`AdamW 5×LR, WD=0`) | `112.49M` *(+0.79M GPU Engram proj)* | **`134.26M`** (`256 MiB FP16`) | `12,288 B/tok` (`+0`) | `2.206 EFLOPs` (`1.0054×`) | `~$6.91` (Mo 2 Free) |
| **Arm 4** | **Dual-Spine Hero:** Arm 2 (`62.14M` Looped) + Arm 3 (`134.26M` Engram) | **`62.93M`** *(−43.7% incl. +0.79M GPU Engram proj)* | **`134.26M`** (`0 VRAM`) | **`6,336 B/tok`** avg *(slope `6,144 B/tok`)* | `2.230 EFLOPs` (`1.0162×`) | `~$7.14` (Mo 2 Free) |
| **Infra** | `M02` Modal CPU sharding + `M03`/`M06` gates (`RTX PRO 6000` vs `H100`) | — | — | — | — | `$0.50` (Mo 1 Free) |

*Total Stage 1 Modal Cloud Spend (all-in `RTX PRO 6000` `$3.84/hr`): Month 1 `~$25.19 / $30.00` (incl. `M02/M03/M06 $0.50` + pilots `$4.18` + Arms 0–2 `$20.51`) + Month 2 `~$14.05 / $30.00` (Arms 3–4; `~$15.95` rollover) = **`$0` out of pocket.** (`H100` `$4.74/hr` fallback: Month 1 `~$22.34`, Month 2 `~$26.15`, still `$0` cash.)*

---

## 3. 4-Axis Anti-Benchmaxxing Reporting Pledge (`[B16]`)

Every published model result in this repository MUST report all **4 measured axes**—never a cherry-picked accuracy score alone:
1. **Capability:** Held-out **Bits-Per-Byte (`BPB`)**, **`LAMBADA` PPL** (`[P13]`), low-variance primaries (**`BPB` multi-domain, `LAMBADA PPL`, `HellaSwag`, `2K–8K` Recall, `PopQA` log-prob, manipulation, `$0` `α_t = 0` unplug**) + pinned `lm-evaluation-harness` suites (noisy small-`N` MC Appendix-only for Stage 1; execution-verified Coding/Terminal suites for Stage 2), `2K–8K` Needle/Copy Recall, and Factual-vs-Manipulation splits. Never equate open proxies to private Artificial Analysis v5.0.2 scores (`60%` private `[B16]`).
2. **Honest Parameter Accounting:** `GPU_Active`, `GPU_Total`, and `Host_RAM_Offloaded` parameters reported separately—never hidden behind "effective parameter" labels (`[P03]`, `[P23]`).
3. **Empirical Memory on Target Hardware:** Live measured `V_peak` (`max(torch.cuda, nvidia-smi)`) and empirical `KV B/token` slope at `L ∈ {512, 2048, 4096}` on **GTX 1650 Ti (`3,793 MiB` free, `sm_75`)**, plus live `Engram` Pinned UVA Zero-Copy (`<10 µs`) + `GateRQ` PCIe overlap latency.
4. **Latency, Verbosity & Quantization Integrity:** Real batch-1 `TTFT` & `decode tok/s` on GTX 1650 Ti, mean/median output tokens/task, `trunc%`, `rep%`, `C_verb`, `C_perGB`, and `[P38]` `Trajectory-GPTQ` vs. 1-step GPTQ INT4 results on looped models.

---

## 4. Complete Documentation Index (`v2.1`)

| File | Category | Scope |
| :--- | :--- | :--- |
| [`docs/01_PROJECT_CHARTER.md`](docs/01_PROJECT_CHARTER.md) | Governance | Mission, scope/non-goals, verified `$3.84/hr` all-in budget ledger, risk register, Apache-2.0 legal policy |
| [`docs/02_CHANGE_CONTROL_AND_ADRS.md`](docs/02_CHANGE_CONTROL_AND_ADRS.md) | Governance | Concrete-Evidence Change Law, Freeze-Active-Stage Law, locked `ADR-001`–`ADR-023` |
| [`docs/03_RESEARCH_TRACEABILITY.md`](docs/03_RESEARCH_TRACEABILITY.md) | Research | Complete traceability to all 60 audited primary studies (`[P01]`–`[P39]`, `[B01]`–`[B17]`, `[U01]`–`[U06]`) |
| [`docs/04_STAGE1_ARCHITECTURE_SPEC.md`](docs/04_STAGE1_ARCHITECTURE_SPEC.md) | Stage 1 Spec | Exact math, tensor shapes, BPE regex, `LPT ω=128` FA4, `Engram` Pinned UVA + `GateRQ`, `Muon+Polar5`, `WSD`, Tail-EMA |
| [`docs/05_EXPERIMENTS_EVAL_AND_HARDWARE.md`](docs/05_EXPERIMENTS_EVAL_AND_HARDWARE.md) | Stage 1 Eval | `sm_75` hardware & `D:\`-safe WSL2 policy, 11-pilot & 5-arm protocol, pinned `B16` eval, `[P38]` quant audit |
| [`docs/06_STAGE2_DATA_SKILLS_AND_FUNNEL.md`](docs/06_STAGE2_DATA_SKILLS_AND_FUNNEL.md) | Stage 2 Data | Verified Dec 17 teacher matrix (`DeepSeek-1214` hybrid `FP8+FP4`), Dynamic 3-Layer Skill Kit, 5-Stage Funnel, 8 Trap Defenses |
| [`docs/07_STAGE2_RL_QUANT_AND_SERVING.md`](docs/07_STAGE2_RL_QUANT_AND_SERVING.md) | Stage 2 RL/Serve | Base `MiniCPM5-2B-SFT`, Brief SFT + TIR + `SDPO/Dr.GRPO/FairCast/GatedALP`, Abstention, `llama.cpp` `--min-p 0.0` 4 GB serving |
| [`docs/08_ROADMAP_AND_AGENT_RULES.md`](docs/08_ROADMAP_AND_AGENT_RULES.md) | Execution | 23 Sequenced Milestones (`M00`–`M22`), Honest Blind-Spot Register, Learn-Before-Build, & strict `AGENTS.md` |
| [`docs/09_V1_5_AND_FUTURE_BACKLOG.md`](docs/09_V1_5_AND_FUTURE_BACKLOG.md) | Post-`v1.0` | Candidate `v1.5` upgrades, frontier-lab principles, & `M15` validations *(read ONLY when planning post-`v1.0` `v1.5` upgrades!)* |
| [`research/100_COMPLETE_TECHNICAL_COMPENDIUM.md`](research/100_COMPLETE_TECHNICAL_COMPENDIUM.md) | Primary Base | Zero-loss audited compendium of all 54 foundational dossiers (Dec 13, 2026) |
| [`research/updates/2026-12-hotfix/DELTA_COMPENDIUM_2026-12-hotfix.md`](research/updates/2026-12-hotfix/DELTA_COMPENDIUM_2026-12-hotfix.md) | Primary Base | Zero-loss audited hotfix compendium (`U01`–`U06`, Dec 14, 2026) |

---

## 5. Target Environment & Current Status
- **Local Machine:** ASUS TUF Gaming F15 FX506LI — Windows 11 Pro + WSL2 (`D:\`-safe drive policy), `8` logical CPU threads, `16 GB` System RAM (`17.01 GB` reported), `163.2 GB` free SSD, NVIDIA GeForce GTX 1650 Ti (`3,793 MiB` free / `4,096 MiB` total VRAM, `sm_75`, Driver `610.91`, **PCIe Gen3 ×16** verified).
- **Target ML Runtime:** Python `3.12` via `uv` + PyTorch `2.13–2.15` (`cu130` or `cu128`, natively supporting `sm_75`).
- **Cloud Training:** Modal serverless `1× RTX PRO 6000 Blackwell` (`$3.84/hr` all-in; `H100` `$4.74/hr` fallback; Starter free `$30/mo`).
- **Project Status:** `v2.1 (Final Pre-Build Freeze, Dec 17 2026) SPECS LOCKED — READY FOR MILESTONE M00`.