# 01 — Project Charter & Governance

**Project:** `<PROJECT_NAME>` · **Version:** `v2.1 (Final Pre-Build Freeze, Dec 17 2026)` · **License:** Apache-2.0  
**Evidence Foundation:** 60 Audited Primary Studies (`54` Core + `6` Hotfix `[U01]`–`[U06]`)

---

## 1. Mission Statement & Quality Bar

Engineer and open-source a research-grade Tiny-LLM project from first principles that delivers **both** deep architectural mastery and practical edge utility:
1. **Stage 1 — Uncompromising Fundamentals & Novel Small-Scale Evidence:** Build a clean, pure-PyTorch LLM from absolute zero and run a strictly controlled 5-arm iso-FLOP study proving how to maximize intelligence per FLOP, per byte of VRAM, and per dollar on a consumer `4 GB` VRAM + `16 GB` Host-RAM laptop.
2. **Stage 2 — 4 GB-Native Coding & Terminal Specialist:** Post-train from **`openbmb/MiniCPM5-2B-SFT`** (or `MiniCPM5-2B-Midtrain`, Apache-2.0 verified on `github.com/OpenBMB/MiniCPM`; unmodified `MiniCPM5-2B` is the north-star baseline, NEVER the RL start) using an execution-grounded, tool-equipped MIT frontier teacher (`DeepSeek-V4.1-Flash-1214`, native hybrid `FP8` dense + `FP4` experts), a 3-layer Dynamic Tool/Skill Kit, a 5-Stage Deterministic + Human Verification Funnel, and modern verifiable RL (`SDPO + Dr. GRPO + Fair Cast + Gated ALP`), deployed inside **`≤ 3.5 GiB` peak VRAM** on a GTX 1650 Ti (`sm_75`) via `llama.cpp` (`--min-p 0.0`).

**The "Researcher Test" Quality Bar:** Any practicing ML researcher or lab engineer inspecting this repository must find:
- Zero unverified or fabricated metrics, zero strawman baselines, and zero license/ToS taint.
- Pinned, reproducible evaluation commands (`eval/pins.yaml`) and live hardware measurements (`sm_75`, PCIe Gen3 ×16).
- Genuine empirical answers to real open gaps in late-2026 literature—published transparently whether an arm wins or loses.

---

## 2. Explicit Scope & Non-Goals (Hard Boundaries)

### In Scope
- Clean, modular, pure-PyTorch Stage 1 codebase (`src/`, zero HF `AutoModel` wrappers) with `100%` local unit-test pass gates before spending `$1` on cloud compute.
- Custom `V = 16,384` Byte-Level BPE tokenizer (with code/digit pre-tokenization regex) trained on `FineWeb-Edu` (`ODC-By v1.0`).
- Strictly controlled **11 lean pilots + 5-arm Stage 1 iso-FLOP pretraining study** (`2.194`–`2.230 EFLOPs` across Arms 0–4, `2.5001B` fresh tokens/arm = `9,537` steps @ `B_tok=262,144`, **`RoPE θ = 100,000` from step `0`**, stable-phase final-`5%` `T=8192` extension + `50/50` `2K/8K` cooldown mixing, CPU Tail-EMA souping; shards on 8-core Modal CPU job `~$0.05`). (`Arm 4b` branched distilled cooldown CUT to backlog per ADR-016.)
- Direct empirical measurements closing all `[NOT STATED]` consumer-GPU gaps (`GTX 1650 Ti sm_75` VRAM, empirical `KV B/tok`, FP16/INT4 batch-1 `tok/s`, PCIe Gen3×16 async `Engram` prefetch latency, `[P38]` `Trajectory-GPTQ` vs. 1-step GPTQ + Settling Audit).
- Stage 2 Coding & Terminal specialist: 3-Layer Dynamic Tool/Skill Kit (5–7 hand-crafted `SKILL.md` cards + `with`/`without` A/B eval), 5-Stage Deterministic + Human Verification Funnel anchored on **`SWE-smith` + `R2E-Gym` + `SWE-ReBench` + `KodCode`** corpora, verifiable multi-turn Tool-Integrated RL (`TIR`; `SDPO + Dr. GRPO` on `verl`/`TRL` + `faircast`), abstention calibration, and `llama.cpp`-first 4 GB deployment (`--min-p 0.0`).
- Complete open-source release under **Apache-2.0** (code, docs, configs, pinned evals, training logs, negative results, and trained weights).

### Explicit Non-Goals & Hard Bans (Do NOT Drift Into These!)
- **NO** pretraining a general-purpose `≥1B` model from scratch on `$30` (mathematically impossible; `SmolLM3-3B` used `11.2T` tokens / `220,000+` H100-hours `[B04]`).
- **NO** chasing private Artificial Analysis Intelligence Index v5.0.2 scores directly (`60%` of v5.0.2 weight is private/held-out `[B16]`; used strictly as a capability taxonomy mapped to open proxies).
- **NO** `CC BY-NC` / non-commercial corpora (`nvidia/Nemotron-ClimbMix` `[U04]` is **hard-banned** as a corpus due to `CC BY-NC 4.0` + *"research and development only"*—community re-hosts cannot launder its license).
- **NO** distilling closed-API models (`Meta Muse Ember 1.1`, `Google Gemini API`, `GPT-5.x`, `Claude 4.x`) into Apache-2.0 weights (ToS violation + provenance taint).
- **NO** mixing weak open teachers (`MiMo-V2.6-Flash` AA `27`, `Qwen4-35B-A3B` AA `25`) into `DeepSeek-V4.1-Flash-1214` (AA `41`) generation (dilutes coding/reasoning quality).
- **NO** premature Stage 1 complexity with negative/unproven small-scale evidence: ban `mHC` (`[P01]`), `MoR` (`[P06]`), `FLA`/GDN (`[B03]`/`[P12]` deferred to optional post-v1.0 bonus only), `ARLoop` `75.5M` unshared VE / `R×` KV (`[U02]`), `SVFormer` at `seq=2048` (`[U03]`), elementwise `G1` `+8.45%` gate (`[U06]`), `modded-nanogpt` benchmark hacks (`[B06]`), maintenance-mode `torchao FP8` at `d=768` (`[U05]`), and compile-breaking chunked `nn.LinearCrossEntropyLoss` (`[U05]`).
- **NO** legally encumbered or 4 GB-hostile Stage 2 base weights: ban `LFM3` (`lfm1.0` `≥$10M` commercial restriction `[P24]`), `K2-Horizon` (`≥32K` output contract `[B10]`), `Nanbeige4.3` (`180 KB/tok` KV `[P03]`), and `Gemma4-E2B` (`4.70 GB` PLE table `[P23]`).
- **NO** external-teacher OPD (`[P37]`), privileged-trace OPSD (`[P39]`), `W2` coding quantization (`[P35]` `LiveCodeBench = 0.00`), or unbenchmarked speculative decoding (`[P36]`).
- **NO** starting Stage 2 RL from already-RL-tuned `openbmb/MiniCPM5-2B`: start from **`openbmb/MiniCPM5-2B-SFT`** (or `MiniCPM5-2B-Midtrain`, Apache-2.0 verified on `github.com/OpenBMB/MiniCPM`); `MiniCPM5-2B` is the north-star benchmark baseline only (ADR-020).
- **NO** v2.1-cut items in active scope — all CUT to post-v1.0/post-v2.0 backlog: `Arm 4b`, `P7c`/`P7d` (`Loopback`), `P8a` (`ResFormer`)/`P8b` (`Headwise G1`), `EXL3`, `W3 QAT`, Stage-4 `Qwen4-35B` LLM judge, Same-Origin `MOPD`, `MiniCPM5-15B-A2.5B` MoE probe (ADR-016/019/020/021).
- **NO** hiding negative results: losing arms and hardware bottlenecks are published verbatim.

---

## 3. Verified Budget & Compute Ledger (Dec 17, 2026 Rates)

| Resource | Allocation | Exact Planned Usage | Hard Guardrail |
| :--- | :---: | :--- | :--- |
| **Local Laptop** (ASUS TUF F15: GTX 1650 Ti `sm_75`, `3,793 MiB` free VRAM, `16 GB` RAM, PCIe Gen3×16, `163.2 GB` free SSD) | `$0` | Dev, unit tests, `12M` toy sanity runs, tokenizer training, local `sm_75` VRAM/KV/PCIe/tok-s profiling, Stage 2 serving | `D:\`-only heavy installs/caches (zero `C:\` bloat); `≤ 3.5 GiB` hard serving VRAM ceiling |
| **Modal Starter Free Tier — Month 1** (`1× RTX PRO 6000 Blackwell` @ **`$3.84/hr` all-in** = `$3.39/hr` GPU + `$0.445/hr` 4 CPU + 32 GiB RAM; `96 GB` GDDR7) | `$30.00` free (`$0` cash) | `M02` Modal CPU sharding (`~$0.05`) + `M03`/`M06` dry-run & MFU gate (in `M02/M03/M06 $0.50` total) + **11 lean Gate-1 Pilots** (`~$4.18`) + **Arms 0, 1, 2** (`$20.51` = Arm 0 `~$6.68` (`2.194 EFLOPs`) + Arm 1 `~$6.84` (`2.194 EFLOPs`) + Arm 2 `~$6.99` (`2.218 EFLOPs`)) = **`~$25.19 / $30.00`** | Zero cloud launch until `100%` local `pytest` + overfit-1-batch + resume tests pass; auto-kill dollar & NaN watchdogs. H100 fallback (`$4.74/hr` all-in): shift `Arm 2` to Month 2 → Month 1 `~$22.34` (still `$0` cash) |
| **Modal Starter Free Tier — Month 2** (`1× RTX PRO 6000 Blackwell` @ **`$3.84/hr` all-in**) | `$30.00` free (`$0` cash) | **Arm 3** (`~$6.91`, `2.206 EFLOPs`) + **Arm 4 Hero** (`~$7.14`, `2.230 EFLOPs`) = **`~$14.05 / $30.00`** (`~$15.95` free rollover → Stage 2!) | Persist `TORCHINDUCTOR_CACHE_DIR` on Modal Volume to avoid recompile burn |
| **Kaggle Free Tier** | `20 hrs/wk` `TPU v5e-8` (`$0`) | Strictly **optional post-v1.0 `10B`-tok bonus** only (NEVER a Sprint-1 JAX/XLA detour) + optional backup `lm-eval` / data preprocessing / secondary probes | Never block core pipeline on Kaggle session timeouts |
| **Personal Student Budget** | **`$20 – $30` max** | **Reserved 100% for Stage 2:** `~$10–$12` MIT `DeepSeek-V4.1-Flash-1214` native hybrid `FP8+FP4` off-peak (`$0.15/$0.60`; `reasoning_effort="low"`, prefix caching) synthetic Coding/Terminal factory + extra RL compute alongside Month 2/3 free Modal credits | Untouched until Stage 1 finishes and passes `M15` public release |
| **Google `$20/mo` API Credits** | `$20 / mo` | **Strictly personal coding & dev tooling ONLY** | **HARD BAN:** Zero outputs from proprietary Gemini API enter any training dataset or model weight |

---

## 4. Project Risk Register & Research-Backed Mitigations (`R1`–`R13`)

| ID | Risk | Likelihood | Impact | Concrete Mitigation |
| :--- | :--- | :---: | :---: | :--- |
| **R1** | Strawman AdamW baseline fakes Muon speedup (`[P21]`) | High | High | Mandatory 4-point coordinate LR sweep (`P1–P4`) for AdamW before Arm 0 (`ADR-004`) |
| **R2** | `Polar5 × NorMuon` sub-additivity or RMS scaling double-count (`[P18]`, `[P20]`) | High | Medium | Lock single scaling rule (`0.2√max`) & resolve empirically in symmetric Pilots `P5a–d` + `P6` (`ADR-010`) |
| **R3** | `Loop-μP (c=1/3)` × `N_rec` over-damping or instability (`[P07]`, `[P09]`) | Medium | High | Lean 2-way Pilot `P7a–b` only (`Loop-μP` `L_unique=8` init vs. `N_rec`) verifying `O(1)` norms & lowest BPB under Muon before Arm 2 (`ADR-011`); `Loopback` CUT to backlog |
| **R4** | Accidental `.detach()` on `C⁽¹⁾` in `LPT` (`[P09]` Table 6: PPL `12.33→1527`) | Medium | Critical | Mandatory unit test asserting non-zero `∂L/∂C⁽¹⁾` from loops 2 & 3 (`M08`) |
| **R5** | `Engram` table undertraining, `WD=0.1` collapse, or slow CPU-offload gather (`[P02]`) | Medium | High | `134.26M` contiguous table (`~9,537` hits/slot), `AdamW 5×LR WD=0` test, **`RTX PRO 6000` HBM during training** / **Pinned UVA Zero-Copy (`<10 µs`)** Host-RAM gather strictly for 4 GB inference + `GateRQ` sign-plane eval (`ADR-018`) |
| **R6** | WSL2 `dxgkrnl` PCIe micro-latency or `C:\` drive bloat (`M00`/`M10`) | Medium | Medium | Strict `D:\`-only install/cache policy; measure real async PCIe overlap in Gate 0 (`M00`) |
| **R7** | Looped INT4 collapse via non-residual adapter or 1-step GPTQ (`[P38]`) | Medium | High | Hard-ban non-residual adapters (`ADR-005`); mandate `Trajectory-GPTQ` (`H_deploy=Σ_t H_t`) + Settling Audit (`M12`) |
| **R8** | License contamination (`ClimbMix` NC, `LFM3` `$10M`, closed `Muse`/`Gemini`) | Medium | Critical | Hard ban NC & closed APIs; verbatim LICENSE verification required before `M02` annealing slices & `M16` Stage 2 base (`ADR-012`/`013`; `MiniCPM5-2B-SFT` Apache-2.0 verified on `github.com/OpenBMB/MiniCPM`) |
| **R9** | Stage 2 teacher test-tampering, 12-turn thrashing, or `loss_mask` bug on tool outputs | High | Critical | Separate read-only hidden grading sandbox (`bwrap`/`nsjail`), `≤4` turn pruning, and mandatory `loss_mask==0` unit test on tool outputs (`docs/06` §4) |
| **R10** | Stage 2 RL silent update discard (`bf16` RTN), verbosity collapse, or external OPD waste (`[P28]`, `[P34]`, `[P37]`) | High | High | Mandate full `Fair Cast` on `verl`/`TRL` (SR + train-on-served STE), `FP32` LM-head, `SDPO + Dr. GRPO + Gated ALP` (skip ONLY `mean(r_exec)==0`), hard `trunc% < 10%` abort, ban external OPD & privileged OPSD |
| **R11** | MCP / tool-schema prompt bloat breaking 4 GB VRAM ceiling (`3,793 MiB` free) | High | High | Lock **5 Atomic Tools + 150-token Skill Index + on-demand `load_skill()` + MCP-via-CLI** (`docs/06` §2) |
| **R12** | Silent AI agent spec drift or perpetual monthly redesign breaking iso-FLOP parity | High | Critical | Enforce Concrete-Evidence Change Law, Freeze-Active-Stage Law (`docs/02`), freeze monthly sweeps until `v1.0-stage1` ships (ADR-016), and strict `AGENTS.md` invariants (`docs/08` §5) |
| **R13** | Git-history reward hacking (`git log` mining past base commit) / weak-test gaming; `stack-edu` S3 + Docker-in-Modal execution faults | High | Critical | **Scrub `.git` history past base commit + block `git log --all`/`git reflog`**; grade via **`bwrap`/`nsjail` worker pool** inside Modal GPU container (NO `docker run` inside Modal); direct-text code (`common-pile/stackv2_edu_filtered` / `opc-fineweb-code-corpus`, NO `stack-edu`) via Modal CPU sharding (ADR-019, Trap #8) |

---

## 5. Licensing, Data Provenance & Reproducibility Policy

- **Project Code, Docs, Harnesses & Trained Weights:** **Apache-2.0** (`LICENSE` verbatim at repo root).
- **Stage 1 Pretraining Data:** `FineWeb-Edu sample-10BT` (**ODC-By v1.0** + CommonCrawl ToU `[B05]`). Any final-15% math/code/synthetic annealing slice (`FineMath-4+`, `Cosmopedia-v2`, **`common-pile/stackv2_edu_filtered` / `OpenCoder-LLM/opc-fineweb-code-corpus`** — NO `HuggingFaceTB/stack-edu`) MUST have its exact permissive license verified & logged before `M02` sharding (8-core Modal CPU job `~$0.05` direct to Modal Volume). Residual toxicity and English-centric caveats are disclosed verbatim in the model card.
- **Stage 2 Synthetic Distillation Data:** **100% MIT / Apache-2.0 open-weight teachers ONLY** (`DeepSeek-V4.1-Flash-1214` MIT via native hybrid `FP8+FP4` open-weight provider, `temp=1.0`/`top_p=1.0`/`reasoning_effort="low"`). Zero closed-API outputs permitted. Stage 2 base **`openbmb/MiniCPM5-2B-SFT`** (or `MiniCPM5-2B-Midtrain`) Apache-2.0 verified on `github.com/OpenBMB/MiniCPM`.
- **Third-Party Research PDFs:** Kept strictly local (`research/pdfs/` and `research/updates/*/pdfs/` in `.gitignore`)—never redistributed in Git; cite primary URLs only.
- **Reproducibility Standard:** Every published result MUST archive: exact Git commit SHA, `eval/pins.yaml` (`lm-eval` SHA + task YAMLs), seeds, exact token count, exact FLOP formula, GPU model, wall-clock duration, and total USD spend.