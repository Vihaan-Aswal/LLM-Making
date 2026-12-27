# 08 — Master Build Roadmap, Acceptance Gates & AI Agent Rules (`AGENTS.md`)

**Version:** `v2.1 (Final Pre-Build Freeze, Dec 17 2026)` · **Status:** LOCKED (ADR-001–ADR-023)  
**Scope:** Locked Repo Tree, End-to-End Sequenced Deliverables (`M00`–`M22`), Open Decisions, Acceptance Criteria, Honest Blind-Spot Register, Learn-Before-Build Rhythm, and Strict `AGENTS.md` Operating Rules.

---

## 1. Repository Layout (Locked `v2.1`)

```text
<PROJECT_NAME>/
├── README.md
├── LICENSE                                  # Apache-2.0 verbatim
├── .gitignore                               # Ignores research/**/pdfs/, shards/, checkpoints/, .venv*/
├── AGENTS.md                                # Pointer to §5 of this document
├── pyproject.toml                           # uv-managed Python 3.12 dependencies
├── docs/
│   ├── 01_PROJECT_CHARTER.md
│   ├── 02_CHANGE_CONTROL_AND_ADRS.md
│   ├── 03_RESEARCH_TRACEABILITY.md
│   ├── 04_STAGE1_ARCHITECTURE_SPEC.md
│   ├── 05_EXPERIMENTS_EVAL_AND_HARDWARE.md
│   ├── 06_STAGE2_DATA_SKILLS_AND_FUNNEL.md
│   ├── 07_STAGE2_RL_QUANT_AND_SERVING.md
│   ├── 08_ROADMAP_AND_AGENT_RULES.md
│   ├── 09_V1_5_AND_FUTURE_BACKLOG.md        # Post-v1.0 v1.5 candidate backlog (read ONLY after M15)
│   └── evolutions/                          # Reserved strictly for post-build monthly EVOLUTION_YYYY-MM.md
├── research/
│   ├── 100_COMPLETE_TECHNICAL_COMPENDIUM.md # 54 audited core dossiers (Dec 13, 2026)
│   ├── updates/2026-12-hotfix/              # 6 audited hotfix dossiers U01–U06 (Dec 14, 2026)
│   ├── prompts/                             # 01–03 monthly evolution prompts
│   ├── papers/ & blogs_and_repos/           # Raw audited .md dossiers
│   └── manifest.json & 01_TRIAGE_LOG.md
├── skills/                                  # Layer-2 Progressive Disclosure SKILL.md cards (<=300 tok each)
├── configs/                                 # Declarative YAML configs (pilots, arms 0–4, stage 2)
├── eval/
│   ├── pins.yaml                            # Frozen lm-eval Git SHA, resolved task YAMLs, fixed seeds
│   └── chat_template.jinja                  # Single frozen chat/tool template shared across SFT/RL/eval/serving
├── src/
│   ├── data/                                # BPE regex tokenizer, uint16 sharding, doc-mask loader, canon table
│   ├── model/                               # Dense, Loop-LPT (FlexAttn BACKEND="FLASH" ω=128 + P7a–b), Contiguous Engram
│   ├── optim/                               # Shape-batched bmm Split-Muon+Polar5+CWD, NorMuon, WSD, Tail-EMA
│   ├── train/                               # Stage 1 trainer, Modal orchestration, checkpointing, watchdogs
│   ├── eval/                                # BPB, lm-eval adapter, 2K–8K Recall, Factual/Reason, sm_75 profiler
│   ├── quant/                               # RTN, 1-step GPTQ, Trajectory-GPTQ, Settling Audit (P38)
│   └── stage2/                              # 5 Atomic Tools, bwrap/nsjail sandbox/grading, 5-Stage Funnel, TIR RL, export
├── tests/                                   # Mandatory local unit tests (100% pass gate before ANY cloud run)
└── logs/                                    # Gate 0 hardware logs, pilot results, 4-axis scorecards
```

---

## 2. Complete Sequenced Milestone Plan (`M00` – `M22`)

*(Strictly **WHAT** is built, in **WHAT** sequence, **WHAT** must be decided/figured out, and **EXACT ACCEPTANCE CRITERIA**.)*

#### 4-Sprint Lean Execution Overlay (Fast Rhythm Over `M00`–`M22` Gates)

| Sprint | Milestones | Lean Exit Gate |
| :---: | :--- | :--- |
| **SPRINT 1 — Foundations & Dense Baseline** | `M00`–`M07` | Local gates green; Modal CPU sharding `~$0.05`; `M06` locks `RTX PRO 6000` (`$3.84/hr` all-in) vs `H100` (`$4.74/hr`) + FA4; 9 pilots (`P1–P4`+`P5a–d`+`P6`) → `ADR-010`; Arms 0–1 done |
| **SPRINT 2 — Novel Arms, Quant & Stage-1 Release** | `M08`–`M15` | `ω=128` `BACKEND="FLASH"` `P7a–b` → `ADR-011` Arm 2 (Month 1 `~$25.19`); Pinned UVA + `GateRQ` Arms 3–4 + `α_t=0` unplug (Month 2 `~$14.05`); INT4 audit; `v1.0-stage1` |
| **SPRINT 3 — Stage-2 Data Factory & SFT** | `M16`–`M19` | Start `MiniCPM5-2B-SFT` (`MiniCPM5-2B` north-star); `SWE-smith`/`R2E-Gym` + `bwrap`/`nsjail` + git scrub; `DeepSeek-1214` hybrid `FP8+FP4` `temp=1.0`/`reasoning_effort="low"`; 5-Stage Funnel + brief SFT |
| **SPRINT 4 — RL, Serving & Final Release** | `M20`–`M22` | `verl`/`TRL`+`faircast` `SDPO`+`Dr. GRPO`+Gated `ALP`; `llama.cpp` `--min-p 0.0` + `MiniCPM5-2B-DSpark`; `v2.1-stage2` Apache-2.0 release |

### PHASE A — Environment, Governance & Data Infrastructure (`$0`)

| ID | Milestone (What) | Must Decide / Figure Out | Acceptance Criteria (Done = This Works) |
| :--- | :--- | :--- | :--- |
| **`M00`** | **Local `D:\`-Safe WSL2 / Py 3.12 Setup & Gate 0 Hardware Probe** | Exact PyTorch CUDA wheel (`cu130` vs `cu128` on Driver `610.91`); confirm WSL2 `.vhdx` drive letter (`D:\WSL\Ubuntu`, never `C:\` bloat!) & `.wslconfig` (`memory=12GB`); whether WSL2 `dxgkrnl` adds high latency to `1 KB` async PCIe copies vs native Win Py3.12; exact `sm_75` SDPA backend. | `uv` + Py 3.12 + PyTorch CUDA sees GTX 1650 Ti (`sm_75`) cleanly with `0` heavy caches on `C:\`; Apache-2.0 `LICENSE` + `.gitignore` + `docs/01–08` committed; `logs/gate0_hardware_baseline.txt` records FP16/FP32 TFLOPs, SDPA backend, and 2-stream PCIe overlap numbers. |
| **`M01`** | **Custom `16,384` BPE Tokenizer (Code/Digit Regex) & `Engram` Canon Audit** | Exact Llama-3/Qwen-style pre-tokenization regex (`\p{N}{1,3}` digit chunks + Python multi-space indents); train vs disjoint val `FineWeb-Edu` Parquet boundary; code-symbol collision rate under whitespace-preserving `NFKC + lower` canonicalization (preserve leading Python indents; log case-collision rate). | Frozen `tokenizer.json` + SHA-256 committed; `V = 16,384` exact; 100% lossless round-trip on English, arithmetic, and Python/Bash samples; bytes/token & `logs/engram_canon_audit.json` logged. |
| **`M02`** | **Pre-Tokenized Shards, Legal Annealing Slices & `2K→8K` Doc-Masked Loader** | Verbatim permissive license check on final-15% annealing slices (`FineMath-4+`, `Cosmopedia-v2`, `common-pile/stackv2_edu_filtered`/`opc-fineweb-code-corpus` direct-text — **NO `ClimbMix`!**); shard sizing (`~100M` tok ≈ `200 MB` = `~5 GB` total); exact resumable step/shard pointer; packing for `T=2048` + stable-phase final-5% `T=8192` (`RoPE θ=100,000` from step `0`); shards via 8-core Modal CPU job (`~$0.05`) direct to Modal Volume. | `2.5001B` train + disjoint `25M` val `uint16` shards verified (`0` doc overlap); verbatim license proof archived; unit test proves zero cross-`<|eos|>` attention AND RoPE `pos_id` resets to `0` per document; resuming at step `k` yields bit-identical batch `k+1`. |
| **`M03`** | **Config System, Metrics Logging & Modal Cloud Infrastructure** | Modal image pins (`torch 2.13+`/`triton`/`FlexAttention`); persistent Volume layout (`5 GB` shards + `TORCHINDUCTOR_CACHE_DIR`); checkpoint retention (rolling + step `8,106` pre-cooldown + final `9,537` + CPU Tail-EMA); NaN/spike/USD kill-switch. | Shards mounted on Modal Volume; **2-minute (`~$0.15`) dry-run on 1× Modal `RTX PRO 6000` (`$3.84/hr` all-in)** reads shards, runs 50 steps, saves full state (model + optim + sched + RNG + dataloader), exits, resumes cleanly, and syncs JSONL logs locally. |

### PHASE B — Stage 1 Fundamental Baseline & Optimizer Verification (`Month 1 Free Modal`)

| ID | Milestone (What) | Must Decide / Figure Out | Acceptance Criteria (Done = This Works) |
| :--- | :--- | :--- | :--- |
| **`M04`** | **Pure-PyTorch Dense Backbone (`Arm 0`) & KV-Cache** | Confirm `n_kv = 3` (`12Q/3KV`) works cleanly with `SDPA`, `FlexAttention`, and `torch.compile` (else ADR to `n_kv = 4`); exact KV-cache tensor layout; no `P8a`/`P8b` hooks in core (CUT to post-v1.0 backlog, ADR-016). | Exact dense param count = `111,700,736`; zero fused QKV or SwiGLU gate/up tensors; `BF16 + torch.compile + FP32` CE logits verified (no chunked PyTorch LCE); incremental KV-cache matches parallel forward within `1e-4` (FP32); toy `12M` model overfits 1 batch to CE `< 0.05` on GTX 1650 Ti. |
| **`M05`** | **Shape-Batched `bmm` Split-`Muon + Polar5 + CWD`, `NorMuon`, `WSD` & Tail-EMA** | Exact 4-group shape-batched `bmm` (`[N_1, 768, 768]`, `[N_2, 192, 768]`, `[3L, 768, 2048]`, `[2, 768, 512]`) + `100%` bmm-coverage test inside `@torch.compile`; `NorMuon` pilot variant without double-scaling; grad-accum interaction with Muon momentum; CPU Tail-EMA shadow sync frequency (`every 20 steps`). | Param router partitions `100%` of params disjointly (`wte WD=0`, split 2D hidden → Muon, norms → AdamW `WD=0.1`, `Conv1D` → AdamW `WD=0` (no `ResFormer`/`Headwise` params in core)); `Polar5` matches `[P19]` Table A Step 1 in BF16 w/ FP32 norm; `CWD` masks `O·W > 0`; `WSD` hits exact `η` at `0, 300, 8106, 9537`; toy `12M` Muon converges locally. |
| **`M06`** | **`RTX PRO 6000` vs `H100` MFU, Compile & All-In Cost Calibration Gate (`~$0.30`)** | Optimal micro-batch × grad-accum at `B_tok = 262,144`; confirm zero `torch.compile` graph breaks; benchmark shape-batched `bmm` Muon vs loop & `FlexAttention` `BACKEND="FLASH"` (FA4) & optional eager `LigerFusedLinearCrossEntropyLoss` vs compiled FP32 CE (`[U05]` — **NO** `torchao FP8`). | 100-step `RTX PRO 6000` run (+ `H100` comparator) logs real tok/s, achieved TFLOP/s (MFU%), peak VRAM, and verified `$/run` at `$3.84/hr` all-in (GPU+CPU+RAM; `H100` `$4.74/hr` all-in)—confirming Month 1 stays safely inside `$30` free credit before launching pilots. |
| **`M07`** | **Gate 1 Pilots (`P1–P4` + `P5a–d` + `P6` = 9) + Full `Arm 0` & `Arm 1`** | Optimal cooldown AdamW LR (`P1–P4` `{6e-4, 1.5e-3, 3e-3, 6e-3}`) & symmetric Muon LR (`P5a–d` `{1.5e-3, 3e-3, 6e-3, 1.2e-2}`); `Polar5` vs `NorMuon + NS5 + CWD` winner (`P6`); `P8a`/`P8b` CUT to backlog (no promotion gate). | **`ADR-010`** locked from pilot evidence; full `9,537`-step **`Arm 0`** and **`Arm 1`** finish cleanly (incl. stable-phase final-5% `T=8192` + `50/50` cooldown + CPU Tail-EMA); step-`8,106` & final checkpoints saved; held-out `BPB` & `LAMBADA PPL` logged for both. |

### PHASE C — Stage 1 Novel Arms (`Loop-LPT`, `Host-RAM Engram`, `Hero`) & Quantization (`Month 1–2 Free Modal`)

| ID | Milestone (What) | Must Decide / Figure Out | Acceptance Criteria (Done = This Works) |
| :--- | :--- | :--- | :--- |
| **`M08`** | **Shared-Memory Looped Core (`Loop-2+4×3+2`, `FlexAttn LPT ω=128` `BACKEND="FLASH"`, `P7a–b`)** | Exact `FlexAttention` `BlockMask` over `concat([C⁽¹⁾, C⁽ᵗ⁾])` with doc boundaries + GQA + deterministic CUDA backward; ring-buffer eviction for decode `T > 128`; clean switches for lean `P7a–b` only (`Loop-μP` `c=1/3` `L_unique=8` vs `N_rec` `c=1.0`); `max(0, i − 127) ≤ j ≤ i` window + `∂L/∂C⁽¹⁾` grad-norm monitor. | Stored GPU params = `62.14M`; unit test proves **non-zero `∂L/∂C⁽¹⁾`** from loops 2 & 3 (`[P09]` guard); zero non-residual adapters (`[P38]` guard); ring-buffer incremental decode matches parallel forward within `1e-3` (FP32); folded `c_branch` weights match unfolded output; `RTX PRO 6000` FLOP ratio verified `1.0108×` Dense (`2.218 EFLOPs`, Arm 2). |
| **`M09`** | **Gate 1 Loop Pilots (`P7a–b`) + Full `Arm 2` (`Loop-LPT`)** | Resolve lean `Loop-μP (c=1/3, L_unique=8)` vs `N_rec (c=1.0)` under Muon on BPB, `O(1)` activation norms across `t=1..3`, `∂L/∂C⁽¹⁾` health, and `RTX PRO 6000` wall-clock (fallback `R=2` via ADR if `R=3` unstable; `HelixLoop` bonus ONLY if both lag Dense `>0.015` BPB). | **`ADR-011`** locked from `P7a–b`; full `9,537`-step **`Arm 2`** completes cleanly (Month 1 total `~$25.19 / $30.00` free, `$0` cash); checkpoints, `BPB`, & `LAMBADA PPL` logged. |
| **`M10`** | **Layer-2 Contiguous `Engram` (`RTX PRO 6000` HBM Train + Laptop Pinned UVA Zero-Copy Infer)** | Fast CPU n-gram hashing path for decode/prefill; WSL2 vs native Win `1 KB` async H2D latency (from `M00`); FP16 (`256.09 MiB`) vs INT8 (`128.04 MiB`) Host-RAM table precision delta. | Flat `4,195,708×32` (`134.26M`) table verified; unit tests prove zero cross-`<|eos|>` hash or Conv1D bleed, exact `AdamW 5×LR / WD=0` group, step-0 Conv1D identity, `RTX PRO 6000` HBM train path (`~2.15 GB`), **`GateRQ` 1-bit sign-plane** (`~16.8 MiB` VRAM + Host-RAM bit-plane) eval hooks, and bit-exact parity with GTX 1650 Ti **Pinned UVA Zero-Copy (`<10 µs`)** gather. |
| **`M11`** | **Full `Arm 3` (`Dense + Engram`) & `Arm 4` (`Hero`)** | Monitor `α_t` gate variance (no collapse to `0`/`1`) & hash-slot hit histogram; whitespace-preserving canon audit (leading Python indents preserved, case-collision rate logged). | **`Arm 3`** (`2.206 EFLOPs`), **`Arm 4 (Hero)`** (`2.230 EFLOPs`) finish step `9,537` cleanly on Month 2 free Modal (`~$14.05 / $30.00` = `$0` cash; `~$15.95` rollover); `$0` `α_t = 0` unplug ablation logged; `BPB` & `LAMBADA PPL` logged. (`Arm 4b` CUT — backlog.) |
| **`M12`** | **`[P38]` Looped Quantization Audit (`Trajectory-GPTQ` vs 1-Step GPTQ + Settling)** | Calibration subset (`128 × 2048` val), `1%` damping, and real INT4 execution on GTX 1650 Ti via pure-PyTorch fake-quant INT4 `g128` + 50-line Triton W4A16 GEMV / GGUF (**NO `Marlin`** — `sm_75`-incompatible). | INT4 (`g128`) RTN, 1-step GPTQ, and `Trajectory-GPTQ` (`H_deploy=Σ_t H_t`) built for Arms `0, 2, 4`; `BPB` / `LAMBADA` / Recall comparison table + 256-sample Settling Audit (`t=1..6`) logged. |

### PHASE D — Stage 1 Pinned Evaluation, Live `sm_75` Profiling & Public Release (`$0`)

| ID | Milestone (What) | Must Decide / Figure Out | Acceptance Criteria (Done = This Works) |
| :--- | :--- | :--- | :--- |
| **`M13`** | **`lm-eval` Custom Adapter, Pinned Suite & `2K–8K` Open-Gap Probes** | Exact `lm-eval` Git SHA + Python 3.12 compatibility; custom `LM` wrapper handling BPE BOS/padding + `LPT` ring cache + Host-RAM `Engram`; synthetic probe difficulty calibration (non-floor at `112M`). | `eval/pins.yaml` frozen; raw step-`9,537` vs CPU Tail-EMA compared; all 5 arms (`0..4`) + quantized checkpoints scored on LOW-VARIANCE PRIMARIES (multi-domain `BPB`, `LAMBADA PPL`, `HellaSwag`, `2K–8K` Needle/Copy Recall, `PopQA` log-prob, manipulation, `$0` `α_t = 0` unplug); noisy small-`N` MC (`OpenBookQA`/`WinoGrande`/`PIQA`/`ARC-C`) Appendix-only. |
| **`M14`** | **Live `GTX 1650 Ti (sm_75)` 4-Axis Hardware Profiler** | ASUS TUF thermal-throttling control (log GPU clock/temp, cooldown intervals, median of 3 runs); `--batch_size 1` VRAM & KV-slope measurement script. | `logs/stage1_sm75_profile.json` committed with live `V_peak(L)` @ `{512, 2048, 4096, 8192}`, empirical vs analytic `KV B/tok` (slope `12,288` vs `6,144 B/tok`; @4K `48.0` vs `24.75 MiB`), `Engram` serial vs Pinned UVA Zero-Copy PCIe ms (`<10 µs` test + `GateRQ` VRAM/recall), `TTFT`, and FP16/INT4 batch-1 `tok/s` for every arm. |
| **`M15`** | **Stage 1 Technical Report, Reproducibility Audit & `v1.0` Release (Stage 1→2 Gate)** | Decide whether any post-v1.0 Bonus Arm 5 (`Olmicro` GDN+NoPE) is warranted or proceed straight to Stage 2; formally lock Stage 2 Coding/Terminal domain via **`ADR-012`**. | Publication-grade Stage 1 Report (citing **`NVIDIA Dory 2.0-4B`** `last_loop` KV mismatch, **`Tencent Hy4.1-flash`** `63.5B` Engram + `GateRQ` bottleneck, and **`Polar5` RTN Paradox**; `docs/09` §4) + 4-axis Pareto charts + negative findings published; all weights + tokenizer live on Hugging Face (Apache-2.0); fresh `uv` clone reproduces an eval run cleanly; `v1.0-stage1` tagged; `ADR-012` locked. |

### PHASE E — Stage 2: 4 GB Coding & Terminal Specialist (`Saved $20–$30 + Month 2–3 Free Modal`)

| ID | Milestone (What) | Must Decide / Figure Out | Acceptance Criteria (Done = This Works) |
| :--- | :--- | :--- | :--- |
| **`M16`** | **Stage 2 Base Legal Audit, `sm_75` Runtime Bake-Off & Pre-Train Baseline** | Lock training start **`openbmb/MiniCPM5-2B-SFT`** (or `MiniCPM5-2B-Midtrain`, Apache-2.0 verified on `github.com/OpenBMB/MiniCPM`); unmodified `MiniCPM5-2B` = north-star baseline (NEVER start); `llama.cpp`-first serving (`Q4_K_M` `1.56 GB` + `q8_0` KV + `--min-p 0.0` + `MiniCPM5-2B-DSpark` benchmark) → **`ADR-013`** (`EXL3`/MoE probe CUT). | `ADR-013` locked with verbatim license proof; `SFT` start + `llama.cpp` backend fits `≤ 3.5 GiB` peak VRAM @ `≥ 8K–16K` ctx (`Q4_K_M` `1.45 GiB` → `~2.20 GiB @16K`) on GTX 1650 Ti; north-star `MiniCPM5-2B` baseline + `tok/s` recorded. |
| **`M17`** | **3-Layer Dynamic Tool/Skill Kit, Sandboxed Verifier & Isolated Grading Harness** | Build 5 Atomic Tools (`bash`, `read_file`, `edit_file`, `search_code`, `load_skill`), 5–7 hand-crafted `SKILL.md` cards + `100`-task `with`/`without` A/B eval (no auto-pruning loop in v2.1), zero-network `bwrap`/`nsjail` worker pool in Modal GPU container, AND **separate read-only hidden grading sandbox** (`docs/06` §2–§3). | Verifier grades `500` pass + `500` fail + `20` adversarial/destructive/test-tampering attempts with `100%` containment, `≥ 99%` accuracy, measured `rollouts/sec`, and working `with`/`without` skill A/B eval; `.git` scrub + `git log --all`/`git reflog` block verified. |
| **`M18`** | **5-Stage Data Funnel (`DeepSeek-1214` Hybrid `FP8+FP4`) & Conditional Brief SFT** | Stage 0 on `SWE-smith`+`R2E-Gym`+`SWE-ReBench`+`KodCode`+`~300` CLI (`10-gram` decontam + difficulty pre-filter + abstention) → Stage 1 (`DeepSeek-1214` MIT hybrid `FP8+FP4`, `temp=1.0`/`reasoning_effort="low"`, prefix cache, `bwrap`/`nsjail` + git scrub + **`Pass@2–4` retry amplification**, `ADR-023`) → Stages 2–4 (deterministic hygiene incl. **scope-overreach `git diff` boundary filter & `≤150`-tok trivial-CLI cap**, `ADR-023` + **50-sample human audit**, NO LLM judge); decide `K=75–150` SFT vs direct RL; Lock highest-quality `15%` failover/diversity 2nd teacher live at `M18` per `ADR-022` (`Ling-3.3-flash` MIT #1 vs `Muse-Glimmer-1.5-30B` Apache-2.0 vs conditional `Mistral 5 Flash` vs `MiniMax-M4`/`Kimi K3.2` if open) alongside `85%` `DeepSeek-V4.1-Flash-1214`. | `8K–12K` clean traces (`60/30/10` mix, `≤ 4` turns, `≤ 2,048` tok, `0%` eval leakage) pass human 50-sample read; **unit test proves `loss_mask == 0` on every `system`/`user`/`tool_response` token**; brief SFT ckpt (if run) has `< 2%` trunc/loop rate and Pass@1 ≥ base. |
| **`M19`** | **Stage 2 Multi-Turn TIR RL Precision & Telemetry Engine** | Full-param fit via **`verl`/`TRL` + `andrewgcodes/faircast`** on `RTX PRO 6000` (`96 GB`) alongside rollout sampler; exact **Full `Fair Cast`** SR weight-sync (`θ_t → q_t` + STE); `FP32` LM-head; **`SDPO` (`2601.20802`) + `Dr. GRPO`** (`stderr` self-teacher) + two-sided `CISPO` (`μ=2`) + **`>2×` seq-avg drift mask + 8-rollout `(0,1)` pre-filter + `ρ_j = 0.3q_j + 0.7u_j` difficulty blend** (`ADR-023`) + Zero-Var (skip ONLY `mean==0`) + **Gated `ALP`** (`max(0.2, …)`) + Abstention rewards; live telemetry watchdogs. | 10-step Modal smoke test passes ALL invariants: `hidden |log ρ| ≈ 0.01`, `% weights changed ∈ [2%, 15%]`, zero `NaN`s, unit tests verify zero `/std` or `1/|o_i|` division in `Dr. GRPO` AND `loss_mask == 0` on tool outputs, live logging of `trunc%`, `rep%`, & correct/incorrect lengths. |
| **`M20`** | **Stage 2 RL Runs (`ALP β` Sweep + `SDPO`/`Dr. GRPO` Multi-Turn TIR RL)** | Optimal `ALP β` on accuracy-vs-tokens Pareto curve; joint Coding+CLI RL on `verl`/`TRL`+`faircast` (`SDPO` `stderr` credit, `μ=2`, gated `ALP`) + `[P28]` masking & preflight `Γ` audit + Checkpoint Souping (Same-Origin `MOPD` CUT); final ckpt picked on held-out `Pass@1 + C_verb`. | Final RL checkpoint beats base cleanly on Pass@1, Abstention, AND `C_verb`; `trunc% < 5%`, `rep% < 2%`; 50-sample human audit confirms zero reward hacking / garbage loops; exact inclusive `$` & FLOP ledger logged. |
| **`M21`** | **4 GB Quantization, GBNF Grammar Export & Live `sm_75` Deployment Gate** | Coding/CLI `--imatrix` calibration set; fresh BF16→`Q4_K_M` (`1.56 GB`/`1.45 GiB`, `-ctk/-ctv q8_0` + GBNF + **mandatory `--min-p 0.0`**) `llama.cpp`-only (`EXL3`/`W3 QAT` CUT; **W2 hard-banned retained**); benchmark official `MiniCPM5-2B-DSpark` + `[P36]` SD check (`≥ 1.20×` batch-1 gate). | Quantized specialist fits **`≤ 3.5 GiB` peak VRAM** on GTX 1650 Ti @ `≥ 8K–16K` ctx, retains **`≥ 95%` of BF16 Coding/CLI Pass@1**, enforces `100%` valid tool calls via GBNF, and logs full pinned Stage 2 4-axis scorecard. |
| **`M22`** | **Final Stage 2 Apache-2.0 Release, 1-Command Local CLI & Project Post-Mortem** | Clean 1-command local runner (`llama-cli` / Python CLI w/ 5 Atomic Tools + `load_skill` + GBNF); honest Model Card detailing AA v5.0.2 private-60% gaps, failure modes, and total compute `$` ledger. | External user on any `4 GB` GPU clones repo, pulls `llama.cpp` GGUF (`--min-p 0.0`), reproduces the 4-axis eval table, and runs interactive local Coding/CLI sessions in `< 5` minutes; `v2.1-stage2` tagged under Apache-2.0. |

---

## 3. Honest Blind-Spot & Unknowns Register ("What Could Expand Into Extra Sub-Milestones")

1. **`FlexAttention` + `LPT` BlockMask Edge Cases (`M08`):** Concatenated `[C⁽¹⁾, C⁽ᵗ⁾]` + intra-doc boundaries + `4:1` GQA (`n_kv = 3`) + `torch.compile` + deterministic CUDA backward can hit PyTorch/Triton compiler edge cases—budget for a potential `M08b` kernel-debugging pass.
2. **Modal Upload Bandwidth & Compile-Cache Cold Starts (`M03`/`M06`):** Sharding on Modal CPU (`~$0.05`, direct to Volume — no `5 GB` home upload) and persisting `TORCHINDUCTOR_CACHE_DIR` on the Modal Volume; wasting `$3.84/hr` `RTX PRO 6000` time on cold compiles is the risk to avoid.
3. **WSL2 `dxgkrnl` Micro-Latency & Laptop Thermal Throttling (`M00`/`M10`/`M14`):** WSL2 CUDA virtualization can add `20–80 µs` per tiny `1 KB` `Engram` async copy, and ASUS TUF laptops throttle under sustained heat—may require a small native-Windows Py3.12 inference benchmark check or fixed cooldown waits.
4. **`lm-eval` Non-HF Custom Wrapper Friction (`M13`):** Wrapping a pure-PyTorch model (custom BPE + `LPT` ring buffer + Host-RAM `Engram`) into `lm-eval` log-likelihood and generation APIs routinely surfaces subtle BOS/padding/truncation bugs.
5. **Single-GPU RL Weight-Sync & Sandbox Throughput (`M17`/`M19`):** Orchestrating a `2.5B` trainer + `Fair Cast` SR sync (`verl`/`TRL`+`faircast`) + rollout sampler on 1× `RTX PRO 6000` (`96 GB`) while keeping `bwrap`/`nsjail` `pytest`/Bash grading fast enough not to starve the GPU (`90%` idle!) is real distributed-systems work—expect an `M19b` throughput-tuning pass.
6. **Prompt-Template & Decontamination Traps (`M18`/`M20`):** `2B–3B` models are highly sensitive to chat/tool tokens and stop sequences (`[P32]` Fig. 6); minor Jinja drift can masquerade as RL collapse.
7. **Annealing & Base License Surprises (`M02`/`M16`):** If the `MiniCPM5-2B-SFT` Apache-2.0 verification on `github.com/OpenBMB/MiniCPM` ever lapses or a planned math/code annealing subset carries an NC clause, switching starts/alternate ODC-By slice requires an ADR pass.
8. **Student Schedule & Deep-Learning Pace:** Learning every layer thoroughly alongside college exams means Stage 1 (`M00`–`M15`) realistically takes **6–10 weeks** and Stage 2 (`M16`–`M22`) takes **4–6 weeks**. Never waive a unit test or acceptance gate to rush.

---

## 4. "Learn-Before-Build" Pair-Programming Rhythm
1. **Explain First (5 min):** Before writing any new module in `src/`, review tensor shapes, mathematical intuition, and exact dossier `[ID]` justifying each line.
2. **One Module + One Unit Test at a Time:** Never dump 1,500 lines of untested code in one shot.
3. **Verify Locally for `$0`:** Pass `100%` of `pytest` checks and inspect live norms, loss curves, and `nvidia-smi` memory on the GTX 1650 Ti before touching Modal.

---

## 5. STRICT AI CODING AGENT OPERATING RULES (`AGENTS.md`)

**MANDATORY FOR ANTIGRAVITY / GEMINI / OPENCODE / ANY AI AGENT WORKING IN THIS REPOSITORY:**

1. **Specs Are Law:** Read `docs/02_CHANGE_CONTROL_AND_ADRS.md` and the relevant `docs/04_*`–`07_*` spec BEFORE proposing or editing any file.
2. **Zero Silent Drift:** NEVER silently change any locked parameter (`L=16`, `d=768`, `d_ff=2048`, `12Q/3KV`, `V=16,384` w/ code/digit regex, `25%` Partial RoPE, `ω=128` (`max(0, i − 127) ≤ j ≤ i`) + `BACKEND="FLASH"`, `RoPE θ=100,000` from step `0`, contiguous `Engram 4,195,708×32` / `AdamW 5×LR WD=0`, `Polar5` Table A coeffs, `0.2√max` scaling, `WSD 1-sqrt` + stable-phase `8K` + Tail-EMA, `SDPO + Dr. GRPO`, `CISPO`, `Fair Cast SR+STE`, `FP32` logits, 5 Atomic Tools + `load_skill`). To propose a change, **STOP**, present verified primary-source or controlled empirical proof, and draft an ADR first!
3. **Non-Negotiable Engineering & Legal Invariants (NEVER VIOLATE):**
   - **NEVER** fuse `W_Q, W_K, W_V` or `W_gate, W_up` under Muon (`[P22]` §3.1).
   - **NEVER** route `wte`, `Conv1D`, or `Engram` tables to Muon (`[P02]`, `[P22]`).
   - **NEVER** mix two Muon RMS-scaling conventions (`[P18]`/`[P20]`).
   - **NEVER** `.detach()` `C⁽¹⁾` during `LPT` training (`[P09]` Table 6).
   - **NEVER** add a non-residual loop-entry adapter (`[P38]`).
   - **NEVER** run naive dense `2T` SDPA on Modal `RTX PRO 6000` for `Arm 2`/`Arm 4`—use compiled **`FlexAttention` `BACKEND="FLASH"`** (`ω=128`, `max(0, i − 127) ≤ j ≤ i`) (`docs/04` §3.2).
   - **NEVER** CPU-offload `Engram` backward passes on the `96 GB` Modal `RTX PRO 6000`—keep `E_flat` in GPU HBM during training (`~2.15 GB`) and gather via **Pinned UVA Zero-Copy (`<10 µs`)** Host RAM strictly for `4 GB` inference (`docs/04` §4.1, ADR-018).
   - **NEVER** enable `torchao FP8` training or chunked PyTorch `nn.LinearCrossEntropyLoss` under `torch.compile` without a passing ADR pilot (`[U05]`).
   - **NEVER** use `CC BY-NC` `Nemotron-ClimbMix` (`[U04]`), closed APIs (proprietary `Muse Ember 1.1`, `Gemini API`, `GPT-5.x`, `Claude 4.x`; open-weight Apache-2.0 `Muse-Glimmer-1.5-30B` allowed per `ADR-022`), weak-teacher mixing (`MiMo 27`, `Qwen4-35B 25`), or post-hoc PTQ `INT4` teachers (native hybrid `FP8+FP4` permitted for `DeepSeek-1214`; post-hoc PTQ `INT4`/`Q4_K_M` banned, `ADR-014`/`ADR-019`).
   - **NEVER** compute SFT or RL loss on `system`, `user`, or `tool_response` tokens—assert **`loss_mask == 0`** via unit test (`docs/06` Trap #2)!
   - **NEVER** place hidden grading tests inside the teacher’s sandbox—grade diffs strictly in a **separate read-only container** (`docs/06` Trap #1).
   - **NEVER** dump `> 10` static MCP schemas into the `2B` system prompt (`docs/06` §2).
   - **NEVER** implement half of `Fair Cast` (`[P34]` Table 1), run external OPD (`[P37]`), run privileged OPSD (`[P39]`), or quantize a Coding specialist to `W2` (`[P35]` Table 3).
   - **NEVER** write large caches/PyTorch wheels/WSL2 `.vhdx` disks to `C:\`—enforce strict `D:\`-only storage (`docs/05` §1.2).
   - **NEVER** launch a Modal cloud run until `100%` of local `pytest` unit tests pass on the GTX 1650 Ti.
   - **NEVER** ship Muon without the mandatory unit test asserting `100%` bmm coverage (`[N_1, 768, 768]`, `[N_2, 192, 768]`, `[3L, 768, 2048]`, `[2, 768, 512]`) (ADR-017).
   - **NEVER** use `Marlin` on `sm_75` (`sm_80+` only)—use pure-PyTorch fake-quant INT4 + Triton W4A16 GEMV/GGUF (ADR-018).
   - **NEVER** pull `HuggingFaceTB/stack-edu` from S3—use direct-text `common-pile/stackv2_edu_filtered` / `opc-fineweb-code-corpus` via Modal CPU sharding (ADR-016).
   - **NEVER** run `docker run` inside Modal—grade via `bwrap`/`nsjail` worker pool in the GPU container (ADR-019).
   - **NEVER** skip the mandatory `.git` scrub (strip past base commit + block `git log --all`/`git reflog`) in any sandbox/repo task (ADR-019, Trap #8).
   - **NEVER** skip RL prompts with `mean(r_exec)==1`—skip ONLY `mean(r_exec)==0`—and **NEVER** run ungated `ALP`: use gated `r_shaped = r_exec · max(0.2, …)` (`SDPO`+`Dr. GRPO` on `verl`/`TRL`+`faircast`) (ADR-020).
   - **NEVER** start Stage 2 from `openbmb/MiniCPM5-2B`—start from `openbmb/MiniCPM5-2B-SFT`/`Midtrain`; `MiniCPM5-2B` is the north-star baseline only (ADR-020).
   - **NEVER** serve `sm_75` without mandatory `--min-p 0.0` in `llama.cpp` (`Q4_K_M` + GBNF; benchmark `MiniCPM5-2B-DSpark`) (ADR-021).
   - **NEVER** run monthly research sweeps until `v1.0-stage1` ships—freeze evolution until Stage 1 completion (ADR-016).
4. **Zero Fabricated Metrics:** NEVER state a benchmark score, VRAM number, KV byte count, or tok/s figure unless **actually executed and logged** (or explicitly tagged `ANALYTIC / DERIVED` with formula).
5. **Respect Human Learning:** Write clean, well-typed PyTorch with explicit tensor-shape comments (`# [B, T, 12, 64]`) and explain *why* subtle lines exist—zero opaque framework bloat.
6. **Honest Failure Reporting:** Report failed tests, losing ablation arms, and hardware bottlenecks verbatim—never massage configs silently to hide negative results.