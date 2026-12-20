# 03 — Research Traceability Matrix (60-Study Evidence Backbone)

**Version:** `v2.1 (Final Pre-Build Freeze, Dec 17 2026)`  
**Primary Sources of Truth:**
1. `research/100_COMPLETE_TECHNICAL_COMPENDIUM.md` — `54` unique audited `KEEP` dossiers (`[P01]`–`[P39]`, `[B01]`–`[B17]`) + `REF_ONLY` appendix (`[R02]`–`[R78]`), all Diamond-Auditor `PASS` (Dec 13, 2026).
2. `research/updates/2026-12-hotfix/DELTA_COMPENDIUM_2026-12-hotfix.md` — `6` audited hotfix dossiers (`[U01]`–`[U06]`), all Diamond-Auditor `PASS` (Dec 14, 2026).
3. Live primary verification (Dec 17, 2026): `DeepSeek-V4.1-Flash-1214` official HF model card & Artificial Analysis Intelligence Index v5.0.2 live standings.

Every locked parameter, pilot arm, exclusion, and ban in `docs/04–08` traces verbatim to a row below.

---

## 1. Stage 1 Design Traceability (`111.70M` Dense / `62.14M` Looped + `134.26M` Engram)

| Subsystem | Locked v2.1 Choice | Primary Dossiers | Exact Verified Fact / Rule Imported |
| :--- | :--- | :--- | :--- |
| **Normalization** | Pre-Norm `RMSNorm` (`ε=1e-6`) + per-head-dim `RMS QK-Norm` | `[R02]`, `[B06]`, `[P12]`, `[P13]`, `[B08]` | Un-superseded bedrock; QK-Norm stabilizes attention logits & rescues partial/minimal RoPE spikes (`[P13]` Table 4) |
| **FFN Activation** | `SwiGLU` (`d_ff = 2048 = 8/3·768`, bias-free) | `[R06]`, `[B04]`, `[P09]` | Production default across 2026 tiny models (`ReLU²` noted in `[B06]`/`[U02]`, not default) |
| **Attention & Kernel** | `4:1` GQA (`12Q/3KV`, `d_head=64`); PyTorch `FlexAttention` FA4 **`kernel_options={"BACKEND": "FLASH"}`** on `RTX PRO 6000` (`H100` fallback) / SDPA on `sm_75` | `[B04]`, `[B12]`, `[B03]`, `[R14]`, **FA4 (Mar 2026)** | Cuts dense BF16 KV 4× to `12,288 B/tok`; FA4 `BACKEND="FLASH"` + `BLOCK_SIZE=128` alignment removes tile waste for Arm 2/Arm 4 (`ω=128`); avoids `[B03]` FLA’s unverified `sm_75` kernels & short-seq (`T≤2048`) slowdown |
| **Positional Encoding & Context Extension** | `25%` Partial RoPE (`16/64` rotated); **`RoPE θ = 100,000` FROM STEP `0`**; `T=2048` steps `0..7,629`, **`T=8192` final `5%` of stable plateau @ `1.0× η_max`** (steps `7,629..8,106`), `50/50` `2K/8K` cooldown | `[P13]`, `[B02]`, `[P23]`, `[B04]`, `[P24]` | `[P13]` proves `≥10%` matches full RoPE while NoPE collapses; `25%` avoids `8192` drift (**0 KV savings**); step-0 `θ=100K` + full-LR `8K` leg makes `4K–8K` recall genuinely trained with zero frequency discontinuity |
| **Cut Stage 1 Arch Pilots (Backlog)** | **CUT from core:** `P8a` (`ResFormer`, `+30` scalars, `0` KV) & `P8b` (Headwise `G1`, `+147K = 0.13%`) moved to post-v1.0 backlog (ADR-016) | `[U03]`, `[U06]` | `[U03]` `82M` `−0.034` loss / `468M` `+1.7` pts (ban `SVFormer` at `seq=2048`); `[U06]` Headwise `G1` keeps `88%` gain & cuts M-Act `10.7×` (`1053→98`; ban `+8.45%` elementwise `G1`) — retained as backlog evidence only |
| **Vocabulary & Tokenizer** | Custom `V=16,384` Byte-Level BPE (1–3 digit + Python indent regex), **Weight-Tied**, `WD=0` | `[P15]`, `[B04]`, `[P09]` | `[P15]` repo law puts `100–150M` optimum at `9.8K–14.5K` (`13.9K–17K` overtrained); prevents `98.5M` emb bloat of `128K` vocab at `d=768` |
| **Pretraining Corpus** | `FineWeb-Edu sample-10BT` (`ODC-By v1.0`), `2.5001B` fresh (`R_D=0`) — **BAN `ClimbMix`** | `[B05]`, `[P14]`, `[P16]`, `[U04]` | `[U04]` verified `Nemotron-ClimbMix` is **`CC BY-NC 4.0`** (legally blocked for Apache-2.0); `R_D=0` eliminates `[P16]` repetition penalty; `[P14]` T33 ties DCLM at `412M` |
| **Masking, Schedule & Souping** | Intra-doc causal mask + RoPE reset; `WSD (1-sqrt)` final `15%` + legal math/code/synth anneal (`common-pile/stackv2_edu_filtered` / `opc-fineweb-code-corpus`) + CPU Tail-EMA | `[B04]`, `[P09]`, `[P17]`, `[P14]`, `[B06]` | `[P17]` Table 4 `(1-sqrt)` beats linear/cosine (branched distilled cooldown `Arm 4b` CUT to backlog per ADR-016); Tail-EMA gives free smoothing (`[B06]`, `[P14]`) |
| **Precision & Compile Stack** | **`BF16` compute + `torch.compile` + `FP32` master/logits** — **BAN `torchao FP8` & chunked `LCE`** | `[U05]`, `[P15]` | `[U05]` proved `torchao` is in maintenance mode with zero `d=768` FP8 wins & PyTorch chunked `LCE` **breaks `torch.compile`/Inductor** |
| **Optimizers** | Coordinate-tuned `AdamW` vs. Shape-batched `bmm` Split-`Muon + Polar5 (Table A) + CWD` (pilot vs `NorMuon`) | `[P18]`, `[P19]`, `[P20]`, `[P21]`, `[P22]`, `[B07]`, `[R40]` | `[P21]` (4,281 runs) prevents fake `2×` Muon claims; `[P22]` §3.1 mandatory QKV/gate-up split; `[P19]` beats NS5 at `15` matmuls; `[P20]` `Polar×NorMuon` resolved in Pilot `P6` |
| **Looped Core & KV Sharing** | `Loop-2+4×3+2` (`62.14M`, `L_eff=16`); `FlexAttn` `LPT (ω=128)` **`max(0, i − 127) ≤ j ≤ i`** **`BACKEND="FLASH"`**, **non-detached `C⁽¹⁾`**; zero non-residual adapters; lean `P7a–b` pilot (`Loop-μP` `c=1/3`, `L_unique=8` vs. `N_rec` `c=1.0`) | `[B01]`, `[P07]`, `[P09]`, `[P38]`, `[U01]`, `[U02]`, `HelixLoop` (`2612.24497`) | `[B01]` middle loops beat late `27/28`; analytic KV slope **`6,144 B/tok`** (avg @4K **`6,336 B/tok`**, `24.75 MiB`, `−48.4%`) & detach collapses PPL `12.33→1527` (`[P09]`); `[P38]` bans non-residual adapters; `[U02]` `ARLoop` rejected (`R×` KV + `75.5M` VE); `Loopback` CUT — `HelixLoop` conditional bonus ONLY if `P7a`/`P7b` lag Dense by `>0.015` BPB |
| **Host-RAM Factual Spine** | Layer-2 contiguous `Engram` (`4,195,708×32 = 134.26M`, `n={2,3}`, `K=8` primes), whitespace-preserving canon (`NFKC`, preserve leading Python indents), RMSNorm gate, zero-init doc-safe Conv1D (`w=4,δ=3`), **`AdamW 5×LR, WD=0`**; **`RTX PRO 6000` HBM train / Laptop Pinned UVA Zero-Copy (`<10 µs`) Host-RAM infer** + **`GateRQ` (`2610.35985`) 1-bit sign-plane** | `[P02]`, `[P22]`, **GateRQ** | `[P02]` & `[P22]` Table 7 both confirm Layer 2 optimal; `[P22]` Table 8 proves capacity must be **added** (not traded); `~9,537` hits/slot prevents `[P02]` 40B undertraining; `GateRQ` promoted from `X47` watchlist for Arm 3/Arm 4 quant (`~16.8 MiB` VRAM) |
| **Looped INT4 Audit** | `Trajectory-GPTQ` (`H_deploy = Σ_t H_t`) vs. 1-step GPTQ + Settling Audit | `[P38]` | `[P38]` proved 1-step GPTQ loses to RTN on `5/9` looped models; `Trajectory-GPTQ` recovers `102%` gap on Huginn |

---

## 2. Stage 2 Design Traceability (`0.6B–4B` Coding & Terminal Specialist on `4 GB` VRAM)

| Subsystem | Locked v2.1 Choice | Primary Sources | Exact Verified Fact / Rule Imported |
| :--- | :--- | :--- | :--- |
| **Permissive 4 GB Base (Training Start)** | **`openbmb/MiniCPM5-2B-SFT`** (or `MiniCPM5-2B-Midtrain`, Apache-2.0 verified on `github.com/OpenBMB/MiniCPM`) as RL start; unmodified `MiniCPM5-2B` = north-star baseline; `Olmicro-2.7B-base`/`Aion-2.3B` documented alternates only. `MiniCPM5-15B-A2.5B` MoE probe **CUT** (ADR-021) | `[B08]`, `[B09]`, `[B12]` | `MiniCPM5-2B` is already RL-tuned (NEVER the start); `SFT`/`Midtrain` are correct pre-RL starts; clean permissive weights fitting `≤ 3.5 GiB` VRAM quantized |
| **Excluded Stage 2 Bases** | Hard-ban `LFM3`, `K2-Horizon`, `Nanbeige4.3`, `Gemma4-E2B` | `[P24]`, `[B10]`, `[P03]`, `[P23]` | `LFM3` `lfm1.0` `≥$10M` ban; `K2` `≥32K` tok contract; `Nanbeige4.3` `180 KB/tok` KV; `Gemma4-E2B` `4.70 GB` PLE + heavy serving footprint (`[B14]` serving audit; `EXL3` CUT per ADR-021) |
| **Distillation Teacher & Quant Law** | **`DeepSeek-V4.1-Flash-1214`** (`MIT`, native hybrid **`FP8` dense + `FP4` experts**, off-peak `$0.15/$0.60`; `temp=1.0`, `top_p=1.0`, `reasoning_effort="low"`, prefix caching); ban weak-teacher mixing (`MiMo 27`, `Qwen4-35B 25`), post-hoc PTQ `INT4`/`Q4_K_M` teachers, & closed APIs (`Muse`/`Gemini`) | `[P08]`, `[B02]`, `[P28]`, `[P35]`, `[P39]`, Live Dec 17 AA v5.0.2 & DeepSeek-1214 Card | AA `41`, Coding Agent `49` (tied #1 open!), `Terminal-Bench 4.1: 61.1`, `DeepSWE: 77.2`; native hybrid precision = official MIT release (permit native endpoints; still ban post-hoc PTQ); `MiMo`/`Qwen4-35B` `14–16` AA pts weaker; closed APIs taint Apache-2.0 |
| **Dynamic Skill Kit & 5-Stage Funnel** | **5 Atomic Tools + Progressive `load_skill` + 5–7 hand-crafted `SKILL.md` cards** (`with`/`without` A/B eval; automated pruning loop deferred); **5-Stage Deterministic + Human Funnel** anchored on **`SWE-smith` + `R2E-Gym` (`2504.07164`) + `SWE-ReBench` + `KodCode`** (10-gram decontam, zero-network **`bwrap`/`nsjail`** worker pool, `.git` scrub + block `git log --all`/`git reflog`, read-only hidden grading, `≤4`-turn pruning, `ruff`/`shellcheck`, `loss_mask==0` tool test, 50-sample human read; `Qwen4-35B` judge **CUT**) | `[P14]`, `[P27]`, `[P28]`, `[P32]`, `[P37]`, `[P39]`, **R2E-Gym/SWE-smith** | Prevents test tampering, git-history mining (Trap #8), tool-output hallucination, 12-turn thrashing, MCP KV bloat (`>6K` tok), lucky-pass mismatch, and `[P32]` template drift |
| **Brief SFT & Pre-RL KD Rule** | Brief SFT (`K=75–150` steps); if same-tokenizer white-box pre-RL KD ever used, mandate **Forward-KL / Generalized JSD** | `[P25]`, `[P27]`, `[P28]` | `[P27]` saturation rule & Obs 4.1 (never RLVR-warm before OPD); `[P25]` §5.3 FKL/JSD beats RKL post-RL on `14/20` tasks by preserving Pass@16 diversity |
| **Core Multi-Turn TIR RL Stack** | **`SDPO` (`2601.20802`) + `Dr. GRPO`** (`A=r−mean`, no `/std`, sum/`MAX_TOKENS`) on **`verl`/`TRL` + `faircast`** + two-sided `CISPO` clip (`1−ε_low, 1+ε_high`; `μ=2` mini-batches) + Zero-Var Filter (skip ONLY `mean(r_exec)==0`) + **Full `Fair Cast` (SR + STE)** + **`FP32` LM-head** + **Gated `ALP`** (`r_shaped=r_exec·max(0.2, 1−β·|y|·max(p_solved,1/G))`) + Abstention | `[P29]`, `[P32]`, `[P33]`, `[P34]`, `[P24]`, `[B16]`, **SDPO** | `[P32]` removes `~2×` wrong-answer length bloat; `SDPO` promoted from `R57` (`stderr`-conditioned self-distillation, zero external teacher/gold — distinct from banned `[P39]` privileged-gold OPSD); `[P34]` recovers `99.5%` discarded bf16 updates; gated `[P33]` `ALP` shapes length ONLY on passing rollouts (`0.2` floor) |
| **Consolidation & Distillation Bans** | **BAN** external-teacher OPD & privileged OPSD; Same-Origin `MOPD` **CUT** from v2.1 core (ADR-020); `[P28]` masking & Checkpoint Souping only | `[P37]`, `[P39]`, `[P26]`, `[P28]`, `[B04]`, `[B10]` | `[P37]` external OPD loses per-FLOP & saturates `30,720` tok; `[P39]` privileged OPSD loses to problem-only (`+15.21pp`) — both bans retained; `MOPD` deprioritized to backlog for lean v2.1 scope |
| **4 GB Serving, Quant & Eval** | Local `sm_75` **`llama.cpp`-first** (`Q4_K_M` = **`1.56 GB` (`1.45 GiB`)** + `q8_0` KV + GBNF + **mandatory `--min-p 0.0`**) + benchmark official **`MiniCPM5-2B-DSpark`**; `EXL3`/`W3 QAT` **CUT** (ADR-021); **BAN W2 coding** retained; `[P36]` `≥1.20×` SD gate | `[B14]`, `[B15]`, `[B16]`, `[P35]`, `[P36]` | `Q4_K_M` `1.45 GiB` → `~2.20 GiB @16K` / `~2.55 GiB @32K` / `~2.90 GiB @48K` (`q8_0` KV); `--min-p 0.0` prevents OpenBMB repetition loops; **W2 `LiveCodeBench = 0.00`** ban retained (`[P35]` W3 QAT cut for lean scope); `[P36]` verification dominates `42–95%` |

---

## 3. Dec 14 Hotfix Audit Disposition (`U01`–`U06` Summary)

| ID | Study | Score | Final v2.1 Disposition | Decisive Evidence |
| :---: | :--- | :---: | :--- | :--- |
| **`U01`** | `Loopback Transformer` (`2611.07226`) | `7.0` | **CUT to backlog** (`P7d` removed; replaced conditionally by `HelixLoop` bonus) | `191M` Δ within seed noise (`−0.0047/+0.0011/−0.0064`); `−16%` to `−25%` slower wall-clock at `≤778M`; `0` KV saving — lean `P7a–b` only per ADR-016/017 |
| **`U02`** | `ARLoop` (`2611.05234`) | `8.1` | **Watchlist Only** *(No ADR-005 swap)* | `ARLoop-sw` without VE ties PreNorm (`18.20` vs `18.19`); unshared VE = `75.5M` (`>50%` of `140M`); `R×` KV; no `R` extrapolation |
| **`U03`** | `ResFormer` (`2410.17897`) | `8.0` | **CUT to post-v1.0 backlog** (`P8a` removed; ban `SVFormer` retained) | Exact scale bracket (`82M`–`468M`); `+0–30` params, `0` KV, `−0.034` loss / `+1.7` pts; `SVFormer` loses to GQA2 at `seq=2048` — lean scope per ADR-016 |
| **`U04`** | `NVIDIA ClimbMix` (`2504.13161`) | `4.0` | **HARD REJECT (Corpus)** | **`CC BY-NC 4.0`** + *"research and development only"* (blocks Apache-2.0); pre-tokenized GPT-2; no dedup/decontam stated |
| **`U05`** | `torchao FP8 + Liger + PyTorch LCE` | `4.0` | **HARD REJECT Blind Use** | `torchao` maintenance mode + zero `d=768` evidence; PyTorch chunked `LCE` breaks `torch.compile`/Inductor; `Liger` `8B/A100` |
| **`U06`** | `Gated Attention` (`2505.06708`) | `7.0` | **CUT to post-v1.0 backlog** (`P8b` removed; ban elementwise retained) | Headwise `G1` (`+0.13%` params, `0.15%` FLOPs) keeps `88%` PPL win & cuts M-Act `10.7×`; elementwise (`+8.45%`) breaks budget — lean scope per ADR-016 |
| **`GateRQ`** | `GateRQ` (`arXiv:2610.35985`, Oct 2026) | — | **Adopted (Arm 3/Arm 4 Engram quant)** *(promoted from `X47` watchlist)* | 1-bit GPU sign-plane (`~16.8 MiB` VRAM) + Host-RAM bit-plane eval in `M10`/`M12` (ADR-018) |
| **`SDPO`** | `SDPO` (`arXiv:2601.20802`, Jan 2026) | — | **Adopted (Stage 2 RL hybrid)** *(promoted from `R57`)* | `stderr`-conditioned self-distillation + `Dr. GRPO` (zero external teacher/gold; distinct from banned `[P39]` privileged-gold OPSD) (ADR-020) |
| **`R2E-Gym`** | `R2E-Gym` (`arXiv:2504.07164`) + `SWE-smith`/`SWE-ReBench` | — | **Adopted (Stage 2 open corpora)** | Named open task corpora + `KodCode` + `~300` custom CLI/Abstention; executed via `bwrap`/`nsjail` (ADR-019) |
| **`HelixLoop`** | `HelixLoop` (`arXiv:2612.24497`, Dec 15 2026) | — | **Conditional bonus only** (replaces cut `Loopback`/`U01`) | Optional ONLY if `P7a`/`P7b` lag Dense by `>0.015` BPB; otherwise backlog (ADR-017) |
| **`FA4`** | PyTorch `FlexAttention` FA4 (`BACKEND="FLASH"`, Mar 2026) | — | **Adopted (Arm 2/Arm 4 kernel)** | `BLOCK_SIZE=128` + `ω=128` 1:1 alignment eliminates tile waste; `2.218 EFLOPs` (`1.0108×`) (ADR-017) |

---

## 4. Resolved Cross-Paper Contradictions & Caught Ghost Claims

1. **Muon `2×` Folklore (`[P18]`) vs. `1.1–1.4×` Reality (`[P21]`):** Resolved via `[P21]`’s 4,281-run coordinate-tuning protocol (`ADR-004`).
2. **External OPD (`[P26]`/`[P03]`) vs. Inclusive FLOP Ledger (`[P37]`/`[P39]`):** Resolved via `[P37]` & `[P39]` (`[P26]` omitted a GRPO baseline). Ban external OPD & privileged OPSD; Same-Origin `MOPD` CUT from v2.1 core (ADR-020, backlog).
3. **`Loop-μP` (`[P07]`) vs. `N_rec` (`[P09]`) (vs. cut `Loopback` `[U01]`):** Untested joint interaction → resolved empirically in lean 2-way Pilot `P7a–b` (`ADR-011`); `HelixLoop` (`2612.24497`) conditional bonus only if both lag Dense by `>0.015` BPB.
4. **Elementwise G1 `<2%` Latency Claim (`[U06]` §3.1 vs. Arithmetic):** Derived FLOP share at `d=768` is `~9.5%` (`7.9%` on MoE) — elementwise `G1` banned; Headwise `G1` (`0.15%` FLOPs) itself CUT to post-v1.0 backlog per ADR-016 (backlog evidence only).
5. **Vocab Sizing (`[P15]` `~12K` vs. `[B04]`/`[B08]` `100K–128K`):** Compute-optimal `112M` English regime locks `V=16,384` + tokenizer-independent **BPB** evaluation.
6. **Advantage Normalization (`[P32]` vs. `[P30]`/`[P31]` vs. `[P29]`):** Resolved by adopting unbiased `[P32]` `Dr. GRPO` removal of per-question `/std` & `1/|o|` + local `LR` re-sweep + **gated** `ALP` (`β` shaping only on `r_exec==1`, `0.2` floor; ADR-020) and `SDPO` (`2601.20802`) `stderr` credit.
7. **Purged Ghost Claims (Phase 2 & Hotfix Caught):** `Aion` INT4-ONNX/low-verbosity (`[B09]`), `Granite-4.2` Q6/NVFP4/512K (`[B11]`), `EXL3` `sm_75` FP16-fallback (`[B14]`), `Gemma4` `K=V` `2×` band (`[P23]`), `ClimbMix` Apache re-host tags (`[U04]`), and `PyTorch LCE` compiled chunking (`[U05]`) are purged from all design assumptions.

---

## 5. Open Empirical Gaps (`GAP-1` – `GAP-7`: Our Exact Novel Contributions!)

Zero of the 60 primary studies measured the following—closing them cleanly is the core scientific contribution of `<PROJECT_NAME>`:
- **`GAP-1`:** Live `GTX 1650 Ti (sm_75)` FP16/FP32 TFLOPs, SDPA backend, empirical `V_peak`, `KV B/tok`, and batch-1 `tok/s` for PyTorch and `llama.cpp` (`[B14]`, `[B15]`, `[P36]`; `EXL3` CUT per ADR-021).
- **`GAP-2`:** First open `~112M` accuracy AND real consumer **PCIe Gen3 ×16** Pinned UVA Zero-Copy (`<10 µs`) latency benchmark of Layer-2 Host-RAM `Engram` + `GateRQ` 1-bit eval (`[P02]` tested `27B` on H800 batch 512 only).
- **`GAP-3`:** True **iso-FLOP** comparison of `Shared-Memory LPT (ω=128)` vs. Dense WITH **`2K–8K` Needle-in-a-Haystack / Copy Recall** (`[P09]` omitted both iso-FLOP dense control and recall tasks).
- **`GAP-4`:** First joint test of **Dual-Spine Decoupling** (`62.14M` VRAM Looped Reasoning Spine + `134.26M` Host-RAM Factual Engram Spine) at exact iso-FLOP (`1.0162×` Dense, Arm 4 `2.230 EFLOPs`).
- **`GAP-5`:** Controlled head-to-head of `Loop-μP` (`[P07]`) vs `N_rec` (`[P09]`) under Split-`Muon` (`[P18]`/`[P19]`), plus `Polar5 × NorMuon` (`[P19]`×`[P20]`) additivity at `112M`; `HelixLoop` (`2612.24497`) conditional bonus only if both lag Dense by `>0.015` BPB.
- **`GAP-6` (backlog):** `ResFormer` (`[U03]`) & Headwise `G1` (`[U06]`) behavior at `112M` under `QK-Norm + Partial RoPE + Muon + LPT` — CUT from v2.1 core to post-v1.0 backlog (ADR-016).
- **`GAP-7`:** `[P38]` `Trajectory-GPTQ` vs. 1-step GPTQ INT4 + Settling Audit on a from-scratch residual-only `62M` `LPT` model.