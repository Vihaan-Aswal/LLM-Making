# 05 — Experimental Protocol, 4-Axis Evaluation & Hardware Specification

**Version:** `v2.1 (Final Pre-Build Freeze, Dec 17 2026)` · **Status:** LOCKED (`ADR-004`, `ADR-008`, as amended by `ADR-016`–`ADR-018`)  
**Verified Cloud Pricing Date:** Dec 14–17, 2026 (primary **`Modal 1× RTX PRO 6000 Blackwell` = `$3.84/hr` all-in** (`$3.39/hr` GPU + `$0.445/hr` 4 CPU + 32 GiB RAM; `96 GB` GDDR7); fallback comparator **`1× H100 SXM5` = `$4.74/hr` all-in** (`$4.29/hr` GPU + `$0.445/hr`); Starter = `$30/mo` free credits)

---

## 1. Verified Hardware Profile, `D:\`-Safe WSL2 Policy & Gate 0 Probe

### 1.1 Local Target Hardware (ASUS TUF Gaming F15 FX506LI)
| Spec | Verified Measurement (`laptop_probe.py`, Dec 13 2026) | Hard Engineering Constraint |
| :--- | :--- | :--- |
| **OS & Drive Policy** | Windows 11 Pro + WSL2 (`D:\`-only heavy storage policy) | **Python `3.12` via `uv` + PyTorch `2.13–2.15` (`cu130` or `cu128`)** (`sm_75` natively supported; Win Py 3.15.2 lacks ML ecosystem wheels) |
| **CPU & Host RAM** | `8` logical threads · `17.01 GB` total (`8.44 GB` avail) | Add `%UserProfile%\.wslconfig` (`memory=12GB`) so WSL2 unlocks `12 GB` for Host-RAM `Engram` / GGUF |
| **Storage** | `163.2 GB` free SSD | Holds `FineWeb-Edu` shards (`~5 GB`), checkpoints, & Stage 2 GGUFs |
| **GPU & Usable VRAM** | **NVIDIA GeForce GTX 1650 Ti (`sm_75`)**, Driver `610.91`, **`3,793 MiB` free / `4,096 MiB` total** | No Tensor Cores, no native BF16, no FA2/3/4, no NVFP4-KV (`[X05]`, `[X06]`, `[X45]`); hard serving ceiling **`≤ 3.5 GiB`** |
| **PCIe Bus** | **PCIe Gen 3 × 16** (`gen.current=3, width.current=16`) | Full `~12–13 GB/s` link — ideal for `1 KB/tok` async `Engram` Host-RAM prefetch |

### 1.2 Strict `D:\`-Safe Environment Rules (Zero `C:\` Bloat!)
- Pin all toolchains/caches strictly to `D:\`: `UV_INSTALL_DIR=D:\dev\uv`, `UV_CACHE_DIR=D:\dev\uv_cache`, `UV_PYTHON_INSTALL_DIR=D:\dev\python312`, `PIP_CACHE_DIR=D:\dev\pip_cache`.
- **NEVER run blind `wsl --install`** (defaults to `C:\` and forces reboot). Audit `wsl -l -v` + registry `BasePath` first; place/move Ubuntu strictly to `D:\WSL\Ubuntu` (`wsl --export` / `wsl --import`) before installing `3 GB` PyTorch wheels inside WSL2.

### 1.3 Gate 0 Measurements (`[PENDING M00 — SAVE TO logs/gate0_hardware_baseline.txt]`)
1. Live GTX 1650 Ti `2048×2048` GEMM TFLOP/s (`FP32` vs `FP16`).
2. Active `sm_75` PyTorch SDPA backend (`EFFICIENT_ATTENTION` vs `MATH`).
3. Pinned Host-RAM → GPU H2D transfer latency (`12 KB`, `64 KB`, `12 MB`, `64 MB`) + **2-stream async overlap speedup** (comparing WSL2 vs native Win Py3.12 if WSL2 `dxgkrnl` adds high `1 KB` launch latency).
4. Confirmed `≥12 GiB` usable RAM ceiling inside WSL2 (`free -h`).

---

## 2. Stage 1 Experimental Protocol (Gate 1 Pilots + 5 Full Iso-FLOP Arms)

### 2.1 `M06` GPU Throughput & Compile Calibration Gate (`~$0.30` Before Pilots; GPU+CPU+RAM Billing)
Benchmark **`Modal RTX PRO 6000 Blackwell` (`$3.84/hr` all-in, `96 GB`)** vs **`H100 SXM5` (`$4.74/hr` all-in)** with total GPU+CPU+RAM billing. Run 100 steps of compiled `Arm 0` (`111.70M`) on the primary `RTX PRO 6000` to verify:
- Zero `torch.compile` graph breaks, optimal micro-batch × grad-accum at `B_tok = 262,144`, measured MFU (`TFLOP/s`), and projected `$/run` at `$3.84/hr` all-in; lock the `M06` winner (fallback `H100` shifts `Arm 2` to Month 2).
- Benchmark **(a)** shape-batched `bmm` Muon `[N_1, 768, 768]` / `[N_2, 192, 768]` / `[3L, 768, 2048]` / `[2, 768, 512]` vs unbatched loop (100% exact math; mandatory `100%` coverage test) and **(b)** `FlexAttention` `kernel_options={"BACKEND": "FLASH"}` (FA4, `ω=128`) plus optional eager `LigerFusedLinearCrossEntropyLoss` vs compiled `BF16 + FP32` logits (`[U05]` — **NO** `torchao FP8`, **NO** chunked PyTorch `LCE`).

### 2.2 Gate 1: Empirical Pilots (11 Lean × `150M` Tokens = `~$4.18` on `RTX PRO 6000`)
Every pilot runs **`572` steps** (`B_tok = 262,144`, `T=2048`, warmup `30`, stable `456`, final `15%` `(1-sqrt)` cooldown `86` steps; `~0.10 h ≈ $0.38` each @ `$3.84/hr` all-in). Compare strictly at cooldown-finished step `572` (`[P17]`, `[P21]`). **Total = 11 pilots** (`P1–P4`, `P5a–d`, `P6`, `P7a–b`):
1. **`P1–P4` (4 runs — AdamW Coordinate LR Sweep `[P21]`):** `η_max ∈ {6e-4, 1.5e-3, 3e-3, 6e-3}` on Arm 0 Dense (`WD=0.1`). Lock best cooldown BPB as Arm 0 LR.
2. **`P5a–d` (4 runs — Symmetric Split-`Muon + Polar5 + CWD` Sweep):** `η_muon ∈ {1.5e-3, 3e-3, 6e-3, 1.2e-2}` (**symmetric 4-point**; `0.2√max` scaling; best AdamW LR on 1D/emb).
3. **`P6` (1 run — `Polar × NorMuon` Resolution `[P20]`):** `NorMuon + NS5 + CWD` at winning `η_muon` (single `NorMuon` scale rule—no double-scaling!) vs `P5a–d`. Lock winning optimizer in **`ADR-010`**.
4. **`P7a–b` (2 runs — Lean Looped Transition Gate `[P07]`/`[P09]`):** On `Loop-2+4×3+2` (`FlexAttention` `BACKEND="FLASH"` `LPT ω=128`) with winning Muon:
   - `P7a` (`Loop-μP`): `c_branch=1/3`, init `W_O`/`W_down` with `L_unique = 8` (NO double-damping), no `N_rec`.
   - `P7b` (`N_rec`): `N_rec (RMSNorm)` between loops, `c_branch=1.0`.
   - Verify zero spikes, `O(1)` activation norms across `t=1..3`, non-zero `∂L/∂C⁽¹⁾` gradients, and `RTX PRO 6000` wall-clock parity → lock single winner in **`ADR-011`**. (`HelixLoop` `2612.24497` conditional bonus ONLY if both lag Dense by `>0.015` BPB.)

### 2.3 Full Stage 1 Iso-FLOP Matrix (`2.5001B` Fresh Tokens = `9,537` Steps, Exact FLOPs Verified)
*(Exact FLOPs include `T=2048`/`T=8192` causal attention + tied `16K` LM-head. Costs budgeted at verified Dec 2026 Modal `1× RTX PRO 6000 Blackwell` **`$3.84/hr` all-in** (GPU+CPU+RAM) @ `350 TFLOP/s` effective compiled throughput; `H100` fallback `$4.74/hr` all-in. `RoPE θ=100,000` from step `0`; `ω=128` `BACKEND="FLASH"`.)*

| Arm | Run Tag | Exact Train FLOPs | Ratio vs Dense | Modal Free Month | Est. Time & Cost (`$3.84/hr` all-in) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Infra** | `M02` CPU sharding (`~$0.05`) + `M03` dry-run + `M06` MFU gate | — | — | Month 1 (Free) | `M02/M03/M06 $0.50` total |
| **Pilots** | `s1_pilots_lean11` (`11 × 150M` tok) | — | — | Month 1 (Free) | `~1.09 h` (`~$4.18`) |
| **Arm 0** | `s1_arm0_dense_adamw` (`111.70M` Tuned AdamW) | `2.194 EFLOPs` | `1.0000×` | Month 1 (Free) | `1.74 h` (`~$6.68`) |
| **Arm 1** | `s1_arm1_dense_muon` (`111.70M` Split Muon) | `2.194 EFLOPs` | `1.0000×` | Month 1 (Free) | `1.78 h` (`~$6.84`) |
| **Arm 2** | `s1_arm2_loop_lpt` (`62.14M`, `ω=128`, `BACKEND="FLASH"`) | `2.218 EFLOPs` | **`1.0108×`** | Month 1 (Free) | `1.82 h` (`~$6.99`) |
| **Arm 3** | `s1_arm3_dense_engram` (`112.49M` GPU incl. `+0.79M` Engram proj + `134.26M` Host-RAM Engram) | `2.206 EFLOPs` | **`1.0054×`** | Month 2 (Free) | `1.80 h` (`~$6.91`) |
| **Arm 4** | `s1_arm4_hero_dualspine` (`62.93M` GPU incl. `+0.79M` Engram proj + `134.26M` Host-RAM Engram) | `2.230 EFLOPs` | **`1.0162×`** | Month 2 (Free) | `1.86 h` (`~$7.14`) |

- **Month 1 Free Modal All-In:** **`~$25.19 / $30.00`** (`M02/M03/M06 $0.50` + 11 pilots `$4.18` + Arms 0,1,2 `$20.51`; `$0` cash). *H100 fallback (`$4.74/hr` all-in): shift `Arm 2` to Month 2 → Month 1 `~$22.34`, Month 2 `~$26.15` (still `$0` cash).*
- **Month 2 Free Modal All-In:** **`~$14.05 / $30.00`** (`$0` cash; `~$15.95` rollover → Stage 2!).
- **Kaggle Note:** Free `20 hrs/wk` `TPU v5e-8` is strictly an **optional post-v1.0 `10B`-tok bonus** (NEVER a Sprint-1 JAX/XLA detour).
- **Cloud Guardrails:** Persist `TORCHINDUCTOR_CACHE_DIR` on Modal Volume; rolling checkpoints every `1,500` steps + mandatory step `8,106` (`85%` pre-cooldown) + final step `9,537` + CPU Tail-EMA shadow weights; auto-abort watchdog on `NaN`, `>20` consecutive clipped spikes, or hard per-job USD cap.

---

## 3. Pinned 4-Axis Stage 1 Evaluation & `[P38]` Quantization Audit (`[B16]`, `[P13]`, `[P09]`, `[P38]`)

Freeze `eval/pins.yaml` (`lm-evaluation-harness` exact Git SHA, resolved task YAMLs, fixed seed `0,1234,1234,1234`) BEFORE scoring any arm. Evaluate **both** raw step `9,537` weights and CPU Tail-EMA weights on held-out BPB; run the full 4-axis suite on the verified winner.

### 3.1 Axis 1 — Capability & Open-Gap Diagnostic Suites (Low-Variance Primaries First)
**Primary (low-variance continuous) metrics (decision-driving):** multi-domain held-out **Bits-Per-Byte (`BPB`)**, **`LAMBADA` PPL**, **`HellaSwag`**, **`2K–8K` Needle Recall**, **`PopQA`/entity log-prob**, **synthetic manipulation**, plus `$0` **`α_t = 0` Engram-Unplug Ablation** on trained `Arm 3` & `Arm 4`.
1. **Tokenizer-Independent Primary Signal:** Held-out `FineWeb-Edu` (`25M` tok) **BPB** (multi-domain) + **`LAMBADA` OpenAI & Standard PPL** (`[P13]` structural detector).
2. **Pinned MC (chance-corrected `S_adj = clip((S − chance)/(1 − chance), 0, 1)`):** `HellaSwag` is PRIMARY (above). **Appendix-only (noisy small-`N` MC, never decision-driving):** `OpenBookQA`, `WinoGrande`, `PIQA`, `ARC-C` (+ `arc_easy`/`sciq`/`boolq` logged for completeness). *(Raw MMLU/IFEval excluded as floor-noisy at `112M` `[P14]` T33.)*
3. **Custom Open-Gap Probes:**
   - **`2K–8K` Needle-in-a-Haystack / Associative Key-Value Copy Probe (`[P09]` Blind Spot):** `200` synthetic prompts at `L ∈ {512, 1024, 2048, 4096, 8192}` testing exact retrieval across distances `> ω = 128` (validating both `LPT` shared `C⁽¹⁾` and stable-phase final-`5%` `T=8192` extension @ `θ=100,000` from step `0`!).
   - **Factual Entity vs. Algorithmic Manipulation Split (`[P02]`/`[P05]` Thesis Test):** `PopQA`/entity log-prob + static factual subsets vs. synthetic multi-step manipulation (string reversal, 2-digit modular arithmetic, bracket matching)—directly testing whether **Arm 2** lifts manipulation, **Arm 3** lifts factuals, and **Arm 4 (Hero)** wins BOTH!
   - **`$0` `α_t = 0` Engram-Unplug Ablation:** Re-evaluate trained `Arm 3` & `Arm 4` with `α_t` forced to `0` (no extra training) to isolate the Engram contribution on BPB/PopQA/manipulation.

### 3.2 Axes 2–4 — Live `GTX 1650 Ti (sm_75)` Memory, PCIe, Speed & `[P38]` Quantization Audit
Run `scripts/profile_sm75.py` locally (`--batch_size 1`, NEVER `auto` `[B16]`; log GPU clock & temp with cooldown pauses between runs to prevent ASUS TUF thermal-throttling bias; median of 3 runs) on EVERY Arm `0..4`:
- **Honest Params:** Report `GPU_Active`, `GPU_Total`, and `Host_RAM_Offloaded` separately.
- **Empirical VRAM & KV Slope:** Measure `V_peak(L) = max(torch.cuda.max_memory_allocated(), nvidia_smi_used)` at `L ∈ {512, 2048, 4096, 8192}` and empirical `KV_B/tok = (V_peak(L2) − V_peak(L1)) / (L2 − L1)` vs. analytic slope (`12,288` vs **`6,144 B/tok`**; total avg @4K `48.0 MiB` vs **`24.75 MiB` (`6,336 B/tok`)**).
- **Live `Engram` PCIe Overlap (Arms 3 & 4):** Measure `serial_ms` vs. `2-stream_overlapped_ms` at prefill and batch-1 decode, plus FP16 (`256.09 MiB`) vs. INT8 (`128.04 MiB`) Host-RAM table quality/latency delta. **Add Pinned UVA Zero-Copy `<10 µs` latency test** (Triton/CUDA gather kernel on Stream 1 vs Python `cudaMemcpyAsync` baseline) + **`GateRQ` 1-bit VRAM/recall eval** (`~16.8 MiB` sign-plane @ `M10`/`M12`).
- **Live Batch-1 Throughput:** `512` prompt + `256` greedy decode → `TTFT (ms)` and `decode tok/s` (FP16 & INT4).
- **Mandatory `[P38]` Looped Quantization Audit (Arms 0, 2, 4):** Compare **INT4 (`g128`) RTN** vs. **1-step GPTQ (`H_0`)** vs. **`Trajectory-GPTQ` (`H_deploy = Σ_{t=1}^3 H_t`, `1%` damping, `128 × 2048` val calibration)** on `BPB`, `LAMBADA PPL`, and Needle Recall + run `[P38]` **Settling Audit** (`||z_{t+1} − z_t||` across `t=1..6` on `256` val prompts, confirming `ρ < 1` and zero Feedback Exposure). Deployment quant uses **pure-PyTorch fake-quant INT4 `g128` `Trajectory-GPTQ` + 50-line Triton W4A16 GEMV / GGUF on `sm_75`** — **NO `Marlin`** (`sm_80+` only, invalid on `sm_75`).