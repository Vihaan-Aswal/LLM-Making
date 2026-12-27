# AGENTS.md — `tiny-llm-lab`

Open-source (Apache-2.0) two-stage Tiny-LLM research & engineering suite:
- **Stage 1:** Pure-PyTorch from-scratch Dual-Spine ablation (`111.7M` Dense vs `62.14M` `Loop-LPT` vs `+134.26M` Host-RAM `Engram` + `GateRQ` + `Trajectory-GPTQ`).
- **Stage 2:** `4 GB`-native Coding & Terminal specialist (`MiniCPM5-2B-SFT` → 5-Tool/Skill funnel → `SDPO + Dr. GRPO + Fair Cast` → `llama.cpp` GGUF/GBNF).

---

## 1. Progressive Spec Routing (Read ONLY What Matches Your Task)

| When Touching | Authoritative Spec |
| :--- | :--- |
| Current state, locked configs, & next entrypoints | `docs/CURRENT_STATE.md` *(read matching section on demand; overwrite in-place)* |
| Locked constants, scope, or proposing any change | `docs/02_CHANGE_CONTROL_AND_ADRS.md` (`ADR-001`–`ADR-023`) |
| `src/data/`, `src/model/`, `src/optim/` (Stage 1) | `docs/04_STAGE1_ARCHITECTURE_SPEC.md` |
| `src/eval/`, `src/quant/`, `src/train/`, Modal configs | `docs/05_EXPERIMENTS_EVAL_AND_HARDWARE.md` |
| `skills/`, `eval/chat_template.jinja`, Stage 2 data/sandbox | `docs/06_STAGE2_DATA_SKILLS_AND_FUNNEL.md` |
| `src/stage2/` RL, quantization, `llama.cpp` serving | `docs/07_STAGE2_RL_QUANT_AND_SERVING.md` |
| Milestones `M00`–`M22` & full canonical `NEVER` list | `docs/08_ROADMAP_AND_AGENT_RULES.md` |
| Post-`v1.0` `v1.5` upgrade backlog *(read ONLY when planning `v1.5`)* | `docs/09_V1_5_AND_FUTURE_BACKLOG.md` |
| Deferred cloud runs, cost caps, & billing unlock | `docs/CLOUD_QUEUE.md` |

---

## 2. Single Active Root, Verified Silicon Facts & Commands

- **Canonical Repo Root:** `/home/vihaan/tiny-llm-lab` (WSL2 Ubuntu 24.04 `ext4`, physically on `D:\WSL\Ubuntu\ext4.vhdx`, `11 GiB` RAM). Do NOT run ML tooling in Windows host Python or write caches/datasets/checkpoints (`UV_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`) to `C:\`.
- **Environment:** Python `3.12` via `uv` in `.venv` (managed in `pyproject.toml` + `uv.lock`; add runtime packages via `uv add` and dev tools via `uv add --dev` so `M15` stays reproducible; `gcc 13.3.0`, `python3.12-dev` (`Python.h`), and `/usr/bin/node v18.19.1` installed in WSL2).
- **Verified Local GPU (`logs/gate0_hardware_baseline.txt`):** `GTX 1650 Ti` (`sm_75`, no Tensor Cores, **`3.451 GB`** usable PyTorch VRAM, PCIe Gen3 ×16 = `12.23 GB/s` bulk / `17.6 µs` per `1 KB` pinned H2D):
  - **Prefer `FP32` as the local `sm_75` default** (`1.69 TFLOP/s` GEMM + `0.617 ms` `EFFICIENT` SDPA). Use **`BF16`** only for VRAM-tight local checks (`1.64 TFLOP/s` GEMM, but `EFFICIENT` SDPA is unsupported so attention falls back to `MATH` at `2.685 ms`). **Avoid `FP16` GEMMs (`0.43 TFLOP/s`, `3.9×` slower than `FP32`).** Zero FA4/Marlin/Tensor-Core assumptions.
  - SDPA (`B=2, Q=12, KV=3 GQA, T=512, D=64, enable_gqa=True`): `FLASH` unsupported on `sm_75`; `FP32` `EFFICIENT` (`0.617 ms`), `FP16` `EFFICIENT` (`1.447 ms`), `BF16` `MATH` only (`2.685 ms`).
  - `torch.compile` (Inductor/Triton, `FP32`): **OK (`max_diff=1.91e-06`)**.
  - Triton Mapped-UVA (`cudaHostAllocMapped`, `1 KB`, `correct=True`): **`median=60.9 µs`, `p95=129.2 µs`, `mean=75.2 µs`** (`3.46×` slower than `17.6 µs` pinned H2D in WSL2 per-iter timed probe; revisit native CUDA / Stream-1 overlap at `M10`).
- **Cloud (`Modal` `H100 80GB` `$4.74/hr` all-in, `M06`-locked primary; `RTX PRO 6000` `96 GB` `$3.84/hr` fallback):** Pretraining, compiled `FlexAttention` `BACKEND="FLASH"`, and Stage 2 RL ONLY. **NEVER launch paid/cloud runs until local `pytest` passes `100%` AND the human approves.**
- **Standard Commands (run from `/home/vihaan/tiny-llm-lab` in WSL2):**
  ```bash
  source "$HOME/.local/bin/env"                  # ensure uv is on PATH in non-login shells
  uv run pytest tests/test_<module>.py -q        # fast targeted test loop
  uv run pytest -m "not cloud" -q                # mandatory local gate before finishing any task
  uv run python scripts/laptop_probe.py          # local GPU/PCIe baseline re-check
  uv run modal app list                          # check active Modal apps (dashboard: modal.com/apps)
  uv run modal app stop <app-name>               # immediate Modal kill-switch
  uv run modal volume ls                         # inspect persistent Modal volumes
  ```
  *(Monitor live spend in `modal.com/apps` + **Usage & Billing**.)*

---

## 3. Coding Style & "Learn-Before-Build" Workflow

1. **Explain Before Coding:** Briefly state tensor shapes, math, and dossier `[ID]` / `ADR-0XX` refs before writing a new module.
2. **Stage 1 Purity:** Write clean, typed pure PyTorch (`src/model/`) with `# [B, T, ...]` shape comments—**NO Hugging Face `AutoModel` wrappers** in Stage 1.
3. **One Module + One Unit Test:** Keep diffs scoped; fix root causes instead of weakening assertions.
4. **Zero Silent Drift:** To alter any locked parameter or architecture rule, **STOP**, show primary-source or empirical evidence, and draft an ADR (`docs/02`) first.
5. **Zero Fabricated Metrics:** Every reported loss, VRAM, KV, or tok/s number must trace to an executed log (`logs/`) or be tagged `ANALYTIC / DERIVED`.
6. **Layman Journal (Append-Only):** At the end of each completed milestone or major decision, append (via shell `>>`, NEVER read it) a brief, self-contained, plain-English entry to `/mnt/d/User-Vihaan/Desktop/tiny-llm-lab-journal.md` covering what was built, why key decisions were made, and what to learn from it.

---

## 4. Non-Negotiable Invariants (High-Impact Footguns ONLY)

- **Stage 1 Core:** `16L`, `d=768`, `d_ff=2048`, `12Q/3KV`, `V=16,384` (code/digit BPE regex), `25%` Partial RoPE (`θ=100,000` from step `0`), `WSD 1-sqrt` + stable-phase `8K` (`steps 7,629..8,106`) + CPU Tail-EMA, `BF16` compute + `torch.compile` + **standard `FP32` CE logits**. NEVER enable `torchao FP8` or chunked `nn.LinearCrossEntropyLoss` under `torch.compile` without a passing ADR pilot (`[U05]`).
- **Split-`Muon` (`Polar5` + `0.2√max` + `CWD`):** NEVER fuse `W_Q/W_K/W_V` or `W_gate/W_up`. NEVER route `wte` (`WD=0`), 1D norms, `Conv1D`, or `Engram` (`AdamW 5×LR, WD=0`) to Muon. Maintain 4 `bmm` groups (incl. `[3L,768,2048]` & `[2,768,512]`) with a `100%` coverage unit test.
- **Looped `LPT (ω=128)` & `[P38]`:** Exact inclusive window `max(0, i-127) <= j <= i`; NEVER `.detach()` `C⁽¹⁾` (assert finite non-zero `∂L/∂C⁽¹⁾`). NEVER add non-residual loop-entry adapters. NEVER run naive dense `2T` SDPA on Modal (use compiled `FlexAttention` `BACKEND="FLASH"`).
- **Host-RAM `Engram` & `sm_75`:** Keep `E_flat` (`4,195,708×32`) in cloud GPU HBM during training (Pinned UVA Zero-Copy + `GateRQ` are for `4 GB` inference only); preserve leading whitespace in canonicalization; use doc-safe `Conv1D`. NEVER use `Marlin` (`sm_80+` only) on `sm_75`.
- **Stage 2 Data, RL & Serving:**
  - Start from **`openbmb/MiniCPM5-2B-SFT` / `Midtrain`** (NEVER the already-RL+OPD-tuned final `openbmb/MiniCPM5-2B`—keep it as eval baseline!).
  - Use **`verl`/`TRL` + `andrewgcodes/faircast`** (`SDPO + Dr. GRPO`, full `Fair Cast` SR+STE, `FP32` LM-head); skip ONLY `mean(r_exec)==0`; gate `ALP` strictly on `r_exec==1` with `0.2` floor.
  - Assert **`loss_mask == 0`** on all `system`/`user`/`tool_response` tokens and zero cross-`<|eos|>` bleed on packed shards.
  - Use `bwrap`/`nsjail` + `.git` history scrub + separate read-only grading container (NEVER `docker run` inside Modal).
  - **Hard Bans:** `CC BY-NC` `Nemotron-ClimbMix`, `HuggingFaceTB/stack-edu` S3 pointers, closed APIs (proprietary `Muse Ember 1.1`/`Gemini`/`GPT`/`Claude`; open-weight Apache-2.0 `Muse-Glimmer-1.5-30B` allowed per `ADR-022`), weak-teacher mixing, post-hoc PTQ `INT4` teachers, external OPD (`[P37]`), privileged-gold OPSD (`[P39]`), `W2` coding quant (`[P35]`), and `>10` static MCP schemas on `4 GB` VRAM.
  - **`llama.cpp` Serving:** Pass **`--min-p 0.0`** specifically for `MiniCPM5-2B` checkpoints to prevent repetition loops; keep peak VRAM `≤ 3.5 GiB`.
- **Modal Cost Bans:** NEVER use `modal.Sandbox` for Stage 1 (`3×` CPU/RAM billing), `region=` pinning (`1.15×–1.75×` multiplier), `modal deploy` for one-off training jobs, or Modal Shared Endpoints / Model APIs (billed from request 1, excluded from Starter `$30` credits).
- **Git Hygiene:** Check `git status` before every commit; NEVER commit `research/pdfs/`, `research/updates/*/pdfs/`, `research/manual_sources/`, `research/digest_parts/`, `.venv/`, datasets, checkpoints, or `.env`/secrets.
