# `CURRENT_STATE.md` — On-Demand Project Snapshot

> Read only the matching section on demand; overwrite sections in-place (never append history) after milestone/config changes.
> Updated: `2026-12-23` | Active HEAD before Wave 1: `987b996f33f949e672d451576df3ab8574532803`

## 1. Active Gates & Repo Snapshot
*When to read: starting a session or checking current test/billing/cloud status.*
- **Gates:** `uv run ruff check src/ tests/ scripts/` & `ruff --select S src/stage2/` clean (`0` errors); `uv run pytest -m "not cloud" -q` (`116 passed`).
- **Modal Month 1 Close:** `Metered Cost: $28.26` (`Ephemeral: $27.99`, `Volumes: $0.27`, `Egress: $0.00`), **`Billed Cost: $0.00`**, **`0` active apps**.
- **Cloud Primary (M06-locked):** `H100 80GB SXM5` (`$4.7356/hr` all-in); `RTX PRO 6000` (`$3.8356/hr`) fallback.
- **Safety:** Never modify `src/train/modal_common.py` (preserves cached image); never run `modal run`/`deploy` without human approval; never commit `OPTIMIZATION_AUDIT.md` or `artifacts/`.

## 2. Stage 1 Locked Configs & ADRs
*When to read: touching Stage 1 training configs, optimizers, or looped transitions.*
- **`ADR-010` (2026-12-22):** Optimizer **`polar5`** (Split-`Muon + Polar5 + CWD`, `0.2√max`), **`adamw_lr=6.0e-4`**, **`muon_lr=1.5e-3`** (`Engram e_flat` → `AdamW 3.0e-3, wd=0.0`).
- **`ADR-011` (2026-12-23):** Looped core = **`P7a Loop-μP`** (`c_branch=1/3`, `L_unique=8` init, foldable via `fold_loop_mup_weights()`).
- **`ADR-012a` (2026-12-20):** 4 pinned direct-text pools (`FineWeb-Edu`, `FineMath-4+`, `Cosmopedia-v2`, `opc-fineweb-code-corpus`), `2,620,010,749` tok on `tiny-llm-lab-data:/shards`.
- **Training Envelope:** `mb_2k=32`, `mb_8k=8`, `precision=bf16`, `attn_backend=flex`, `ckpt_every=3000`, `spike_limit=50`, `spike_multiplier=10.0`, **`FULL_TIMEOUT_S=9000`**, **`max_job_usd=12.5`** (`arm2`–`arm4`; `arm0=9.0`, `arm1=10.5`).
- **Pre-Month 2 Optimizations Landed:** `BlockMask.from_kv_blocks` (`168×` @ `8K`), `return_logits=False`, `ShapeBatchedMuon` (`25.39×` post-`polar5`), `SIGTERM` deferred-flag emergency ckpt, `M14` CPU W4 quant (`-506 MiB`), single-prefill Needle (`max_lp_diff=4.84e-7`, `9/9`).

## 3. Month 1 Results & Month 2 Queue
*When to read: planning Month 2 cloud runs or comparing Arm 0 vs. Arm 1.*
- **`Arm 0` (`Dense AdamW 6e-4`, `111.7M`):** `ema_final val_bpb=0.963579`, `lambada_openai=92.51 / 0.2540`, `Needle=0.9930`, `Factual=0.4100`, `PopQA lp=-14.30/-15.78` (`HF/LT`), `SV eff_rank=345.43`, `M12 RTN ΔBPB=+0.0167 / GPTQ +0.0056`.
- **`Arm 1` (`Dense Polar5 1.5e-3`, `111.7M`):** `ema_final val_bpb=0.940578` (`Δ=-0.023001`), `lambada_openai=64.27 / 0.2808`, `Needle=1.0000`, `Factual=0.3700`, `PopQA lp=-13.77/-16.06` (`HF/LT`), `SV eff_rank=410.68`, `M12 RTN ΔBPB=+0.0325 / GPTQ +0.0057`.
- **`P7a` vs `P7b` (`150M` tok):** `P7a=1.199715` (`max_gn=6.00`, `0` spikes, `rms=[1.28,1.95,2.74]`) vs `P7b=1.200419` (`max_gn=7.58`, `rms=[11.06,3.07,2.57]`).
- **Month 2 Queue (post-`78b90b0`, `P7a–b` done):** Run **`Arm 3` first (`~$8.5–$9.1`)** → budget-gate **`Arm 4 Hero` (`~$10.0–$11.0`)** vs. **`Arm 2` (`~$9.6–$10.5`)**. See `docs/CLOUD_QUEUE.md`.

## 4. Local Eval & `M15` Report Entrypoints
*When to read: running Stage 1 local evaluations or regenerating plots/tables.*
- **Checkpoints (gitignored):** `artifacts/checkpoints/arm0_ema_final.pt`, `artifacts/checkpoints/arm1_ema_final.pt`.
- **Eval JSONs:** `logs/eval/{m12,m13,m14}_arm0_vs_arm1_*.json`, `logs/eval/popqa_arm0_vs_arm1.json`, `logs/eval/sv_spectrum_arm0_vs_arm1.json`.
- **Scripts:** `scripts/eval_stage1.py`, `scripts/audit_quant_m12.py`, `scripts/profile_sm75.py`, `scripts/eval_popqa.py`, `scripts/analyze_sv_spectrum.py`, `scripts/build_m15_report.py`.
- **`M15` Outputs:** `reports/m15/{fig1..fig4}.{png,svg}`, `reports/m15/tables.{md,tex}` (auto-fills `PENDING_MONTH_2`).
- **Local Cache (gitignored):** `artifacts/eval_cache/popqa_1000.jsonl`.

## 5. Stage 2 (`M16`–`M17`) Readiness & Scaffolding
*When to read: working on Stage 2 (`MiniCPM5-2B-SFT`, skills, template, or `bwrap` sandbox).*
- **Status:** `M16` baseline DONE (`logs/stage2/m16_minicpm5_baseline.json`; `llama.cpp b13678` CUDA 12.8 `sm_75`). `SFT Q4_K_M`: `pp512=377.09`, `tg128=83.80 tok/s`, `1,838 MiB`; `2B Q4_K_M`: `pp512=357.45`, `tg128=78.48 tok/s`, `1,831 MiB` (`0` loops). Live **`bwrap` (`M17`) PASS** (`RLIMIT_NPROC` removed pre-`clone()`).
- **`M17` Pre-RL GBNF+`bwrap` Baseline (`logs/stage2/m17_pre_rl_baseline.json`, 24 tasks, `llama-server` warm, `--dev /dev` + causal key order + split `short/long` GBNF bounds):** `SFT`: **`5/24` (`0.2083`)**, `schema=91.67%` (`11/12`, up from `83.33%`), `abstain=0.50`, `1,807 MiB`, `77.1s`. `2B`: **`7/24` (`0.2917`)**, `schema=100.0%` (`11/11`), `abstain=1.00`, `1,799 MiB`, `74.9s` (both `0/11` on `python_debug+bash_posix` due to pre-RL `<|tool_call|>` edit drop).
- **Harness Files:** `src/stage2/{tools,harness,sandbox}.py`, `eval/{tool_calling.gbnf,stage2_bench_tasks.json}`, `scripts/stage2_m17_eval.py`.
- **Locked Rules:** Start from `openbmb/MiniCPM5-2B-SFT`/`Midtrain` (NOT final `MiniCPM5-2B`); `llama.cpp` `--min-p 0.0 -ctk q8_0 -ctv q8_0`; `loss_mask == 0` on non-assistant tokens; `--unshare-all` `bwrap` + `.git` scrub.
