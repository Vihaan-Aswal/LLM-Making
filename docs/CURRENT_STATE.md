# `CURRENT_STATE.md` — On-Demand Project Snapshot

> Read only the matching section on demand; overwrite sections in-place (never append history) after milestone/config changes.
> Updated: `2027-01-01` | Active HEAD before Wave 1: `987b996f33f949e672d451576df3ab8574532803`

## 1. Active Gates & Repo Snapshot
*When to read: starting a session or checking current test/billing/cloud status.*
- **Gates:** `uv run ruff check src/ tests/ scripts/` & `ruff --select S src/stage2/` clean (`0` errors); `uv run pytest -m "not cloud" -q` (`117 passed`).
- **Modal Month 1 Close (`Modal H100 Serverless`):** `Metered Cost: $28.26` (`Ephemeral: $27.99`, `Volumes: $0.27`, `Egress: $0.00`), **`Billed Cost: $0.00`**, **`0` active apps**.
- **Modal Dec 31 (`Modal H100 Serverless`):** `Arm 3` + `Arm 4 Hero` complete; `Metered Cost: $18.30` (`Ephemeral: $18.30`, `Egress: $0.00`), **`Billed Cost: $0.00`**, **`0` active apps**.
- **Modal Jan 1 (`Modal H100 Serverless`):** `Arm 2` complete (`5/5` Stage 1 cloud runs done!); `Metered Cost: $8.89` (`Ephemeral: $8.89`, `Egress: $0.00`), **`Billed Cost: $0.00`**, **`$20.61`** left under `$29.50` cap (`$21.11` of `$30.00`), **`0` active apps**.
- **Cloud Primary (M06-locked):** `H100 80GB SXM5` (`$4.7356/hr` all-in); `RTX PRO 6000` (`$3.8356/hr`) fallback.
- **Safety:** Never modify `src/train/modal_common.py` (preserves cached image); never run `modal run`/`deploy` without human approval; never commit `OPTIMIZATION_AUDIT.md` or `artifacts/`.

## 2. Stage 1 Locked Configs & ADRs
*When to read: touching Stage 1 training configs, optimizers, or looped transitions.*
- **`ADR-010` (2026-12-22):** Optimizer **`polar5`** (Split-`Muon + Polar5 + CWD`, `0.2√max`), **`adamw_lr=6.0e-4`**, **`muon_lr=1.5e-3`** (`Engram e_flat` → `AdamW 3.0e-3, wd=0.0`).
- **`ADR-011` (2026-12-23):** Looped core = **`P7a Loop-μP`** (`c_branch=1/3`, `L_unique=8` init, foldable via `fold_loop_mup_weights()`).
- **`ADR-012a` (2026-12-20):** 4 pinned direct-text pools (`FineWeb-Edu`, `FineMath-4+`, `Cosmopedia-v2`, `opc-fineweb-code-corpus`), `2,620,010,749` tok on `tiny-llm-lab-data:/shards`.
- **Training Envelope:** `mb_2k=32`, `mb_8k=8`, `precision=bf16`, `attn_backend=flex`, `ckpt_every=3000`, `spike_limit=50`, `spike_multiplier=10.0`, **`FULL_TIMEOUT_S=9000`**, **`max_job_usd=12.5`** (`arm2`–`arm4`; `arm0=9.0`, `arm1=10.5`).
- **Pre-Month 2 Optimizations Landed:** `BlockMask.from_kv_blocks` (`168×` @ `8K`), `return_logits=False`, `ShapeBatchedMuon` (`25.39×` post-`polar5`), `SIGTERM` deferred-flag emergency ckpt, `M14` CPU W4 quant (`-506 MiB`), single-prefill Needle (`max_lp_diff=4.84e-7`, `9/9`).

## 3. Stage 1 Complete & Sealed (`M00`–`M15`, `5/5` Arms Done!)
*When to read: referencing sealed Stage 1 results or moving into Stage 2 `M18`.*
- **`Arm 0` (`Dense AdamW 6e-4`, `111.7M`):** `ema_final val_bpb=0.963579`, `lambada_openai=92.51 / 0.2540`, `hellaswag=0.3029`, `Needle=0.9930 / -0.6810`, `Factual=0.4100`, `PopQA lp=-14.30/-15.78` (`HF/LT`), `SV eff_rank=345.43`, `M12 RTN +0.0167 / GPTQ +0.0056`, `M14 KV=12,288 B/tok (BF16)`, `triton_w4=22.65 tok/s / 145.4 alloc (435 smi) MiB`.
- **`Arm 1` (`Dense Polar5 1.5e-3`, `111.7M`):** `ema_final val_bpb=0.940578` (`Δ=-0.023001`), `lambada_openai=64.27 / 0.2808`, `hellaswag=0.3181`, `Needle=1.0000 / -0.5960`, `Factual=0.3700`, `PopQA lp=-13.77/-16.06` (`HF/LT`), `SV eff_rank=410.68`, `M12 RTN +0.0325 / GPTQ +0.0057`, `M14 KV=12,288 B/tok (BF16)`, `triton_w4=22.23 tok/s / 145.4 alloc (435 smi) MiB`.
- **`Arm 2` (`Loop-μP`, `62.14M` GPU):** `ema_final val_bpb=0.965314`, `lambada_openai=80.82 / 0.2645`, `hellaswag=0.3056`, `Needle=0.9970 / -0.5924`, `Factual=0.3800`, `PopQA lp=-14.74/-16.40` (`HF/LT`), `SV eff_rank=401.82` (`max_kurt=642.0K`), `M12 RTN +0.0453 (div=True) / GPTQ +0.0206 / Traj +0.0114`, `M14 KV=6,144 B/tok (BF16)`, `triton_w4=21.17 tok/s / 118.9 alloc (405 smi) MiB`.
- **`Arm 3` (`Dense + Engram`, `112.49M` GPU + `134.26M` RAM):** `ema_final val_bpb=0.923048`, `lambada_openai=53.87 / 0.3027`, `hellaswag=0.3275`, `Needle=0.9950 / -0.7079`, `Factual=0.6100`, `PopQA lp=-13.54/-15.25` (`HF/LT`), `SV eff_rank=401.25` (`max_kurt=449.8K`), `M12 RTN +0.0284 / GPTQ +0.0040`, `M14 KV=12,288 B/tok (BF16)`, `gaterq=25.98 tok/s / 488.4 alloc (707 smi) MiB`. Unplug `α_t=0`: `ΔBPB=+0.1382`, `Δfact=-1.5659`, `Δmanip=-0.6742`, `Δneedle=-0.2211`.
- **`Arm 4 Hero` (`Loop-μP + Engram`, `62.93M` GPU + `134.26M` RAM):** `ema_final val_bpb=0.943919`, `lambada_openai=70.02 / 0.2789`, `hellaswag=0.3173`, `Needle=0.9950 / -0.9189`, `Factual=0.4400`, `PopQA lp=-13.51/-15.74` (`HF/LT`), `SV eff_rank=390.31` (`max_kurt=774.1K`), `M12 RTN +0.0322 / GPTQ +0.0250 / Traj +0.0080` (all `div=False`, contractive `<1.0` for `t≥3`), `M14 KV=6,144 B/tok (BF16)`, `gaterq=26.32 tok/s / 297.3 alloc (485 smi) MiB`. Unplug `α_t=0`: `ΔBPB=+0.1438`, `Δfact=-1.8551`, `Δmanip=-0.4799`, `Δneedle=-0.0283`.
- **Stage 1 Cloud Grand Total (`$0.00` billed):** `$55.45` metered (`~11.7` `H100`-hrs across `Modal H100 Serverless` credit windows). **Next Gate:** Stage 2 **`M18`** data factory & RL (`ADR-022`/`ADR-023`). See `reports/m15/PROVENANCE.md` and `docs/CLOUD_QUEUE.md`.

## 4. Local Eval & `M15` Report Entrypoints
*When to read: inspecting Stage 1 artifacts or regenerating plots/tables.*
- **Checkpoints (gitignored):** `artifacts/checkpoints/arm{0,1,2,3,4}_ema_final.pt` (`427M`, `427M`, `238M`, `942M`, `753M`).
- **Eval JSONs:** `logs/eval/{m12,m13,m14,popqa,sv_spectrum}_*.json`, `logs/eval/engram_unplug_bpb_arm3_arm4.json`, `logs/eval/m14_gaterq_accuracy_arm3_arm4.json`, `logs/eval/m15_bootstrap_cis.json`.
- **Scripts:** `scripts/eval_stage1.py`, `scripts/audit_quant_m12.py`, `scripts/profile_sm75.py`, `scripts/eval_popqa.py`, `scripts/analyze_sv_spectrum.py`, `scripts/audit_gaterq_accuracy.py`, `scripts/compute_bootstrap_cis.py`, `scripts/build_m15_report.py`.
- **`M15` Outputs:** `reports/m15/{fig1..fig4}.{png,svg}`, `reports/m15/tables.{md,tex}`, `reports/m15/PROVENANCE.md` (`0` `PENDING_MONTH_2`, `0` `n/a`).
- **Local Cache (gitignored):** `artifacts/eval_cache/popqa_1000.jsonl`.

## 5. Stage 2 (`M16`–`M17`) Readiness & Scaffolding
*When to read: working on Stage 2 (`MiniCPM5-2B-SFT`, skills, template, or `bwrap` sandbox).*
- **Status:** `M16` baseline DONE (`logs/stage2/m16_minicpm5_baseline.json`; `llama.cpp b13678` CUDA 12.8 `sm_75`). `SFT Q4_K_M`: `pp512=377.09`, `tg128=83.80 tok/s`, `1,838 MiB`; `2B Q4_K_M`: `pp512=357.45`, `tg128=78.48 tok/s`, `1,831 MiB` (`0` loops). Live **`bwrap` (`M17`) PASS** (`RLIMIT_NPROC` removed pre-`clone()`).
- **`M17` Pre-RL GBNF+`bwrap` Baseline (`logs/stage2/m17_pre_rl_baseline.json`, `v2` post-fix; `v1` pre-fix archived at `m17_pre_rl_baseline_v1_prefix.json`, 24 tasks, `llama-server` warm, `--special` + tightened `lt-safe`/`brace-safe` GBNF):**
  - Root cause fixed: `<|tool_call|>` is a special token (`id=130077`) in MiniCPM5 GGUF whereas `<|/tool_call|>` is 7 regular tokens, so omitting `--special` / `"special": true` stripped openers; tightened `assistant-text` blocks orphaned `<|/tool_call|>`, `<real_name>`, `<tool_call>`, and untagged `{"name":...}`.
  - `SFT`: **`5/24` (`0.2083`)**, `schema=92.31%` (`12/13`, up from `91.67%` `11/12` in `v1`), `avg_turns=1.542`, `abstain=0.50`, `1,736 MiB`, `72.8s`.
  - `2B`: **`7/24` (`0.2917`)**, `schema=100.0%` (`11/11`), `avg_turns=1.458`, `abstain=1.00`, `1,819 MiB`, `67.5s`.
  - `0` orphaned `<|/tool_call|>` or `<real_name>` in `v2`; both remain `0/11` on `python_debug+bash_posix` due to genuine pre-RL SFT behaviors (native `<function name=...><param ...>` XML dialect, markdown code-block leakage, premature narration stops) → target for `M18` SFT.
- **Harness Files:** `src/stage2/{tools,harness,sandbox}.py`, `eval/{tool_calling.gbnf,stage2_bench_tasks.json}`, `scripts/stage2_m17_eval.py`.
- **Locked Rules:** Start from `openbmb/MiniCPM5-2B-SFT`/`Midtrain` (NOT final `MiniCPM5-2B`); `llama.cpp` `--min-p 0.0 -ctk q8_0 -ctv q8_0`; `loss_mask == 0` on non-assistant tokens; `--unshare-all` `bwrap` + `.git` scrub.
