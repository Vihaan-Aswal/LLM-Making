# Deferred Cloud Runbook (`CLOUD_QUEUE.md`)

Single source of truth for all pending Modal GPU/cloud runs while billing is paused on the `$1` signup tier (`~$0.71` remaining after `M02`).

---

## Pre-Flight Human Billing Gate (Before ANY GPU Run)

1. Add payment method on Modal Starter (`$30/mo` free credits).
2. In Modal **Usage & Billing**, set **Workspace budget (usage limit) = `$28`** (Month 1 cap) and **Spend limit = `$0`** (stops out-of-pocket charges past credits).
3. Verify live rate card via `uv run modal billing rates` (optional) and confirm active workspace via `uv run modal token info`.

---

## Ordered Pending Cloud Runs Checklist

- [ ] **1. `M06` Calibration (`RTX-PRO-6000` first — run BEFORE `M03` so `/vol/inductor_cache` warms first & `FlexAttention` FA4 `n_kv=3` is verified before Arm 0!):**
  - Command: `uv run modal run scripts/modal_calibrate_m06.py --gpu rtx_pro_6000`
  - Caps: `timeout=600s`, `max_job_usd=$0.45`, worst-case `$0.6393` (`$3.8356/hr` all-in)
  - Output: `logs/m06_calibration_rtx_pro_6000.json`
  - *(Note: run `--gpu h100` ONLY if `RTX-PRO-6000` misses throughput/cost targets. With `M08` complete, `M06` can also verify real `LoopedTransformerLM` `FlexAttention` `LPT` `BACKEND="FLASH"` forward+backward on `RTX-PRO-6000`.)*
- [ ] **2. `M03` Cloud Dry-Run (`25 → ckpt → 25`, reuses warm `/vol/inductor_cache`):**
  - Command: `uv run modal run scripts/modal_train_s1.py --m03-dry-run`
  - Caps: `timeout=600s`, `max_job_usd=$0.35`, worst-case `$0.6393` (`$3.8356/hr` all-in)
  - Output: `logs/m03_dryrun.jsonl`
- [ ] **3. Post-Run Verification:**
  - `uv run modal volume ls tiny-llm-lab-data /inductor_cache`
  - `uv run modal app list` (confirm **`0` active apps**)
- [ ] **4. Future Stage 1 Runs (Pending Local Build & Above Gates):**
  - `M07`: `9` Gate-1 pilots (`P1–P4`, `P5a–d`, `P6`) + full `Arm 0` & `Arm 1` (`ADR-010`)
  - `M09`: `2` loop pilots (`P7a–b`) + full `Arm 2` (`Loop-LPT`, `configs/arm2_loop_lpt.yaml`, `ADR-011`)
  - `M11`: full `Arm 3` (`Dense + Engram`, `configs/arm3_dense_engram.yaml`) & `Arm 4` (`Hero Dual-Spine`, `configs/arm4_hero_dualspine.yaml`)
  - Post-`M11` local `$0` audit: run `scripts/audit_quant_m12.py` locally on trained Arms `0, 2, 4` checkpoints (`RTN` vs `1-Step GPTQ` vs `Trajectory-GPTQ` + `[P38]` Settling Audit `t=1..6`, no `Marlin`).
  - Post-`M07`/`M09`/`M11` pinned eval: run `scripts/eval_stage1.py` (with `eval/pins.yaml`) on raw step-`9,537` vs `ema_final.pt` across Arms `0..4`, incl. `2K–8K` Needle Recall, Factual-vs-Manipulation, and `$0` `α_t = 0` Engram-unplug ablation.
  - Post-`M11` live `sm_75` hardware re-profile: re-run `scripts/profile_sm75.py --all-arms` on final trained Arms `0..4` checkpoints (baseline `arch_profile_untrained_init` already saved in `logs/stage1_sm75_profile.json`).

---

## Completed Cloud Runs

| Milestone / Run | App ID | Outcome | Est. USD |
| :--- | :--- | :--- | :---: |
| `M02` Smoke (`--smoke`) | `ap-DXKzEj4TBTiTyeDQKAVwsw` | `1,000,472` tok (`fineweb_val`, deleted `/shards_smoke`) | `$0.00081` |
| `M02` Run 1 (1-core) | `ap-mXH4NZVfz7t9EZnVfai6qc` | `600,025,933` tok (`shard_0000`–`0005.bin`) committed, `1200s` timeout | `~$0.1684` |
| `M02` Run 2 (8-core `encode_batch`, `R_D=0` resume) | `ap-kSoGsTehLtNKAeCyyVXM4V` | Completed all 5 pools (`2,620,010,749` tok, `28` shards, `disjoint: true`) | `$0.1200` |
| **`M02` Total** | — | **`2,620,010,749` tokens on `tiny-llm-lab-data:/shards`** | **`~$0.289`** |
