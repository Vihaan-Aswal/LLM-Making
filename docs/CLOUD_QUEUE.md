# Deferred Cloud Runbook (`CLOUD_QUEUE.md`)

Single source of truth for the complete **Stage 1 push-button launch sequence** once Modal Starter billing (`$30/mo` free credits) is linked.

---

## Pre-Flight Human Billing Gate (Before ANY GPU Run)

1. Add payment method on Modal Starter (`$30/mo` free credits).
2. In Modal **Usage & Billing**, set **Workspace budget (usage limit) = `$28`** (Month 1 cap) and **Spend limit = `$0`** (stops out-of-pocket charges past credits).
3. Verify live rate card via `uv run modal billing rates` (optional) and confirm active workspace via `uv run modal token info`.

---

## Ordered Stage 1 Launch Checklist (`M06` → `M03` → `M07` → `M09` → `M11` → Local `M12–M15`)

- [x] **1. `M06` Calibration (`RTX-PRO-6000` — warms `/vol/inductor_cache` & verifies `FlexAttention` FA4 `n_kv=3`):**
  - `uv run modal run scripts/modal_calibrate_m06.py --gpu rtx_pro_6000` *(completed `ap-Gda1frX5w73b0S4aVzsmGC`, `6m33s`, est. `$0.39912`, `688` cache entries)*
  - Winners: `micro_batch_2k=64` (`248,273.4 tok/s`, `241.37 TFLOP/s`, `83.27 GB`), `micro_batch_8k=16` (`182,318.3 tok/s`, `342.42 TFLOP/s`, `83.28 GB`)
  - **Finding:** `FlexAttention` `BACKEND="FLASH"` failed on both `n_kv=3` & `n_kv=4` (`CUTE flash attention library is not available` in `torch==2.14.1+cu130`); `sustained_100_steps` with dense SDPA `doc_id` mask ran `103,685.5 tok/s` (`2.4×` below synthetic `is_causal=True` peak).
  - Output: `logs/m06_calibration_rtx_pro_6000.json` *(run `--gpu h100` ONLY if `RTX-PRO-6000` misses targets)*

- [ ] **2. `M03` Cloud Dry-Run (`25 → ckpt → 25`, reuses warm `/vol/inductor_cache`):**
  - `uv run modal run scripts/modal_train_s1.py --m03-dry-run`
  - Caps: `timeout=600s`, `max_job_usd=$0.35`, worst-case `$0.6393`
  - Output: `logs/m03_dryrun.jsonl`

- [ ] **3. `M07` Gate-1 Pilots (`P1–P4`, `P5a–d`, `P6` → lock `ADR-010`) + Full `Arm 0` & `Arm 1`:**
  - `uv run modal run scripts/modal_pilots.py --group adamw --micro-batch-2k <M06_MB2K>` *(cap `$2.20`, est. `~$1.52`)*
  - `uv run modal run scripts/modal_pilots.py --group muon --adamw-lr <BEST_ADAMW> --micro-batch-2k <M06_MB2K>` *(cap `$2.20`, est. `~$1.52`)*
  - `uv run modal run scripts/modal_pilots.py --group normuon --adamw-lr <BEST_ADAMW> --muon-lr <BEST_MUON> --micro-batch-2k <M06_MB2K>` *(cap `$0.70`, est. `~$0.38`)*
  - Lock **`ADR-010`** from `logs/pilots/*_summary.md`
  - `uv run modal run scripts/modal_train_s1.py --config configs/arm0_dense_adamw.yaml --adamw-lr <BEST_ADAMW> --micro-batch-2k <M06_MB2K> --micro-batch-8k <M06_MB8K>` *(est. `~$6.68`, auto-resumes from `latest.pt`)*
  - `uv run modal run scripts/modal_train_s1.py --config configs/arm1_dense_muon.yaml --optimizer <ADR010_OPT> --adamw-lr <BEST_ADAMW> --muon-lr <BEST_MUON> --micro-batch-2k <M06_MB2K> --micro-batch-8k <M06_MB8K>` *(est. `~$6.84`)*

- [ ] **4. `M09` Loop Pilots (`P7a–b` → lock `ADR-011`) + Full `Arm 2` *(End of Month 1, est. `~$25.19 / $30.00`)*:**
  - `uv run modal run scripts/modal_pilots.py --group loop --optimizer <ADR010_OPT> --adamw-lr <BEST_ADAMW> --muon-lr <BEST_MUON> --micro-batch-2k <M06_MB2K>` *(cap `$1.20`, est. `~$0.76`)*
  - Lock **`ADR-011`** from `logs/pilots/loop_summary.md` (check `recursion_rms` & `c1_grad_norm_loops_2_3`)
  - `uv run modal run scripts/modal_train_s1.py --config configs/arm2_loop_lpt.yaml --optimizer <ADR010_OPT> --adamw-lr <BEST_ADAMW> --muon-lr <BEST_MUON> --micro-batch-2k <M06_MB2K> --micro-batch-8k <M06_MB8K>` *(est. `~$6.99`)*

- [ ] **5. `M11` Month 2 (`Arm 3` + `Arm 4 Hero`, est. `~$14.05 / $30.00`):**
  - `uv run modal run scripts/modal_train_s1.py --config configs/arm3_dense_engram.yaml --optimizer <ADR010_OPT> --adamw-lr <BEST_ADAMW> --muon-lr <BEST_MUON> --micro-batch-2k <M06_MB2K> --micro-batch-8k <M06_MB8K>` *(est. `~$6.91`)*
  - `uv run modal run scripts/modal_train_s1.py --config configs/arm4_hero_dualspine.yaml --optimizer <ADR010_OPT> --adamw-lr <BEST_ADAMW> --muon-lr <BEST_MUON> --micro-batch-2k <M06_MB2K> --micro-batch-8k <M06_MB8K>` *(est. `~$7.14`)*

- [ ] **6. Post-Run Cloud Check:**
  - `uv run modal app list` *(confirm **`0` active apps**)*
  - `uv run modal volume ls tiny-llm-lab-data /inductor_cache`

- [ ] **7. Local `$0` Post-Training Evaluation & Release (`M12`–`M15`):**
  - `M12`: `scripts/audit_quant_m12.py` on trained Arms `0, 2, 4` (`RTN` vs `1-Step GPTQ` vs `Trajectory-GPTQ` + `[P38]` Settling Audit `t=1..6`, zero `Marlin`).
  - `M13`: `scripts/eval_stage1.py` (`eval/pins.yaml`) on raw step-`9,537` vs `ema_final.pt` across Arms `0..4`, incl. `2K–8K` Needle Recall, Factual-vs-Manipulation, and `$0` `α_t = 0` Engram-unplug ablation.
  - `M14`: `scripts/profile_sm75.py --all-arms --cooldown-s 10` on final trained checkpoints (baseline `arch_profile_untrained_init` saved in `logs/stage1_sm75_profile.json`).
  - `M15`: Stage 1 report, Hugging Face Apache-2.0 weights, `v1.0-stage1` tag, `ADR-012`.

---

## Completed Cloud Runs

| Milestone / Run | App ID | Outcome | Est. USD |
| :--- | :--- | :--- | :---: |
| `M02` Smoke (`--smoke`) | `ap-DXKzEj4TBTiTyeDQKAVwsw` | `1,000,472` tok (`fineweb_val`, deleted `/shards_smoke`) | `$0.00081` |
| `M02` Run 1 (1-core) | `ap-mXH4NZVfz7t9EZnVfai6qc` | `600,025,933` tok (`shard_0000`–`0005.bin`) committed, `1200s` timeout | `~$0.1684` |
| `M02` Run 2 (8-core `encode_batch`, `R_D=0` resume) | `ap-kSoGsTehLtNKAeCyyVXM4V` | Completed all 5 pools (`2,620,010,749` tok, `28` shards, `disjoint: true`) | `$0.1200` |
| **`M02` Total** | — | **`2,620,010,749` tokens on `tiny-llm-lab-data:/shards`** | **`~$0.289`** |
| `M06` Calibration (`RTX-PRO-6000`) | `ap-Gda1frX5w73b0S4aVzsmGC` | `6m33s`; `mb2k=64` (`248.3K tok/s`), `mb8k=16` (`182.3K tok/s`), `Polar5 bmm 2.46×`, `688` cache entries; FA4 `BACKEND="FLASH"` missing CuTe FA lib (`n_kv=3/4`); `sustained_100=103.7K tok/s` | `$0.399` (`$0.00` billed) |
