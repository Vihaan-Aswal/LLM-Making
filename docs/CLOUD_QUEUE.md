# Deferred Cloud Runbook (`CLOUD_QUEUE.md`)

Single source of truth for the complete **Stage 1 push-button launch sequence** once Modal Starter billing (`$30/mo` free credits) is linked.

---

## Pre-Flight Human Billing Gate (Before ANY GPU Run)

1. Add payment method on Modal Starter (`$30/mo` free credits).
2. In Modal **Usage & Billing**, set **Workspace budget (usage limit) = `$28`** (Month 1 cap) and **Spend limit = `$0`** (stops out-of-pocket charges past credits).
3. Verify live rate card via `uv run modal billing rates` (optional) and confirm active workspace via `uv run modal token info`.

---

## Ordered Stage 1 Launch Checklist (`M06` → `M03` → `M07` → `M09` → `M11` → Local `M12–M15`)

- [x] **1. `M06` Head-to-Head Calibration (`RTX-PRO-6000` vs `H100`, native Triton `FlexAttention` + BF16 fixes):**
  - **Winner: `H100 80GB HBM3` (`$4.7356/hr`)** — **`1.67×` faster & `26%` cheaper per arm** than `RTX-PRO-6000` (`$3.8356/hr`):
    - `H100` (`ap-zteCSYV1hWCbopNqn0qa10`, `6m16s`, `$0.468` est., watchdog saved full sweep): `T=2048 mb=64` = **`505.2K tok/s` (`$6.51/arm`, `76.84 GB`, `49.64%` MFU)**; `T=8192 mb=16` = **`468.0K tok/s` (`$7.03/arm`, `76.84 GB`, `88.83%` MFU)**; `1,716` cache entries.
    - `RTX-PRO-6000` (`ap-hZ4HzGUSHSOhopLy5f0xGs`, `3m0s`, `$0.173` est.): `T=2048 mb=64` = `301.7K tok/s` (`$8.83/arm`, `76.84 GB`, `58.67%` MFU); `T=8192 mb=16` = `298.2K tok/s` (`$8.93/arm`); `sustained_50_steps` = **`259.4K tok/s` (`$10.27/arm`, `2.50×` faster than old SDPA `103.7K`)**; `Polar5 bmm 2.56×`; **native Triton `LPT (ω=128)` passed on both `n_kv=3` (`0.875 ms`) and `n_kv=4` (`0.818 ms`)**!
  - Outputs: `logs/m06_calibration_rtx_pro_6000.json`, `logs/m06_calibration_h100.json` *(switch GPU in `src/train/modal_common.py` or ADR update before launching `M03`/`M07` on `H100`)*

- [x] **2. `M03` Cloud Dry-Run (`25 → ckpt → 25` on `H100 80GB`, `mb_2k=32`, `mb_8k=8`):**
  - `uv run modal run scripts/modal_train_s1.py --m03-dry-run` *(completed `ap-HpFir5BfNqnOF5mqEdKoBQ`, `4m13s`, est. `$0.30393`, `0` retries)*
  - Verified: exact `50` contiguous steps (`1..50`), `resumed_from_step=25`, `loss: 9.848 → 6.524 (val_bpb=2.211) → resume → 5.969 (val_bpb=2.006)`, all finite `grad_norm`, `peak_vram_gb=41.18 GB / 80 GB`.
  - True sustained `H100`: `warm_2k (27..39)` = **`421,768.6 tok/s` (`$7.797/arm`, `$0.468/150M pilot`)**; `87.5% 2K / 12.5% 8K` mix = **`1.711 hr/arm` (`$8.104/arm`)**.
  - Output: `logs/m03_dryrun.jsonl`

- **Locked 2-Month `H100` Budget Plan (`$30/mo` Starter credits, `$2.29` metered so far):**
  - **Month 1 (`M07` + `M09` pilots):** `9×150M` (`$4.21`) + `Arm 0` (`$8.10`) + `Arm 1` (`$8.10`) + `2×150M` `P7a–b` (`$0.94`) = **`$21.35`** *(+ `$2.29` prior = **`$23.64 / $29.00`**, `$5.36` headroom)*.
  - **Month 2 (`Arm 2` + `Arm 3` + `Arm 4`):** `3 × $8.10` = **`$24.31 / $30.00`**.

- [ ] **3. `M07` Gate-1 Pilots (`P1–P4`, `P5a–d`, `P6` → lock `ADR-010`) + Full `Arm 0` & `Arm 1`:**
  - [x] `uv run modal run scripts/modal_pilots.py --group adamw` + `--group adamw_low` *(completed `ap-VXq6tyVNqTCyUIAdqrn7NZ` `$2.0685` + `ap-88aCKqFffV99Ni29uyVglt` `$0.9901`, `0` warnings, `Billed Cost: $0.00`)* — **Strictly interior winner: `s1_pilot_p1_adamw_6e4` (`adamw_lr=6.0e-4`, `val_bpb=1.313316`, `val_loss=3.916986`)!**
    - Combined 6-point AdamW LR bowl (`1.5e-4` → `6.0e-3`, ranked by `val_bpb`):
      - `p1_adamw_6e4` (`6.0e-4`): `val_bpb=1.313316`, `val_loss=3.916986`, `train_loss=4.047804`, `max_gn=8.46` (`3` spikes), `345.4K tok/s`, `$0.5711`
      - `p2_adamw_1p5e3` (`1.5e-3`): `val_bpb=1.366404`, `val_loss=4.075320`, `train_loss=4.184855`, `max_gn=9.60` (`2` spikes), `393.3K tok/s`, `$0.5015`
      - `p0b_adamw_3e4` (`3.0e-4`): `val_bpb=1.378124`, `val_loss=4.110277`, `train_loss=4.234043`, `max_gn=8.00` (`3` spikes), `400.9K tok/s`, `$0.4920`
      - `p4_adamw_6e3` (`6.0e-3`): `val_bpb=1.426072`, `val_loss=4.253282`, `train_loss=4.359410`, `max_gn=11.75` (`2` spikes), `393.4K tok/s`, `$0.5014`
      - `p3_adamw_3e3` (`3.0e-3`): `val_bpb=1.437394`, `val_loss=4.287050`, `train_loss=4.383922`, `max_gn=59.96` (`3` spikes), `398.9K tok/s`, `$0.4945`
      - `p0a_adamw_1p5e4` (`1.5e-4`): `val_bpb=1.506443`, `val_loss=4.492990`, `train_loss=4.586265`, `max_gn=44.55` (`5` spikes), `396.0K tok/s`, `$0.4980`
    - Outputs: `logs/pilots/adamw_summary.json`, `logs/pilots/adamw_summary.md`, `logs/pilots/adamw_low_summary.json`, `logs/pilots/adamw_low_summary.md`
  - [x] `uv run modal run scripts/modal_pilots.py --group muon --adamw-lr 6e-4` + `--group muon_low --adamw-lr 6e-4` *(completed `ap-JGbBtP3MkoyWEvyW0afTmT` `$2.0620` + `ap-GwVTQo4YvfbG6Ka4ddiCOX` `$1.0074`, `0` warnings, `Billed Cost: $0.00`)* — **Strictly interior winner: `s1_pilot_p5a_muon_1p5e3` (`muon_lr=1.5e-3`, `val_bpb=1.180360`, `-0.132956` vs AdamW `1.313316`)!**
    - Combined 6-point Split-Muon Polar5+CWD LR bowl (`3.75e-4` → `1.2e-2` @ `adamw_lr=6.0e-4`, ranked by `val_bpb`):
      - `p5a_muon_1p5e3` (`1.5e-3`): `val_bpb=1.180360` (`Δ=-0.132956`), `val_loss=3.520442`, `train_loss=3.636350`, `max_gn=8.43` (`20` spikes), `365.0K tok/s`, `$0.5404`
      - `p5b_muon_3e3` (`3.0e-3`): `val_bpb=1.187622` (`Δ=-0.125694`), `val_loss=3.542100`, `train_loss=3.663209`, `max_gn=10.35` (`15` spikes), `382.9K tok/s`, `$0.5152`
      - `p5_low_b_muon_7p5e4` (`7.5e-4`): `val_bpb=1.197199` (`Δ=-0.116117`), `val_loss=3.570665`, `train_loss=3.688201`, `max_gn=12.07` (`24` spikes), `395.4K tok/s`, `$0.4989`
      - `p5c_muon_6e3` (`6.0e-3`): `val_bpb=1.199374` (`Δ=-0.113942`), `val_loss=3.577151`, `train_loss=3.699851`, `max_gn=11.86` (`11` spikes), `391.2K tok/s`, `$0.5042`
      - `p5d_muon_1p2e2` (`1.2e-2`): `val_bpb=1.210684` (`Δ=-0.102632`), `val_loss=3.610884`, `train_loss=3.737099`, `max_gn=8.63` (`8` spikes), `392.7K tok/s`, `$0.5023`
      - `p5_low_a_muon_3p75e4` (`3.75e-4`): `val_bpb=1.236360` (`Δ=-0.076956`), `val_loss=3.687462`, `train_loss=3.805409`, `max_gn=16.95` (`28` spikes), `387.9K tok/s`, `$0.5086`
    - Outputs: `logs/pilots/muon_summary.json`, `logs/pilots/muon_summary.md`, `logs/pilots/muon_low_summary.json`, `logs/pilots/muon_low_summary.md`
  - [x] `uv run modal run scripts/modal_pilots.py --group normuon --adamw-lr 6e-4 --muon-lr 1.5e-3` *(completed `ap-h9t00fKlqSmUJuwUuFJ1ig`, `6m52s`, est. `$0.5183`, `0` warnings, `Billed Cost: $0.00`)* — `val_bpb=1.182876` (`Δ=-0.130440` vs AdamW, **`+0.002516` worse than `Polar5`**), `val_loss=3.527946`, `train_loss=3.645753`, `max_gn=11.84` (`16` spikes), `380.6K tok/s`. Output: `logs/pilots/normuon_summary.json`, `logs/pilots/normuon_summary.md`
  - [x] **Locked `ADR-010` (2026-12-22):** Primary optimizer **`polar5`** (Split-Muon + Polar5 + CWD), **`adamw_lr=6.0e-4`**, **`muon_lr=1.5e-3`** (`1.180360` vs `NorMuon 1.182876` vs `AdamW 1.313316`). Updated `configs/arm0..4*.yaml` (`arm2`/`arm4` subsequently locked by `ADR-011`).
  - [x] **`Arm 0` (`s1_arm0_dense_adamw`, `9,537` steps / `2,500,067,328` tok, `H100 80GB`):**
    - Run 1: `ap-hG0l3ix27fEMGddbhj9Uk2` (`1h43m26s`, `$8.1007` watchdog trip @ step `9411`); aborted legacy-offset resume: `ap-puWiSrhFn52lb8lyASrBTI` (`2m57s`, `$0.2041`); final resume (`8436dc6`): `ap-r75nQuDJ78hUFbUG3jEV3k` (`3m37s`, `$0.2465`). **Total est. USD: `~$8.551` (`Metered Cost: $17.62`, `Billed Cost: $0.00`).**
    - **Final Validation:** raw `step_009537` `val_bpb=0.963808` (`val_loss=2.864893`) vs. **`ema_final.pt` `val_bpb=0.963579` (`val_loss=2.864211`, `-0.000229` BPB — winner!)**; exact `9,537/9,537` contiguous deduplicated steps.
    - **Steady-State Speed:** P1 `2K` **`439.0K tok/s`** (`597.1 ms`), P2 `8K` **`320.6K tok/s`** (`817.6 ms`), P3 `2K` **`393.1K tok/s`** (`666.9 ms`), P3 `8K` **`328.4K tok/s`** (`798.3 ms`); `peak_vram_gb=32.04 GB`; `max_grad_norm=9.0468` (`9` spikes: steps `1–7, 267, 2104`).
    - **Month 1 Remaining Headroom (`$17.62 / $30.00` used → `$12.38` free):** **`Arm 1` (`~$8.6–$9.0`, `max_job_usd=10.5`) fits safely under `$28–$29`!** Shift `P7a–b` (`~$1.1`) to Month 2 for a `~$2+` Month 1 buffer.
    - Outputs: `logs/arm0_dense_adamw_summary.json`, `logs/s1_arm0_dense_adamw_metrics.jsonl`
  - [x] **`Arm 1` (`s1_arm1_dense_muon`, `9,537` steps / `2,500,067,328` tok, `H100 80GB`):**
    - Completed cleanly in **1 container (`0` resumes)**: `ap-I0SUKSO55MOL9hZoXmiBpn` (`1h54m56s`, `est_usd=$9.03346`; prior aborted step-20 run `ap-Wgo6oNURVtKEdLSwdrfRTr` `$0.0334`).
    - **Final Validation:** raw `step_009537` `val_bpb=0.940871` (`val_loss=2.796714`) vs. **`ema_final.pt` `val_bpb=0.940578` (`val_loss=2.795841`, `-0.000293` BPB — winner!)**; **`Δ = -0.023001` BPB vs. `Arm 0` (`0.963579`)**; exact `9,537/9,537` contiguous deduplicated steps.
    - **Steady-State Speed & Stability:** P1 `2K` `385.8K tok/s` (`679.5 ms`), P2 `8K` `288.4K tok/s` (`908.8 ms`), P3 `2K` `357.1K tok/s` (`734.1 ms`), P3 `8K` `299.0K tok/s` (`876.8 ms`); `peak_vram_gb=31.65 GB`; `max_grad_norm=8.4605` (`0` spikes `>10.0`; `24` warmup norms `>5.0`, max step `297`).
    - **Month 1 Final Closing Balance:** **`$28.26 / $30.00` metered (`$0.00` billed)** — Month 1 cloud compute sealed after `P7a–b` (`ADR-011`)! Month 2 queue is now strictly `Arm 2` + `Arm 3` + `Arm 4 Hero`.
    - Outputs: `logs/arm1_dense_muon_summary.json`, `logs/s1_arm1_dense_muon_metrics.jsonl`

- [ ] **4. `M09` Loop Pilots (`P7a–b` → lock `ADR-011`) *(DONE in Month 1, post-`78b90b0`)*:**
  - [x] `uv run modal run scripts/modal_pilots.py --group loop --optimizer polar5 --adamw-lr 6e-4 --muon-lr 1.5e-3` *(completed `ap-o02txfkO06aVIilQ5fpYtw`, `16m1s`, est. `$1.2302`, **`Metered Cost: $28.26`, `Billed Cost: $0.00`**)*
  - [x] **Locked `ADR-011` (2026-12-23):** **`P7a` `Loop-μP`** (`c_branch=1/3`, `L_unique=8` init, **`val_bpb=1.199715`**, `val_loss=3.578168`, `max_gn=6.00`, `0` spikes, `recursion_rms=[1.284, 1.953, 2.742]`, `c1_grad=2.39e-3`) beat `P7b` `N_rec` (`val_bpb=1.200419`, `max_gn=7.58`, `recursion_rms=[11.057, 3.073, 2.567]`). Updated `configs/arm2_loop_lpt.yaml` & `configs/arm4_hero_dualspine.yaml` (`lr_status: LOCKED`).

- [ ] **5. Month 2 Queue (`FULL_TIMEOUT_S=9000`, `max_job_usd=12.5`, `mb_2k=32 / mb_8k=8` frozen):**
  *(Corrected post-`78b90b0` run order: **`Arm 3` first**, then budget-gate **`Arm 4 Hero`** vs. **`Arm 2`** under Month 2 `$29` cap.)*
  - [x] **5a. `Arm 3` (`arm3_dense_engram`, `Modal H100 Serverless`, `H100 80GB`):** `ap-b0oAIzvH6FIT4iPxiiOIB8` (`1h49m24s` / `6,564.4s`, `0` resumes, `0` spikes, `est_usd=$8.64283`, `$8.94` metered). **`ema_val_bpb=0.923048`** (`ema_val_loss=2.743736`, raw `0.923139` / `2.744004`), `peak_vram_gb=35.24 GB`, `max_grad_norm=8.200`, `P1 2K=421.5K`, `P2 8K=310.5K`, `P3 2K=379.4K`, `P3 8K=318.1K tok/s`. Saved: `artifacts/checkpoints/arm3_ema_final.pt` (`942M`), `logs/arm3_dense_engram_summary.json`, `logs/s1_arm3_dense_engram_metrics.jsonl`.
  - [x] **5b. `Arm 4 Hero` (`arm4_hero_p7a`, `Modal H100 Serverless`, `H100 80GB`):** `ap-OTLbTz7ACPMWPfA2UXCQBp` (`1h57m30s` / `7,050.1s`, `0` resumes, `0` spikes, `est_usd=$9.27944`, combined `$18.30` metered). **`ema_val_bpb=0.943919`** (`ema_val_loss=2.805773`, raw `0.944042` / `2.806139`), `peak_vram_gb=34.54 GB`, `max_grad_norm=5.861`, `P1 2K=394.4K`, `P2 8K=275.6K`, `P3 2K=331.3K`, `P3 8K=281.6K tok/s`. Saved: `artifacts/checkpoints/arm4_ema_final.pt` (`753M`), `logs/arm4_hero_dualspine_summary.json`, `logs/s1_arm4_hero_dualspine_metrics.jsonl`.
  - [x] **5c. `Arm 2` (`arm2_loop_p7a`, `Modal H100 Serverless` Jan 1, `H100 80GB`):** `ap-9stWRzG3x4mg8c8UyjwRp7` (`1h47m47s` / `6,467.5s`, `0` resumes, `0` spikes, `est_usd=$8.51212`, **`$8.89` metered**, **`$20.61` left under `$29.50` cap**). **`ema_val_bpb=0.965314`** (`ema_val_loss=2.869370`, raw `0.965806` / `2.870833`), `peak_vram_gb=31.35 GB`, `max_grad_norm=6.320`, `P1 2K=431.5K`, `P2 8K=297.1K`, `P3 2K=361.0K`, `P3 8K=303.7K tok/s`. Saved: `artifacts/checkpoints/arm2_ema_final.pt` (`238M`, `62,142,208` params, `has_nan=False`), `logs/arm2_loop_lpt_summary.json`, `logs/s1_arm2_loop_lpt_metrics.jsonl`. Remote `/runs/s1_arm*` cleaned (`/shards` kept until local `M12`–`M15` pass). **`5/5` Stage 1 cloud runs complete!**

- [ ] **6. Post-Run Cloud Check:**
  - `uv run modal app list` *(confirm **`0` active apps**)*
  - `uv run modal volume ls tiny-llm-lab-data /inductor_cache`

- [x] **7. Local `$0` Post-Training Evaluation & Release (`M12`–`M15` — 100% SEALED 2027-01-01):**
  - `M12` (`Arm 0`–`Arm 4` complete): `logs/eval/m12_*_quant.json` (`Trajectory-GPTQ` cuts `Arm 2` `+0.0206→+0.0114` & `Arm 4` `+0.0250→+0.0080` BPB; `Arm 2` `RTN` `diverged=True`, `Arm 4` all `diverged=False`!).
  - `M13` (`Arm 0`–`Arm 4` complete): `logs/eval/m13_*_eval.json` + `logs/eval/engram_unplug_bpb_arm3_arm4.json` (`α_t=0` unplug: `Arm 3` `+0.1382` BPB / `-1.5659` fact / `-0.2211` needle; `Arm 4` `+0.1438` BPB / `-1.8551` fact / `-0.0283` needle).
  - `M14` (`Arm 0`–`Arm 4` complete): `logs/eval/m14_*_sm75.json` (`0.00%` KV slope error on all arms; `Arm 2`/`Arm 4` `6,144 B/tok`; peak `≤ 1,565 MiB`).
  - `PopQA` + `SV-Spectrum` (`Arm 0`–`Arm 4` complete): `logs/eval/{popqa,sv_spectrum}_*.json`.
  - `M15` Sealed: `reports/m15/{fig1..fig4}.{png,svg}`, `reports/m15/tables.{md,tex}` (`0` `PENDING_MONTH_2`, `0` `n/a`), `reports/m15/PROVENANCE.md`. **Next: Stage 2 `M18` (`ADR-022`/`ADR-023`).**

---

## Local `$0` Evaluation Wave: `Arm 0` (`AdamW`) vs. `Arm 1` (`Polar5 Muon`)

*(Both `426.16 MiB` `ema_final.pt` checkpoints downloaded via read-only `modal volume get`; `modal billing summary`: `Metered Cost: 26.57`, `Network Egress: 0.00`, `Billed Cost: $0.00`. Evaluated on local `GTX 1650 Ti sm_75`, `FP32`, `attn_backend="sdpa"`, `lm-eval==0.4.13`, seeds `[0, 1234, 1234, 1234]`.)*

| Suite / Metric | `Arm 0` (`AdamW`) | `Arm 1` (`Polar5 Muon`) | `Δ (Arm 1 − Arm 0)` |
| :--- | :---: | :---: | :---: |
| **Held-out `val_bpb` (H100 `ema_final`)** | `0.963579` | **`0.940578`** | **`-0.023001`** |
| **M13 `lambada_openai` PPL / acc** | `92.51` / `0.2540` | **`64.27` / `0.2808`** | **`-28.24` / `+0.0268`** |
| **M13 `lambada_standard` PPL / acc** | `374.97` / `0.1847` | **`304.63` / `0.1910`** | **`-70.34` / `+0.0062`** |
| **M13 `hellaswag` `acc` / `acc_norm`** | `0.2828` / `0.3029` | **`0.2883` / `0.3181`** | **`+0.0055` / `+0.0151`** |
| **M13 Needle `512..8192` (`dist>128`, `n=1000`) EM / lp** | `0.9930` / `-0.6810` | **`1.0000` / `-0.5960`** | **`+0.0070` / `+0.0850`** |
| **M13 Factual (`n=100`) EM / lp** | **`0.4100` / `-2.9188`** | `0.3700` / `-3.1311` | `-0.0400` / `-0.2123` |
| **M13 Manip mean (`3×100`) EM / lp** | `0.0267` / `-8.8760` | **`0.0900` / `-8.7766`** | **`+0.0633` / `+0.0995`** |
| *M13 Appendix `piqa` `acc_norm` (`adj`)* | `0.5898` (`0.1795`) | **`0.6197` (`0.2394`)** | **`+0.0299` (`+0.0598`)** |
| *M13 Appendix `sciq` `acc` (`adj`)* | `0.7620` (`0.6827`) | **`0.7830` (`0.7107`)** | **`+0.0210` (`+0.0280`)** |
| *M13 Appendix `arc_easy` `acc` (`adj`)* | `0.4815` (`0.3086`) | **`0.4987` (`0.3317`)** | **`+0.0173` (`+0.0230`)** |
| *M13 Appendix `openbookqa` `acc_norm` (`adj`)* | `0.2900` (`0.0533`) | **`0.3140` (`0.0853`)** | **`+0.0240` (`+0.0320`)** |
| *M13 Appendix `arc_challenge` `acc_norm` (`adj`)* | `0.2500` (`0.0000`) | **`0.2526` (`0.0034`)** | **`+0.0026` (`+0.0034`)** |
| *M13 Appendix `winogrande` `acc` (`adj`)* | **`0.5399` (`0.0797`)** | `0.4996` (`0.0000`) | `-0.0403` (`-0.0797`) |
| *M13 Appendix `boolq` `acc` (`adj`)* | **`0.6196` (`0.2391`)** | `0.6064` (`0.2128`) | `-0.0132` (`-0.0263`) |
| **M12 `lambada_openai` FP32 CE / BPB** | `3.8343` / `1.4585` | **`3.7876` / `1.4407`** | **`-0.0467` / `-0.0178`** |
| **M12 `INT4 g128 RTN` `Δ CE` / `Δ BPB`** | `+0.0439` / `+0.0167` | `+0.0855` / `+0.0325` | `+0.0416` / `+0.0158` |
| **M12 `INT4 g128 GPTQ-1step` `Δ CE` / `Δ BPB`** | `+0.0148` / `+0.0056` | `+0.0151` / `+0.0057` | `+0.0003` / `+0.0001` |
| **M14 `sm_75` `fp32` TTFT / dec / vpeak** | `130.9ms` / `26.92 tok/s` / `819 MiB` | `128.8ms` / `28.51 tok/s` / `797 MiB` | `-2.1ms` / `+1.59 tok/s` / `-22 MiB` |
| **M14 `sm_75` `bf16` TTFT / dec / vpeak** | `211.2ms` / `19.25 tok/s` / `573 MiB` | `185.5ms` / `19.48 tok/s` / `571 MiB` | `-25.7ms` / `+0.23 tok/s` / `-2 MiB` |
| **M14 `sm_75` `triton_w4` TTFT / dec / vpeak** | `299.8ms` / `21.44 tok/s` / `1565 MiB` | `237.4ms` / `22.45 tok/s` / `1309 MiB` | `-62.4ms` / `+1.01 tok/s` / `-256 MiB` |

---

## Completed Cloud Runs

| Milestone / Run | App ID | Outcome | Est. USD |
| :--- | :--- | :--- | :---: |
| `M02` Smoke (`--smoke`) | `ap-DXKzEj4TBTiTyeDQKAVwsw` | `1,000,472` tok (`fineweb_val`, deleted `/shards_smoke`) | `$0.00081` |
| `M02` Run 1 (1-core) | `ap-mXH4NZVfz7t9EZnVfai6qc` | `600,025,933` tok (`shard_0000`–`0005.bin`) committed, `1200s` timeout | `~$0.1684` |
| `M02` Run 2 (8-core `encode_batch`, `R_D=0` resume) | `ap-kSoGsTehLtNKAeCyyVXM4V` | Completed all 5 pools (`2,620,010,749` tok, `28` shards, `disjoint: true`) | `$0.1200` |
| **`M02` Total** | — | **`2,620,010,749` tokens on `tiny-llm-lab-data:/shards`** | **`~$0.289`** |
| `M06` Calibration (`RTX-PRO-6000`) | `ap-Gda1frX5w73b0S4aVzsmGC` | `6m33s`; old SDPA/FP32-leak baseline (`mb2k=64`, `sustained_100=103.7K tok/s`, `$25.69/arm`) | `$0.399` (`$0.00` billed) |
| `M06` Re-cal (`RTX-PRO-6000`, cold Flex) | `ap-tndefZWdmbu6tU3ilWG1um` | `5m18s`; watchdog tripped at `297s` after compiling Flex shapes into `/vol/inductor_cache` | `$0.316` (`$0.00` billed) |
| `M06` Re-cal (`RTX-PRO-6000`, warm Flex) | `ap-hZ4HzGUSHSOhopLy5f0xGs` | `3m0s`; `sustained_50=259.4K tok/s` (`$10.27/arm`, **`2.50×`**!), `LPT n_kv=3 OK (0.875ms)`, `Polar5 2.56×` | `$0.173` (`$0.00` billed) |
| `M06` Re-cal (`H100 80GB HBM3`, Flex) | `ap-zteCSYV1hWCbopNqn0qa10` | `6m16s`; **WINNER: `mb2k=64` `505.2K tok/s` (`$6.51/arm`, `26%` cheaper!), `mb8k=16` `468.0K tok/s` (`$7.03/arm`)** | `$0.468` (`$0.00` billed) |
| `M03` Dry-Run (`H100 80GB`, `mb2k=32/8`) | `ap-HpFir5BfNqnOF5mqEdKoBQ` | `4m13s`; `25→ckpt→25` (`50/50` exact, `9.848→5.969`, `val_bpb=2.006`), `41.18 GB` peak, **`421.8K tok/s` (`$8.10/arm` mix)** | `$0.304` (`$0.00` billed) |
| `M07` Group A (`P1–P4` AdamW Sweep, `H100`) | `ap-VXq6tyVNqTCyUIAdqrn7NZ` | `26m43s`; all 4 completed step `572`, `0` flex warnings; **winner `p1_adamw_6e4` (`6.0e-4`, `val_bpb=1.313316`, lower boundary)** | `$2.068` (`$0.00` billed) |
| `M07` `adamw_low` (`P0a–b`, `H100`) | `ap-88aCKqFffV99Ni29uyVglt` | `12m57s`; `p0b` `3e-4` (`1.3781`), `p0a` `1.5e-4` (`1.5064`), `~398K tok/s`; **locked `6.0e-4` as strictly interior winner** | `$0.990` (`$0.00` billed) |
| `M07` Group B (`P5a–d` Split-Muon Polar5, `H100`) | `ap-JGbBtP3MkoyWEvyW0afTmT` | `26m35s`; all 4 beat AdamW by `>0.10` BPB; **winner `p5a_muon_1p5e3` (`1.5e-3`, `val_bpb=1.180360`, `-0.1330` vs AdamW, lower boundary)** | `$2.062` (`$0.00` billed) |
| `M07` `muon_low` (`P5-low-a/b`, `H100`) | `ap-GwVTQo4YvfbG6Ka4ddiCOX` | `13m9s`; `7.5e-4` (`1.1972`), `3.75e-4` (`1.2364`), `~392K tok/s`; **locked `1.5e-3` as strictly interior winner** | `$1.007` (`$0.00` billed) |
| `M07` Group C (`P6` NorMuon + NS5, `H100`) | `ap-h9t00fKlqSmUJuwUuFJ1ig` | `6m52s`; `val_bpb=1.182876` (`+0.002516` vs Polar5); **locked `ADR-010`: `polar5`, `6.0e-4 / 1.5e-3`** | `$0.518` (`$0.00` billed) |
| `M07` `Arm 0` (`Dense AdamW 6e-4`, `9,537` steps, `H100`) | `ap-hG0l3ix27fEMGddbhj9Uk2` + `ap-puWiSrhFn52lb8lyASrBTI` + `ap-r75nQuDJ78hUFbUG3jEV3k` | `9,537/9,537` exact (`2.5001B` tok); **`ema_final` `val_bpb=0.963579`** (raw `0.963808`); P1 `439.0K tok/s`; `32.04 GB` peak; `9` spikes | `~$8.551` (`$0.00` billed) |
| `M07` `Arm 1` (`Dense Polar5 1.5e-3`, `9,537` steps, `H100`) | `ap-I0SUKSO55MOL9hZoXmiBpn` | `1h54m56s` (`0` resumes); `9,537/9,537` exact; **`ema_final` `val_bpb=0.940578` (`Δ=-0.023001` vs Arm 0)**; P1 `385.8K tok/s`; `31.65 GB` peak; `0` spikes `>10` | `$9.033` (`$0.00` billed) |
| `M09` Group D (`P7a–b` Loop `muP` vs `N_rec`, `H100`) | `ap-o02txfkO06aVIilQ5fpYtw` | `16m1s`; **locked `ADR-011`: `P7a` `Loop-μP` (`1.199715` vs `P7b` `1.200419`, `max_gn=6.00` vs `7.58`, `0` spikes, smooth `O(1)` `recursion_rms`)** | `$1.230` (`$0.00` billed) |
| `M11` `Arm 3` (`Dense + Engram`, `9,537` steps, `Modal H100 Serverless`) | `ap-b0oAIzvH6FIT4iPxiiOIB8` | `1h49m24s` (`0` resumes); `9,537/9,537` exact; **`ema_final` `val_bpb=0.923048` (`Δ=-0.017530` vs Arm 1)**; P1 `421.5K tok/s`; `35.24 GB` peak; `0` spikes | `$8.643` est. (`$8.94` metered, `$0.00` billed) |
| `M11` `Arm 4 Hero` (`Loop-μP + Engram`, `9,537` steps, `Modal H100 Serverless`) | `ap-OTLbTz7ACPMWPfA2UXCQBp` | `1h57m30s` (`0` resumes); `9,537/9,537` exact; **`ema_final` `val_bpb=0.943919` (`Δ=-0.019660` vs Arm 0, `+0.003341` vs Arm 1)**; P1 `394.4K tok/s`; `34.54 GB` peak; `0` spikes | `$9.279` est. (combined `$18.30` metered, `$0.00` billed) |
| `M09` `Arm 2` (`Loop-μP`, `9,537` steps, `Modal H100 Serverless` Jan 1) | `ap-9stWRzG3x4mg8c8UyjwRp7` | `1h47m47s` (`0` resumes); `9,537/9,537` exact; **`ema_final` `val_bpb=0.965314` (`Δ=+0.001735` vs Arm 0, `+0.024736` vs Arm 1, `+0.021395` vs Arm 4)**; P1 `431.5K tok/s`; `31.35 GB` peak; `0` spikes | `$8.512` est. (`$8.89` metered, `$0.00` billed) |
