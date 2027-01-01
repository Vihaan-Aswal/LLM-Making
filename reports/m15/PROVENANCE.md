# Stage 1 (`M00`–`M15`) Provenance & Reproducibility Record

**Status:** SEALED (`5/5` arms trained, uniformly profiled, evaluated, bootstrapped, and reported; **`$0.00` billed out of pocket**)  
**Date Sealed:** `2027-01-01`

---

## 1. Environments & Software Pins

### Cloud Training Environment (Modal H100 Serverless)
- **GPU:** `1× NVIDIA H100 80GB SXM5` (`$4.7356/hr` all-in: GPU + `4` CPU + `32 GiB` RAM)
- **Fallback Benchmarked (`M06`):** `1× RTX PRO 6000 Blackwell` (`96 GB`, `$3.8356/hr` all-in; `26%` costlier per arm than `H100` due to lower `tok/s`)
- **Python / PyTorch / CUDA:** Python `3.12`, `torch==2.14.1+cu130` (`FlexAttention` `BACKEND="FLASH"`, `torch.compile`, `BF16` compute + `FP32` CE logits)
- **Volume:** `tiny-llm-lab-data` (`/vol/shards`, `/vol/inductor_cache`, `/vol/triton_cache`, `/vol/runs`)

### Local Evaluation & Profiling Environment (`$0`)
- **GPU:** `NVIDIA GeForce GTX 1650 Ti` (`sm_75`, `4,096 MiB` total / `~3.451 GiB` usable PyTorch VRAM, Driver `610.91`, PCIe Gen3 ×16)
- **OS / Kernel:** `Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39` (WSL2 Ubuntu `24.04` `ext4` on `D:\WSL\Ubuntu\ext4.vhdx`)
- **Python / PyTorch / CUDA / `lm-eval`:** Python `3.12.3`, `torch==2.14.1+cu130`, CUDA `13.0`, `lm-eval==0.4.13`
- **Eval Precision:** `FP32` (`EFFICIENT` SDPA on `sm_75`; `BF16` and `TritonW4` `g128` profiled uniformly in `M14` with `< 65°C` cooldowns, `throttled=False`)

---

## 2. Dataset, Tokenizer, Canonicalization & Seed Pins (`ADR-012a`)

- **Tokenizer:** `artifacts/tokenizer/tokenizer.json`
  - **SHA-256:** `fe283e53ee35e6daad4e23d01d4fb0304ac3720aa7cfeaab4b8421ffb05c58fd`
  - **Vocab Size:** `16,384` (`pad=0`, `bos=1`, `eos=2`)
- **Engram Canonicalization LUT (`src/data/engram_canon.py`):**
  - `src/data/engram_canon.py` SHA-256: `0170445b2916eca2193b618843b36fd8415c5146267ae4cbea959bd0f63b9044`
  - `logs/engram_canon_audit.json` SHA-256: `500bf1f5d122b0c4516f0cf6f8e44b52344c2fadbfa08731c1a0d32e47e0330d`
  - Generated `canon_ids` LUT (`[16384]`, `int32`) SHA-256: `ef1a342991be4ef97f935025972222f86ac462d0f205f8f05896042cc67252d8`
- **Total Sharded Corpus:** `2,620,010,749` tokens (`28` `uint16` `.bin` shards + `6` `manifest.json` files = `34` files, `4.9G`, `disjoint: true` verified)
- **Training Schedule:** `9,537` steps × `262,144` tok/step = **`2,500,067,328` fresh tokens** (`R_D=0`)
  - Phase 1 (`steps 0..7629`): `100%` `fineweb_train` @ `T=2048` (`B=128`)
  - Phase 2 (`steps 7629..8106`): `100%` `fineweb_train` @ `T=8192` (`B=32`)
  - Phase 3 (`steps 8106..9537`): `50/50` `2K/8K`, `55%` `fineweb_train` + `45%` equal-weight annealing (`finemath-4plus`, `cosmopedia-v2`, `opc-fineweb-code-corpus`)

| Pool | Hugging Face Repo / Subset | Pinned Revision | License | Target Tokens |
| :--- | :--- | :--- | :--- | ---: |
| `fineweb_train` | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | `ODC-By-1.0` | `2,400,000,000` |
| `fineweb_val` | `HuggingFaceFW/fineweb-edu` (`sample-10BT`, shard `013_00000`) | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | `ODC-By-1.0` | `25,000,000` |
| `anneal_math` | `HuggingFaceTB/finemath` (`finemath-4plus`) | `e92b25a616738fe95dc186b64dfb19f9c8525594` | `ODC-By-1.0` | `65,000,000` |
| `anneal_synth` | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) | `3ba9d605774198c5868892d7a8deda78031a781f` | `ODC-By-1.0` | `65,000,000` |
| `anneal_code` | `OpenCoder-LLM/opc-fineweb-code-corpus` (`default`) | `9e8e48e666c226294d6f9e6c2e13f2c84c1c06f3` | `MIT` | `65,000,000` |

- **Seeds:** Training `seed=1337`; `M13` / `eval/pins.yaml` `[0, 1234, 1234, 1234]`; `M12` quantization `seed=42`; Bootstrap `B=2000`, `seed=42`.
- **Hard-Excluded Corpora:** `nvidia/Nemotron-ClimbMix` (`CC BY-NC 4.0`), `HuggingFaceTB/stack-edu` (S3 pointers), `smollm-corpus/python-edu` (S3 pointers), `common-pile/stackv2_edu_filtered`.

---

## 3. Cloud Compute Ledger (`Modal H100 Serverless`, `$0.00` Billed)

| Compute Window | Scope | Metered Cost (USD) | Est. `H100`-hrs | Billed Cost (USD) | Active Apps |
| :--- | :--- | ---: | ---: | ---: | :---: |
| Window 1 (Dec 2026) | `M02`, `M03`, `M06`, `M07`, `M09`, `Arm 0`, `Arm 1` | `$28.26` | `~5.97` | `$0.00` | `0` |
| Window 2 (Dec 31, 2026) | `Arm 3` + `Arm 4 Hero` | `$18.30` | `~3.86` | `$0.00` | `0` |
| Window 3 (Jan 1, 2027) | `Arm 2` | `$8.89` | `~1.88` | `$0.00` | `0` |
| **Grand Total** | **Stage 1 Complete (`M02`–`M11`)** | **`$55.45`** | **`~11.7`** | **`$0.00`** | **`0`** |

### Key Stage 1 App IDs
- **`M02` Sharding (`2.62B` tok):** `ap-DXKzEj4TBTiTyeDQKAVwsw`, `ap-mXH4NZVfz7t9EZnVfai6qc`, `ap-kSoGsTehLtNKAeCyyVXM4V` (`~$0.289`)
- **`M06` Calibration:** `RTX-PRO-6000` (`ap-Gda1frX5w73b0S4aVzsmGC`, `ap-tndefZWdmbu6tU3ilWG1um`, `ap-hZ4HzGUSHSOhopLy5f0xGs`); `H100` (`ap-zteCSYV1hWCbopNqn0qa10`)
- **`M03` Dry-Run:** `ap-HpFir5BfNqnOF5mqEdKoBQ` (`$0.304`)
- **`M07` Pilots (`ADR-010`):** `adamw` (`ap-VXq6tyVNqTCyUIAdqrn7NZ`), `adamw_low` (`ap-88aCKqFffV99Ni29uyVglt`), `muon` (`ap-JGbBtP3MkoyWEvyW0afTmT`), `muon_low` (`ap-GwVTQo4YvfbG6Ka4ddiCOX`), `normuon` (`ap-h9t00fKlqSmUJuwUuFJ1ig`)
- **`M09` Loop Pilots (`ADR-011`):** `ap-o02txfkO06aVIilQ5fpYtw` (`$1.230`)
- **`Arm 0` (`Dense AdamW 6e-4`):** `ap-hG0l3ix27fEMGddbhj9Uk2` + `ap-puWiSrhFn52lb8lyASrBTI` + `ap-r75nQuDJ78hUFbUG3jEV3k` (`~$8.551` est., `ema_val_bpb=0.963579`)
- **`Arm 1` (`Dense Polar5 1.5e-3`):** `ap-I0SUKSO55MOL9hZoXmiBpn` (`$9.033` est., `ema_val_bpb=0.940578`)
- **`Arm 2` (`2+4×3+2 Loop-μP`, `62.14M`):** `ap-9stWRzG3x4mg8c8UyjwRp7` (`$8.512` est., `$8.89` metered, `ema_val_bpb=0.965314`)
- **`Arm 3` (`Dense + Engram`, `112.49M + 134.26M`):** `ap-b0oAIzvH6FIT4iPxiiOIB8` (`$8.643` est., `$8.94` metered, `ema_val_bpb=0.923048`)
- **`Arm 4 Hero` (`2+4×3+2 Loop-μP + Engram`, `62.93M + 134.26M`):** `ap-OTLbTz7ACPMWPfA2UXCQBp` (`$9.279` est., combined `$18.30` w/ Arm 3, `ema_val_bpb=0.943919`)

---

## 4. Methodological Disclosures

1. **Single-Seed Runs (`seed=1337`):** Each full `2.5B`-token arm is a single training seed due to free-credit compute bounds. Tight pairwise deltas (`|ΔBPB| ≤ 0.003` or `95%` bootstrap CI spanning `0`, such as `Arm 2 − Arm 0` and `Arm 4 − Arm 1` on `FineWeb-Val BPB`) are explicitly flagged as statistical ties (`Table 2`).
2. **`22×` Chinchilla Compute-Optimal Regime:** `2.5001B` tokens on `111.7M` dense params corresponds to `22.4×` Chinchilla (`R_D=0`). Absolute scores (`lambada`, `hellaswag`, `PopQA`) reflect a `~22×` budget, not an overtrained `100×+` deployment run.
3. **Iso-FLOP / Iso-GPU-VRAM Framing (Not Parameter-Matched):** `Arm 2`/`Arm 4` trade `−44%` GPU params for `R=3` weight sharing (`2 + 4×3 + 2` = `16` executed layers), and `Arm 3`/`Arm 4` add `134.26M` offloaded Host-RAM `Engram` lookup params (`0` bytes GPU table VRAM at inference via `pinned_h2d` / `mapped_uva`).
4. **Month 1 vs Month 2 `ShapeBatchedMuon` Training `tok/s`:** `Arm 2`–`Arm 4` ran after commit `78b90b0` (eliminating eager CWD/stack/transpose copies in `ShapeBatchedMuon`), explaining why `Arm 3` (`421.5K tok/s`) trained faster on `H100` than `Arm 1` (`385.8K tok/s`). All arms saw identical tokens, FLOP schedule, LR, and optimizer math.

---

## 5. Key Git Commit History (Stage 1 Milestones)
- `d6fec1b` — `docs: add v1.5 backlog, ADR-023 Stage 2 hardening, and clarify Muse ban`
- `b7ad99f` — `fix(stage1): Month 2 checkpoint/engram/GPTQ safety and shared eval/M15 loader`
- `18606db` — `feat(wave2): add idempotent M15 report/plot pipeline with PENDING_MONTH_2 slots`
- `0212457` — `feat(wave1): CURRENT_STATE, M2 guards, PopQA n=1000, and SV-spectrum/X-outlier analysis`
- `987b996` — `feat(m09): run P7a-b loop pilots on H100 and lock ADR-011 (P7a Loop-muP)`
- `c089298` — `eval(m12-m14): local $0 Arm 0 vs Arm 1 evaluation wave and CLOUD_QUEUE results`
- `6cea3c4` — `results(s1): complete Arm 1 (Dense Polar5 1.5e-3, ema_final val_bpb=0.940578)`

---

## 6. Local Artifact & Log Inventory

### EMA Final Checkpoints (`artifacts/checkpoints/`, gitignored, `2.8G` total)
- `arm0_ema_final.pt` (`427M`, `178` tensors, `111,700,736` params, `71` EMA updates, `has_nan=False`)
- `arm1_ema_final.pt` (`427M`, `178` tensors, `111,700,736` params, `71` EMA updates, `has_nan=False`)
- `arm2_ema_final.pt` (`238M`, `90` tensors, `62,142,208` params, `71` EMA updates, `has_nan=False`)
- `arm3_ema_final.pt` (`942M`, `185` tensors, `246,755,200` params, `71` EMA updates, `has_nan=False`)
- `arm4_ema_final.pt` (`753M`, `97` tensors, `197,196,672` params, `71` EMA updates, `has_nan=False`)

### Training Logs (`logs/`)
- `arm{0_dense_adamw,1_dense_muon,2_loop_lpt,3_dense_engram,4_hero_dualspine}_summary.json`
- `s1_arm{0_dense_adamw,1_dense_muon,2_loop_lpt,3_dense_engram,4_hero_dualspine}_metrics.jsonl` (`9,537` steps each)
- `pilots/{adamw,adamw_low,muon,muon_low,normuon,loop}_summary.json`

### Evaluation & Profiling Logs (`logs/eval/`)
- `M12`: `m12_arm0_vs_arm1_quant.json`, `m12_arm2_loop_lpt_quant.json`, `m12_arm3_dense_engram_quant.json`, `m12_arm4_hero_dualspine_quant.json`
- `M13`: `m13_arm0_eval.json`, `m13_arm1_eval.json`, `m13_arm0_vs_arm1_eval.json`, `m13_arm2_loop_lpt_eval.json`, `m13_arm3_dense_engram_eval.json`, `m13_arm4_hero_dualspine_eval.json`
- `M14` (uniform `throttled=False` re-run): `m14_arm0_vs_arm1_sm75.json`, `m14_arm2_loop_lpt_sm75.json`, `m14_arm3_dense_engram_sm75.json`, `m14_arm4_hero_dualspine_sm75.json`
- `GateRQ Accuracy`: `m14_gaterq_accuracy_arm3_arm4.json`
- `Bootstrap 95% CIs`: `m15_bootstrap_cis.json`
- `PopQA`: `popqa_arm0_vs_arm1.json`, `popqa_arm2_loop_lpt.json`, `popqa_arm3_dense_engram.json`, `popqa_arm4_hero_dualspine.json`
- `SV-Spectrum`: `sv_spectrum_arm0_vs_arm1.json`, `sv_spectrum_arm2_loop_lpt.json`, `sv_spectrum_arm3_dense_engram.json`, `sv_spectrum_arm4_hero_dualspine.json`
- `Engram Unplug BPB`: `engram_unplug_bpb_arm3_arm4.json`

### Report Outputs (`reports/m15/`)
- `fig1_lr_bowls_adr010_adr011.{png,svg}`
- `fig2_training_curves.{png,svg}`
- `fig3_m13_popqa_bars.{png,svg}`
- `fig4_sv_rank_vs_m12_quant.{png,svg}`
- `tables.md`, `tables.tex` (4 complete tables, `0` `PENDING_MONTH_2`, `0` `n/a`), `PROVENANCE.md`
