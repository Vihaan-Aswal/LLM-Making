# Stage 1 `M15` Auto-Generated Summary Tables

## Table 1 — Master 5-Arm Pretraining & `M13` Summary
*(M12 `ΔBPB` evaluated on `EleutherAI/lambada_openai` test, disjoint `32×512` split, `61,420` UTF-8 bytes; looped core = `2 + 4×3 + 2` `LPT ω=128`.)*

| Arm | EMA `val_bpb` | `lambada_openai` PPL | `hellaswag` `acc_norm` | `8K` Needle `EM / lp` | `Fact / Manip` EM | PopQA `lp (HF / LT)` | SV `eff_rank` | `M12 ΔBPB (RTN / GPTQ / Traj)` | Est. USD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Arm 0 (Dense AdamW) | `0.963579` | `92.51` | `0.3029` | `0.9930 / -0.68` | `0.41` / `0.027` | `-14.30 / -15.78` | `345.43` | `+0.0167 / +0.0056` | `~$8.55` |
| Arm 1 (Dense Polar5) | `0.940578` | `64.27` | `0.3181` | `1.0000 / -0.60` | `0.37` / `0.090` | `-13.77 / -16.06` | `410.68` | `+0.0325 / +0.0057` | `$9.03` |
| Arm 2 (2+4×3+2 Loop-μP) | `0.965314` | `80.82` | `0.3056` | `0.9970 / -0.59` | `0.38` / `0.030` | `-14.74 / -16.40` | `401.82` | `+0.0453 / +0.0206 / +0.0114` | `$8.51` |
| Arm 3 (Dense+Engram) | `0.923048` | `53.87` | `0.3275` | `0.9950 / -0.71` | `0.61` / `0.073` | `-13.54 / -15.25` | `401.25` | `+0.0284 / +0.0040` | `$8.64` |
| Arm 4 (2+4×3+2 Hero) | `0.943919` | `70.02` | `0.3173` | `0.9950 / -0.92` | `0.44` / `0.030` | `-13.51 / -15.74` | `390.31` | `+0.0322 / +0.0250 / +0.0080` | `$9.28` |

## Table 2 — Paired Bootstrap 95% CIs (`B=2000`, `seed=42`)
*(FineWeb-Val BPB over 64 disjoint 512-tok chunks; PopQA `n=1,000`; Needle `n=100` stratified; HellaSwag analytical two-proportion binomial from `n=10,042`. `|ΔBPB| ≤ 0.003` or CI crossing `0` marked **TIE**.)*

| Pairwise Contrast | `Δ FineWeb-Val BPB` | `Δ PopQA HF lp` | `Δ PopQA LT lp` | `Δ Needle lp (n=100)` | `Δ HellaSwag norm` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Arm 1 - Arm 0 (Polar5 vs AdamW) | `-0.0228 [-0.0257, -0.0200]` (**SIG**) | `+0.53 [+0.37, +0.69]` | `-0.28 [-0.41, -0.15]` | `+0.066 [-0.000, +0.132]` | `+0.0151 [+0.0023, +0.0279]` |
| Arm 2 - Arm 0 (Loop-μP vs Dense AdamW) | `+0.0009 [-0.0020, +0.0039]` (**TIE**) | `-0.44 [-0.59, -0.28]` | `-0.63 [-0.78, -0.48]` | `+0.075 [-0.006, +0.153]` | `+0.0027 [-0.0100, +0.0154]` |
| Arm 3 - Arm 1 (Engram on Dense) | `-0.0187 [-0.0217, -0.0157]` (**SIG**) | `+0.23 [+0.03, +0.44]` | `+0.80 [+0.66, +0.96]` | `-0.131 [-0.208, -0.053]` | `+0.0095 [-0.0035, +0.0224]` |
| Arm 4 - Arm 2 (Engram on Loop-μP) | `-0.0215 [-0.0245, -0.0185]` (**SIG**) | `+1.23 [+1.01, +1.46]` | `+0.66 [+0.50, +0.83]` | `-0.378 [-0.471, -0.287]` | `+0.0117 [-0.0012, +0.0245]` |
| Arm 4 - Arm 1 (Hero vs Dense Polar5) | `+0.0023 [-0.0005, +0.0049]` (**TIE**) | `+0.26 [+0.06, +0.46]` | `+0.32 [+0.14, +0.50]` | `-0.369 [-0.478, -0.263]` | `-0.0008 [-0.0137, +0.0121]` |

## Table 3 — Uniform `M14` `sm_75` Profile (`throttled=False`) & `GateRQ` Accuracy

| Arm | Mode | `KV B/tok` | `torch_alloc MiB` | `smi MiB` | `tok/s` | Throttled |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Arm 0 (Dense AdamW) | `fp32` | `24,576` | `460.6` | `785` | `32.18` | `False` |
| Arm 0 (Dense AdamW) | `bf16` | `12,288` | `255.5` | `539` | `20.33` | `False` |
| Arm 0 (Dense AdamW) | `triton_w4` | `—` | `145.4` | `435` | `22.65` | `False` |
| Arm 1 (Dense Polar5) | `fp32` | `24,576` | `460.6` | `765` | `29.31` | `False` |
| Arm 1 (Dense Polar5) | `bf16` | `12,288` | `255.5` | `539` | `18.68` | `False` |
| Arm 1 (Dense Polar5) | `triton_w4` | `—` | `145.4` | `435` | `22.23` | `False` |
| Arm 2 (2+4×3+2 LPT) | `fp32` | `12,288` | `269.5` | `569` | `31.40` | `False` |
| Arm 2 (2+4×3+2 LPT) | `bf16` | `6,144` | `169.2` | `457` | `19.63` | `False` |
| Arm 2 (2+4×3+2 LPT) | `triton_w4` | `—` | `118.9` | `405` | `21.17` | `False` |
| Arm 3 (Dense+Engram) | `fp32` | `24,576` | `464.8` | `791` | `29.32` | `False` |
| Arm 3 (Dense+Engram) | `bf16` | `12,288` | `257.2` | `543` | `17.34` | `False` |
| Arm 3 (Dense+Engram) | `triton_w4` | `—` | `145.9` | `441` | `21.07` | `False` |
| Arm 3 (Dense+Engram) | `fp32_mapped_uva_fp16_ovl` | `—` | `464.8` | `787` | `26.67` | `False` |
| Arm 3 (Dense+Engram) | `fp32_pinned_h2d_fp16` | `—` | `465.0` | `669` | `26.07` | `False` |
| Arm 3 (Dense+Engram) | `fp32_pinned_h2d_int8` | `—` | `464.9` | `669` | `24.47` | `False` |
| Arm 3 (Dense+Engram) | `fp32_gaterq` | `—` | `488.4` | `707` | `25.98` | `False` |
| Arm 4 (2+4×3+2 Hero) | `fp32` | `12,288` | `273.2` | `453` | `26.52` | `False` |
| Arm 4 (2+4×3+2 Hero) | `bf16` | `6,144` | `170.8` | `345` | `17.73` | `False` |
| Arm 4 (2+4×3+2 Hero) | `triton_w4` | `—` | `119.5` | `291` | `19.85` | `False` |
| Arm 4 (2+4×3+2 Hero) | `fp32_mapped_uva_fp16_ovl` | `—` | `273.2` | `469` | `26.85` | `False` |
| Arm 4 (2+4×3+2 Hero) | `fp32_pinned_h2d_fp16` | `—` | `273.4` | `467` | `26.67` | `False` |
| Arm 4 (2+4×3+2 Hero) | `fp32_pinned_h2d_int8` | `—` | `273.3` | `467` | `25.54` | `False` |
| Arm 4 (2+4×3+2 Hero) | `fp32_gaterq` | `—` | `297.3` | `485` | `26.32` | `False` |

### Table 3b — `GateRQ` vs `INT8` vs `FP16` Engram Accuracy (`lambada_openai` `32×512` & `PopQA n=1,000`)

| Arm | Backend | Table VRAM MiB | Host RAM MiB | `ΔBPB vs FP16` | `ΔPopQA lp (HF / LT)` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Arm 3 (Dense+Engram) | `fp16` | `0.00` | `256.09` | `+0.000000` | `+0.000 / +0.000` |
| Arm 3 (Dense+Engram) | `int8` | `0.00` | `136.05` | `-0.000004` | `+0.000 / -0.001` |
| Arm 3 (Dense+Engram) | `gaterq_1bit` | `24.01` | `136.05` | `+0.008866` | `-0.606 / -0.151` |
| Arm 3 (Dense+Engram) | `gaterq_refined` | `24.01` | `136.05` | `+0.000004` | `+0.001 / +0.000` |
| Arm 4 (2+4×3+2 Hero) | `fp16` | `0.00` | `256.09` | `+0.000000` | `+0.000 / +0.000` |
| Arm 4 (2+4×3+2 Hero) | `int8` | `0.00` | `136.05` | `-0.000007` | `-0.000 / -0.001` |
| Arm 4 (2+4×3+2 Hero) | `gaterq_1bit` | `24.01` | `136.05` | `+0.011205` | `-0.730 / -0.206` |
| Arm 4 (2+4×3+2 Hero) | `gaterq_refined` | `24.01` | `136.05` | `-0.000002` | `-0.001 / -0.001` |

## Table 4 — `α_t = 0` Causal Engram Unplug & `M12` Looped Settling Audit

| Arm | `ΔBPB` (`lambada 32×512`) | `Δfactual_lp` | `Δmanip_lp` | `Δneedle_lp` | `|Δfact| / |Δneedle|` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Arm 3 (Dense+Engram) | `+0.1382` | `-1.5659` | `-0.6742` | `-0.2210` | **`7.1×`** |
| Arm 4 (2+4×3+2 Hero) | `+0.1438` | `-1.8551` | `-0.4798` | `-0.0283` | **`65.6×`** |

### Table 4b — `M12` Looped Settling Audit (`max_loops=6`, `t=1..6`)

| Arm | Quant Method | Max Contraction Ratio | Final Ratio (`t=5→6`) | Diverged |
| :--- | :--- | :---: | :---: | :---: |
| Arm 2 (2+4×3+2 LPT) | `fp32` | `1.4902` | `1.0212` | `False` |
| Arm 2 (2+4×3+2 LPT) | `rtn` | `1.5502` | `1.0296` | `True` |
| Arm 2 (2+4×3+2 LPT) | `gptq_1step` | `1.4653` | `1.0214` | `False` |
| Arm 2 (2+4×3+2 LPT) | `trajectory_gptq` | `1.4956` | `1.0224` | `False` |
| Arm 4 (2+4×3+2 Hero) | `fp32` | `1.3982` | `0.9665` | `False` |
| Arm 4 (2+4×3+2 Hero) | `rtn` | `1.4273` | `0.9683` | `False` |
| Arm 4 (2+4×3+2 Hero) | `gptq_1step` | `1.3811` | `0.9717` | `False` |
| Arm 4 (2+4×3+2 Hero) | `trajectory_gptq` | `1.3969` | `0.9667` | `False` |
