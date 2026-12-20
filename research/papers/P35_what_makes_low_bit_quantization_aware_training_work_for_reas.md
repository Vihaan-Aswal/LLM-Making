# P35 What Makes Low-Bit Quantization-Aware Training Work for Reasoning LLMs? A Systematic Study
- **Source Type:** Primary Paper
- **Authors / Lab / Origin:** Keyu Lv*, Manyi Zhang*, Xiaobo Xia, Jingchen Ni, Shannan Yan, Xianzhi Yu, Lu Hou, Chun Yuan#, Haoli Bai# (*equal contribution, #corresponding, PDF p.1) | Shenzhen International Graduate School, Tsinghua University; Huawei Technologies; National University of Singapore (PDF p.1) | China (manifest origin; +Singapore affiliation) | Jan 2026 (`arXiv:2601.14888v1 [cs.LG] 21 Jan 2026`, PDF p.1; 14 PDF pages incl. References/App. A.1–A.8)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2601.14888 | https://arxiv.org/pdf/2601.14888 | https://arxiv.org/html/2601.14888 | `research/pdfs/P35_2601.14888_reasoningqat.pdf` (6,938,340 B, 14 pp.) | `research/pdfs/P35_2601.14888_reasoningqat.html` (269,390 B) | `research/pdfs/P35_extracted.txt` (54,829 B, `pypdf` full-text, read Abstract, §§1–5, Limitations, App. A.1–A.8, Tables 1–13, Figs. 1–6 captions/text). No code/repository URL is printed in the read primary — any implementation must be written from Tables 6–7 (§3).
- **Pillar(s):** Pillar 7 (Primary — quantization/QAT vs PTQ for reasoning deployment), Pillar 6 (Secondary — KD cold-start then GRPO on the quantized student)
- **Project Stage Relevance:** Stage 2 (Tiny Specialist, 0.6B–4B) — tested exactly at Qwen3-0.6B, DeepSeek-R1-Distill-Qwen-1.5B, Qwen3-4B (§3.1, Table 3); Stage 1 (100M–150M from scratch) **untested** — no model <0.6B, no from-scratch pretraining run (§5)
- **Recency & Supersession Check:** Current Dec 2026 low-bit reasoning-QAT workflow study (v1, Jan 2026). Authors state (§4, intro to workflow) "this section does not propose a new algorithm; rather, it validates our findings" — the contribution is the dependency order **PTQ init → KD recovery → cold-start GRPO**, not a new quantizer. It supersedes PTQ-only (RTN/GPTQ/AWQ) at 2–3 bit for reasoning math in its own tests (Table 3), but GPTQ remains a load-bearing *ingredient* (§4.3/Table 8), so it does not supersede GPTQ as a component. No venue line in the arXiv v1 PDF. All benchmark numbers below are **Self-Reported** (author-run; LightEval+vLLM, §3.1; no independent replication reported).
- **Verification Status:** Full Text + Ablations Verified (14-page PDF via `pypdf` + arXiv HTML cross-checked for Tables 6–7 headers; §§1–5, Eqs. 1 + STE rule in §2, Tables 1–13, App. A.1–A.5 read). Figure-internal curve points (Figs. 1–5) beyond values quoted in captions/text are NOT STATED here (no figure-image reading this run). Recomputed differences are tagged **Derived**; the paper's "%" headline figures that are actually percentage-point differences are flagged, never silently repeated.

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** At 3-bit/2-bit weight-only quantization, PTQ collapses reasoning (e.g. Qwen3-0.6B W3G128 GPTQ MATH-500 **13.27** vs BF16 **74.00**, Table 3), and plain RL on the collapsed policy cannot rescue it. **Reasoning-QAT** — (1) GPTQ-PTQ initialization of the latent weights, (2) knowledge distillation from the model's own full-precision version (KL on output distributions, §3.1) with fake quantization in the forward pass, (3) GRPO only after KD has restored a viable policy — recovers most of the loss at 3-bit and non-trivial accuracy at 2-bit across 0.6B/1.5B/4B (Table 3). On Qwen3-0.6B W3G128 MATH-500 the authors' headline "+44.53% over GPTQ" (Abstract; §1; §4.2) is exactly **57.80 − 13.27 = 44.53 percentage points** (**Derived** check against Table 3; relative gain would be +335.6%, Derived — do not quote 44.53% as a relative %).
- **Why an ML Researcher Cares:** It isolates *which* ingredient is load-bearing at low bit and in what order: GPTQ init alone moves the R1-Qwen-1.5B W3 factorial average from **10.41 → 52.42** (**Derived** from Table 8; authors state +42.01%, App. A.2), KD beats SFT consistently and far more so on RL-trained backbones (Table 1), and GRPO adds only **+2.06** after KD but collapses without the cold start (Tables 2, 5, 8). It also shows PTQ-vs-QAT data-domain alignment (calibration = training domain) controls convergence speed (Fig. 5, §3.5).
- **Supersedes / Competes With:** Supersedes PTQ-only RTN/GPTQ/AWQ at W3/W2 for reasoning math (Table 3) and beats reproduced general-LLM QAT baselines EfficientQAT/BitDistiller on R1-Qwen-1.5B W3 (Table 4: **58.51** vs 53.76 / 57.06, 3-benchmark AVG). It does **not** supersede GPTQ — GPTQ is Step 1 of the workflow (§4.1). Appendix A.3/A.5 extend the same workflow to W4A4KV4 with FlatQuant initialization (Table 9); QuaRot initialization fails at the RL stage there (Tables 12–13).

## 2. First-Principles Mechanism (Zero Buzzword Soup)
- **Why PTQ breaks reasoning first (§1, §2.1, Fig. 1):** 4-bit group-128 weight quantization is near-lossless, but at 3-bit the drops on reasoning tasks dwarf non-reasoning drops. For R1-Qwen-1.5B at GPTQ W3G128 (Fig. 1/§2.1): AIME-120 **−11.67**, MATH-500 **−12.80**, vs Winogrande **−1.03**, HellaSwag **−3.13** (paper typesets %↓ in §2.1; these are pp differences). Mechanistically (authors' framing): long-chain reasoning compounds per-token errors across hundreds/thousands of generated tokens, so a perturbation that is invisible on a one-token commonsense label destroys the trajectory. PTQ has no training signal to re-route around the quantization error (§2.1).
- **Why QAT can work, and why RL alone cannot (§2.2, §3.4):** QAT puts fake quantization on weights/activations in the forward pass and optimizes the *quantized* model's loss, passing gradients to latent full-precision weights with a straight-through estimator (STE, §2.2). But RL (GRPO) on a severely degraded quantized policy "often fails to explore valid reasoning trajectories under quantization noise" (§1): rewards are near-zero-density because samples are invalid, so there is no gradient signal. KD first restores sampling validity by matching the FP teacher's output distribution (§3.1, §4.1 Step 2); only then does GRPO get rewardable trajectories. Table 2 (§3.4): RTN+GRPO direct AVG **10.84** vs RTN alone **10.41** vs RTN+KD+GRPO **56.79** (R1-Qwen-1.5B, W3G128, 3-benchmark AVG) — RL without cold start is inert, with cold start it is the final +1.29 (RTN init) / +2.06 (GPTQ init) (Table 8/App. A.2, §4).
- **Why KD > SFT here (§3.2, Table 1):** Authors hypothesize (stated as hypothesis, §3.2) KD's distributional matching "provides smoother signals… preserving uncertainty structure better than hard-label SFT." Empirically KD's drop vs BF16 is paradigm-consistent (R1-1.5B **−8.06**, Qwen3-4B **−9.26**) while SFT's is not (**−10.51** vs **−21.40**) — hard-label CE on teacher traces appears to fight the RL-trained model's output geometry more. This is an empirical regularity in 2 backbones, not a theorem.
- **Why PTQ init and domain alignment matter (§3.3, §3.5, Figs. 2, 5):** GPTQ's Hessian-compensated latent weights start QAT from a far better basin (higher starting accuracy, lower loss, faster convergence, Fig. 2), so fewer KD steps are spent undoing catastrophic quantization error. If the QAT training domain differs from the PTQ calibration domain, the model must "readjust" the PTQ solution: `numina(cal)+wiki(train)` starts strong then drops sharply and recovers slowly past 5k+ steps, while matched `numina+openr1` converges earliest and `wiki+wiki` ends lowest (Fig. 5, §3.5). No numeric endpoints for Fig. 5 are printed — ordering/speed claims only.

## 3. Exact Method, Math & Implementation Spec
```
Quantization (§2.1, Eq. 1):
  W_int = clip( round(W·s) + z, Qmin, Qmax )                                     (1)
  symmetric:  s = max(|W|) / (2^(N-1) - 1),  z = 0
  asymmetric: s = (max(W) - min(W)) / (2^(N-1)),  z = round(-min(W)/s)
  [denominators as typeset in PDF §2.1; reproduced as printed]
  dequantized weight for forward:  Ŵ = s · (W_int - z)                            (§2.1)
  QAT forward: fake-quantize to Ŵ (weights) or Ŷ/X̂ (activations) per linear layer,
               optimize L(Ŵ)                                                      (§2.2)
  STE backward (§2.2, unnumbered):
    ∂L/∂W = ∂L/∂Ŵ · 1[ Qmin ≤ W/s ≤ Qmax ]   [indicator as printed in §2.2]
  Clipping beyond Eq. 1: the clip(·,Qmin,Qmax) range is the only clipping stated
  for weight-only QAT. No learnable clipping / LSQ scale learning is stated for
  W3/W2 weight-only runs (§3.1). For W4A4 only: FlatQuant transformation matrices
  and clipping factors get separate LRs (5e-5 / 5e-4, App. A.3).

KD objective (§3.1, NO numbered equation printed):
  "the quantized model serves as the student and is trained to match the output
   distribution of the full-precision teacher by minimizing KL divergence" (§3.1)
  Teacher = "the original full-precision model" (§4.1 Step 2) — i.e. the FP version
  of the SAME backbone (self-distillation), not a larger external teacher.
  NOT STATED: KL direction formula, temperature, CE/KL mixing coefficient α,
  sequence-level vs token-level reduction. Any reimplementation must choose and
  ablate these locally (§8); do not attribute a specific KL form to this paper.
SFT objective (§3.1): standard cross-entropy. RL (§3.1, §4.1 Step 3): GRPO
  (Shao et al. 2024 in §3.1; cited as Guo et al. 2025 in §4.1) with correctness rewards (§3.4). NO GRPO equation, clip ε,
  or KL-to-reference coefficient is printed.
```
- **Workflow (§4.1, Fig. 6):**
```
FP model ──GPTQ PTQ──► latent-weight init ──KD (fake-quant fwd, STE)──► cold-start policy ──GRPO──► Reasoning-QAT
  Step 1 PTQ init (§4.1)        Step 2 KD from FP self-teacher (§4.1)     Step 3 cold-start RL (§4.1)
  "model still retains            "align output distribution with FP       "avoids collapse… reliable
   continuous weights" (§4.1)     model… serves as cold-start actor"       optimization" (§4.1)
```
- **Quantization scope/settings (§3.1):** all linear layers quantized **excluding token embedding and lm_head**; primary settings **W3G128 and W2G128** (3-bit / 2-bit weight-only, group size 128); initializations: symmetric RTN baseline vs asymmetric GPTQ (§3.1). Full results also under joint **W4A4** (Appendix A.3, Table 9 as W4A4KV4). Weight-activation vs weight-only distinction is §2.1: weight-only stores Ŵ and dequantizes for compute; W-A additionally stores/computes activations in low-bit integers.
- **Models & data (§3.1):** SFT-paradigm representative **DeepSeek-R1-Distill-Qwen-1.5B**; RL-paradigm **Qwen3-0.6B and Qwen3-4B**. Phase-1 (SFT/KD) and Phase-2 (RL) training both on **OpenR1-Math** (94k problems, default subset; traces are DeepSeek-R1 generations over NuminaMath-1.5 problems, §3.5 fn.1). Domain study (§3.5): calibration ∈ {Wikitext2, NuminaMath-1.5} × QAT data ∈ {Wikitext2, OpenR1-Math}. W4A4 KD (§A.3): 48,000 OpenR1-Math sequences, seq len 8,192, FlatQuant transform init, per-channel symmetric weights / per-token asymmetric activations.
- **Evaluation (§3.1, exact):** LightEval + vLLM backend; temperature **0.6**, top-p **0.95**, max generated tokens **32,768**; reported as average over **3 random seeds** (no SD/CI printed in Tables 1–9). Benchmarks: AIME-120 (120 problems, AIME 2022–2025), MATH-500, GSM8K, GPQA-Diamond, LiveCodeBench; plus HellaSwag/PIQA/Winogrande for general-domain checks (App. A.4, Tables 10–11).
- **Exact hyperparameters (App. A.1, Tables 6–7):**

| Item | Phase 1 — Cold start KD/SFT (Table 6) | Phase 2 — GRPO RL (Table 7) |
|---|---|---|
| Optimizer | Adam, β=(0.9, 0.95) | Adam, β=(0.9, 0.95) |
| Peak LR | W3 RTN-init (SFT&KD): **2e-5**; W3 GPTQ-init (SFT&KD): **1e-6**; W2 GPTQ-init KD: **5e-5** (column order verified in HTML Table 6) | **5e-7** |
| Schedule / warmup | Cosine decay / 180 steps | Cosine / 8 steps |
| Batch / accum / steps | Global batch **32**, grad accum **4**, **6,000 steps** (all 5 columns) | Batch **64**, grad accum **4**, **250 steps** |
| Rollout | — (seq len for weight-only NOT STATED) | Group size **8**, max len **32,768** |
| W4A4 extras (A.3) | std weights LR **1e-6**; FlatQuant transforms **5e-5**; clipping factors **5e-4** | "consistent with Table 7" (printed as "details provided in 7", A.3) |

  Hardware, wall-clock training time, and GPTQ calibration set size for the weight-only main runs are **NOT STATED** in the read primary (calibration *domain* is studied in §3.5; exact calibration token counts are not).

## 4. Verified Empirical Evidence & Ablations
All numbers **Self-Reported** (author-run, §3.1 protocol). "Drop↓" = AVG(Base) − AVG(BF16) in percentage points as printed (Table 3). Two different AVG definitions exist: Table 3/9 AVG = mean of 5 benchmarks (AIME/MATH/GSM8K/GPQA/LCB); Tables 1/2/4/5/8 AVG = mean of 3 (AIME/MATH/GSM8K) — do not cross-compare without noting this.

### 4.1 Main results — Table 3 reproduced exactly (weight-only PTQ vs Reasoning-QAT)
| Model | Bits | Method | AIME-120 | MATH-500 | GSM8K | GPQA-D. | LCB | AVG | Drop↓ |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | BF16 | — | 11.11 | 74.00 | 79.00 | 28.45 | 12.94 | 41.10 | — |
| | W3G128 | RTN | 0.00 | 0.80 | 0.30 | 24.24 | 0.00 | 5.07 | −36.03 |
| | | GPTQ | 0.00 | 13.27 | 23.33 | 26.43 | 0.00 | 12.61 | −28.49 |
| | | AWQ | 0.00 | 5.20 | 10.01 | 26.77 | 0.00 | 8.40 | −32.70 |
| | | **Reasoning-QAT** | **3.89** | **57.80** | **67.02** | 27.78 | 1.87 | **31.67** | **−9.43** |
| | W2G128 | GPTQ | 0.00 | 0.60 | 0.13 | 0.84 | 0.00 | 0.31 | −40.79 |
| | | AWQ | 0.00 | 0.00 | 0.00 | 23.91 | 0.00 | 4.78 | −36.32 |
| | | **Reasoning-QAT** | **0.56** | **20.20** | **30.33** | 25.25 | 0.00 | **15.27** | **−25.83** |
| R1-Qwen-1.5B | BF16 | — | 21.67 | 84.40 | 84.61 | 36.87 | 16.04 | 48.72 | — |
| | W3G128 | RTN | 0.83 | 15.00 | 15.39 | 19.19 | 0.00 | 10.08 | −38.64 |
| | | GPTQ | 10.00 | 71.60 | 75.66 | 23.74 | 9.33 | 38.07 | −10.65 |
| | | AWQ | 3.33 | 48.80 | 65.81 | 37.88 | 4.85 | 32.13 | −16.58 |
| | | **Reasoning-QAT** | **16.39** | **79.80** | **79.35** | 30.30 | 10.45 | **43.26** | **−5.46** |
| | W2G128 | GPTQ | 0.00 | 3.67 | 2.86 | 21.89 | 0.00 | 5.68 | −43.04 |
| | | AWQ | 0.00 | 0.00 | 0.00 | 25.08 | 0.00 | 5.02 | −43.70 |
| | | **Reasoning-QAT** | **5.15** | **55.00** | **55.02** | 25.75 | 0.00 | **28.18** | **−20.54** |
| Qwen3-4B | BF16 | — | 58.89 | 95.33 | 94.49 | 56.06 | 48.38 | 70.63 | — |
| | W3G128 | RTN | 0.00 | 1.40 | 0.99 | 10.60 | 0.00 | 2.60 | −68.03 |
| | | GPTQ | 34.17 | 90.07 | 91.74 | 38.05 | 20.77 | 54.96 | −15.67 |
| | | AWQ | 25.00 | 87.00 | 90.07 | 37.88 | 19.03 | 51.80 | −18.83 |
| | | **Reasoning-QAT** | **41.11** | **93.47** | **93.48** | 45.79 | 38.06 | **62.38** | **−8.25** |
| | W2G128 | GPTQ | 0.00 | 4.80 | 5.28 | 20.70 | 0.00 | 6.16 | −64.47 |
| | | AWQ | 0.00 | 0.00 | 0.00 | 25.59 | 0.00 | 5.12 | −65.61 |
| | | **Reasoning-QAT** | **22.78** | **78.27** | **82.96** | 25.42 | 0.00 | **41.89** | **−28.74** |

  (No RTN row is printed for W2G128 in Table 3 — PTQ baselines at 2-bit are GPTQ+AWQ only, §4.2.)
- **Headline check (§4.2, Table 3):** Qwen3-0.6B W3 MATH-500 GPTQ **13.27** → Reasoning-QAT **57.80**; difference **44.53 pp** (**Derived**: 57.80−13.27). The paper phrases this as "surpasses GPTQ by 44.53% on MATH-500" (Abstract, §1) and "increases from 12.61% (GPTQ) to 31.67%" for the 5-benchmark AVG (§4.2) — both are point differences on %-of-problems scores, not relative percentages.
- **2-bit recovery claim, exact scope (§4.2):** "recovers non-trivial reasoning accuracy, with particularly large gains on math datasets" — R1-1.5B MATH-500 GPTQ **3.67 → 55.00**; Qwen3-4B MATH-500 **4.80 → 78.27**, AIME-120 → **22.78** (Table 3 values). It is **partial recovery on math**, not BF16 parity: 5-benchmark AVG drops at W2 remain **−25.83 / −20.54 / −28.74** (0.6B/1.5B/4B), and LiveCodeBench collapses to **0.00** for Reasoning-QAT at W2 on all three models (Table 3). Retention of BF16 AVG at W2 (Derived: RQ÷BF16) = **37.2%** (0.6B), **57.8%** (1.5B), **59.3%** (4B); at W3 = **77.1% / 88.8% / 88.3%** — the smallest model is hurt disproportionately at 2-bit.

### 4.2 QAT-objective ablation — Table 1 (W3G128, 3-benchmark AVG)
| Model | BF16 AVG | RTN | SFT (drop) | KD (drop) |
|---|---|---|---|---|
| R1-Qwen-1.5B (SFT-trained) | 63.56 | 10.41 (−53.15) | 53.05 (−10.51) | **55.50 (−8.06)** |
| Qwen3-4B (RL-trained) | 82.90 | 0.80 (−82.10) | 61.50 (−21.40) | **73.64 (−9.26)** |

  RTN+SFT and RTN+KD rows here match Table 8 rows #2/#3 exactly (55.50/53.05 etc.), i.e. Table 1's SFT/KD arms are RTN-initialized (**Derived** cross-table match, values identical).

### 4.3 Load-bearing ranking — factorial ablation Tables 5/8 (R1-Qwen-1.5B, W3G128, 3-benchmark AVG)
| Config | AIME-120 | MATH-500 | GSM8K | AVG |
|---|---|---|---|---|
| BF16 | 21.67 | 84.40 | 84.61 | 63.56 |
| RTN alone | 0.83 | 15.00 | 15.39 | 10.41 |
| GPTQ alone (PTQ init) | 10.00 | 71.60 | 75.66 | 52.42 |
| GPTQ + SFT | 14.17 | 75.53 | 76.12 | 55.27 |
| GPTQ + KD | 13.89 | 78.20 | 77.26 | 56.45 |
| **GPTQ + KD + GRPO** | **16.39** | **79.80** | **79.35** | **58.51** |

  Full 9-row factorial (RTN+#2–4) is Table 8/App. A.2. Marginal effects (authors App. A.2; pp differences **Derived**-checked): **(1) PTQ init is the giant lever**: GPTQ vs RTN alone **+42.01** (52.42−10.41). **(2) KD> SFT is real but small once init is fixed**: **+1.18** under GPTQ (56.45−55.27), **+2.45** under RTN (55.50−53.05); KD also converges faster than SFT under GPTQ init (Fig. 3, qualitative). **(3) GRPO after KD**: **+2.06** under GPTQ (58.51−56.45), **+1.29** under RTN (56.79−55.50). **(4) GRPO without KD cold start ≈ nothing**: RTN+GRPO **10.84** vs RTN **10.41** (Table 2, §3.4; §3.4 text "≈46%" ≈ 56.79−10.84 = **45.95 pp**, Derived). Note: App. A.2's row-number citations for the KD-vs-SFT differences appear mis-typed (values are correct against Table 8; row refs are not) — cite values, not those row pointers.
- **Vs reproduced QAT baselines (Table 4, R1-1.5B W3G128, same protocol):** Standard SFT-QAT **53.05**, EfficientQAT **53.76**, BitDistiller **57.06**, Reasoning-QAT **58.51** (3-benchmark AVG). Authors: "+4.75% over EfficientQAT and +1.45% over BitDistiller" (§4.2) — again **pp** (58.51−53.76=4.75, Derived).
- **RL dynamics (Fig. 4, §3.4, qualitative only):** after KD cold start, GRPO simultaneously ↑reward/↓response-length (Fig. 4a), ↓entropy (Fig. 4b), ↑accuracy/↓length (Fig. 4c). Authors hypothesize entropy reduction helps resist quantization noise (§3.4). **No numeric length/entropy table is printed.**
- **Domain alignment (Fig. 5, §3.5, qualitative only):** matched `numina+openr1` converges earliest and highest; `wiki+wiki` lowest final; `numina+wiki` drops sharply on domain switch and does not return to initial level within the plotted run. No numeric endpoints printed.
- **W4A4KV4 extension (App. A.3, Table 9, 5-benchmark AVG):** 0.6B QuaRot **4.84** / FlatQuant **17.34** / Reasoning-QAT **21.44** (BF16 41.10); R1-1.5B QuaRot **2.11** / FlatQuant **38.39** / RQ **41.31** (BF16 48.72); Qwen3-4B FlatQuant **58.28** → RQ **60.78** (BF16 70.63; QuaRot omitted — hidden 2560 incompatible with the standard Hadamard kernel, A.3). General-domain retention (Tables 10–11, A.4): Reasoning-QAT ≈ GPTQ/FlatQuant on HellaSwag/PIQA/Winogrande (e.g. R1-1.5B W3 PIQA **62.46** vs GPTQ 60.01, "+2.45%" p.12/A.4 — pp) — authors claim no catastrophic forgetting; GPQA/LCB still lag BF16 heavily (Table 3).

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** **Yes — exactly Stage-2 range:** Qwen3-0.6B, R1-Qwen-1.5B, Qwen3-4B (§3.1, Tables 3/9). Training budget (weight-only): Phase 1 **6,000 steps** @ global batch 32 (Table 6) on OpenR1-Math 94k-problem subset (§3.1) — total training tokens are **NOT STATED** (weight-only sequence length not printed; only W4A4 states 48k seqs × 8,192, A.3). Phase 2: **250 steps**, batch 64, group 8 (Table 7). **Not tested:** any model <0.6B, any >4B model, any from-scratch pretraining.
- **Expected Behavior at 100M–150M (Stage 1) and 0.6B–4B (Stage 2):**
  - Stage 2 (0.6B–4B, already-reasoning-trained backbone + FP self-teacher available): the paper's regime verbatim — expect GPTQ-init KD to recover most W3 math loss and a GRPO increment after cold start (Tables 3, 5). At W2 expect math-partial / code-zero outcomes (Table 3, §6).
  - Stage 1 (100M–150M from scratch): **UNTESTED — no transfer claim is licensed by this paper.** Three honest blockers, all Derived from the paper's own logic: (a) Reasoning-QAT presupposes a functioning FP reasoning policy to distill from and to cold-start RL (§3.4 threshold: RL needs rewardable trajectories) — a 100M base mid-pretraining is not that policy; (b) retention degrades fastest at the smallest tested size (0.6B W2 retains 37.2% of BF16 AVG vs ~58–59% at 1.5B/4B, Derived §4.1) — extrapolating the trend downward is speculation, but there is no evidence in P35 that 100–150M would behave better; (c) embedding+lm_head are **excluded** from quantization (§3.1), and at 100M scale vocab parameters are a much larger share of the model, so the *effective* bit-width of the whole checkpoint will be well above 2/3-bit (quantified only qualitatively here — Qwen3-0.6B embed/head sizes are NOT STATED in P35).
- **KV-Cache, Host RAM & Peak VRAM Impact:** Main setting is **weight-only** — KV cache is not quantized (W4A4KV4 in App. A.3 is the exception) and **KV bytes/token, peak VRAM, and host-offload behavior are NOT STATED anywhere in the paper** (no such numbers in PDF/HTML; do not import KV figures from other Qwen3 dossiers as P35 claims). Weight-memory arithmetic (**Derived**, naive `params × bits/8`, i.e. a *lower bound* that ignores the unquantized embedding/lm_head (§3.1) and per-group scales/zeros at g128 — true deploy size is larger, overhead NOT STATED in P35):

  | Params | BF16 (16b) | W3 naive | W2 naive |
  |---|---|---|---|
  | 0.6B | 1.200 GB | 0.225 GB | 0.150 GB |
  | 1.5B | 3.000 GB | 0.563 GB | 0.375 GB |
  | 4B | 8.000 GB | 1.500 GB | 1.000 GB |
  | 150M (Stage 1, hypothetical) | 0.300 GB | 0.056 GB | 0.038 GB |
  | 100M (Stage 1, hypothetical) | 0.200 GB | 0.038 GB | 0.025 GB |

  On a 4GB-VRAM laptop the naive W2/W3 weights for ≤1.5B fit trivially and even 4B W2 (~1.0 GB naive) fits weights-wise — but the binding constraint will be KV cache + activations + runtime overhead, none of which P35 measures. **Total vs active vs offloaded params:** all three tested backbones are treated as single dense policies; no MoE/active-param split and no host-offload scheme is reported in P35 (NOT STATED).
- **Verbosity & Wall-Clock Reality:** **Tok/s is NOT STATED** (verified: no throughput/latency/tok-s figure in PDF or HTML). Evaluation allows up to **32,768** generated tokens at temp 0.6/top-p 0.95 (§3.1), so worst-case verbosity is uncapped in-protocol; Fig. 4 claims GRPO *reduces* response length qualitatively (§3.4) but **output tokens/task are NOT numerically reported** for any method — the verbosity axis is unresolved from this primary. Inference speed claims in the Abstract/§1 ("inference is often slow and token-inefficient" as motivation) are not measured in the experiments. Training wall-clock is likewise NOT STATED (6000+250 steps, Tables 6–7, no hardware/timing).

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **2-bit floor = partial, math-only recovery (Table 3, §4.2, Limitations):** W2 Reasoning-QAT LiveCodeBench = **0.00** on all three models (BF16: 12.94 / 16.04 / 48.38); GPQA-Diamond at W2 on Qwen3-4B falls to **25.42** vs BF16 56.06 despite MATH-500 recovering to 78.27. Authors' own Limitations: training is "primarily math-centric… cross-domain generalization to other reasoning tasks (e.g., coding and science) remains limited, particularly for smaller models under extreme low-bit settings." Do not generalize the MATH-500 headline to code/science.
- **RL-before-KD collapse (§3.4, Table 2; App. A.5, Tables 12–13):** GRPO directly on RTN-quantized policy: AVG **10.84** (no learning). In W4A4KV4: QuaRot-init KD improves MATH-500 1.20→11.20 but subsequent RL **collapses** back (Table 12); RTN init *without outlier suppression* collapses entirely under QAT (Table 13: Reasoning-QAT-on-RTN MATH-500 **0.20**). The KD cold start is necessary but **not sufficient** — init quality (GPTQ/FlatQuant-class) gates whether RL can run at all (A.5).
- **Domain-mismatch readjustment (§3.5, Fig. 5):** mismatched calibration→training domains cause a sharp post-switch accuracy drop and slow, incomplete recovery (5k+ steps). Calibrating GPTQ on web text then QAT-ing on math traces (or vice versa) silently forfeits the init benefit.
- **Benchmaxxing traps:** (1) Headline "44.53%" is **percentage points** (57.80 vs 13.27 MATH-500, Table 3) — quoting it as relative % understates by ~7.5× (Derived: 335.6/44.53); conversely the *relative* recovery vs BF16 is still only 57.80/74.00 on MATH-500. (2) MATH-500 is the most-recovered benchmark because training data is OpenR1-Math (§3.1) — in-domain eval; LCB/GPQA are the honest cross-domain gauges and they lag or zero out. (3) AIME-120 has 120 problems: 1 problem ≈ 0.83 pt, and tables print 3-seed means with **no SD/CI**, so sub-2-pt AIME differences (e.g. several Table 1/5 cells) are not individually resolvable from printed info. (4) Tables 1/2/4/5/8 AVG excludes GPQA/LCB — a prettier average than Table 3's 5-benchmark AVG for the same weights.
- **Underspecification gotchas (reimplementation risks):** KD KL direction/temperature/α NOT STATED (§3); GRPO clip/KL coefficients NOT STATED; GPTQ calibration data size and Hessian details for main runs NOT STATED; weight-only sequence length NOT STATED; no code link printed. GPTQ-init KD peak LR (**1e-6**) is 20× lower (Derived: 2e-5/1e-6) than RTN-init KD (**2e-5**) and W2 KD is **5e-5** (Table 6) — LR is init-dependent, copying one LR across inits is a known-failure configuration by the paper's own table.
- **Unresolved this run:** (1) Fig. 1–6 curve values beyond caption/text-quoted numbers NOT STATED here (incl. Fig. 5 domain curves, Fig. 4 length/entropy magnitudes); (2) export format + serving kernel for the QAT-trained weights NOT STATED — §4.1 says latent weights remain continuous during training; how the final checkpoint is materialized/packed is not specified; (3) tok/s, VRAM, KV B/token, output-token counts NOT STATED (§5); (4) training hardware/wall-clock NOT STATED; (5) App. A.2 row-citation mismatch (§4.3); (6) W4A4 RL hyperparameters pointer ("in 7", A.3) is terse — Table 7 assumed.

## 7. Interactions & Conflicts With Other Pillars
- **PTQ baselines as REF (manifest R66 AWQ, R67 GPTQ):** P35 compares against exactly these families at W3/W2 (Table 3: RTN/GPTQ/AWQ) and uses **GPTQ as the load-bearing Step-1 initializer** (§4.1, §4.3). Reading: AWQ/GPTQ PTQ-only are the correct *zero-training* REF baselines and GPTQ is additionally a *component* of QAT — P35 refutes "PTQ-only suffices at ≤3-bit for reasoning," not "GPTQ is useless." Any Stage-2 plan should budget GPTQ calibration (domain-matched, §3.5) *inside* QAT, not treat P35 as a GPTQ replacement.
- **EXL3 / exllamav3 deployment (manifest B14 KEEP, pending dossier):** B14's manifest notes (consumer-GPU EXL3, SM75 + CPU offload, dequant-bound FP16-reconstruct fallback) describe a *serving* stack; P35 reports **no serving kernel, format, or hardware measurement at all** (§5–§6). Compatibility of Reasoning-QAT output weights with EXL3 (or GGUF/B15) packing is **untested in P35** — the STE-trained latent weights (§4.1) must still be exported to some concrete 2/3-bit format, and whether EXL3's dequant path preserves the QAT-recovered accuracy on SM75-class hardware is an open local experiment, not a P35 result. Format ≠ algorithm: P35 recovers accuracy in fake-quant simulation; deployment speed/memory on 4GB is B14/B15 territory. — note B14 dossier §3.2: [NOT STATED in fetched B14 README] (grep-zero); manifest wording only, do not cite as B14 finding
- **Ternary / BITCOS context (manifest X46 REJECT):** P35 tests 2-bit (4-level) and 3-bit group quantization — **not** ternary (1.58-bit, BITCOS's ~1.625 bpw effective five-trit packing per manifest). P35's 2-bit floor (§6: LCB→0, AVG retention 37–59%) is a *cautionary* datapoint for sub-2-bit reasoning QAT, but it is not evidence about ternary training, and BITCOS was REJECTED in triage for lack of SM75 kernels (AVX512/Xe2). Do not cite P35 as supporting any ternary recipe; if anything it raises the bar: even 2-bit needs the full PTQ→KD→GRPO pipeline to be non-trivial on math.
- **Pillar 6 (KD/OPD + GRPO):** P35's KD is **self-distillation from the FP twin** (§4.1), cheap in teacher terms (no giant external teacher) but still needs FP teacher forward passes during Phase 1 — cost NOT STATED. The KD→GRPO ordering composes naturally with Stage-2 OPD/RLVR stacks (P29 ScaleRL, P32 Dr.GRPO family): P35's GRPO is plain correctness-reward GRPO (§3.4) with no loss-level innovation claimed. **Derived cross-paper hypothesis (untested):** P35 Phase-2 LR is **5e-7** (Table 7) and GPTQ-init KD LR **1e-6** (Table 6); (P34 dossier §1/§4.1: Qwen3-1.7B at η=10⁻⁶, 0.4–0.5% changed/step) predicts that *if* P35-style RL rollouts were served from an RTN bf16 export, most updates would silently vanish — P35 does not state its sampler/export precision, so this collision is unresolved and worth a local check, not a finding.
- **W4A4KV4 (App. A.3/A.5):** the workflow transfers to joint weight+activation+KV 4-bit quantization only with outlier-suppressing init (FlatQuant); QuaRot/RTN inits collapse at RL (Tables 12–13). Relevant if Stage 2 wants KV quantization on 4GB — but P35 measures no KV bytes or speed there either.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict: Stage 2 Core Method (quantization-recovery workflow), Watchlist for Stage 1.** Adopt the *order* PTQ-init → KD → GRPO as the default recipe for ≤3-bit reasoning-model compression at 0.6B–4B; do not adopt it as a Stage-1 pretraining element (untested <0.6B, presupposes an FP reasoning policy, §5).
- **Implementation spec (from §2–§3, Tables 6–7, App. A):**
  1. Fake-quantize all linear layers **except embedding/lm_head**, group 128, W3 first (treat W2 as a separate, harder experiment — Table 3). STE backward with the §2.2 indicator mask; keep latent FP weights trainable (§4.1).
  2. Initialize latent weights with **GPTQ** (asymmetric, §3.1) calibrated on a **reasoning-domain** set matched to QAT data (NuminaMath/OpenR1-Math class, §3.5) — never WikiText-calibrate a math-QAT run.
  3. KD from the FP twin of the same backbone. Since KL form/temperature/α are NOT STATED, fix a documented choice (e.g. token-level forward KL, T=1) and ablate T/α locally before quoting P35-comparable numbers. LRs: GPTQ-init KD **1e-6**, RTN/GPTQ SFT arms per Table 6; 6,000 steps, Adam(0.9,0.95), cosine, warmup 180, global batch 32 × accum 4.
  4. Gate GRPO on restored sampling validity (reward density >0 on held-out prompts — the §3.4 criterion): only then run GRPO at LR **5e-7**, 250 steps, group 8 (Table 7). Log reward, entropy, and **response-length in tokens** (the numeric artifacts P35 omits, Fig. 4).
  5. Evaluate like-for-like but honestly: report Table 3's full 5-benchmark set (incl. LCB/GPQA) at temp 0.6/top-p 0.95/max 32,768, 3 seeds **with SDs** (P35 prints means only), and state MATH gains in **percentage points**.
- **Student-scale plan (Derived, to validate locally):** Reproduce the cheapest decisive cells first on GTX 1650 Ti-class hardware: Qwen3-0.6B W3G128 GPTQ-13.27→RQ-57.80 MATH-500 (Table 3) and the Table 8 factorial ordering (init ≫ KD > GRPO-after-KD). Before claiming any 4GB deployment win, measure what P35 did not: packed checkpoint size (incl. embed/head + scales), KV B/token, peak VRAM, output tokens/task, and tok/s through the actual EXL3/GGUF export path — and test the P34 low-LR bf16-export interaction (§7) at the Table 7 LR of 5e-7. Stage-1 (100M–150M) replication is a research question (expect the KD cold-start threshold and embed-share effects of §5 to bite), not a transfer.
