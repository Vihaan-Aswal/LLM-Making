# P18 Muon is Scalable for LLM Training (Moonlight)
- **Source Type:** Primary Paper (Technical Report)
- **Authors / Lab / Origin:** Jingyuan Liu, Jianlin Su, Xingcheng Yao (UCLA), Zhejun Jiang, Guokun Lai, Yulun Du, Yidao Qin, Weixin Xu, Enzhe Lu, Junjie Yan, Yanru Chen, Huabin Zheng, Yibo Liu, Shaowei Liu, Bohong Yin, Weiran He, Han Zhu, Yuzhi Wang, Jianzhou Wang, Mengnan Dong, Zheng Zhang, Yongsheng Kang, Hao Zhang, Xinran Xu, Yutao Zhang, Yuxin Wu, Xinyu Zhou (corresponding), Zhilin Yang | Moonshot AI (+ UCLA) | China | Feb 2025 (arXiv:2502.16982v1, 24 Feb 2025, PDF p.1)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2502.16982 | `research/pdfs/P18_2502.16982_moonlight.pdf` (2,077,505 B, 19 pp.) | HTML `research/pdfs/P18_2502.16982_moonlight.html` (311,718 B) | extracted text `research/pdfs/P18_extracted.txt` + `research/pdfs/P18_html_extracted.txt` (pypdf, read end-to-end incl. Appendices A–F)
- **Pillar(s):** Pillar 4 (Primary — optimizer), Pillar 3 (Secondary — pretraining scaling protocol)
- **Project Stage Relevance:** Both — Stage 1 (100M–150M) is *below* P18's smallest scaling model (399M, Table 2) so it is extrapolation-only; Stage 2 (0.6B–4B) is inside the fitted range (545M–1.5B scaling, Table 2; 2.24B-activated MoE, Tables 4–5)
- **Recency & Supersession Check:** **Current Dec 2026:** Feb 2025 foundation recipe (weight decay + RMS-matched scale). As the *base* Muon recipe it remains the reference; its plain Newton–Schulz core and unadapted Muon are superseded for new experiments by NorMuon (P20, neuron-wise 2nd moment after orthogonalization, manifest) and Polar Express (P19, optimal quintic replacing NS5 at identical FLOPs, manifest) — see §7. DeepSeek V4.1 head-wise Muon (manifest/Pillar-4 cross-ref, postdates P18) must be reconciled with P18's small-shape warning (§2.2, §7).
- **Verification Status:** Full Text + Ablations Verified (PDF via pypdf + HTML cross-check, §§1–5, Appendices A–F, Tables 1–10, Figs. 1–10, Algorithm 1). All results **Self-Reported** (author pretraining/evals; competitor numbers copied from cited reports except TriviaQA, retested by authors, Table 5‡). Quantities recomputed this run are tagged **Derived**; unstated items are tagged NOT STATED.

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** Vanilla Muon (K. Jordan et al. 2024) fails to scale for two fixable reasons, and P18 fixes both: (1) it omits weight decay, so weight/layer-output RMS grows unboundedly at long training (§2.2, Fig. 2); (2) its orthogonalized update RMS is shape-dependent, `1/sqrt(max(A,B))` (Lemma 1), so large MLP matrices are under-updated and small per-head matrices are over-updated (§2.2). Adding decoupled weight decay (Eq. 3) and rescaling every Muon update by `0.2·sqrt(max(A,B))` to match AdamW's empirical update RMS (Eq. 4) lets Muon reuse AdamW-tuned LR/weight-decay wholesale — yielding ~2× compute efficiency (0.519× FLOPs, Fig. 1a) (loss-dependent, §4.2 Derived) at compute-optimal scaling and a 3B/16B MoE (Moonlight) whose 1.2T-token checkpoint beats its AdamW twin (Tables 4–5, **Self-Reported**).
- **Why an ML Researcher Cares:** It converts Muon from a small-scale blog optimizer into a drop-in AdamW replacement with an explicit LR-transfer rule, a distributed ZeRO-1-style implementation (Algorithm 1), and an honest failure catalogue (pretrain/SFT optimizer mismatch, attention-logit growth, App. D). The two additions are ~5 lines of code.
- **Supersedes / Competes With:** Supersedes vanilla Muon (no weight decay, `sqrt(max(1,A/B))` scaling — footnote 4, §2.2) as the default LLM recipe. Competes with AdamW (the baseline it claims to replace at ~52% FLOPs (loss-dependent, §4.2 Derived), §3.2) and, in the 2026 lineage, is the base onto which NorMuon (P20) and Polar Express (P19) graft their improvements (§7).

## 2. First-Principles Mechanism (Zero Buzzword Soup)
- **What orthogonalization buys (§2.1):** Muon replaces the raw momentum matrix `M_t` by its nearest orthogonal factor `O_t ≈ (M_t M_t^T)^-1/2 M_t = UV^T` (SVD `UΣV^T = M_t`). All singular values become 1, so no few dominant directions monopolize the update. Via Bernstein et al.'s steepest-descent-under-norm view (§2.1), Muon ≈ steepest descent under the spectral norm, which matches how weight matrices act as operators on (locally) Euclidean spaces; Adam's constraint is a max-of-max norm. Paper's claim is interpretive (**Self-Reported** framing, cited not proven).
- **Failure 1 — no weight decay (§2.2, Fig. 2):** On an 800M model trained 100B tokens (~5× the compute-optimal token count, §2.2), vanilla Muon initially converges faster (wins val loss by 0.023 at iteration 24,000) but weights/layer-output RMS keep growing "exceeding the high-precision range of bf16"; by iteration 66,000 Muon-with-weight-decay wins by 0.017 and ends below both vanilla Muon and AdamW. Early speed, late pathology — invisible at small scale/short runs.
- **Failure 2 — shape-dependent update RMS (§2.2, Lemma 1, App. A):** For a full-rank `[A,B]` matrix, the orthogonalized update has RMS_components `= sqrt(r/(mn))` with `r=min(A,B)`, i.e. `sqrt(1/max(A,B))` at full rank (proof, App. A). Adam/AdamW instead keep update RMS ~O(1) theoretically (empirically 0.2–0.4, §2.2 + footnote 3). Consequences named by the paper: `max(A,B)` large (dense MLP) → updates too small, capacity wasted; `max(A,B)` small (treating each GQA/MLA KV head as a separate parameter) → updates too large, instability. One LR cannot fit all shapes until this is cancelled.
- **Supporting evidence (§3.4, Fig. 4, App. F):** Muon-trained weights show higher SVD entropy than AdamW-trained weights across all 6 matrix groups and checkpoints, and for >90% of individual matrices at 1.2T tokens — consistent with "more diverse update directions," largest gap in MoE router weights. This is correlational evidence for the mechanism, not a loss guarantee (**Self-Reported**).

## 3. Exact Method, Math & Implementation Spec
### 3.1 Base Muon update (§2.1, Eq. 1) + Nesterov footnote
Symbols: `W` weight matrix, `M_t` momentum (zero matrix at `t=0`), `µ` momentum coefficient, `η_t` LR, `L_t` objective.
```
M_t = µ·M_{t-1} + ∇L_t(W_{t-1})          (1a)
O_t = Newton-Schulz(M_t)                  (1b)   # ≈ (M_t M_t^T)^{-1/2} M_t = U V^T
W_t = W_{t-1} − η_t·O_t                   (1c)
```
Footnote 1 (§2.1, normative): "In practice, we follow (K. Jordan et al. 2024) to use a Nesterov-style momentum by putting `µM_t + ∇L_t(W_{t−1})` to the Newton-Schulz iteration instead of `M_t`." The paper does not expand this into a separate two-line recurrence — notation ambiguity flagged in §6. Implementation reading: NS input is the lookahead combination `µ·(accumulated momentum) + current gradient`, not the plain accumulated `M_t` of Eq. 1a.
### 3.2 Newton–Schulz iteration (§2.1, Eq. 2) — exact coefficients/count
```
X_0 = M_t / ||M_t||_F
X_k = a·X_{k-1} + b·(X_{k-1} X_{k-1}^T) X_{k-1} + c·(X_{k-1} X_{k-1}^T)^2 X_{k-1}   (2)
```
i.e. scalar polynomial `f(x)=ax+bx^3+cx^5` applied via Gram matrices, with `a=3.4445, b=−4.7750, c=2.0315` (Jordan et al. setting, retained unchanged; designed so `f` has a fixed point near 1 and converges fast for small singular values). **Iteration count `N=5`** (§2.2 "Other Hyper-parameters": `N=10` gives more accurate orthogonalization but "won't lead to better performances," so `N=5` for efficiency). **Momentum `µ=0.95`** (same as Jordan et al.; no consistent gain from tuning, §2.2). NS is run in **bf16** (§2.3). No coefficient alternative is ablated in P18.
### 3.3 The two scaling fixes (§2.2, Eqs. 3–4) — final rule
Weight decay (Eq. 3), added AdamW-style with ratio `λ`:
```
W_t = W_{t-1} − η_t·(O_t + λ·W_{t-1})                                     (3)
```
RMS-matched scale (Eq. 4), derived below in §3.4:
```
W_t = W_{t-1} − η_t·(0.2·O_t·sqrt(max(A,B)) + λ·W_{t-1})                 (4)
```
Eq. 4 is the production rule: shared `η, λ` with the AdamW-handled parameters (see §3.5), no Muon-specific LR search (protocol in §4.2).
### 3.4 Derivation of `0.2·sqrt(max(A,B))` (Lemma 1 + App. A + Table 8)
- **Lemma 1 (§2.2):** full-rank `[A,B]` Muon update RMS `= sqrt(1/max(A,B))`. Proof (App. A): for `X=U[:,:r]V[:r,:]` with `r≤m≤n`, `RMS(X)^2 = (1/mn)·Σ_k (Σ_i U²_{i,k})(Σ_j V²_{k,j}) = r/(mn)`; full rank `r=m=min(A,B)` gives `RMS=1/sqrt(max(A,B))`.
- **Target:** AdamW's *empirical* update RMS is "usually around 0.2 to 0.4" (§2.2; theoretical ~1, actual <1 because `β1<β2, ε>0`, footnote 3). Multiplying Muon's update by `sqrt(max(A,B))` cancels Lemma 1 exactly; the constant **0.2** sets the level inside AdamW's observed band.
- **Constant ablation (App. A, Table 8;** 800M-class small models, 2k steps ≈ 2B tokens, **Self-Reported**):

| Update RMS target | 0.05 | 0.1 | **0.2 (chosen)** | 0.4 | 0.8 | AdamW ref |
|---|---|---|---|---|---|---|
| LM train loss | 3.355 | 3.239 | 3.198 | 3.199 | 3.386 | 3.512 |
| LM val loss | 3.503 | 3.374 | 3.325 | 3.314 | 3.543 | 3.679 |
| AttnQ weight RMS | 5.74e-3 | 8.44e-3 | 1.57e-2 | 2.95e-2 | 7.23e-2 | 1.01e-2 |
| MLP weight RMS | 8.01e-3 | 1.27e-2 | 2.35e-2 | 4.51e-2 | 8.73e-2 | 1.25e-2 |

0.2 and 0.4 are tied-best (0.4 val loss nominally lower by 0.011); 0.05/0.8 are clearly worse — i.e. the target is a wide plateau, not a knife-edge, but an order-of-magnitude miss is costly.
- **Shape-consistency ablation (§3.1, Table 1;** 800M with SwiGLU replaced by 2-layer MLP `[H,4H]` to amplify shape disparity, 4B tokens of a 20B schedule, **Self-Reported**):

| Method | Train loss | Val loss | Query `[H,H]` RMS | MLP `[H,4H]` RMS |
|---|---|---|---|---|
| Baseline `0.2·O·sqrt(H)` (Eq. 5) | 2.734 | 2.812 | 3.586e-2 | 2.52e-2 |
| Update Norm `0.2·O/RMS(O)` (Eq. 6) | 2.720 | 2.789 | 4.918e-2 | 5.01e-2 |
| **Adjusted LR `0.2·O·sqrt(max(A,B))` (Eq. 7 = Eq. 4)** | 2.721 | 2.789 | 3.496e-2 | 4.89e-2 |

Per-matrix `sqrt(max)` (Adjusted LR) doubles the `[H,4H]` MLP update vs `[H,H]` baseline (`sqrt(4H)/sqrt(H)=2`) at zero extra cost, so it was adopted over explicit RMS normalization (Eq. 6, same loss, extra reduction). Handled per *whole matrix as stored*, not per head (§2.2 GQA/MLA warning).
- Footnote 4 (§2.2): Jordan's original `sqrt(max(1,A/B))` is "equivalent … (up to a global scale) if all matrices have the same second dimension"; Pethick et al. 2025 and You 2025 discuss the same scaling issue concurrently. Eq. 4's global-equivalent form matters when shapes vary (Table 1).
### 3.5 Parameter groups — Muon vs AdamW (stated rule, §2.2/§4)
- **Stated rule (§2.2):** "Muon is designed to update matrix-based parameters. In practice, AdamW is used in couple with Muon to handle **non-matrix based parameters, like RMSNorm, LM head, and embedding parameters**," sharing `η, λ` with Muon.
- **Implied by experiments:** attention Q/K/V/O, MLP/expert/shared-expert, dense-first-layer and router weights are matrix parameters under Muon — these are exactly the 6 groups whose SVD entropy is tracked for Moonlight vs Moonlight-A (Fig. 4 caption, §3.4) and the `[H,H]`/`[H,4H]` matrices in Table 1.
- **NOT STATED in P18:** an explicit partition list (1-D biases, scalars, auxfree MoE router bias `b_i` of App. C) or the hybrid AdamW's `β1,β2,ε`. App. D adds one normative detail: **weight decay must be applied to RMSNorm gamma** ("crucial for ensuring training stability," App. D) — i.e. do not exempt norm scales from `λ`, contrary to common AdamW habit. §4 Discussion lists "Incorporating All Parameters into the Muon Framework" as open, confirming P18 ships a hybrid.
### 3.6 Distributed Muon (§2.3, Algorithm 1) + overhead accounting
ZeRO-1-style partition over the DP group only (Megatron-LM TP/PP/EP/DP): (1) reduce-scatter grads (fp32), (2) momentum on local shard, (3) **gather momentum-updated grad shard to full matrix**, (4) NS on full matrix (bf16), (5) discard non-local part of update, update local master shard, (6) all-gather parameters (fp32). Extra vs AdamW = steps 3–4 only; with TP enabled, one extra bf16 TP gather (footnote, p.5).

| Cost axis | Distributed AdamW | Distributed Muon (P18, §2.3) |
|---|---|---|
| Optimizer state (buffers) | 2 momentum buffers | **1 momentum buffer → half the additional memory** |
| Communication / device | 4 (fp32 G reduce-scatter) + 4 (fp32 P all-gather) = 8 units | 4 + 2 (bf16 Muon gather) + 4 = 10 units → ratio **(1, 1.25]** |
| Optimizer latency share | — | "usually 1% to 3%" of fwd+bwd; "no noticeable latency overhead" at Moonlight scale (**Self-Reported**) |

PDF text-layer renders the empirical bound as "closer to the lower-bound 1.5"; this is `1` + footnote-5 marker (HTML confirms), consistent with interval (1, 1.25]. TP note: extra bf16 gather per step (footnote 5).
### 3.7 Moonlight production hyperparameters (§3.3, App. C; **Self-Reported**)
DeepSeek-V3-Small-derived MoE (structure inherited, no layer/hidden/expert table in P18 — NOT STATED here); 8K context; data per Kimi Team 2025 (external ref).
- Stages: (1) 0–33B tokens, LR linear↑ to `4.2e-4` in 2k steps, batch 2048; (2) 33B–5.2T, cosine `4.2e-4→4.2e-5`, batch 2048→4096 at 200B; (3) cooldown 5.2–5.7T, LR ↑ to `1e-4` in 100 steps then linear→0 over 500B tokens, batch 4096, highest-quality math/code/reasoning data.
- `λ=0.1` all stages; auxfree-bias update rate `1e-3` (stages 1–2) → `0.0` (stage 3); App. C modifications vs DSV3-Small: **no MTP** ("not shown significant benefits … in our experiments"), auxfree bias `b_i += u·(sign(e_i) − mean(sign(e)))`, gate scaling factor **2.446** (DSV2-Lite: none; DSV3: 2.5) chosen to match dense-model output RMS (formula/code Fig. 6).

## 4. Verified Empirical Evidence & Ablations
All numbers **Self-Reported** unless marked Derived. Competitor benchmark scores are copied from cited reports (TriviaQA retested by authors with full set, Tables 5/10‡).
### 4.1 Weight-decay ablation (§2.2, Fig. 2; 800M, 100B tokens ≈5× optimal)
Vanilla Muon wins val loss by 0.023 @ iter 24k; Muon+WD wins by 0.017 @ iter 66k and finishes below AdamW. Exact per-iteration losses are figure-only (NOT tabulated) — [UNVERIFIED beyond caption deltas].
### 4.2 Scaling laws 399M–1.5B and the "~2× compute" protocol (§3.2, App. B; Tables 2–3, 9, Fig. 3)
Protocol (exact): dense Llama-architecture models; **AdamW baseline built by grid search on the authors' proprietary dataset** (App. B: at fixed FLOPs `C=6ND`, vary `N` with `D` inversely, then LR/batch grid search, 2–3 refinement rounds; landscapes Fig. 5 over ~1e20–1e21 FLOPs). **Muon reuses the AdamW-optimal hyperparameters verbatim** (justified by RMS matching, §3.2) — no separate Muon grid search. Fitted frontier comparison is therefore an *iso-loss / iso-FLOPs-frontier* comparison under compute-optimal training, summarized as "0.519× FLOPs" (Fig. 1a) / "approximately 52%" (§§1, 3.2).

Table 2 (scaling models; params exclude embedding; batch = examples @ 8K context):

| Params (w/o emb) | Head | Layer | Hidden | Tokens | LR η | Batch* |
|---|---|---|---|---|---|---|
| 399M | 12 | 12 | 1536 | 8.92B | 9.503e-4 | 96 |
| 545M | 14 | 14 | 1792 | 14.04B | 9.143e-4 | 128 |
| 822M | 16 | 16 | 2048 | 20.76B | 8.825e-4 | 160 |
| 1.1B | 18 | 18 | 2304 | 28.54B | 8.561e-4 | 192 |
| 1.5B | 20 | 20 | 2560 | 38.91B | 8.305e-4 | 256 |

AdamW compute-optimal relations (App. B, Table 9): `N(C)=0.0483359·C^0.5112684`, `D(C)=3.4480927·C^0.4887316`, `η(C)=0.0127339·C^−0.0574752`, `B(C)=0.0065202·C^0.4137915` (units of `C` not restated in Table 9).

Fitted loss laws (Table 3, Fig. 3; `C` axis is PFLOP/s-days in Figs. 1a/3 — Table 3 caption does not restate units, flagged §6):

| Optimizer | LM loss (seqlen=8K) |
|---|---|
| Muon | `2.506 × C^−0.052` |
| AdamW | `2.608 × C^−0.054` |

**Derived check (this run):** solving Table 3 for iso-loss FLOPs gives `C_Muon/C_AdamW ≈ 0.52 @ L=2.2`, `0.48 @ L=2.5`, `0.44 @ L=2.8`, `0.42 @ L=3.0` — the "~2×" (0.519×, Fig. 1a) is loss-dependent, anchored at the low-loss end of the fitted range, and improves (Derived) at higher loss. Exponents/coefficients beyond Table 3 precision are NOT STATED (no fit uncertainties, no per-run losses tabulated).
### 4.3 Moonlight @1.2T vs AdamW twin (Tables 4; identical arch/settings, optimizer only; LR not yet decayed, no cooldown — **Self-Reported**)

| Benchmark | DSV3-Small (AdamW, 1.33T) | Moonlight-A (AdamW, 1.2T) | Moonlight (Muon, 1.2T) |
|---|---|---|---|
| MMLU / MMLU-pro | 53.3 / – | 60.2 / 26.8 | 60.4 / 28.1 |
| BBH / TriviaQA | 41.4 / – | 45.3 / 57.4 | 43.2 / 58.1 |
| HumanEval / MBPP | 26.8 / 36.8 | 29.3 / 49.2 | **37.2 / 52.9** |
| GSM8K / MATH / CMath | 31.4 / 10.7 / – | 43.8 / 16.1 / 57.8 | 45.0 / 19.8 / 60.2 |
| C-Eval / CMMLU | – / – | 57.2 / 58.2 | 59.9 / 58.8 |

All rows: 2.24B activated / 15.29B total params excluding embedding (3B/16B incl. embedding, §3.3). Muon wins 9/10 vs its AdamW twin (loses BBH 43.2 vs 45.3); largest gains code/math (HumanEval +7.9, MATH +3.7, Derived deltas). Paper notes Moonlight-A already beats public DSV3-Small — i.e. the *baseline is strong*, not strawman (**Self-Reported**).
### 4.4 Moonlight @5.7T vs field (Table 5) + larger-compute models (Table 10, App. E)

| Benchmark | Llama3.2-3B (AdamW, 9T) | Qwen2.5-3B (unk., 18T) | DSV2-Lite (AdamW, 5.7T) | **Moonlight (Muon, 5.7T)** |
|---|---|---|---|---|
| MMLU / MMLU-pro | 54.7 / 25.0 | 65.6 / 34.6 | 58.3 / 25.5 | **70.0 / 42.4** |
| BBH / TriviaQA‡ | 46.8 / 59.6 | 56.3 / 51.1 | 44.1 / 65.1 | **65.2** / 66.3 |
| HumanEval / MBPP | 28.0 / 48.7 | 42.1 / 57.1 | 29.9 / 43.2 | **48.1 / 63.8** |
| GSM8K / MATH / CMath | 34.0 / 8.5 / – | 79.1 / 42.6 / 80.0 | 41.1 / 17.1 / 58.4 | 77.4 / **45.3** / **81.1** |
| C-Eval / CMMLU | – / – | 75.0 / 75.0 | 60.3 / 64.3 | **77.2 / 78.2** |

Activated/total (ex-emb): 2.81B/2.81B, 2.77B/2.77B, 2.24B/15.29B, 2.24B/15.29B. Vs larger models (Table 10: Llama3.1-8B 15T, Gemma2-9B 8T, Qwen2.5-7B 18T) Moonlight (2.24B act./15.29B tot. ex-emb. MoE) vs larger-compute dense models (6.83–8.32B activated) is competitive on MMLU (70.0 vs 66.7/71.3/74.2) and ahead on BBH/GSM8K-vs-Llama, behind Qwen2.5-7B on most — Pareto-frontier claim (Figs. 1b, 8) is about score-per-training-FLOP, **Self-Reported**, with heterogeneous (non-iso-data) competitors.
### 4.5 SFT interchangeability (§3.5, Tables 6–7; Tülu-3-sft-mixture, **Self-Reported**)
Moonlight@1.2T finetuned 2 epochs, LR `5e-5→0` linear, 4K seq: Muon-pretrain+Muon-SFT best (MMLU 55.7, HumanEval 57.3, GSM8K 68.0); Muon-pretrain+AdamW-SFT drops (55.3/53.7/64.6); AdamW-pretrain+Muon-SFT ≈ AdamW+AdamW (50.2/53.7/64.9 vs 52.0/53.1/64.6) — **Muon SFT only helps on a Muon-pretrained model**. On public Qwen2.5-7B (AdamW-pretrained), Muon-SFT *loses all four* vs Adam-SFT (MMLU 70.8 vs 71.4; HumanEval 77.4 vs 79.3; MBPP 71.6 vs 71.9; GSM8K 85.8 vs 89.8; LR `2e-5→2e-6` cosine, 8K packed). Conclusion (§3.5): benefit lives in pretraining.

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** Yes, but not at student floor: scaling-law sweep 399M/545M/822M/1.1B/1.5B dense (Table 2, 8.9–38.9B tokens ≈22–26 tokens/param, Derived), 800M ablations (Tables 1/8, Fig. 2), and 2.24B-activated MoE (Tables 4–5). **No 100M–150M run exists in P18** — Stage-1 transfer is extrapolation below the fitted range.
- **Expected Behavior at 100M–150M (Stage 1) and 0.6B–4B (Stage 2):** Stage 2 sits inside Tables 2/4 — Eq. 4 + `λ=0.1`-class decay + AdamW-reused LR is directly calibrated there (**Self-Reported**). Stage 1 (100–150M) requires re-validating: at small hidden sizes `sqrt(max(A,B))` spans a narrower range (less pathology, less upside), and the Fig. 2 overflow failure is a *long-training* (>5× optimal tokens) effect that a short student run may never trigger — but student runs are typically heavily overtrained, so WD remains the safe default.
- **Optimizer state bytes vs AdamW (DERIVED, buffer counts Self-Reported §2.3):** Muon = 1 buffer/param vs AdamW = 2. Under an explicit fp32-state assumption (precision of the momentum buffer is NOT STATED in P18; NS is bf16): Muon 4 B/param, AdamW 8 B/param, saving 4 B × (#Muon-matrix params only — hybrid AdamW fraction unknown, §3.5). Upper-bound examples (Derived): 100M → 0.40 GB vs 0.80 GB; 150M → 0.60 vs 1.20 GB; 399M → 1.60 vs 3.19 GB; 1.5B → 6.0 vs 12.0 GB; Moonlight 15.29B ex-emb → ≤61.2 vs ≤122.3 GB (cluster-total, ZeRO-1-sharded in practice). If momentum is bf16 the Muon figures halve (2 B/param) — paper does not confirm.
- **Peak VRAM (training):** NOT STATED (no GPU model/count, no peak-GB figure anywhere in P18). Communication/memory claims imply optimizer-state halving is real but total peak VRAM also includes weights/grads/master weights (Algorithm 1 partitions master weights too, §2.3) — P18 gives no absolute numbers to verify feasibility on a 4GB-VRAM laptop. Single-GPU (no DP gather) removes the comm overhead entirely (Derived from Algorithm 1 structure).
- **KV-cache / host RAM / inference:** Optimizer choice does not change architecture → **KV bytes/token unchanged vs the same model trained with AdamW (Derived; P18 reports no KV figures)**. No offloadable tables introduced. Inference cost identical; all gains are training-side.
- **Verbosity & wall-clock:** Output-token counts NOT STATED (no length-controlled evals). Training wall-clock: optimizer = 1–3% of fwd+bwd and "no noticeable latency overhead" at cluster scale (§2.3, **Self-Reported**); comm ≤1.25× AdamW. Single-GPU NS-5 matmul cost at 100M–1.5B is **NOT STATED** — must be measured locally (§8); the 2× claim is FLOPs-to-loss, not measured seconds.

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **LR transfer is asserted, not searched:** Muon never gets its own grid search in P18 — AdamW-optimal `η,λ` are reused after RMS matching (§3.2). If the 0.2 target misfires for a new shape mix, Table 8 shows the cost (0.05/0.8 targets lose ~0.11–0.24 val loss vs 0.2 at 2B tokens). Treat "reuse AdamW LR" as a strong prior, verify with a 0.1/0.4-RMS mini-sweep at student scale.
- **NS iteration count:** `N=10` is more accurate but perf-neutral; `N=5` chosen (§2.2). Risk is asymmetric in the other direction — `N<5` is untested in P18, and coefficients `a,b,c` are inherited wholesale from Jordan et al. with no P18 ablation. Polar Express (P19) exists precisely because NS5 coefficients are suboptimal (§7).
- **Small-shape splitting instability (§2.2):** splitting GQA/MLA KV heads into separate Muon matrices makes `max(A,B)` small → updates too large → instability. Any head-wise variant must re-derive scale per head or fuse heads; P18's Eq. 4 assumes whole stored matrices.
- **Nesterov notation ambiguity:** Eq. 1 applies NS to `M_t`, footnote 1 substitutes `µM_t+∇L_t(W_{t−1})` without defining whether `M_t` there is pre- or post-update momentum. Two plausible implementations differ by one momentum application — reproduce Jordan's reference semantics and unit-test, do not guess from Eq. 1 alone.
- **Long-training RMS blow-up without WD (Fig. 2):** the canonical P18 failure — early win, late loss, bf16-range overflow. Any Muon ablation shorter than ~5× optimal tokens will *miss* it and wrongly favor vanilla Muon.
- **Attention-logit growth (App. D, Fig. 7):** no loss/grad spikes in Moonlight, but max attention logit exceeded 100 early and AdamW controlled this metric *better* than Muon; large-logit ratio stayed ~1e-4 and decayed. Monitor max-logit, not just loss, in student Muon runs. RMSNorm-gamma WD is the stated mitigation (App. D).
- **Pretrain≠SFT transfer (§3.5, §4):** Muon-SFT on AdamW-pretrained checkpoints (the common student case: finetune a public base) shows no advantage and lost all 4 benchmarks on Qwen2.5-7B (Table 7). Do not budget gains for Muon SFT of public bases.
- **Benchmaxxing risks in the ~2× claim:** (i) proprietary-data AdamW baseline (App. B) — absolute loss levels are not reproducible externally; (ii) Muon inherits AdamW's tuned HPs, so the comparison is "AdamW-tuned AdamW vs AdamW-tuned Muon," fair but not "both fully tuned"; (iii) 0.519× is loss-dependent (Derived §4.2); (iv) Moonlight-vs-field tables (5/10) mix architectures, data, and token counts (5.7T–18T) — Pareto-FLOP frontier ≠ iso-data win; (v) the 1.2T checkpoint comparison (Table 4) uses a non-decayed LR for both twins — clean optimizer comparison, but absolute scores are mid-training values.
- **Paper-internal gaps:** Table 3/Table 9 `C` units unstated; §3.3 says "details in Appendix D" but App. D covers only stability (training HPs are actually in §3.3 text); momentum precision, hybrid-AdamW `β/ε`, embedding size/vocab for scaling models, and Moonlight layer/expert counts are NOT STATED (inherited from DSV3-Small by reference only).

## 7. Interactions & Conflicts With Other Pillars
- **NorMuon (P20, successor — manifest cross-ref, postdates P18):** adds a neuron-wise second-moment correction *after* orthogonalization to plain Muon; manifest notes 124M +6% iters / 350M +15% vs Muon and step cost +2.9% with halved optimizer state vs AdamW. P18's Eq. 4 remains its base; NorMuon is the current default upgrade path for Stage-1 ablations, P18 is the control.
- **Polar Express (P19, successor — manifest cross-ref):** minimax-optimal quintic iteration replaces NS5's coefficients (`a,b,c`, §3.2) at identical FLOPs — a drop-in swap inside P18 Eq. 2. P18's `N=10`-no-gain observation suggests headroom is in the polynomial, not the count.
- **DeepSeek V4.1 head-wise Muon (manifest/Pillar-4 cross-ref, postdates P18):** directly tensions §2.2's warning that per-KV-head matrices (GQA/MLA) get too-large updates. Resolution must come from its own per-head scaling — P18 Eq. 4 applied naively per head would *amplify* the small-shape problem (`sqrt(max)` barely compensates `1/sqrt(max)` cancellation only if applied per head consistently). Flagged as the key reconciliation question for the research map.
- **Architecture pillars:** Muon is architecture-agnostic (§App. C) and shipped on a DeepSeek-V3-Small MoE (MLA-style KV compression, auxfree routing, gate scaling 2.446) — compatible in principle with Pillar 1/2 backbones (looped/hybrid) since it acts per stored weight matrix; looped/shared matrices just appear once in the param groups. No interaction with KV-cache size (§5).
- **Data/scaling pillars:** the 2× claim is defined against compute-optimal AdamW (Chinchilla-style `C=6ND` frontier, App. B) — token budgets from Pillar 3 (e.g. vocabulary/over-training laws) change where on Table 3's frontier a student run sits, and Fig. 2 shows optimizer ranking itself flips between compute-optimal and 5×-overtrained regimes.
- **Conflicts:** hybrid AdamW tail (§3.5) conflicts with any "Muon-everywhere" simplification; SFT mismatch (§4.5) conflicts with Stage-2 plans to Muon-finetune public AdamW bases (use AdamW SFT there, or re-pretrain).

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict:** Adopt as Default Fundamental (Stage 1 pretraining) with Polar/NorMuon as explicit ablation arms — P18 Eq. 4 + WD is the control recipe, not the frontier.
- **Implement Eq. 4 verbatim:** momentum buffer `µ=0.95`, Nesterov NS input per footnote 1 (verify against Jordan reference code), NS5 with `a=3.4445, b=−4.7750, c=2.0315`, `X0=M/||M||_F`, scale `0.2·sqrt(max(rows,cols))` per stored matrix, decoupled `λ` added *inside* the LR bracket (`λ=0.1` starting point, §3.3; keep WD on RMSNorm gamma, App. D).
- **Param groups (student build):** Muon → all 2-D hidden matrices (attn QKV/O as stored, MLP/expert matrices, router if 2-D); AdamW → embeddings, LM head, norms/scales/biases; share `η,λ` initially, then ablate decoupling. State the partition in code/config — P18 itself does not (its main reproducibility gap).
- **Student-scale validation plan (fills P18 gaps):** (1) 100M run at compute-optimal vs 5× tokens, Muon±WD vs AdamW — reproduce Fig. 2 flip; (2) RMS-target mini-sweep {0.1, 0.2, 0.4} — reproduce Table 8 plateau; (3) measure single-GPU NS5 wall-clock % and peak VRAM (both NOT STATED in P18) before claiming efficiency; (4) log max attention logit + weight RMS (App. D metrics), not loss alone.
- **Stage 2 guidance:** for SFT/RLVR on public AdamW-pretrained bases, default to AdamW (Table 7); reserve Muon for from-scratch pretraining (Tables 4–6). Map Polar (coeff swap) and NorMuon (post-NS adaptivity) as drop-in replacements of §3.2/§3.3 respectively, keeping Eq. 4 scaling fixed so comparisons stay iso-LR.
- **Verified code pointers in P18:** distributed implementation released with a promised Megatron-LM PR (§2.3, Algorithm 1) and gate-scaling code (Fig. 6) — exact repo URL NOT STATED in the PDF text read.
