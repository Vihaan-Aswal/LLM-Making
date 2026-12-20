# P26 On-Policy Delta Distillation (OPD2)
- **Source Type:** Primary Paper
- **Authors / Lab / Origin:** Byeongho Heo, Jaehui Hwang, Sangdoo Yun, Dongyoon Han | NAVER AI Lab | Global (manifest origin; paper p.1 affiliation only) | Jul 2026 (`arXiv:2607.15161v1 [cs.LG] 16 Jul 2026`, PDF footer p.1)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2607.15161 | https://arxiv.org/pdf/2607.15161 | https://arxiv.org/html/2607.15161 | `research/pdfs/P26_2607.15161_opd2.pdf` (4,033,567 B, 19 pp.) | HTML `research/pdfs/P26_2607.15161_opd2.html` (330,523 B) | extracted text `research/pdfs/P26_opd2_extracted.txt`
- **Pillar(s):** Pillar 6 (Primary — on-policy distillation / post-training), Pillar 7 (Secondary — training-cost/verbosity audit only; no inference/VRAM method is proposed)
- **Project Stage Relevance:** Stage 2 (Tiny Specialist, 0.6B–4B) as a candidate replacement for vanilla OPD **if** a paired teacher + teacher-base checkpoint exists; Stage 1 (100M–150M from scratch) not applicable directly (post-training method on already instruction/reasoning-tuned students, §3.1) — transferable only as a loss-design hypothesis
- **Recency & Supersession Check:** Current Dec 2026 candidate in the OPD lineage read this run. Competes with vanilla OPD (Eq. 1–3) and ExOPD reward extrapolation (ref [15], `arXiv:2602.12125`, implemented at λ=1.25, §3.2/§4). No GRPO baseline is run in this paper (§4 below), so it does **not** supersede GRPO on primary evidence here. Code availability is promised, not verified, in the primary: "Code will be available at https://github.com/naver-ai/opd2" (Abstract).
- **Verification Status:** Full Text + Ablations Verified (19-page PDF extracted via pypdf and read §§1–5 + Appendix Tables 10–12; HTML curl-fetched and spot-cross-checked against PDF tables). All benchmark and wall-clock numbers **Self-Reported** (author-run; no independent replication cited). Items absent from the primary are tagged NOT STATED; recomputed quantities are tagged **Derived**.

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** OPD2 replaces the vanilla on-policy distillation reward `log π*(yt) − log πθ(yt)` (teacher−student, Eq. 4) with a *delta signal* `RΔt = log π*(yt) − log π*base(yt)` (teacher minus its own pre-reasoning-tuning base, Eq. 5, §2.2), then centers it (Eq. 7) and gates it to zero whenever its sign disagrees with the vanilla OPD advantage (Eq. 8, §2.3). In 100-step post-training it is the best-average method in every Qwen3 size × mode × domain cell tested (1.7B/4B/8B, thinking and non-thinking, Tables 2–5, Self-Reported) and on Gemma4-E4B-it Math/Science (Tables 6–7), precisely where vanilla OPD often *degrades* the strong baseline.
- **Why an ML Researcher Cares:** It isolates *what the teacher's reasoning tuning changed* from what the student already knows. The teacher-vs-student reward confounds "teacher is better at this token" with "student is merely different from teacher" — including on wrong-reasoning tokens (Fig. 3, §2.2). The delta reward is a same-weights-family contrast, so its sign tracks reasoning correctness more robustly in the authors' token-level analysis (Fig. 3), and word-cloud/statistical analyses show it systematically boosts logical connectives (`hence`, `however`) and suppresses vague/exploratory narration (`perhaps`, `see`, `try`) relative to OPD (Fig. 2, Table 1).
- **Supersedes / Competes With:** Vanilla OPD (Eqs. 1–4) — beaten on averages in all Qwen3 cells and Gemma Math/Science (Tables 2–7); ExOPD [15] (teacher−base difference *amplified* by λ>1 to extrapolate beyond the teacher, §4) — beaten on averages everywhere, but ExOPD is the closest competitor and also needs the teacher-base model. **Not compared against GRPO, SFT, or DPO in any table** — the only "GRPO" occurrences are framing ( §2.1, "such as GRPO") and the TRL `GRPOTrainer` scaffold it modifies (§3.1). Any OPD2-vs-GRPO claim must come from other studies (see §7, P37), not this primary.

## 2. First-Principles Mechanism (Zero Buzzword Soup)
- **Baseline failure — teacher−student reward is magnitude-confounded (Fig. 3, §2.2 "Token-level signals"):** On a synthetically wrong trace ("3 × 2 = 6 … Therefore 6 balls"), both teacher and student assign low probability to the wrong tokens, but the *student* assigns still lower. `ROP Dt = log π* − log πθ` is then **positive on wrong reasoning**, reinforcing it. The delta signal compares two models from the *same* weights lineage (reasoning-tuned teacher vs its own base): the tuned teacher is more sensitive to incorrect reasoning tokens, so `RΔt` goes negative there. Authors' claim: Δ has a "superior–inferior relationship" on reasoning-critical words that teacher−student lacks.
- **Baseline failure 2 — the teacher's full distribution is the wrong target:** A reasoning-tuned teacher retains pre-tuning preferences (style, generic narration) that OPD faithfully copies but that are irrelevant to reasoning capability (Fig. 1, §1/§2.2). The base-model word cloud (Fig. 2b) shows exactly those natural preferences; Δ subtracts them out.
- **Failure the fix itself introduces — no convergence point (§2.3):** `RΔt` does not contain `πθ`, so maximizing it alone drives the student toward a one-hot on the max-Δ token. Two repairs: (i) **centering** — subtract the expected reward under the student's own distribution (Eqs. 6–7), the standard policy-gradient baseline; (ii) **joint conditioning / sign gate** — zero the advantage unless `AΔt` and the vanilla `AOPDt` agree in sign (Eq. 8). When `πθ = π*`, `AOPDt = 0` pointwise, so the gate switches OPD2 off — the student is not pushed past the teacher by the trace signal. Authors' summary (§2.3): updates restricted to "sign-consistent common descent directions," with `AΔt` setting magnitude.
- **What Δ actually boosts/suppresses (interpretation, with a caveat):** Fig. 2 (Qwen3-1.7B student, Qwen3-4B-Thinking-2507 teacher, 10k OpenMathReasoning questions): Δ enhances `hence, note, instead, however, yet`; suppresses `see, try, verify, confirm` vs OPD. Table 1 (Qwen3-8B student, Qwen3-30B-A3B-Thinking-2507 teacher / Qwen3-30B-A3B-Base; 10k questions/domain; 72.4M math / 53.3M code / 36.7M science tokens): enhanced fractions at ≥+1 shift reach 57–74% for `hence/imagine/thus` class words; suppressed class includes `perhaps` (49% math, 38% science), `tackle` (73% code). The authors read this as "explicit logical connection" up, "generic problem-solving narration" down. **Caveat for §6:** suppressing `verify/try/see`-class tokens may also suppress useful self-checking behaviour — the paper measures benchmark pass@1 only, not trace behaviour.

## 3. Exact Method, Math & Implementation Spec

### 3.1 Vanilla OPD baseline (the object being replaced), §2.1 Eqs. 1–3
Notation: `πθ` student, `π*` teacher, `π*base` teacher's base (pre-SFT/RL reasoning tuning), `x` question, `y∼πθ(·|x)` student rollout, `yt` sampled token at position `t` given prefix `y<t`.
```
LOPD(θ) = E[x∼D, y∼πθ(·|x)] [ DKL( πθ(y|x) ∥ π*(y|x) ) ]                 (1)  KL direction: student ∥ teacher
ROP Dt  = log π*(yt|x,y<t) − log πθ(yt|x,y<t)                              (2)/(4) sampled-token reward
∇θJOPD(θ) = E[ Σt Rt ∇θ log πθ(yt|x,y<t) ]                                 (3)  RL-style: maximize reward ≡ minimize KL
```
Eq. 2 is derived (§2.1) from the KL partial derivative w.r.t. the sampled-token probability, sign flipped, constant −1 omitted. **Critical implementation fact:** reward/gradient apply **only to sampled tokens**; no gradient flows to unsampled probabilities. The authors explicitly exclude top-k/unsampled-token OPD variants ("we will not cover them," §2.1; "not address these variants," §1).

### 3.2 Delta signal, §2.2 Eq. 5
```
RΔt = log π*(yt|x,y<t) − log π*base(yt|x,y<t)                              (5)
```
`π*base` = "the model prior to post-training" / "prior to instruction tuning for reasoning capability" (Abstract, §2.2) — i.e. the `-Base` checkpoint of the same family (concrete pairs in §3.5). Contrast with Eq. 4: the student term `log πθ` is *replaced* by `log π*base`. Δ is a log-ratio of two teacher-family distributions; it is **not** itself a normalized target distribution, and OPD2 is trained by the policy-gradient form (Eq. 9), not by minimizing a KL to a "delta distribution."

### 3.3 Centering + joint condition = the OPD2 advantage, §2.3 Eqs. 6–9
```
AOPDt = ROPDt − E[yt̃∼πθ(·|x,y<t)] ( log π*(yt̃) − log πθ(yt̃) )             (6)
AΔt   = RΔt   − E[yt̃∼πθ(·|x,y<t)] ( log π*(yt̃) − log π*base(yt̃) )         (7)
AD2t  = AΔt  if AΔt · AOPDt > 0,  else 0                                   (8)
∇θJOPD2(θ) = E[ Σt AD2t ∇θ log πθ(yt|x,y<t) ]                              (9)
```
- Expectation computed over **top-k = 1024 tokens of `πθ`** (not full vocab) "to save GPU memory" (§2.3; §3.1) — the expectation in Eq. 7 is over the *student's* distribution, evaluated with teacher/base log-probs on those candidate tokens.
- Gate semantics (§2.3): if `πθ = π*` then `AOPDt ≡ 0` pointwise ⇒ `AD2t = 0` (convergence point restored); sign disagreement ⇒ 0 (no update from that token). Magnitude from `AΔt`, direction vetoed by `AOPDt`.

### 3.4 Dataflow — the double-model requirement (stated, not implied)
```
per question x (1 completion only):
  student πθ ──rollout──► y ~ πθ(·|x)                          (vLLM, temp 0.7)
  y ──forward──► π*       : log π*(yt)                        ─┐
  y ──forward──► π*base   : log π*base(yt)                    ├─► RΔt (5), ROPDt (4)
  πθ top-1024 probs ──────► Eπθ[...] for centering (6)(7)     ─┘
  AD2t = gate(AΔt, AOPDt) (8) ──► ∇θ Σ AD2t ∇log πθ(yt) (9) ──► AdamW step on πθ only
```
Verbatim requirements: "ExOPD [15] and our OPD2 require teacher base" (§3.1); "only 1 completion is generated and forwarded to student, teacher, and teacher-base models to build corresponding distillation signals" (§3.1); Table 10 lists a `Teacher-base` checkpoint for every setting. **OPD2 therefore needs three resident models per signal: student + teacher + teacher-base** (vanilla OPD needs two). At inference only `πθ` is deployed (**Derived** from Eq. 9 — the distilled artefact is the student; the paper reports no inference-time teacher/base, §5).

### 3.5 "Short post-training" protocol — exact (§3.1 + Appendix pp.18–19, Tables 10–11)
| Knob | Value (primary) |
|---|---|
| Steps | **100 optimization steps**, results at final step (no best-checkpoint selection, §3.3/Fig. 4 caption) |
| Effective global batch | **256** (Qwen3-1.7B) / **288** (Qwen3-4B, -8B, Gemma4-E4B) (Table 10; App. p.18) |
| Completions seen | 1 per question; **<30k samples** total (§3.1) ⇒ **Derived: 25,600 (1.7B) / 28,800 (others)**; "each question used at most once… less than one training epoch" |
| Question pool | 100k-question subset, **1:1:1** Math:Science:Code from OpenMathReasoning [9], OpenScienceReasoning-2 [10], OpenCodeReasoning [11]; **questions only — traces/answers discarded** (§3.1) |
| Max completion / rollout temp | 8192 tokens / 0.7 (§3.1, Table 11); "temperature 0.7 for softmax after the model forward" (§3.1) |
| Optimizer | AdamW, lr **5×10⁻⁶**, cosine decay, warmup ratio 0.1, min-LR ratio 0.1, grad-clip 1.0 (Table 11/App.) |
| Reward handling | all rewards **scaled ×0.1** ("to prevent excessively frequent gradient clipping," §3.1); centering top-k **1024** |
| KL-to-reference | **β = 0, disabled** (Table 11: `KL coefficient β 0.0`) |
| Scaffold | TRL `GRPOTrainer` revised: single completion/question, token-level signals, **group normalization disabled** (§3.1); vLLM rollout — colocate TP=4 (1.7B) / server node TP=8 (others) (Table 10) |
| Hardware | NVIDIA H100 8-GPU nodes: 1.7B = 1 node; 4B/8B/Gemma = 4 nodes (24 GPU train + 8 GPU vLLM server) (Table 10, App. p.18, Table 9 caption) |
| Precision | **NOT STATED** anywhere (no bf16/fp16 mention in extracted text) — do not cite a dtype for these runs |

ExOPD comparator (§3.2): "implement ExOPD with λ = 1.25, following the setting reported in the original paper" — extrapolation of (teacher−base) beyond the teacher (§4), the nearest prior use of the teacher-base pair.

### 3.6 Student/teacher/base pairs and modes — lead claim VERIFIED with one correction (§3.1, Table 10)
HTML-lead claim "1.7B–8B, think/no-think" is **correct for Qwen3 students but incomplete overall**:
| Student | Teacher (non-thinking) | Teacher (thinking) | Teacher-base | Modes tested |
|---|---|---|---|---|
| Qwen3-1.7B | Qwen3-4B-Instruct-2507 | Qwen3-4B-Thinking-2507 | Qwen3-4B-Base | both |
| Qwen3-4B, Qwen3-8B | Qwen3-30B-A3B-Instruct-2507 | Qwen3-30B-A3B-Thinking-2507 | Qwen3-30B-A3B-Base | both |
| Gemma4-E4B-it | — | Gemma-4-31B-it | Gemma-4-31B | **thinking only** |
All students/teachers instruct-tuned; teacher-base is `-Base` (§3.1). Qwen3 non-thinking students are the *hybrid* Qwen3 checkpoints evaluated with thinking disabled, per §3.1 rationale (weak non-thinking ⇒ headroom; strong thinking ⇒ preservation test). Analysis-only settings (§2.2): word clouds use 1.7B/4B-Thinking-2507/4B-Base on 10k math questions; Table 1 statistics use 8B/30B-A3B-Thinking/30B-A3B-Base, 10k/domain. **Nothing ≤1B is tested** (smallest student 1.7B); conclusion's "1.7B-8B" (§5) describes Qwen3 students and silently omits the Gemma-E4B arm — cite as "Qwen3 1.7B–8B both modes + Gemma4-E4B-it thinking-only."

## 4. Verified Empirical Evidence & Ablations
All values **Self-Reported**, pass@1 averaged over repetitions (Table 12: AIME24/25 ×16, AMC/HMMT/MATH500/GPQA ×10, rest ×3; no best-of-k). Eval benchmarks (§3.1): Math = AIME24, AIME25, AMC23, HMMT25, MATH500, OlympiadBench, RGMath; Code = CodeContests, CodeForces, LiveCodeBenchv5, RGAlgorithmic; Science = GPQA, SuperGPQA, SciBench (14 total). Tables below reproduce the **domain/mode averages** exactly (per-benchmark cells in Tables 2–7 of the primary); "Avg" rows cited verbatim.

### 4.1 Qwen3 non-thinking (Tables 2–3, §3.2) — OPD2 best average in all 6 cells
| Student | Domain Avg | Orig | +OPD | +ExOPD | **+OPD2** | OPD2 − ExOPD |
|---|---|---:|---:|---:|---:|---:|
| 1.7B | Math | 34.8 | 51.0 | 51.4 | **54.6** | +3.2 |
| 4B | Math | 45.8 | 64.0 | 66.4 | **70.3** | +3.9 |
| 8B | Math | 46.9 | 65.9 | 67.8 | **71.6** | +3.8 |
| 1.7B | Code | 10.5 | 21.0 | 24.6 | **29.4** | +4.8 |
| 4B | Code | 22.1 | 31.4 | 37.2 | **40.1** | +2.9 |
| 8B | Code | 25.1 | 35.0 | 38.1 | **39.9** | +1.8 |
| 1.7B | Science | 30.8 | 36.5 | 36.5 | **38.8** | +2.3 |
| 4B | Science | 40.0 | 47.2 | 47.8 | **50.5** | +2.7 |
| 8B | Science | 43.5 | 49.7 | 50.2 | **51.6** | +1.4 |
Paper's headline (§3.2): OPD2-trained Qwen3-4B Math avg 70.3 exceeds OPD/ExOPD-trained 8B (65.9/67.8) — "gains comparable to, or greater than, increasing model size" (single-config comparison, Self-Reported).

### 4.2 Qwen3 thinking (Tables 4–5, §3.2) — vanilla OPD degrades; OPD2 improves every average
| Student | Domain Avg | Orig | +OPD | +ExOPD | **+OPD2** | OPD2 vs Orig |
|---|---|---:|---:|---:|---:|---:|
| 1.7B | Math | 59.2 | 57.1 | 58.4 | **62.7** | +3.5 |
| 4B | Math | 73.3 | 70.9 | 72.3 | **74.8** | +1.5 |
| 8B | Math | 73.7 | 72.2 | 73.6 | **75.9** | +2.2 |
| 1.7B | Code | 29.3 | 32.4 | 37.1 | **40.4** | +11.1 |
| 4B | Code | 48.7 | 46.4 | 49.2 | **50.8** | +2.1 |
| 8B | Code | 50.8 | 50.7 | 54.0 | **57.8** | +7.0 |
| 1.7B | Science | 40.1 | 41.7 | 42.2 | **43.4** | +3.3 |
| 4B | Science | 51.3 | 48.4 | 49.0 | **51.5** | +0.2 |
| 8B | Science | 53.0 | 50.9 | 52.0 | **54.6** | +1.6 |
Sharpest single cell (§3.2): Qwen3-8B HMMT25 thinking 44.3 (orig) → 52.3 (OPD2) vs 43.3 (OPD) / 46.3 (ExOPD). Per-benchmark exceptions exist (e.g. 1.7B non-thinking HMMT25: OPD 17.0 > OPD2 15.0, Table 2) — OPD2's claim is average-level, not per-benchmark dominance.

### 4.3 Gemma4-E4B-it, thinking only (Tables 6–7, §3.2) — best, but Code still below original
| Domain Avg | Orig | +OPD | +ExOPD | **+OPD2** |
|---|---:|---:|---:|---:|
| Math | 60.6 | 58.9 | 65.3 | **67.8** |
| Code | **55.2** | 36.9 | 45.1 | 49.5 |
| Science | 47.0 | 39.0 | 47.3 | **48.8** |
Vanilla OPD is destructive here (Code −18.3, Science −8.0 vs orig); OPD2 *retains* more (Code −5.7 vs orig) and wins Math (+7.2 vs orig; AIME24 51.7→69.2 vs ExOPD 59.6, Table 6) — a preservation result, not a Code improvement. §3.2 states this plainly: "none of the distillation methods surpasses the original model" on Gemma Code average.

### 4.4 Ablation (Table 8, §3.4) and training dynamics (Fig. 4, §3.3)
Table 8 values match the Qwen3-1.7B rows of Tables 2–5 (**Derived** identification — §3.4 text does not name the model; Science-thinking OPD2 prints 43.5 vs 43.4 in Table 5, rounding):
| Variant | Non-think M/C/S | Think M/C/S |
|---|---|---|
| OPD2 (full) | 54.6 / 29.4 / 38.8 | 62.7 / 40.4 / 43.5 |
| No delta signal (`AΔt → AOPDt`) | 50.5 / 22.5 / 35.9 | 57.4 / 32.1 / 41.3 |
| No condition (Eq. 8 gate removed) | **55.8** / 28.8 / 38.8 | 61.5 / 39.3 / 43.8 |
| No centering (`AΔt → RΔt`) | 54.9 / 28.5 / 38.8 | **63.1** / 39.3 / 43.3 |
Reading (§3.4, confirmed by table): **delta signal is the load-bearing term** (removing it costs −4 to −8 pts); gate and centering are "modest/inconsistent" — each *helps* in some cells and *hurts* in others (gate removal *improves* non-thinking Math 54.6→55.8; no-centering improves thinking Math 62.7→63.1). Do not implement gate/centering as proven necessities; implement Δ first, ablate the rest.
Dynamics (§3.3, Fig. 4, Qwen3-4B non-thinking): all methods jump early; OPD/ExOPD then "plateau or degrade," final < intermediate peak on Math/Code; OPD2 stays above throughout. All main tables report the **final (100-step)** point, explicitly not peak (§3.3) — honest reporting that also means 100 steps is not shown optimal.

### 4.5 GRPO comparison — NOT MEASURED in this primary
No GRPO/SFT/DPO training run, table, or number appears in §§3–5/Appendix. The method *uses* `GRPOTrainer` infrastructure with group normalization disabled and a single completion per prompt (§3.1) — i.e. deliberately unlike GRPO's grouped-baseline updates. Cite P26 only for OPD2 > OPD/ExOPD (Self-Reported averages above); OPD2-vs-GRPO per-FLOP claims belong to P37 (§7).

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** ≤4B: **yes** — students 1.7B, 4B, Gemma4-E4B-it (Tables 2–7). ≤1B / 100M–150M: **no** (smallest student 1.7B). Training exposure is tiny by post-training standards: 100 steps, 25.6k/28.8k completions (**Derived** from Table 10 batch × steps), <1 epoch over a 100k pool (§3.1) — but each completion is up to 8192 tokens (Table 11), so token exposure is up to ~210M/236M rollout tokens (**Derived** upper bound 25,600×8,192 / 28,800×8,192; actual mean length NOT STATED).
- **Expected behavior at 0.6B–4B (Stage 2):** directly in-range for 1.7B–4B students *provided* the gating asset exists: a same-family teacher **and its exact base checkpoint** (e.g. Qwen3-4B-Thinking-2507 + Qwen3-4B-Base for a 1.7B student, Table 10). For a 0.6B student no pair is tested; the Δ magnitude (teacher tuned vs base) does not shrink with student size in this design (Δ is student-independent), which argues the signal survives downscaling, but the gate `AΔt·AOPDt>0` depends on student−teacher agreement and may zero-out more tokens for a much weaker student — untested, must be measured (log gate-zero rate).
- **Expected behavior at 100M–150M (Stage 1):** the from-scratch model has no "teacher base" of its own lineage at that scale in this recipe, and OPD2 presumes an already reasoning-tuned student (§3.1 starts from instruct students). Treat as Stage-2 post-training only; the transferable Stage-1 lesson is the *contrastive-reward idea* (reward = tuned−base log-ratio), not a validated 100M recipe.
- **Axis 2 — params (total/active/offloaded):** deployment = student only (**Derived**, §3.4). Training-resident set is the cost: student (trainable) + teacher + teacher-base (frozen forwards) + vLLM rollout engine. Teacher sizes: 4B (for 1.7B student), 30B-A3B (for 4B/8B), 31B (for Gemma-E4B) (Table 10). **Derived-if-BF16 weight floor for the teacher pair alone** (precision NOT STATED, illustration only): 2×params×2 B = 16 GB (4B+4B), 120 GB (30B+30B), 124 GB (31B+31B) decimal, spread over 8–32 H100s per Table 10 — i.e. teacher-pair weights alone exceed a 4GB laptop by 4–31× before student/optimizer/KV. No host-RAM offload scheme is described or measured.
- **Axis 3 — peak VRAM / KV bytes-per-token:** **NOT STATED** (no GB figures, no KV B/token anywhere; inference KV is the student's own architecture property, unchanged by OPD2). Only memory statement: top-k=1024 centering expectation "to save GPU memory" vs full-vocabulary average (§2.3). On a 4GB VRAM / 16GB RAM laptop OPD2 training as configured (H100 nodes, Table 9/10) is infeasible; a student-scale rerun must shard/sequence the three forwards and re-measure — nothing in the primary validates that path.
- **Axis 4 — output tokens & wall-clock:** Wall-clock is measured (Table 9, §3.5, Self-Reported, H100): OPD2 **5.5 h** (1.7B, 1 node), **9.3 h** (4B), **9.6 h** (8B), **13.8 h** (Gemma-E4B) for 100 steps = **+24% / +28% / +27% / +8% vs vanilla OPD** (ExOPD +19/+26/+24/+9% — comparable, since it also forwards the base). Per-step **Derived**: ~3.3 / 5.6 / 5.8 / 8.3 min. Authors note the Eq. 5 implementation is unoptimized, so overhead "can be further reduced" (§3.5). **Length effects: NOT MEASURED** — no mean/max generated-length table for trained models on any benchmark; rollout cap 8192 (Table 11) is a training bound, not a verbosity result. (Analysis traces in Table 1 averaged, **Derived**, 72.4M/10k≈7,240 math tokens per 8B-student response — that is signal-analysis generation, not post-OPD2 eval verbosity.) Any Stage-2 adoption must log output tokens/task vs orig/OPD — the primary leaves the P28/P37 length-inflation question (§7) unanswered for Δ specifically.
- **Capability axis caveat:** gains concentrate where headroom/preservation matters (weak non-thinking +20 Math avg at 1.7B, Table 2; strong thinking +1.5–3.5, Table 4). Thinking-mode Science at 4B is +0.2 (51.3→51.5, Table 5) — within unstated noise (no CIs/seeds reported; repetition averaging only, Table 12).

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
- **Requires a checkpoint pair most tiny projects don't have:** teacher + *its* base (`-Base`) with matched tokenizer/family (Table 10). If you only have a downloaded instruct teacher, OPD2 cannot be constructed as published; substituting a different base breaks the same-lineage premise that makes Δ sign-meaningful (§2.2, Fig. 3 argument).
- **Raw Δ diverges to one-hot** without centering/gate (§2.3) — and the ablation shows the safeguards are inconsistent (Table 8: removing gate *improves* non-thinking Math; removing centering *improves* thinking Math). The published Eq. 8 configuration is a point estimate, not a swept optimum; no LR/steps/gate sweep is reported (single lr 5×10⁻⁶, single 100-step recipe, Table 11).
- **Vanilla OPD actively harms strong students** (thinking Math −1.5 to −2.4 all sizes, Table 4; Gemma Code −18.3, Table 7) and **ExOPD is inconsistent** (§3.2). OPD2 mitigates but does not repeal this: Gemma Code remains −5.7 below the original (Table 7). "Best among distillation methods" ≠ "improves your model" — always gate on orig-baseline retention per domain.
- **Early-peak-then-degrade dynamics** (Fig. 4, §3.3): training past the useful point loses performance; all headline numbers are step-100 final, not peak-selected. A Stage-2 rerun needs per-step eval + a stopping rule, which the paper does not provide.
- **Sampled-token-only credit (§2.1):** unsampled tokens get no gradient; authors exclude top-k/full-vocab KD variants. Δ's token-level virtues (connectives vs narration, Fig. 2/Table 1) may partly reflect suppressing exploration/verification tokens (`verify`, `try`, `see`) — beneficial on these 1-shot pass@1 benchmarks, risky for long/self-correcting traces. No repetition, degeneration, or length audit is reported.
- **No GRPO/SFT baseline, no seed variance:** single 100-step run per cell implied; tables give repetition-averaged pass@1 (Table 12) with no ±/seeds. Cross-method gaps of +1–2 pts (e.g. 8B Science non-think +1.4 over ExOPD, Table 3) cannot be significance-tested from the primary.
- **Contamination audit NOT STATED:** training uses questions-only from OpenMath/OpenScience/OpenCodeReasoning with traces discarded (§3.1); overlap vs the 14 eval benchmarks is neither asserted nor audited in the text read.
- **Reward scaling sensitivity:** ×0.1 global reward scale + clip 1.0 to avoid "excessively frequent gradient clipping" (§3.1) — the unscaled Δ distribution (log-ratios can be large, cf. ±6 clipping in Fig. 3) interacts with clip fraction; no clip-rate is reported. Reproduce the ×0.1 or expect different dynamics.
- **Benchmaxxing shape:** 14 benchmarks × 3 domains, all reasoning pass@1, temp/repetition protocol in Table 12, no general chat/IF/tool-use eval — capability claims are reasoning-only. Gemma arm is thinking-only, so "generalizes across families" (§3.2) rests on one cross-family student.

## 7. Interactions & Conflicts With Other Pillars
- **P25 Survey (`arXiv:2604.00626`, cited as ref [52] in P26 §4):** P26 slots into the survey's reward-design axis as a *signal-replacement* OPD (change `logπ*−logπθ` to `logπ*−logπ*base`), explicitly *not* a student-state-coverage variant (top-k/unsampled excluded, §1/§2.1). Read P25 for the taxonomy; cite P26 for the Δ instance.
- **P27 Synergy (SFT/RLVR/OPD compatibility):** P26's students are already reasoning-tuned and teachers are reasoning-tuned + base-paired (§3.1) — consistent with P27's compatibility-over-teacher-scale finding (manifest note; verify in P27 dossier, not assumed here). Practical consequence: OPD2's gate (Eq. 8) is itself a compatibility filter — when Δ and vanilla-OPD signs conflict, it abstains. Budget a warmup/compatibility check (P27) before blaming Δ.
- **P28 Gains-and-Collapse / P37 Strong-to-Weak vs GRPO:** P26 measures **neither** length collapse **nor** GRPO (§4.5/§5) — the two guardrails the project mandates. Pair any OPD2 adoption with P28's masking/SFT-init mitigations and P37's per-FLOP GRPO comparison; P26's Table 9 wall-clock (+8–28% over OPD) is a training-time input to that comparison, not a verdict.
- **P32 Dr. GRPO / P33 ALP (length control):** since OPD2 verbosity is unmeasured (§5 Axis 4), length-controlled RL (P32/P33) is the complementary Stage-2 component if Δ-trained traces lengthen — measure first.
- **R54 multilingual follow-up (`arXiv:2608.05802`, REF_ONLY in manifest):** manifest abstract note warns English-only OPD shifts responses toward English. **P26 itself is English-benchmark-only** (Math/Science/Code pass@1, §3.1/Table 12; no multilingual eval) — do not claim multilingual safety from P26; the R54 warning governs multilingual Stage-2 use until read in primary.
- **ExOPD (ref [15], `arXiv:2602.12125`):** closest relative — same teacher+base pair, opposite use: ExOPD *extrapolates* (teacher + λ(teacher−base), λ=1.25 here) to go beyond the teacher; OPD2 *uses Δ as the reward* with a teacher-agreement gate (§4). Both pay the same double-forward cost (Table 9); P26's averages favour OPD2 in every cell (Tables 2–7) at this λ/step budget only.
- **Conflicts:** (i) teacher-pair requirement vs teacher-free OPSD/SDPO lineage (P39 audit) — OPD2 is external-teacher by construction, useless where no pair exists; (ii) Δ suppresses verification/exploration vocabulary (Fig. 2) vs P28's collapse-to-verbose-repetitive failure — opposite-token risks, both need trace audits; (iii) H100 multi-node recipe (Table 10) vs 4GB-laptop Stage-2 target — cost transfer unproven (§5).

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict:** **Stage 2 Core Method — adopt as the default OPD variant to beat vanilla OPD, conditional on checkpoint-pair availability** (Table 10 pairs). Not a Stage-1 method. Not a GRPO replacement on this evidence (§4.5).
- **Minimal faithful implementation (from Eqs. 5–9 + Tables 10–11):**
  - Rollout: student generates 1 completion/question (vLLM), temp 0.7, cap 8192 train tokens.
  - Score the *same* completion with teacher and teacher-base; `RΔt` (Eq. 5), `ROP Dt` (Eq. 4).
  - Center both over student top-k=1024 (Eqs. 6–7); gate `AD2t = AΔt if AΔt·AOPDt>0 else 0` (Eq. 8); policy-gradient `Σ AD2t ∇logπθ(yt)` (Eq. 9) on sampled tokens only.
  - Train: AdamW lr 5×10⁻⁶, cosine (warmup 0.1, min-ratio 0.1), clip 1.0, rewards ×0.1, β=0, 100 steps, batch 256–288, questions-only mixture (traces discarded), each question ≤once.
  - Log gate-zero rate, Δ-sign agreement rate, clip fraction, and mean output length vs orig/OPD — all unreported in the primary and all load-bearing for a smaller student (§5/§6).
- **First Stage-2 experiment matrix:** student 0.6B–1.7B × {orig, OPD, OPD2, ExOPD λ=1.25} with a paired teacher/base (e.g. Qwen3-1.7B student ← Qwen3-4B-Thinking/Instruct-2507 + Qwen3-4B-Base), 100 steps at Table 11 settings, per-step eval (Fig. 4 lesson), reporting final **and** peak, plus tokens/task. Success criterion from Tables 4–7 shape: OPD2 ≥ orig on *every* domain average (preservation), not merely > OPD.
- **What not to copy blindly:** the gate/centering (Table 8 inconsistency — ablate), the 30B-A3B/31B teacher scale (Table 10 — cost, §5 Axis 2), and the H100 node layout (re-measure VRAM; NOT STATED). Precision/dtype NOT STATED — choose and record your own.
- **Verified open-source links (this run):** paper https://arxiv.org/abs/2607.15161 (PDF `research/pdfs/P26_2607.15161_opd2.pdf`, HTML `research/pdfs/P26_2607.15161_opd2.html`); code URL as printed in Abstract: https://github.com/naver-ai/opd2 — **availability NOT verified this run** (future-tense "will be available"); scaffold named: TRL `GRPOTrainer` + vLLM (§3.1, refs [19][21]).
