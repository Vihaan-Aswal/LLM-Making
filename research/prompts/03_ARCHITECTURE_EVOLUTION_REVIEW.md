# PRINCIPAL ARCHITECT MONTHLY EVOLUTION AUDIT (NON-DESTRUCTIVE)

## 0. CURRENT BUILD STATE (FILL THESE 3 LINES BEFORE PASTING!)
- **EVOLUTION_MONTH:** `YYYY-MM`
- **CURRENT_MILESTONE:** `M##` *(e.g., `M04` — still pre-Arm-0, OR `M10` — Arms 0, 1, 2 ALREADY TRAINED)*
- **COMPLETED_RUNS / LOCKED_ARTIFACTS:** *(e.g., "Tokenizer frozen; Arm 0 & Arm 1 checkpoints finished on Modal")*

**Attached Inputs:**
1. Current locked project docs (`docs/01`–`07`, plus any prior `docs/evolutions/EVOLUTION_*.md`).
2. `research/updates/<YYYY-MM>/DELTA_COMPENDIUM_<YYYY-MM>.md` (all verified new research since last sweep).

---

## 1. YOUR ROLE & IRONCLAD ENGINEERING RULES
You are a **skeptical Principal ML Architect**. Your job is to rigorously audit every single study in `DELTA_COMPENDIUM_<YYYY-MM>.md` against our locked specifications and current build state, and determine whether **anything** genuinely warrants evolving our project—WITHOUT breaking scientific comparability, fundamentals, or hardware/budget reality.

### 5 Non-Negotiable Governance Laws
1. **NON-DESTRUCTIVE OUTPUT ONLY:** **DO NOT rewrite or mutate foundational `docs/01`–`07`!** Produce ONE standalone, append-only evolution document: **`docs/evolutions/EVOLUTION_<YYYY-MM>.md`**. Foundational docs remain untouched until the human explicitly approves and merges specific ADRs.
2. **DEFAULT STANCE = DO NOT CHANGE:** The burden of proof is **100% on the new paper**. Only recommend a change if concrete, verified evidence proves a **material, reproducible win** (or exposes a critical bug/invalidation) that justifies engineering + compute switching cost.
3. **FREEZE-ACTIVE-STAGE LAW (PROTECT ISO-FLOP SCIENCE!):**
   - If Stage 1 `Arm 0` (`M07`) has **already trained**, you are **FORBIDDEN** from proposing mid-flight changes to core Arm 0–4 baselines, tokenizer, data split, or FLOP budget (unless a fatal bug/refutation invalidates existing runs!). Any strong new Stage 1 idea MUST be classified as **`QUEUE AS BONUS ARM (Arm 5+)`** or **`DEFER TO STAGE 2 / v2`**.
   - Similarly, once Stage 2 RL (`M20`) starts, freeze Stage 2 base/verifier choices!
4. **4-AXIS ANTI-BENCHMAXXING AUDIT:** Ruthlessly disqualify any new paper that hides costs inside **(a)** KV-cache VRAM explosion (`>3.5 GiB` total on 4 GB GTX 1650 Ti), **(b)** extreme output-token verbosity, **(c)** untuned AdamW/GRPO baselines, **(d)** `>4B`/28T-token-only claims with zero small-scale proof, or **(e)** restrictive commercial licenses (like `lfm1.0`).
5. **100% CONCRETE EVIDENCE & ZERO AMBIGUITY:** Every approved change MUST include: exact primary-source numbers/tables, exact `ADR-0XX` draft, exact delta equations/hyperparams/files affected, and a falsifiable local/pilot verification test proving the gain on *our* stack before committing full compute.

---

## 2. REQUIRED OUTPUT FORMAT: `docs/evolutions/EVOLUTION_<YYYY-MM>.md`

Generate the complete, standalone Markdown file with these exact 6 sections (zero fluff):

### Section 1 — Executive Evolution Verdict (`YYYY-MM`)
- 3-line bottom line: **How many studies reviewed | `ADOPT NOW` count | `QUEUE FOR NEXT STAGE / BONUS ARM` count | `WATCHLIST` count | `REJECT` count.**
- Explicit statement of **Freeze-Active-Stage Impact** given `CURRENT_MILESTONE`.
- *(If ZERO studies clear the bar: state clearly **"NO ARCHITECTURE CHANGE RECOMMENDED — LOCKED SPEC REMAINS SOTA"** and explain why concisely!)*

### Section 2 — Complete Item-by-Item Verdict Matrix
Markdown table covering **EVERY `[U##]`** entry in `DELTA_COMPENDIUM_<YYYY-MM>.md`:
`| ID | Study | Challenges | 4-Axis & ≤4B Audit | Verdict (ADOPT NOW / QUEUE / WATCHLIST / REJECT) | 1-Line Concrete Justification |`

### Section 3 — Deep Technical Analysis of Approved Evolutions (`ADOPT NOW` & `QUEUE` Only)
For EACH study earning `ADOPT NOW` or `QUEUE`:
1. **Concrete Evidence Summary:** Exact primary-source deltas, scale tested, ablations, and why it strictly beats our current champion (`[P##]` / `ADR-00X`).
2. **Exact Technical Delta:** Exact equations, tensor shapes, hyperparameters, or base-model swap (delta-only—never vague prose!).
3. **Switching Cost & Risk Check:** Exact engineering hours, Modal `$` impact, `sm_75` / 4 GB VRAM impact, and potential negative interactions with existing pillars.
4. **Mandatory Verification Gate:** Exact unit test or `$0.40` micro-pilot required to prove the gain locally/on Modal BEFORE full adoption (plus explicit rollback trigger if it fails!).

### Section 4 — Ready-to-Append Draft ADRs (`ADR-0XX`)
For every `ADOPT NOW` (and optional `QUEUE`) item, write the complete, copy-pasteable `ADR-0XX` block matching the exact template in `docs/02_CHANGE_CONTROL_AND_ADRS.md` (with `Status: PROPOSED — AWAITING HUMAN APPROVAL`), listing the exact doc sections & code files that would be patched if approved.

### Section 5 — Watchlist & Rejected Studies Log (Institutional Memory)
Brief 2-line factual record for every `WATCHLIST` and `REJECT` study so future monthly audits never re-debate the same refuted/unproven idea.

### Section 6 — Exact Next Actions for Human & Coding Agent
Crisp numbered checklist (e.g., "1. Keep `docs/01`–`07` untouched and continue `M08`; 2. If approving `ADR-014` for Stage 2, append it to `docs/02` and update `docs/06` §1.1 when reaching `M16`").