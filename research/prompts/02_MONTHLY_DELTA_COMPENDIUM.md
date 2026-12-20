# BUILD ZERO-LOSS MONTHLY DELTA COMPENDIUM

## 0. RUN PARAMETER (EDIT THIS LINE)
- **BATCH_TAG:** `YYYY-MM`

---

## 1. TASK
Compile ALL audited `PASS` dossiers inside `research/updates/<BATCH_TAG>/dossiers/` (plus high-signal Watchlist updates from `research/updates/<BATCH_TAG>/delta_triage_log.md`) into ONE single, ultra-dense, zero-loss technical digest ready to upload to our external **Principal Architect** model:

`research/updates/<BATCH_TAG>/DELTA_COMPENDIUM_<BATCH_TAG>.md`

## 2. GOLDEN RULE: ZERO LOSS OF TECHNICAL SUBSTANCE
- **CUT ONLY:** boilerplate intros, repeated headers, filler prose.
- **NEVER CUT:** exact equations/update rules, exact hyperparams/configs, exact quantitative ablation tables (preserving `Self-Reported` / `Independent` / `DERIVED` / `[NOT STATED]` tags), exact 4-axis efficiency & `4GB`/`sm_75` measurements, failure modes/contradictions, code links, AND the exact **`Challenges Locked Decision`** mapping (`ADR-0XX`, `docs/0X` §, baseline `[P##]`).
- **ZERO FABRICATION:** Every claim MUST trace verbatim to the audited dossiers in `research/updates/<BATCH_TAG>/dossiers/`.

## 3. EXECUTION PIPELINE (NO LAZY ONE-SHOT RE-COPYING!)
1. **Compile:** Read every `PASS` dossier in `research/updates/<BATCH_TAG>/dossiers/` (if `> 6` dossiers, split cleanly across max 2–3 fresh subagents by pillar; if `≤ 6`, one focused pass) and write dense structured entries using the exact **Per-Dossier Dense Schema**:
   ```markdown
   ### [U##] <Exact Title> (<YYYY-MM> | <Origin> | <Stage 1 / Stage 2 / Both>)
   - **Challenges Locked Decision:** <Exact ADR-0XX | docs/0X § | Baseline [P##]/[B##] challenged>
   - **Source & Scale Tested:** <Primary URL> | <Exact param sizes & token budgets> | <License>
   - **Core Mechanism & Math:** <Exact equations, update rules, configs, hyperparams>
   - **Key Empirical Numbers & Ablations:** <Verified deltas, Table/Fig cites, Self-Reported/Independent/DERIVED>
   - **4-Axis Efficiency & 4GB/SM75 Reality:** <KV B/tok, Host RAM, peak VRAM, verbosity, wall-clock tok/s, sm_75 status>
   - **Failure Modes, Gotchas & Benchmaxxing Check:** <Instabilities, hidden compute/teacher/data confounds, negative results>
   - **Code & Direct Comparison vs. Our Current Champion:** <Exact head-to-head delta vs our locked choice>
   ```
2. **Audit Pass:** Dispatch one read-only `Diamond-Auditor` subagent to verify against raw dossiers: `100%` ID coverage, zero dropped equations/numbers/failure modes, zero hallucinated values. Fix any gaps immediately.
3. **Deterministic Python Assembly & Verification (`encoding="utf-8"`):**
   Write and run `research/updates/<BATCH_TAG>/build_delta_compendium.py` to:
   - Programmatically assert **every `PASS` dossier in `delta_manifest.json`** appears in `DELTA_COMPENDIUM_<BATCH_TAG>.md` (`missing: []`, `duplicates: []`, min entry size `≥ 1,200` bytes).
   - Prepend an auto-generated **Delta Coverage Header & Quick Impact Table** (ID, Date, Challenged ADR, Stage Affected) and append a brief **Watchlist & High-Signal `REF_ONLY` Delta Appendix** (e.g., newly released weights or unresolved blockers).
   - Print exact executed verification stats (expected vs found, file size, line count).

## START NOW
Execute steps 1–3 for `<BATCH_TAG>` and print the verified Python script output.