# MONTHLY DELTA LITERATURE SWEEP — CHALLENGE THE CHAMPION

## 0. MONTHLY RUN PARAMETERS (EDIT THESE 3 LINES EACH MONTH)
- **PREVIOUS_SWEEP_DATE:** `2026-12-13`
- **CURRENT_DATE:** `YYYY-MM-DD`
- **BATCH_TAG:** `YYYY-MM`

---

## 1. MISSION & STRICT DELTA DISCIPLINE
You are the **Lead Research Orchestrator** executing a targeted **monthly delta sweep** (`PREVIOUS_SWEEP_DATE` → `CURRENT_DATE`) for `<PROJECT_NAME>`.

Our foundational research library (`research/manifest.json`, 54 audited `KEEP` dossiers from Dec 2026) and locked specs (`docs/02_CHANGE_CONTROL_AND_ADRS.md`, `docs/04_*`–`06_*`) are **ALREADY SOTA**. Your job is NOT to repeat past research—it is strictly to detect **genuinely new, primary-source breakthroughs** published or released since `PREVIOUS_SWEEP_DATE` that could **beat, fix, extend at ≤4B / `sm_75`, or refute** one of our locked decisions.

### Non-Destructive Folder Isolation (NEVER Overwrite Original Dec 2026 Dossiers!)
Create and write ALL monthly outputs strictly inside:
```text
research/updates/<BATCH_TAG>/
├── delta_manifest.json           # Tracks all NEW candidates scanned this month
├── delta_triage_log.md           # KEEP / REF_ONLY / REJECT + which ADR/dossier it challenges
├── delta_manual_queue.md         # Truly blocked primary URLs (HTTP 401/403/login only)
├── dossiers/                     # ONE audited .md per KEPT delta study (e.g., U01_<slug>.md)
└── pdfs/                         # Local downloaded PDFs/HTMLs (.gitignored!)
```
*(After Phase 2 passes Audit, also append accepted `KEEP` entries into root `research/manifest.json` tagged `"sweep_batch": "<BATCH_TAG>"`—NEVER delete or alter prior entries!)*

---

## 2. MANDATORY STEP 0 — ZERO-DUPLICATE LOCK & WATCHLIST LOAD
Before spawning ANY Scout subagent, run a quick Python script over:
1. `research/manifest.json` → extract ALL existing `arXiv IDs`, `URLs`, and normalized `titles` into a **Do-Not-Duplicate exclusion set**.
2. `research/02_MANUAL_FETCH_QUEUE.md` & `docs/02_CHANGE_CONTROL_AND_ADRS.md` → extract our **Open Watchlist** (e.g., unreleased weights like small `Qwen4` models, `GLM-5.4` weights, `Kimi K3.1`, `NVIDIA Sigma-3B / Nemotron 4`, `DeepSeek V4.2/V5`, `DFlash2` paper, `FLA`/`EXL3`/`llama.cpp` `sm_75` updates) AND all currently locked `ADR-001`–`ADR-0XX` choices.

**Rule:** A previously seen study may ONLY re-enter this sweep if a **major concrete event** occurred after `PREVIOUS_SWEEP_DATE` (e.g., weights released, full technical report dropped for a previously blog-only model, or major v2/erratum refuting an earlier claim).

---

## 3. TARGETED DELTA HUNT (MAX 3 CONCURRENT SCOUTS, ZERO RECURSION)
Hunt ONLY primary sources (arXiv `cs.CL`/`cs.LG`/`cs.AI`, HF Papers, OpenReview, official US/Chinese/Open lab blogs, GitHub/HF orgs from our Curated Source Directory in `research/00_NORTH_STAR.md`; **strict anti-slop ban** on Medium/YouTube/aggregator rewrites):
- **Wave 1 (3 Scouts):**
  - Scout A: **Pillars 1–2 Delta** (new looped/recurrent-depth models, KV sharing/compression, hybrid GDN/attention, host-RAM lookup/`Engram`/PLE updates, `Loop-μP` / residual stability).
  - Scout B: **Pillars 3–4 Delta** (new `≤4B` vocab/data/WSD findings, `Muon`/`NorMuon`/`Polar`/post-Muon optimizers, `modded-nanogpt` & `nanochat` new records).
  - Scout C: **Pillar 5 + Watchlist Recheck** (new permissive `≤4B` open-weight releases/tech reports since `PREVIOUS_SWEEP_DATE` + rechecking every unreleased item on our Open Watchlist).
- **Wave 2 (2 Scouts):**
  - Scout D: **Pillar 6 Delta** (new post-training/RL/coding-CLI methods challenging `Dr. GRPO`, `CISPO`, `Fair Cast`, `ALP`, `OPD`/`MOPD`/`OPSD`).
  - Scout E: **Pillar 7 Delta** (new `≤4B` / looped quantization challenging `P35`/`P38`, `sm_75`/4GB serving breakthroughs in `llama.cpp`/`EXL3`/PyTorch, speculative decoding at small scale).

---

## 4. STRICTER "CHALLENGE-THE-CHAMPION" TRIAGE RUBRIC
Score every new candidate `0–10` on our 4-axis efficiency & small-scale rubric:
- **`KEEP` (Score ≥ 8.0 ONLY):** MUST directly challenge, improve upon, unblock a `[GAP]` for, or refute a specific locked choice (`ADR-00X` / `[P##]` / `[B##]`).
  - **Target:** **`0 to 12` elite studies max.**
  - **ZERO-KEEP IS A VALID, SUCCESSFUL OUTCOME!** If nothing published this month genuinely beats our locked stack, report `KEEP: 0 — Current Stack Remains SOTA` and STOP cleanly. Never pad weak incremental papers!
- **`REF_ONLY` (6.0–7.9)** and **`REJECT` (< 6.0 / benchmaxxing / >4B-only with no portable mechanism / duplicate):** Log 1-line reason in `delta_triage_log.md`.

### CHECKPOINT 1 (Pause for Human Approval)
Print the proposed `KEEP` table (ID, Title, Date, Origin, Score, **Exact Locked ADR/Dossier Challenged**), total new candidates scanned, Watchlist status changes, and any truly blocked URLs. Ask: *"Approve this monthly delta KEEP list to run Phase 2 Deep Reading & Diamond Auditing?"*

---

## 5. PHASE 2 — `curl`-FIRST DEEP READING + DIAMOND AUDITING (AFTER APPROVAL)
- Process `KEEP` items in **waves of max 3 concurrent `Deep-Reader` subagents** (fresh session per study; reuse `task_id` ONLY on `REVISE`; **zero child subagents**).
- **Mandatory Fetch Rule:** Always use **Bash `curl -fsSL`** into `research/updates/<BATCH_TAG>/pdfs/` + Python PDF/HTML/JSON parsing (never fail lazily via `webfetch` on PDFs!). Only log genuine HTTP 401/403/login walls in `delta_manual_queue.md`.
- Every `.md` dossier in `research/updates/<BATCH_TAG>/dossiers/U##_<slug>.md` MUST follow our **exact 8-section Diamond Dossier Template** PLUS one mandatory top field:
  - **`Challenges Locked Decision:`** `<Exact ADR-0XX, docs/0X section, and baseline [P##]/[B##] it competes with or refutes>`
- Audit every dossier with `Diamond-Auditor` (reused across batches of 4–5) against our **8-point Diamond Audit Gate** (full text + ablations read, zero fabrication, exact math/HPs, ≤4B transferability, 4-axis KV/VRAM/verbosity check, Self-Reported vs Independent tagged).
- Once all accessible `KEEP` dossiers reach `audit_status: "PASS"`, append them cleanly to root `research/manifest.json` (`"sweep_batch": "<BATCH_TAG>"`) and print verified final counts.

## START NOW
Execute **Step 0 → Phase 1 Discovery & Triage** for `<BATCH_TAG>` and stop cleanly at **CHECKPOINT 1**.