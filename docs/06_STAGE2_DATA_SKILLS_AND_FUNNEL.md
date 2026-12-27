# 06 — Stage 2 Data Factory, Dynamic Skill Kit & 5-Stage Verification Funnel

**Version:** `v2.1 (Final Pre-Build Freeze, Dec 17 2026)` · **Status:** LOCKED (`ADR-014`, `ADR-015`, as amended by `ADR-019`, `ADR-020`, `ADR-022`, `ADR-023`)  
**Target Domain:** Coding & Terminal / Linux CLI Reasoning (formally confirmed at Stage 1 → Stage 2 Gate `M15`)  
**Legal & Quality Bar:** `100%` MIT / Apache-2.0 clean data provenance; zero closed-API outputs; zero unverified traces; strict `4 GB` VRAM (`≤ 3.5 GiB`) context discipline.

---

## 1. Verified Teacher Selection & Quantization Law (Dec 17, 2026 — `ADR-014`)

### 1.1 Live-Verified Open-Weight & Reference Landscape (AA Intelligence Index v5.0.2)
| Model | AA v5.0.2 | License / Status | API Price (In / Out per 1M) | Role in `<PROJECT_NAME>` |
| :--- | :---: | :---: | :---: | :--- |
| **`DeepSeek-V4.1-Flash-1214`** *(Dec 14, 2026)* | **`41`** *(**49** Coding Agent — tied #1 open)* | **MIT** (open weights on HF, native **hybrid `FP8` dense + `FP4` routed experts**) | **`$0.15` / `$0.60`** off-peak (`$0.003` cache; `2×` peak windows `01–04` & `06–10 UTC`) | **PRIMARY WORKHORSE (`85%`):** `Terminal-Bench 4.1: 61.1` (AA indep: `53%`), `DeepSWE: 77.2`, `LiveCodeBench: 92.8`, `OSWorld: 83.3`. Run strictly **outside peak windows** (`06:30–09:30` & `11:30–15:30 IST`) via MIT-weight providers with **`temp = 1.0, top_p = 1.0`**, **`reasoning_effort = "low"`** default (`"high"` failover only), sequential repo batching for `$0.003/1M` prefix caching, explicit single-vs-parallel tool-call array alignment! |
| **`inclusionAI/Ling-3.3-flash`** *(Dec 26, 2026)* | **`41`** *(AA v5.1.1; `195K` out-tok/task)* | **Pure `MIT`** *(HF front-matter; no `LICENSE` file in repo)* | Open weights (`FP8`, `566.7 GB`) | **DEFERRED `M18` `15%` SHORTLIST (#1 Pure-OSI, `ADR-022`):** `560B/25B` MoE (`63 KDA + 9 CSA`). `TB 4.1: 61.1` (exact tie w/ DeepSeek), `SkillsBench: 78.2`, `Toolathlon: 77.2`, `DeepSWE v1.1: 74.3`, `AA-Omniscience` hallucination **`20.8%`**. |
| **`Muse-Glimmer-1.5-30B`** (`meta-models/Muse-Glimmer-1.5-30B`) | — *(`DeepSWE v1.1: 74.1`, `FrontierCode-AA 2.0: 26.2%`, `66.2K` tok/task)* | **Pure `Apache-2.0`** (synthetic data explicitly approved) | Open weights | **DEFERRED `M18` `15%` SHORTLIST (#2 Concise Backup, `ADR-022`):** `3×` more concise; pure `Apache-2.0` keeps Stage 2 weights `Apache-2.0`. |
| **`Mistral 5 Flash`** (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) | **`40.4`** *(`Coding Agent v2.1: 43.1`, `AA Cyber v1: 65.0`, `+8.2` pts vs DeepSeek)* | **`Mistral 5 Ecosystem License`** (verbatim §1(e)+§3(b) viral clause: `<$1B`/non-MaaS; Stage 1 stays `Apache-2.0`) | Open weights | **DEFERRED `M18` `15%` SHORTLIST (Conditional, `ADR-022`):** Strongest cyber/coding diversity candidate if viral license terms are accepted at `M18`. |
| **`Tencent Hy4.1-flash`** *(Dec 2026)* | — *(`OSWorld 2.1: 74.9%`, no AA-Index in README)* | **`Tencent Hy License 1.0`** (§10 **`>$50M` rev / `>100M` MAU MaaS** separate license) | Open weights (`BF16+INT4`) | **FLAGGED (License Check):** `220B/~12B` active incl. `63.5B` Engram; MaaS clause restricts remote API services above threshold. |
| **`MiniMax-M4`** *(Dec 3)* / **`Kimi K3.2 Flash`** *(Dec 2026)* | **`47`** / **`44`** *(AA v5.1.1; `297K` out-tok)* | Pending open weights & license *(Kimi: proprietary, weights/API forthcoming)* | `$0.80/$3.10` / `$0.30/$1.20` (`$0.006` cache) | **DEFERRED `M18` `15%` SHORTLIST (#4, `ADR-022`):** Evaluate live at `M18` only if open weights & permissive license pass audit. |
| **`Xiaomi MiMo-V2.6-Flash`** | `27` | MIT | `$0.10/$0.30` | **EXCLUDED:** Too weak (`27` vs `41`) — mixing dilutes hard trajectories. |
| **`Meta Muse Ember 1.1` / `Google Gemini` / `GPT-5.x` / `Claude 4.x`** | `41` / `50–65` | **CLOSED / Anti-Distill ToS** | — | **HARD BAN:** Zero generated, rewritten, or filtered training data allowed (`Muse` also suffers `24.2%` `AA-Omniscience` hallucination rate). |

### 1.2 Teacher Quantization Rank Law (Provider Routing Lock)
Low-bit post-hoc PTQ (`INT4`/`FP4`) inflates teacher tail KLD `3×–10×`, compounding over `1,500–2,500`-token coding traces into subtle syntax bugs, hallucinated CLI flags, wasted retries, and messy "lucky-pass" code baked into the student.
1. **#1 GOLD STANDARD (Mandatory Default):** **Native Weight Precision** — **hybrid `FP8` dense + `FP4` routed experts** for **`DeepSeek-V4.1-Flash-1214`** (official MIT release precision; permit compliant native MIT providers), **`BF16`** for BF16-native teachers. Generation pinned to **`temp = 1.0, top_p = 1.0`**, **`reasoning_effort = "low"`** (`"high"` failover only) with sequential repo batching for prefix caching.
2. **#2 BEST VALUE:** **`FP8 (W8A8 E4M3)`** on BF16-native models (`<0.2–0.5pp` drift).
3. **#3 FALLBACK ONLY:** `INT8` or official QAT `MXFP4/NVFP4` (only when officially QAT-trained, e.g., `Kimi K3.1 Pro`).
4. **#4 HARD BAN:** Post-hoc PTQ `INT4` (`AWQ`/`GPTQ`/`Q4_K_M`/PTQ `FP4`) & `≤3-bit` (`Q3`/`W2`).
- **API Enforcement:** Lock provider routing to **native precision only** (`DeepSeek-1214` hybrid `FP8+FP4` permitted on compliant MIT providers; `["fp8", "bf16"]` elsewhere matching native weights)—explicitly block post-hoc PTQ `INT4`/`Q4_K_M` and `unknown` endpoints! (Still ban post-hoc PTQ `INT4`/`Q4_K_M` teachers.)

---

## 2. 3-Layer Dynamic Tool, Skill & MCP Kit (`ADR-015` — Built for `4 GB` VRAM)

Static 30-tool MCP prompts burn `6,000–10,000` KV tokens before Turn 1 and collapse `2B` tool selection. `<PROJECT_NAME>` enforces a strict 3-layer architecture:

### Layer 1 — Frozen 5-Tool Atomic Core (Always Loaded, `~250` Tokens Total)
| Tool Signature | Exact Responsibility & Safety Bounds |
| :--- | :--- |
| `bash(cmd: str, timeout_s: int = 10)` | Executes shell commands (`python`, `pytest`, `git`, `rg`, `ruff`, `shellcheck`, `--help`, and CLI-wrapped MCP bridges) inside a bounded sandbox; truncates `stdout`/`stderr` cleanly to `≤ 1,500` chars (head + tail). |
| `read_file(path: str, start_line: int, end_line: int)` | Reads explicit line ranges (`≤ 200` lines/call) so giant files never blow up `4 GB` KV cache. |
| `edit_file(path: str, old_str: str, new_str: str)` | Atomic search-and-replace diff (enforces minimal surgical patches; forbids lazy full-file rewrites). On mismatch, returns **closest-match ±5-line error feedback** (nearest anchor lines) instead of a bare failure. |
| `search_code(pattern: str, path: str = ".")` | Fast `rg` wrapper returning capped top-30 matching lines with file:line coordinates. |
| `load_skill(name: str)` | Dynamically injects a requested `≤ 300`-token `SKILL.md` playbook into the current task context. |

- **MCP Anti-Bloat Rule:** NEVER mount raw multi-tool MCP JSON schemas directly into the `2B` system prompt. Wrap any optional MCP integration as a lightweight CLI invoked on demand via `bash` (with a 1-line entry in the Skill Index).

### Layer 2 — Runtime Progressive Skill Disclosure (`~150`-Token Skill Index)
The system prompt carries ONLY a compact manifest (name + 8-word trigger) of crisp `≤ 300`-token `SKILL.md` cards:
- Core initial set: `python-debug`, `git-recovery`, `bash-posix`, `sql-perf`, `regex-safe`, `docker-cli`, `abstain-clarify`.
- Loaded strictly on demand via `load_skill(name)` when needed; ephemeral per session so unused skills consume **`0` KV tokens**.

### Layer 3 — Curated Skill Cards & Single A/B Eval (Simplified)
**NEVER mutate or install skills live mid-training or untrusted at runtime.** Ship **5–7 hand-crafted `SKILL.md` cards** (the Layer-2 core set) validated by **1 simple `with` vs `without` A/B eval** on a frozen `100`-task Coding/CLI dev suite (keep card only if `ΔPass@1 > 0` without token blow-up). The automated self-pruning loop is **deferred to v2.1+ backlog** (ADR-019) — no Layer-3 auto-delete in v2.1.

---

## 3. Perfected 5-Stage Deterministic + Human Data Verification Funnel (`M17` – `M18`)

Ordered strictly **cheapest & `100%` objective FIRST, human audit LAST** (no LLM judge in v2.1):

| Stage | Mechanism & Exact Spec | Cost | Exit Criteria |
| :---: | :--- | :---: | :--- |
| **Stage 0: Pre-Filter & Difficulty Gate** | Anchor corpora: **`SWE-smith` + `R2E-Gym` (`arXiv:2504.07164`) + `SWE-ReBench` + `KodCode` + `~300` custom Linux/Git CLI & Abstention tasks**. **10-gram + normalized-AST decontamination** (`[P14]`) vs. ALL Stage 2 eval sets (`HumanEval+`, `MBPP+`, `CruxEval`, `IFEval`, held-out CLI suite). Run the **`2B` student base** (`4` rollouts/prompt) on every candidate prompt. | `$0` | Zero eval leakage; **skip prompts student already solves `4/4`** (`p=1.0`, zero wasted API spend); keep `p ∈ [0.0, 0.75]` sweet spot + inject **`10–15%` unanswerable / missing-context prompts** for Abstention training (`AA-Omniscience`). |
| **Stage 1: Tool-Grounded Teacher Run** | **`DeepSeek-V4.1-Flash-1214`** (MIT, native hybrid `FP8+FP4`, off-peak `$0.15/$0.60`; `temp=1.0`, `top_p=1.0`, `reasoning_effort="low"`) inside a **zero-network `bwrap`/`nsjail` parallel worker pool** in the Modal GPU container (NO `docker run` inside Modal) equipped with the 5 Atomic Tools + `load_skill`. **`.git` history scrubbed past base commit** before the run. **`Pass@2–4` Verified Retry Amplification (`ADR-023`):** on hard failed tasks, sample `K=2–4` independent attempts and keep only verifier-passing traces. | `~$10–$12` | Real OS/compiler feedback kills hallucinated flags & syntax bugs live. Hard generation ceilings: **`≤ 5` tool turns**, **`≤ 2,500` total assistant tokens**. |
| **Stage 2: Isolated Hidden-Test Grading** | Extract ONLY the teacher’s final code/file diff (`git diff`) and apply it inside a **fresh, read-only `bwrap`/`nsjail` grading sandbox** containing **hidden holdout `pytest`/shell assertions** the teacher never saw. | `$0` | `exit_code == 0` on BOTH public and hidden edge-case tests within `3–5s` timeout; zero stray temp files or disabled linters. |
| **Stage 3: Hygiene, Pruning & Static Gates** | Deterministic pipeline: (a) **`≤ 4` final turns** (prune dead-end repeated failures); (b) **`≤ 2,048` final assistant tokens** & bounded thinking-to-code ratio + **`≤ 150`-tok trivial-CLI cap** (`ADR-023`); (c) `ruff` / `shellcheck` zero critical errors; (d) `[P28]` n-gram repetition kill; (e) strict tool-call JSON/diff schema parser; (f) AST anti-cheat check (no hardcoded test tables / `except: pass` / `sys.exit(0)` bypass); (g) **Scope-Overreach `git diff` file-boundary check** (`ADR-023`, Trap #9). | `$0` | `100%` parseable tool calls; zero loops/cheats/out-of-scope edits; enforce balanced target mix: **`~60%` clean 1–2 turn + `~30%` crisp 1-error-recovery (`error → stderr → fix`) + `~10%` clean abstention/clarification**. |
| **Stage 4: Student Preflight & 50-Sample Human Audit** | Tokenize entire surviving set with the **`2B` student's exact tokenizer** (assert `0%` truncation at `seq_len`, log length/turn histograms) + **human manually reads 50 random surviving traces**. | `$0` | Human sign-off confirming zero systemic template glitches, formatting drift, or reasoning quirks before spending RL compute. |

---

## 4. All 9 Crucial Hidden Traps & Mandatory Defenses

| # | Hidden Trap | Failure Mechanism | Mandatory Automated Defense |
| :---: | :--- | :--- | :--- |
| **1** | **Test Tampering / Sandbox Hacking** | Strong agentic teachers (`DeepSeek-1214`) sometimes edit `test_*.py`, monkey-patch `pytest`, or inspect `/tests` to cheat. | Hidden tests NEVER exist in the Stage 1 `bwrap`/`nsjail` sandbox; Stage 2 mounts ONLY the teacher’s `git diff` into a fresh **read-only grading sandbox**. |
| **2** | **Tool-Output Loss-Masking Bug *(FATAL!)*** | Computing CE/RL loss on environment `stdout`/`stderr`/file outputs teaches the `2B` student to **hallucinate fake terminal outputs instead of calling tools!** | **Mandatory unit test asserting `loss_mask == 0`** on every `system`, `user`, and `tool_response` token (loss computed STRICTLY on `assistant` tokens!). |
| **3** | **12-Turn Thrashing Contagion** | Training on messy 12-turn trial-and-error teaches the `2B` model to burn `8,000+` tokens flailing. | Hard cap `≤ 4` final turns + prune dead-end retries; enforce `60/30/10` clean/recovery/abstention ratio. |
| **4** | **Unreachable `552B` Mental Leaps (`[P27]`/`[P37]`)** | Huge teacher skips intermediate checks a `2B` model cannot bridge → brittle memorization. | Skill Cards mandate explicit verification steps + keep SFT brief (`K=75–150` `[P27]`), followed by **on-policy `Dr. GRPO + Fair Cast` RL** (`docs/07`) so the `2B` model learns *its own* reachable paths. |
| **5** | **MCP / Tool-Schema KV Bloat** | Dumping 30 static MCP schemas burns `6K–10K` tokens of KV cache on a `4 GB` GTX 1650 Ti. | Locked **5 Atomic Tools (`~250` tok) + 150-token Skill Index + on-demand `load_skill()` + MCP-via-CLI**. |
| **6** | **"Lucky-Pass" Reasoning Mismatch** | Reasoning argues wrong Approach A while code emits passing Patch B → corrupts reasoning weights. | Deterministic reasoning-to-code consistency checks (diff-vs-reasoning AST/token alignment) in Stage 3 hygiene + 50-sample human read (no LLM judge in v2.1). |
| **7** | **Network Flakiness & Template Drift (`[P32]` Fig. 6)** | Networked sandboxes flake or fetch answers; tiny prompt/tool-token mismatches between SFT, RL, and `llama.cpp` crash Pass@1. | **Zero-network** pinned `bwrap`/`nsjail` snapshots + **ONE frozen Jinja chat/tool template (`eval/chat_template.jinja`)** shared verbatim across Stage 1 gen, SFT, RL, `lm-eval`, and local `llama.cpp`! |
| **8** | **Git-History Mining & Weak-Test Reward Hacking** | Student/teacher mines `git log --all`/`git reflog` for gold patches or future commits, or games weak visible tests instead of solving the task. | **Scrub `.git` history past base commit + block `git log --all`/`git reflog`** in every sandbox; hidden tests stay read-only/invisible (Stage 2 grading); AST anti-cheat + `60/30/10` mix enforced (ADR-019). |
| **9** | **Scope Overreach & Essay Over-Explaining (`Kimi K3.2` Dec 2026)** | Agent explores/edits files outside task scope or writes essays for one-sentence CLI asks, blowing up `4 GB` KV & diff hygiene. | **Scope-Overreach `git diff` file-boundary filter** rejects out-of-scope edits + **`≤ 150`-token trivial-CLI cap** in Stage 3 hygiene (`ADR-023`). |

---

## 5. Target Dataset Sizing & Split Discipline

- **API Budget Allocation (`~$12–$14` from saved `$20–$30`):** At `$0.15/$0.60` off-peak (`DeepSeek-1214` native hybrid `FP8+FP4`; `temp=1.0`/`reasoning_effort="low"` + prefix caching), `$10–$12` generates `~18M–22M` output tokens (`~15,000–20,000` raw tool-grounded trajectories), yielding **`~8,000–12,000` ultra-clean surviving traces** after the 5-Stage funnel (paired with `~10,000` fresh, execution-verifiable prompt + hidden-test problems reserved strictly for on-policy Stage 2 RL in `M20`).
- **Strict Split Isolation:** Zero prompt or repo overlap across **(a)** `SFT Warmup` (`M18`), **(b)** `RL Rollout Pool` (`M20`), **(c)** `Dev Skill-Pruning Suite` (`100` tasks), and **(d)** `Final Held-Out Evaluation Suite` (`M21`).