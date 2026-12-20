# B05 FineWeb-Edu (dataset)
- **Source Type:** Official Dataset Card
- **Authors / Lab / Origin:** Lozhkov, Anton; Ben Allal, Loubna; von Werra, Leandro; Wolf, Thomas | Hugging Face (`HuggingFaceFW`) | Global (per manifest) | Initial v1.0.0 02-06-2024 (README L523); API `createdAt=2024-05-28T14:32:57Z`, `lastModified=2025-07-11T20:16:53Z`; citation block README L643–650, DOI `10.57967/hf/2497`
- **Primary URL / Local PDF:** https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu | `research/pdfs/B05_fineweb_edu_readme.md` (26,354 B, 651 lines, livet fetched `README.md` raw via `curl.exe -fsSL` 13 Dec 2026), `research/pdfs/B05_fineweb_edu_api.json` (192,861 B, dataset API via `curl.exe -fsSL` same run). Line citations below are to the fetched README unless API is named. Nothing beyond these two files for B05 claims; B04/P14 cross-refs in §7 are labelled as such.
- **Pillar(s):** Pillar 3 (primary — pretraining data & curriculum: educational web corpus), Pillar 5 (secondary only insofar as SmolLM3-style tiny-model mixes use it, §7)
- **Project Stage Relevance:** Stage 1 (primary): candidate from-scratch pretraining corpus, especially `sample-10BT`/`sample-100BT` (§5). Stage 2 (secondary addressee in §7): component of a 0.6B–4B web mix, not a distillation/RL dataset in itself.
- **Recency & Supersession Check:** Living dataset repo, not a frozen 2024 snapshot: Changelog v1.4.0 (11-07-2025) added six 2025 dumps `CC-MAIN-2025-05/08/13/18/21/26` (L520); v1.3.0 (31-01-2025) backfilled ~35B tokens in nine 2024 dumps (L521); v1.2.0 (03-01-2025) added nine 2024 dumps (L522). No supersession claim is made on the card; the companion paper is arXiv:2406.17557 (L499). Date strings are day-month-year as printed on card.
- **Verification Status:** Full README + full dataset-API JSON read in this run. **All card performance/token claims are Self-Reported (dataset authors)** — no independent replication was fetched, and the card contains no numeric benchmark table (§4). `gated=false, private=false, disabled=false` (API).

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** FineWeb-Edu is **Self-Reported (dataset authors)** as "1.3 trillion tokens of the finest educational data the 🌐 web has to offer" (README L497, L503), built by filtering the parent FineWeb corpus with a BERT-like educational-quality classifier distilled from Llama3-70B-Instruct annotations, keeping samples scoring **≥3 on a 0–5 scale** [DERIVED equivalence — card wording: "filtering out samples with scores lower than 3", L601; "score of 3 as a threshold for keeping", L592]. A looser sibling, FineWeb-Edu-score-2, keeps ≥2 and preserves 5.4T tokens (L605).
- **Why an ML Researcher Cares:** It is a ready, permissively licensed (ODC-By, §3.5), ungated real-text corpus with a published classifier recipe, per-document `score`/`token_count` fields, and student-sized sampled configs (10B/100B/350B GPT-2 tokens, L531–533) — i.e. a Stage-1 corpus can be downloaded/streamed without first re-implementing web extraction. The load-bearing caveat: the card evidences quality only with un-numbered ablation assertions (§4), no decontamination statement, and an English-only, code-poor skew (§6).
- **Supersedes / Competes With:** Competes directly with parent FineWeb (15T tokens classified, L592) and with DCLM (P14, §7) as an open web pretraining mix; internally superseded-in-volume by FineWeb-Edu-score-2 (5.4T, threshold 2, L503/L605). The deduped variant lives in SmolLM-Corpus (L511), not in this repo.

## 2. First-Principles Mechanism (Zero Buzzword Soup)
The card's stated logic, in order:
1. **Educational-level filtering beats generic web quality.** Prior art cited on-card: Phi-3's "heavily filtered publicly available web data (according to the 'educational level')" and Llama 3's use of earlier Llama generations to build text-quality classifiers (L580–582, quotes on card). The authors' bet: a synthetic-data-trained classifier can recover that recipe openly at web scale ("shows the power of classifiers trained on synthetic data", L505).
2. **Annotate with a strong teacher, distill into a cheap classifier.** Llama3-70B-Instruct scores 500k FineWeb samples 0–5 for educational quality (L585), using Yuan et al.'s additive scale prompt (L587). A fine-tuned BERT-like regression model on Snowflake-arctic-embed-m then labels the full 15T tokens in 6k H100 GPU-hours (L592) — the teacher is never run on the whole corpus.
3. **Prompt/target deliberately centred low.** To avoid "favoring highly technical pages like arXiv abstracts", annotation focused on "grade-school and middle-school level knowledge"; threshold 3 was set so "some high-level educational pages" are still retained (L587). Mechanism consequence, stated by authors: >3 thresholds gain knowledge/reasoning benchmarks but "significantly degrade" HellaSwag/PIQA (L599), so 3 is the chosen overall optimum.
4. **Jury-of-teachers was tried and rejected.** Averaging Llama3-70B-Instruct, Mixtral-8x22B-Instruct and Mixtral-8x7B-Instruct scores shifted the distribution right (Mixtral-8x7B "more generous, not fully adhering to the score scale") and training on jury-filtered data "performed worse"; authors hypothesize it retains more low-quality samples (L589). All **Self-Reported (dataset authors)**.
No equations are given on the card; there is no classifier loss/architecture detail beyond "Bert-like regression model … based on Snowflake-arctic-embed-m" (L592).

## 3. Exact Method, Math & Implementation Spec
Pipeline **exactly as stated on this card** (the underlying FineWeb extraction/dedup pipeline is *not* re-specified here — see §3.4):

### 3.1 Composition (what the 1.3T is)
- "**1.3T tokens** … of educational web pages filtered from 🍷 FineWeb dataset. This is the 1.3 trillion version." (L503); headline L497. **Self-Reported (dataset authors).**
- "includes all filtered CommonCrawl dumps since 2013" (L515); configs enumerate `CC-MAIN-YYYY-WW` dumps from 2013-20 through 2025-26 (YAML L50–489; 110 CC configs [API count]).
- Language: `language: en` only (L5–6). Task category: `text-generation` (L3–4).
- **No domain/topic/source breakdown, no code/math/Wikipedia percentages, and no tokenizer for the headline 1.3T count are stated on the card** [NOT STATED]. By contrast the sample configs are explicitly sized in "GPT2 tokens" (L531–533) — whether the 1.3T headline uses the same counting is **[UNRESOLVED, §8]**.
- Per-document fields (default config, L15–37): `text, id, dump, url, date, file_path, language, language_score (float64), token_count (int64), score (float64), int_score (int64)`. The retained `score`/`int_score` fields make re-thresholding (e.g. score-2-style cuts) possible without re-running the classifier [DERIVED from field list].
- Scale check: "filtering out samples with scores lower than 3 … removed 92% of the dataset, leaving us with 1.3T educational tokens" (L601). [DERIVED] 1.3T / 15T (FineWeb tokens classified, L592) = 8.7% retained ≈ 91.3% removed — consistent with the stated 92% within rounding/tokenizer differences.

### 3.2 Annotation → classifier → filter (exact card steps)
1. **Annotate:** "[Llama3-70B-Instruct] to score 500k FineWeb samples for their educational quality on a scale from 0 to 5" (L585). Prompt: Yuan et al. additive scale "worked best" among prompts tried; grade/middle-school focus; final prompt linked at `HuggingFaceFW/fineweb-edu-classifier/blob/main/utils/prompt.txt` (L587). Prompt text itself was not fetched in this run.
2. **Teacher ablation:** Llama3-70B-Instruct vs Mixtral-8x7B-Instruct vs Mixtral-8x22B-Instruct; jury averaging rejected as above (L589).
3. **Train classifier:** "We fine-tuned a Bert-like regression model using these annotations, based on [Snowflake-arctic-embed](…snowflake-arctic-embed-m). When converted to a binary classification using a score of 3 as a threshold … the model achieved an F1 score of 82%. The classification of FineWeb 15T tokens took 6k H100 GPU hours." (L592). F1 is **Self-Reported (dataset authors)**; no precision/recall split, training-set size beyond the 500k annotations, or regression metric is stated.
4. **Filter:** threshold 3 chosen ("best overall results", L599); keep = score ≥3 [DERIVED equivalence from L601 "scores lower than 3" removed]; classifier released at `HuggingFaceFW/fineweb-edu-classifier/` (L594) with training/inference code at `github.com/huggingface/cosmopedia/tree/main/classification` (L515).
5. **Threshold-2 sibling:** "a less strict threshold of 2 instead of 3. While being less performant than using threshold 3, it still outperformed FineWeb and it preserved 5.4T tokens" — released separately as FineWeb-Edu-score-2 (L605; also L503, linked repo). [DERIVED] 5.4T / 1.3T = 4.15× the tokens of the score-3 corpus.

### 3.3 Splits, sample configs, loading
- **Splits:** every config exposes a single `train` split (YAML L11–489, e.g. `split: train` L13; samples L40–49). No dev/test/validation split is stated on the card.
- **Configs (114 total [DERIVED: API `cardData.configs`]):** `default` (`data/*/*`, L11–14) + `sample-10BT` + `sample-100BT` + `sample-350BT` (L38–49) + 110 per-dump `CC-MAIN-*` configs (L50–489).
- **Samples (Self-Reported (dataset authors), L531–535):** `sample-350BT` ≈350B GPT-2 tokens, `sample-100BT` ≈100B, `sample-10BT` ≈10B, each "randomly sampled from the whole dataset"; nesting: "`sample-10BT` was sampled from `sample-100BT` which in turn was sampled from `sample-350BT`." Note the config names carry a `T` suffix (`sample-350BT`) despite denoting billions (L531–533, YAML L46–49) — preserve verbatim in code.
- **API file inventory (fetched JSON):** 3,038 siblings = 2,410 under `data/`, 472 under `sample/350BT/`, 140 under `sample/100BT/`, 14 under `sample/10BT/`, plus `README.md` + `.gitattributes`; `usedStorage=6,190,715,174,200` B [DERIVED = 6.19 TB decimal / 5.63 TiB] for the whole repo. Per-sample byte sizes are not in the API payload fetched.
- **Loading (card code, L539–577):** datatrove `ParquetReader("hf://datasets/HuggingFaceFW/fineweb-edu", glob_pattern="data/*/*.parquet", limit=…)` or per-config path `…/fineweb-edu/CC-MAIN-2024-10`, swapping in `sample/100BT` for the sample; or `datasets.load_dataset("HuggingFaceFW/fineweb-edu", name="…", split="train", streaming=True)` (L576). Streaming is therefore an explicitly supported access path.

### 3.4 Filtering/dedup pipeline — scope limit of this card
- The card does **not** re-state the parent FineWeb pipeline (extraction, boilerplate removal, language filtering, MinHash/exact dedup, URL blocklists…). It incorporates it by reference: "more details about the ablations and results in the FineWeb blog post" (L597); Considerations section "is copied from the parent dataset: FineWeb" (L610). Any step-level claim beyond §§3.1–3.2 must be sourced to the FineWeb paper/blog, not this card [explicit gap, §8].
- Dedup *within this release*: the card points to an external deduplicated version — "You can find a deduplicated version of FineWeb-edu in [SmolLM-Corpus](…HuggingFaceTB/smollm-corpus)" (L511). The deduplication algorithm itself is **[NOT STATED on this card]**.
- Decontamination (benchmark n-gram/10-gram removal etc.): **no statement anywhere in the fetched card** (grep: `contamin` = 0 hits). Do not describe this corpus as decontaminated on this evidence.

### 3.5 Access, gating, license (verified)
- **Access/gating:** API `private=false, gated=false, disabled=false`; public parquet files, streaming supported (L576). No access request, token, or click-through is required per API. API popularity fields at fetch (13 Dec 2026): `downloads=644326`, `likes=1425` (period basis for `downloads` not stated in payload — do not quote as all-time).
- **License:** YAML `license: odc-by` (L2); body: "released under the **Open Data Commons Attribution License (ODC-By) v1.0** … also subject to CommonCrawl's Terms of Use" (L632). API `cardData.license=odc-by`, tags include `license:odc-by`. Attribution obligation + CommonCrawl ToU both apply — "ODC-By verified" ≠ unencumbered public domain.
- **Size-category inconsistency (minor):** YAML `size_categories: n>1T` (L8–9) and API `cardData.size_categories=[n>1T]`, but the API tag list auto-carries `size_categories:1B<n<10B` — treat the tag as erroneous/auto-generated; the cardData/YAML value governs.

## 4. Verified Empirical Evidence & Ablations
Everything in this section is **Self-Reported (dataset authors)** and, crucially, the card prints **no numeric results table** — the single comparison plot is an image (L603) whose values are not readable from the fetched text. Benchmark numbers sometimes quoted for FineWeb-Edu live in the linked blog post/paper (L597, L499), which were out of scope for this reader.

| Claim (exact card wording, abridged) | Setup stated on card | Location |
|---|---|---|
| "FineWeb-Edu outperforms FineWeb on popular benchmarks" | unspecified model/budget | L505 |
| Threshold 3 "gave the best overall results"; >3 "improves performance on knowledge and reasoning intensive benchmarks, it significantly degrades performance on HellaSwag and PIQA" | threshold sweep (values not printed) | L599 |
| "this refined dataset surpasses 🍷 FineWeb and all other open web datasets, with remarkable improvements on educational benchmarks such as MMLU, ARC, and OpenBookQA" | ablation (model size/tokens for this sentence not stated; separate 350B-token ablation model linked L607) | L601, plot L603 |
| Score-2 (threshold 2, 5.4T): "While being less performant than using threshold 3, it still outperformed FineWeb" | threshold 2 vs 3 | L605 |
| Jury-annotation classifier "performed worse than using a classifier based on Llama3 annotations" (hypothesized cause: retains more low-quality samples) | 3-teacher jury vs Llama3-only | L589 |
| Classifier quality: binary F1 = 82% at score-3 threshold; 15T tokens classified in 6k H100 GPU-hours | Snowflake-arctic-embed-m regression → binary | L592 |
| "We find that the deduplication of this dataset doesn't have any impact on model performance in our ablation setup (1.8B trained on 350B tokens)." | 1.8B model, 350B tokens, deduped (SmolLM-Corpus) vs non-deduped | L511 |

**Drivers vs marginalia (as far as the card evidences):** The qualitative dose–response is coherent — stricter educational filtering (3) > looser (2) > unfiltered FineWeb on the authors' ablations, with an explicit over-filtering penalty appearing first on HellaSwag/PIQA rather than knowledge benchmarks (L599, L605). The dedup null-result is scoped exactly to "1.8B trained on 350B tokens" (L511) — it is **not** a general "dedup never matters" claim, and no metric delta is printed to judge effect size. The reusable ablation artefact named on-card is `HuggingFaceFW/ablation-model-fineweb-edu` (trained on 350B tokens, L607), with all ablation models in the linked collection (L607). No ≤150M-model evidence of any kind is presented on this card.

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** On-card ablation scales are 1.8B/350B-token (dedup, L511) and an unnamed 350B-token ablation model (L607). **No 100M–150M (Stage-1) result is stated on the card** [NOT STATED]. The 3B/100B-token FineWeb-Edu ablation evidence exists downstream in SmolLM3 (B04, §7), still ≥20× Stage-1 parameter count.
- **Corpus readiness vs Stage-1 budgets [DERIVED arithmetic; Chinchilla ≈20 tok/param]:**

  | Corpus slice | Tokens | @100M params | @150M params | ×Chinchilla (100M / 150M) |
  |---|---|---|---|---|
  | Chinchilla-optimal reference | 2B / 3B | 20 tok/param | 20 tok/param | 1× / 1× |
  | `sample-10BT` | 10B GPT-2 tok | 100 tok/param | 66.7 tok/param | 5.0× / 3.3× |
  | `sample-100BT` | 100B GPT-2 tok | 1,000 tok/param | 666.7 tok/param | 50× / 33× |
  | `sample-350BT` | 350B GPT-2 tok | 3,500 tok/param | 2,333 tok/param | 175× / 117× |
  | Full score-3 corpus | 1.3T tok | 13,000 tok/param | 8,667 tok/param | 650× / 433× |
  | Score-2 sibling (separate repo) | 5.4T tok | 54,000 tok/param | 36,000 tok/param | 2,700× / 1,800× |

  Read: even the smallest sample (`sample-10BT`) already overtrains a 100–150M model 3–5× past Chinchilla-optimal; `sample-100BT` lands in the 33–50× overtrain regime typical of small-model practice, and the full 1.3T is 433–650× Chinchilla — a multi-epoch/data-constrained question only if a student tried to consume it whole (they should not; P16/R27 territory, §7). Supply is therefore **not** the Stage-1 constraint; compute (`$0–50` budget) and data *selection* are. Note the headline/sample tokenizers may differ (§3.1), so tok/param figures mixing headline and sample counts carry that caveat.
- **Expected behavior at 100M–150M (Stage 1) and 0.6B–4B (Stage 2):** [DERIVED expectation, not card evidence] educational filtering should transfer qualitatively — the mechanism (teacher-labelled quality) is scale-free — but the card's threshold optimum (3 vs >3, L599) was tuned at ablation scale ≥1.8B and may shift at 100M, where capacity to exploit dense educational text vs broad web text differs. Treat threshold as a Stage-1 ablation knob (fields `score`/`int_score` permit re-cutting, §3.1), not a constant.
- **KV-Cache, Host RAM & Peak VRAM Impact:** A dataset has no KV-cache or parameters; the binding resource is **storage/host RAM**: whole repo 6.19 TB [DERIVED from API `usedStorage`, §3.3] cannot be localised on a student laptop — stream (`streaming=True`, L576) or pull only `sample-10BT` (14 parquet files per API inventory). No per-sample byte totals are stated on the card/API payload fetched.
- **Verbosity & Wall-Clock Reality:** The corpus does not determine output tokens/task or tok/s; no verbosity or throughput claim is made on the card [NOT STATED]. Indirectly, educational web text contains no long-reasoning traces, so nothing here addresses Stage-2 verbosity failure modes.

**4-axis summary:** (1) Capability — authors claim benchmark gains, unnumbered on-card (§4). (2) Params — N/A (data artifact). (3) VRAM/KV — N/A for the model; host/storage cost is the real axis and is mitigated by streaming/samples. (4) Verbosity/wall-clock — N/A; training wall-clock is governed by tokens consumed (§5 table), all slices ≫ Chinchilla for Stage 1.

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
Card-stated (all **Self-Reported (dataset authors)** unless noted):
- **Residual toxicity/bias:** NSFW/toxic minimized by URL-level filtering, yet "there are still a significant number of documents present in the final dataset that could be considered toxic or contain harmful content", and web biases "may be reproduced" (L620). Deliberately avoided gold-source (Wikipedia-similarity) and toxicity ML filters because they "disproportionately remove content in specific dialects" / "overclassify as toxic text related to specific social identities" (L622) — i.e. the corpus trades filter aggressiveness for dialect/identity fairness; residual harmful content is the accepted cost.
- **Code-poor:** "it is likely that code content is not prevalent in our dataset"; card recommends FineWeb + a code dataset (e.g. The Stack v2) for code tasks (L626). A Stage-1 model intended to be code-capable cannot rely on this corpus alone.
- **Formatting not tailored per-site:** Wikipedia-type content has worse formatting than curated sources; complement with specialised sources e.g. Wikipedia itself (L626).
- **Over-filtering cliff:** threshold >3 improves knowledge/reasoning but "significantly degrades performance on HellaSwag and PIQA" (L599) — educational-benchmark gains at stricter thresholds can mask general-commonsense losses (benchmaxxing risk if MMLU/ARC/OpenBookQA alone are tracked, L601).
- **Classifier error floor:** F1 82% at the operating threshold (L592) implies substantial borderline misclassification (F1 ≠ accuracy; no confusion matrix stated). Grade/middle-school-centred annotation (L587) systematically tilts selection away from advanced technical text except where score ≥3 overrides — a domain skew the threshold only partially corrects.
Reader-derived gaps (explicitly **not** card statements):
- **Contamination unknown:** no decontamination statement exists on the card (§3.4); MMLU/ARC/OpenBookQA-style overlap risk must be assumed unmitigated until checked against the parent FineWeb pipeline/paper.
- **English-only:** `language: en` (L5–6) — multilingual capability gets nothing from this corpus (contrast SmolLM3's multilingual component, §7).
- **Tokenizer mismatch:** headline 1.3T tokenizer unstated vs samples in GPT-2 tokens (L531–533); tok/param planning must re-count with the project's own tokenizer via `token_count` field semantics (also unstated which tokenizer produced it).
- **Changelog drift:** v1.3.0 backfilled ~35B tokens (L521), so token totals quoted in older secondary sources (paper-era) understate the current repo; cite the fetched card version, not memorised 1.3T-era numbers, for per-dump availability.

## 7. Interactions & Conflicts With Other Pillars
- **SmolLM3 (B04) — downstream consumer, not on-card:** B05's card predates and contains no SmolLM3 mention. In the fetched B04 blog text (`research/pdfs/B04_smollm3_blog_extracted.txt`): SmolLM3 trains "on 11.2T tokens" in three stages mixing web/math/code (L102); web slice is 85% incl. "FineWeb-Edu, DCLM, FineWeb2 and FineWeb2-HQ" (L105); and its architecture ablations used "a 3B model trained with 100B tokens from FineWeb-Edu" (L94, cf. L98). Interaction read: at 3B scale FineWeb-Edu is a *component* of a multi-source mix (with DCLM and code/math), not a sole corpus — directly relevant to Stage-2 blueprinting, but two orders above Stage-1 scale.
- **DCLM (P14) — competing filtering recipe:** per manifest (`research/manifest.json` B05/P14 notes), DCLM uses model-based filtering over a 240T pool with dedup/decontamination evidence — a distinct recipe from B05's teacher-annotation distillation. B05's card offers only an unnumbered image comparison "compares FineWeb-Edu to other web datasets" (L601–603); no DCLM-vs-Edu numbers are readable on-card. B04's mix uses both (§above), suggesting complementarity in practice. P14 dossier pending — treat recipe contrast as manifest-level, not yet deep-read.
- **SmolLM-Corpus (R25, REF_ONLY per manifest):** hosts the deduplicated FineWeb-Edu the card points to (L511); manifest notes its FineWeb-Edu-dedup slice at 220B tokens. The §4 dedup-null claim (1.8B/350B) is the bridge evidence between B05 and that corpus.
- **Parent FineWeb / FineWeb paper (R24, REF_ONLY):** B05 inherits FineWeb's extraction/filtering wholesale (§3.4); the paper (arXiv:2406.17557, L499) and FineWeb blogpost (L597) are the carriers for base-pipeline and numeric ablation detail this card omits.
- **FineWeb-Edu-score-2 (sibling repo):** threshold-2, 5.4T (L503, L605) — the volume-vs-cleanliness dial. For Stage 1 the score-3 samples dominate on relevance; score-2 only matters if a data-constrained/repetition ablation (P16) needs the larger pool.
- **Classifier + code artefacts:** `fineweb-edu-classifier` (L594) and cosmopedia classification code (L515) enable re-scoring *other* web corpora with the same educational rubric — a Pillar-3 method reusable beyond this dataset release.
- **Complements mandated by the card itself:** code data (The Stack v2) and curated Wikipedia-grade sources (§6, L626) — i.e. B05 expects mixing, conflicting with any "train on Edu alone and done" reading.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict:** Adopt as Default Fundamental (Stage-1 corpus candidate) — pending the §5 tokenizer recount; Prime Stage-1 ablation axis = **threshold (score 2 vs 3, or >3) × dedup (raw vs SmolLM-Corpus slice)**, because those are exactly the two knobs the card evidences with directional (unnumbered) results (L599, L605, L511).
- **Concrete build notes:**
  - Stream, don't download: `load_dataset(..., name="sample-10BT", split="train", streaming=True)` pattern (L576) for smoke runs; pull `sample-10BT` parquet (14 files) locally only if disk allows; never mirror the 6.19 TB repo.
  - Budget tokens from §5 table [DERIVED]: `sample-10BT` ≈3–5× Chinchilla for 100–150M is the sane Stage-1 default slice; `sample-100BT` only for overtrain-regime runs. Re-count tokens with the project tokenizer before fixing tok/param (headline tokenizer unstated, §3.1).
  - Exploit per-doc `score`/`token_count`/`language_score` (L28–37) to log slice statistics and to implement threshold ablations in the dataloader rather than as separate downloads. Remember nesting: 10BT ⊂ 100BT ⊂ 350BT (L535) — nested samples are not independent ablation arms.
  - Mix, per card's own guidance (L626): add a code slice and curated reference text if those capabilities are in scope; do not train code on Edu alone.
  - Licence hygiene: attribute under ODC-By v1.0 and respect CommonCrawl ToU (L632) in the public repo's data card/README.
  - Papers/code to reuse: classifier repo + cosmopedia classification code (L515, L594) if re-filtering custom web text; ablation checkpoint `ablation-model-fineweb-edu` (350B-token training, L607) as a *comparison artefact only* (too large to be a Stage-1 baseline).
- **Unresolved (explicit, not fabricated):**
  1. Headline 1.3T/5.4T tokeniser and counting method [NOT STATED on card; samples are GPT-2 tokens, L531–533].
  2. Numeric benchmark/ablation tables — absent from card text; only image plot L603 + linked blogpost/paper (L597, L499). Dedup-null effect size likewise unprinted (L511).
  3. Parent FineWeb extraction/dedup/decontamination steps — incorporated by reference only (L597, L610); decontamination of B05 itself unstated (0 hits).
  4. Classifier precision/recall split, regression quality, exact prompt text (linked, not fetched, L587), and `token_count` tokeniser semantics.
  5. Per-config/per-sample byte sizes and doc counts (API payload has file names only); domain/topic composition of the 1.3T.
  6. API tag `size_categories:1B<n<10B` contradicting `n>1T` cardData (§3.5) — assumed auto-generated artefact.
  7. Any ≤150M-scale evidence — none on card; nearest are 1.8B/350B (L511) and B04's 3B/100B (B04 L94).
