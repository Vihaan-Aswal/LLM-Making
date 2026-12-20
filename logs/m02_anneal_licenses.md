# M02 Annealing Slices — Verbatim License & Provenance Audit

> **Status:** `LOCKED (ADR-012a)` — Signed off 2026-12-20 (see `docs/02_CHANGE_CONTROL_AND_ADRS.md`).
> **Audit Date:** 2026-12-20
> **Method:** Hugging Face Hub REST API metadata + pinned-revision `README.md` inspection ONLY (zero bulk Parquet downloads locally).
> **Hard Bans Verified Excluded:** `nvidia/Nemotron-ClimbMix` (`CC BY-NC 4.0`, `[U04]`), `HuggingFaceTB/stack-edu` (S3 `blob_id` pointers), and `HuggingFaceTB/smollm-corpus` config `python-edu` (S3 `blob_id` pointers).

---

## Summary Table

| Pool | Repo ID | Config / Subset | Pinned Revision SHA | Format / Shards | Text Col | Direct Text? | Gated? | License (Card Tag) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `fineweb_train` / `fineweb_val` | `HuggingFaceFW/fineweb-edu` | `sample-10BT` | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` | Parquet (`13` train + `1` val under `sample/10BT/`) | `text` | YES | No | `odc-by` (`ODC-By v1.0`) |
| `anneal_math` | `HuggingFaceTB/finemath` | `finemath-4plus` | `e92b25a616738fe95dc186b64dfb19f9c8525594` | Parquet (`64` under `finemath-4plus/`) | `text` | YES | No | `odc-by` (`ODC-By v1.0`) |
| `anneal_synth` | `HuggingFaceTB/smollm-corpus` *(alias: `HuggingFaceTB/cosmopedia-v2`)* | `cosmopedia-v2` | `3ba9d605774198c5868892d7a8deda78031a781f` | Parquet (`104` under `cosmopedia-v2/`) | `text` | YES | No | `odc-by` (`ODC-By v1.0`) |
| `anneal_code` *(proposed default)* | `OpenCoder-LLM/opc-fineweb-code-corpus` | `default` | `9e8e48e666c226294d6f9e6c2e13f2c84c1c06f3` | Parquet (`510` under `data/`, `100,920,235` rows) | `text` | YES | No | `mit` |
| `anneal_code` *(alternate, NOT default)* | `common-pile/stackv2_edu_filtered` | `default` | `c354dbe88469a1153e97c6a63ac50591849654de` | `.json.gz` (`stack-edu-*.json.gz`, `69,588,607` docs) | *needs inspect* | YES | No | **None on card** (per-doc Blue Oak list in `metadata.license`) |

---

## Verbatim License Clauses & Flags

### 1. `HuggingFaceFW/fineweb-edu` (`sample-10BT`)
- **Card YAML:** `license: odc-by` (`tags: ['license:odc-by']`)
- **Verbatim README excerpt (`### Licensing Information`):**
  > The dataset is released under the **Open Data Commons Attribution License (ODC-By) v1.0** [license](https://opendatacommons.org/licenses/by/1-0/). The use of this dataset is also subject to [CommonCrawl's Terms of Use](https://commoncrawl.org/terms-of-use).
- **Flags:** None; commercial & Apache-2.0 downstream use permitted with attribution. CommonCrawl ToU caveat to be disclosed in Model Card (`docs/01` §5).

### 2. `HuggingFaceTB/finemath` (`finemath-4plus`)
- **Card YAML:** `license: odc-by` (`tags: ['license:odc-by']`)
- **Verbatim README excerpt (`## Licensing Information`):**
  > The dataset is released under the **Open Data Commons Attribution License (ODC-By) v1.0** [license](https://opendatacommons.org/licenses/by/1-0/). The use of this dataset is also subject to [CommonCrawl's Terms of Use](https://commoncrawl.org/terms-of-use).
- **Flags:** None; `finemath-4plus/train-00000-of-00064.parquet` (~286 MB) verified direct Parquet with `text` column.

### 3. `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`)
- **Card YAML:** `license: odc-by` (`tags: ['license:odc-by']`)
- **Note:** `HuggingFaceTB/cosmopedia-v2` resolves to the exact same repository SHA (`3ba9d605774198c5868892d7a8deda78031a781f`).
- **Critical Config Warning:** The `python-edu` config in this SAME repo uses `blob_id` AWS S3 pointers (`Please refer to the-stack-v2 for the data license`). **ONLY `cosmopedia-v2/*.parquet` is permitted**; `python-edu` is strictly excluded.
- **Flags:** Card YAML declares `odc-by`, and no separate README licensing body text appears beyond frontmatter + `python-edu`'s pointer warning. Confirm human comfort with frontmatter-level `odc-by` on `cosmopedia-v2` at `ADR-012` sign-off.

### 4. `OpenCoder-LLM/opc-fineweb-code-corpus` (`default`) — Proposed Default for `anneal_code`
- **Card YAML:** `license: mit` (`tags: ['license:mit']`)
- **Dataset Description (README excerpt):**
  > This code-related data from Fineweb was specifically used in OpenCoder pre-training. We employ fastText in three iterative rounds to recall a final dataset of 55B code and math-related data.
- **Flags for Human Review (`ADR-012`):**
  1. Direct text column (`text`) in Parquet (`data/train-00000-of-00510.parquet`, ~291 MB each), `gated=False`, SPDX `mit` on card.
  2. Derived from FineWeb (CommonCrawl), so upstream CommonCrawl ToU applies as with `FineWeb-Edu` / `FineMath`.
  3. **Domain caveat:** These are *code-related web pages* recalled via fastText rather than raw GitHub source-code repositories — clean for pretraining annealing, though less pure-code than `stackv2_edu_filtered`.

### 5. `common-pile/stackv2_edu_filtered` — Alternate (NOT Proposed Default)
- **Card YAML:** No `license:` field (`cardData.license: None`, `tags: []`).
- **Format:** `.json.gz` files (`stack-edu-0000.json.gz`, ...), NOT Parquet.
- **Verbatim README excerpt (`## Description` & `## License Issues`):**
  > We filter the Stack V2 to only include code from openly licensed repositories, based on the license detection performed by the creators of Stack V2. When multiple licenses are detected in a single repository, we ensure that all of the licenses are on the Blue Oak Council certified license list. Per-document license information is available in the `license` entry of the `metadata` field of each example.
  >
  > While we aim to produce datasets with completely accurate licensing information, license laundering and inaccurate metadata can cause us to erroneously assign the incorrect license to some documents...
- **Flags for Human Review (`ADR-012`):** Lacks a repo-level SPDX tag, uses `.json.gz` instead of Parquet, and explicitly notes upstream license-laundering risk. Kept documented as an alternate if raw source code is preferred over `opc-fineweb-code-corpus`.
