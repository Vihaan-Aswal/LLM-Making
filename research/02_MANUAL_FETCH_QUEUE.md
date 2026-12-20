# 02 — Manual Fetch Queue (FINAL, post-Phase-2 shrink)

**Resolved by curl during Phase 2 (removed):** Qwen3.8-Next tech-report PDF (P22 PASS), DeepSeek-V4.1 HTML/PDF (P08), Olmicro report PDF 65pp (B08), Fantastic ICLR PDF Apps A–M (P21), LFM3 report+LICENSE `lfm1.0` verbatim (P24), MELT v3 HTML (P10), Nanbeige4.3 report.pdf+config.json (P03), Gemma4 E2B config/KV derivation (P23, band unresolved in paper itself), ScaleRL FP32-head evidence (P29, verified in PDF), K2-Horizon license+exact totals (B10), MiniCPM5-2B license-API capture (B12), DeepSeek-V4 OPD sections (P08 §5). All 54 KEEP dossiers PASS — **zero KEEP entries remain manual_needed.**

Drop files into `research/manual_sources/` with the suggested filename. Phase 4 runs Deep-Reader → Diamond-Auditor on each.

## Truly blocked / not-yet-verifiable

| # | Title | URL | Pillar | Why it matters | Suggested filename |
|---|---|---|---|---|---|
| 1 | Sparse Steps to Reasoning (SSR) — OpenReview `rldKzwT7rn` | https://openreview.net/forum?id=rldKzwT7rn | 6 | UNVERIFIABLE in scout run: OpenReview browser wall, author PDF 403, no arXiv ID. REJECT_X42 until fetched — verify date/authors/scale/length before any citation. | `ssr_openreview_rldKzwT7rn.pdf` |
| 2 | GLM-5.4 z.ai blog capture + weights watch | https://z.ai/blog/glm-5.4 | 1 | Fetch returned empty shell in scouting; weights unpublished ("after safety hardening", undated). Loop-Transformer pattern REF only until weights/paper appear. | `pillar1_glm-5.4_zai_blog.html` |
| 3 | SiameseNorm (Peri-LN successor lead) | https://arxiv.org/abs/2602.08064 | 1 | Seen only in Peri-LN search results (REF_R03); verify existence/recency before citing as successor. | `pillar1_siamese-norm_2026-02.pdf` |
| 4 | When and Why Grouping Attention Heads Accelerates Muon Optimization | https://arxiv.org/abs/2605.08933 | 4 | Search-only evidence qualifying DeepSeek head-wise Muon (P08 §2.5). Fetch before adopting QK-split as default. | `pillar4_group-muon_2026-05.pdf` |
| 5 | Improving SOAP using Iterative Whitening and Muon (SOAP-Muon) | https://nikhilvyas.github.io/SOAP_Muon.pdf | 4 | Core of modded Track3 #46 stack (B06); PDF fetch unsupported in scout tools. | `pillar4_soap-muon_vyas2025.pdf` |
| 6 | Dolma 3 / Dolci standalone dataset cards; Cosmopedia v2 standalone card | https://huggingface.co/datasets/allenai/dolma3 (verify exact path) | 3 | Verified only via Olmo3/Olmicro/SmolLM-Corpus extractions; do not cite token counts beyond fetched primaries. | `dolma3_dolci_cards.pdf` |
| 7 | FrogNano-4B license resolution (Apache card vs MIT tag) + exact totals | https://huggingface.co/microsoft/FrogNano-4B-2609 (LICENSE file) | 5 | Discrepancy flagged in scouting; REF_R48 blocked on legal exactness. | `fronano_license.txt` |
| 8 | MinGram (arXiv:2606.27019) + Vocabulary Frequency Imbalance (arXiv:2508.15390) | https://arxiv.org/abs/2606.27019 | 3 | Search-snippet leads only in P3 scout run; abs pages not fetched. | `vocab_leads_2026.pdf` |
| 9 | Qwen4 pretraining tokens/mix | https://huggingface.co/Qwen/Qwen4-35B-A3B | 3/5 | Card+P22 PDF give architecture only (B02/P22 NOT STATED). May be permanently undisclosed — record as such. | `qwen4_pretrain_extras.txt` |

## Bench gaps (measure, don't download) — Phase 4 / Stage build gates

| # | Gap | Why | Action |
|---|---|---|---|
| 10 | DSpark/DFlash/EAGLE-3 + vLLM on GTX 1650 Ti (SM75) tok/s | P36: verification dominates; no Turing evidence exists in any KEEP | Batch-1 bench vs llama.cpp/EXL3 before any speculative claim (B16 protocol) |
| 11 | EXL3 sm_75 fallback behavior + tok/s; llama.cpp SM75 support | B14 fallback NOT STATED in README; B15 silent on SM75 | Smoke-test both on target hardware; record measured VRAM/tok-s in Stage-2 repo |
| 12 | DFlash2 training objective | Explicitly unpublished per Speculators docs (REJECT) | Watch upstream; inference-only until published |
| 13 | TurboQuant / BitNet-family on SM75 | Only H100/CPU-Xe2 evidence in corpus | Measure dequant overhead if adopted |
| 14 | Kimi K3.1-Pro HF weights confirmation; NVIDIA Sigma-3B / Nemotron 3.5 release check | Sweep-unconfirmed at Dec 13 gate | Recheck HF orgs in Jan 2027 sweep |
| 15 | HELM primary verification | Not fetched in P7 scouting | Fetch before citing in eval suite |
| 16 | lm-eval pinned SHA + `gsm8k-cot`/`minerva_math500` final task/metric names | B16 PASS dossier mandates pin before scored claims | Pin at Stage-1 kickoff; archive resolved task YAMLs |
