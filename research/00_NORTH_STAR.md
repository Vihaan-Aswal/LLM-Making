# 00 — North Star: Tiny-LLM Project (Dec 13, 2026 Edition)

## Two sequential stages
- **Stage 1 — From-scratch foundation + controlled ablation:** Pretrain a 100M–150M dense / hybrid / looped-dense LLM from absolute scratch in clean PyTorch on ~$0–$50 cloud GPUs. Prove via controlled side-by-side ablations that a synthesized "Best-of-All-Labs" recipe beats a standard GPT-2/Llama baseline on **quality-per-FLOP, quality-per-dollar, and real VRAM/KV-cache efficiency**.
- **Stage 2 — World-class tiny specialist + edge efficiency:** Start from a top permissive tiny base (0.6B–4B), apply on-policy distillation (OPD/OPSD), modern verifiable-reward RL (CISPO/GSPO/Dr. GRPO/RLVR), and edge inference optimizations. Must run on a consumer **4GB VRAM GPU (GTX 1650 Ti) + 8–16GB host RAM** — without KV-cache blowup or 100k-token verbosity.

## True 4-Axis Efficiency (Anti-Benchmaxxing Rule)
A tiny model is NOT genuinely efficient if it (a) blows up KV-cache VRAM at long context, (b) hides compute inside 100k+ verbose output tokens, or (c) overfits private benchmarks. Always evaluate:
1. **Capability**
2. **Total vs. active vs. host-offloaded parameters**
3. **Real peak VRAM & KV-cache bytes/token**
4. **Output tokens/task & wall-clock tok/s**

## Core philosophy
1. **Fundamentals first** — stability, scaling laws, wall-clock speed before flashy complexity.
2. **Global synthesis** — US + China + Independent; never favor one region blindly.
3. **Zero outdated recommendations (Dec 2026 recency gate)** — always find the latest lineage; pre-2025 papers kept only if verified un-superseded bedrock, cross-checked against 2025–2026 successors.
4. **Clarity over artificial brevity** — cut fluff, never substance: exact equations, hyperparameters, ablation numbers, failure modes.

## The 7 Pillars
1. **Core architecture, fundamentals, residual mixing & looped depth** — RMSNorm/QK-Norm/Pre-Norm, SwiGLU vs ReLU², muP, mHC, gated residuals, host-RAM offloaded lookup (Engram/N-gram/PLE), looped transformers.
2. **Attention, positional encoding & extreme KV-cache compression** — CSA2/MLA/DSA, GDN hybrids, YoCo, MELT/recursive KV sharing, RoPE/NoPE, FlashAttention/FlexAttention.
3. **Tokenization, pretraining data & curriculum** — vocab sizing, FineWeb-Edu/DCLM/SmolLM/Dolma, WSD schedule, overtraining laws.
4. **Optimizers, training algorithms & speedruns** — Muon/NorMuon/Polar Express/Dion, cautious weight decay, MTP, modded-nanogpt/nanochat.
5. **Dec 2026 frontier tiny & efficiency technical reports** — DeepSeek-V4.x, Qwen4/Qwen3.8-Next, Nanbeige4.x, MiniCPM5, Olmicro, Gemma 4, Aion-1.0, LFM3, K2-Horizon, SmolLM3, Granite 4.x, Nemotron 3/Dory.
6. **On-policy distillation, post-training & modern reasoning RL** — OPD/OPSD/SDPO, CISPO/GSPO/DAPO/Dr. GRPO/ScaleRL/SSR, length-controlled RL.
7. **Inference efficiency, quantization, speculative decoding & open evaluation** — FP4 KV cache, gate-weighted quantization, DSpark/DFlash2/EAGLE-3, open proxies for AA Intelligence Index v5.0.2.

## Workspace discipline
`research/manifest.json` is the single source of truth. One dossier per KEEP study. `99_RESEARCH_MAP.md` is generated only after all dossiers pass audit. Blocked sources go to `02_MANUAL_FETCH_QUEUE.md` / `manual_sources/` — never summarized from memory or abstract alone.
