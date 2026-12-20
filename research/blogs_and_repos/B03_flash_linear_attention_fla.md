# B03 flash-linear-attention (FLA)
- **Source Type:** Official Repo
- **Authors / Lab / Origin:** fla-org | Global (per manifest) | Repo created 2023-12-20 (`api:created_at`); README Citation L571–577: Yang, Songlin; Zhang, Yu; Li, Zhiyuan, Jan 2024, "FLA: A Triton-Based Library for Hardware-Efficient Implementations of Linear Attention Mechanism"; Acknowledgements L642 thanks Bitdeer and Moonshot AI for infrastructure support
- **Primary URL / Local PDF:** https://github.com/fla-org/flash-linear-attention | `research/pdfs/B03_fla_readme.md` (44,165 B, README L1–642), `research/pdfs/B03_fla_api.json` (6,880 B), plus README-linked supplements fetched the same run: `research/pdfs/B03_fla_INSTALL.md` (5,040 B, 117 lines; linked README L151), `research/pdfs/B03_fla_examples_training.md` (5,711 B, 152 lines; linked README L481), `research/pdfs/B03_fla_evals_README.md` (8,221 B, 161 lines; linked README L487) — all via `curl.exe -fsSL` on 13 Dec 2026. README-vs-supplement provenance is labelled on every claim below; nothing was read beyond these five files
- **Pillar(s):** Pillar 2 (primary — hybrid / linear attention kernels and layer-config), Pillar 7 (secondary — fused training/inference modules and generation benchmarking), Pillar 1 (secondary — HC/mHC/iHC and AttnRes entries, §7)
- **Project Stage Relevance:** Stage 1 (primary): fastest candidate implementation vehicle for a GDN-hybrid ablation *if* the target-GPU smoke test passes (§5/§8 — SM75 support is [NOT STATED], see §3.5). Stage 2: kernel/fused-module donor only; this repo evidences no tiny-model quality result in the fetched files
- **Recency & Supersession Check:** Living repo, not a frozen paper: API `pushed_at=2026-12-13T08:34:39Z`, `updated_at=2026-12-12T16:32:58Z`, `archived=false`, `default_branch=main` (api fields); README News runs [2023-12] Launch (L84) through [2026-11] entries (L32–34). No supersession claim is made in-repo; FLA is the implementation vehicle for the GDN/KDA/etc. papers it cites, not a competitor architecture
- **Verification Status:** Full README + full INSTALL.md + full `examples/training.md` + full `evals/README.md` + GitHub API JSON read in this run. All speed numbers are **Self-Reported (repo-reported, single GB200, §4)**; no independent replication was fetched. README contains **no equations and no model-quality tables** — see §2/§4

## 1. Executive Verdict (Why This Made the Cut)
- **Core Breakthrough in 2–3 Plain Sentences:** FLA is a Triton library of "hardware-efficient building blocks, training-ready layers, and components for modern sequence models, spanning linear attention, sparse attention, state space models, and hybrid LLM architectures" (README L11), with a 43-row Models table (L92–134) including Gated DeltaNet, KDA, MLA, YOCO, MesaNet, HGRN/HGRN2. Its load-bearing feature for this project is the documented hybrid mechanism: set `config.attn` (dict or list-of-dicts) to replace named layers' native mixer with standard attention, layers omitted keep the native mixer (L326–328, L445–472).
- **Why an ML Researcher Cares:** It collapses the Stage-1 GDN-hybrid question from "write Triton kernels" to "wire a documented config + a token-mixing layer, then measure" — provided the exact GDN layer class/config surface, which the README does **not** spell out (§3.3/§8 unresolved), and SM75-class hardware support, which is **[NOT STATED in fetched README]** (§3.5).
- **Supersedes / Competes With:** Competes as an *implementation* against hand-written PyTorch recurrence/triton code and against FlashAttention-2 as the standard-attention kernel baseline (benchmark framing L491). It supersedes nothing architecturally; the GDN/KDA quality evidence lives in the cited papers (Models table, §3.1), not in this README.

## 2. First-Principles Mechanism (Zero Buzzword Soup)
What the fetched README actually states — and its limits:
1. **Subquadratic token mixers instead of softmax attention everywhere.** FLA v0.1 is described as "a variety of subquadratic kernels/layers/models integrated" (News L83); the chunkwise Triton ops benchmarked are `chunk_retention`, `chunk_gla`, `chunk_gdn` (L491). The recurrent/state-space formulation, delta-rule maths, and any complexity derivation are **[NOT STATED in fetched README]** — they live in the cited arXiv papers (§3.1), which were out of scope for this reader.
2. **Hybridisation by config, not by rewriting the block.** "fla provides a flexible method to incorporate standard attention layers into existing linear attention models… by specifying the `attn` argument in the model configuration" (L326–327). This is the entire first-principles recipe for a GDN hybrid that the README evidences: native mixer by default, standard (optionally sliding-window) attention at listed layers (§3.2).
3. **Layout conventions.** Inputs were "switched from head-first to seq-first format" (News L77, 2024-11) and kernels gained "variable-length inputs" support (L76, 2024-12) — stated as changelog facts, no API shown. "During inference, you DO NOT need to revise anything for generation!" (L474–475) — the hybrid plan is baked into the config at construction.
One in-text mechanism descriptor only: IsoKDN is "KDA's gated delta-rule memory with its write strength replaced by a Kalman gain" (News L36); Gated KalmaNet (GKA) is "a fading-memory layer that solves a test-time ridge regression at every token" (L35). Nothing deeper is stated in the fetched README.

## 3. Exact Method, Math & Implementation Spec
Line citations are to the fetched `B03_fla_readme.md` unless a supplement is named. Equations: **[NOT STATED in fetched README]** (no equations anywhere in L1–642).

### 3.1 Kernel / layer / model inventory — only as listed in README
Models table L90–134 = **43 rows** [counted in this run]. Year = table's Year column; "code" target abbreviated (full URLs in README).
- **2022–2024 rows (L92–106):** ABC `fla/layers/abc.py`; RetNet `multiscale_retention.py`; **HGRN** `hgrn.py` (L94); GLA `gla.py`; Based; Rebased; DeltaNet `delta_net.py`; **HGRN2** `hgrn2.py` (L99); RWKV6; LightNet; **YOCO** `fla/models/yoco` (L102; News L47 [2026-05] "Add YOCO (You Only Cache Once) implementation"); Mamba2 `fla/models/mamba2`; GSA `fla/models/gsa`; **MLA** `fla/layers/mla.py` (L105; News 2025-07 L63); Stick-Breaking Attention.
- **2025 rows (L107–122):** Samba `fla/models/samba`; **Gated DeltaNet** `fla/ops/gated_delta_rule` (L108; paper arXiv:2412.06464; News 2024-12 L75; News L41 [2026-07] FlashQLA backend for Gated DeltaNet; **News L60 [2025-09]: "GDN has been integrated into Qwen3-Next"**); RWKV7; NSA; FoX; DeltaProduct; Rodimus*; **MesaNet** `fla/layers/mesa_net.py` (L114; News 2025-06 L65); Comba; PaTH; MoM; Log-Linear Attention; DeltaFormer; **KDA** `fla/ops/kda` (L120 — README lists it, paper "Kimi Linear" arXiv:2510.26692; News 2025-10 L58); MoBA; Gated KalmaNet `fla/ops/gka` (L122).
- **2026 rows (L123–134):** Mamba3; Raven; **Gated DeltaNet 2 (GDN-2)** `fla/ops/gdn2` (L125); Wall; Parallax; Preconditioned Gated DeltaNet; Preconditioned KDA; CAT; CyFA; Gated Slot Attention 2; IsoKDN `fla/ops/iso_kdn`; MemoryAttention.
- **News-only additions not in the 43-row table** [Derived distinction]: dynamic short convolution `fla/modules/dynamic_conv` (L32), HC/mHC/iHC `fla/ops/hc` (L33), fused AttnRes + Gluon backend (L40, L48), GSA2 (L34, also table L132), TileLang backend for "selected kernels" (L51), GPT-OSS-style attention sink in attention kernels (L52), Context Parallel "for KDA and GDN" `fla/ops/cp/README.md` (L53). FLA-org-adjacent, not FLA itself: `flash-bidirectional-attention` repo (L74), `flame` training framework (L72, L79).

Direct answers to the brief's inventory probes: **GDN — yes** (table + 4 News mentions above). **KDA — yes** (table L120). **MLA — yes** (table L105, a layer file, paper DeepSeek-V2 arXiv:2405.04434). **YOCO/YoCo — yes** (table L102; README capitalisation "YOCO"). **"gated delta" — yes**, as Gated DeltaNet / GDN-2 / PGDN / DeltaNet / DeltaProduct rows. **Mesa — yes**, as MesaNet (L114). **HGRN — yes**, HGRN + HGRN2 (L94, L99). Each row's paper arXiv/openreview/blog link is in the table; no other inventory is asserted.

### 3.2 Hybrid attention layer config — verbatim syntax (README §Hybrid Models, L324–475)
Purpose sentence (L326–328): "The original dictionary form applies one shared attention specification to every listed layer."
Dict form — 2-layer Samba, Mamba at layer 0, local attention at layer 1, window 2048 (L332–345) verbatim:
```py
>>> from fla.models import SambaConfig
>>> from transformers import AutoModelForCausalLM
>>> config = SambaConfig(num_hidden_layers=2)
>>> config.attn = {
...   'layers': [1],
...   'num_heads': 18,
...   'num_kv_heads': 18,
...   'qkv_bias': False,
...   'rope_theta': 10000.,
...   'window_size': 2048
... }
>>> model = AutoModelForCausalLM.from_config(config)
```
List form — per-depth settings (L445–470): "pass a list of specifications… local attention at layers 1 and 3, full attention at layer 5, and the native Mamba mixer at layers 0, 2, and 4":
```py
>>> config = SambaConfig(
...   num_hidden_layers=6,
...   attn=[
...     {
...       'layers': [1, 3],
...       'num_heads': 18,
...       'num_kv_heads': 18,
...       'qkv_bias': False,
...       'rope_theta': 10000.,
...       'window_size': 2048,
...     },
...     {
...       'layers': [5],
...       'num_heads': 18,
...       'num_kv_heads': 18,
...       'qkv_bias': False,
...       'rope_theta': 10000.,
...       'window_size': None,
...     },
...   ],
... )
>>> model = AutoModelForCausalLM.from_config(config)
```
Rules stated in text: "Each specification is normalized independently. Layers omitted from the plan retain the model's native linear-attention, recurrent, or state-space mixer." (L472). `window_size: None` is the full-attention spelling in this example; whether `None` vs a large window changes KV retention at inference is **[NOT STATED]** (§5). **Critical scope limit:** both examples are `SambaConfig`. The README never shows this `attn` mechanism on a GDN-bearing config, and never names a `GDNConfig`/GDN model class — that GDN configs accept `attn=` is **[NOT STATED in fetched README]** and must be verified in source before Stage 1 relies on it (§8).

### 3.3 Token-mixing layers, HF models, fused modules — usage exactly as shown
- Token mixing (L158–174): "We provide 'token mixing' linear attention layers in `fla.layers`… You can replace the standard multihead attention layer in your model with other linear attention layers." Only worked import is `from fla.layers import MultiScaleRetention` (L166), used as `.to(device='cuda:0', dtype=torch.bfloat16)`, called `y, *_ = retnet(x)` on `(batch, seq, hidden)` bf16 input → same shape out (L168–173). **No GDN layer-class name or GDN `fla.layers` import is shown anywhere in the fetched README** (grep: `from fla` occurs only at L166 MultiScaleRetention, L180 GLAConfig, L333 SambaConfig) — do not invent `GatedDeltaNet(...)` usage from this source; the GDN code pointer given is the ops directory `fla/ops/gated_delta_rule` (L108).
- HF integration (L176–184): "implementations of models that are compatible with 🤗 Transformers"; pattern `from fla.models import GLAConfig` + `AutoModelForCausalLM.from_config(GLAConfig())`. The expanded GLA dump (L189–258) shows fields incl. `"attn": null`, `"attn_mode": "chunk"`, `"transformers_version": "4.50.1"` (L192–193, L217 — a dump field, not a stated minimum), `initializer_range 0.02`, `fuse_cross_entropy/fuse_norm/fuse_swiglu: true`.
- Fused modules (L262–279) — `fla.modules` contains **utilities, not the GDN layer**: Rotary Embedding; `RMSNorm/LayerNorm/GroupNorm` (+ `*Linear` fused variants); norm-with-gating (`FusedRMSNormGated` in the GLA dump L243); Triton Cross Entropy; Linear Cross Entropy "to avoid the materialization of large logits tensors" (L272); Linear KL Divergence. Switch: "`fuse_linear_cross_entropy` in the model configuration… disabled by default" (L276–278) — see §6 precision warning.
- Generation (L283–296): `AutoModelForCausalLM.from_pretrained('fla-hub/gla-1.3B-100B').cuda()` + `model.generate(...)`; pretrained checkpoints listed under HF org `fla-hub` (L317, L320–322).

### 3.4 Install / dependencies — versions stated vs not stated
README §Installation (L136–154): "`torch` lives in a backend extra (`[cuda]`/`[rocm]`/`[xpu]`/`[npu]`/`[cpu]`)"; CUDA one command `pip install flash-linear-attention[cuda]` (L144); ROCm two-step via `https://download.pytorch.org/whl/rocm7.2` torch then `[rocm]` (L147–148); "> Choose a backend extra… Bare `pip install flash-linear-attention` does not install them." (L153–154). **No torch or triton version number is stated anywhere in the fetched README** (grep-verified); the only version-like fields are the `transformers_version: "4.50.1"` dump values (L217/L390) and the benchmark env PyTorch 2.9.0 / CUDA 12.9 (L492, §4).
Fetched supplement `INSTALL.md` (labelled as such — not README): two PyPI packages `fla-core` (ops/modules/utils) + `flash-linear-attention` (layers/models) (INSTALL L3–6); backend table (L15–21): CUDA wheel index `cu128` + PyPI `triton`; ROCm `rocm7.2` + torch-pulled triton; XPU; NPU `triton-ascend`; CPU `triton` "(PyPI, import-only)" (L21). Version pins that exist **only** there: an existing torch is left alone "because the `torch>=2.7.0` pin is satisfied" (INSTALL L102–104); the `[npu]` extra pins `torch==2.10.0`, `torch_npu==2.10.0.post7`, `torchvision==0.25.0`, `triton-ascend==3.6.0` (INSTALL L66, L71–72) — NPU/Ascend-specific, not a CUDA requirement. `--no-deps` path for `torch` pre-release / `triton-nightly` (README L151; INSTALL L111–117).

### 3.5 Hardware support — grep result (the SM75 question)
README grep for `sm_`, Turing, Hopper, Blackwell, Ampere, compute-capability: **zero hits**. Only hardware strings in the entire fetched README are the vendor sentence "All implementations are platform-agnostic and verified on NVIDIA, AMD, and Intel hardware" (L11) and the benchmark machine "single NVIDIA GB200 GPU (CUDA 12.9, PyTorch 2.9.0)" (L492, L498). Therefore: **SM75 / Turing (GTX 1650 Ti) support: [NOT STATED in fetched README]. Hopper/Blackwell support in README proper: [NOT STATED in fetched README] beyond the GB200 benchmark.**
Fetched supplement `INSTALL.md` L31–32 (again, supplement — not README): "> On NVIDIA Hopper (sm90) and Blackwell (sm100 / sm120), Triton **3.9.0** or newer is recommended. Blackwell requires at least `triton>=3.7.1`; older releases can hit CUDA illegal memory accesses in kernels such as GDN2." No minimum-SM statement for CUDA in either file; whether any kernel compiles/runs on SM75 is **unverified by these sources** and is a Stage-1 smoke-test obligation (§8), not a claim either way.

### 3.6 License & repo activity (API fields)
License: `license.key="mit"`, `license.name="MIT License"`, `license.spdx_id="MIT"` (api) — **MIT**. The fetched README text contains no license section and no "MIT" string (grep-verified), so cite the API, not the README. Activity (api fields, fetched 13 Dec 2026): `created_at=2023-12-20T06:50:18Z` (consistent with News [2023-12] Launch, README L84), `updated_at=2026-12-12T16:32:58Z`, `pushed_at=2026-12-13T08:34:39Z`, `stargazers_count=6135`, `forks_count=868`, `open_issues_count=193`, `subscribers_count=33`, `size=15130`, `language="Python"`, `archived=false`, `visibility="public"`, `description="🚀 Efficient implementations for emerging model architectures"`, topics `[large-language-models, machine-learning-systems, natural-language-processing, sequence-modeling]`.

```
Stage-1 wiring as documented (README only):
  token mixer:  from fla.layers import <Layer>   # only MultiScaleRetention shown (L166); GDN class name NOT SHOWN
  HF model:     from fla.models import <X>Config → AutoModelForCausalLM.from_config(cfg)   # GLA shown (L180-183)
  hybrid:       cfg.attn = {'layers':[...], 'num_heads':..., 'window_size':...}  or list[...]  # Samba shown (L336-468)
  fused utils:  fla.modules = rotary / RMSNorm(+gated) / fused CE / linear CE / linear KL      # (L264-273)
```

## 4. Verified Empirical Evidence & Ablations
**No quality ablations, loss curves, or benchmark scores exist in the fetched README.** The sole quantitative evidence is (a) kernel timings vs FlashAttention-2 and (b) one generation-example transcript. Everything is **Self-Reported (repo-reported)**.

### 4.1 Kernel benchmarks as presented (README §Benchmarks L489–564)
Framing verbatim: "We compare our Triton-based implementations (`chunk_retention`, `chunk_gla`, `chunk_gdn`) with CUDA-based FlashAttention2… conducted on a single NVIDIA GB200 GPU (CUDA 12.9, PyTorch 2.9.0)" (L491–492); run via `python -m benchmarks.ops.run --op chunk_retention chunk_gla chunk_gdn flash_attn` after editable install (L494–496). Machine line: `NVIDIA GB200 | CUDA 12.9 | PyTorch 2.9.0+cu129.msh` (L498). Times in ms, header `B T H D` (L500).

Forward (L502–530) — `chunk_retention / chunk_gla / chunk_gdn / flash_attn`:
| B | T | H | D | retention | gla | gdn | flash_attn |
|---|---|---|---|---|---|---|---|
| 1 | 8192 | 96 | 128 | 0.787 | 1.765 | 1.265 | 3.753 |
| 2 | 16384 | 16 | 128 | 0.792 | 1.445 | 1.029 | 5.035 |
| 4 | 2048 | 16 | 128 | 0.559 | 0.514 | 0.753 | 0.346 |
| 4 | 4096 | 64 | 128 | 0.997 | 2.251 | 1.581 | 2.560 |
| 8 | 1024 | 8 | 64 | 0.425 | 0.358 | 0.631 | 0.157 |
| 8 | 2048 | 32 | 256 | 1.174 | 2.897 | 1.831 | 1.408 |

Fwd+bwd (L534–562), same shape order:
| B | T | H | D | retention | gla | gdn | flash_attn |
|---|---|---|---|---|---|---|---|
| 1 | 8192 | 96 | 128 | 2.618 | 7.670 | 4.738 | 15.371 |
| 2 | 16384 | 16 | 128 | 2.122 | 5.984 | 3.616 | 19.960 |
| 4 | 2048 | 16 | 128 | 1.047 | 1.434 | 2.085 | 0.902 |
| 4 | 4096 | 64 | 128 | 3.459 | 10.216 | 5.964 | 10.815 |
| 8 | 1024 | 8 | 64 | 0.898 | 1.707 | 1.974 | 0.477 |
| 8 | 2048 | 32 | 256 | 51.103 | 13.797 | 8.644 | 6.748 |

**[Derived]** readings (flash_attn_ms ÷ op_ms = speedup of the FLA op): `chunk_gdn` beats flash_attn at the two long shapes (fwd 2.97× @B1T8192H96, 4.89× @B2T16384; fwd+bwd 3.24×, 5.52×) and at B4T4096H64 (1.62× fwd, 1.81× fwd+bwd), but **loses at the three short shapes** (fwd ratios 0.46 / 0.25 / 0.77; fwd+bwd 0.43 / 0.24 / 0.78). `chunk_retention` fwd+bwd at B8T2048H32D256 prints **51.103 ms** (L559) vs 6.748–13.797 for the other three ops — reproduced as printed; README offers no explanation, so treat that cell as an unexplained outlier, not a trend. No repetition counts, warmup, dtype, or variance are stated for these timings **[NOT STATED]**; GB200 (Blackwell-class datacentre) numbers say nothing directly about a consumer SM75 GPU (§5).

### 4.2 Generation example (README L298–315) — transcript, not a benchmark table
`python -m benchmarks.benchmark_generation --path 'fla-hub/gla-1.3B-100B' --repetition_penalty 2.` on prompt "Hello everyone, I'm Songlin Yang" → "Prompt length: 10, generation length: 64; Total prompt processing + decoding time: 4593ms". Hardware for this run: **[NOT STATED in snippet]**. It is a single example output (Self-Reported); no tok/s is printed and prompt+decode are summed, so no clean decode-rate can be derived from it.
### 4.3 Training/eval commands are recipes, not results
`examples/training.md` (fetched supplement) shows a from-scratch 340M GLA run command (L47–80: batch 32, seqlen 2048, steps 20480, lr 3e-4 AdamW cosine, warmup 1024, FineWeb-Edu streaming) and a Mistral-7B→GLA continual-pretrain conversion (L94–145) — **no loss, throughput, or quality numbers** in either. `evals/README.md` (fetched) gives lm-eval-harness/PPL commands and scoring rules (see §6) — likewise no scores. Any Stage-1 quality claim for "FLA GDN hybrid" must therefore come from our own ablation, not from this repo's README.

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)
- **Tested at ≤1B / ≤4B?** As *models*: the only checkpoints named are `gla-1.3B-100B` (generation/eval examples, README L289; evals L26/L68/L105) and a 340M GLA *command* with no results (`examples/training.md` L47). **No 100–150M evidence, and no GDN-hybrid-at-any-scale quality evidence, exists in the fetched files.** Kernel shapes (§4.1) are framework microbenchmarks, not model scales.
- **Expected behavior at 100M–150M (Stage 1) / 0.6–4B (Stage 2):** Unknown from this source. Two hard gates precede any tiny-model run: (1) does the chosen GDN surface accept the documented `attn=` hybrid plan (§3.2 — shown only for Samba)? (2) does the kernel stack import/compile/run on the target GPU (§3.5 — SM75 [NOT STATED])? Until both pass locally, "fastest implementability path" is a hypothesis, not a finding.
- **KV-cache / host-RAM / peak-VRAM:** README states **no GDN/KDA recurrent-state size and no KV bytes/token for any layer** **[NOT STATED]**. The only cache-relevant facts are architectural labels: YOCO = "You Only Cache Once" (L47, L102 — one global cache by construction, mechanism not described in README) and the hybrid example's `window_size: 2048` vs `None` (L342/L465 — a windowed-attention spec; resulting KV retention policy [NOT STATED]). Memory wins actually documented: fused linear CE avoids materialising logits (L272) at a precision cost (L278); variable-length kernel support avoids padding waste in principle (L76, unquantified). Feasibility on a 4GB-VRAM / 16GB-RAM laptop is therefore **[UNVERIFIED from fetched files]** — CPU backend is "triton (import-only)" (INSTALL L21), which warns against assuming CPU fallback compute.
- **Verbosity / wall-clock:** No tokens/task or tok/s table exists in the fetched files (§4.2 is one 64-token transcript). The §4.1 shape-dependence is the one transferable wall-clock lesson: linear-attention chunk ops win at long T and **lose to FlashAttention-2 at short T on GB200** [Derived, §4.1] — at Stage-1 seq lens (2k–4k) and tiny widths the crossover must be re-measured on target hardware, not imported from GB200.

## 6. Failure Modes, Gotchas & Benchmaxxing Risks
Stated in fetched files (README unless labelled):
- **Install trap:** bare `pip install flash-linear-attention` installs neither torch nor triton (L153–154); pre-v0.5 the base install silently resolved wrong-backend wheels on ROCm/XPU/NPU machines — base install now contains no torch/triton and "no longer imports" bare (INSTALL L92–98, supplement).
- **Fused linear CE precision:** "more memory-efficient but may reduce numerical precision… disabled by default. If you enable this feature and encounter training instability (e.g., loss divergence), we recommend disabling it" (L275–279).
- **Triton version floor on new NVIDIA arches (INSTALL supplement L31–32):** Hopper sm90 / Blackwell sm100·sm120 want Triton ≥3.9.0; Blackwell needs ≥3.7.1 or "older releases can hit CUDA illegal memory accesses in kernels such as GDN2."
- **Init-range whiplash:** News L70 — `initializer_range` change to 0.006 was rolled back to 0.02; "For actual training, we recommend trying both." (The GLA/Samba dumps both print 0.02, L208/L373.)
- **Dtype:** the only README usage example is bf16 on `cuda:0` (L168–170) and generation calls `.cuda()` (L291–293) — **no dtype requirement or prohibition is stated**, and no CPU/device-agnostic usage is shown in README. `evals/README.md` (supplement) accepts `float32|float16|bfloat16` for its PPL tool (L124) — an eval-tool option list, not a kernel dtype contract.
- **Format break:** head-first → seq-first input switch (L77, 2024-11) — any pre-switch example/code shapes will not transplant.
- **Benchmark benchmaxxing risks:** single GB200 (L492), no variance/warmup/dtype/repetition stated, unexplained 51.103 ms cell (L559), and wins that invert at short shapes [Derived §4.1]. Quoting "4.89× faster than FlashAttention" without shape+HW would be exactly the trap.
- **Eval-tool gotchas (evals supplement):** PPL evaluator "still materializes its full logits" (L132) — reduce batch/bucket for long contexts (L131); earlier scorer versions appended synthetic EOS / used BF16 softmax / dropped partial contexts, so old PPL numbers are not comparable (L160–161); RULER needs a recent lm-eval-harness (L58).

## 7. Interactions & Conflicts With Other Pillars
- **Pillar 2 (attention/KV):** Primary interaction. FLA supplies the *kernels + hybrid config* for the GDN-hybrid patterns evidenced at model level elsewhere (e.g. GDN integrated into Qwen3-Next, News L60 — a pointer only; ratios/quality belong to those model dossiers, not this README). Conflict to price: README's hybrid mechanism inserts *standard* attention (optionally windowed) — it evidences no sparse-indexer, MLA-compression, or shared-KV policy for the attention layers it inserts (§3.2), so KV savings must be designed/measured by us. YOCO row (L102) is the in-repo shared-cache alternative, unevidenced quantitatively here.
- **Pillar 1 (residual mixing / looped depth):** News-level entries only: HC/mHC/iHC implementations (L33) and fused AttnRes (L48) + Gluon backend (L40) — existence pointers; equations/ablations are [NOT STATED in fetched README].
- **Pillar 4 (training):** Training path is the external `flame` (torchtitan-based) framework (L479; `examples/training.md` supplement: AdamW lr 3e-4 cosine default, WSD also supported L83–84, checkpoint resume L89–90, `wandb` logging L92). Note the supplement's worked example is GLA-340M, not GDN — transfer to a GDN hybrid is by analogy [Derived], with config surface unverified (§3.2).
- **Pillar 7 (inference efficiency):** `benchmarks/benchmark_generation.py` script (L298), fused CE/KL modules (L271–273), Context Parallel for KDA/GDN distributed training (L53) — all pointers without numbers in README beyond §4.
- **Redundancy warning:** GLA/RetNet/HGRN rows are legacy token mixers kept in the table; their presence evidences library breadth, not current recommendation. Nothing in the fetched README ranks GDN vs KDA vs GLA on quality.

## 8. Actionable Takeaways for Our Open-Source Build
- **Verdict: Adopt as the Stage-1 implementation vehicle (conditional) — Prime Stage 1 Ablation path, pending two local gates.** This repo is evidence about *implementability*, not about GDN-hybrid *quality*; quality must come from our iso-budget twin (dense-full vs GDN-hybrid) — the README licenses the wiring pattern, §4 supplies no quality numbers to import.
- **Gate 1 — GDN surface (verify in source, not fetched here):** README proves only (a) token-mixer pattern via `fla.layers` (MultiScaleRetention shown, L160–174) and (b) hybrid `attn=` dict/list on `SambaConfig` (L332–470) and HF `from_config` pattern via `GLAConfig` (L180–183). The exact GDN nn.Module class (presumably under the `fla/ops/gated_delta_rule` pointer, L108 — path only) and whether a GDN-bearing config accepts `attn=` are **[NOT STATED in fetched README]**. Inspect `fla/layers`/`fla/models` source at pin-time and record the real class/config names before writing Stage-1 code; do not code against guessed names.
- **Gate 2 — target-GPU smoke test:** install with the backend extra (README L144/L153–154; INSTALL supplement for torch/triton pins), run the §3.3 token-mixer snippet shape on the actual student GPU (incl. SM75-class if that is the target — support **[NOT STATED]**, §3.5), and confirm import + fwd + bwd + generate. On Hopper/Blackwell, honour the INSTALL Triton floors (≥3.9.0 recommended; ≥3.7.1 Blackwell minimum, supplement L31–32).
- **Stage-1 hybrid experiment the README actually licenses:** build the model via the HF-config pattern, set `config.attn` as dict (one shared spec) or list (per-depth specs) with `layers`/`num_heads`/`num_kv_heads`/`rope_theta`/`window_size` spelled exactly as §3.2, keep omitted layers on the native mixer, and change nothing at generation time (L472–475). Compare vs dense-full twin at iso params/FLOPs; sweep `window_size` (e.g. 2048 vs `None`) as a KV knob — measuring true B/token ourselves, since README states none (§5).
- **Copy-with-care from fused modules:** use `fla.modules` RMSNorm/gating/rotary utilities as listed (L264–273) if building blocks by hand; keep `fuse_linear_cross_entropy` **off** by default per L276–279 (logits-memory saving vs documented divergence risk) and A/B it explicitly if memory binds.
- **Measure what README didn't:** kernel fwd/fwd+bwd at Stage-1 shapes (B, T≈2–4k, student H/D) on target HW vs a FlashAttention-2/FlexAttention baseline (expect the short-shape crossover risk, §4.1); recurrent-state bytes/token for the GDN layer; peak VRAM + batch-1 tok/s; held-out loss vs executed FLOPs for the hybrid twin.
- **Pin & provenance:** MIT-licensed (api `license.spdx_id`); record commit/date (`pushed_at` 2026-12-13, `default_branch=main`) and torch/triton versions at adoption — the repo moves monthly (News L32–53) and the README's own dumps already carry a `transformers_version` field (L217) that will drift.
- **Unresolved / [NOT STATED in fetched files]:** any equation (GDN/KDA/MLA/YOCO/Mesa recurrence, state layout, head mapping); GDN layer class name and GDN-config `attn=` support; SM75/Turing (and any minimum-SM) support; torch/triton minimum versions in README proper; kernel dtype contracts beyond the bf16 example; GDN state size / KV bytes-token for every mixer and for windowed hybrid attention; windowed-vs-full KV retention semantics of `window_size: None`; benchmark variance/warmup/dtype and the 51.103 ms cell; generation-example hardware; any ≤1B (let alone 100–150M) GDN-hybrid quality, loss, or throughput result; `fla.ops.cp` context-parallel details; TileLang/Gluon backend kernel coverage ("selected kernels", L51).
