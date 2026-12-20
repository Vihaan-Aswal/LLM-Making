# 04 — Stage 1 Architecture, Mathematics & Optimization Specification

**Version:** `v2.1 (Final Pre-Build Freeze, Dec 17 2026)` · **Status:** LOCKED (`ADR-002`–`ADR-007`, as amended by `ADR-016`–`ADR-018`)  
**Runtime:** Pure PyTorch `2.13–2.15` (`src/`, zero HF `AutoModel`), **`BF16` compute + `torch.compile` + `FP32` master weights & logits** (`[U05]` verified)  
**Rule:** Every formula, shape, and constant below is exact. Do NOT modify any value without a logged ADR (`docs/02_CHANGE_CONTROL_AND_ADRS.md`).

---

## 1. Custom Tokenizer, Legal Curriculum & Document Masking (`[P15]`, `[B05]`, `[B04]`, `[P09]`, `[U04]`)

### 1.1 Custom `16,384` Byte-Level BPE Tokenizer (`M01`)
- **Training Slice:** `2 GB` clean subset of `FineWeb-Edu sample-10BT` train shards (`ODC-By v1.0` `[B05]`; **`Nemotron-ClimbMix` hard-banned per `[U04]` `CC BY-NC 4.0`**).
- **Vocabulary Size:** **`V = 16,384`** (`[P15]` compute/overtrain optimum for `100–150M`, keeping tied embeddings to `11.3%`).
- **Pre-Tokenization Regex (Code & Math Fertility):** Enforce explicit Llama-3/Qwen-style pre-tokenization:
  - Split numbers strictly into **`1–3` digit chunks** (`\p{N}{1,3}`) to preserve arithmetic alignment.
  - Preserve **multi-space indentation runs** (`    `, `  `) and clean newline/punctuation splits for Python/Bash code.
- **Special Tokens:** `0 = <|pad|>`, `1 = <|bos|>`, `2 = <|eos|>`.

### 1.2 Two-Stage Legal Pretraining Curriculum & `2K→8K` Context Extension (`M02`)
- **Total Fresh Budget:** **`2.5001B` 1-epoch fresh tokens** (`R_D = 0`, `22.4×` Chinchilla, eliminating `[P16]` repetition penalty; `9,537` steps @ `B_tok = 262,144`) + disjoint `25M`-token held-out `FineWeb-Edu` validation shard. Sharding runs on an **8-core Modal CPU job (`~$0.05`)** writing directly to Modal Volume (zero home-broadband upload). **`RoPE θ = 100,000` FROM STEP `0`** (zero frequency discontinuity).
- **Curriculum Split (Exact Same FLOPs & Steps Across All 5 Arms):**
  1. **Stable Phase I (`0%–80.0%`, steps `0..7,629`, `2,000.0M` tok):** `100%` `FineWeb-Edu sample-10BT` @ **`seq_len = 2048`** (`T = 2048`, `B = 128`), `RoPE θ = 100,000`.
  2. **Stable-Phase Context Extension (`80.0%–85.0%`, steps `7,629..8,106`, `125.0M` tok @ `1.0× η_max`):** Final `5.0%` of STABLE plateau @ **`T = 8192`** (`B = 32`) — genuine full-LR context extension so `4K–8K` Needle Recall is trained. *(Save reusable pre-cooldown checkpoint at step `8,106` `[P17]`!)*
  3. **WSD `(1-sqrt)` Cooldown (`85%–100%`, steps `8,106..9,537`, `375.1M` tok):** **`50%` `T=2048` + `50%` `T=8192`** mixing `55%` `FineWeb-Edu` + `45%` direct-text **legally verified permissive** math/code/synth (`FineMath-4+`, `Cosmopedia-v2`, **`common-pile/stackv2_edu_filtered` or `OpenCoder-LLM/opc-fineweb-code-corpus`** — NO `HuggingFaceTB/stack-edu`; verbatim permissive licenses audited & locked via `ADR-012` before `M02`).
- **Intra-Document Causal Masking (MANDATORY):** Documents separated by `<|eos|>`. Query `i` attends to key `j` iff `j ≤ i` AND `doc_id[i] == doc_id[j]` (`[B04]`, `[P09]`). Reset RoPE `pos_id = 0, 1, 2, ...` at every `<|eos|>` boundary.

---

## 2. Dense Backbone (`Arm 0` & `Arm 1` — Exact `111,700,736` Params)

### 2.1 Locked Dimensions & Exact Parameter Accounting
| Parameter | Value | Exact Basis / Count |
| :--- | :---: | :--- |
| `L` (executed layers) | `16` | Symmetric factorization into `Loop-2+4×3+2` (`ADR-002`) |
| `d_model` | `768` | `100–150M` width (`[P07]`, `[P09]`, `[P15]`) |
| `d_ff` (SwiGLU) | `2048` | Exact `8/3 · d_model`, bias-free (`[R06]`) |
| `n_q` / `n_kv` / `d_head` | `12` / `3` / `64` | `4:1` GQA (`12,288 B/tok` BF16 KV = `48.0 MiB` @ 4K; `192` aligned to `64`) |
| `partial_rotary_factor` | `0.25` (`d_rot = 16`) | First `16` dims rotated, last `48` pass-through (`[P13]`, `[B02]`) |
| `rope_theta` | `100,000` | **From step `0`** (zero frequency discontinuity; ADR-017) |
| `rms_eps` | `1e-6` | Pre-Norm `RMSNorm` + per-head-dim `RMS QK-Norm` (`[R02]`, `[P13]`) |
| `V` (Weight-Tied) | `16,384` | `wte = lm_head`: `12,582,912` params (`11.3%`) |
| **Per-Layer Params** | **`6,194,816`** | Attn `1,474,560` + QK-Norm `128` + SwiGLU `4,718,592` + RMSNorms `1,536` |
| **Total GPU Params** | **`111,700,736` (`111.70M`)** | `16 × 6,194,816 + 768 (final norm) + 12,582,912 (tied emb)` |

### 2.2 Exact Layer Forward Equations (Bias-Free, Split Projections for Muon `[P22]` §3.1)
Given `x ∈ R^{B × T × 768}`:
```text
# 1. Attention Sublayer (ALL Q/K/V matrices MUST be separate nn.Linear tensors!)
u = RMSNorm(x)                                        # [B, T, 768]
Q = reshape(u W_Q, [B, T, 12, 64])                    # W_Q: [768, 768]
K = reshape(u W_K, [B, T,  3, 64])                    # W_K: [768, 192]
V = reshape(u W_V, [B, T,  3, 64])                    # W_V: [768, 192]
Q = RMSNorm_head(Q);  K = RMSNorm_head(K)             # QK-Norm over dim=-1 (d_head=64) [P13]
Q[..., :16], K[..., :16] = ApplyRoPE(Q[..., :16], K[..., :16], pos_id, theta=100000)
O = Attn(Q, K, V, enable_gqa=True, mask=doc_causal)   # FlexAttention BACKEND="FLASH" on RTX PRO 6000 (H100 fallback); SDPA on sm_75 tests
x = x + c_branch * (reshape(O, [B, T, 768]) W_O)      # W_O: [768, 768]

# 2. SwiGLU MLP Sublayer (W_gate & W_up MUST be separate nn.Linear tensors!)
u = RMSNorm(x)                                        # [B, T, 768]
h = SiLU(u W_gate) ⊙ (u W_up)                         # W_gate, W_up: [768, 2048]
x = x + c_branch * (h W_down)                         # W_down: [2048, 768]
```
- **Output Head & Loss (`[U05]` Verified Lock):** `logits = (RMSNorm_final(x) @ wte.T).float()` → standard FP32 Cross-Entropy under `torch.compile`. **Do NOT use PyTorch chunked `nn.LinearCrossEntropyLoss`** (breaks `torch.compile`/Inductor `[U05]`). Only optional eager `LigerFusedLinearCrossEntropyLoss` may be benchmarked at `M06`.

### 2.3 Initialization (`[P07]`, `[B06]`, `[R02]`)
- `wte`, `W_Q, W_K, W_V, W_gate, W_up`: `Normal(0, 0.02)`.
- Residual output projections `W_O, W_down`: `Normal(0, 0.02 / sqrt(2 * L_eff))` (`L_eff = 16`).
- All `RMSNorm` / `QK-Norm` gammas: `Ones`. Dense baseline: `c_branch = 1.0`.
- Looped arms (`P7a` `Loop-μP`): init `W_O`/`W_down` with `0.02 / sqrt(2 * L_unique)` where `L_unique = 8` — NO double-damping with `1/sqrt(2*16)` (see §3.1).

### 2.4 Post-v1.0 Backlog Note (Cut From Core)
- **CUT from Stage 1 core (post-v1.0 backlog only, ADR-016):** `P8a` (`ResFormer` `[U03]`) and `P8b` (Headwise `G1` `[U06]`) hooks are **removed** from the §2.2 forward spec — **NEVER** in Arms 0–4. Revisit only via new ADR after `v1.0-stage1`.



---

## 3. Shared-Memory Looped Core (`Arm 2` & `Arm 4` — Exact `62.14M` GPU Params, `L_eff = 16`)

### 3.1 Topology & Lean 2-Way Transition Pilot Gate (`P7a–b` → `ADR-011`)
- **Prelude (`L_pre = 2`):** Unique `Layer 0, Layer 1` (`c_branch = 1.0`, full causal KV).
- **Shared Middle Core (`L_mid = 4` stored layers × `R = 3` recursions = `12` executed layers):**
  - **HARD BAN (`[P38]` Feedback Exposure):** **ZERO non-residual loop-entry adapters (`W_s s_t + W_e e`)** anywhere!
  - **Transition Rule Locked by Lean Pilot `P7a–b` ONLY (`ADR-011`):**
    - **`P7a` (`Loop-μP` `[P07]`):** `c_branch = 1/3` inside `CoreBlock[0..3]` (foldable into `W_O`/`W_down` at inference for `0` extra FLOPs; assert `R=3` at fold time!), **no** `N_rec`; init `W_O`/`W_down` with `0.02 / sqrt(2 * L_unique)` where `L_unique = 8` — **NO double-damping** with `1/sqrt(2*16)`.
    - **`P7b` (`LPT N_rec` `[P09]`):** Dedicated inter-loop `N_rec = RMSNorm(768)` (`h^(t+1)_in = N_rec(h^(t))`), `c_branch = 1.0`.
    - **CUT to backlog (post-v1.0 only):** `P7c` (`Combined`) and `P7d` (`Loopback` `[U01]`) removed from core per ADR-016. `HelixLoop` (`arXiv:2612.24497`) is strictly a conditional bonus ONLY if both `P7a`/`P7b` lag Dense by `>0.015` BPB.
- **Coda (`L_coda = 2`):** Unique `Layer 14, Layer 15` (`c_branch = 1.0`, full causal KV).
- **Stored GPU Params:** `62,142,208` (`P7a`) / `62,142,976` (`P7b`) = **`62.14M` (`55.6%` of Dense, `−44.4%` VRAM weights)**.

### 3.2 Exact Shared-Memory `LPT` Attention (`[P09]` Eq. 3 & Table 6)
For each stored layer `ℓ ∈ {0..3}` inside the looped core with local window **`ω = 128`**:
- **Recursion `t = 1`:** Compute RoPE-applied `K^(1)_ℓ, V^(1)_ℓ` (`[B, T, 3, 64]`), attend causally over `C^(1)_≤i`, and **retain `C^(1) = (K^(1)_ℓ, V^(1)_ℓ)` IN THE AUTOGRAD GRAPH — NEVER `.detach()` `C^(1)`!** (`[P09]` Table 6: detaching collapsed PPL `12.33 → 1527`).
- **Recursions `t ∈ {2, 3}`:**
  - Compute `K^(t)_ℓ, V^(t)_ℓ` using the **identical `pos_id[0..T-1]` RoPE positions** as `t = 1`.
  - Form `K_cat = concat([K^(1)_ℓ, K^(t)_ℓ], dim=T)` (`[B, 2T, 3, 64]`), same for `V_cat`.
  - **ONE single softmax** where query `i ∈ [0, T-1]` attends inclusively to:
    - Shared bank `j ∈ [0, T-1]` iff `j ≤ i` AND `doc_id[j] == doc_id[i]` (includes `C^(1)_i`), **UNION**
    - Local bank `T + j` iff **`max(0, i − 127) ≤ j ≤ i`** AND `doc_id[j] == doc_id[i]` (includes `C^(t)_i`; `128` exact tokens, `ω = 128`).
  - **KERNEL MANDATE:** On Modal `RTX PRO 6000` (`H100` fallback), **MUST use compiled block-sparse `torch.nn.attention.flex_attention` with `kernel_options={"BACKEND": "FLASH"}`** (FA4; PyTorch `2.13+` deterministic CUDA backward; `BLOCK_SIZE = 128` 1:1 alignment eliminates tile waste) so `Arm 2` stays **`1.0108×` Dense FLOPs** (`2.218 EFLOPs`). Naive dense `2T` SDPA is permitted ONLY for local `sm_75` `T ≤ 512` unit tests.
- **Training Loss:** Final-recursion CE loss ONLY (after Coda `Layer 15` `[P09]`, `[P11]`).
- **Inference KV Cache (BF16, `768 B/layer/tok`, ring buffers `ω=128` merged via log-sum-exp):**
  - True analytic KV slope `(V(L2) − V(L1)) / (L2 − L1)` = **`6,144 B/tok`** (exact `50.0%` of Dense `12,288 B/tok`). Total average KV @ `L = 4096`: `24.75 MiB` = **`6,336 B/tok` (`−48.4%` vs. Dense `48.0 MiB`)**.

---

## 4. Layer-2 Contiguous `Engram` Module (`Arm 3` & `Arm 4` — `[P02]`, `[P22]`)

### 4.1 Placement, Contiguous Table & Train-vs-Infer Storage Split
- **Placement:** Entering **Layer 2** (immediately after Prelude Layers `0..1` — optimal in `[P02]` & `[P22]` Table 7).
- **Canonicalization (`[P02]` Eq. 1, whitespace-preserving):** Static `canon_id[0..16383]` via `NFKC + .lower()` + **collapse non-leading whitespace only; preserve leading Python indents**; log case-collision rate. Audit compression & code-token collisions in `logs/engram_canon_audit.json`.
- **Single Contiguous Vectorized Table (1 Kernel, 1 PCIe Transfer):**
  - `n = 2` (`k = 1..8`) primes: `[262139, 262147, 262151, 262153, 262187, 262193, 262217, 262231]` (`2,097,418` rows)
  - `n = 3` (`k = 1..8`) primes: `[262237, 262253, 262261, 262271, 262303, 262313, 262321, 262331]` (`2,098,290` rows)
  - Pack all `16` prime tables into **ONE flat `nn.Embedding(4_195_708, 32)`** (`134,262,656` params = **`134.26M`**, `~9,537` avg hits/slot over `2.5B` tokens) with static `table_offsets[16]`. Zero n-gram hashes crossing `<|eos|>`.
  - **TRAINING (`96 GB` Modal `RTX PRO 6000`; `80 GB` H100 fallback):** Keep `E_flat` **directly in GPU HBM** (`~2.15 GB` incl. FP32 master + grads + AdamW `m, v` — zero CPU-GPU training bottleneck!).
  - **INFERENCE (4 GB GTX 1650 Ti):** Offload `E_flat` to **pinned Host RAM** (`256.09 MiB` FP16 / `128.04 MiB` INT8, **`0` VRAM**); gather all `16` rows/tok (`1,024 B/tok` FP16) via **CUDA Pinned UVA Zero-Copy Triton/CUDA gather kernel (`<10 µs`)** on CUDA Stream 1 while GPU runs Prelude Layers `0..1` on Stream 0 over PCIe Gen3 ×16 (replaces slow Python `cudaMemcpyAsync` `250–600 µs`, which fails to hide behind `165 µs` FP16 / `46 µs` INT4 Prelude).
  - **Quant/Ablation Hooks:** Add **`GateRQ` (`arXiv:2610.35985`)** 1-bit GPU sign-plane (`~16.8 MiB` VRAM) + selective Host-RAM bit-plane eval in `M10`/`M12`, plus `$0` **`α_t = 0` Engram-Unplug Ablation** on trained `Arm 3` & `Arm 4` (force gate to `0` at eval; ADR-018).

### 4.2 Exact Gating & Document-Safe Causal Conv1D (`[P02]` Eqs. 2–5)
```text
e_t = reshape( F.embedding(z_t + table_offsets, E_flat), [B, T, 512] )    # 1 vectorized lookup
k_t = e_t W_K_eng;   v_t = e_t W_V_eng                                    # GPU: [512, 768] each (0.79M)
α_t = sigmoid( (RMSNorm(h_t) · RMSNorm(k_t)) / sqrt(768) )                # [B, T, 1] scalar context gate
u_t = α_t * v_t                                                           # [B, T, 768]
# Document-safe DepthwiseCausalConv1D (w=4, dilation δ=3, left_pad=9, ZERO-INITIALIZED weights):
# Zero any tap (t - k*3) where doc_id[t - k*3] != doc_id[t] so zero cross-<|eos|> bleed!
Y   = SiLU( DocSafeDepthwiseCausalConv1D(RMSNorm(u), w=4, d=3) ) + u
h_2 = h_t + Y
```
- **Compile Note:** The 4-shifted-slice masked `Conv1D` form above compiles cleanly under `torch.compile` (document-mask taps applied as fixed slice masks; no data-dependent control flow).

---

## 5. Optimizers, `WSD (1-sqrt)` Schedule & CPU Tail-EMA (`[P17]`–`[P22]`, `[B06]`, `[B07]`, `[R40]`)

### 5.1 Strict Parameter-Group Partition
| Parameter Group | Arm 0 (Baseline) | Arms 1–4 (Muon Family) | Weight Decay | LR Multiplier |
| :--- | :---: | :---: | :---: | :---: |
| **Split 2D Hidden Matrices** (`W_Q, W_K, W_V, W_O, W_gate, W_up, W_down`, `W_K_eng, W_V_eng`) | `AdamW (0.9, 0.95)` | **Shape-Batched Split `Muon`** (`ADR-010`) | `0.1` (`CWD` in Arms 1–4 `[R40]`) | `1.0×` |
| **Tied Embedding / LM-Head (`wte`)** | `AdamW (0.9, 0.95)` | `AdamW (0.9, 0.95)` | **`0.0`** (`[B04]`) | `1.0×` (AdamW LR) |
| **1D Norms (`RMSNorm`, `QK-Norm`, `N_rec`)** | `AdamW (0.9, 0.95)` | `AdamW (0.9, 0.95)` | `0.1` (`[P18]` App. D) | `1.0×` (AdamW LR) |
| **Engram Conv Block (`Conv1D`)** | `AdamW (0.9, 0.95)` | **`AdamW (0.9, 0.95)`** (`[P22]` §3.1) | **`0.0`** | `1.0×` (AdamW LR) |
| **Contiguous `Engram` Table (`E_flat`)** | N/A | **`AdamW (0.9, 0.95)`** | **`0.0`** (`[P02]` Table 5) | **`5.0×`** (`[P02]` Table 5) |

### 5.2 Shape-Batched `bmm` Split-`Muon + Polar Express (5-Step) + CWD` (`[P18]`, `[P19]`, `[P22]`, `[B07]`, `[R40]`)
Group same-shaped 2D hidden matrices into shape-batched `bmm` tensors inside `@torch.compile` (`[B07]` eliminates `112` small kernel launches!): Group 1 **`[N_1, 768, 768]`** (`W_Q, W_O`), Group 2 **`[N_2, 192, 768]`** (`W_K, W_V`), Group 3 **`[3L, 768, 2048]`** (`W_gate^T, W_up^T, W_down` merged), Group 4 **`[2, 768, 512]`** (`W_K_eng, W_V_eng` in Arms 3–4). Mandatory unit test asserts `100%` of Muon params belong to a `bmm` group:
```text
M_t   = 0.95 * M_{t-1} + G_t
U_in  = 0.95 * M_t + G_t
norm  = U_in.float().norm(dim=(-2, -1), keepdim=True)           # ALWAYS FP32 Frobenius norm!
X_0   = (U_in / (norm * 1.01 + 1e-7)).bfloat16()                # Transpose last 2 dims if m > n!
For k = 1..5:
    A = torch.bmm(X_{k-1}, X_{k-1}.transpose(-2, -1))
    X_k = a_k * X_{k-1} + torch.bmm(b_k * A + c_k * torch.bmm(A, A), X_{k-1})
O_t   = X_5  (transposed back if m > n)
# SINGLE LOCKED RMS SCALING [P18] Eq.4 + CAUTIOUS WEIGHT DECAY [R40]:
scale = 0.2 * sqrt(max(m, n))
W_t   = W_{t-1} - η_t * (scale * O_t) - η_t * λ * W_{t-1} ⊙ 1[O_t * W_{t-1} > 0]
```
**Exact `[P19]` Table A Applied Quintic Coefficients (`safety = 1.01`, `l = 1e-3`):**
- Step 1: `(8.205160414006, -22.901934987056, 16.460724910180)`
- Step 2: `(4.066395159943,  -2.861154086755,  0.518399522669)`
- Step 3: `(3.909594904438,  -2.823351735040,  0.525036976939)`
- Step 4: `(3.285564017199,  -2.415301959636,  0.485294065528)`
- Step 5: `(2.277873287084,  -1.619821765265,  0.398480787042)`

*(If Pilot `P6` picks `NorMuon` `[P20]`, log `ADR-010` replacing the scale step with `v_t = 0.95 v_{t-1} + 0.05 mean_cols(O_t²)`, `ε=1e-10`, and `η_hat = 0.2·η_t·sqrt(mn)/||O_hat||_F`—NEVER stacking both scaling formulas!)*

### 5.3 Exact `WSD (1 - sqrt)` Schedule & CPU Tail-EMA (`[P17]`, `[B06]`, `[P14]`)
- **Global Batch:** `B_tok = 262,144` · **Total Steps (`2.5001B` tok):** **`9,537`**.
- **Warmup:** `0..300` (linear `0 → η_max`).
- **Stable:** `300..8,106` (constant `η_max`; **save reusable pre-cooldown checkpoint at step `8,106`**!).
- **`(1 - sqrt)` Cooldown (`15%` = `1,431` steps):** `η(n) = η_max · (1 − sqrt((n − 8106) / 1431))` for `n ∈ [8106, 9537]` (**`50%` `T=2048` + `50%` `T=8192`**, `θ=100,000` from step `0`).
- **Zero-FLOP CPU Tail-EMA:** Starting at step `8,106`, update a CPU-resident FP32 shadow copy every `20` steps (`θ_ema ← 0.95 θ_ema + 0.05 θ`, ~71 updates over cooldown); evaluate **both** raw step-`9,537` weights and `θ_ema` on held-out BPB (ship the verified better one!).
- **Clipping & Local Precision:** Global grad clip `1.0`; `RTX PRO 6000` `BF16` compute + `FP32` master/logits (`H100` fallback); local `sm_75` unit tests `FP16 + GradScaler` or `FP32`.