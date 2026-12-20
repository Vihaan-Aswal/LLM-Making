# P19 — The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm

- **Source Type:** Primary Paper (arXiv:2505.16932v5, 4 May 2026 [cs.LG], PDF p.1; published as a conference paper at ICLR 2026, masthead every page)
- **Authors / Lab / Origin:** Noah Amsel (NYU) | David Persson (NYU, Flatiron Institute) | Christopher Musco (NYU) | Robert M. Gower (Flatiron Institute) | US | May 2025 (arXiv v1; v5 4 May 2026 read here; NSF awards 2045590, 2234660 acknowledged p.11)
- **Primary URL / Local PDF:** https://arxiv.org/abs/2505.16932 | `research/pdfs/P19_2505.16932_polar.pdf` (1,543,444 B, 38 pp.; HTML snapshot `research/pdfs/P19_2505.16932_polar.html`, 885,092 B; extracted text `research/pdfs/P19_extracted.txt` via pypdf 7.3.1; official repo snapshot `research/pdfs/P19_polarexpress_repo.py`, 3,781 B, fetched 2026-12-13)
- **Pillar(s):** Pillar 4 (Primary — Optimizers)
- **Project Stage Relevance:** Stage 1 (100M–150M from-scratch: drop-in Muon orthogonalizer, tested direct at 124M) and Stage 2 (0.6B–4B: tested direct at 774M) — both
- **Recency & Supersession Check:** Current Dec 2026 within the matrix-sign-for-Muon lineage: the theoretically optimal replacement for heuristic Newton–Schulz quintics (Jordan 2024b, You/Cesista 2025). In the modded-nanogpt speedrun it was itself superseded as the *default map choice* by re-derived ANVIL maps (Record #92, 30 Aug 2026; §7) — that supersession optimizes wall-clock under a speedrun objective, not minimax spectral error, and does not invalidate Polar Express for general training.
- **Verification Status:** Full Text + Ablations Verified (PDF read end-to-end pp.1–38 incl. §A code, §F–G Remez/finite-precision, §H additional experiments, §I–J unused variants; HTML cross-checked for Implementation 1). All paper numbers below are **Self-Reported** (authors' runs, no independent replication in primary); computed transforms tagged **Derived**; modded-nanogpt/repo facts tagged by their own source (fetched 2026-12-13).

> **Specific questions answered up front**
> 1. **Exact coefficients?** Full Polar Express quintic list (raw + safety-applied) is transcribed in §3.4, Table A (Implementation 1, App. A p.16). Jordan's single repeated quintic and the NS3/NS5/NS7 maps are also printed there. **You's six tuples are NOT printed anywhere in P19** (§1.2 describes them only) — see §3.4 note.
> 2. **Overhead identical to NS5/Jordan?** Yes in matmul count (Derived, §3.5): every degree-5 Horner step is exactly 3 matmuls (`A=X@Xᵀ`, `A@A`, `B@X`); 5 steps = 15 matmuls for Polar, Jordan, You, NS5 alike. Paper asserts the same (§4.2: “equally expensive … improved loss in steps also implies improved loss in wall-clock”, backed by Fig. 11 time plots, §H.2).
> 3. **When does Polar lose?** (i) Synthetic/GPT-gradient spectral error if `ℓ` is mis-guessed by ≥100× — does not beat Jordan until iteration 13–14 (§4.1, Fig. 3). (ii) CIFAR ResNet/ViT: “no consistent advantage” (§H.3); on ViT-CIFAR10 plain NS5 has the *best* validation accuracy (0.874 vs Polar 0.860). (iii) GPT gains shrink toward noise at 10B tokens (Δ≈0.002–0.008). It never loses to Jordan/You in the GPT-2 LM runs at any swept LR (§4.2).

---

## 1. Executive Verdict (Why This Made the Cut)

- **Core Breakthrough in 2–3 Plain Sentences:** Polar Express replaces the fixed (Newton–Schulz) or heuristically searched (Jordan, You) quintic used to approximate `polar(M)` inside Muon with a *sequence* of quintics `p₁…p_T` chosen greedily per iteration. Each `p_t` is the minimax (L∞-optimal) odd quintic mapping the current singular-value interval `[ℓ_t, u_t]` as close to 1 as possible; Theorem 3.1 (§3.1) proves this greedy composition is globally minimax-optimal over all such compositions, with worst-case error exactly `1 − ℓ_{T+1}` (Eq. 9). It is the only Muon matrix-sign method in its comparison set that is both fastest in the first ~5 iterations *and* provably convergent (super-exponentially, cubic-in-T for degree 5, Theorem 3.3 Eq. 12).
- **Why an ML Researcher Cares:** It converts a hand-tuned heuristic constant table into a derived object with an optimality certificate, at *zero* extra FLOPs, state, or dependencies — a hard-coded coefficient list swap in existing Muon code (Implementation 1, App. A). Self-Reported GPT-2 evidence: 124M/1B tokens final val loss 3.588 vs 3.629 (You, best) and 3.639 (Jordan); 774M/1B 3.340 vs 3.398/3.399 (§4, Figs. 1, 4). It was adopted into the NanoGPT speedrun (paper §1.3, p.4; modded-nanogpt Record #38, §7).
- **Supersedes / Competes With:** Supersedes classical degree-5 Newton–Schulz and the non-convergent Jordan (2024b) / You (Cesista et al. 2025) heuristic quintics for Muon orthogonalization. Competes within the wider Pillar-4 stack at the *orthogonalization subroutine* position only — it is orthogonal (composable) to Moonlight's scale/WD recipe (P18), NorMuon's post-orthogonalization neuron-wise moments (P20), and ANVIL's re-derived maps (§7).

## 2. First-Principles Mechanism (Zero Buzzword Soup)

**Muon (§1.1, Eq. 1).** With momentum `M_t = βM_{t−1} + (1−β)G_t` (`β=0.9` default, `M₀=0`), Muon steps `W_{t+1} = W_t − λ·polar(M_t)`, where for `M=UΣVᵀ`, `polar(M) := UVᵀ` — every singular value mapped to 1. This is steepest descent under the spectral norm rather than Frobenius. The whole paper takes this update as given and attacks only the cost of computing `polar(M)`.

**Why SVD/rationals are out (§1.2, §B).** Exact SVD is `O(mn·min(m,n))`, poorly parallel, prohibitive per training step. Classical fast methods (Newton, Padé, QDWH, Zolo-pd) are *rational*: they need matrix inverses or QR factorizations — GPU-hostile and unstable in bf16. The usable primitive set (§2) is only (i) linear combinations and (ii) matmuls, with matmuls the expensive resource to minimize. Odd polynomials are the legal class for rectangular `M`: `p(M) := Up(Σ)Vᵀ`, computable as `p(M)=a₀M+a₁M(MᵀM)+…` via `M^{2q+1}=M(MᵀM)^q` (§2, fn.2).

**Why fixed quintics are leaving accuracy on the table (early iterations).** Newton–Schulz applies one cubic/quintic `p(x)` per step (`X₀=M/‖M‖_F`, `X_{t+1}=½(3X_t−X_tX_tᵀX_t)`, Eq. 2). Padé-style maps are designed to match `sign(x)` and its derivatives *at x=±1* (§B) — optimal near convergence, useless far from it: NS makes “almost no progress for the first 17 iterations” on a `σ∈[10⁻⁶,1]` synthetic spectrum (§4.1, Fig. 3 left). Jordan's heuristic quintic (§1.2, Table in §3.4) has large slope at 0, so it sprints initially but plateaus at spectral error ≈0.3 and never converges; You's six distinct heuristic quintics do better but still fail to converge. The design tension: early iterations face a *wide* interval `[ℓ,u]`; late iterations face a narrow one near 1. No single polynomial is right for both regimes.

**The fix (§2 Eq. 5–6, §3).** Pose it as uniform approximation: choose the composition `p = p_T∘…∘p₁`, each `p_t` odd degree `d`, minimizing `max_{x∈[ℓ,u]} |1−p(x)|` (Eq. 6; proven equivalent to the spectral-norm problem Eq. 5 in §E). Theorem 3.1's insight: this global problem decomposes greedily — pick `p₁` minimax on `[ℓ₁,u₁]=[ℓ,u]`, its image is a new interval `[ℓ₂,u₂]`, pick `p₂` minimax there, etc. §3.4 below.

## 3. Exact Method, Math & Implementation Spec

### 3.1 Greedy-is-optimal derivation (§3.1, Theorem 3.1, Eqs. 8–12; proof App. C)

```
ℓ₁ = ℓ,  u₁ = u
p_t  = argmin_{p∈P_odd^d}  max_{x∈[ℓ_t,u_t]} |1 − p(x)|
ℓ_{t+1} = min_{[ℓ_t,u_t]} p_t(x) = p_t(ℓ_t),   u_{t+1} = max p_t(x) = 2 − ℓ_{t+1}      (Eq. 8, 10)
error after T steps:  max_{x∈[ℓ,u]} |1 − p⋆(x)| = 1 − ℓ_{T+1}                              (Eq. 9)
⇒  ‖polar(M) − X_T‖₂ ≤ 1 − ℓ_{T+1}                                                         (Eq. 11)
```

Lemma C.2 (App. C) is the engine: the unique minimax odd-degree approximant equioscillates (Lemma C.1, Chebyshev/Equiripple: error attains `±max` at `q+2` points for degree `2q+1`), hits its minimum exactly at the left endpoint `ℓ`, and `max|1−p⋆| = 1−p⋆(ℓ)`. Induction (App. C) then shows any non-greedy earlier composition leaves a worse interval ratio `a/b ≤ ℓ_T/u_T`, hence a worse final error. Remark 3.2: degrees need not be equal across `t`; authors fix `d=5` citing Lee et al. (2022, Table 2).

**Convergence order (Theorem 3.3, Eq. 12; proof App. D via [q/0] Padé of `(1−x)^(-1/2)`):**
`‖polar(M)−X_T‖₂ ≤ |1−ℓ²|^{(q+1)T}` for degree `d=2q+1` with `σ(M)⊂[ℓ,1]` — quadratic-in-T (error exponent `q+1=2`) for cubics, cubic (`q+1=3`) for quintics. Text (§3.1): at `σmin=ℓ`, Polar Express is “about twice as fast as Newton-Schulz” (cf. Chen & Chow 2014 §3.1). Fig. 2 (§3.1) illustrates `p₁,p₂,p₃` and the shrinking `[ℓ_t,u_t]` for `d=5, ℓ₁=0.03, u₁=1` (illustration only, not the experiment setting).

### 3.2 One-step minimax quintic: simplified Remez (§3.2, §F, Algorithm 2, Eqs. 16–19)

Drop subscripts: solve `argmin_{p∈P_odd^5} max_{x∈[ℓ,u]}|1−p(x)|` (Eq. 13) = minimax approximation to `sign(x)` on `[−u,−ℓ]∪[ℓ,u]`.

- **Degree 3 closed form (§F, Eqs. 16–17):** equioscillation at `ℓ, √(−a/3b), u` gives `p(ℓ)=1−E, p(√(−a/3b))=1+E, p(u)=1−E`, solved by `p(x)=β·p_NS(αx)` with `p_NS(x)=3x/2−x³/2`, `α=√(3/(u²+ℓu+ℓ²))`, `β=4/(2+ℓu(ℓ+u)α³)`. (Repo `optimal_cubic`, lines 16–18 of fetched snapshot, confirms this reading of the radical.) For `u=1` this is Chen & Chow's (2014) polynomial.
- **Degree 5 (Algorithm 2, §F):** equioscillation points are exactly `{ℓ, x₁, x₂, u}` (odd quintic has ≤2 positive extrema). Solve the 4×4 Vandermonde system (Eq. 19):
  ```
  [ℓ  ℓ³  ℓ⁵  1][a]   [1]        p(ℓ)=1−E, p(x₁)=1+E, p(x₂)=1−E, p(u)=1+E   (Eq. 18)
  [x₁ x₁³ x₁⁵ −1][b] = [1]
  [x₂ x₂³ x₂⁵  1][c]   [1]
  [u  u³  u⁵  −1][E]   [1]
  ```
  then set `x₁,x₂` to the roots of `5cx⁴+3bx²+a=0` (quadratic formula in `x²`: `x=√((−3b∓√(9b²−20ac))/(10c))`), re-solve, iterate until `||E_k|−|E_{k−1}|| ≤ ε_double=1.11×10⁻¹⁶`. Init `x₁=¾ℓ+¼u`, `x₂=¼ℓ+¾u`. Authors: “never observed Algorithm 2 taking more than five iterations to converge” (§F). Near `ℓ→u` the optimum tends to the scaled NS quintic `(x/u)(15−10(x/u)²+3(x/u)⁴)/8`, and when `ℓ/u ≥ 1−ε_double^{1/3}` Algorithm 2 returns it directly (Implementation 2 uses the practical threshold `1−5e-6 ≤ l/u`, App. A p.16 — a code/prose discrepancy to note, §6).

### 3.3 Interval bounds and finite-precision stabilization (§3.3–3.4, §G, Algorithm 1)

- **Bounds:** `u=1` after rescaling `M←M/‖M‖_F` (Frobenius bound is loose worst-case but tight in practice for dense-layer gradients, low effective rank, citing Yang et al. 2024). Lower bound `ℓ=10⁻³` for all GPT experiments: bf16 `ε_mach=2⁻⁸≈3.91×10⁻³`, singular values “usually larger than machine precision” (Boutsikas et al. 2024). Claim (§3.3): method converges for any `ℓ∈(0,u]`; an order-of-magnitude error “only delays convergence by a few iterations” (but see §4.1/§6 for the 100× case).
- **Safety factor (§3.4, §G issue 1):** replace each `p_t` by `p_t(·/1.01)` — round-off can push singular values above `u_t`, and `p_t(u_t+ε)>u_{t+1}+ε` would diverge. Cost: singular values converge to 0.999998 instead of 1; remedy is omitting the factor on the *final* iteration (Algorithm 1 line 5; Implementation 1 exempts only the last entry of its 8-list — see §3.4 warning).
- **Cushioning (§3.4, §G issue 2; Algorithm 1 line 4):** `p_t` is non-monotone and oscillates between `ℓ_{t+1}` and `u_{t+1}`; if `p_t(σ_i)/σ_i` is tiny (or negative — sign flip → converges to the wrong polar factor, Nakatsukasa & Higham 2012) precision is lost. Mitigation: when `ℓ_t < u_t/10`, solve as if `ℓ_t=u_t/10` (then `p_t(x)/x ≥ 0.236` on the interval). “The choice of 10 is somewhat arbitrary. In Implementation 2, we use a different factor” (§G). Implementation 2/code: `cushion=0.02407327424182761` in `optimal_composition(max(l, cushion*u), u)`, followed by recentering rescale `2/(p(ℓ)+p(u))` (App. A p.17). Fig. 7 (§H.1): unstabilized optimal quintic on `[0.005,1]` maps σ≈0.8 down to ≈0 and `1+ε↦≈u_{t+1}+25ε`; stabilized version guarantees `p_t(x)/x≥0.236` and maps all `x≤1.01` to ≤`u_{t+1}`.
- **Normalization (§G issue 3, Algorithm 1 line 10):** `X₀=M/(‖M‖_F+10⁻²)` (copied from original Muon), still modeling `u₁=1`. **Implementation 1 instead uses** `X/(‖X‖_F·1.01+10⁻⁷)` (App. A p.16) — transcribe code, not prose, for reproduction.

**Algorithm 1 (general, §3.5):** offline — for `t=1..T`: Remez-solve `p_t` on `[max(ℓ_t,u_t/10), u_t]`, apply `p_t←p_t(·/1.01)`, update `ℓ_{t+1}=p_t(ℓ_t), u_{t+1}=2−ℓ_{t+1}`; online — `X₀=M/(‖M‖_F+10⁻²)`, `X_t=p_t(X_{t−1})`, return `X_T`. Offline in float64 once; online in bf16 forever. Recommendation (§3.5): `d=5, T=5 or 6, ℓ₁=10⁻³`.

### 3.4 Exact coefficient sets — ALL variants printed in the paper (transcribed)

Polynomial form throughout: `p(x)=a·x+b·x³+c·x⁵` (Horner: `X(aI+Y(bI+cY))`, `Y=XᵀX`, §3.5).

**Table A — Polar Express quintics, `ℓ=10⁻³, u=1, d=5` (Implementation 1, App. A p.16, verbatim `coeffs_list`).** “Applied” = after the code's safety transform `(a/1.01, b/1.01³, c/1.01⁵)` applied to all but the last list entry (**Derived**, computed from the printed raw values; the code performs this transform at import):

| Step t | a (raw) | b (raw) | c (raw) | a (applied, ÷1.01) | b (applied, ÷1.01³) | c (applied, ÷1.01⁵) |
|---|---|---|---|---|---|---|
| 1 | 8.28721201814563 | −23.595886519098837 | 17.300387312530933 | 8.2051604140056 | −22.901934987056 | 16.46072491018 |
| 2 | 4.107059111542203 | −2.9478499167379106 | 0.5448431082926601 | 4.0663951599428 | −2.8611540867551 | 0.51839952266947 |
| 3 | 3.9486908534822946 | −2.908902115962949 | 0.5518191394370137 | 3.9095949044379 | −2.8233517350395 | 0.525036976939 |
| 4 | 3.3184196573706015 | −2.488488024314874 | 0.51004894012372 | 3.2855640171986 | −2.4153019596359 | 0.48529406552791 |
| 5 | 2.300652019954817 | −1.6689039845747493 | 0.4188073119525673 | 2.277873287084 | −1.6198217652654 | 0.39848078704168 |
| 6 | 1.891301407787398 | −1.2679958271945868 | 0.37680408948524835 | 1.8725756512747 | −1.2307042574884 | 0.35851616209512 |
| 7 | 1.8750014808534479 | −1.2500016453999487 | 0.3750001645474248 | 1.8564371097559 | −1.2132392819185 | 0.35679978941376 |
| 8+ | 1.875 | −1.25 | 0.375 | 1.875 | −1.25 | 0.375 (exempt from safety transform; repeated for `steps>8`) |

⚠️ **Reproduction trap:** in Implementation 1 the safety exemption applies to list entry 8 only. A `steps=5` call therefore uses the *applied* (safety-scaled) rows 1–5 — row 5 is NOT exempt. (The fetched repo's `optimal_composition` instead exempts the last of the 10 generated; and its current default `cushion=0.02` differs from the paper's `0.02407327424182761` — regenerate-and-compare before trusting repo defaults; the hard-coded Table A is what the GPT experiments used, App. A caption.)

**Table B — Comparator maps printed in P19:**

| Map | Form | Coefficients | Source in P19 |
|---|---|---|---|
| Jordan (single quintic, repeated every step) | `3.4445x − 4.7750x³ + 2.0315x⁵` | (3.4445, −4.7750, 2.0315) | §1.2 p.3 (heuristic search, Jordan et al. 2024b); **non-convergent**, plateaus at error ≈0.3 |
| Newton–Schulz cubic | `3x/2 − x³/2` | (1.5, −0.5, 0 as quintic) | Eq. 2 (§1.2) |
| Newton–Schulz quintic (Padé) | `(15x − 10x³ + 3x⁵)/8` | (1.875, −1.25, 0.375) — identical to Polar rows 8+ | §1.2 p.3, §2 p.4 |
| Newton–Schulz degree-7 (Padé) | `(35x − 35x³ + 21x⁵ − 5x⁷)/16` | (2.1875, −2.1875, 1.3125, −0.3125) in x,x³,x⁵,x⁷ | §B p.17 (matches sign + 3 derivs. at ±1) |
| Polar optimal cubic (closed form) | `β·p_NS(αx)`, α,β as §3.2 | per-interval, not a constant tuple | Eq. 17 (§F) |
| **You (Cesista et al. 2025)** | six *different* quintics in sequence, 6 steps only | **NOT PRINTED in P19** — no tuples anywhere in PDF/HTML (verified by full-text search) | §1.2 p.3, §4.1; external source is Cesista et al. blog/code, not reproduced |

### 3.5 Drop-in implementation (Implementation 1, App. A p.16 — verbatim logic, paper's own code)

```python
from itertools import repeat
import torch
coeffs_list = [  # Table A raw tuples 1..8 (see §3.4)
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),  # subsequent coeffs equal this numerically
]
coeffs_list = [(a / 1.01, b / 1.01**3, c / 1.01**5)
               for (a, b, c) in coeffs_list[:-1]] + [coeffs_list[-1]]

@torch.compile
def PolarExpress(G: torch.Tensor, steps: int) -> torch.Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()                                   # for speed
    if G.size(-2) > G.size(-1): X = X.mT               # tall → transpose reduces FLOPs
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-7)
    hs = coeffs_list[:steps] + list(repeat(coeffs_list[-1], steps - len(coeffs_list)))
    for a, b, c in hs:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X                              # X <- aX + bX^3 + cX^5
    if G.size(-2) > G.size(-1): X = X.mT
    return X
```

Author claims (App. A): “short … no dependencies besides PyTorch … drop-in replacement for previous implementations … such as Modula (2024)”, same signature shape as `zeropower_via_newtonschulz5`-style helpers. Official repo: https://github.com/NoahAmsel/PolarExpress (fetch-verified: single-permutation `coeffs_list = optimal_composition(l=1e-3, num_iters=10, degree=5, safety_factor_eps=1e-2, cushion=0.02)` in current repo — cushion differs from paper Implementation 2's `0.02407327424182761`, see §6).

**FLOP identity (Derived, verified against §4.2 + Fig. 11):** each quintic step = 3 matmuls (`X@Xᵀ`, `A@A`, `B@X`); at equal `steps=5`, Polar = Jordan = You = NS5 = 15 matmuls of identical shapes. Transposing tall matrices (code above) shrinks the Gram to the short side — available to any of these maps, part of the printed Polar code. Appendix J (Alg. 3) further reduces rectangular cost to `(d+3)T/2 + 2α` × `n³` ops using only 2 rectangular matmuls total, but §J.1 reports it *not used* in main experiments and runtime-neutral at GPT-2-Small scale (see §7).

### 3.6 Offline generation (Implementation 2, App. A pp.16–17)

`optimal_quintic(l,u)`: return scaled NS5 `(15/8)/u, (−10/8)/u³, (3/8)/u⁵` if `1−5e-6 ≤ l/u`; else Remez-iterate the Eq. 19 system from `q=(3l+u)/4, r=(l+3u)/4` until `|old_E−E|≤1e-15`, updating `q,r=√((−3b±√(9b²−20ac))/(10c))`. `optimal_composition(l, num_iters, cushion=0.02407327424182761)`: per iteration solve on `[max(l,cushion·u),u]`, recenter by `2/(p(l)+p(u))`, advance `l←p(l), u←2−l`. Printed driver: `optimal_composition(1e-3, 10)`. This generates Table A.

## 4. Verified Empirical Evidence & Ablations

All **Self-Reported**. Common GPT-2 protocol (§4.2): FineWeb (Penedo et al. 2024), 1 epoch, batch size 32, context 1024, vocab 50,257, bf16 mixed precision on **4×H100**, Jordan et al. (2024a) LR schedule (constant 40% then linear decay), Muon on all ≥2-D params except embeddings/unembeddings/positional encodings (AdamW there), **5 matrix-sign iterations for every method**, no weight decay unless stated. LR swept per method (x-axis of Figs. 1, 4, 6 ≈10⁻³–10⁻²; exact grids not tabulated in primary — best-LR values below are from figure captions).

| # | Setting | PolarExp best (lr) | Jordan best (lr) | You best (lr) | AdamW best (lr) | Cite |
|---|---|---|---|---|---|---|
| 1 | GPT-2-Large 774M, 1B tok, no WD | **3.340** (0.02) | 3.398 (0.02) | 3.399 (0.02) | — | Fig. 1 caption p.2; Fig. 11a §H.2 |
| 2 | GPT-2-Small 124M, 1B tok, no WD | **3.588** (0.005) | 3.639 (0.01) | 3.629 (0.01) | 4.197 (0.0005*) | Fig. 4 caption p.9 |
| 3 | GPT-2-Large 774M, 1B tok, WD 0.1 | **3.344** (0.02) | 3.401 (0.02) | 3.390 (0.02) | — | Fig. 12a (§H.2) |
| 4 | GPT-2-Small 124M, 1B tok, WD 0.1 | **3.587** (0.005) | 3.638 (0.01) | 3.641 (0.005) | — | Fig. 12b (§H.2) |
| 5 | GPT-2-Large 774M, **10B tok**, WD 0.1 | **2.913** (0.002) | 2.921 (0.002) | 2.919 (0.002) | — | Fig. 6 caption p.10; Fig. 13a |
| 6 | GPT-2-Small 124M, **10B tok**, no WD | **3.231** (0.005) | 3.233 (0.005) | 3.234 (0.005) | 3.370 (0.0005) | Fig. 13b (§H.2) |

\* Fig. 11b caption (§H.2) prints AdamW lr=0.001 with the identical loss 4.197 — caption inconsistency in primary (see §6). Training-loss improvements “nearly identical” to validation improvements (§4.2); per-step and per-wall-clock curves in Fig. 11 (Small 1B run ≈1,200 s axis; Large ≈8,000 s).

**What drove gains / saturation (§4.3, Fig. 5):** GPT-2-Small, lr=0.05, WD=0.1, 1B tok, Polar iterations ∈ {2,3,4,5,6,7,10,20,30,exact SVD}: 2–3 iterations *worse* than 5–6; **>6 iterations and even exact SVD do not improve final val loss** (exact per-iteration losses are figure-only, y-axis 3.60–3.75 — not tabulated [UNVERIFIED exact values]). Runtime (Fig. 5 right): insensitive to Polar iteration count (fwd/bwd dominates), but **SVD doubles step time**. §H.1 explanation (Fig. 9): Muon is insensitive to singular values `<10⁻⁴σmax` entirely and `<10⁻³σmax` almost entirely — even *reversing* those directions (map small σ→−1) barely hurts; 5 Polar iterations already map σ≥10⁻³≈→1 (and σ<10⁻⁴≈→0), i.e. converge “in the ways that matter” (Fig. 10: truncated-to-σ>10⁻³ metric converges in 5 iters cosine / 6 iters Frobenius).

**Convergence (§4.1, Fig. 3):** synthetic log-spaced σ∈[10⁻⁶,1]: NS5 ~no progress for 17 iters; Jordan plateaus ≈0.3 error after ~11 iters; You (6-step only) similar rate; Polar with `ℓ=σmin` dominates at *every* iteration, excellent after ~11, ~2× faster than NS to any target; `ℓ` wrong by 100× either way → still competitive but does not beat Jordan until iter 13–14. GPT-2 layer-4 `mlp.c_proj` gradient (right panel, spectral norm, 90% band over 20 batches/method): best-tuned Polar wins; `ℓ` orders-of-magnitude too small delays convergence. Frobenius/cosine variants (Fig. 8, §H.1, layers 1 `attn.c_attn` + 3 `mlp.c_fc`, Polar `ℓ=10⁻³`): Polar still best.

**Negative/counter-evidence (§H.3, Figs. 14–16) — CIFAR:** ResNet-20/CIFAR-10 best val acc: Polar 0.893, Jordan 0.891, NS 0.890, You 0.887, AdamW 0.878, SGD-m 0.855. ResNet-110/CIFAR-100: You 0.665, Polar 0.663, NS 0.663, Jordan 0.660, AdamW 0.643, SGD-m 0.602. ViT (d=512, 6 layers, CIFAR-10): **NS 0.874 > You 0.865 > Jordan 0.861 ≈ AdamW 0.861 > Polar 0.860** > SGD-m 0.809. Authors' verdict: “do not see a marked difference between the varieties of Muon… Overall, these experiments do not show a consistent advantage for Polar Express” (§H.3). CNN/ViT image runs: LR range 10⁻⁶–1, batch 128 (ResNet) / 512 (ViT), 50/200 epochs, 3 seeds (ResNet).

## 5. Small-Scale & 4-Axis Efficiency Reality Check (CRITICAL)

- **Tested at ≤1B / ≤4B?** **Yes, directly at Stage-1/Stage-2 scales:** GPT-2-Small **124M** (nembd 768, 12 layers, 12 heads) and GPT-2-Large **774M** (1280, 36, 20), §4.2. Token budgets 1B (≈8 tok/param Small, ≈1.3 Large) and 10B — the 10B Large run ≈Chinchilla (`20×774M≈15.5B` order; paper says “roughly matches”, §4.3). No run below 124M, none at all on a single GPU (4×H100).
- **Expected Behavior at 100M–150M (Stage 1) and 0.6B–4B (Stage 2):** Stage 1 is *the* tested Small configuration — expect the Fig. 4 ordering (Polar ≲ You < Jordan ≪ AdamW: 3.588/3.629/3.639/4.197) to transfer as the default Muon orthogonalizer, with Δ≈0.04–0.05 val loss at 1B tokens. At 10B the Small gap collapses to Δ≈0.002 (Fig. 13b) — treat Polar as “free small win at short horizons, wash at long”, not a scaling-law changer. Stage 2 (0.6–4B): Large-774M evidence supports same-or-smaller gain; no evidence ≥1B.
- **KV-Cache, Host RAM & Peak VRAM Impact:** **Zero at inference** — Polar Express exists only inside the optimizer step; deployed model graph/KV cache untouched (0 B/token added). Training-side: zero extra *persistent* optimizer state (momentum buffer pre-exists in Muon; coefficients are 8×3 scalars). Transient peak per orthogonalized matrix (Derived from Implementation 1): bf16 `X` (already the gradient-shaped buffer), plus `A=X@Xᵀ` and `B` at short-side Gram size — after the tall-transpose, Gram is `min(m,n)²` bf16, sequential per layer in standard Muon loops, so +≈2 small-side² elements transient, freed per matrix. On a 4GB GTX 1650 Ti this is negligible next to activations at Stage-1 widths; `@torch.compile` in the snippet is optional (helps launch overhead, may fight CUDA-graph capture — modded lineage uses fullgraph compile, §7).
- **Verbosity & Wall-Clock Reality:** No output-token effect (training-only). Wall-clock: **identical-FLOPs claim verified** (§3.5: 15 matmuls/step-set at steps=5 for all quintic methods); paper's Fig. 11 time-axis curves show Polar's loss-vs-time curve dominating, and Fig. 5 shows iteration count 2–30 barely moves step time because fwd/bwd dominates — the orthogonalizer is *not* the bottleneck at 124M–774M on H100 (Derived caveat: on a 1650 Ti with small matrices, kernel-launch overhead per matmul is relatively larger; fuse/compile the 5-step loop or accept ~15 tiny launches × #matrices/step).

## 6. Failure Modes, Gotchas & Benchmaxxing Risks

- **`ℓ` mis-specification (the main hyperparameter risk):** experiments hard-code `ℓ=10⁻³` for all matrices. Fig. 3 (§4.1): 100× error either direction → Polar does not beat Jordan until iter 13–14 on synthetic spectra; on real GPT-2 gradients `ℓ` many orders too small *delays* convergence (right panel). Mitigated in practice because loss is insensitive below σ≈10⁻³σmax (Fig. 9), but a Stage-1 sweep of `ℓ∈{10⁻²,10⁻³,10⁻⁴}` × steps∈{5,6} is mandatory (§8) — do not assume 10⁻³ is universal across architectures/data (e.g. looped/shared-gradient spectra, cf. P07 dossier note).
- **bf16 non-monotonicity:** without cushioning/safety, `p_t` can map a near-`u_t` singular value down to ≈0 or negative (sign flip → wrong polar factor) and amplify `u_t+ε` by ~25× (Fig. 7, §G). The printed stabilizations (1.01 safety, cushion ≈0.024·u in code vs `u/10` in Algorithm 1 prose) are load-bearing, not optional polish — and the two cushion values disagree between prose and code (see below).
- **Paper-internal inconsistencies [UNRESOLVED]:** (i) Algorithm 2 threshold `ℓ/u ≥ 1−ε_double^{1/3}` vs Implementation 2's `1−5e-6 ≤ l/u`; (ii) Algorithm 1 cushion `max(ℓ_t,u_t/10)` vs Implementation 2 `cushion=0.02407327424182761` vs current repo `cushion=0.02` (fetched 2026-12-13); (iii) Fig. 4 vs Fig. 11b AdamW best-lr (0.0005 vs 0.001, same loss); (iv) Algorithm 1 normalization `‖M‖_F+10⁻²` vs Implementation 1 `1.01‖M‖_F+10⁻⁷`. None affect Table A reproduction if the hard-coded list is used; all affect regenerate-from-scratch attempts.
- **Hyperparameter sensitivity in LM runs:** best LR *differs by method* at Small scale (Polar 0.005 vs Jordan/You 0.01, Figs. 4/12) — quoting Polar at You/Jordan's favourite LR understates it; conversely Polar's “wins at every LR” claim (§4.2) is from plotted curves, endpoints only in captions. At 10B all three converge to within 0.008 — long-horizon advantage may be entirely a transient.
- **Where Polar < incumbents:** ViT-CIFAR10 accuracy (NS5 best, §H.3); synthetic spectral error at iters <13 under bad `ℓ` (Jordan wins); ResNet tasks ≈tie. Loss ≠ accuracy: Polar's ViT loss edge did not convert to accuracy (§H.3).
- **Benchmaxxing risks:** (i) headline Δloss (~0.04–0.06 at 1B) is real but small vs the Muon-vs-AdamW gap (~0.6); do not credit Polar for Muon's win. (ii) “Optimal” is w.r.t. worst-case spectral error over `[ℓ,u]` for odd quintic compositions — not w.r.t. Muon loss, wall-clock, or downstream accuracy (CIFAR proves the distinction). (iii) No seeds/error bars reported for GPT-2 runs in primary; Fig. 3's 20-batch band is the only variability shown for convergence, none for training loss.

## 7. Interactions & Conflicts With Other Pillars

- **modded-nanogpt Track 1 (Pillar 4, B06 dossier):** paper §1.3 (p.4) already notes adoption into the NanoGPT speedrun. Independent repo evidence (README fetched 2026-12-13): **Record #38 — “Polar Express, replacement for Newton-Schulz”, 2.476 min, 29 Sep 2025, PR #134 (@varunneal)**, succeeding heuristic-coefficient tuning records. It entered the permanent stack listed in that README (“Polar Express implementation in Muon”, “NorMuon”, “Cautious Weight Decay w/ schedule tied to LR”).
- **NorMuon stacking (P20, Pillar 4):** *Not tested in P19* (predates it). Mechanistically composable (Derived): NorMuon = Muon orthogonalization **then** neuron-wise second-moment rescaling of the orthogonalized update; Polar Express is a drop-in replacement for the orthogonalization subroutine, so Polar+NorMuon requires no interface change. Modded-nanogpt lineage evidence (README): NorMuon entered at Record #41 (24 Oct 2025, 2.345 min) *after* Polar Express #38 and persisted alongside it — consistent with stacking, at speedrun-objective granularity only. Formal P19×P20 ablation at ≤1B does not exist in either primary read here; budget it as an open Stage-1 ablation (§8), watching for interaction via NorMuon's row-norm statistics seeing a slightly different (more converged) orthogonal factor.
- **ANVIL re-derived maps (B06 lineage):** current modded-nanogpt master (fetched 2026-12-13) no longer ships Polar tuples in `train_gpt.py`; README describes the reigning stack as “ANVIL optimizer: twin-rail (fast + slow) momentum, **re-derived orthogonalization maps**, cautious decay gated on the slow rail”, delivering Record #92 (39.914 s, 30 Aug 2026, with sampled softmax + n-gram table + CUDA graphs). Read: the speedrun re-optimized the maps for *its* objective (5-step wall-clock under bf16/FP8 constraints), superseding minimax-optimality as the selection criterion *for that benchmark*. For general LM pretraining this dossier's verdict stands; ANVIL's maps are a Track-1-specific artifact (bundled with sampled-softmax/hashed-table hacks) — do not import without the B06 dossier's separation of generalizable vs hack components.
- **Moonlight (P18):** orthogonal and complementary — Moonlight contributes WD + RMS-matched update scaling (`0.2√max(m,n)`-type) around *any* orthogonalizer; Polar changes only the orthogonalizer's internal maps. P19's WD=0.1 runs (Fig. 12) show Polar's edge survives WD.
- **Appendix J head-splitting (unused in main exps):** splitting `[WQ|WK|WV]`, `W_O` per head (`d×d/H`, aspect `α=H`) + Algorithm 3 at GPT-2-Small scale: final loss 3.59→3.55 when splitting (slight gain), Alg. 3 +0.01 (3.60/3.56), runtimes of all 12 runs “nearly identical”, `d=768` too small to benefit (§J.1). Deferred by authors; possible Stage-2 (≥2B, many heads) retest, not a Stage-1 default.
- **Other pillars:** no interaction with attention/KV-cache (Pillar 2), data (Pillar 3), or RL (Pillar 6) mechanisms; embedding/unembedding stay AdamW in all P19 runs (§4.2) — do not orthogonalize 1-D or embedding matrices.

## 8. Actionable Takeaways for Our Open-Source Build

- **Verdict:** **Adopt as Default Fundamental** — Polar Express (hard-coded Table A, steps=5) replaces NS5/Jordan quintics as the Stage-1 Muon orthogonalizer; keep Jordan and NS5 as ablation arms. Rationale: direct evidence at exactly 124M, zero state/FLOP cost, convergent-by-construction, one-file drop-in.
- **Implementation notes (from §3.4–3.5, verified):**
  1. Copy Implementation 1 verbatim (paper App. A / repo `polar_express.py`); **hard-code Table A raw tuples** — do NOT regenerate at import (repo cushion drift 0.02 vs paper 0.02407; safety-exemption semantics differ). If regenerating for a different `ℓ`, use Implementation 2 with `cushion=0.02407327424182761` and diff against Table A at `ℓ=10⁻³` as a unit test.
  2. Mind the safety trap: with the printed code, steps=5 uses safety-scaled rows 1–5 (row 8's exemption is irrelevant at steps≤7). Unit test: assert applied row 1 = (8.2051604140056, −22.901934987056, 16.46072491018) (Derived, §3.4).
  3. Keep the tall-matrix transpose (`X.mT` when `m>n`) and bf16 cast; keep normalization `/(‖·‖_F·1.01+1e-7)` exactly as printed.
  4. Single-GPU/4GB feasibility: pure PyTorch matmuls, no SVD/QR/inverse, no dependency beyond torch; transient Gram is short-side² bf16 (Derived, §5). Optionally drop `@torch.compile` for CUDA-graph-free eager runs, or keep compile with fixed shapes per matrix group.
- **Stage-1 ablation protocol (what P19 does not give us):** 124M, 1B tokens, identical Muon (β, WD, schedule per §4.2) × {Polar-5 (steps 5, ℓ=10⁻³), Polar-6, Jordan-5, NS5-5, Polar ℓ∈{10⁻²,10⁻⁴}} × LR {0.005, 0.01, 0.02} — mirroring Figs. 4/5/12; log val loss + step wall-time + a spectral-error probe on a fixed gradient matrix (Fig. 3 protocol) to detect `ℓ` mis-specification on our architecture. Extend winners to 10B only if 1B Δ>0.01 (P19's 10B Δ≈0.002 warns of washout).
- **Stacking tests (open, §7):** Polar×NorMuon (P20) at 124M — hypothesis: additive (subroutine swap); Polar×Moonlight scaling (P18) — no conflict expected. ANVIL maps: Track-1-specific, defer to B06 audit; do not adopt as general default.
- **Code links (verified fetches 2026-12-13):** paper repo https://github.com/NoahAmsel/PolarExpress (`research/pdfs/P19_polarexpress_repo.py`); training-code branch cited by paper: https://github.com/modichirag/GPT-opt/tree/polar (supplementary materials, Reproducibility statement p.11).
