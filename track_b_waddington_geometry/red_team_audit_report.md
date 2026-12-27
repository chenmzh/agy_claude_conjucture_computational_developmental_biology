# Track B Zero-Trust Independent Red-Team Audit Report (Stages 4–5)

- **Workspace:** `/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/`
- **Role:** Independent Zero-Trust Red-Team Auditor (zero shared code or imports from Explorer `scripts/`; `scripts/` and `raw_data/` left strictly untouched).
- **Standalone Verified Reproduction Script:** [`campaign/repro_scripts/reproduce_track_b_audited.py`](file:///home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/campaign/repro_scripts/reproduce_track_b_audited.py) (verified exit code `0`, output archived at [`audit/repro_verified_metrics.json`](file:///home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/audit/repro_verified_metrics.json)).
- **Audited Conjecture Catalog:** [`campaign/conjecture_catalog.md`](file:///home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/campaign/conjecture_catalog.md) & [`campaign/conjecture_catalog.json`](file:///home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/campaign/conjecture_catalog.json).

---

## 1. Executive Summary & Final Audited Funnel

Across all `10` deduplicated candidates (`12` raw leads), our independent from-scratch audit enforced all five programmatic hard gates (`conjecture_pipeline.py record-audit` + `build-catalog` with campaign-wide BH-FDR):

- **`5` `PROMOTED_CONJECTURE`**: `CAND-001` (`CONJ-001`), `CAND-002` (`CONJ-002`), `CAND-003` (`CONJ-003`, **hardened with a Red-Team Riemannian-invariant normalization fix and narrowed empirical scope**), `CAND-004` (`CONJ-004`), and `CAND-006` (`CONJ-005`).
- **`3` `CALIBRATION_REDISCOVERY`**: `CAND-008` (`CAL-001`, isometric control), `CAND-009` (`CAL-002`, local pitchfork/fold CSD control), and `CAND-010` (`CAL-003`, textbook numerical linear algebra matrix-inversion conditioning ceiling).
- **`2` `REJECTED` (Falsified)**: `CAND-005` (`REJ-001`, `log1p`-alone curl falsified under realistic scRNA-seq UMI shot noise) and `CAND-007` (`REJ-002`, LARRY separatrix variance inversion & *C. elegans* UMI-depletion explanation decisively falsified on 4 independent grounds).

| Cand ID | Catalog ID | Verdict | Novelty Tier | Primary $p$ / BH-FDR $q$ | Perm $p$ / BH-FDR $q$ | Decisive Red-Team Finding |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `CAND-001` | **`CONJ-001`** | `PROMOTED_CONJECTURE` | `PARTIAL_EXTENSION` | `0.0039` / `0.0049` | `9.99e-4` / `0.0012` | Exact law $R^2=0.99999998$, HHD rot $12.15\%$, EPR $144,799\times$; LARRY $8/8$ folds & Packer $7/7$ batches |
| `CAND-002` | **`CONJ-002`** | `PROMOTED_CONJECTURE` | `PARTIAL_EXTENSION` | `9.77e-4` / `0.0020` | `9.77e-4` / `0.0012` | Distinct from `CAND-001` ($\kappa\equiv 1$): quadratic + OOD exp conformal $\eta=0.487$ ($498\times$ collapse), EPR $>25,000\times$; MC SDE $10/10$ seeds |
| `CAND-003` | **`CONJ-003`** | `PROMOTED_CONJECTURE` *(Hardened)* | `PARTIAL_EXTENSION` | `0.0039` / `0.0049` | `9.99e-4` / `0.0012` | **Caught & fixed $1/\sqrt{\kappa}$ naive denominator bug** via exact $\eta_{\mathrm{Riem}}(\omega_{\mathrm{cov}})$; OOD $O(h^2)$ $4.10\times$; LARRY $8/8$ folds vs raw & $\pi/2$ swap; narrowed Pijuan-Sala/Packer claims |
| `CAND-004` | **`CONJ-004`** | `PROMOTED_CONJECTURE` | `NOVEL` | `1.00e-5` / `5.00e-5` | `N/A` | $N=40\to 80$ $0.36\%$ conv, $T=12$ invariant, Riem collapse $3,719\times$; orthogonal stochastic TPE true area `0.0084` ($16.3\times$ smaller) |
| `CAND-005` | **`REJ-001`** | **`REJECTED`** | `ARTIFACT_OR_FALSE` | `0.6289` / `0.6289` | `N/A` | Noise-free CME $63.1\times$, **but** 8-seed Gillespie + realistic UMI thinning (`15–30%`, NB `r=3`) shows $p=0.23\text{–}1.00$ & pullback failure ($p=0.68\text{–}0.90$) |
| `CAND-006` | **`CONJ-005`** | `PROMOTED_CONJECTURE` | `NOVEL` | `2.00e-7` / `2.00e-6` | `9.99e-4` / `0.0012` | Survived SDE + discrete 3-gene GRN + coupled $2\times$ `dt` (`0.134%`) + BOTH ghost & ghost+toggle traps (`ROC-AUC = 1.0000`) |
| `CAND-007` | **`REJ-002`** | **`REJECTED`** | `ARTIFACT_OR_FALSE` | `0.2438` / `0.2708` | `0.1968` / `0.1968` | **Falsified 4 ways:** 1:1 maturity matching (`rho=0.917, p=0.244`), kNN-hop compression (`ratio=1.026`), smooth logistic null (`p=0.197` 2D / `0.880` trans), *C. elegans* 500-UMI downsampling (`rho=0.666`) |
| `CAND-008` | **`CAL-001`** | `CALIBRATION_REDISCOVERY` | `KNOWN_REDISCOVERY` | `1.00e-4` | `N/A` | Isometric rotations verified (`eta = 3.98e-5`, HHD `1.06e-9`, LAP `1.6e-4`) |
| `CAND-009` | **`CAL-002`** | `CALIBRATION_REDISCOVERY` | `KNOWN_REDISCOVERY` | `0.0039` | `N/A` | Local pitchfork (`5.14x / 1.56x`) and fold (`5.17x / 4.11x`) CSD verified |
| `CAND-010` | **`CAL-003`** | `CALIBRATION_REDISCOVERY` | `KNOWN_REDISCOVERY` | `5.00e-4` | `N/A` | Textbook matrix-inversion condition-number error bound (`k1: 0.052 -> k324: 0.185`); Packer $\kappa_{\mathrm{p90}}=363$ inj `AUC=0.116` |

---

## 2. Critical Red-Team Attack #1: Metric-Pullback Specificity, Scrambled-Frame Nulls & Discovery of the $1/\sqrt{\kappa}$ Denominator Bug (`CAND-003`, `CAND-001`, `CAND-010`)

Scripts: [`audit/attack1_empirical_pullback_specificity.py`](file:///home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/audit/attack1_empirical_pullback_specificity.py), [`audit/attack1b_deep_pullback_and_loose_ends.py`](file:///home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/audit/attack1b_deep_pullback_and_loose_ends.py), [`audit/attack1c_riemannian_norm_and_larry.py`](file:///home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/audit/attack1c_riemannian_norm_and_larry.py).

### 2.1 Major Mathematical Catch: The $1/\sqrt{\kappa}$ Non-Covariant Denominator Flaw
During our non-circular synthetic ground-truth injection test on real Packer Spectral coordinates (`attack1b`), we noticed that applying $G^{-1}$ crushed **both** equilibrium ($F_{\mathrm{eq}}$: `0.958 -> 0.232`) **and** genuine rotational ($F_{\mathrm{rot}}$: `0.955 -> 0.222`) vector fields identically (`ROC-AUC = 0.226`). Tracing this analytically uncovered an exact differential-geometry flaw in how the Explorer evaluated pulled-back 1-forms $\omega = G^{-1}\tilde{F}$:

Under a linear stretch $y_1 = x_1, y_2 = \alpha x_2$ ($\kappa = \alpha^2$) acting on a genuinely rotational flow $F(x) = -\nabla_x V(x) + \Omega(-x_2, x_1)$, the coordinate 2-form $d\omega = (\partial_1 \omega_2 - \partial_2 \omega_1)\,dy_1\wedge dy_2$ scales as $\mathrm{curl}_x(F)/\alpha$, whereas the Euclidean coordinate Jacobian $\nabla_y \omega$ has $\partial_1 \omega_1 = O(1)$ alongside $\partial_2 \omega_2 = O(1/\alpha^2)$. Thus the Explorer's naive Euclidean ratio $\eta_{\mathrm{Euc}}(\omega) = \|\partial_1\omega_2 - \partial_2\omega_1\|_2 / \|\nabla_y\omega\|_F$ **divides a covariant 2-form by a non-covariant Euclidean norm**, crushing genuine rotational curl as $\sim 1/\sqrt{\kappa}$!

Replacing the denominator with the exact coordinate-invariant Riemannian curl ratio
$$\eta_{\mathrm{Riem}}(\omega) = \frac{\|\sqrt{\det G}\,(\partial_1\omega_2 - \partial_2\omega_1)\|_{L^2}}{\|G^{1/2}(\nabla_y \omega) G^{1/2}\|_F}$$
fixes this completely (`attack1c_summary.json`):

| $\kappa = \alpha^2$ | $\Omega=0$ Raw Euc | $\Omega=0$ Naive PB | $\Omega=0$ Riem PB | $\Omega=1$ Raw Euc | $\Omega=1$ **Naive PB (Bug!)** | $\Omega=1$ **Riem PB (Exact!)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `0.0000` | `7.57e-16` | `7.57e-16` | `0.4171` | `0.4171` | **`0.4171`** |
| `4` | `0.2849` | `4.34e-16` | `7.57e-16` | `0.3534` | `0.2481` (-41%) | **`0.4171`** (100.0%) |
| `16` | `0.5964` | `2.21e-16` | `7.57e-16` | `0.5218` | `0.1279` (-69%) | **`0.4171`** (100.0%) |
| `64` | `0.8420` | `1.11e-16` | `7.57e-16` | `0.7666` | `0.0643` (-85%) | **`0.4171`** (100.0%) |
| `256` | `0.9533` | `5.55e-17` | `7.57e-16` | `0.9219` | **`0.0322` (-92.3%!)** | **`0.4171` (100.0%!)** |

### 2.2 Empirical Atlas Re-Evaluation Under True Riemannian Norm $\eta_{\mathrm{Riem}}(\omega)$ & Norm-Matched Nulls
Using strictly **non-circular PCA-space transition pushforward**, norm-matched **$\pi/2$ axis-swap** (identical eigenvalues and spatial smoothness, orthogonal stretch axes), **1,000-perm cell-shuffle**, and **non-circular synthetic injection** ($24$ paired $F_{\mathrm{eq}}$ vs $F_{\mathrm{rot}}$ trials):

| Real Empirical Atlas | Replicate Unit | $\kappa_{\mathrm{med}}$ ($\mathrm{p90}$) | Raw Euc | Naive PB | **True Riem PB** | $\pi/2$ Swap (Riem) | Replicate $p$ (Raw / Swap) | Shuffle Null $p$ | Synthetic Inj. $F_{\mathrm{eq}}$ Suppr. / AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LARRY Warped Real Clones** (`4,593` Day 2→4→6) | $K=8$ disjoint clone folds | `8.97` | `0.8861` *(native `0.608`)* | `0.4267` *(over-damped!)* | **`0.6875`** | `0.9863` | **`0.00391` (8/8) / `0.00391` (8/8)** | **`0.000999`** | PASS (all 5 nulls pass!) |
| **Packer 2019 *C. elegans* Spectral** | $N=7$ batches | `46.7` (`362.8`) | `0.9351` *(PCA-2 `0.495`)* | `0.1802` | `0.2627` | `0.5553` (`batch 0.844`) | **`0.00781` (7/7) / `0.00781` (7/7)** | `0.673` *(fail at $\kappa>100$)* | `2.70×` ($p=6.0\times 10^{-8}$) / **AUC `0.116`** (1D folding destroys 2D curl!) |
| **Pijuan-Sala 2019 Native UMAP** (`PCA-10 -> UMAP`) | $N=16$ embryos ($\ge 12$ cells) | `2.14` (`3.99`) | `0.7086` | `0.6654` | **`0.7076`** | `0.7835` | `0.647` (9/16) / `0.281` (11/16) | `0.782` | `1.17×` ($p=1.2\times 10^{-5}$) / AUC `0.998 -> 0.753` |
| **Pijuan-Sala UMAP-Native kNN Flow** *(anti-test!)* | $N=16$ embryos | `2.14` | `0.4916` | `0.5865` *(worse!)* | — | `0.7715` | `0.997` (3/16) | `0.571` | **Proves pullback must NOT be applied to embedding-native kNN gradients!** |

### 2.3 Independent OOD Exp-Trig Warp & Noise-Linear Itô Verification
On an independent unseen asymmetric potential + unseen exponential-trigonometric warp $\Phi(x) = (x_1 + 0.45\sin(0.6 x_2)e^{0.15 x_1}, 2.4 x_2 + 0.35\cos(0.5 x_1))$:
- Deterministic pullback $G^{-1}\tilde{F}$ leaves an exact noise-linear Itô-curvature residual across $D \in [0, 0.30]$ (**$R^2 = 0.99999985$**).
- Full Covariant Thermodynamic Pullback $\omega_{\mathrm{cov}} = G^{-1}(\tilde{F} - D\,\mathrm{div}\,G)$ evaluated with $\eta_{\mathrm{Riem}}$ shows exact $O(h^2)$ convergence under $2\times$ grid refinement (`61 -> 121`: `0.000212 -> 0.0000517`, ratio **`4.10×`**) while preserving genuine $\Omega = 0.8$ curl (`0.4094`).

**Audit Decision for `CAND-003`:** **PROMOTED (`CONJ-003`, `PARTIAL_EXTENSION`)** *strictly in its Red-Team-hardened form* requiring $\eta_{\mathrm{Riem}}(\omega_{\mathrm{cov}})$ and explicitly documenting the Pijuan-Sala mild-$\kappa$ null, UMAP-native kNN flow failure, and Packer $\kappa>100$ 1D-folding rotational breakdown as failure boundaries.

---

## 3. Critical Red-Team Attack #2: Four-Pillar Falsification of `CAND-007` (LARRY Separatrix Variance Inversion & *C. elegans* EWS)

Scripts: [`audit/attack2_larry_and_celegans_confounders.py`](file:///home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/audit/attack2_larry_and_celegans_confounders.py), [`audit/attack1c_riemannian_norm_and_larry.py`](file:///home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/audit/attack1c_riemannian_norm_and_larry.py).

We independently reconstructed all `976` Day 2 `Undifferentiated` clones with Day 4/6 Neutrophil or Monocyte descendants (`157` Bipotent, `428` Neutrophil, `391` Monocyte) and the Explorer's `n = 718` split-eligible subset (`n_d46_nm >= 2`: `157` Bipotent, `287` Neut, `274` Mono), matching the Explorer's baseline $\rho_{\mathrm{sep}} = 0.6737$ (`Bipotent 0.1155`, `Neut 0.2091`, `Mono 0.1339`). Four independent confounder attacks **decisively falsified** the claimed dynamical separatrix-squeezing / CSD inversion:

1. **Exact 1:1 Maturity Matching Destroys the Effect (`rho = 0.9165, p = 0.244`):**
   - Unconditional Day 2 `Undifferentiated` variance narrows `7.7×` along the SPRING maturity axis (`mat_bin 0: lam_max = 0.416 -> mat_bin 4: lam_max = 0.054`). Unipotent clones span a much broader longitudinal maturity range (`mat_proj std`: Neut `0.435`, Mono `0.373` vs Bipotent `0.322`).
   - Matching each of the `157` Bipotent clones 1:1 to its nearest Neutrophil and Monocyte clone on `mat_proj` (`med dist = 0.004` SD) collapses Neutrophil $\lambda_{\max}$ from `0.2288` to `0.1202` (`Bipotent 0.1155`, `Mono 0.1320`) → **`rho = 0.9165`, 1,000-perm `p = 0.2438`**!
2. **SPRING Coordinate-Compression Artifact Eliminated by Scale-Invariant Geodesic Distance (`ratio = 1.0263`):**
   - Bipotent clones sit in significantly denser/more compressed SPRING neighborhoods (`median r30 = 0.01759` vs Mono `0.01916`, Neut `0.02021`; Mann-Whitney **`p = 4.43e-5`**).
   - Measuring clone spread with scale-invariant **unweighted kNN-hop geodesic distance** (pure graph topology) completely eliminates the inversion: `Bipotent = 7.058 hops` vs `Neut = 6.698`, `Mono = 7.057` → **`ratio = 1.0263`** (bipotent is 2.6% *wider*).
3. **Future-Fate Boundary-Conditioning (Berkson Selection) Null Reproduces the Exact Inversion Without Squeezing (`p = 0.197` 2D, `p = 0.880` Transverse):**
   - The Explorer's global label-permutation test destroyed spatial Neut-vs-Mono segregation — testing the wrong null!
   - Fitting a trivial **smooth linear logistic fate map** $P(\text{Neut}\mid x, y) = \sigma(\beta_0 + \beta_1 x + \beta_2 y)$ to the real Day 2 coordinates with Beta-Binomial dispersion ($\phi = 0.364$) calibrated to match the exact `21.9%` bipotent rate on `n = 718` eligible clones (and using each clone's real Day 4/6 descendant count `n_d46_nm`, which itself differs wildly between Bipotent median `10` vs Unipotent `2–3`, MW **`p = 1.23e-40`**!) yields:
     - Simulated 2D $\rho_{\mathrm{sep}}$ median **`0.743`** (90% CI `[0.619, 0.884]`) vs real `0.674` (**`p = 0.176–0.197`**, non-significant!).
     - Simulated transverse $\rho_{\mathrm{trans}}$ median **`0.570`** (90% CI `[0.458, 0.710]`) vs real `0.666` (**`p = 0.880`** — real LARRY is actually *wider* than trivial smooth-gradient boundary conditioning!).
4. **Replicate Failure in LARRY & Falsification of *C. elegans* UMI-Depletion Claim:**
   - All Day 2 LARRY cells come from `Well == 0` only (no multi-well Day 2 replication). Across the 7 Day-2 libraries with $\ge 5$ clones/fate, **0/7** are individually significant (`p = 0.054–0.451`), and the largest library (`LSK_d2_2`, `n = 214`) reverses to **`rho = 1.0286` (`p = 0.451`)**.
   - In `raw_data/packer19_small.h5ad` (`6,188` cells, $N=7$ batches), **exact multinomial UMI downsampling of 100% of cells to identical 500 UMIs/cell** leaves `Spearman(time, lam_max) = 0.750` ($p = 8.9 \times 10^{-8}$), `Spearman(time, I_C) = 0.666` ($p = 6.85 \times 10^{-6}$), and `Spearman(orig_umi, I_C) = -0.720` ($p = 4.95 \times 10^{-7}$) completely unchanged! Within single terminal neuron types (`n = 24`), late/early $\lambda_{\max}$ ratio is only `1.157`. Thus the pooled post-commitment rise reflects **28-subtype lineage diversification**, NOT UMI-depletion technical dropout!

**Audit Decision for `CAND-007`:** **DECISIVELY `REJECTED` (`REJ-002`, Fails Gates 1, 2, 3, 5 = `ARTIFACT_OR_FALSE`)**.

---

## 4. Critical Red-Team Attack #3: Mathematical, Realistic-Noise & Trap Audits (`CAND-001`, `CAND-002`, `CAND-004`, `CAND-005`, `CAND-006`, `CAND-008`, `CAND-009`, `CAND-010`)

Script: [`audit/attack3_theory_and_models_audit.py`](file:///home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/audit/attack3_theory_and_models_audit.py).

- **`CAND-001` (`CONJ-001`, PROMOTED):** Independently proved algebraically and verified numerically ($R^2 = 0.99999998$, max error $6.16 \times 10^{-5}$, HHD rot $12.15\%$ at $\kappa=16$, spurious EPR $144,799\times$ at $\kappa=9$, universal saturation $\eta_{\mathrm{Euc}} \to 1$).
- **`CAND-002` (`CONJ-002`, PROMOTED):** Genuinely distinct from `CAND-001` ($\kappa \equiv 1.00000000$ everywhere where `CAND-001` predicts zero!). Verified on both quadratic ($w = z + c z^2$: $\eta = 0.251$, `800×` collapse, EPR `41,512×`) and an unseen OOD exponential conformal map ($w = (e^{c z}-1)/c$: $\eta = 0.487$, `498×` collapse, EPR `25,253×`, formula error $4.78 \times 10^{-4}$), PLUS orthogonal 10-seed stochastic Langevin SDE Monte Carlo (`10/10` seeds reduced, Wilcoxon & exact 1,024-perm sign-flip $p = 0.000977$). Added explicit $d \ge 3$ Liouville/non-harmonicity failure boundary.
- **`CAND-004` (`CONJ-004`, PROMOTED, `NOVEL`):** Independent L-BFGS-B Freidlin–Wentzell minimizer confirmed Euclidean phantom loop area `0.1363` (`N=40`) vs `0.1368` (`N=80`, `0.36%` shift), Riemannian collapse **`3,719×`** to `3.68e-5`, persistence at `2×` travel time `T=12` (`0.0910` vs `0.000260`, `350×`), unseen OOD `tanh/sin` warp (`1,431×` collapse), and 100% genuine $\omega=1.2$ preservation (`0.447`). Orthogonal stochastic reactive Transition-Path Ensemble (`96` fwd / `88` rev paths pushed through $\alpha=3$) yielded true warped loop area **`0.0084`** (`16.3×` smaller than Euclidean LAP's phantom `0.1368`).
- **`CAND-005` (`REJ-001`, `REJECTED`):** While exact Kolmogorov detailed-balance CME (`cycle error 2.78e-16`) shows `63.1×` analytical `log1p` curl inflation (`0.00377 -> 0.23817`), independent 8-seed Gillespie SSA + realistic scRNA-seq UMI thinning completely fails: `p_cap=1.0` (`p=0.231`, pullback `p=0.680`), Binomial `p_cap=0.30` (`raw 0.280 vs log1p 0.265, p=0.629`, pullback `p=0.902`), NB `r=3, p=0.20` (`raw 0.242 vs log1p 0.151, p=1.000`). Rejected for failing Gates 1, 2, 3 in practical scRNA-seq regimes and being a trivial diagonal special case of `CAND-001` in the noise-free limit.
- **`CAND-006` (`CONJ-005`, PROMOTED, `NOVEL`):** Independently implemented smooth 2D dual-saddle global flip (uniformly hyperbolic $\lambda_{\max}(J) = -9.96$ across $\mu \in [-1, +1]$) and discrete Gillespie 3-gene GRN (`Pluri -> Mutual Toggle`) with 20-gene UMI-thinned $I_C$. Coupled-Brownian $2\times$ `dt` convergence (`0.015 -> 0.0075`, $n=2000$) yielded **`0.134%`** shift. Parameter-free $\Delta_{\mathrm{EWS\text{-}fate}}$ achieved **`ROC-AUC = 1.0000`** (MW $p = 2.00 \times 10^{-7}$, 1,000-perm $p = 0.000999$) across ALL topologies including **two adversarial Red-Team traps**: pure `saddle_node_ghost` (`Delta = -4.19`) AND hybrid `ghost + downstream 50/50 toggle` (`split = 0.510`, `Delta = -3.37`) vs Global Flips (`Delta = +2.46 to +2.74`).
- **`CAND-008`, `CAND-009`, `CAND-010` (`CAL-001..003`, `CALIBRATION_REDISCOVERY`):** All three verified quantitatively from scratch and honestly routed to `KNOWN_REDISCOVERY` (`CAND-010` proven to be textbook condition-number perturbation scaling even under zero-error exact $G^{-1}$ with 3% observation noise: `k1: 0.052 -> k324: 0.185`).

---

## 5. Gate 5 Targeted Literature Novelty Verification

| Candidate | Closest Prior Art (Verified via Web Search) | Novelty Distinction & Tier |
| :--- | :--- | :--- |
| `CAND-001` | Graham (1977, *Z. Phys. B*); Ding, Tu & Xing (2020, *Phys. Rev. Res.*); Landsittel, Phillips & Mani (Dec 2026, `arXiv:2612.12288`); Chari & Pachter (2023, *PLoS Comput. Biol.*); Su et al. (2024, *JCIM*); Zhu et al. (2024, *PNAS*) | **`PARTIAL_EXTENSION`** — Exact closed-form $\eta_{\mathrm{Euc}}(\kappa)$ scaling/saturation law & $>10^5\times$ spurious EPR quantification for scRNA-seq embeddings. |
| `CAND-002` | Classical identity $\nabla\times(\lambda\nabla V)=\nabla\lambda\times\nabla V$; 2D holomorphic harmonicity | **`PARTIAL_EXTENSION`** — Refutes assumption that angle-preserving ($\kappa\equiv 1$) embeddings preserve zero curl/EPR; proves $>25,000\times$ spurious EPR + exact 2D scalar pullback simplification. |
| `CAND-003` | Graham (1977); Grabert, Graham & Green (1980); Ding et al. (2020, 2022); Landsittel et al. (2026) | **`PARTIAL_EXTENSION`** — Operationalizes covariant Fokker–Planck divergence pullback + **novel Riemannian-invariant curl norm $\eta_{\mathrm{Riem}}$** fixing the $1/\sqrt{\kappa}$ genuine-curl attenuation bug, validated on warped real LARRY clones. |
| `CAND-004` | Freidlin & Wentzell (1998); Heymann & Vanden-Eijnden (2008, gMAM); Qiu et al. (2022, *Cell*, Dynamo); Zhu et al. (2024, *PNAS*) | **`NOVEL`** — First quantitative proof & orthogonal TPE demonstration that Euclidean LAPs in distorted embeddings fabricate large spurious hysteresis loops on strictly reversible landscapes. |
| `CAND-006` | Rand et al. (2021, *PNAS*); Sáez, Briscoe & Rand (2022, *Interface Focus*); Fontaine et al. (Aug 2026, *PLoS Biol.*); Mojtahedi et al. (2016); Bury et al. (2021); Freedman et al. (2023); FateNet (2024); Kuehn et al. (2015) | **`NOVEL`** — Proves structural local CSD/$I_C$ blindness across developmental heteroclinic binary flips and introduces parameter-free, ghost-resistant clonal-transcriptomic classifier $\Delta_{\mathrm{EWS\text{-}fate}}$. |
| `CAND-008/009/010` | Euclidean $O(n)$ invariance; Scheffer (2009) & Mojtahedi (2016) CSD; Golub & Van Loan matrix conditioning | **`KNOWN_REDISCOVERY`** → routed to `CALIBRATION_REDISCOVERY`. |
| `CAND-005/007` | Diagonal special case of `CAND-001` (fails UMI noise); Weinreb (2020) LARRY / Berkson boundary-selection bias | **`ARTIFACT_OR_FALSE`** → `REJECTED`. |
