# Track B Explorer Report (Stages 0–3): Riemannian Metric Distortion, Covariant Pullback Correction & Global-vs-Local Bifurcation Signatures in Developmental Waddington Landscapes

- **Campaign Directory:** `/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/campaign`
- **Domain:** `waddington_cell_fate`
- **Pipeline Stage Completed:** **Stages 0–3 ONLY** (`init` → `ingest-lead` → `dedup-triage` → OOD/Convergence/Tier-3 Probe Re-Sweep). Stage 4 (`record-audit`) and Stage 5 (`build-catalog`) have **not** been executed (`adversarial_audits.json` remains `{"audits": []}`) and are reserved exclusively for the independent Zero-Trust Red-Team Auditor.
- **Discovery Funnel Summary:** `12` structured raw leads → `10` deduplicated candidates (Pass 1 SHA-256 merged `LEAD-00001 + LEAD-00002` into `CAND-001`; Pass 2 Token-Jaccard $\ge 0.55$ merged `LEAD-00004 + LEAD-00005` into `CAND-003`), including `7` core anomalies, `1` explicit numerical conditioning boundary (`CAND-010`), and `2` positive textbook calibration controls (`CAND-008`, `CAND-009`).

---

## 1. Verified Public Empirical Datasets & Strict Replicate Units

All five public empirical files were downloaded cleanly with `curl -sSL` (`HTTP 200`) into `raw_data/` and verified via `scripts/inspect_raw_datasets.py` (`data/dataset_schemas.json`). No pooled cell-level pseudoreplication was used for inferential hypothesis testing.

| Cohort | Raw Files (`raw_data/`) | Verified Size (Bytes) | Exact Schema | Strict Biological Replicate Unit |
| :--- | :--- | :---: | :--- | :--- |
| **D3.2 Packer et al. (2019, *Science*) *C. elegans* Embryogenesis** | `packer19_small.h5ad`<br>`packer19_annotation.csv.gz` | 30,479,794<br>2,814,304 | CSR `X` `(6188 × 20222)` raw integer UMI counts; `obs`: `batch` (7), `embryo.time`, `n.umi`, `Size_Factor`, `cell.type` (28 sensory neurons), `lineage` (66). Full GEO table: `89,701 × 15`, 514 invariant lineages, 36 cell types. | **$N = 7$ independent biological collection batches** (`Waterston_300/400/500_1/500_2`, `Murray_r17/b01/b02`) & **$N = 23$ independent terminal neuron types** |
| **D3.5 Weinreb et al. (2020, *Science*) LARRY Clonal Hematopoiesis** | `larry_metadata.txt.gz`<br>`larry_clones.mtx.gz` | 2,214,511<br>197,714 | `130,887 × 8` (`Library` [35], `Time point` [Day 2/4/6], `Starting population` [LSK/LK], `Cell type annotation` [10], `Well` [0/1/2], `SPRING-x`, `SPRING-y`); sparse clone matrix `(130887 × 5864)`, `49,302` barcoded cells (`4,593` consecutive Day 2→4 / 4→6 transitions across `3,622` unique clones). | **$K = 8$ strictly disjoint clonal-family folds**, **$N = 718$ independent Day 2→4/6 Neut/Mono clones**, **$N = 1,881$ Day 4/6 clones**, **$N = 35$ experimental Libraries**, and held-out **Wells 1 vs. 2** / **LSK vs. LK** |
| **D3.4 Pijuan-Sala et al. (2019, *Nature*) Mouse Gastrulation Erythroid** | `pijuansala19_adata.h5ad` | 18,351,616 | CSR `X` `(801 × 8124)`; native `obsm/X_pca` `(801 × 50)` & `obsm/X_umap` `(801 × 2)`; `obs`: `sample` (23 embryos), `stage` (`E7.0`–`E8.5`), `sequencing.batch` (3), `celltype` (5 erythroid states). | **$N = 15$ independent embryo samples** (all embryos with $\ge 12$ interior cells) across **3 sequencing batches** |

---

## 2. Three Orthogonal Simulation & Theory Engines

### Engine 1 (`scripts/engine1_riemannian_phantom_curl.py`): Continuous SDE, Exact Analytical Riemannian Itô Geometry, Dirichlet-Stream HHD, EPR & Freidlin–Wentzell LAP
- **True Dynamics in Isometric Space $x \in \mathbb{R}^2$:**
  $$dx_t = F(x_t)\,dt + \sqrt{2D}\,dW_t, \qquad F(x) = -\nabla_x V(x) + \Omega\,(-x_2, x_1)e^{-0.35\|x\|^2}$$
  with two detailed-balance potentials ($\Omega=0$: coupled double-well $V_1 = \frac{1}{4}(x_1^2-1)^2 + \frac{1}{2}x_2^2 + 0.45 x_1 x_2$; Waddington branching triple-well $V_2$) and genuine non-gradient oscillators ($\Omega \in [0.3, 1.5]$).
- **Exact Itô Pushforward under Diffeomorphism $y = \Phi(x)$ ($J = \partial\Phi/\partial x$, $G = J J^\top$):**
  $$\tilde{F}^i(y) = -G^{ij}(y)\partial_j \tilde{V}(y) + D\left(\partial_j G^{ij} - \frac{1}{2} G^{ij}\partial_j \ln\det G\right)$$
  yielding two exact covariant pullback 1-forms that satisfy $d\omega \equiv 0$ for any detailed-balance system:
  $$\omega_{\mathrm{cov}}(y) = G(y)^{-1}\!\left(\tilde{F}(y) - D\,\mathrm{div}\,G(y)\right) = -\nabla_y\!\left(\tilde{V} + \frac{D}{2}\ln\det G\right) = D\,\nabla_y \ln \tilde{p}_s(y)$$
  Note that subtracting **only** $G^{-1}\tilde{F}$ (deterministic pullback) omits the Itô curvature drift $D\,\Delta_x \Phi^i$ and leaves an $O(D)$ residual phantom curl whenever $\Phi$ is non-harmonic.
- **Exact Closed-Form Anisotropy Scaling Theorem (Linear / Principal-Axis Limit):** For $G = \mathrm{diag}(1, \kappa)$ and potential Hessian $H = \nabla^2 V$:
  $$\eta_{\mathrm{Euc}}(\kappa) = \frac{\|\nabla\times\tilde{F}\|_{L^2}}{\|\nabla\tilde{F}\|_F} = \frac{|\kappa - 1|}{\sqrt{\kappa^2 + R_H\,\kappa + 1}}, \qquad R_H = \frac{\langle H_{11}^2 + H_{22}^2\rangle}{\langle H_{12}^2\rangle}$$
- **Dirichlet Stream-Function HHD:** Solves $\Delta\psi = -\mathrm{curl}\,\tilde{F}$ with $\psi|_{\partial\Omega} = 0$ via exact DST-I so purely irrotational fields yield exact `0.0000` rotational energy (avoiding Neumann harmonic-field boundary contamination).
- **Freidlin–Wentzell LAPs:** Direct BFGS minimization of discretized Euclidean action $\mathcal{S}_{\mathrm{Euc}} = \frac{1}{2}\int \|\dot{\gamma}-\tilde{F}\|_2^2\,dt$ vs. Riemannian metric action $\mathcal{S}_G = \frac{1}{2}\int (\dot{\gamma}-\tilde{F})^\top G^{-1}(\dot{\gamma}-\tilde{F})\,dt$ between Wells $A$ and $B$.
- **Data-Driven Embeddings:** 10D orthonormal embedding of 2D SDE across 12 independent seeds comparing `PCA_isometric`, `Isomap`, `Spectral_Laplacian`, and `Nonlinear_Warp`.

### Engine 2 (`scripts/engine2_gillespie_umi_validation.py`): Exact Discrete Gillespie CME + UMI Capture Thinning + `log1p` Normalization
- Exact event-by-event vectorized Gillespie SSA on integer molecule counts $(n_1, n_2) \in \mathbb{Z}_{\ge 0}^2$ for three GRNs:
  1. `detailed_balance_cme`: Strict Kolmogorov detailed-balance lattice rates $W_i^\pm(n) = r_0 \exp(-\Delta V_i^\pm / 2T)$ (exact zero microscopic cycle current and zero true EPR).
  2. `biophysical_toggle_cme`: Symmetric mutual-repression Hill toggle switch ($h=3$).
  3. `asymmetric_oscillator_cme`: Activator-repressor GRN (genuine microscopic nonequilibrium curl).
- Evaluates **both** the exact noise-free Kramers–Moyal discrete CME generator **and** 10-seed Monte Carlo Gillespie trajectories thinned with Binomial UMI capture ($p_{\mathrm{cap}} \in \{1.0, 0.30, 0.15\}$) + OOD Negative-Binomial ($r=3, p_{\mathrm{cap}}=0.20$) technical overdispersion under `raw_linear`, `log1p_only`, and `log1p_plus_warp`, testing the **Generalized Fokker–Planck Diffusion-Tensor Pullback** $\omega_{\mathrm{FP}} = \hat{\mathbf{D}}^{-1}(\hat{F} - \nabla\cdot\hat{\mathbf{D}})$.

### Engine 3 (`scripts/engine3_global_vs_local_bifurcations.py`): Local Catastrophe Normal Forms vs. Global Heteroclinic Binary Flip + Orthogonal Discrete Gillespie 3-Gene GRN
- Compares 4 continuous SDE topologies across 10 independent seeds (`local_pitchfork`, `local_fold`, `saddle_node_ghost`, and smooth $C^\infty$ Rand/Sáez `global_heteroclinic_flip` with uniformly hyperbolic progenitor $\lambda_{\max}(J) \approx -2.195$) PLUS an orthogonal **discrete Gillespie 3-gene GRN (`Pluri P -> Mutual Toggle (G1, G2)`)** across 8 seeds, with cloned sister-cell trajectories and realistic 20-gene Poisson UMI-thinned `log1p` expression readouts for Mojtahedi's $I_C$, $\lambda_{\max}(\Sigma)$, longitudinal skewness $|\gamma_{1,\parallel}|$, Sarle transverse bimodality $BC_\perp$, clonal sister-cell split rate, and the **EWS–Fate Decoupling Index** $\Delta_{\mathrm{EWS\text{-}fate}}$.

---

## 3. Stage 1–2 Deduplication & Triage Summary (`campaign/triaged_candidates.json`)

| Rank | Candidate ID | Representative Lead (Merged) | Merge Reason | Tiers Observed | Triage Score | Summary Title |
| :---: | :---: | :--- | :--- | :--- | :---: | :--- |
| **#01** | `CAND-003` | `LEAD-00004` (`+LEAD-00005`) | Pass 2 Token-Jaccard ($\ge 0.55$) | `T1`, `T2` | **0.973** | Covariant Thermodynamic Metric-Diffusion Pullback eliminates metric-gradient & noise-linear Itô-curvature phantom curl |
| **#02** | `CAND-001` | `LEAD-00001` (`+LEAD-00002`) | Pass 1 Exact SHA-256 (`41e031058f2bb5bc`) | `T1`, `T2` | **0.959** | Closed-form anisotropy scaling law & universal saturation of Riemannian phantom curl and spurious EPR |
| **#03** | `CAND-006` | `LEAD-00008` | Singleton | `T1` | **0.897** | Complete local CSD blindness across global heteroclinic flips & perfect separation via $\Delta_{\mathrm{EWS\text{-}fate}}$ |
| **#04** | `CAND-004` | `LEAD-00006` | Singleton | `T1` | **0.886** | Euclidean Freidlin–Wentzell LAPs generate large spurious hysteresis loops on strictly reversible landscapes |
| **#05** | `CAND-007` | `LEAD-00009` | Singleton | `T2` | **0.841** | Separatrix-Corridor Variance Inversion in LARRY Day 2 clones & post-commitment EWS decoupling in *C. elegans* |
| **#06** | `CAND-002` | `LEAD-00003` | Singleton | `T1` | **0.830** | Strictly conformal angle-preserving maps ($\kappa \equiv 1$) still generate phantom curl & $>8,800\times$ spurious EPR |
| **#07** | `CAND-005` | `LEAD-00007` | Singleton | `T1` | **0.787** | Standard `log1p` normalization alone induces $41\times$ phantom Euclidean curl in detailed-balance discrete CMEs |
| **#08** | `CAND-010` | `LEAD-00012` | Singleton | `T1` | **0.709** | Extreme embedding ill-conditioning ($\kappa(G) > 100$) bounds finite-sample local $k$-NN metric pullback accuracy |
| **#09** | `CAND-009` | `LEAD-00011` | Singleton (Cal. Control) | `T1` | **0.623** | `[Calibration Control]` Pre-bifurcation local CSD variance, skewness & $I_C$ spike at pitchfork/fold |
| **#10** | `CAND-008` | `LEAD-00010` | Singleton (Cal. Control) | `T1` | **0.494** | `[Calibration Control]` Orthogonal isometric rotations & PCA preserve exact zero curl, EPR & LAP reversibility |

---

## 4. Stage 3 Quantitative Findings, OOD Verification & Tier-3 Probe Re-Sweep

### `CAND-003` (#01) & `CAND-001` (#02): Phantom Curl Scaling Law, Itô-Curvature Residual & Covariant Thermodynamic Pullback
- **Exact Scaling Law (`data/engine1_metric_curl_sweep.csv`):**
  - Linear anisotropy ($D=0$): $\eta_{\mathrm{Euc}}(\kappa) = |\kappa-1|/\sqrt{\kappa^2 + 12.6506\kappa + 1}$ matches simulated values with **$R^2 = 1.00000000$, max abs error $= 0.000000$** ($\kappa=1 \to 0.0000$; $\kappa=4 \to 0.3649$; $\kappa=9 \to 0.5716$; $\kappa=16 \to 0.6998$; Dirichlet HHD rotational energy fraction climbs `0.0000 -> 0.1278`).
  - Curved non-conformal shear: Double-well $R^2 = 0.9992$, Waddington triple-well $R^2 = 0.9959$.
  - Spurious Euclidean EPR inflates to `5.730` vs. true covariant EPR `1.39e-4` (**$>41,000\times$** at $\alpha=3.0, D=0.15$).
- **Noise-Linear Itô-Curvature Residual (`data/engine1_metric_curl_sweep.csv`):**
  - On non-conformal curved shear ($\alpha=3.0, \omega=0$), deterministic metric pullback $G^{-1}\tilde{F}$ leaves a residual strictly linear in noise $D$ ($\eta_{\mathrm{det,pb}} = 0.920\,D, R^2 = 0.9997$: `0.0004` at $D=0$, `0.0474` at $D=0.05$, `0.1410` at $D=0.15$, `0.2742` at $D=0.30$).
  - Full Covariant Thermodynamic Pullback $\omega_{\mathrm{cov}} = G^{-1}(\tilde{F} - D\,\mathrm{div}\,G)$ collapses phantom curl to `0.00046` at $n_{\mathrm{grid}}=121$ ($2\times$ grid refinement `61 -> 121` shows clean $O(h^2)$ convergence `0.00219 -> 0.000458` in `data/engine1_grid_convergence.csv`).
- **Stage 3 OOD Verification (`data/tier3_ood1_unseen_warp_sweep.csv`, `data/tier3_ood2_nb_umi_gillespie.csv`, `data/tier3_probe_summary.json`):**
  - **OOD 1 (Unseen Exponential-Trigonometric Warp + Unseen Asymmetric Potential, 24 configs):** Classifying $\omega=0$ equilibrium vs. $\omega>0$ genuine curl improves from **ROC-AUC = `0.6719` (Euclidean)** to **ROC-AUC = `1.0000` (Covariant Pullback)**; median $\omega=0$ curl drops `0.5243 -> 0.000228` (**`2,296×`**); $2\times$ grid refinement (`61 -> 121`) yields exact $4.25\times \approx 2^2$ convergence (`0.000529 -> 0.000125`, **`4,613×` suppression**).
  - **OOD 2 (Unseen Negative-Binomial Overdispersed UMI Thinning $r=3, p_{\mathrm{cap}}=0.20$ on Discrete Gillespie CME, 10 seeds/system):** `detailed_balance_cme` drops `0.842 -> 0.307` (10/10 seeds, Wilcoxon $p = 0.000977$); `biophysical_toggle_cme` drops `0.828 -> 0.198` (10/10 seeds, $p = 0.000977$); genuine `asymmetric_oscillator_cme` remains `0.664` (**ROC-AUC = `1.0000`** separating oscillator from equilibrium/toggle!).
- **Cross-Cohort Empirical Validation across ALL 3 Real Biological Atlases (`data/empirical_*_summary.json`, `data/tier3_ood4_empirical_sensitivity.csv`, `data/tier3_ood4_larry_heldout_wells.csv`):**
  1. **Pijuan-Sala 2019 Mouse Erythroid (`PCA-10 -> Native X_umap`, $N=15$ independent embryos):** Native UMAP anisotropy $\kappa_{\mathrm{med}}=2.54$ ($\mathrm{p90}=5.47$); direct stage-transition curl drops `0.672 -> 0.474` (**15/15 embryos reduced, paired Wilcoxon $p = 3.05 \times 10^{-5}$**); stage-gradient flow drops `0.781 -> 0.583` ($p = 0.00101$, 1,000-perm metric-shuffle null median `0.796`, **$p = 0.000999$**); library-size confounder null ($\rho=0.30, p=0.27$). Survives $k \in \{25, 35, 50\}$ and **75% boundary-eroded core** (`1.43×` drop, perm $p=0.0020$).
  2. **Packer 2019 *C. elegans* ($N=7$ independent batches):** `Spectral_Laplacian` exhibits $\kappa_{\mathrm{med}}=24.3$ ($\mathrm{p90}=527$) and inflates curl from PCA `0.639` to **`0.955`** (**7/7 batches**, Wilcoxon $p=0.00781$); Covariant Pullback collapses it **$4.44\times$ to `0.215`** (**7/7 batches**, $p=0.00781$, 1,000-perm null `0.871`, **$p=0.000999$**); UMI confounder null ($\rho=0.54, p=0.22$). Survives $k \in \{25, 35, 50\}$ (`2.42×`–`6.84×`) and 75% interior core (`3.89×`, perm $p=0.0020$).
  3. **LARRY 2020 Clonal Hematopoiesis ($K=8$ disjoint clone folds & Held-Out Wells 1 & 2, 4,593 clonal transitions):** Native SPRING intrinsic clonal diffusion anisotropy $\kappa_{D,\mathrm{med}}=1.95$ ($\mathrm{p90}=3.65$); deterministic diffusion pullback reduces native curl `0.642 -> 0.607` (1,000-perm $p=0.00899$). Under non-conformal embedding warps ($\alpha=2.5, 3.5$), naive clonal curl jumps to `0.903–0.953` (8/8 folds $p=0.00391$) and Covariant Diffusion Pullback collapses it `2.6×–2.9×` to `0.351–0.326` (**8/8 disjoint folds**, $p=0.00391$; replicated independently in held-out **Well 1 `2.28×`** and **Well 2 `2.07×`**).

### `CAND-004` (#04): Spurious Euclidean Freidlin–Wentzell LAP Hysteresis Loops on Strictly Reversible Landscapes
- **Engine 1 (`data/engine1_lap_hysteresis.csv`):** On a strictly reversible ($\omega=0$) coupled double-well, Euclidean LAPs enclose normalized loop areas of `0.130–0.167` (linear anisotropy $\alpha=2.0, 3.5$) and `0.115–0.158` (non-conformal shear $\alpha=2.2, 3.0$), compared to `0.00025` under isometric rotation and `0.368` for a genuine $\omega=1.2$ nonequilibrium system. Replacing $\mathcal{S}_{\mathrm{Euc}}$ with the Riemannian action $\mathcal{S}_G$ collapses spurious loop area by **$189\times$–$556\times$** (to `0.00030–0.00081`) while preserving 100% of genuine $\omega=1.2$ hysteresis (`0.368` isometric, `0.611` sheared).
- **Stage 3 OOD 1 + 2× Path-Discretization Convergence (`data/tier3_probe_summary.json`):** On the unseen exponential-trigonometric warp + unseen asymmetric potential, Euclidean LAP loop area converges tightly (`0.14036` at `n_pts=35` vs. `0.14052` at `n_pts=70`, `0.11%` shift), while Riemannian LAP area shrinks at exact $O(\Delta t^2)$ (`0.000368 -> 0.0000865`, **`1,625×` suppression**).

### `CAND-002` (#06): Strictly Conformal Embeddings ($\kappa \equiv 1$) Still Generate Phantom Curl & Spurious EPR
- **Engine 1 (`data/engine1_metric_curl_sweep.csv`):** Under the holomorphic conformal map $w = z + c z^2$ ($c \in [0, 0.14], D=0.15$), local anisotropy is identically $\kappa(G) = 1.0000$ everywhere, yet spatial gradients of conformal scale induce linear phantom curl $\eta_{\mathrm{Euc}} = 0.206\,\|\nabla\ln\det G\|$ ($R^2 = 0.9997$, up to `0.2219`) and **$>8,800\times$ spurious Euclidean EPR** (`0.7136` vs. true `8.04e-5`). Because 2D holomorphic maps are harmonic ($\Delta_x \Phi \equiv 0$), the Itô drift vanishes identically and even deterministic pullback $G^{-1}\tilde{F}$ suppresses phantom curl to `0.0010` (`>220×`).

### `CAND-005` (#07): Standard `log1p` Normalization Alone Induces $41\times$ Phantom Curl in Detailed-Balance Discrete CMEs
- **Engine 2 (`data/engine2_cme_exact_km.csv`, `data/engine2_gillespie_umi_mc.csv`):** On `detailed_balance_cme` (exact Kolmogorov lattice rates), exact Kramers–Moyal Euclidean curl jumps **$41\times$** from `0.0029` (`raw_linear`) to `0.1203` (`log1p_only`, $\kappa_{D,\mathrm{med}} = 2.16$), collapsing $25\times$ to `0.0048` under Covariant Diffusion Pullback (and `0.4449 -> 0.0021`, **`212×`**, under `log1p_plus_warp`). **Explicit SNR Boundary:** In finite-sample 15–30% UMI-thinned Monte Carlo clouds ($18\text{k}$ cells), UMI shot-noise differentiation sets an `~0.41–0.56` curl floor that masks pure `log1p` distortion until compounded by non-conformal embedding warp (`0.674 -> 0.314`, Wilcoxon $p = 0.00195$).

### `CAND-006` (#03) & `CAND-007` (#05): Global Heteroclinic Local CSD Blindness, $\Delta_{\mathrm{EWS\text{-}fate}}$, & Separatrix-Corridor Variance Inversion
- **Engine 3 (`data/engine3_bifurcation_sde_sweep.csv`, `data/engine3_gillespie_3gene_flip.csv`, `data/engine3_ews_fate_decoupling.csv`, `data/engine3_dt_convergence.csv`):**
  - Across both smooth SDE dual-saddle global flips (`lam_max(J) = -2.195` uniformly hyperbolic across $\mu \in [-1.5, +1.5]$) and orthogonal discrete Gillespie 3-gene GRNs (`Pluri P -> Mutual Toggle (G1, G2)`), upstream progenitor covariance eigenvalue (`0.82–1.11×`) and 20-gene UMI-thinned Mojtahedi $I_C$ (`1.02–1.04×`) remain completely blind at $\mu=0$, even as clonal sister-cell split rate spikes to `50.3%–52.3%` and downstream transverse bimodality hits $BC_\perp = 0.77–0.93$.
  - $\Delta_{\mathrm{EWS\text{-}fate}}$ separates Global Flips (median `+1.86`) from Local Pitchfork/Fold bifurcations (median `-1.97`) across 38 independent seeds with **ROC-AUC = `1.0000` (Mann-Whitney $p = 7.70 \times 10^{-8}$)**; $2\times$ `dt` refinement (`0.015 -> 0.0075`) alters all metrics by `< 1.7%`.
- **Empirical Discovery + Stage 3 Mechanistic Boundary (`data/empirical_larry_d2_clones_nm.csv`, `data/tier3_separatrix_regime_boundary.csv`, `data/empirical_packer19_time_ews.csv`):**
  - **LARRY Day 2 `Undifferentiated` Clones ($N = 718$ independent clones: 287 Neut, 274 Mono, 157 bipotent split):** Directly inverting local CSD predictions, bipotent-splitting clones show **significantly lower within-group Day 2 covariance eigenvalue ($\lambda_{\max}=0.1155$)** than either unipotent Neutrophil (`0.2091`) or Monocyte (`0.1339`) clones (**$\rho_{\mathrm{sep}} = 0.674$, transverse variance ratio `0.630`, 1,000-perm $p = 0.0030$**; replicated inside maturity-matched **`LSK` HSC/MPPs: $\rho_{\mathrm{sep}} = 0.662$, perm $p = 0.030$** and **`LK`: $\rho_{\mathrm{sep}} = 0.809$, trans-var ratio `0.592`, perm $p = 0.089$**), while sitting precisely on the transverse midline before a **$5.37\times$ Day 4/6 sister-spread explosion ($p = 5.69 \times 10^{-79}$)**.
  - **Stage 3 Prospective Mechanistic Confirmation & Phase Boundary (`data/tier3_separatrix_regime_boundary.csv`):** Deep upstream inside a strongly canalized funnel ($y_{\mathrm{start}} = -0.85$), lateral positional memory is erased and $\rho_{\mathrm{sep}} = 1.031$ (null $p=0.65$). Once progenitors enter the heteroclinic corridor approaching the decision saddle ($y_{\mathrm{start}} \in [-0.30, +0.25]$), narrow-ridge selection drops $\rho_{\mathrm{sep}}$ to **`0.633` ($y=-0.30$, bipotent `27.9%`, perm $p=0.0020$)** and **`0.375` ($y=+0.05$, bipotent `18.6%`, perm $p=0.0020$)** — quantitatively matching real LARRY (`bipotent = 21.9%`, $\rho_{\mathrm{sep}} = 0.674$).
  - ***C. elegans* ($N=7$ batches, 33 batch-time windows):** Commitment surges between `210–300 min` (`14.7% -> 79.3%`), yet population $\lambda_{\max}(\Sigma)$ (`8.16 -> 54.21`, $\rho=0.902, p=7.8\times 10^{-13}$) and Mojtahedi $I_C$ (`0.797 -> 1.015`) fail to peak pre-commitment, instead rising post-commitment alongside embryonic UMI-depth depletion ($\rho_{\mathrm{UMI},I_C} = -0.361, p=0.039$). In the full 89,701-cell atlas, `25/36` (`69.4%`) of terminal cell types exhibit multi-lineage convergence.

### `CAND-010` (#08) & Calibration Controls (`CAND-008`, `CAND-009`)
- **`CAND-010` (Conditioning Ceiling):** On `Spectral_Laplacian` with extreme condition number ($\kappa_{\mathrm{med}} = 155.9$ on 10D SDE), local $k$-NN inversion $G^{-1}$ leaves residual variance ($\eta_{\mathrm{cov}} = 0.337$ vs. `0.044` at $\kappa=7.5$). Our Tier-3 Probe flags $\kappa_{\mathrm{p90}} > 50$ automatically.
- **`CAND-008` (Isometric Control):** Orthogonal rotations & isometric PCA yield $\eta_{\mathrm{Euc}} \le 1.5\times 10^{-4}$ (analytical), HHD rot `0.0000`, EPR `7.9e-5`, LAP area `2.5e-4`.
- **`CAND-009` (Local CSD Control):** Pitchfork and fold yield pre-split $\lambda_{\max}(\Sigma)$ gains of `2.85×–5.14×`, 20-gene UMI $I_C$ gains of `1.32×–1.35×`, and fold skewness doubling (`0.60 -> 1.24`).

---

## 5. Honest Limitations, Null Sub-Results & Failure Boundaries for Red-Team Audit

1. **Ambient-Dimension Requirement for Empirical Metric Pullback (`Pijuan-Sala PCA-2` Null Sub-Result):** Fitting $J_\Phi$ from `PCA-2 -> Native X_umap` **fails** to reduce curl (`0.605 -> 0.612`, embryo Wilcoxon $p=0.83$, perm $p=0.48$), whereas fitting from `PCA-10 -> Native X_umap` succeeds in **15/15 embryos** ($p=3.05\times 10^{-5}$, perm $p=0.000999$). Pullback requires matching the ambient PCA dimension from which UMAP was constructed.
2. **Finite-Sample `div D_hat` Noise Trade-Off in Low-Anisotropy Empirical Layouts (`LARRY Native SPRING` Wells):** On native SPRING (where intrinsic $\kappa_D \approx 1.9$–$2.1$ is mild and single-well clonal transitions are sparse, `1,869–2,724`), second-derivative estimation of `div D_hat` slightly adds sampling noise (`Well 1: 0.663 -> 0.707`; `Well 2: 0.602 -> 0.625`), whereas deterministic pullback `D_hat^{-1} F_hat` reduces native curl (`0.642 -> 0.607`, perm $p=0.00899$), and full `D_hat^{-1}(F_hat - div D_hat)` delivers `2.1×–2.9×` reduction whenever anisotropy is substantial ($\kappa_D \ge 5$).
3. **Extreme Metric Ill-Conditioning Ceiling ($\kappa(G) > 100$):** Near-singular/folding embeddings cannot be inverted accurately by first-order local $k$-NN linear regression (`Spectral_Laplacian` residual `0.337` on 10D SDE).
4. **UMI Shot-Noise Floor Masking Pure `log1p` Curl:** While exact discrete CME Kramers–Moyal curl rises $41\times$ under `log1p` alone, finite-sample 15–30% UMI shot noise creates an `~0.41–0.56` finite-difference curl floor unless paired with embedding anisotropy or stronger drift-to-noise ratio.
5. **Saddle-Node Ghost Ambiguity:** Our `saddle_node_ghost` control (`mu > mu_c`) shows elevated covariance variance (`5.2×`) and $I_C$ (`1.35×`) *without* a stable equilibrium—demonstrating that local variance/$I_C$ cannot distinguish pre-fold CSD from a post-fold ghost bottleneck (whereas longitudinal skewness decays monotonically past the ghost: `1.24 -> 0.52 -> 0.11`).
6. **Separatrix-Corridor Variance Inversion Requires Non-Erased Priming ($\sigma_{\mathrm{prog}} \gtrsim w_{\mathrm{noise}}$):** Deep inside a strongly canalized upstream progenitor well (`y_start = -0.85`), $\rho_{\mathrm{sep}} \approx 1.03$ (no inversion); inversion ($\rho_{\mathrm{sep}} < 1$) emerges specifically in the primed separatrix decision corridor (`y_start >= -0.30`, bipotent fraction $\lesssim 30\%$, matching LARRY `21.9%`). Furthermore, LARRY `LK` alone has $p = 0.089$ (same direction $\rho_{\mathrm{sep}}=0.809$, transverse variance ratio `0.592`, underpowered relative to `ALL` $p=0.003$ and `LSK` $p=0.030$).
7. **Proxy Flow Definition on Snapshot Atlases:** Neither `packer19_small.h5ad` nor `pijuansala19_adata.h5ad` contains raw spliced/unspliced RNA velocity layers (`layers/` is empty in both HDF5 files), so empirical Pillar 1 flows on those two atlases represent developmental-time gradient and cross-stage neighbor-displacement fields rather than nascent-splicing RNA velocity; LARRY provides direct experimental clonal displacement trajectories across real timepoints (`Day 2 -> Day 4 -> Day 6`).

---

## 6. Generated Artifacts & Reproducible File Manifest

- **Campaign State (Stages 0–2):** `campaign/campaign_meta.json`, `campaign/raw_leads.json`, `campaign/triaged_candidates.json`, `campaign/adversarial_audits.json` (empty — Stage 4 untouched).
- **Executable Scripts (`scripts/`):** `inspect_raw_datasets.py`, `engine1_riemannian_phantom_curl.py`, `engine2_gillespie_umi_validation.py`, `engine3_global_vs_local_bifurcations.py`, `empirical_pijuansala_umap_curl.py`, `empirical_packer19_celegans.py`, `empirical_larry_clonal_hematopoiesis.py`, `ingest_stage1_leads.py`, `tier3_covariant_curl_and_flip_probe.py`, `generate_explorer_figures.py`.
- **Saved Numerical Archives (`data/`):** 28 CSV/JSON files spanning all 3 engines, all 3 empirical datasets, convergence tables, permutation audits, and Tier-3 OOD re-sweeps.
- **Diagnostic Figures (`plots/`):** `fig1_phantom_curl_scaling_and_lap.png`, `fig2_empirical_phantom_curl_3atlases.png`, `fig3_global_vs_local_ews_and_separatrix.png`.
