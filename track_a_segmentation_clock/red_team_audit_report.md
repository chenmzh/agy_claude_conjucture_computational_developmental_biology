# Track A Zero-Trust Independent Red-Team Audit Report (Stages 4–5)

**Campaign:** `Track A: Vertebrate Segmentation Clock Entrainment & Mitosis-Delay Laws` (`domain: segmentation_clock`)  
**Auditor Role:** Zero-Trust Independent Red-Team Critic Subagent (zero code shared with Explorer `scripts/`; zero modifications to `scripts/` or `raw_data/`)  
**Final Audited Discovery Funnel:** `11` raw leads → `9` deduplicated candidates → **`9` independently audited** → **`3` `PROMOTED_CONJECTURE`**, **`3` `CALIBRATION_REDISCOVERY`**, **`3` `REJECTED`**  
**Verified One-Click Reproduction Script:** `campaign/repro_scripts/reproduce_track_a_audited.py` (standalone, verified exit code `0` in `77.7s` directly from `raw_data/` + fixed seeds)  
**Final Standardized Catalog:** `campaign/conjecture_catalog.md` and `campaign/conjecture_catalog.json`

---

## 1. Executive Scorecard (All 9 Candidates)

| Cand ID | Explorer Rank | Final Audited Verdict | Catalog ID | Novelty Tier | Primary $p$ / BH-FDR $q$ | Perm $p$ / BH-FDR $q$ | Core Red-Team Audit Outcome |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`CAND-001`** | #2 | **`PROMOTED_CONJECTURE`** *(Narrowed)* | **`CONJ-001`** | `NOVEL` | `2.70e-3` / `4.05e-3` | `5.00e-3` / `9.00e-3` | Exposed 2D spatial wave-flattening (`global/center` jumps `2.17×`, $p=0.0154$) & baseline suppression ($\rho=+0.515$); refuted pure cumulative-DAPT confounder (`10.0D 350m` vs `2.0D 120m`, $p=3.17\times 10^{-4}$); verified strict $N=28$ paired-date `RelLate` & `8/8` 3D `intactPSM` paired dates ($p=7.81\times 10^{-3}$). |
| **`CAND-002`** | #5 | **`REJECTED`** *(Falsified)* | **`REJ-001`** | `ARTIFACT_OR_FALSE` | `0.5850` / `0.6581` | `0.5734` / `0.6451` | **TRIPLE KILL-SHOT:** Explorer `SavGol(61,2)` high-pass over-split `442` cycles into `1,087` (`2.46×`), inducing symmetric shared-peak coupling (`Arise→T_before=+0.371` == `Arise→T_after=+0.378`); zero-overlap detrended/diff metrics drop to `0.000` to `-0.300`; clean Gaussian peaks flip negative (`-0.177, p=0.585`, vs AR(6)/FFT $p>0.57$); cross-cell drift null reproduces raw lag ($p=0.266$); Hilbert $\rho(A,\omega)=+0.071$ has *opposite* sign to $q>0$. |
| **`CAND-003`** | #1 | **`PROMOTED_CONJECTURE`** *(Strengthened)* | **`CONJ-002`** | `PARTIAL_EXTENSION` | `6.79e-21` / `6.11e-20` | `2.00e-4` / `6.00e-4` | **NEW MUTUAL CANCELLATION PROOF:** Independent 2D SL+ERIC lattice (`2× dt` diff `0.06%`) proved `(+0.6, -0.6)` & `(-0.6, +0.6)` cancel to restore $\pi/2$ stability (`R: 0.016/0.011 → 0.992/0.988`, $p=3.97\times 10^{-3}$); 32-regime `M_delay` $\rho=+0.974$; mapped soft-$\mu$ ($\mu \le 1.0$) radial-contraction / amplitude-death failure boundary. |
| **`CAND-004`** | #4 | **`PROMOTED_CONJECTURE`** *(Sharpened)* | **`CONJ-003`** | `NOVEL` | `1.81e-3` / `3.26e-3` | `8.40e-3` / `1.26e-2` | Independent zero-grid 2D off-lattice Brownian agents (`2× dt` diff `0.00%`) proved dead-zone collapse persists at $2\times$ stiffness-matched `2*ReKu`; proved intrinsic noise $\sigma_\theta$ alone fails to rescue static `ReKu`; proved specific DiD mobility rescue over Kuramoto in BOTH Phase ABM (`+0.311, p=1.81e-3`) & finite-amplitude SL (`+0.302, p=8.53e-4`; `2*ReKu +0.294, p=1.10e-3`). |
| **`CAND-005`** | #3 | **`REJECTED`** *(Falsified)* | **`REJ-002`** | `ARTIFACT_OR_FALSE` | `0.9591` / `0.9591` | `0.9591` / `0.9591` | **QUADRUPLE KILL-SHOT:** Explorer's `0.646→0.979` rescue is a 1D monoclonal-coalescence (`1.0/80` clones left) + deterministic `cc_age=0` whole-tissue flash-mob lockstep (`97.5%–100%` simultaneous M-phase arrest!) artifact (+ ascending-index overwrite bug). `K=0` uncoupled sister-copying alone gives `R_loc=0.784`; realistic 35% cell-cycle jitter collapses 1D rescue (`0.362` vs static `0.593`) and reverses 2D+mixing (`0.458` vs static `0.664`). Species $T_M/T_0$ anti-phase peak already published in Hammond (2025). |
| **`CAND-006`** | #6 | **`REJECTED`** *(Falsified)* | **`REJ-003`** | `ARTIFACT_OR_FALSE` | `0.2170` / `0.2790` | `0.4144` / `0.5328` | **NEBD OPTICAL DILUTION KILL-SHOT:** Clock fluorescence is *above* median pre-NEBD (`dt=-3,-2: z=+0.40,+0.38`, $p=2.9\times 10^{-3}$), then plunges `-1.13 SD` ($p=1.39\times 10^{-6}$) at `dt=0,+1` concurrently with H2B chromatin condensation (`+0.76 SD, p=2.98e-5`). Masking NEBD `[t_div-2..+2]` destroys trough bias (`z=+0.031, p=0.261`; pooled Rayleigh $p=0.217$; $N=3$ embryo exact $p=0.414$); pre-NEBD extrapolation points to opposite ascending/peak quadrant (`-0.64 rad, p=0.093`). Sister memory is `KNOWN_REDISCOVERY` of Delaune (2012) & van Oostrom (2026). |
| **`CAND-007`** | #8 | **`CALIBRATION_REDISCOVERY`** | **`CAL-001`** | `KNOWN_REDISCOVERY` | `1.61e-5` / `4.84e-5` | `2.00e-4` / `6.00e-4` | Verified directly from `raw_data/sanchez2022/`: 130m PLV `0.595→0.894→0.947` ($\rho=+0.497, p=1.61\times 10^{-5}, n=68$); 150m $\rho=+0.679$ ($p=1.91\times 10^{-5}$). Recovers Pikovsky (2001) & Sanchez (2022 Fig. 4). |
| **`CAND-008`** | #7 | **`CALIBRATION_REDISCOVERY`** | **`CAL-002`** | `KNOWN_REDISCOVERY` | `3.44e-5` / `7.73e-5` | `1.20e-3` / `2.70e-3` | Verified in independent 1D delayed phase ABM ($N=60, n=6$ seeds): `R_loc` drops `0.951→0.339` (`R_glob 0.858→0.188`) across $T_M/T_0 \in [0.08, 0.48]$ ($\rho=-0.976, p=3.44\times 10^{-5}$). Recovers Horikawa (2006), Delaune (2012), Murray (2013), Hammond (2025). |
| **`CAND-009`** | #9 | **`CALIBRATION_REDISCOVERY`** | **`CAL-003`** | `KNOWN_REDISCOVERY` | `2.79e-6` / `1.26e-5` | `2.00e-4` / `6.00e-4` | Verified directly from `raw_data/webb2016_her1.xlsx` (147/147 `avg-bkg==sub` triplets): within-cell slowing `+4.00 min/cycle` ($76.7\% >0$, Wilcoxon $p=2.79\times 10^{-6}$, `4/4` days positive) & Rayleigh-like radial Binder ratio `2.25`. Recovers Webb (2016) & Rohde (2024). |

---

## 2. Detailed Red-Team Attack Reports

### Attack #1 — Spatial Wave-Flattening & Cumulative-DAPT Confounder Audit on Sanchez 2022 (`CAND-001` & `CAND-007`)
- **Independent Scripts:** `audit/audit_attack1_sanchez2022.py`, `audit/audit_attack1b_sanchez_forensics.py`
- **Raw Data Audited:** All 42 `.txt` TSV files (`N=505` valid explant tracks across `N=28` paired experimental dates in `2.0D spreadout`, plus `centerROI`, `3D intactPSM`, `AXIN2`, `MLN4924`, and `0.5D–10.0D` doses).

#### Three Explorer Overclaims Caught & Corrected:
1. **Dominant 2D Spatial Wave-Flattening in Global ROIs (`28/29` Exact Paired Same-Explant Match):** Matching each `centerROI` trace directly to the *exact same explant* (`YYYYMMDD_W##`) in `globalROI` revealed that raw `centerROI` amplitude does **not** increase from `130m` to `170m` DAPT (`RelLate`: `1.053×`; `GrowthAbs`: `0.658×`; `HilbGrowth`: `0.796×`), whereas `globalROI` on the exact same explants surges `1.45×` (`RelLate`) to `2.46×` (`HilbGrowth`). Consequently, the spatial coherence ratio (`global / center GrowthRel`) jumps **`2.17×`** from `0.904` (`130m`, $n=14$) to **`1.961`** (`170m`, $n=6$, MWU $p = 0.0154$), accounting for **`>86%`** of the raw `170m/130m` global-ROI gain!
2. **Duty-Cycle Baseline Fluorescence Suppression & Dose-Slope Correction:** Because DAPT inhibits Notch (driving LuVeLu), higher duty-cycle pulsing (`30/T_drive`) depresses *mean* fluorescence (`ratio_baseline` paired-date $\rho = +0.515, p = 5.05\times 10^{-3}$). Once properly normalized by local baseline (`RelLate = detrended STD / mean`, scale-invariant CV), the matched-detuning `170m/120m` asymmetry drops from the Explorer's `5.36×` to **`3.20×` ($\mathcal{A}_{\text{det}} = +0.523$)**, and the Explorer's claimed "reversed dose-response slope at 130m" disappears: baseline-normalized `RelLate` **increases** with DAPT dose at **both** `130m` ($\rho = +0.664, p = 6.61\times 10^{-10}, n=68$) and `170m` ($\rho = +0.617, p = 1.12\times 10^{-6}, n=52$).
3. **Underpowered `MLN4924` & Null `AXIN2`:** `MLN4924 130m` has only `n=2` treated and `n=1` CTRL explant from 1 date (and on `RelLate`, `130m` is `3.50×` CTRL vs `2.78×` at `170m`), while the Wnt reporter `AXIN2` at `170m` (`n=5` vs `3`, 1 date) shows null amplification (`RelLate 1.09×, p=0.14`; `STD 0.98×, p=1.0`).

#### Why `CAND-001` Still Survives (As a Narrowed Two-Component Law `CONJ-001`):
1. **Strict Paired-Date Level ($N=28$ independent experimental dates):** Baseline-normalized `RelLate` (zero-bandpass STD/mean) yields $\rho = +0.545$ ($p = 2.70\times 10^{-3}$, $n=5,000$ perm $p = 5.00\times 10^{-3}$; partial controlling for `ratio_baseline` $\rho = +0.382, p = 0.045$); peak-to-trough `RelAmp` gives $\rho = +0.564$ ($p = 1.79\times 10^{-3}$, perm $p = 2.00\times 10^{-3}$); `HilbGrowth` gives $\rho = +0.644$ ($p = 2.18\times 10^{-4}$, perm $p = 2.00\times 10^{-4}$; partial $|$ baseline $\rho = +0.499, p = 6.90\times 10^{-3}$). Unperturbed `CTRL` negative controls are null ($\rho = +0.121, p = 0.54$).
2. **Decisive Cumulative-DAPT Kill-Test:** `10.0D 350m` (2:1 slow entrainment, $T_{\text{osc}} = 186.9$m) delivers **`0.857 uM`** time-averaged DAPT — **71% HIGHER** cumulative DAPT than `2.0D 120m` (`0.500 uM`) — yet amplifies CTRL-normalized `RelLate` to **`1.643`** vs **`0.708`** at `2.0D 120m` (**`2.32×`, MWU $p = 3.17\times 10^{-4}$**; `GrowthRel`: `1.377 vs 0.704`, $p = 3.11\times 10^{-3}$). This refutes pure duty-cycle Notch inhibition!
3. **Held-Out 3D `intactPSM` Tails ($N=8$ independent paired dates, $n=56$ tails):** **`8/8` paired dates** show `DAPT > CTRL` on BOTH `RelLate` (median **`1.43×`**, exact Wilcoxon $p = 7.81\times 10^{-3}$) and `HilbGrowth` (median **`1.87×`**, $p = 7.81\times 10^{-3}$), matching the CTRL-normalized `centerROI` double-ratio (`1.62×`), unperturbed `CTRL` period-amplitude correlation ($N=118, \rho = +0.238, p = 9.44\times 10^{-3}$), and sheared Stuart–Landau $q > 0$ / Lewis DDE softening-resonance theory (`1.25–1.6×`).

---

### Attack #2 — Shared-Endpoint, Peak-Splitting & Cross-Cell Drift Kill-Test on Webb 2016 (`CAND-002` Rejected; `CAND-009` Calibrated)
- **Independent Scripts:** `audit/audit_attack2_webb2016.py`, `audit/audit_attack2b_webb_peak_artifact.py`, `audit/audit_attack2c_webb_drift_killtest.py`
- **Raw Data Verified:** `raw_data/webb2016_her1.xlsx` — `147/147` unique cells verified (`avg - bkg == sub` to max error `0.0000`) across 4 independent experimental days (`280711`, `070312`, `250112`, `251012`).

#### Complete Forensic Falsification of `CAND-002` (`REJ-001`):
1. **Clean Peak Detection Destroys Explorer's Claim:** Webb et al. (2016) reported `442` cycles (`78.8 ± 15.3 min`) across 147 cells (~3.0 cycles/cell). Clean Gaussian peak detection matching that exact regime (`402` cycles, `80.3 ± 17.0 min`) flips `shared_AT` negative (**`-0.177`**, Wilcoxon $p = 0.585$; vs $n=1,000$ linear zero-shear AR(6) surrogates `-0.200`, $p = 0.911$; vs $n=1,000$ FFT surrogates `-0.200`, $p = 0.573$), gives zero asymmetry (`asym_shared_AT_TA = +0.000`, $p = 0.887$, vs AR(6)/FFT $p = 1.000$), flips zero-trough-overlap `Arise → T_after` negative (**`-0.354`**, `0/4` days positive), and gives `yp_det → T_next = +0.000` ($p = 0.560$, vs FFT $p = 1.000$). Half-cycle decomposition explains why: peak height correlates `+0.400` with falling half and `-0.633` with rising half (reproduced identically by time-reversed traces and zero-shear AR(6)/FFT nulls!), canceling to `0.000` on full period $T_k$.
2. **Zero-Shear Linear Surrogates Generate Spurious `+0.40` Same-Cycle Correlation:** On clean peaks, zero-shear ($q = 0$) linear AR(6) and FFT surrogates produce `rho_shared_same = +0.420` and `+0.400` — **double** the real data (`+0.211`) — proving peak-detection slew-rate bias.
3. **Smoking Gun #1 — Explorer's `SavGol(61,2)` High-Pass 2.46× Peak Over-Splitting + Shared-Peak Coupling:** Reproducing Explorer's exact `savgol_filter(y - savgol_filter(y, 61, 2), 11, 2)` extractor yields **`1,087` cycles (`2.46×` Webb's `442` cycles!)** with short median periods (`62–74 min`). Inserting small noise bumps creates **symmetric** shared-peak correlations (`Arise → T_before = +0.371`, $p=1.6\times 10^{-10}$ vs `Arise → T_after = +0.378`, $p=1.1\times 10^{-12}$ — zero directional causality!). Removing shared endpoints (`strict_yp_lag1`, `strict_Arise_lag1`, `strict_Ashared_lag2`) and removing linear trend or first-differencing collapses **all three** even inside the Explorer's own extractor (`0.000 [p=0.76] / -0.103`, `-0.086 / -0.250 [p=0.008]`, `-0.300 [p=0.037] / -0.200 [p=0.005]`).
4. **Smoking Gun #2 — Non-Stationary Culture Drift Reproduced by Cross-Cell Shuffled Null ($n=2,000$):** Population amplitude follows a bell curve peaking at cycle `k=2` (`132.4`) then decaying (`105.1`), while period monotonically slows from `k=0` (`68m`) through `k=4` (`82m`). Pairing Cell $i$'s amplitude with a **different random Cell $j$'s** period at the same cycle indices reproduces the raw positive lag on Webb-matched `prom=0.08` (`OBS +0.316` vs `Cross-Cell Null +0.200 ± 0.149`, $p = 0.266$), and linear detrending/differencing collapses `shared_AT` to `-0.043 (p=0.70) / -0.100 (p=0.14)` and `strict_yp_lag1` to `+0.114 (p=0.60) / 0.000 (p=0.96)`.
5. **Zero-Peak-Detector Hilbert Reverses Sign:** Across all $N=147$ cells, instantaneous Hilbert $\rho(A(t), \omega(t)) = +0.0706$ ($p = 0.0293$) — **opposite sign** to positive shear $q > 0$ ($\partial\omega/\partial A < 0$). Webb et al. (2016)'s original null conclusion stands!
- **Calibration Control `CAND-009` (`CAL-003`):** Independently verified within-cell slowing (`+4.00 min/cycle`, `76.7% > 0`, Wilcoxon $p = 2.79\times 10^{-6}$, $n=5,000$ sign-flip perm $p = 2.00\times 10^{-4}$, positive in **4/4 days**: `+5.0, +6.6, +5.0, +3.0`) and Rayleigh-like radial Binder ratio (`2.25`), recovering Webb (2016) & Rohde et al. (2024).

---

### Attack #3 — NEBD Optical Dilution Artifact & Embryo-Level Pseudoreplication Kill-Test on van Oostrom 2026 (`CAND-006` Rejected)
- **Independent Script:** `audit/audit_attack3_vanoostrom2026.py`
- **Raw Data Audited Directly from `raw_data/vanoostrom2026.zip`:** All 19 Mastodon CSVs (`Fig 2B,C` $N=3$ mouse embryos, $n=62$ interior divisions; `Fig 2F,G` $N=3$ mouse embryos, $n=59$ G1-S events; `Fig 7D,E` $N=10$ human axioloids, $n=158$ G1-S events).

#### Decisive NEBD Optical Dilution Falsification (`REJ-003`):
| Frame Offset `dt` from Mitosis (`t_div`) | Clock `ch1_z` Median | Wilcoxon $p$ | H2B Chromatin `ch2_z` Median | Wilcoxon $p$ | `(ch1/ch2)_z` Median | Biophysical Interpretation |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `-3` | **`+0.400`** | `7.32e-3` | `+0.278` | `6.73e-3` | `-0.260` | Pre-NEBD: clock reporter is **ABOVE** mean! |
| `-2` | **`+0.383`** | `2.92e-3` | `+0.468` | `5.15e-5` | `-0.218` | Pre-NEBD: still **ABOVE** mean! |
| `-1` | `+0.055` | `0.554` | `+0.543` | `7.56e-7` | `-0.463` | Prophase condensation begins |
| **`0` (`t_div`)** | **`-0.627`** | **`1.97e-6`** | **`+0.759`** | **`2.98e-5`** | **`-1.051`** | **NEBD nuclear reporter dilution (`-1.13 SD` drop, $p=1.39\times 10^{-6}$) + chromatin condensation spike!** |
| **`+1`** | **`-0.776`** | **`5.21e-8`** | `+0.139` | `0.577` | `-0.534` | Daughter nuclei reforming / half volume |
| `+2` | `-0.242` | `0.092` | `-0.533` | `6.15e-4` | `+0.420` | Chromatin decondensation |

- **Masking NEBD (`[t_div-2 .. t_div+2]`) Abolishes the Entire Signal:**
  - Clock z-score at `t_div` jumps from `-0.627` ($p=1.97\times 10^{-6}$) to **`+0.031` ($p=0.261$, NULL)**!
  - Circular phase-locking collapses from pooled `R=0.288` ($p=0.0055$) to **`R=0.157` (Rayleigh $p=0.217$, NULL)**, and strict embryo-level ($N=3$) Rayleigh drops from `R=0.959` to **`R=0.561` (exact $p=0.414$, NULL)**!
  - **Strict Pre-NEBD Forward Extrapolation (`<= t_div - 3` only):** Shifts the inferred mitotic clock phase to the **opposite ascending/peak quadrant** (`-0.64 rad` sinusoid LSQ, pooled $p=0.0929$, embryo $p=0.0541$)!
- **G1-S Null & Prior Art:** Both Mouse `Fig 2F,G` (`R=0.028, p=0.954`) and Human Axioloids `Fig 7D,E` (`R=0.104, p=0.180`) confirm unstratified G1-S null; meanwhile clonal sister phase inheritance and clock-cell-cycle coupling on this exact dataset are already the published findings of **van Oostrom et al. (Nov 2026, *Dev. Cell* 61(11):2213–2227)** and **Delaune et al. (2012, *Dev. Cell*)**.

---

### Attack #4 — Independent From-Scratch Simulations & Literature Novelty Audit (`CAND-003`, `CAND-004`, `CAND-005`, `CAND-008`)
- **Independent Scripts:** `audit/audit_attack4_sims.py`, `audit/audit_attack4d_cand005_forensics.py`, `audit/audit_attack4e_stats_polish.py`

#### 4A. Decisive Falsification of `CAND-005` ("Clonal-Advection-Gating Synergy", `REJ-002`):
Reproducing the Explorer's exact 4-neighbor `K=1.6, D=0.025, tau=0.16, T_M=0.45` regime (and fixing an ascending-index array-overwrite bug in Explorer's `matched_controls_audit.py` line 210) exposed the exact mechanism behind Explorer's `0.646 → 0.928 → 0.979` jump:
1. **100% 1D Monoclonal Coalescence + 97.5%–100% Whole-Tissue Mitotic Flash-Mob Lockstep:** Because Explorer reset both mother and daughter to deterministic identical `cc_age = 0` (`cc_thresh = 2.05`), anterior ejection in 1D collapsed 80 cells to **`1.0 / 80` clone** AND synchronized **`97.5%`–`100%` of the entire tissue into simultaneous M-phase arrest** (artificially making relative phase lag = 0!).
2. **`K = 0` Uncoupled Sister-Copying Artifact:** Turning off ALL intercellular coupling (`K = 0.0`) still gave `clonal_unc R_glob = 0.635, R_loc = 0.784` — **beating coupled `static_unc` (`0.593 / 0.665`) with ZERO Notch signaling!**
3. **Total Collapse Under Realistic Cell-Cycle Variability (35% CV) & 2D Lateral Mixing:**
   - 1D + realistic 35% cell-cycle jitter: `clonal_gated R_glob = 0.362, R_nonsis = 0.101` (far *below* `static_unc R_glob = 0.593, R_loc = 0.665`!). Poisson divisions: `R_glob = 0.173`.
   - 2D (`14×14`) + lateral cell mixing (`r_swap = 1.0`) + 35% jitter: `clonal_gated R_glob = 0.458, R_loc = 0.399, R_nonsis = 0.342` — **reverses BELOW `static_unc` (`R_glob = 0.664, R_loc = 0.540`)!**
4. **Remaining Species $T_M/T_0$ Scaling Is Prior Art:** Hammond et al. (2025, *eLife* 106316, Fig. 6E & Fig. 6–S3B) already established that mitosis maximally disrupts synchrony at $T_M = T_0/2$ and is benign at small $T_M/T_0$. `CAND-005` is decisively **REJECTED**.

#### 4B. Independent Verification & Sharpening of `CAND-004` (`CONJ-003`, `NOVEL`):
- **Zero-Grid 2D Off-Lattice Brownian Agents ($N=80\text{–}100$, $\tau=0.08$, $n=10$ seeds/regime, `2× dt` diff = `0.00%`):**
  - **Dead-Zone Collapse Persists at $2\times$ Matched Stiffness (`2*ReKu`):** Static `ReKu` (`0.538` Phase ABM; `0.577` SL) and stiffness-matched `2*ReKu` (`0.663` Phase ABM; `0.598` SL) both collapse far below `Kuramoto` (`0.917` Phase ABM, $p=6.57\times 10^{-4}$ & $2.90\times 10^{-3}$; `0.924` SL, $p=6.57\times 10^{-4}$ & $1.10\times 10^{-3}$).
  - **Intrinsic Cellular Phase Noise $\sigma_\theta$ Alone Fails to Rescue Static `ReKu`:** Sweeping $\sigma_\theta \in \{0.05, 0.25, 0.60, 1.10\}$ at $D_{\text{cell}}=0$ yields only `0.305 → 0.341 → 0.348 → 0.201` in Phase ABM and `0.402 → 0.445 → 0.581 → 0.287` in finite-amplitude SL.
  - **Specific Mobility Rescue Beyond Kuramoto (Difference-in-Differences):** Turning on $D_{\text{cell}}=1.5$ lifts `ReKu` to `0.923` (`+0.385`, $p=9.13\times 10^{-5}$; **DiD vs Kuramoto `=+0.311`, MWU $p=1.81\times 10^{-3}$, perm5000 $p=8.40\times 10^{-3}$**) in Phase ABM and to `0.950` (`+0.373`, **DiD `=+0.302`, $p=8.53\times 10^{-4}$**; `2*ReKu` `0.598 → 0.964`, **DiD `=+0.294`, $p=1.10\times 10^{-3}$**) in finite-amplitude SL!
  - **Honest Failure Boundary Added:** In homogeneous off-lattice tissues without frequency gradients, mobile `ReKu` (`0.923`) / `2*ReKu` (`0.945`) does not beat mobile `Kuramoto` (`0.991`), and unscaled mobile `ReKu` degrades at extreme noise ($\sigma_\theta \ge 1.10$, `R=0.177`).

#### 4C. Independent Verification, Mutual Cancellation Proof & Soft-$\mu$ Boundary of `CAND-003` (`CONJ-002`, `PARTIAL_EXTENSION`):
- **Independent 2D `12×12` Delayed Sheared SL + Biharmonic `ERIC` Lattice ($\mu=4.0, K=1.5$, 32 regimes, `2× dt` diff = `0.06%`):**
  - Pure shear `(+0.6, 0)` and pure `ERIC` `(0, +0.6)` collapse identically at $\tau=0.22$ (`R = 0.016` and `0.011` vs baseline `0.992`); additive `(+0.6, +0.6)` collapses already at $\tau=0.10$ (`R = 0.189`).
  - **NEW Mutual Cancellation Proof (`q + alpha = 0`):** `(+0.6, -0.6)` and `(-0.6, +0.6)` completely cancel and restore classical $\pi/2$ delay stability at $\tau=0.22$ (`R = 0.992` & `0.988`, MWU $p=3.97\times 10^{-3}$) and $\tau=0.28$ (`R = 0.987` & `0.975`, matching `(0, 0)` `0.987`!).
  - **32-Regime `M_delay` Collapse:** $\rho = +0.9740$ ($p = 6.79\times 10^{-21}$, $n=5,000$ perm $p = 2.00\times 10^{-4}$) vs naive $\cos(\Omega\tau)$ $\rho = +0.7621$.
  - **Soft-$\mu$ Amplitude-Death Boundary:** At $\tau=0.16, q=+1.0$, lowering radial stiffness $\mu = 4.0 \to 2.0 \to 1.0 \to 0.5$ contracts amplitude $|z| = 0.79 \to 0.76 \to 0.69 \to 0.26$, shrinking effective shear $q_{\text{eff}} \propto q|z|^2$ and breaking the stiff phase-reduction equivalence as the system approaches oscillation death.
  - **Literature Calibration (`PARTIAL_EXTENSION`):** Explicitly credits Earl & Strogatz (2003, *PRE*), Kuramoto (1984), and D'Huys et al. (2010, *Chaos* 20:043127) for foundational delayed-phase and sheared-SL stability terms, while establishing the novel additive unification and mutual cancellation $\arctan(q + \alpha)$ linking Roy & François (2026) biharmonic `ERIC` coupling to reciprocal sheared segmentation clock oscillators.

---

## 3. Complete Audited Artifact & Script Inventory

| Path (relative to `track_a_segmentation_clock/`) | Role |
| :--- | :--- |
| `audit/audit_attack1_sanchez2022.py`, `audit/audit_attack1b_sanchez_forensics.py` | Attack #1 independent Sanchez 2022 audit (`centerROI` vs `globalROI`, duty-cycle kill-test, `intactPSM` $N=8$ paired dates, `CAND-007`) |
| `audit/audit_attack2_webb2016.py`, `audit/audit_attack2b_webb_peak_artifact.py`, `audit/audit_attack2c_webb_drift_killtest.py` | Attack #2 independent Webb 2016 shared-endpoint, $n=1,000$ AR(6)/FFT surrogates, `SavGol` peak-splitting & $n=2,000$ cross-cell drift kill-tests (`CAND-002`, `CAND-009`) |
| `audit/audit_attack3_vanoostrom2026.py` | Attack #3 independent van Oostrom 2026 NEBD optical dilution & embryo-level $N=3$ audit (`CAND-006`) |
| `audit/audit_attack4_sims.py`, `audit/audit_attack4d_cand005_forensics.py`, `audit/audit_attack4e_stats_polish.py` | Attack #4 independent 1D/2D/off-lattice simulations (`CAND-003` cancellation & soft-$\mu$, `CAND-004` `2*ReKu` & noise-vs-mobility DiD, `CAND-005` lockstep kill-test, `CAND-008`) |
| `audit/record_all_audits.py`, `audit/audit_payloads/audit_CAND-00*.json` | Programmatic 5-gate audit payloads recorded via `conjecture_pipeline.py record-audit` |
| `campaign/repro_scripts/reproduce_track_a_audited.py` | Verified standalone one-click reproduction script (`exit 0`, `77.7s`) + `repro_verification_results.json` |
| `campaign/adversarial_audits.json`, `campaign/conjecture_catalog.md`, `campaign/conjecture_catalog.json` | Final hardened Stage 4–5 pipeline outputs & standardized Conjecture Cards |
| `red_team_audit_report.md` | This comprehensive Zero-Trust Red-Team Audit Report |
