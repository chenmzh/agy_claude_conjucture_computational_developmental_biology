# Independent Zero-Trust Review Brief for Local Codex

> **Purpose:** Hand this repository and prompt directly to your local **Codex** (`codex exec` or interactive `codex`) so an **independent model family (OpenAI Codex)** acts as an adversarial peer reviewer auditing every conclusion, derivation, empirical dataset analysis, and red-team verdict produced by Antigravity.

---

## Local macOS Quickstart (Apple Silicon / Intel)

```bash
# 1. Clone and enter the repository
git clone https://github.com/chenmzh/agy_claude_conjucture_computational_developmental_biology.git
cd agy_claude_conjucture_computational_developmental_biology

# 2. Set up a clean Python 3.11/3.12 environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Download all 6 open-licensed public datasets (~60 MB total, no auth needed)
bash scripts/fetch_raw_data.sh

# 4. Run Codex non-interactively (or open interactive `codex` and paste Section "Prompt for Codex" below)
codex exec "Read CODEX_REVIEW_PROMPT.md in full and execute the complete zero-trust independent scientific audit. Write your independent verification scripts into codex_review/ and your final report to codex_review/CODEX_INDEPENDENT_REVIEW.md."
```

---

## Prompt for Codex (Zero-Trust Independent Peer-Review Mandate)

You are acting as a **strict, zero-trust independent scientific referee** (targeting *Nature Physics* / *PNAS* / *PRX Life* standards) tasked with independently auditing all claims in this repository:

- Executive summary: `dual_track_discovery_report.md`
- Track A (Vertebrate Segmentation Clock):
  - `track_a_segmentation_clock/campaign/conjecture_catalog.md`
  - `track_a_segmentation_clock/red_team_audit_report.md`
  - `track_a_segmentation_clock/campaign/repro_scripts/reproduce_track_a_audited.py`
- Track B (Single-Cell Waddington Landscape Geometry):
  - `track_b_waddington_geometry/campaign/conjecture_catalog.md`
  - `track_b_waddington_geometry/red_team_audit_report.md`
  - `track_b_waddington_geometry/campaign/repro_scripts/reproduce_track_b_audited.py`

### Rules of Engagement
1. **Zero Trust:** Do NOT assume the existing `red_team_audit_report.md` or `conjecture_catalog.md` are bug-free or unbiased. Assume hidden bugs, leaky normalizations, statistical loopholes, or overclaimed novelty could still survive.
2. **Do Not Modify Original Track Files:** Write ALL of your independent verification scripts, CSVs, and final review inside a brand-new `codex_review/` directory.
3. **Run Real Computations Against Raw Data:** Verify `track_a_segmentation_clock/raw_data/` and `track_b_waddington_geometry/raw_data/` exist (if missing, run `bash scripts/fetch_raw_data.sh`). First execute BOTH existing one-click reproduction scripts (`reproduce_track_a_audited.py` and `reproduce_track_b_audited.py`) to check runtime and numerical agreement, then write **your own independent from-scratch stress-test scripts** in `codex_review/`.

### Mandatory 6-Point Audit Checklist

#### 1. Numerical & Code Reproducibility Verification
- Run `python3 track_a_segmentation_clock/campaign/repro_scripts/reproduce_track_a_audited.py` and `python3 track_b_waddington_geometry/campaign/repro_scripts/reproduce_track_b_audited.py`.
- Verify whether every headline number in `conjecture_catalog.md` and `dual_track_discovery_report.md` matches the actual freshly computed outputs (flag ANY discrepancy, rounding spin, or subtle definition drift).
- Audit the code of BOTH `reproduce_track_a_audited.py` and `reproduce_track_b_audited.py` line-by-line for hidden bugs (off-by-one indices, data leakage, circular normalizations, unstable solvers, cherry-picked seeds, or pseudoreplication).

#### 2. Deep Adversarial Stress-Tests on Track A (`CONJ-001`, `CONJ-002`, `CONJ-003`)
- **`Track A CONJ-001` (Sanchez 2022 detuning amplitude asymmetry: 2D wave-flattening + 3D `intactPSM` cellular component):**
  - Independently re-parse `raw_data/sanchez2022/` from scratch.
  - Attack 1: Is the `8/8` paired-date `intactPSM` boost (`RelLate 1.43x`) genuinely cellular $q>0$, OR could 3D intact mouse tails ALSO undergo spatial phase-wave flattening / synchronization across the tail ROI? Check whether `intactPSM` files are whole-tail integrated fluorescence (if so, flag that spatial synchronization in 3D tails cannot be ruled out without single-cell traces!).
  - Attack 2: Test alternative detrending windows, early vs. late windows, and check whether `170+30` vs `120+30` has different total recording duration / bleaching slope or different number of completed cycles inside the measurement window!
- **`Track A CONJ-002` (Unified $\mathcal{M}_{\mathrm{delay}} = \cos(\Omega\tau + \arctan(q+\alpha))$ & $q+\alpha=0$ mutual cancellation):**
  - Derive the exact linearized phase dispersion relation for delayed sheared Stuart–Landau + biharmonic `ERIC` coupling from first principles. Verify whether `q + alpha = 0` is an *exact* analytical cancellation at $O(\Delta\theta)$ or an approximation that breaks down at finite $K/\mu$ or large $\alpha$!
  - Check whether $\Omega$ in $\mathcal{M}_{\mathrm{delay}}$ is the *collective* delayed frequency $\Omega_{\mathrm{eff}}(\tau)$ vs. bare frequency $\omega_0$ — check for circularity if $\Omega_{\mathrm{eff}}$ is measured from the simulation itself!
- **`Track A CONJ-003` (`ReKu` delay dead-zone collapse & off-lattice Brownian mobility rescue):**
  - Independently implement a minimal 2D off-lattice delayed `ReKu` vs. `Kuramoto` simulator from scratch.
  - Check sensitivity to: interaction radius $r_c$, packing density $\rho$, frequency heterogeneity $\Delta\omega$, coupling strength $K$, and time delay $\tau$! Does mobility rescue `ReKu` across a broad biological PSM parameter range, or only in a narrow tuned corner?

#### 3. Deep Adversarial Stress-Tests on Track B (`CONJ-001` through `CONJ-005`)
- **`Track B CONJ-001` & `CONJ-002` (Anisotropy & Conformal $\kappa\equiv 1$ Phantom Curl / Spurious EPR):**
  - Independently derive from vector calculus / differential geometry: (i) $\eta_{\mathrm{Euc}}(\kappa) = |\kappa-1|/\sqrt{\kappa^2 + R_H\kappa + 1}$ (check exact definition of $R_H$ and whether the formula holds for arbitrary 2D potentials vs. quadratic/symmetric potentials); (ii) for strictly conformal $w=f(z)$, verify $\nabla_y \times (\lambda(y)\nabla_y \tilde{V}) = \nabla_y \lambda \times \nabla_y \tilde{V}$ and verify the EPR calculation (check whether spurious EPR arises solely from using the *wrong* diffusion tensor $D I$ instead of $D G(y)$ in the Harada–Sasa / Schnakenberg formula!).
- **`Track B CONJ-003` (Coordinate-Invariant Riemannian Curl Ratio $\eta_{\mathrm{Riem}}$ & LARRY Empirical Audit):**
  - Audit the exact formula $\eta_{\mathrm{Riem}}(\omega_{\mathrm{cov}}) = \|\sqrt{\det G}\, d\omega_{\mathrm{cov}}\|_2 / \|G^{1/2}(\nabla_y \omega_{\mathrm{cov}}) G^{1/2}\|_F$. Check whether it is truly diffeomorphism-invariant on curved manifolds (hint: check whether $\nabla_y \omega_{\mathrm{cov}}$ in the denominator needs the **covariant derivative** with Christoffel symbols $\Gamma^k_{ij}$ when $G(y)$ varies spatially! If the denominator uses plain partial derivative $\partial_i \omega_j$ instead of covariant derivative $\nabla_i \omega_j = \partial_i \omega_j - \Gamma^k_{ij}\omega_k$, test how much non-invariance that introduces on strongly curved warps!!).
  - Re-audit the LARRY `8/8` fold empirical test: remember the Explorer/Auditor *artificially warped* LARRY SPRING coordinates to test pullback (`larry_warped_emp`)! Flag clearly whether LARRY is a **semi-synthetic warp-recovery test on real clonal vectors** rather than a native-embedding discovery!
- **`Track B CONJ-004` (Euclidean vs. Riemannian Freidlin–Wentzell LAP Phantom Hysteresis Loops):**
  - Independently check from Freidlin–Wentzell large-deviation theory: on a reversible SDE pushed forward by $y=\Phi(x)$, the true action is $\frac{1}{2}\int (\dot{y} - \tilde{F})^\top G^{-1}(\dot{y} - \tilde{F})\,dt$ (up to $O(D)$ Itô term), whereas naive Euclidean LAP replaces $G^{-1}$ with $I$. Independently verify with your own optimizer whether Euclidean LAP truly creates $O(0.1)$ phantom loop area on reversible warped double wells, and test whether the loop persists for *conformal* warps ($\kappa \equiv 1$) too!
- **`Track B CONJ-005` (Global Heteroclinic Flip vs. Local Fold/Pitchfork/Ghost $\Delta_{\mathrm{EWS\text{-}fate}}$):**
  - Audit the exact formula of $\Delta_{\mathrm{EWS\text{-}fate}}$ in `reproduce_track_b_audited.py`: check whether it relies on knowing ground-truth upstream/downstream window labels or clonal sister labels that may not be available in standard snapshot scRNA-seq, and test an adversarial **harder trap** (e.g., an asymmetric supercritical pitchfork with strong external bias, or a noise-induced bimodal switch, or an early-committed lineage without heteroclinic saddle)!

#### 4. Spot-Check of Rejected Leads (`REJ`) & Calibration Controls (`CAL`)
- Briefly audit whether ANY of the 5 rejected leads (`Track A REJ-001..003`, `Track B REJ-001..002`) were unfairly killed (false negative) or whether all 5 rejections were completely justified.

#### 5. Literature Novelty & "AI Slop vs. Genuine Science" Assessment
- For each of the 8 promoted conjectures, give an unsparing, honest peer-reviewer verdict on:
  - Is the claim genuinely `NOVEL`, `PARTIAL_EXTENSION`, `KNOWN_REDISCOVERY` (textbook math/physics dressed in bio language), or `OVERCLAIMED / FLAWED`?
  - Which 1–2 claims have real publishable journal potential (*PNAS*, *Nature Computational Science*, *PRX Life*, *PLoS Comput. Biol.*), and what exact additional experiments/derivations are still missing before submission?

#### 6. Required Deliverable (`codex_review/CODEX_INDEPENDENT_REVIEW.md`)
Write a thorough, bilingual-friendly (Chinese executive summary + technical English/Chinese details) review report to `codex_review/CODEX_INDEPENDENT_REVIEW.md` containing:
1. **Reproduction Audit Table** (Claimed vs. Codex-Recomputed numbers + pass/fail).
2. **Per-Conjecture Verdict Table** across all 8 `CONJ` entries with verdict in `{ENDORSE, NARROW_OR_REVISE, DOWNGRADE_TO_CALIBRATION, REJECT}`, exact technical reason, and any mathematical/code bugs discovered.
3. **Spot-Check Verdict on the 5 `REJ` Entries**.
4. **Prioritized Revision Plan** (if the author decides to turn Track A or Track B into a journal manuscript).
