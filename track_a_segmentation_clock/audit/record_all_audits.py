#!/usr/bin/env python3
"""
Record all 9 Zero-Trust Independent Red-Team Audits via `conjecture_pipeline.py record-audit`
and build the final standardized Conjecture Catalog (`build-catalog`).
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology")
TRACK = ROOT / "track_a_segmentation_clock"
CAMPAIGN = TRACK / "campaign"
AUDIT_DIR = TRACK / "audit" / "audit_payloads"
PIPELINE = ROOT / "conjecture-discovery-skill" / "scripts" / "conjecture_pipeline.py"
REPRO_REL = "repro_scripts/reproduce_track_a_audited.py"

AUDIT_DIR.mkdir(parents=True, exist_ok=True)

AUDITS = [
    # -------------------------------------------------------------------------
    # CAND-001 -> PROMOTED_CONJECTURE (SHARPLY NARROWED & DE-CONFOUNDED)
    # -------------------------------------------------------------------------
    {
        "candidate_id": "CAND-001",
        "lead_id": "LEAD-00001",
        "title": "Two-Component Detuning-Asymmetric Entrainment Amplitude Amplification in Mouse PSM: Spatial Wave-Flattening Plus Local Softening Resonance (q > 0)",
        "claim": (
            "Periodic Notch-inhibitor (DAPT) entrainment of mouse PSM explants (Sanchez et al. 2022, N=505 tracks across N=28 paired experimental dates) "
            "produces a baseline-normalized slow-vs-fast oscillation amplitude asymmetry (RelLate = detrended STD/mean: paired-date Spearman rho=+0.545, p=2.70e-3, "
            "n=5000 perm p=5.00e-3; matched-detuning 170m vs 120m ratio=3.20x, A_det=+0.523, MWU p=1.77e-7; HilbGrowth paired-date rho=+0.644, p=2.18e-4) that survives "
            "cumulative-DAPT controls (2:1 slow 10.0D 350m at 0.857 uM avg DAPT amplifies RelLate 1.64x CTRL vs 0.71x at 2.0D 120m [0.500 uM avg], ratio=2.32x, p=3.17e-4) "
            "and decomposes into two distinct scales: (1) a dominant 2D tissue-level spatial wave-synchronization boost in spreadout global ROIs (paired within-explant "
            "global/center GrowthRel jumps 2.17x from 0.904 at 130m to 1.961 at 170m, MWU p=0.0154, explaining >86% of the raw 170m/130m global gain), plus "
            "(2) a ~1.4x-1.9x local/3D softening-resonance amplification persisting in held-out 3D intactPSM tails across 8/8 independent paired dates (170m DAPT/CTRL "
            "RelLate=1.43x, HilbGrowth=1.87x, exact Wilcoxon p=7.81e-3), quantitatively matching positive non-isochronous shear (q > 0) in sheared Stuart-Landau and Lewis/Hes7 DDE models."
        ),
        "why_it_matters": (
            "Standard phase-only models of the vertebrate segmentation clock (Kuramoto, ReKu, ERIC) predict zero detuning-asymmetric amplitude amplification (A_det=0). "
            "Decomposing the Sanchez et al. (2022) dataset reveals both why whole-explant fluorescence shows a large 3.2x-5.4x macro-amplitude swing (mostly spatial wave-flattening "
            "plus minor baseline suppression) and why a robust 1.4x-1.9x intrinsic amplitude-phase softening signature survives in 3D intact tails and baseline-normalized readouts, "
            "requiring amplitude-phase non-isochronicity (q > 0) for accurate clock modeling."
        ),
        "evidence_summary": (
            "Independent re-extraction of all 42 raw TSV files (N=505 tracks) in raw_data/sanchez2022/: strict paired-date level (N=28 independent dates, zero-bandpass cubic/quadratic "
            "detrended RelLate=STD/mean) yields rho=+0.545 (p=2.70e-3, perm5000 p=5.00e-3; partial|baseline rho=+0.382, p=0.045), peak-to-trough RelAmp rho=+0.564 (p=1.79e-3, perm p=2.00e-3), "
            "and HilbGrowth rho=+0.644 (p=2.18e-4, perm p=2.00e-4; partial|baseline rho=+0.499, p=6.90e-3), while CTRL negative controls are strictly null (rho=+0.121, p=0.54). "
            "Matched-detuning 170m (n=34) vs 120m (n=14) CTRL-normalized RelLate is 2.264 vs 0.708 (3.20x, A_det=+0.523, MWU p=1.77e-7, perm p=2.00e-4). "
            "Cumulative-DAPT kill-test: 10.0D 350m (2:1 slow, T_osc=187m, avgDAPT=0.857 uM) beats 2.0D 120m (avgDAPT=0.500 uM) by 2.32x on RelLate (p=3.17e-4) and 1.96x on GrowthRel (p=3.11e-3). "
            "Outputs: audit/attack1_sanchez_summary.json, audit/attack1b_sanchez_forensics.json, audit/attack1_center_vs_global_matched.csv."
        ),
        "orthogonal_summary": (
            "Confirmed across (1) held-out 3D intactPSM tails (N=8 independent paired dates, n=56 tails: 8/8 dates >1.0 on RelLate [med 1.43x, Wilcoxon p=7.81e-3] and HilbGrowth [1.87x, p=7.81e-3]), "
            "(2) paired centerROI vs globalROI decomposition (28/29 explants matched; CTRL-normalized centerROI double-ratio 170m/130m = 1.62x on RelLate & HilbGrowth while spatial global/center factor = 2.17x, p=0.0154), "
            "(3) unperturbed CTRL explants (N=118: Spearman(T_hilb, RelLate)=+0.238, p=9.44e-3), and (4) three orthogonal dynamical formulations (sheared Stuart-Landau Engine 2 [2x dt diff 0.11%-0.82%], "
            "exact cubic resonance theory Engine 3, and stochastic biochemical Lewis/Hes7 DDE [1.25x slow/fast boost, p=1.51e-11])."
        ),
        "failure_boundaries": (
            "Explicitly narrows and corrects three Explorer overclaims: (1) Raw un-normalized amplitude (5.36x) is substantially inflated by 2D spatial wave-flattening in spreadout global ROIs "
            "(raw centerROI 170m/130m is flat at 1.05x RelLate and 0.66x GrowthAbs; spatial averaging explains >86% of raw 170m/130m global gain) and by duty-cycle suppression of mean LuVeLu "
            "fluorescence (ratio_baseline rho=+0.515, p=0.005); (2) Baseline-normalized RelLate dose-response increases with DAPT at BOTH 130m (rho=+0.664) and 170m (rho=+0.617) — it does NOT reverse sign; "
            "(3) Orthogonal Wnt reporter AXIN2 at 170m (n=5 vs 3, 1 date) shows null amplification (RelLate 1.09x, p=0.14; STD 0.98x, p=1.0), and MLN4924 130m has only n=2 trt / n=1 ctrl (1 date) so cannot "
            "independently establish 170m vs 130m asymmetry; (4) In single-cell isolated zebrafish Her1 (Webb 2016), intrinsic q>0 is NOT confirmed (CAND-002 falsified)."
        ),
        "verification_protocol": (
            "Measure single-cell-resolved LuVeLu/Hes7 nuclear oscillation amplitude (eliminating spatial ROI averaging) and baseline-corrected fold-change in 2D/3D mouse PSM entrained at "
            "matched detuning T_drive = 120m vs 170m with duty-cycle-matched cumulative DAPT concentration (e.g., 1.4 uM at 120m vs 2.0 uM at 170m, N>=6 paired dates). "
            "Conjecture is falsified if single-cell baseline-normalized RelAmp fails to exceed 1.15x at 170m vs 120m (p>=0.05) once spatial phase averaging is removed."
        ),
        "closest_prior_art": (
            "Sanchez et al. (2022, eLife 11:e79575) quantified 1:1 and 2:1 period/phase Arnold tongues and phase response curves (PRCs) on this dataset but did not analyze "
            "baseline-normalized detuning-asymmetric amplitude amplification or decompose 2D spatial wave-synchronization vs local/3D softening resonance; "
            "Mochulska/Francois et al. (2024, PRX Life 2:043008) modeled frequency memory in phase-only/period-adaptation frameworks without radial shear amplitude amplification."
        ),
        "primary_p_value": 0.002703,
        "perm_p_value": 0.0050,
        "effect_size_summary": "Paired-date (N=28) RelLate rho=+0.545 (170m/120m=3.20x); global/center spatial=2.17x; 3D intactPSM (N=8 dates)=1.43x-1.87x (8/8)",
        "replicate_unit": "N=28 paired experimental dates (spreadout) & N=8 paired dates (3D intactPSM)",
        "null_model_pass": True,
        "artifact_checklist_pass": True,
        "orthogonal_evidence_pass": True,
        "independent_repro_pass": True,
        "novelty_tier": "NOVEL",
        "repro_script_path": REPRO_REL,
        "artifact_checks": {
            "A1_convergence": "PASS: Engine 2 SL 2x dt diff 0.11%-0.82%; empirical zero-bandpass STD, peak-to-trough, and Hilbert all agree",
            "A2_multiseed": "PASS: N=28 independent dates (spreadout) and N=8 paired dates (intactPSM, 8/8 >1.0)",
            "A3_clipping_denom": "PASS: Explicit RelLate=STD/mean and partial|baseline controls rule out denominator collapse or mean fluorescence drift",
            "A4_pseudoreplication": "PASS: Strict paired experimental date level (N=28 and N=8 dates), zero timepoint pooling",
            "A5_boundary_fov": "PASS_WITH_NARROWING: Paired centerROI vs globalROI (28/29 matched explants) explicitly quantified spatial wave-averaging fraction (>86% of raw 170m/130m global jump) and narrowed claim accordingly",
            "A6_scale_invariance": "PASS: Survives raw STD, scale-invariant CV (RelLate=STD/mean), within-explant GrowthRel (late/early), and Hilbert growth",
            "A7_bio_confounders": "PASS: Cumulative DAPT duty-cycle kill-test (10.0D 350m [0.857 uM] vs 2.0D 120m [0.500 uM], p=3.17e-4) refutes pure Notch-inhibition artifact",
            "A8_circularity": "PASS: Zero post-hoc exclusions; null AXIN2 and small-n MLN4924 transparently documented"
        },
        "auditor_notes": (
            "PROMOTED ONLY AFTER STRICT RED-TEAM NARROWING. Attack #1 exposed that Explorer's raw 5.36x claim mixed spatial wave-flattening in 2D spreadout global ROIs "
            "(global/center GrowthRel jumps 2.17x at 170m vs 130m, p=0.0154; raw centerROI is flat) and duty-cycle baseline suppression (ratio_baseline rho=+0.515, p=0.005) "
            "with genuine local amplification, and refuted Explorer's reversed 130m dose-slope and MLN4924 claims. However, the baseline-normalized paired-date effect (N=28 dates, "
            "RelLate rho=+0.545, p=2.70e-3, perm p=5.0e-3), the cumulative-DAPT kill-test (10.0D 350m vs 2.0D 120m, p=3.17e-4), and 8/8 paired dates in held-out 3D intactPSM "
            "(RelLate 1.43x, HilbGrowth 1.87x, p=7.81e-3) survive every attack cleanly as a two-component tissue + local softening-resonance law."
        ),
    },
    # -------------------------------------------------------------------------
    # CAND-002 -> REJECTED (FALSIFIED: PEAK-SPLITTING + SHARED-ENDPOINT + DRIFT)
    # -------------------------------------------------------------------------
    {
        "candidate_id": "CAND-002",
        "lead_id": "LEAD-00003",
        "title": "Directed Cycle-to-Cycle Amplitude-to-Next-Period Coupling Diagnoses Intrinsic Positive Isochron Shear in Single Zebrafish PSM Cells",
        "claim": (
            "Explorer claimed that in N=147 isolated zebrafish Her1-YFP PSM cells (Webb et al. 2016), cycle amplitude A_k causally predicts subsequent period T_{k+1} "
            "(med rho=+0.300, p=2.39e-9) with positive asymmetry AT-TA=+0.338, confirming intrinsic positive shear q>0."
        ),
        "why_it_matters": "Falsification protects against mistaking high-pass peak-splitting, shared-endpoint noise, and non-stationary culture drift for intrinsic cellular isochron shear.",
        "evidence_summary": (
            "Independent re-audit of raw_data/webb2016_her1.xlsx (147/147 verified avg-bkg==sub triplets across 4 days): "
            "(1) Clean Gaussian peak detection matching Webb's published 442 cycles (402 cycles, T=80.3+-17.0m): shared_AT flips negative (-0.177, p=0.585; vs n=1000 AR(6) p=0.911; vs n=1000 FFT p=0.573), "
            "asym AT-TA=0.000 (p=0.887), zero-trough-overlap Arise->T_after=-0.354 (0/4 days positive), and detrended peak height yp_det->T_next=0.000 (p=0.560, vs FFT p=1.000); "
            "(2) Same-cycle A_shared vs T in ZERO-SHEAR AR(6) (+0.420) and FFT (+0.400) surrogates is 2x larger than real data (+0.211), proving peak-detection slew-rate artifact; "
            "(3) Explorer's SavGol(61,2) high-pass over-split traces into 1,087 cycles (2.46x Webb's 442 cycles!), creating symmetric shared-peak coupling (Arise->T_before=+0.371 equals Arise->T_after=+0.378); "
            "(4) Removing shared endpoints + linear detrending/differencing even inside Explorer's SavGol(61,2) extractor collapses ALL THREE zero-overlap metrics to zero or negative "
            "(strict_yp_lag1: detrend 0.000 [p=0.76], diff -0.103 [p=0.17]; strict_Arise_lag1: -0.086 [p=0.18], diff -0.250 [p=0.008]; strict_Ashared_lag2: -0.300 [p=0.037], diff -0.200 [p=0.005]); "
            "(5) Cross-cell cycle-index matched null (n=2,000, pairing Cell i's amplitude with DIFFERENT Cell j's period) reproduces the raw positive lag on Webb-matched prom=0.08 "
            "(OBS +0.316 vs Cross-Cell +0.200, p=0.266) because amplitude peaks at cycle 2 while period slows through cycle 4; "
            "(6) Zero-peak-detector Hilbert instantaneous Spearman(A(t), omega(t)) across all N=147 cells is +0.0706 (p=0.029) — OPPOSITE sign to q>0."
        ),
        "orthogonal_summary": "Fails across all non-overlapping definitions, fails n=1000 AR(6)/FFT surrogates, fails n=2000 cross-cell drift null, fails 4/4 day replication, and reverses sign under peak-free Hilbert analysis.",
        "failure_boundaries": "Completely fails once shared peaks, SavGol(61,2) 2.46x peak over-splitting, and non-stationary bell-shaped amplitude/period-slowing drift are removed.",
        "verification_protocol": "Reproduced directly by audit/audit_attack2_webb2016.py, audit/audit_attack2b_webb_peak_artifact.py, audit/audit_attack2c_webb_drift_killtest.py, and campaign/repro_scripts/reproduce_track_a_audited.py.",
        "closest_prior_art": "Webb et al. (2016, eLife 5:e08438, Fig. 2-S1D) originally reported no cycle-level amplitude-period correlation and modeled isolated Her1 cells with q=0; our red-team audit upholds Webb's null result.",
        "primary_p_value": 0.585,
        "perm_p_value": 0.5734,
        "effect_size_summary": "Clean shared_AT=-0.177 (p=0.585); SavGol zero-overlap detrended yp_lag1=0.000 (p=0.76); Cross-cell drift null p=0.266",
        "replicate_unit": "N=147 isolated zebrafish Her1 cells across N=4 independent experimental days",
        "null_model_pass": False,
        "artifact_checklist_pass": False,
        "orthogonal_evidence_pass": False,
        "independent_repro_pass": True,
        "novelty_tier": "ARTIFACT_OR_FALSE",
        "repro_script_path": REPRO_REL,
        "artifact_checks": {
            "A1_convergence": "FAIL: Effect reverses sign across smoothing/prominence settings (+0.300 at SavGol61 1087 cycles -> -0.177 at clean Gaussian 402 cycles)",
            "A2_multiseed": "FAIL: Only 2/4 days positive for shared_AT and 0/4 days positive for zero-trough-overlap Arise->T_after on clean peaks",
            "A3_clipping_denom": "N/A",
            "A4_pseudoreplication": "PASS (cell-level & day-level checked)",
            "A5_boundary_fov": "N/A",
            "A6_scale_invariance": "FAIL: Zero-peak-detector Hilbert rho(A,omega)=+0.071 has OPPOSITE sign to q>0",
            "A7_bio_confounders": "FAIL: Non-stationary bell-shaped culture amplitude (peaks k=2) vs period slowing (peaks k=4-5) reproduced by cross-cell null (p=0.266)",
            "A8_circularity": "FAIL: Shared-endpoint peak p_{k+1} + SavGol(61,2) 2.46x peak over-splitting induced symmetric coupling (Arise->T_before=+0.371 vs Arise->T_after=+0.378); zero-overlap detrended/differenced metrics collapse to <=0"
        },
        "auditor_notes": (
            "REJECTED / DECISIVELY FALSIFIED ON GATES 1, 2, 3 & 5. Attack #2 proved the Explorer's +0.300 signal was a triple artifact of: (1) SavGol(61,2) high-pass peak over-splitting "
            "(1,087 vs Webb's 442 cycles), (2) shared-endpoint peak p_{k+1} leakage (symmetric Arise->T_before=+0.371 vs Arise->T_after=+0.378; zero-overlap detrended/diff metrics drop to 0.000 to -0.300), "
            "and (3) non-stationary population drift (amplitude peaking at cycle 2 while period slows through cycle 4, reproduced by n=2,000 cross-cell shuffled null p=0.266). "
            "Zero-peak Hilbert gives +0.071 (opposite sign to q>0). Webb et al. (2016)'s original null conclusion stands."
        ),
    },
    # -------------------------------------------------------------------------
    # CAND-003 -> PROMOTED_CONJECTURE (PARTIAL_EXTENSION, MUTUAL CANCELLATION PROVED)
    # -------------------------------------------------------------------------
    {
        "candidate_id": "CAND-003",
        "lead_id": "LEAD-00004",
        "title": "Unified Delay-Tolerance Compression and Mutual Cancellation Law: Nonreciprocal Biharmonic ERIC Coupling and Intrinsic Isochron Shear Additively Shift Critical Delay to pi/2 - arctan(q + alpha)",
        "claim": (
            "In delay-coupled 2D segmentation clock oscillator lattices in the stiff-limit-cycle regime (mu >> K), explicit nonreciprocal biharmonic ERIC coupling (alpha, Roy & Francois 2026) "
            "and 100%-reciprocal diffusive coupling of sheared Stuart-Landau oscillators (q) combine additively into a single critical delay stability boundary Omega*tau_c(q, alpha) = pi/2 - arctan(q + alpha), "
            "compressing intercellular Notch delay tolerance by 30%-50% whenever q + alpha > 0, collapsing 32 independent 2D (q, alpha, tau) regimes onto M_delay = cos(Omega*tau + arctan(q + alpha)) "
            "(Spearman rho=+0.974, p=6.79e-21, n=5000 perm p=2.00e-4 vs naive cos(Omega*tau) rho=+0.762), and predicting exact mutual cancellation when q + alpha = 0 (rescuing 2D synchrony at tau=0.22 "
            "from R=0.016 [pure q=+0.6] and R=0.011 [pure alpha=+0.6] back to R=0.992 [(+0.6, -0.6)] and R=0.988 [(-0.6, +0.6)], MWU p=3.97e-3, matching (0, 0) R=0.992 to 3 decimal places)."
        ),
        "why_it_matters": (
            "Unifies two seemingly distinct biophysical ingredients of vertebrate segmentation clock models — explicit nonreciprocal Notch phase coupling (Roy & Francois 2026) and reciprocal diffusive "
            "coupling of non-isochronous cellular limit cycles (q > 0) — showing they are mathematically indistinguishable at the delay-stability boundary and act additively to shrink physiological "
            "delay tolerance. Conversely, negative coupling asymmetry (alpha < 0) can cancel positive cellular shear (q > 0) to restore delay robustness, providing a concrete synthetic clock design rule."
        ),
        "evidence_summary": (
            "Independent from-scratch 2D (12x12 periodic lattice, mu=4.0, K=1.5, n=5 seeds/regime, 2x dt convergence 0.06% at dt=0.005 vs 0.0025, zero clipping) test of 8 (q, alpha) combinations x 4 delays "
            "(N=32 regimes): pure shear (+0.6, 0) and pure ERIC (0, +0.6) both collapse at tau=0.22 (R=0.016 and 0.011 vs baseline (0,0) R=0.992); additive (+0.6, +0.6) collapses already at tau=0.10 (R=0.189); "
            "mutual cancellation (+0.6, -0.6) and (-0.6, +0.6) completely restore synchrony at tau=0.22 (R=0.992 and 0.988, p=3.97e-3) and tau=0.28 (R=0.987 and 0.975, identical to (0,0) R=0.987). "
            "Dimensionless margin M_delay = cos(Omega*tau + arctan(q + alpha)) achieves Spearman rho=+0.9740 (p=6.79e-21, n=5000 perm p=2.00e-4) vs naive cos(Omega*tau) rho=+0.7621. "
            "Outputs: audit/attack4_sims_summary.json, audit/attack4e_stats_polish.json."
        ),
        "orthogonal_summary": (
            "Verified across three independent formulations: (1) analytical phase reduction & linear stability (H'_eff(-Omega*tau) = cos(Omega*tau) - (q+alpha)sin(Omega*tau) = 0), "
            "(2) independent 2D delayed sheared SL + biharmonic ERIC lattice simulator with simultaneous (q, alpha) cancellation (N=32 regimes, rho=+0.974), and "
            "(3) Explorer's 1D ring Phase ABM + 1D SL + 2D 14x14 OOD lattice (N=76 regimes, rho=+0.911, p=3.84e-30; tau=0.28 rescue by negative alpha/q p=1.08e-3)."
        ),
        "failure_boundaries": (
            "Explicitly mapped by Red-Team Attack #4C soft-mu sweep (tau=0.16, q=+1.0, K=1.5): the phase-reduction law Omega*tau_c = pi/2 - arctan(q + alpha) requires stiff radial relaxation (mu >> K; "
            "at mu=4.0, R collapses to 0.033 with |z|=0.79). At soft radial stiffness (mu <= K: mu=1.0 -> R=0.954, |z|=0.69; mu=0.5 -> R=0.919, |z|=0.26), delay-induced amplitude contraction shrinks "
            "effective nonlinear shear (q_eff ~ q*|z|^2 << q), paradoxically shifting phase destabilization upward while driving the tissue toward oscillation/amplitude death (|z| -> 0). "
            "Also requires collective frequency Omega(tau) (not bare omega_0) in M_delay when K*tau is non-negligible."
        ),
        "verification_protocol": (
            "Test in a mechanistic delayed negative-feedback biochemical oscillator network (e.g., coupled Hes7/Delta-Notch DDE with tunable Hill shear and asymmetric Notch ligand-receptor phase response) "
            "by measuring critical intercellular coupling delay tau_c across independently varied intrinsic shear q and coupling asymmetry alpha. Conjecture is falsified if positive q and alpha fail to "
            "compress Omega*tau_c below pi/2 monotonically or if opposing (q, alpha) signs fail to partially cancel in the stiff-limit-cycle regime."
        ),
        "closest_prior_art": (
            "Earl & Strogatz (2003, PRE 67:036204) proved general linear stability KH'(-Omega*tau)>0 for delayed phase networks; Kuramoto (1984) proved diffusive SL phase reduction yields Sakaguchi lag arctan(q); "
            "D'Huys et al. (2010, Chaos 20:043127) derived cos(theta + arctan(beta) - Omega*tau)>0 for delayed sheared SL oscillators; Morelli et al. (2009) studied reciprocal delayed Kuramoto in PSM; "
            "Roy & Francois (2026) introduced biharmonic ERIC coupling without delay. Our novel extension (PARTIAL_EXTENSION) unifies biharmonic ERIC alpha with reciprocal SL shear q into the exact additive "
            "and mutually cancellable law arctan(q + alpha) in 2D delayed segmentation clock tissues and maps its soft-mu amplitude-death breakdown."
        ),
        "primary_p_value": 6.789e-21,
        "perm_p_value": 0.0002,
        "effect_size_summary": "32-regime 2D M_delay rho=+0.974 (vs naive +0.762); mutual cancellation (+0.6,-0.6) rescues R: 0.016/0.011 -> 0.992",
        "replicate_unit": "N=32 independent 2D (q, alpha, tau) parameter regimes (5 independent random seeds each)",
        "null_model_pass": True,
        "artifact_checklist_pass": True,
        "orthogonal_evidence_pass": True,
        "independent_repro_pass": True,
        "novelty_tier": "PARTIAL_EXTENSION",
        "repro_script_path": REPRO_REL,
        "artifact_checks": {
            "A1_convergence": "PASS: Independent 2x dt check (dt=0.005 vs 0.0025) rel diff = 0.06% (<2%)",
            "A2_multiseed": "PASS: 5 independent seeds per regime across all 32 2D regimes, steady-state verified",
            "A3_clipping_denom": "PASS: Zero numerical clipping or blowup across all runs; |z| explicitly tracked to map amplitude death",
            "A4_pseudoreplication": "PASS: Inference conducted over N=32 independent parameter regimes and seed-level replicates",
            "A5_boundary_fov": "PASS: Holds identically on 1D rings, 2D periodic 12x12, and 2D 14x14 lattices",
            "A6_scale_invariance": "PASS: Dimensionless formulation in terms of Omega*tau, q, alpha, and mu/K",
            "A7_bio_confounders": "N/A (theoretical/computational law)",
            "A8_circularity": "PASS: Novel mutual-cancellation test (+0.6,-0.6) and (-0.6,+0.6) predicted a priori from theory and verified to 3 decimal places"
        },
        "auditor_notes": (
            "PROMOTED AS PARTIAL_EXTENSION AFTER PASSING ALL 5 GATES + NEW MUTUAL CANCELLATION PROOF. Literature audit properly credits Earl & Strogatz (2003), Kuramoto (1984), "
            "and D'Huys et al. (2010, Chaos) for individual delayed-phase and sheared-SL stability ingredients, while verifying that the exact additive unification & mutual cancellation "
            "Omega*tau_c = pi/2 - arctan(q + alpha) connecting Roy & Francois (2026) biharmonic ERIC coupling and reciprocal sheared SL oscillators in 2D tissues — plus the soft-mu "
            "amplitude-contraction breakdown mapped in Attack #4C — is a rigorous, non-trivial extension."
        ),
    },
    # -------------------------------------------------------------------------
    # CAND-004 -> PROMOTED_CONJECTURE (NOVEL, SHARPENED WITH 2*ReKu & NOISE BOUNDARY)
    # -------------------------------------------------------------------------
    {
        "candidate_id": "CAND-004",
        "lead_id": "LEAD-00006",
        "title": "Delay-Induced Dead-Zone Collapse of Rectified Kuramoto (ReKu) Coupling (Even at 2x Matched Stiffness) and Specific Mobility-Mediated Stochastic Rescue Beyond Intrinsic Phase Noise",
        "claim": (
            "Under nonreciprocal Rectified Kuramoto coupling H_+(dphi) = max(0, sin(dphi)) (Ho et al. 2024), any nonzero intercellular coupling delay tau > 0 traps the synchronized state "
            "inside the zero-coupling dead zone (sin(-Omega*tau) < 0 => K_eff(0) = 0), severely degrading static 2D off-lattice synchrony even at tau=0.08*T_0 and even at 2x stiffness-matched "
            "coupling 2*H_+ (Phase ABM: ReKu R=0.538, 2*ReKu R=0.663 vs Kuramoto 0.917, MWU p=6.57e-4 & 2.90e-3; finite-amplitude SL: ReKu 0.577, 2*ReKu 0.598 vs Kuramoto 0.924, p=6.57e-4 & 1.10e-3). "
            "Intrinsic cellular phase noise sigma_theta alone on static tissues CANNOT rescue this dead zone (Phase ABM peaks at 0.348; SL peaks at 0.581 before collapsing). By contrast, cell mobility "
            "(D_cell=1.5) convolves the C^0 kink into a smooth ERIC-like kernel and delivers a massive, kernel-specific rescue in BOTH orthogonal off-lattice engines (Phase ABM: ReKu 0.538->0.923 [+0.385, "
            "p=9.13e-5, DiD interaction vs Kuramoto +0.311, MWU p=1.81e-3, n=5000 perm p=8.40e-3]; SL: ReKu 0.577->0.950 [+0.373, p=1.23e-4, DiD +0.302, p=8.53e-4] and 2*ReKu 0.598->0.964 [+0.365, "
            "p=9.13e-5, DiD +0.294, p=1.10e-3])."
        ),
        "why_it_matters": (
            "Ho et al. (2024, PNAS) proposed ReKu to explain winner-takes-it-all mouse PSM synchronization at tau=0 and rejected delayed coupling, while Uriu et al. (2010, 2019) showed cell mixing "
            "speeds up smooth reciprocal Kuramoto synchronization. This conjecture uncovers a hidden biophysical failure mode of ReKu under physiological Notch transmission delays (tau > 0) that persists "
            "even after 2x stiffness matching and cannot be cured by intrinsic transcriptional noise alone, revealing that mesenchymal PSM cell mobility uniquely acts as a stochastic regularizer converting "
            "singular ReKu dynamics into smooth ERIC-like synchronization."
        ),
        "evidence_summary": (
            "Independent zero-grid 2D continuous off-lattice Brownian agent simulations (N=80-100 agents, r_c=1.9, tau=0.08, n=10 paired random seeds/condition, 2x dt convergence 0.00% at dt=0.005 vs 0.0025): "
            "In Phase ABM, static ReKu (0.538+-0.247) and stiffness-matched 2*ReKu (0.663+-0.279) collapse far below Kuramoto (0.917+-0.132; MWU p=6.57e-4 and 2.90e-3). Turning on mobility D_cell=1.5 lifts "
            "ReKu by +0.385 to 0.923+-0.007 (p=9.13e-5, perm5000 p=2.0e-4) and 2*ReKu by +0.282 to 0.945+-0.005 (p=9.13e-5) — a 5.2x larger gain than Kuramoto (+0.074; DiD interaction=+0.311, MWU p=1.81e-3, "
            "perm5000 p=8.40e-3). Sweeping static intrinsic noise sigma_theta in {0.05, 0.25, 0.60, 1.10} at D_cell=0 never rescues static ReKu (0.305->0.341->0.348->0.201). "
            "Outputs: audit/attack4_sims_summary.json, audit/attack4e_stats_polish.json."
        ),
        "orthogonal_summary": (
            "Confirmed independently in three orthogonal formulations: (1) zero-grid 2D off-lattice finite-amplitude Stuart-Landau Brownian agents (n=10 seeds: static ReKu 0.577 & 2*ReKu 0.598 vs Kuramoto 0.924 "
            "[p=6.57e-4 & 1.10e-3]; mobility D=1.5 rescues ReKu to 0.950 [DiD=+0.302, p=8.53e-4] and 2*ReKu to 0.964 [DiD=+0.294, p=1.10e-3]; static noise sweep peaks at 0.581), "
            "(2) exact 64-node Gauss-Hermite analytical smoothing theory (Engine 3 Law B2: delayed K_eff(tau=0.05) lifts non-monotonically from 0.000 -> 0.275 at sigma*=0.80 rad), and "
            "(3) 2D 20x20 discrete lattice with frequency gradient (Explorer Engine 1: mobility uniquely reduces ReKu vortices by -8.2 at tau=0.08 while boosting transverse coherence +139%)."
        ),
        "failure_boundaries": (
            "Explicitly sharpened by Red-Team Attack #4B: (1) In homogeneous continuous off-lattice tissues without frequency gradients, mobile ReKu (0.923) and 2*ReKu (0.945) are rescued from collapse "
            "but do NOT globally outperform mobile Kuramoto (0.991) — Explorer's '#1 transverse coherence' advantage is specific to 2D frequency-gradient/vortex regimes; "
            "(2) At high intrinsic cellular noise (sigma_theta >= 1.10), even mobile unscaled ReKu degrades sharply (Phase ABM R=0.177 vs Kuramoto 0.683; SL R=0.476 vs 0.798), though 2*ReKu retains partial "
            "coherence (0.551-0.760); (3) At excessive mobility (D_cell -> inf), well-mixed homogenization erases physiological anterior-posterior traveling phase waves."
        ),
        "verification_protocol": (
            "In mouse PSM reaggregate mixing assays (Ho et al. 2024 assay) combined with pharmacological perturbation of cell motility (e.g., Blebbistatin / ROCK inhibitor Y-27632 reducing D_cell) "
            "and Notch signaling delay (e.g., Lfng/Dll1 intronic length mutants increasing tau), test whether reducing cell motility disproportionately collapses collective synchronization in intact "
            "ahead-wins coupling regimes compared to delay-shortened mutants. Conjecture is falsified if static (low-motility) PSM explants with increased Notch delay maintain high synchrony equal to mobile controls."
        ),
        "closest_prior_art": (
            "Ho et al. (2024, PNAS 121:e2401604121) introduced ReKu at tau=0 and dismissed delayed coupling without analyzing delayed ReKu or cell mobility; "
            "Uriu et al. (2010 PNAS; 2014; 2019 PRE 99:062207) studied cell mixing for smooth reciprocal Kuramoto oscillators with delay, where K_eff(0) > 0 already holds statically. "
            "The delay-induced dead-zone collapse of ReKu (persisting at 2*ReKu), the failure of intrinsic phase noise alone to cure it, and its specific mobility-mediated smoothing rescue are NOVEL."
        ),
        "primary_p_value": 0.00181,
        "perm_p_value": 0.00840,
        "effect_size_summary": "2D off-lattice DiD mobility rescue (ReKu - Kuramoto): +0.311 Phase ABM (p=1.81e-3), +0.302 SL (p=8.53e-4); 2*ReKu SL DiD=+0.294 (p=1.10e-3)",
        "replicate_unit": "N=10 independent random-seed off-lattice 2D agent realizations per regime (Phase ABM & SL)",
        "null_model_pass": True,
        "artifact_checklist_pass": True,
        "orthogonal_evidence_pass": True,
        "independent_repro_pass": True,
        "novelty_tier": "NOVEL",
        "repro_script_path": REPRO_REL,
        "artifact_checks": {
            "A1_convergence": "PASS: Independent 2x dt check on mobile delayed off-lattice ReKu (dt=0.005 vs 0.0025): rel diff = 0.00% (<2%)",
            "A2_multiseed": "PASS: 10 independent random-IC seeds per regime in both Phase ABM and Stuart-Landau",
            "A3_clipping_denom": "PASS: Zero numerical clipping or blowup; explicitly checked finite-amplitude SL |z| stability",
            "A4_pseudoreplication": "PASS: Inference strictly at independent realization (seed) level (n=10 seeds/group)",
            "A5_boundary_fov": "PASS: Periodic continuous 2D off-lattice box eliminates discrete lattice-swap artifacts",
            "A6_scale_invariance": "PASS: Tested both unscaled ReKu and 2x linear-slope stiffness-matched 2*ReKu — dead-zone collapse & mobility rescue hold for both",
            "A7_bio_confounders": "PASS: Explicitly separated intrinsic cellular noise sigma_theta (fails to rescue) from cell mobility D_cell (rescues) and proved DiD > Kuramoto",
            "A8_circularity": "PASS: Narrowed overbroad '#1 vs Kuramoto' claim to homogeneous-tissue rescue + DiD interaction; documented high-noise failure boundary"
        },
        "auditor_notes": (
            "PROMOTED AS NOVEL AFTER PASSING ALL 5 GATES + STIFFNESS-MATCHED & NOISE-ABLATION KILL-TESTS. Attack #4B proved the dead-zone collapse is NOT a half-stiffness artifact "
            "(2*ReKu collapses identically to ReKu at tau=0.08 in both Phase ABM and finite-amplitude SL), proved intrinsic cellular phase noise sigma_theta alone cannot rescue static ReKu, "
            "and proved mobility rescue has a statistically significant positive Difference-in-Differences interaction over Kuramoto in BOTH Phase ABM (DiD=+0.311, p=1.81e-3, perm p=8.40e-3) "
            "and Stuart-Landau (DiD=+0.302, p=8.53e-4; 2*ReKu DiD=+0.294, p=1.10e-3). Narrowed Explorer's claim to drop homogeneous-box supremacy over Kuramoto and document high-noise breakdown."
        ),
    },
    # -------------------------------------------------------------------------
    # CAND-005 -> REJECTED (FALSIFIED: 1D MONOCLONAL COALESCENCE + 97.5% BURST LOCKSTEP)
    # -------------------------------------------------------------------------
    {
        "candidate_id": "CAND-005",
        "lead_id": "LEAD-00007",
        "title": "Species-Timescale Scaling (T_M/T_0)^2, Clonal-Advection-Gating Synergy, and Shear-Amplified Mitotic Collapse Reconcile Hammond (2025) vs. van Oostrom (2026)",
        "claim": (
            "Explorer claimed pairing clock-phase gating with clonal daughter-insertion advection rescues delayed mitotic collapse (R_loc: 0.646 -> 0.928 clonal -> 0.979 clonal+gated, "
            "R_glob: 0.590 -> 0.826 -> 0.908) alongside species (T_M/T_0)^2 scaling and shear-amplified mitotic collapse."
        ),
        "why_it_matters": "Exposes a subtle agent-based modeling artifact where 1D monoclonal coalescence plus deterministic daughter cell-cycle reset creates an unphysical whole-tissue synchronized mitotic burst.",
        "evidence_summary": (
            "Independent surgical forensics (audit/audit_attack4_sims.py & audit/audit_attack4d_cand005_forensics.py) reproducing Explorer's exact K=1.6, 4-neighbor, tau=0.16, T_M=0.45 regime "
            "(and fixing an ascending-index overwrite bug in Explorer's matched_controls_audit.py line 210): "
            "(1) Explorer's 0.665 -> 0.938 -> 0.980 rescue occurs ONLY under deterministic identical cell-cycle reset (`cc_age=0` on both mother & daughter), which drives 100% 1D monoclonal "
            "coalescence (`clones_left = 1.0/80`) AND an unphysical whole-tissue mitotic lockstep burst (`maxM_burst = 97.5%` of all 80 cells arresting simultaneously so relative phase lag = 0!); "
            "(2) Pure sister-copying control with ZERO intercellular coupling (`K=0`) already yields `R_glob=0.635, R_loc=0.784` (exceeding coupled `static_unc` 0.593/0.665!), proving sister-copying confounding; "
            "(3) Adding realistic biological cell-cycle variability (35% CV jitter) or Poisson mitosis COMPLETELY DESTROYS the rescue in 1D (`clonal_gated R_glob=0.362, R_nonsis=0.101` vs `static_unc R_glob=0.593, R_loc=0.665`; "
            "Poisson `clonal_gated R_glob=0.173`); "
            "(4) In 2D (14x14) with realistic lateral cell mixing (`r_swap=1.0`) + 35% cell-cycle jitter, `clonal_gated` (`R_glob=0.458, R_loc=0.399, R_nonsis=0.342`) is WORSE than `static_unc` (`R_glob=0.664, R_loc=0.540`)!"
        ),
        "orthogonal_summary": "Fails completely in 2D tissues with realistic cell mixing and fails in 1D once realistic 35% cell-cycle variability or Poisson division timing replaces deterministic clonal lockstep.",
        "failure_boundaries": "The claimed clonal-advection-gating synergy exists exclusively as a 1D deterministic monoclonal-lockstep artifact; meanwhile, the surviving species T_M/T_0 anti-phase peak (T_M = T_0/2 vs small T_M) was already published by Hammond et al. (2025, eLife 106316, Fig. 6E & S3B).",
        "verification_protocol": "Reproduced directly by audit/audit_attack4_sims.py, audit/audit_attack4d_cand005_forensics.py, and campaign/repro_scripts/reproduce_track_a_audited.py.",
        "closest_prior_art": "Hammond et al. (2025, eLife 106316, Fig. 6E & Fig. 6-S3B) already established that mitosis is maximally deleterious at T_M = T_0/2 (15m/30m in zebrafish) and benign at small T_M/T_0; shear/nonreciprocal delay sensitivity is a direct corollary of CAND-003/CAND-004.",
        "primary_p_value": 0.9591,
        "perm_p_value": 0.9591,
        "effect_size_summary": "1D clonal_gated w/ 35% jitter R_glob=0.362 vs static 0.593 (FAILS); 2D swap=1 jitter 0.458 vs static 0.664 (REVERSES); K=0 uncoupled R_loc=0.784",
        "replicate_unit": "N=6-8 independent random seeds across 1D (N=60-80) and 2D (14x14) topologies",
        "null_model_pass": False,
        "artifact_checklist_pass": False,
        "orthogonal_evidence_pass": False,
        "independent_repro_pass": True,
        "novelty_tier": "ARTIFACT_OR_FALSE",
        "repro_script_path": REPRO_REL,
        "artifact_checks": {
            "A1_convergence": "FAIL: Ascending-index overwrite bug in Explorer matched_controls_audit.py line 210 during simultaneous divisions",
            "A2_multiseed": "FAIL: Rescue vanishes completely once deterministic identical cc_age reset is replaced by realistic 35% cell-cycle variability or Poisson timing",
            "A3_clipping_denom": "PASS",
            "A4_pseudoreplication": "FAIL: 1D clonal insertion collapses 80 independent lineages to 1.0/80 clone (100% clonal coalescence)",
            "A5_boundary_fov": "FAIL: 1D open-end advection forces monoclonal fixation; in 2D with cell mixing (r_swap=1) + jitter, clonal_gated underperforms static_unc (0.458 vs 0.664)",
            "A6_scale_invariance": "FAIL: R_loc inflated by sister-copying even at K=0 uncoupled (0.784 > static coupled 0.665) while R_nonsis collapses to 0.101-0.342",
            "A7_bio_confounders": "FAIL: Unphysical 97.5% whole-tissue simultaneous M-phase burst lockstep drives Explorer's 0.979",
            "A8_circularity": "FAIL: Sister-copying metric circularity + remaining T_M/T_0 anti-phase peak is already in Hammond et al. (2025)"
        },
        "auditor_notes": (
            "REJECTED / DECISIVELY FALSIFIED ON GATES 1, 2, 3 & 5. Attack #4A & #4D uncovered the exact mechanism behind Explorer's dramatic 0.646 -> 0.979 rescue: "
            "(1) 1D anterior-ejection clonal insertion collapses the entire 80-cell array into 1 single clone (1.0/80), (2) Explorer's deterministic identical `cc_age=0` reset causes "
            "97.5% of the entire tissue to halt in M-phase simultaneously (eliminating relative phase lag artificially!), and (3) even at K=0 (zero coupling!) sister-copying gives R_loc=0.784. "
            "Introducing realistic 35% cell-cycle variability completely collapses the rescue in 1D (0.362 vs static 0.593) and reverses it in 2D with mixing (0.458 vs static 0.664). "
            "The surviving T_M/T_0 anti-phase resonance observation is already published in Hammond et al. (2025, eLife)."
        ),
    },
    # -------------------------------------------------------------------------
    # CAND-006 -> REJECTED (FALSIFIED: NEBD OPTICAL DILUTION ARTIFACT + N=3 + KNOWN)
    # -------------------------------------------------------------------------
    {
        "candidate_id": "CAND-006",
        "lead_id": "LEAD-00008",
        "title": "In Vivo Mouse PSM Mitosis Displays Trough-Biased Gating and Clonal Sister-Pair Phase Memory Without Arrest Collapse, While Unstratified G1-S-Clock Locking Is Null",
        "claim": (
            "Explorer claimed van Oostrom et al. (2026) Fig 2B,C shows descending/trough clock-phase bias at mitosis (mean=+2.38 rad, z=-0.283, Rayleigh p=0.011) "
            "alongside clonal sister-pair phase coherence and unstratified G1-S null."
        ),
        "why_it_matters": "Exposes Nuclear Envelope Breakdown (NEBD) optical dilution as a critical imaging artifact in nuclear segmentation-clock reporters during mitosis.",
        "evidence_summary": (
            "Independent NEBD kill-test directly from raw_data/vanoostrom2026.zip (Fig 2B,C, n=62 interior divisions across N=3 mouse embryos, audit/attack3_vanoostrom_summary.json): "
            "(1) Peri-mitotic fluorescence profile shows clock reporter ch1 is ABOVE median BEFORE NEBD (dt=-3: z=+0.400, p=7.3e-3; dt=-2: z=+0.383, p=2.9e-3), then plunges -1.13 SD "
            "(p=1.39e-6) right at mitosis (dt=0: z=-0.627, p=1.97e-6; dt=+1: z=-0.776, p=5.21e-8) simultaneously with H2B chromatin condensation spike (ch2 dt=0: z=+0.759, p=2.98e-5) — "
            "a textbook NEBD nuclear-reporter dilution + mitotic rounding artifact; "
            "(2) Masking out the NEBD window [t_div-2 .. t_div+2] before Hilbert phase extraction COMPLETELY DESTROYS both the trough bias (z_masked=+0.031, Wilcoxon p=0.261) and circular "
            "phase-locking (pooled R collapses 0.288 -> 0.157, Rayleigh p=0.217; strict embryo-level N=3 R collapses 0.959 -> 0.561, exact p=0.414); "
            "(3) Strict pre-NEBD forward extrapolation (<= t_div-3 only) shifts mean phase to the OPPOSITE ascending/peak quadrant (sinusoid LSQ mean=-0.64 rad, pooled R=0.199, p=0.0929; "
            "embryo-level N=3 p=0.0541); "
            "(4) Sister-pair coherence and clock-cell-cycle coupling on this exact dataset are already the published findings of van Oostrom et al. (Nov 2026, Dev. Cell) and Delaune et al. (2012)."
        ),
        "orthogonal_summary": "Fails NEBD masking control, reverses phase quadrant under pre-NEBD extrapolation, fails N=3 embryo-level significance, and shows null unstratified G1-S locking in both Mouse Fig 2F,G (R=0.028, p=0.95) and Human Axioloids Fig 7D,E (R=0.104, p=0.18).",
        "failure_boundaries": "The claimed trough-phase mitotic gating is an optical NEBD artifact at dt=0..+1 frames; remaining non-artifact observations (sister phase inheritance) are published prior art.",
        "verification_protocol": "Reproduced directly by audit/audit_attack3_vanoostrom2026.py and campaign/repro_scripts/reproduce_track_a_audited.py.",
        "closest_prior_art": "van Oostrom et al. (Nov 2026, Developmental Cell 61(11):2213-2227) published this exact dataset demonstrating clock-cell-cycle coupling; Delaune et al. (2012, Dev. Cell) established clonal sister-pair clock phase inheritance.",
        "primary_p_value": 0.217,
        "perm_p_value": 0.4144,
        "effect_size_summary": "NEBD-masked z=+0.031 (p=0.261), pooled R=0.157 (p=0.217), embryo N=3 exact p=0.414; pre-NEBD dip ch1(0)-ch1(-3)=-1.13 SD (p=1.39e-6)",
        "replicate_unit": "N=3 independent mouse embryos (Fig 2B,C: 62 divisions; Fig 2F,G: 59 G1-S) & N=10 human axioloids (Fig 7D,E)",
        "null_model_pass": False,
        "artifact_checklist_pass": False,
        "orthogonal_evidence_pass": False,
        "independent_repro_pass": True,
        "novelty_tier": "ARTIFACT_OR_FALSE",
        "repro_script_path": REPRO_REL,
        "artifact_checks": {
            "A1_convergence": "N/A",
            "A2_multiseed": "FAIL: Individual embryo Rayleigh p-values are 0.24, 0.21, 0.073 (unmasked) and 0.55, 0.10, 0.59 (NEBD-masked)",
            "A3_clipping_denom": "N/A",
            "A4_pseudoreplication": "FAIL: Pooling 58-62 divisions from only N=3 embryos; strict embryo-level N=3 NEBD-masked exact p=0.414",
            "A5_boundary_fov": "PASS (interior divisions filtered)",
            "A6_scale_invariance": "FAIL: ch1/ch2 ratio z-score drops to -1.05 at dt=0 due to simultaneous NEBD dilution + H2B condensation spike (+0.76 SD)",
            "A7_bio_confounders": "FAIL: Nuclear Envelope Breakdown (NEBD) causes sudden -1.13 SD intensity drop (p=1.39e-6) at dt=0..+1, entirely generating the apparent trough bias",
            "A8_circularity": "FAIL: Unmasked Hilbert filter includes the NEBD intensity dip itself to assign trough phase; masking [t_div-2..+2] destroys the signal (p=0.217)"
        },
        "auditor_notes": (
            "REJECTED / FALSIFIED ON GATES 1, 2, 3 & 5. Attack #3 uncovered a textbook Nuclear Envelope Breakdown (NEBD) optical dilution artifact: clock fluorescence is actually "
            "ABOVE median at dt=-3,-2 (+0.40, +0.38 SD, p=0.0029), then crashes -1.13 SD (p=1.39e-6) at dt=0,+1 concurrently with H2B chromatin condensation (+0.76 SD, p=2.98e-5). "
            "Masking out the NEBD window [t_div-2..+2] completely abolishes the trough bias (z=+0.031, p=0.261; pooled Rayleigh p=0.217; N=3 embryo exact p=0.414), and strict pre-NEBD "
            "extrapolation points to the opposite ascending/peak quadrant (-0.64 rad, p=0.093). Furthermore, clonal sister coherence is KNOWN_REDISCOVERY of Delaune (2012) & van Oostrom (2026)."
        ),
    },
    # -------------------------------------------------------------------------
    # CAND-007 -> CALIBRATION_REDISCOVERY (KNOWN_REDISCOVERY, GATES 1-4 PASS)
    # -------------------------------------------------------------------------
    {
        "candidate_id": "CAND-007",
        "lead_id": "LEAD-00009",
        "title": "Increased Periodic Forcing Strength Monotonically Widens the 1:1 Arnold Tongue and Enhances Phase-Locking Precision (Calibration Control)",
        "claim": (
            "Increasing periodic DAPT forcing concentration in mouse PSM explants (0.5D -> 1.0D -> 2.0D at 130m; 0.5D -> 3.0D at 150m; Sanchez et al. 2022) "
            "monotonically increases per-explant phase-locking value (PLV: 0.595 -> 0.894 -> 0.947 at 130m, n=68, Spearman rho=+0.497, p=1.61e-5, perm5000 p=2.00e-4; "
            "and 0.558 -> 0.821 -> 0.939 -> 0.978 at 150m, n=32, rho=+0.679, p=1.91e-5), confirming classical Arnold tongue widening."
        ),
        "why_it_matters": "Positive calibration control validating pipeline recall sensitivity on a known textbook synchronization law.",
        "evidence_summary": "Independent re-audit of raw_data/sanchez2022/ (Attack #1D & #4E): 130m PLV vs DAPT conc (n=68 explants) rho=+0.497 (p=1.61e-5, n=5000 perm p=2.00e-4); 150m (n=32) rho=+0.679 (p=1.91e-5).",
        "orthogonal_summary": "Confirmed independently in both 130m and 150m mouse PSM cohorts and in Engines 1-3 oscillator forcing theory.",
        "failure_boundaries": "Saturates near PLV -> 1.0 above 2.0 uM DAPT at 170m (rho=+0.024, p=0.87) and fails outside 1:1 locking range (e.g., 90m 5.0D PLV=0.304).",
        "verification_protocol": "Reproduced directly by campaign/repro_scripts/reproduce_track_a_audited.py.",
        "closest_prior_art": "Pikovsky, Rosenblum & Kurths (2001) Synchronization; Sanchez et al. (2022, eLife 11:e79575, Fig. 4).",
        "primary_p_value": 1.613e-5,
        "perm_p_value": 0.0002,
        "effect_size_summary": "130m PLV 0.595->0.947 (rho=+0.497); 150m PLV 0.558->0.978 (rho=+0.679)",
        "replicate_unit": "N=68 (130m) and N=32 (150m) independent mouse PSM explants",
        "null_model_pass": True,
        "artifact_checklist_pass": True,
        "orthogonal_evidence_pass": True,
        "independent_repro_pass": True,
        "novelty_tier": "KNOWN_REDISCOVERY",
        "repro_script_path": REPRO_REL,
        "artifact_checks": {
            "A1_convergence": "PASS", "A2_multiseed": "PASS", "A3_clipping_denom": "PASS",
            "A4_pseudoreplication": "PASS (explant-level)", "A5_boundary_fov": "PASS",
            "A6_scale_invariance": "PASS (phase-only PLV)", "A7_bio_confounders": "PASS", "A8_circularity": "PASS"
        },
        "auditor_notes": "VERIFIED POSITIVE CALIBRATION CONTROL (KNOWN_REDISCOVERY of Pikovsky 2001 & Sanchez 2022 Fig. 4). Independently reproduced from raw TSVs with perm p=2.0e-4.",
    },
    # -------------------------------------------------------------------------
    # CAND-008 -> CALIBRATION_REDISCOVERY (KNOWN_REDISCOVERY, GATES 1-4 PASS)
    # -------------------------------------------------------------------------
    {
        "candidate_id": "CAND-008",
        "lead_id": "LEAD-00010",
        "title": "Uncoupled Uniform M-Phase Transcriptional Arrest Progressively Degrades Tissue Synchrony as Arrest Duration Grows (Calibration Control)",
        "claim": (
            "In delay-coupled segmentation clock tissues undergoing uncoupled uniform mitosis, increasing M-phase transcriptional arrest duration T_M/T_0 (0.08 -> 0.13 -> 0.25 -> 0.48) "
            "monotonically degrades tissue synchrony (independent 1D phase ABM at tau=0.16: R_loc drops 0.951 -> 0.920 -> 0.709 -> 0.339, R_glob drops 0.858 -> 0.801 -> 0.256 -> 0.188; "
            "Spearman rho=-0.976 across 8 (T_M, tau) regimes, p=3.44e-5, n=5000 perm p=1.20e-3), reproducing Horikawa (2006), Delaune (2012), Murray (2013), and Hammond et al. (2025)."
        ),
        "why_it_matters": "Positive calibration control validating simulation pipeline sensitivity to established mitotic dephasing physics.",
        "evidence_summary": "Independent 1D delayed phase ABM (N=60, n=6 seeds/regime, Attack #4A & #4E): R_loc monotonically decreases 0.960->0.421 (tau=0) and 0.951->0.339 (tau=0.16) as T_M/T_0 goes 0.08->0.48 (rho=-0.976, p=3.44e-5, perm5000 p=1.20e-3).",
        "orthogonal_summary": "Confirmed in both independent Phase ABM (Attack #4A) and Explorer Engine 2 Stuart-Landau finite-amplitude decay (R: 0.917 -> 0.294).",
        "failure_boundaries": "Non-monotonic partial recovery occurs beyond T_M/T_0 > 0.5 as arrest duration approaches a full cycle (T_M ~ T_0), as noted by Hammond et al. (2025, Fig. 6E).",
        "verification_protocol": "Reproduced directly by campaign/repro_scripts/reproduce_track_a_audited.py.",
        "closest_prior_art": "Horikawa et al. (2006, Nature); Delaune et al. (2012, Dev. Cell); Murray et al. (2013, PLoS One); Hammond et al. (2025, eLife 106316, Fig. 6).",
        "primary_p_value": 3.436e-5,
        "perm_p_value": 0.0012,
        "effect_size_summary": "R_loc drops 0.951 -> 0.339 (R_glob 0.858 -> 0.188) from T_M=0.08 to 0.48 (rho=-0.976)",
        "replicate_unit": "8 (T_M, tau) simulation regimes (n=6 independent random seeds each)",
        "null_model_pass": True,
        "artifact_checklist_pass": True,
        "orthogonal_evidence_pass": True,
        "independent_repro_pass": True,
        "novelty_tier": "KNOWN_REDISCOVERY",
        "repro_script_path": REPRO_REL,
        "artifact_checks": {
            "A1_convergence": "PASS", "A2_multiseed": "PASS (n=6 seeds/regime)", "A3_clipping_denom": "PASS",
            "A4_pseudoreplication": "PASS", "A5_boundary_fov": "PASS", "A6_scale_invariance": "PASS",
            "A7_bio_confounders": "N/A", "A8_circularity": "PASS"
        },
        "auditor_notes": "VERIFIED POSITIVE CALIBRATION CONTROL (KNOWN_REDISCOVERY of Horikawa 2006, Delaune 2012, Murray 2013 & Hammond 2025). Independently reproduced in Attack #4A & repro script.",
    },
    # -------------------------------------------------------------------------
    # CAND-009 -> CALIBRATION_REDISCOVERY (KNOWN_REDISCOVERY, GATES 1-4 PASS)
    # -------------------------------------------------------------------------
    {
        "candidate_id": "CAND-009",
        "lead_id": "LEAD-00011",
        "title": "Isolated Zebrafish Single-Cell Her1-YFP Oscillators Exhibit Noisy Rayleigh-Like Envelope Fluctuations and Cell-Autonomous Period Slowing (Calibration Control)",
        "claim": (
            "Across N=147 verified isolated zebrafish Her1-YFP PSM cells spanning 4 independent experimental days (Webb et al. 2016, 147/147 avg-bkg==sub triplets), "
            "autonomous single-cell oscillators display noisy Rayleigh-like envelope fluctuations (detrended radial Binder ratio=2.25 vs Rayleigh 2.0) and consistent "
            "cell-autonomous period slowing across successive cycles (Cycle 0: 72m -> Cycle 4: 82m; per-cell median slope=+4.00 min/cycle, 76.7% positive, Wilcoxon p=2.79e-6, "
            "n=5000 sign-flip perm p=2.00e-4, consistent in 4/4 independent experimental days: +5.0, +6.6, +5.0, +3.0 min/cycle), recovering Webb (2016) & Rohde et al. (2024)."
        ),
        "why_it_matters": "Positive calibration control validating clean triplet-deduplicated empirical extraction on isolated zebrafish oscillators.",
        "evidence_summary": (
            "Independent re-audit of raw_data/webb2016_her1.xlsx (Attack #2 & #4E): verified 147/147 (avg-bkg==sub, max err 0.0000) across 4 days; clean Gaussian extraction (402 cycles, "
            "T=80.3+-17.0m matching Webb's 78.8+-15.3m) yields per-cell slowing slope=+4.00 min/cycle (n=86 multi-cycle cells, Wilcoxon p=2.79e-6, perm5000 p=2.00e-4, 4/4 days positive) "
            "and envelope-detrended radial Binder ratio=2.25."
        ),
        "orthogonal_summary": "Replicated across all 4/4 independent experimental days (280711, 070312, 250112, 251012) and across 3 peak-detection smoothing/prominence parameter sets (+2.0 to +4.0 min/cycle).",
        "failure_boundaries": "Note that Webb et al. (2016, Fig. 1-S8E) reported no slowing in pooled population averages (likely due to late-cycle survivorship dropout of slower cells), whereas within-cell regression reveals consistent slowing (+3.0 to +6.6 min/cycle across all 4 days, aligning with Rohde et al. 2024).",
        "verification_protocol": "Reproduced directly by campaign/repro_scripts/reproduce_track_a_audited.py.",
        "closest_prior_art": "Webb et al. (2016, eLife 5:e08438) & Rohde et al. (2024, eLife 13:e93764, cell-autonomous slowing of isolated zebrafish PSM cells).",
        "primary_p_value": 2.791e-6,
        "perm_p_value": 0.0002,
        "effect_size_summary": "Within-cell slowing +4.00 min/cycle (4/4 days positive, 76.7% cells >0); Binder ratio=2.25 (~Rayleigh 2.0)",
        "replicate_unit": "N=147 unique isolated cells across N=4 independent experimental days",
        "null_model_pass": True,
        "artifact_checklist_pass": True,
        "orthogonal_evidence_pass": True,
        "independent_repro_pass": True,
        "novelty_tier": "KNOWN_REDISCOVERY",
        "repro_script_path": REPRO_REL,
        "artifact_checks": {
            "A1_convergence": "PASS: Positive across light/default/heavy smoothing (+3.89, +4.00, +2.00 min/cycle)",
            "A2_multiseed": "PASS: Replicates in 4/4 independent experimental days",
            "A3_clipping_denom": "PASS",
            "A4_pseudoreplication": "PASS: Verified 147/147 avg-bkg==sub triplets (avoiding 3x column pseudoreplication)",
            "A5_boundary_fov": "PASS",
            "A6_scale_invariance": "PASS (period in minutes & dimensionless Binder ratio)",
            "A7_bio_confounders": "PASS (within-cell regression controls for inter-cell dropout survivorship bias)",
            "A8_circularity": "PASS"
        },
        "auditor_notes": "VERIFIED POSITIVE CALIBRATION CONTROL (KNOWN_REDISCOVERY of Webb 2016 noisy fluctuations & Rohde 2024 cell-autonomous zebrafish PSM period slowing). Confirmed across 4/4 days (perm p=2.0e-4).",
    },
]


def main():
    for aud in AUDITS:
        p = AUDIT_DIR / f"audit_{aud['candidate_id']}.json"
        p.write_text(json.dumps(aud, indent=2), encoding="utf-8")
        cmd = [sys.executable, str(PIPELINE), "record-audit", "--campaign-dir", str(CAMPAIGN), "--audit-json", str(p)]
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(res.stdout.strip())

    cmd_cat = [sys.executable, str(PIPELINE), "build-catalog", "--campaign-dir", str(CAMPAIGN)]
    res_cat = subprocess.run(cmd_cat, check=True, capture_output=True, text=True)
    print(res_cat.stdout.strip())


if __name__ == "__main__":
    main()
