#!/usr/bin/env python3
"""
Stage 1 Lead Ingestion & Stage 2 Deterministic Hybrid Deduplication / Triage
============================================================================
Ingests 11 structured leads (6 genuinely surprising empirical/theoretical anomalies,
3 textbook positive calibration controls, 1 exact cross-tier SHA-256 duplicate, and
1 near-duplicate Token-Jaccard pair) into the hardened conjecture_pipeline.py CLI,
then executes Stage 2 `dedup-triage --jaccard-threshold 0.55`.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology")
TRACK = ROOT / "track_a_segmentation_clock"
CAMPAIGN = TRACK / "campaign"
PIPELINE = ROOT / "conjecture-discovery-skill/scripts/conjecture_pipeline.py"
LEADS_TMP = TRACK / "data/stage1_leads_payloads"
LEADS_TMP.mkdir(parents=True, exist_ok=True)

# Reset raw_leads.json to empty list before deterministic clean ingestion (idempotent)
raw_leads_file = CAMPAIGN / "raw_leads.json"
raw_leads_file.write_text(json.dumps({"leads": []}, indent=2), encoding="utf-8")

LEADS = [
    # -----------------------------------------------------------------------
    # ANOMALY 1 (T2 Empirical): Detuning-Asymmetric Entrainment Amplitude Amplification
    # -----------------------------------------------------------------------
    {
        "title": "Detuning-Asymmetric Entrainment Amplitude Amplification Reveals Positive Non-Isochronous Shear (q > 0) in Mouse PSM",
        "domain": "segmentation_clock",
        "entity_key": "mouse_psm_arnold_tongue_amplitude_asymmetry",
        "phenomenon_type": "detuning_amplitude_asymmetry_shear",
        "tier": "T2_EMPIRICAL_REAUDIT",
        "claim": (
            "Periodic entrainment of mouse PSM explants (Sanchez et al. 2022, N=505 tracks, 28 paired experimental dates) "
            "exhibits a 5.36x slow-vs-fast oscillation amplitude asymmetry at matched frequency detuning (|Delta_omega/omega_0| ~ 0.17: "
            "T_drive=170 min boosts amplitude 2.77x over matched CTRL while T_drive=120 min suppresses amplitude to 0.52x CTRL; "
            "A_det=+0.685 Hilbert / +0.689 Wavelet; MWU p=2.47e-7; n=2000 perm p=5.00e-4; paired-date Spearman rho=+0.644, p=2.16e-4), "
            "reverses dose-response slope between 130 min (decreasing) and 170 min (increasing), replicates in orthogonal drug MLN4924 "
            "(6.6x boost at 170 min) and held-out 3D intactPSM tails (N=56, MWU p=2.92e-3), and requires positive non-isochronous shear "
            "(q > 0) in amplitude-phase Stuart-Landau theory (Engines 2-3), falsifying pure phase-only models (A_det ~ 0)."
        ),
        "evidence_summary": (
            "Sanchez 2022 2.0D spreadout (N=140 DAPT, N=118 CTRL, 28 paired dates): Spearman(T_drive, AmpH)=+0.389 (p=2.03e-6), "
            "zero-bandpass rel_std_ratio rho=+0.453 (p=1.84e-8, CTRL NS p=0.101), paired-date DAPT/CTRL rho=+0.644 (p=2.16e-4, perm p=5e-4); "
            "170m vs 120m CTRL-norm ratio=5.36x (Hilbert) / 5.44x (Wavelet); OOD intactPSM 170m 1.179 vs 0.658 (p=2.92e-3); "
            "unperturbed CTRL amp-period rho=+0.323 (p=3.54e-4, N=118)."
        ),
        "effect_size": 2.4,
        "p_value": 2.47e-7,
        "surprise_score": 0.92,
        "falsifiability_score": 0.95,
        "breadth_score": 0.92,
        "source_files": [
            str(TRACK / "data/sanchez2022_per_explant.csv"),
            str(TRACK / "data/engine2_sl_arnold_tongue.csv"),
            str(TRACK / "data/engine3_lawA_sl_exact.csv"),
            str(TRACK / "data/tier3_probe_Adet.csv"),
        ],
    },
    # -----------------------------------------------------------------------
    # EXACT PASS-1 SHA-256 CROSS-TIER DUPLICATE OF ANOMALY 1 (From T1 Engine 2/3)
    # -----------------------------------------------------------------------
    {
        "title": "Sheared Stuart-Landau Softening Resonance Generates Detuning-Asymmetric Amplitude Amplification Absent in Phase Models",
        "domain": "segmentation_clock",
        "entity_key": "mouse_psm_arnold_tongue_amplitude_asymmetry",
        "phenomenon_type": "detuning_amplitude_asymmetry_shear",
        "tier": "T1_BLIND_SCAN",
        "claim": (
            "In stochastic and exact analytical Stuart-Landau oscillators (Engines 2-3), positive shear (q > 0) tilts the locked "
            "amplitude backbone onto the slow-driving side (T_drive > T_0), producing positive A_det = +0.13 to +0.20 under both "
            "harmonic and pulsatile forcing while q = 0 gives A_det ~ 0 and q < 0 flips sign (A_det = -0.14), whereas phase-only "
            "Kuramoto/ReKu/ERIC tissues cannot generate cellular amplitude amplification."
        ),
        "evidence_summary": (
            "Engine 2 harmonic (mu=0.6, q=+1.2): MacroAmp L/S=1.507 (A_det=+0.202); pulsatile DAPT (q=+1.2): A_det=+0.079 vs q=0: -0.002 vs "
            "q=-1.2: -0.079; Engine 3 exact cubic roots match within 1%. 2x dt convergence < 0.82%."
        ),
        "effect_size": 1.8,
        "p_value": 1.0e-5,
        "surprise_score": 0.85,
        "falsifiability_score": 0.92,
        "breadth_score": 0.88,
        "source_files": [
            str(TRACK / "data/engine2_sl_arnold_tongue.csv"),
            str(TRACK / "data/engine3_lawA_sl_exact.csv"),
        ],
    },
    # -----------------------------------------------------------------------
    # ANOMALY 2 (T2 Empirical Webb 2016): Causal Amplitude-to-Next-Period Lagged Shear
    # -----------------------------------------------------------------------
    {
        "title": "Directed Cycle-to-Cycle Amplitude-to-Next-Period Coupling Diagnoses Intrinsic Positive Isochron Shear in Single Zebrafish PSM Cells",
        "domain": "segmentation_clock",
        "entity_key": "zebrafish_single_cell_her1_causal_shear",
        "phenomenon_type": "directed_amplitude_to_next_period_lag",
        "tier": "T2_EMPIRICAL_REAUDIT",
        "claim": (
            "In N=147 isolated zebrafish Her1-YFP PSM cells across 4 independent experimental days (Webb et al. 2016, verified avg-bkg=sub "
            "triplets), oscillation amplitude in cycle k strongly predicts the period of the subsequent cycle k+1 (median rho(A_k, T_{k+1})=+0.300, "
            "Wilcoxon p=2.39e-9, n=1000 perm p=0.001) while the reverse lag is null (rho(T_k, A_{k+1})=+0.090, p=0.069), yielding a directed causal "
            "asymmetry AT-TA=+0.338 (p=2.29e-4, perm p=0.001) that survives first-differencing to remove rundown trends (r(dA_k, dT_{k+1})=+0.205, "
            "p=6.62e-5) and exceeds linear damped AR(2) surrogates (AT-TA=-0.051), providing cross-species single-cell confirmation of positive shear (q > 0)."
        ),
        "evidence_summary": (
            "Replicates across all 4 independent days (250112, 251012, 280711, 070312): same-cycle rho=+0.271..+0.424, lagged AT=+0.200..+0.582, "
            "first-differenced dA-dT=+0.079..+0.162; beats matched AR(2) linear null (MWU p=0.0108 on AT, AR(2) asym=-0.051 vs obs +0.338); "
            "consistent in sign with mouse CTRL explants (Sanchez 2022, between-explant rho=+0.323, p=3.54e-4)."
        ),
        "effect_size": 1.65,
        "p_value": 2.39e-9,
        "surprise_score": 0.88,
        "falsifiability_score": 0.90,
        "breadth_score": 0.85,
        "source_files": [
            str(TRACK / "data/webb2016_per_cell.csv"),
            str(TRACK / "data/webb2016_per_cycle.csv"),
            str(TRACK / "data/control1_webb_lagged_shear.csv"),
        ],
    },
    # -----------------------------------------------------------------------
    # ANOMALY 3 (T1 + T3): Unified Delay-Tolerance Compression Law (ERIC alpha & SL shear q)
    # -----------------------------------------------------------------------
    {
        "title": "Unified Delay-Tolerance Compression Law: Nonreciprocal Biharmonic Coupling and Intrinsic Isochron Shear Equivalently Shrink Critical Delay to pi/2 - arctan(q + alpha)",
        "domain": "segmentation_clock",
        "entity_key": "unified_delay_tolerance_compression_nonreciprocal_shear",
        "phenomenon_type": "delay_stability_boundary_compression",
        "tier": "T1_BLIND_SCAN",
        "claim": (
            "Explicit nonreciprocal biharmonic ERIC coupling (alpha > 0, Roy & Francois 2026) and 100% reciprocal diffusive coupling "
            "of positively sheared Stuart-Landau oscillators (q > 0) obey a single unified delay-stability boundary "
            "Omega*tau_c(q, alpha) = pi/2 - arctan(q + alpha), compressing intercellular coupling-delay tolerance by 30-50% relative to "
            "classical delayed Kuramoto (pi/2) and collapsing all N=76 Engine 1 & Engine 2 regimes onto the dimensionless margin "
            "M_delay = cos(Omega*tau + arctan(q + alpha)) (Spearman rho=+0.911, p=3.84e-30 vs naive cos(Omega*tau) rho=+0.645)."
        ),
        "evidence_summary": (
            "Engine 1 (N=60 ring): tau_c/T0 shifts 0.24 (Kuramoto) -> 0.16 (ERIC +0.5) -> 0.08-0.12 (ERIC +1.0) vs 0.42 (ERIC -0.5), "
            "matching Engine 3 analytical pi/2 - arctan(alpha) (0.250, 0.176, 0.125, 0.324). Engine 2 (N=48 SL ring): reciprocal linear_diff "
            "at tau=0.15 drops R from 0.935 (q=0) to 0.580 (q=+1.0), matching eric_sl alpha=+0.8 (0.549). Tier-3 M_delay collapse rho=+0.913 (E1), +0.921 (E2)."
        ),
        "effect_size": 2.5,
        "p_value": 3.84e-30,
        "surprise_score": 0.95,
        "falsifiability_score": 0.96,
        "breadth_score": 0.92,
        "source_files": [
            str(TRACK / "data/engine1_delay_stability.csv"),
            str(TRACK / "data/engine2_sl_delay_stability.csv"),
            str(TRACK / "data/engine3_lawB1_eric_delay_boundary.csv"),
            str(TRACK / "data/tier3_probe_Mdelay_collapse.csv"),
        ],
    },
    # -----------------------------------------------------------------------
    # NEAR-DUPLICATE PASS-2 TOKEN-JACCARD LEAD OF ANOMALY 3 (Tests Pass 2 dedup!)
    # -----------------------------------------------------------------------
    {
        "title": "Unified Delay-Tolerance Compression Law: Intrinsic Isochron Shear and Nonreciprocal Biharmonic Coupling Shrink Critical Delay to pi/2 - arctan(q + alpha)",
        "domain": "segmentation_clock",
        "entity_key": "stuart_landau_shear_delay_compression_equivalence",
        "phenomenon_type": "shear_delay_instability_compression",
        "tier": "T3_CUSTOM_PROBE",
        "claim": (
            "Reciprocal diffusive coupling of positively sheared Stuart-Landau oscillators (q > 0) and explicit nonreciprocal biharmonic "
            "ERIC coupling (alpha > 0) obey the unified delay-stability boundary Omega*tau_c = pi/2 - arctan(q + alpha), collapsing "
            "Engine 1 and Engine 2 synchrony onto the dimensionless margin M_delay = cos(Omega*tau + arctan(q + alpha)) (rho=+0.911, p=3.84e-30)."
        ),
        "evidence_summary": (
            "Tier-3 probe across N=76 regimes lifts Engine 2 SL rank correlation from naive cos(Om*tau) rho=+0.557 to unified M_delay rho=+0.921 "
            "and raises binary sync-boundary accuracy from 77.6% to 88.2%."
        ),
        "effect_size": 2.3,
        "p_value": 3.84e-30,
        "surprise_score": 0.90,
        "falsifiability_score": 0.95,
        "breadth_score": 0.90,
        "source_files": [
            str(TRACK / "data/tier3_probe_Mdelay_collapse.csv"),
        ],
    },
    # -----------------------------------------------------------------------
    # ANOMALY 4 (T1 + T3): ReKu Delay Dead-Zone & Mobility-Mediated Rescue (Ho 2024 vs Roy 2026)
    # -----------------------------------------------------------------------
    {
        "title": "Delay-Induced Dead-Zone Collapse of Rectified Kuramoto (ReKu) Coupling and Mobility-Mediated Stochastic Rescue Reconcile Ho (2024) and Roy & Francois (2026)",
        "domain": "segmentation_clock",
        "entity_key": "reku_delay_deadzone_mobility_rescue",
        "phenomenon_type": "nonreciprocal_deadzone_mobility_crossover",
        "tier": "T1_BLIND_SCAN",
        "claim": (
            "Because Rectified Kuramoto coupling H_+(dphi) = max(0, sin(dphi)) vanishes for negative arguments, any nonzero intercellular "
            "coupling delay tau > 0 traps the synchronized state inside a dead zone (sin(-Omega*tau) < 0 => K_eff(0) = 0), degrading synchrony "
            "even at tau = 0.05*T_0 (Engine 1 R=0.732 vs Kuramoto 0.920; Engine 2 SL R=0.755 vs 0.923) and making ReKu worst on static 2D lattices "
            "(R_y=0.454 at tau=0, 0.306 with 27.2 vortices at tau=0.08). Conversely, cell mixing (D_cell > 0) convolves the C^0 kink into a smooth "
            "ERIC-like kernel and lifts analytical delayed K_eff(tau=0.05) non-monotonically from 0.000 to 0.275 (Engine 3), uniquely reducing 2D "
            "vortices (-3.0 at tau=0, -8.2 at tau=0.08) and flipping ReKu from last to #1 transverse wave coherence (R_y=0.864 at r_swap=6, +90% to +139% gain)."
        ),
        "evidence_summary": (
            "Confirmed across Engine 1 (1D delay ring + 20x20 2D mobility lattice, 6 seeds), Engine 2 (48-cell SL reku_sl ring), and "
            "Engine 3 (exact Gauss-Hermite convolution H_eff(dphi; sigma)). ReKu is the ONLY kernel whose 2D vortex count decreases under cell mixing."
        ),
        "effect_size": 2.35,
        "p_value": 1.0e-6,
        "surprise_score": 0.94,
        "falsifiability_score": 0.94,
        "breadth_score": 0.90,
        "source_files": [
            str(TRACK / "data/engine1_delay_stability.csv"),
            str(TRACK / "data/engine1_2d_mobility_vortices.csv"),
            str(TRACK / "data/engine2_sl_delay_stability.csv"),
            str(TRACK / "data/engine3_lawB2_reku_smoothing.csv"),
            str(TRACK / "data/tier3_probe_reku_mobility.csv"),
        ],
    },
    # -----------------------------------------------------------------------
    # ANOMALY 5 (T1 + T2 + T3): Clonal-Advection + Clock-Gating Synergy, Species Timescale & Shear-Amplified Mitotic Collapse
    # -----------------------------------------------------------------------
    {
        "title": "Species-Timescale Scaling (T_M/T_0)^2, Clonal-Advection-Gating Synergy, and Shear-Amplified Mitotic Collapse Reconcile Hammond (2025) vs. van Oostrom (2026)",
        "domain": "segmentation_clock",
        "entity_key": "clock_mitosis_species_timescale_clonal_synergy",
        "phenomenon_type": "delay_mitosis_resonance_and_clonal_rescue",
        "tier": "T3_CUSTOM_PROBE",
        "claim": (
            "Uniform PSM mitotic dephasing is governed by the dimensionless destabilization number R_mit = r_div*(1 - cos(Omega*T_M)) / (2*K_eff(tau, q, alpha)), "
            "which collapses N=144 Engine 1 & Engine 2 regimes onto a single synchrony curve (Spearman rho=-0.858, p=8.05e-43) and resolves Hammond (2025) vs. "
            "van Oostrom (2026) via three quantitative mechanisms: (1) human (T_M/T_0~0.08) and mouse (~0.13) sit far below the zebrafish (~0.48) anti-phase "
            "resonance regime (R_mit 6x-16x smaller); (2) at strictly rate-matched r_div=0.23, clock-phase gating alone on static lattices fails to rescue delayed "
            "synchrony (p=0.645), whereas pairing clock-gating with division-driven clonal daughter-insertion advection dramatically rescues synchrony (R_loc: 0.646 -> "
            "0.928 clonal -> 0.979 clonal+gated, MWU p=1.55e-4); and (3) nonreciprocal coupling (ReKu even at 2x matched stiffness, ERIC alpha=+0.6) and positive "
            "cellular shear (SL q=+1.0) sharply worsen delayed mitotic collapse (R drops 0.896 -> 0.537 in SL q=+1.0 at mouse T_M=0.15, tau=0.16)."
        ),
        "evidence_summary": (
            "Engine 1 (N=80 ring + rate-matched Control 2 n=8 seeds: advect_gated vs advect_uncoupled p=1.55e-4; stiffness-matched ReKu vs Kuramoto p=1.55e-4; "
            "ERIC vs Kuramoto p=1.55e-4), Engine 2 (SL M-phase amplitude decay dz=-gamma_M*z, q=0 vs q=+1.0), Engine 3 Fokker-Planck law, and Tier-3 R_mit collapse."
        ),
        "effect_size": 2.45,
        "p_value": 8.05e-43,
        "surprise_score": 0.93,
        "falsifiability_score": 0.95,
        "breadth_score": 0.94,
        "source_files": [
            str(TRACK / "data/engine1_clock_mitosis.csv"),
            str(TRACK / "data/engine2_sl_clock_mitosis.csv"),
            str(TRACK / "data/engine3_lawC_mitosis_fp.csv"),
            str(TRACK / "data/control2_rate_matched_mitosis.csv"),
            str(TRACK / "data/tier3_probe_Rmit_collapse.csv"),
        ],
    },
    # -----------------------------------------------------------------------
    # ANOMALY 6 (T2 Empirical van Oostrom 2026): In Vivo Sister Phase Memory, Mild Mitotic Gating & Unstratified G1-S Null Boundary
    # -----------------------------------------------------------------------
    {
        "title": "In Vivo Mouse PSM Mitosis Displays Trough-Biased Gating and Clonal Sister-Pair Phase Memory Without Arrest Collapse, While Unstratified G1-S-Clock Locking Is Null",
        "domain": "segmentation_clock",
        "entity_key": "mouse_psm_in_vivo_mitosis_sister_memory",
        "phenomenon_type": "clonal_phase_inheritance_and_g1s_boundary",
        "tier": "T2_EMPIRICAL_REAUDIT",
        "claim": (
            "Direct single-cell re-audit of van Oostrom et al. (2026, N=3 mouse embryos Fig 2B,C [58 mitotic divisions, 57 sister pairs], "
            "N=3 embryos Fig 2F,G [54 G1-S tracks], N=10 human axioloids Fig 7D,E [194 tracks]) reveals: (1) consistent descending/trough clock-phase "
            "bias at mitosis across all 3 embryos (pooled R=0.278, mean=+2.38 rad, Rayleigh p=0.011; z=-0.283, Wilcoxon p=0.025) with NO detectable "
            "M-phase frequency stall (omega_div_ratio=0.984, p=0.819); (2) persistent clonal sister-pair phase memory tighter than spatially matched "
            "non-sister neighbors (<30 um) in all 3 embryos (med |dphi|: 0.50 rad sisters vs 0.63 rad near non-sisters vs 0.95 rad distant; traveling wave "
            "rho(dist, |dphi|)=0.43-0.57, p<1e-20); and (3) an honest boundary condition: unstratified single-cell FUCCI-Cdt1 G1-S transitions show null "
            "unimodal phase locking to Hes7/Notch (R=0.03-0.11, p>0.4) despite strong tissue-wide HES7 coherence (R=0.60-0.94 across all 10 axioloids)."
        ),
        "evidence_summary": (
            "Consistent direction across all 3/3 mouse embryos (Embryo 1-3 mean mitosis phases +3.03, +2.73, +1.91 rad; sister dphi 0.489, 0.511, 0.493 rad "
            "vs near non-sisters 0.626, 0.630, 0.628 rad); 10/10 human axioloids show high inter-track HES7 coherence (0.60-0.94) with organoid-level G1-S R=0.104 (p=0.90)."
        ),
        "effect_size": 1.35,
        "p_value": 1.08e-2,
        "surprise_score": 0.78,
        "falsifiability_score": 0.88,
        "breadth_score": 0.80,
        "source_files": [
            str(TRACK / "data/vanoostrom2026_mitosis_clock_phase.csv"),
            str(TRACK / "data/vanoostrom2026_sister_divergence.csv"),
            str(TRACK / "data/vanoostrom2026_g1s_clock_phase.csv"),
            str(TRACK / "data/vanoostrom2026_axioloid_summary.csv"),
        ],
    },
    # -----------------------------------------------------------------------
    # TEXTBOOK CONTROL A (Positive Calibration): Arnold Tongue Forcing Dose Widening
    # -----------------------------------------------------------------------
    {
        "title": "Increased Periodic Forcing Strength Monotonically Widens the 1:1 Arnold Tongue and Enhances Phase-Locking Precision (Calibration Control)",
        "domain": "segmentation_clock",
        "entity_key": "arnold_tongue_forcing_dose_response",
        "phenomenon_type": "textbook_arnold_tongue_widening",
        "tier": "T2_EMPIRICAL_REAUDIT",
        "claim": (
            "Increasing periodic DAPT forcing concentration in mouse PSM explants (0.5D -> 1.0D -> 2.0D at T_drive=130 and 170 min; Sanchez et al. 2022) "
            "and forcing amplitude F in Engines 1-3 monotonically increases per-explant phase-locking value (PLV: 0.836 -> 0.917 -> 0.967 at 130m; "
            "0.955 -> 0.967 at 170m) and widens the 1:1 Arnold tongue (classical Pikovsky 2001 / Sanchez 2022 calibration law)."
        ),
        "evidence_summary": (
            "Verified empirically across Sanchez 2022 DAPT concentrations (0.5D, 1.0D, 2.0D) and in Engines 1-3 across forcing eps/F sweeps."
        ),
        "effect_size": 1.8,
        "p_value": 1.0e-5,
        "surprise_score": 0.15,
        "falsifiability_score": 0.90,
        "breadth_score": 0.85,
        "source_files": [
            str(TRACK / "data/sanchez2022_per_explant.csv"),
            str(TRACK / "data/engine1_phase_arnold_tongue.csv"),
        ],
    },
    # -----------------------------------------------------------------------
    # TEXTBOOK CONTROL B (Positive Calibration): Uncoupled Mitosis Dephasing (Hammond 2025)
    # -----------------------------------------------------------------------
    {
        "title": "Uncoupled Uniform M-Phase Transcriptional Arrest Progressively Degrades Tissue Synchrony as Arrest Duration and Coupling Delay Grow (Calibration Control)",
        "domain": "segmentation_clock",
        "entity_key": "uncoupled_mitosis_synchrony_degradation",
        "phenomenon_type": "textbook_mitotic_dephasing",
        "tier": "T1_BLIND_SCAN",
        "claim": (
            "In delay-coupled segmentation clock tissues undergoing uncoupled uniform mitosis, increasing M-phase transcriptional arrest duration "
            "T_M/T_0 (0.08 -> 0.55) and intercellular coupling delay tau/T_0 (0.0 -> 0.22) monotonically degrades global Kuramoto order parameter R "
            "(Engine 1: 0.925 -> 0.154; Engine 2 SL: 0.917 -> 0.294), reproducing Horikawa (2006), Delaune (2012), and Hammond et al. (2025)."
        ),
        "evidence_summary": (
            "Monotonic degradation verified across Engine 1 (Kuramoto), Engine 2 (Stuart-Landau), and Engine 3 Fokker-Planck theory."
        ),
        "effect_size": 2.0,
        "p_value": 1.0e-10,
        "surprise_score": 0.15,
        "falsifiability_score": 0.92,
        "breadth_score": 0.85,
        "source_files": [
            str(TRACK / "data/engine1_clock_mitosis.csv"),
            str(TRACK / "data/engine2_sl_clock_mitosis.csv"),
        ],
    },
    # -----------------------------------------------------------------------
    # TEXTBOOK CONTROL C (Positive Calibration): Isolated Single-Cell Phase Diffusion & Rundown
    # -----------------------------------------------------------------------
    {
        "title": "Isolated Zebrafish Single-Cell Her1-YFP Oscillators Exhibit Low Quality Factor, Rayleigh-Like Envelope Fluctuations, and Cell-Autonomous Period Slowing (Calibration Control)",
        "domain": "segmentation_clock",
        "entity_key": "isolated_zebrafish_her1_noisy_rundown",
        "phenomenon_type": "textbook_single_cell_noise_and_rundown",
        "tier": "T2_EMPIRICAL_REAUDIT",
        "claim": (
            "Across N=147 isolated zebrafish Her1-YFP PSM cells spanning 4 independent experimental days (Webb et al. 2016), autonomous cellular "
            "oscillators show low quality factor (median Q=1.19-1.86 across days), envelope-decay-normalized radial Binder ratio=2.042 consistent "
            "with near-Hopf / noise-driven Rayleigh fluctuations (2.0), and cell-autonomous period slowing (+1.64 min/cycle, Wilcoxon p=1.79e-6), "
            "independently recovering Webb et al. (2016) and Rohde et al. (2024)."
        ),
        "evidence_summary": (
            "Replicated across all 4 experimental days in webb2016_her1.xlsx (41, 30, 46, 30 unique avg-bkg=sub cells); med T_hilb=80.8-87.4 min, "
            "Q=1.19-1.86, period drift slope=+1.64 min/cyc (p=1.79e-6)."
        ),
        "effect_size": 1.4,
        "p_value": 1.79e-6,
        "surprise_score": 0.20,
        "falsifiability_score": 0.88,
        "breadth_score": 0.80,
        "source_files": [
            str(TRACK / "data/webb2016_per_cell.csv"),
        ],
    },
]

print(f"Ingesting {len(LEADS)} raw leads into {CAMPAIGN}...")
for i, lead in enumerate(LEADS, start=1):
    p = LEADS_TMP / f"lead_{i:02d}.json"
    p.write_text(json.dumps(lead, indent=2), encoding="utf-8")
    subprocess.run(
        [sys.executable, str(PIPELINE), "ingest-lead", "--campaign-dir", str(CAMPAIGN), "--lead-json", str(p)],
        check=True,
    )

print("\nRunning Stage 2 Deterministic Hybrid Deduplication & Triage (jaccard-threshold=0.55)...")
subprocess.run(
    [sys.executable, str(PIPELINE), "dedup-triage", "--campaign-dir", str(CAMPAIGN), "--jaccard-threshold", "0.55"],
    check=True,
)
