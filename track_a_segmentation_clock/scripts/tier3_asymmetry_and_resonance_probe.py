#!/usr/bin/env python3
"""
Tier-3 Agent-Built Custom Diagnostic Probe: Universal Dimensionless Collapse
=============================================================================
Sweeps the full empirical archive (Sanchez 2022, Webb 2016, van Oostrom 2026)
AND all three computational/analytical engines (Engine 1 Phase ABM, Engine 2
Stochastic Stuart-Landau, Engine 3 Closed-Form Theory) to quantify four
dimensionless diagnostic indices:

  1. A_det   : Detuning-Amplitude Asymmetry Index (Non-isochronous shear q > 0)
  2. M_delay : Unified Delay-Stability Margin cos(Omega*tau + arctan(q + alpha))
               -> tests universal data collapse of BOTH explicit nonreciprocal ERIC
                  (Engine 1) and reciprocal sheared Stuart-Landau (Engine 2) onto ONE curve!
  3. R_mit   : Dimensionless Delay-Mitosis Destabilization Number
               r_div * (1 - cos(Omega*T_M)) / (2 * K_eff(tau, q, alpha))
               -> maps human, mouse, and zebrafish timescales + all Engine 1 & 2 runs
                  onto ONE universal synchrony curve R ~ exp(-R_mit)!
  4. S_reku  : ReKu Mobility-Rescue Crossover Index comparing static (D_cell=0) vs
               mobile (D_cell>0) 2D wave coherence and analytical K_eff(sigma, tau).

Saves diagnostic tables to data/tier3_probe_*.csv and data/tier3_probe_summary.json.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_a_segmentation_clock")
DATA = ROOT / "data"


def probe1_detuning_amplitude_asymmetry() -> dict:
    print("\n[Tier-3 Probe 1] Dimensionless Detuning-Amplitude Asymmetry Index A_det...")
    rows = []

    # 1A. Empirical Sanchez 2022 (spreadout 2.0D, matched frequency detuning pairs + MLN4924)
    df_s = pd.read_csv(DATA / "sanchez2022_per_explant.csv")
    sub = df_s[(df_s["reporter"] == "LUVELU") & (df_s["prep"] == "spreadout") &
               (df_s["dose_dir"] == "2.0D") & (~df_s["center_roi"])]
    dapt = sub[sub["treatment"] == "DAPT"]
    ctrl = sub[sub["treatment"] == "CTRL"]

    def asym_idx(slow_val, fast_val):
        return float((slow_val - fast_val) / max(slow_val + fast_val, 1e-9))

    for label, tf, ts in [
        ("Sanchez2022_2.0D_120vs170_HilbNorm", 120, 170),
        ("Sanchez2022_2.0D_130vs150_HilbNorm", 130, 150),
        ("Sanchez2022_2.0D_130vs160_HilbNorm", 130, 160),
    ]:
        af = float(dapt[dapt["t_drive"] == tf]["amp_ratio_late_early"].median() /
                   ctrl[ctrl["t_drive"] == tf]["amp_ratio_late_early"].median())
        as_ = float(dapt[dapt["t_drive"] == ts]["amp_ratio_late_early"].median() /
                    ctrl[ctrl["t_drive"] == ts]["amp_ratio_late_early"].median())
        rows.append({
            "source": "Empirical_Mouse_PSM", "condition": label,
            "A_fast": af, "A_slow": as_, "ratio_S_over_F": as_ / af,
            "A_det": asym_idx(as_, af),
        })

    # Wavelet orthogonal metric for 120 vs 170
    af_w = float(dapt[dapt["t_drive"] == 120]["wamp_ratio"].median() / ctrl[ctrl["t_drive"] == 120]["wamp_ratio"].median())
    as_w = float(dapt[dapt["t_drive"] == 170]["wamp_ratio"].median() / ctrl[ctrl["t_drive"] == 170]["wamp_ratio"].median())
    rows.append({
        "source": "Empirical_Mouse_PSM", "condition": "Sanchez2022_2.0D_120vs170_WavNorm",
        "A_fast": af_w, "A_slow": as_w, "ratio_S_over_F": as_w / af_w,
        "A_det": asym_idx(as_w, af_w),
    })

    # Orthogonal drug MLN4924 (130 vs 170m raw)
    mln = df_s[(df_s["dose_dir"] == "4.0M") & (df_s["treatment"] == "MLN4924")]
    af_m = float(mln[mln["t_drive"] == 130]["amp_ratio_late_early"].median())
    as_m = float(mln[mln["t_drive"] == 170]["amp_ratio_late_early"].median())
    rows.append({
        "source": "Empirical_Mouse_MLN4924", "condition": "Sanchez2022_MLN4924_130vs170_Raw",
        "A_fast": af_m, "A_slow": as_m, "ratio_S_over_F": as_m / af_m,
        "A_det": asym_idx(as_m, af_m),
    })

    # 1B. Engine 1 Phase-Only (Kuramoto, ReKu, ERIC — macroscopic R_tissue at matched 0.85 vs 1.20!)
    df_e1 = pd.read_csv(DATA / "engine1_phase_arnold_tongue.csv")
    for (prc, k), g in df_e1[df_e1["eps"] == 1.2].groupby(["prc_type", "kernel"]):
        af = float(g[np.isclose(g["T_drive_over_T0"], 0.85)]["R_tissue_mean"].values[0])
        as_ = float(g[np.isclose(g["T_drive_over_T0"], 1.20)]["R_tissue_mean"].values[0])
        rows.append({
            "source": "Engine1_PhaseOnly", "condition": f"Phase_{prc}_{k}_0.85vs1.20",
            "A_fast": af, "A_slow": as_, "ratio_S_over_F": as_ / af,
            "A_det": asym_idx(as_, af),
        })

    # 1C. Engine 2 Stochastic Stuart-Landau (matched frequency detuning: 0.85 -> dOm=+0.176 vs 1.20 -> dOm=-0.167!!)
    df_e2 = pd.read_csv(DATA / "engine2_sl_arnold_tongue.csv")
    for (fm, mu, q, F), g in df_e2.groupby(["forcing_mode", "mu", "q", "F"]):
        af = float(g[np.isclose(g["T_drive_over_T0"], 0.85)]["amp_macro_mean"].values[0])
        as_ = float(g[np.isclose(g["T_drive_over_T0"], 1.20)]["amp_macro_mean"].values[0])
        rows.append({
            "source": f"Engine2_SL_{fm}", "condition": f"SL_{fm}_mu{mu}_q{q:+.1f}_F{F}",
            "A_fast": af, "A_slow": as_, "ratio_S_over_F": as_ / af,
            "A_det": asym_idx(as_, af),
        })

    # 1D. Engine 3 Exact Analytical Stuart-Landau (0.85 vs 1.20 exact frequency-matched!)
    df_e3 = pd.read_csv(DATA / "engine3_lawA_sl_exact.csv")
    for q in [-1.2, 0.0, 0.6, 1.2, 2.0]:
        g = df_e3[(df_e3["mu"] == 1.2) & (df_e3["F"] == 1.2) & (df_e3["q"] == q)]
        af = float(g[np.isclose(g["T_drive_over_T0"], 0.85, atol=0.006)]["R_locked"].values[0])
        as_ = float(g[np.isclose(g["T_drive_over_T0"], 1.20, atol=0.006)]["R_locked"].values[0])
        rows.append({
            "source": "Engine3_ExactSL", "condition": f"ExactSL_mu1.2_q{q:+.1f}_F1.2",
            "A_fast": af, "A_slow": as_, "ratio_S_over_F": as_ / af,
            "A_det": asym_idx(as_, af),
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(DATA / "tier3_probe_Adet.csv", index=False)
    print(df_out[["source", "condition", "ratio_S_over_F", "A_det"]].to_string(index=False))
    return {"n_conditions": len(df_out), "mouse_120vs170_Adet": float(df_out.iloc[0]["A_det"])}


def probe2_unified_delay_collapse() -> dict:
    print("\n[Tier-3 Probe 2] Unified Delay-Stability Margin M_delay = cos(Om*tau + arctan(q + alpha))...")
    # Pool ALL smooth-kernel delay runs from Engine 1 (Kuramoto + ERIC alpha in {-0.5, 0, +0.5, +1.0})
    # AND Engine 2 (linear_diff q=0, q=+1.0, eric_sl alpha=-0.8, +0.8)!
    e1 = pd.read_csv(DATA / "engine1_delay_stability.csv")
    e2 = pd.read_csv(DATA / "engine2_sl_delay_stability.csv")

    rows = []
    for _, r in e1[e1["kernel"] != "reku"].iterrows():
        om_tau = 2.0 * math.pi * r["tau_over_T0"] * r["omega_eff_ratio"]
        om0_tau = 2.0 * math.pi * r["tau_over_T0"]
        eff_asym = float(r["alpha"])
        m_naive = math.cos(om0_tau)
        m_unif = math.cos(om0_tau + math.atan(eff_asym))
        rows.append({
            "engine": "Engine1_Phase", "kernel": f"{r['kernel']}_a{r['alpha']:+.1f}",
            "tau_over_T0": r["tau_over_T0"], "eff_asym_q_plus_alpha": eff_asym,
            "M_naive_cos_Omtau": m_naive, "M_unified": m_unif,
            "R_glob": r["R_glob_mean"], "R_loc": r["R_loc_mean"],
        })

    for _, r in e2[e2["kernel"] != "reku_sl"].iterrows():
        om0_tau = 2.0 * math.pi * r["tau_over_T0"]
        # Effective asymmetry = alpha + q (Kuramoto phase-reduction equivalence!)
        eff_asym = float(r["alpha"]) + float(r["q"])
        m_naive = math.cos(om0_tau)
        m_unif = math.cos(om0_tau + math.atan(eff_asym))
        rows.append({
            "engine": "Engine2_SL", "kernel": f"{r['kernel']}_a{r['alpha']:+.1f}_q{r['q']:+.1f}",
            "tau_over_T0": r["tau_over_T0"], "eff_asym_q_plus_alpha": eff_asym,
            "M_naive_cos_Omtau": m_naive, "M_unified": m_unif,
            "R_glob": r["R_glob_mean"], "R_loc": r["R_loc_mean"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "tier3_probe_Mdelay_collapse.csv", index=False)

    rho_naive, p_naive = stats.spearmanr(df["M_naive_cos_Omtau"], df["R_glob"])
    rho_unif, p_unif = stats.spearmanr(df["M_unified"], df["R_glob"])
    rho_unif_e1 = stats.spearmanr(df[df["engine"] == "Engine1_Phase"]["M_unified"], df[df["engine"] == "Engine1_Phase"]["R_glob"]).statistic
    rho_unif_e2 = stats.spearmanr(df[df["engine"] == "Engine2_SL"]["M_unified"], df[df["engine"] == "Engine2_SL"]["R_glob"]).statistic
    rho_naive_e2 = stats.spearmanr(df[df["engine"] == "Engine2_SL"]["M_naive_cos_Omtau"], df[df["engine"] == "Engine2_SL"]["R_glob"]).statistic

    # Binary accuracy of M_unified > 0 predicting synchronized state R_glob > 0.5!
    acc_naive = float(np.mean((df["M_naive_cos_Omtau"] > 0) == (df["R_glob"] > 0.5)))
    acc_unif = float(np.mean((df["M_unified"] > 0) == (df["R_glob"] > 0.5)))

    print(f"  POOLED Engine 1 + Engine 2 (N={len(df)} regimes):")
    print(f"    Naive cos(Om*tau)   vs R_glob: Spearman rho={rho_naive:+.4f} (p={p_naive:.2e}) | Sync-boundary accuracy={100*acc_naive:.1f}%")
    print(f"    UNIFIED M_delay     vs R_glob: Spearman rho={rho_unif:+.4f} (p={p_unif:.2e}) | Sync-boundary accuracy={100*acc_unif:.1f}%")
    print(f"    Per-engine M_delay: Engine1 rho={rho_unif_e1:+.4f} | Engine2 SL rho={rho_unif_e2:+.4f} (vs naive SL rho={rho_naive_e2:+.4f})")

    return {
        "n_regimes": int(len(df)),
        "rho_naive": float(rho_naive), "rho_unified": float(rho_unif),
        "p_unified": float(p_unif),
        "acc_naive": acc_naive, "acc_unified": acc_unif,
        "rho_e1": float(rho_unif_e1), "rho_e2": float(rho_unif_e2),
    }


def probe3_mitosis_collapse() -> dict:
    print("\n[Tier-3 Probe 3] Dimensionless Delay-Mitosis Destabilization Number R_mit...")
    e1 = pd.read_csv(DATA / "engine1_clock_mitosis.csv")
    e2 = pd.read_csv(DATA / "engine2_sl_clock_mitosis.csv")

    K = 1.6
    r_div = 0.23
    rows = []
    # Engine 1 (Kuramoto + ERIC uncoupled & gated)
    for _, r in e1[e1["kernel"].isin(["kuramoto", "eric"]) & e1["mode"].isin(["uncoupled", "gated_tight"])].iterrows():
        om0_tau = 2.0 * math.pi * r["tau_over_T0"]
        om0_tm = 2.0 * math.pi * r["T_M_over_T0"]
        asym = float(r["alpha"])
        k_eff = K * max(0.08, math.cos(om0_tau) - asym * math.sin(om0_tau))
        r_mit = (r["r_div_realized"] * (1.0 - math.cos(om0_tm))) / (2.0 * k_eff)
        rows.append({
            "engine": "Engine1_Phase", "config": f"{r['kernel']}_{r['mode']}",
            "tau": r["tau_over_T0"], "T_M": r["T_M_over_T0"], "asym": asym,
            "R_mit_index": r_mit, "exp_neg_Rmit": math.exp(-r_mit),
            "R_glob": r["R_glob_mean"],
        })
    # Engine 2 (Stuart-Landau q=0 and q=+1.0, uncoupled & gated!)
    for _, r in e2.iterrows():
        om0_tau = 2.0 * math.pi * r["tau_over_T0"]
        om0_tm = 2.0 * math.pi * r["T_M_over_T0"]
        asym = float(r["q"])
        k_eff = K * max(0.08, math.cos(om0_tau) - asym * math.sin(om0_tau))
        r_mit = (r_div * (1.0 - math.cos(om0_tm))) / (2.0 * k_eff)
        rows.append({
            "engine": "Engine2_SL", "config": f"SL_q{r['q']:.1f}_{r['mode']}",
            "tau": r["tau_over_T0"], "T_M": r["T_M_over_T0"], "asym": asym,
            "R_mit_index": r_mit, "exp_neg_Rmit": math.exp(-r_mit),
            "R_glob": r["R_glob_mean"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "tier3_probe_Rmit_collapse.csv", index=False)

    rho_all, p_all = stats.spearmanr(df["R_mit_index"], df["R_glob"])
    rho_e1, p_e1 = stats.spearmanr(df[df["engine"] == "Engine1_Phase"]["R_mit_index"], df[df["engine"] == "Engine1_Phase"]["R_glob"])
    rho_e2, p_e2 = stats.spearmanr(df[df["engine"] == "Engine2_SL"]["R_mit_index"], df[df["engine"] == "Engine2_SL"]["R_glob"])
    # Compare against naive R_mit ignoring shear/nonreciprocity (asym=0)
    k_naive = K * np.maximum(0.08, np.cos(2.0 * math.pi * df["tau"]))
    rmit_naive = (r_div * (1.0 - np.cos(2.0 * math.pi * df["T_M"]))) / (2.0 * k_naive)
    rho_naive_e2 = stats.spearmanr(rmit_naive[df["engine"] == "Engine2_SL"], df[df["engine"] == "Engine2_SL"]["R_glob"]).statistic

    print(f"  POOLED Engine 1 + Engine 2 Mitosis Regimes (N={len(df)}):")
    print(f"    Unified R_mit vs R_glob: Spearman rho={rho_all:+.4f} (p={p_all:.2e})")
    print(f"    Engine 1 Phase ABM: rho={rho_e1:+.4f} (p={p_e1:.2e}) | Engine 2 SL: rho={rho_e2:+.4f} (p={p_e2:.2e}; naive asym=0 rho={rho_naive_e2:+.4f})")

    # Map biological species reference points (for r_div=0.2, K=1.6, tau=0.14, q=0.8)
    species_map = {}
    for sp, tm_ratio in [("Human_iPSC_PSM", 0.08), ("Mouse_PSM_vanOostrom2026", 0.13), ("Zebrafish_PSM_Hammond2025", 0.48)]:
        om_tau = 2 * math.pi * 0.14
        k_eff_q = K * max(0.08, math.cos(om_tau) - 0.8 * math.sin(om_tau))
        rm_sp = (0.20 * (1.0 - math.cos(2 * math.pi * tm_ratio))) / (2.0 * k_eff_q)
        species_map[sp] = {"T_M_over_T0": tm_ratio, "R_mit": round(rm_sp, 4), "R_pred": round(math.exp(-rm_sp), 3)}
        print(f"    Species {sp:26s} (T_M/T_0={tm_ratio:.2f}): R_mit={rm_sp:.4f} -> R_pred={math.exp(-rm_sp):.3f}")

    return {
        "n_regimes": int(len(df)),
        "rho_all": float(rho_all), "p_all": float(p_all),
        "rho_e1": float(rho_e1), "rho_e2": float(rho_e2),
        "rho_naive_e2": float(rho_naive_e2),
        "species_map": species_map,
    }


def probe4_reku_mobility_crossover() -> dict:
    print("\n[Tier-3 Probe 4] ReKu Mobility-Rescue Crossover (Ho 2024 vs Roy & Francois 2026)...")
    e1_2d = pd.read_csv(DATA / "engine1_2d_mobility_vortices.csv")
    e3_sm = pd.read_csv(DATA / "engine3_lawB2_reku_smoothing.csv")

    # Compute gain delta_R_y = R_y(mobile r=6) - R_y(static r=0) per kernel!
    gains = []
    for (k, a, t), g in e1_2d.groupby(["kernel", "alpha", "tau_over_T0"]):
        r0 = float(g[g["swap_rate"] == 0.0]["R_transverse_wave"].values[0])
        r6 = float(g[g["swap_rate"] == 6.0]["R_transverse_wave"].values[0])
        v0 = float(g[g["swap_rate"] == 0.0]["vortices_mean"].values[0])
        v6 = float(g[g["swap_rate"] == 6.0]["vortices_mean"].values[0])
        gains.append({
            "kernel": k, "alpha": a, "tau": t,
            "R_y_static": r0, "R_y_mobile6": r6, "R_y_gain": r6 - r0,
            "R_y_rel_gain_pct": 100.0 * (r6 - r0) / max(r0, 1e-6),
            "vort_static": v0, "vort_mobile6": v6, "vort_delta": v6 - v0,
        })
    df_g = pd.DataFrame(gains)
    df_g.to_csv(DATA / "tier3_probe_reku_mobility.csv", index=False)
    print(df_g.to_string(index=False))

    # Analytical peak K_eff for delayed ReKu (tau=0.05) across mixing sigma
    s05 = e3_sm[np.isclose(e3_sm["tau_over_T0"], 0.05)]
    k_min = float(s05[np.isclose(s05["sigma_mix_rad"], 0.05)]["K_eff_Hprime"].values[0])
    k_max = float(s05["K_eff_Hprime"].max())
    sig_opt = float(s05.loc[s05["K_eff_Hprime"].idxmax(), "sigma_mix_rad"])
    print(f"  Analytical ReKu Dead-Zone Escape (tau=0.05): K_eff jumps {k_min:.4f} (sig=0.05) -> peak {k_max:.4f} (sig*={sig_opt:.2f} rad)!")
    return {"reku_tau0_gain": float(df_g[(df_g["kernel"]=="reku") & (df_g["tau"]==0.0)]["R_y_gain"].values[0]),
            "reku_tau008_gain": float(df_g[(df_g["kernel"]=="reku") & (df_g["tau"]==0.08)]["R_y_gain"].values[0]),
            "analytical_keff_peak": k_max, "analytical_sigma_opt": sig_opt}


def main():
    summary = {
        "probe1_Adet": probe1_detuning_amplitude_asymmetry(),
        "probe2_Mdelay": probe2_unified_delay_collapse(),
        "probe3_Rmit": probe3_mitosis_collapse(),
        "probe4_ReKu_mobility": probe4_reku_mobility_crossover(),
    }
    with open(DATA / "tier3_probe_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nTier-3 Custom Probe complete! Saved data/tier3_probe_summary.json.")


if __name__ == "__main__":
    main()
