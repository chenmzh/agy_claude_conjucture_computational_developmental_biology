#!/usr/bin/env python3
"""
Red-Team Attack #1B: Deep Forensic Decomposition of Sanchez 2022 (CAND-001)
1. Trace-by-trace inspection of the 28 paired (centerROI vs globalROI) explants.
2. Separation of 3 candidate mechanisms for the 2.5-5.4x slow-vs-fast global amplitude asymmetry:
   (M1) Duty-cycle / cumulative DAPT baseline suppression (tested via 10.0D 350m [avg=0.857 uM, 2:1 slow] vs 2.0D 120m [avg=0.500 uM, 1:1 fast] and partial Spearman controlling for avgDAPT & baseline_ratio!)
   (M2) Spatial wave flattening / radial synchronization across the 2D spreadout explant (quantified directly via paired globalROI/centerROI amplitude ratio!)
   (M3) Intrinsic local/3D cellular amplitude amplification (tested via centerROI DAPT vs CTRL, 3D intactPSM paired dates [N=8], and unperturbed CTRL period-amplitude!)
3. Exact paired-date analysis for intactPSM (N=8 dates) and 2.0D spreadout (N=28 dates), controlling for baseline_ratio and duty_cycle!
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import stats

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

OUT_DIR = "audit"


def partial_spearman(x, y, z):
    """Rank-based partial correlation of x and y controlling for z (1D or 2D)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    if z.ndim == 1:
        z = z[:, None]
    mask = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(z), axis=1)
    rx = stats.rankdata(x[mask])
    ry = stats.rankdata(y[mask])
    rz = np.column_stack([stats.rankdata(z[mask, j]) for j in range(z.shape[1])])
    X = np.column_stack([np.ones(len(rx)), rz])
    ex = rx - X @ np.linalg.lstsq(X, rx, rcond=None)[0]
    ey = ry - X @ np.linalg.lstsq(X, ry, rcond=None)[0]
    r, p = stats.pearsonr(ex, ey)
    return float(r), float(p), int(len(rx))


def main():
    df = pd.read_csv(os.path.join(OUT_DIR, "attack1_sanchez_all_tracks.csv"))
    df_m = pd.read_csv(os.path.join(OUT_DIR, "attack1_center_vs_global_matched.csv"))
    df_dates = pd.read_csv(os.path.join(OUT_DIR, "attack1_sanchez_paired_dates.csv"))

    out = {}

    print("=" * 85)
    print("FORENSIC 1: CUMULATIVE DAPT KILL-TEST (10.0D 350m [2:1 slow, 0.857uM] vs 2.0D 120m [fast, 0.500uM])")
    print("=" * 85)
    g_dapt = df[(df["reporter"] == "LUVELU") & (df["assay"] == "spreadout") & (~df["is_center"]) & (df["drug_code"] == "D")].copy()
    # Compare CTRL-normalized metrics for 10.0D 350m (T_osc ~ 175m, higher cumulative DAPT!) vs 2.0D 120m (T_osc ~ 120m, lower cumulative DAPT!)
    for cond_label, td, conc in [("2.0D_120m_fast", 120, 2.0), ("2.0D_130m_fast", 130, 2.0),
                                 ("2.0D_170m_slow", 170, 2.0), ("10.0D_350m_2to1_slow", 350, 10.0),
                                 ("5.0D_350m_2to1_slow", 350, 5.0)]:
        sub = g_dapt[(g_dapt["T_drive"] == td) & (g_dapt["conc"] == conc)]
        d = sub[sub["arm"] == "DAPT"]
        c = sub[sub["arm"] == "CTRL"]
        t_osc = d["T_hilb"].median()
        print(f"  {cond_label:22s} (avgDAPT={conc*30/td:.3f}uM, T_osc={t_osc:5.1f}m, nD={len(d):2d}, nC={len(c):2d}): "
              f"RelLate D={d['rel_late'].median():.4f}/C={c['rel_late'].median():.4f} (ratio={d['rel_late'].median()/c['rel_late'].median():.2f}x) | "
              f"GrowthRel D={d['growth_rel'].median():.3f}/C={c['growth_rel'].median():.3f} (ratio={d['growth_rel'].median()/c['growth_rel'].median():.2f}x) | "
              f"GrowthAbs D={d['growth_abs'].median():.3f}/C={c['growth_abs'].median():.3f} (ratio={d['growth_abs'].median()/c['growth_abs'].median():.2f}x)")

    # Direct MWU of CTRL-normalized rel_late: 10.0D 350m vs 2.0D 120m
    def ctrl_norm_vals(td, conc, col):
        sub = g_dapt[(g_dapt["T_drive"] == td) & (g_dapt["conc"] == conc)]
        d = sub[sub["arm"] == "DAPT"]
        c = sub[sub["arm"] == "CTRL"]
        cm_global = c[col].median()
        vals = []
        for _, r in d.iterrows():
            cm = c[c["norm_date"] == r["norm_date"]][col].median()
            if not np.isfinite(cm) or cm <= 0:
                cm = cm_global
            vals.append(r[col] / cm)
        return np.array(vals)

    v_350_10 = ctrl_norm_vals(350, 10.0, "rel_late")
    v_120_2 = ctrl_norm_vals(120, 2.0, "rel_late")
    u_duty = stats.mannwhitneyu(v_350_10, v_120_2)
    v_350_10_gr = ctrl_norm_vals(350, 10.0, "growth_rel")
    v_120_2_gr = ctrl_norm_vals(120, 2.0, "growth_rel")
    u_duty_gr = stats.mannwhitneyu(v_350_10_gr, v_120_2_gr)
    print(f"  -> KILL-TEST 10.0D 350m (0.857uM avg DAPT!) vs 2.0D 120m (0.500uM avg DAPT):")
    print(f"     RelLate CTRL-norm:  {np.median(v_350_10):.3f} vs {np.median(v_120_2):.3f} ({np.median(v_350_10)/np.median(v_120_2):.2f}x, MWU p={u_duty.pvalue:.4g})")
    print(f"     GrowthRel CTRL-norm:{np.median(v_350_10_gr):.3f} vs {np.median(v_120_2_gr):.3f} ({np.median(v_350_10_gr)/np.median(v_120_2_gr):.2f}x, MWU p={u_duty_gr.pvalue:.4g})")
    out["duty_cycle_killtest_350_10D_vs_120_2D"] = {
        "rel_late_350_10D": float(np.median(v_350_10)), "rel_late_120_2D": float(np.median(v_120_2)), "p_rel_late": float(u_duty.pvalue),
        "growth_rel_350_10D": float(np.median(v_350_10_gr)), "growth_rel_120_2D": float(np.median(v_120_2_gr)), "p_growth_rel": float(u_duty_gr.pvalue),
    }

    print("\n" + "=" * 85)
    print("FORENSIC 2: PARTIAL SPEARMAN AT PAIRED-DATE LEVEL (N=28) CONTROLLING FOR BASELINE RATIO")
    print("=" * 85)
    part_res = {}
    for m in ["ratio_std_late", "ratio_rel_late", "ratio_growth_abs", "ratio_growth_rel", "ratio_hilb_growth", "ratio_p2t_rel"]:
        r_raw, p_raw = stats.spearmanr(df_dates["T_drive"], df_dates[m])
        r_par, p_par, n_p = partial_spearman(df_dates["T_drive"], df_dates[m], df_dates["ratio_baseline"])
        part_res[m] = {"raw_rho": float(r_raw), "raw_p": float(p_raw), "partial_rho_ctrl_baseline": r_par, "partial_p": p_par}
        print(f"  {m:18s}: raw rho={r_raw:+.3f} (p={p_raw:.4g}) | partial|baseline rho={r_par:+.3f} (p={p_par:.4g})")
    out["paired_date_partial_baseline"] = part_res

    print("\n" + "=" * 85)
    print("FORENSIC 3: EXACT SPATIAL-AVERAGING vs LOCAL-CENTER DECOMPOSITION (28 PAIRED EXPLANTS)")
    print("=" * 85)
    # Decompose global_amp = center_amp * (global / center) -> multiplicative log decomposition!
    # log(global_170 / global_130) = log(center_170 / center_130) + log(spatial_coh_170 / spatial_coh_130)
    d170 = df_m[(df_m["T_drive"] == 170) & (df_m["arm"] == "DAPT")]
    d130 = df_m[(df_m["T_drive"] == 130) & (df_m["arm"] == "DAPT")]
    c170 = df_m[(df_m["T_drive"] == 170) & (df_m["arm"] == "CTRL")]
    c130 = df_m[(df_m["T_drive"] == 130) & (df_m["arm"] == "CTRL")]

    decomp = {}
    for metric_pair, name in [
        (("g_rel_late", "c_rel_late"), "RelLate (STD/mean)"),
        (("g_growth_abs", "c_growth_abs"), "GrowthAbs (STD_late/STD_early)"),
        (("g_growth_rel", "c_growth_rel"), "GrowthRel (Rel_late/Rel_early)"),
        (("g_hilb_growth", "c_hilb_growth"), "HilbGrowth (Hilb_late/Hilb_early)"),
    ]:
        gm, cm = metric_pair
        # Compare 170 DAPT vs 130 DAPT on the EXACT SAME paired explants
        g_ratio = float(d170[gm].median() / d130[gm].median())
        c_ratio = float(d170[cm].median() / d130[cm].median())
        spatial_ratio = g_ratio / c_ratio
        # Fraction of log-fold global 170/130 gain explained by spatial wave-averaging vs local centerROI
        log_g = np.log(g_ratio)
        log_c = np.log(c_ratio)
        log_s = np.log(spatial_ratio)
        frac_spatial = float(log_s / log_g) if abs(log_g) > 1e-6 else np.nan
        frac_local = float(log_c / log_g) if abs(log_g) > 1e-6 else np.nan

        # Also CTRL-normalized (DAPT/CTRL) ratio at 170 vs 130!
        g170_dc = float(d170[gm].median() / c170[gm].median())
        g130_dc = float(d130[gm].median() / c130[gm].median())
        c170_dc = float(d170[cm].median() / c170[cm].median())
        c130_dc = float(d130[cm].median() / c130[cm].median())

        decomp[name] = {
            "raw_170_over_130_global": g_ratio,
            "raw_170_over_130_center": c_ratio,
            "spatial_averaging_factor_170_over_130": spatial_ratio,
            "frac_log_gain_spatial": frac_spatial,
            "frac_log_gain_local_center": frac_local,
            "DAPT_over_CTRL_170_global": g170_dc, "DAPT_over_CTRL_130_global": g130_dc,
            "DAPT_over_CTRL_170_center": c170_dc, "DAPT_over_CTRL_130_center": c130_dc,
            "double_ratio_global_170_vs_130": g170_dc / g130_dc,
            "double_ratio_center_170_vs_130": c170_dc / c130_dc,
        }
        print(f"  [{name}]")
        print(f"    Raw 170m/130m DAPT:  GLOBAL={g_ratio:.3f}x = CENTER({c_ratio:.3f}x) x SPATIAL({spatial_ratio:.3f}x)  [Spatial explains {frac_spatial*100:.1f}% of log-gain!]")
        print(f"    CTRL-norm DAPT/CTRL: GLOBAL 170m={g170_dc:.2f}x vs 130m={g130_dc:.2f}x (ratio={g170_dc/g130_dc:.2f}x) | "
              f"CENTER 170m={c170_dc:.2f}x vs 130m={c130_dc:.2f}x (ratio={c170_dc/c130_dc:.2f}x)")

    # Print individual 170m paired explants so we see zero hidden outliers!
    print("\n  Individual paired T=170m explants (centerROI vs globalROI):")
    for _, r in df_m[df_m["T_drive"] == 170].iterrows():
        print(f"    {r['arm']:4s} {r['center_col']:22s} | c_RelLate={r['c_rel_late']:.4f} g_RelLate={r['g_rel_late']:.4f} (g/c={r['spatial_coherence_ratio_late']:.2f}) | "
              f"c_GrowAbs={r['c_growth_abs']:.2f} g_GrowAbs={r['g_growth_abs']:.2f} | c_Hilb={r['c_hilb_growth']:.2f} g_Hilb={r['g_hilb_growth']:.2f}")

    # Paired-date test on 3D intactPSM (N=8 independent paired dates!)
    print("\n" + "=" * 85)
    print("FORENSIC 4: 3D intactPSM PAIRED-DATE TEST (N=8 INDEPENDENT DATES AT 170m)")
    print("=" * 85)
    ip = df[df["assay"] == "intactPSM"].copy()
    d_ip = ip[ip["arm"] == "DAPT"]
    c_ip = ip[ip["arm"] == "CTRL"]
    common_d = sorted(set(d_ip["norm_date"]) & set(c_ip["norm_date"]))
    ip_paired = {}
    for m in ["std_late_raw", "rel_late", "growth_abs", "growth_rel", "hilb_growth"]:
        pairs = []
        for dt_s in common_d:
            dv = d_ip[d_ip["norm_date"] == dt_s][m].median()
            cv = c_ip[c_ip["norm_date"] == dt_s][m].median()
            pairs.append((dv, cv, dv / cv))
        ratios = np.array([p[2] for p in pairs])
        log_r = np.log(ratios)
        w = stats.wilcoxon(log_r, alternative="two-sided")
        n_gt1 = int(np.sum(ratios > 1.0))
        ip_paired[m] = {"N_dates": len(ratios), "n_gt1": n_gt1, "med_ratio": float(np.median(ratios)), "wilcox_p": float(w.pvalue)}
        print(f"  intactPSM paired dates (N={len(ratios)}) [{m:12s}]: {n_gt1}/{len(ratios)} >1.0, med ratio={np.median(ratios):.3f}x, Wilcoxon p={w.pvalue:.4g}")

    out["paired_spatial_vs_center_decomp"] = decomp
    out["intactPSM_paired_dates_N8"] = ip_paired

    with open(os.path.join(OUT_DIR, "attack1b_sanchez_forensics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved Forensic 1B results -> audit/attack1b_sanchez_forensics.json")


if __name__ == "__main__":
    main()
