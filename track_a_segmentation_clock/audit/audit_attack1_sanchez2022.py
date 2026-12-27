#!/usr/bin/env python3
"""
Red-Team Attack #1: Independent From-Scratch Audit of Sanchez et al. (2022) Mouse PSM Entrainment
Targets: CAND-001 (Detuning-Asymmetric Amplitude Amplification) and CAND-007 (Arnold Tongue Calibration)
Zero imports from Explorer scripts/. Directly reads raw_data/sanchez2022/ TSV files.
"""

import os
import re
import glob
import json
import math
import numpy as np
import pandas as pd
from scipy import signal, stats

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

RAW_DIR = "raw_data/sanchez2022"
OUT_DIR = "audit"
os.makedirs(OUT_DIR, exist_ok=True)


def parse_filename(path):
    rel = os.path.relpath(path, RAW_DIR)
    parts = rel.split(os.sep)
    reporter = parts[0]       # LUVELU or AXIN2-GSAGS-ACHILLES
    assay = parts[1]          # spreadout or intactPSM
    dose_dir = parts[2]       # 0.5D, 1.0D, 2.0D, 4.0M, etc.
    fname = os.path.basename(path)
    is_center = fname.startswith("centerROI_")
    m = re.search(r"(\d+\.\d+)([DM])_(?:tail_)?(\d+)\+(\d+)_(CTRL|DAPT|MLN4924)\.txt$", fname)
    if not m:
        raise ValueError(f"Unparsed filename: {rel}")
    conc = float(m.group(1))
    drug_code = m.group(2)
    off_min = int(m.group(3))
    on_min = int(m.group(4))
    arm = m.group(5)
    t_drive = off_min + on_min
    return {
        "rel_path": rel,
        "reporter": reporter,
        "assay": assay,
        "is_center": is_center,
        "conc": conc,
        "drug_code": drug_code,
        "off_min": off_min,
        "on_min": on_min,
        "T_drive": t_drive,
        "duty_cycle": on_min / t_drive,
        "mean_conc": conc * on_min / t_drive,
        "arm": arm,
    }


def extract_date_and_id(col_name):
    # Normalize known typos in date prefixes if needed, keep raw too
    s = col_name.strip()
    m = re.match(r"^(\d{8,9})", s)
    raw_date = m.group(1) if m else "UNKNOWN"
    # Fix obvious 9-digit typo 201702616 -> 20170616 for matching inspection
    norm_date = "20170616" if raw_date == "201702616" else raw_date
    # Canonical explant key (strip _center, normalize typos)
    canon = re.sub(r"_center$", "", s)
    canon = canon.replace("201702616", "20170616")
    return raw_date, norm_date, canon


def detrend_poly(t, y, deg=2):
    coef = np.polyfit(t, y, deg)
    trend = np.polyval(coef, t)
    return y - trend, trend


def compute_trace_metrics(t_min, y_raw, t_drive):
    """Completely independent multi-estimator trace quantification."""
    valid = np.isfinite(t_min) & np.isfinite(y_raw)
    t = t_min[valid].astype(float)
    y = y_raw[valid].astype(float)
    if len(t) < 60:
        return None
    dt = np.median(np.diff(t))
    if dt <= 0:
        return None

    # Ensure monotonic regular grid (dt=10 min)
    # 1. Zero-bandpass cubic-detrended residual on full trace (t >= 0)
    res_full, trend_full = detrend_poly(t, y, deg=3)
    mean_full = float(np.mean(y))

    # Split early (pre-locking: 0..400 min) vs late (entrained: 500..1150 min)
    m_early = (t >= 0) & (t <= 400)
    m_late = (t >= 500) & (t <= min(1150, t[-1]))
    if np.sum(m_early) < 20 or np.sum(m_late) < 30:
        return None

    # Local detrending inside early and late windows (linear detrend = zero bandpass!)
    res_early, tr_early = detrend_poly(t[m_early], y[m_early], deg=1)
    res_late, tr_late = detrend_poly(t[m_late], y[m_late], deg=2)

    std_early_raw = float(np.std(res_early, ddof=1))
    std_late_raw = float(np.std(res_late, ddof=1))
    mean_early = float(np.mean(y[m_early]))
    mean_late = float(np.mean(y[m_late]))

    # Baseline-normalized relative oscillation amplitude (CV = STD / mean) -> scale & gain invariant!
    rel_early = std_early_raw / max(mean_early, 1e-6)
    rel_late = std_late_raw / max(mean_late, 1e-6)

    # Within-explant growth ratios (late / early) -> completely removes session/explant gain!
    growth_abs = std_late_raw / max(std_early_raw, 1e-6)
    growth_rel = rel_late / max(rel_early, 1e-6)
    baseline_ratio = mean_late / max(mean_early, 1e-6)

    # Direct peak-to-trough amplitude in late window (zero bandpass, light 3-pt smooth only)
    y_sm = np.convolve(res_late, np.array([0.25, 0.5, 0.25]), mode="same")
    pks, _ = signal.find_peaks(y_sm, distance=max(5, int(0.55 * min(t_drive, 180) / dt)))
    trs, _ = signal.find_peaks(-y_sm, distance=max(5, int(0.55 * min(t_drive, 180) / dt)))
    if len(pks) >= 2 and len(trs) >= 2:
        p2t_late = float(np.median(y_sm[pks]) - np.median(y_sm[trs]))
        p2t_rel_late = p2t_late / max(mean_late, 1e-6)
        t_p2p = float(np.median(np.diff(t[m_late][pks])))
    else:
        p2t_late = np.nan
        p2t_rel_late = np.nan
        t_p2p = np.nan

    # Broadband Butterworth + Hilbert envelope (period 70..260 min)
    fs = 1.0 / dt
    nyq = 0.5 * fs
    low = (1.0 / 260.0) / nyq
    high = min(0.95, (1.0 / 70.0) / nyq)
    sos = signal.butter(3, [low, high], btype="bandpass", output="sos")
    y_bp = signal.sosfiltfilt(sos, res_full)
    analytic = signal.hilbert(y_bp)
    env = np.abs(analytic)
    phi = np.angle(analytic)

    hilb_early = float(np.median(env[m_early]))
    hilb_late = float(np.median(env[m_late]))
    hilb_growth = hilb_late / max(hilb_early, 1e-6)
    hilb_rel_late = hilb_late / max(mean_late, 1e-6)

    # Phase-locking value (PLV) to external drive period T_drive in late window
    t_late = t[m_late]
    phi_late = phi[m_late]
    drive_phase = 2.0 * np.pi * t_late / float(t_drive)
    plv = float(np.abs(np.mean(np.exp(1j * (phi_late - drive_phase)))))

    # Also compute Hilbert period (unwrapped phase slope in late window)
    phi_unw = np.unwrap(phi_late)
    slope, _ = np.polyfit(t_late, phi_unw, 1)
    t_hilb = float(2.0 * np.pi / slope) if slope > 1e-5 else np.nan

    return {
        "n_frames": len(t),
        "t_max": float(t[-1]),
        "mean_full": mean_full,
        "mean_early": mean_early,
        "mean_late": mean_late,
        "baseline_ratio": baseline_ratio,
        "std_early_raw": std_early_raw,
        "std_late_raw": std_late_raw,
        "rel_early": rel_early,
        "rel_late": rel_late,
        "growth_abs": growth_abs,
        "growth_rel": growth_rel,
        "p2t_late": p2t_late,
        "p2t_rel_late": p2t_rel_late,
        "hilb_early": hilb_early,
        "hilb_late": hilb_late,
        "hilb_rel_late": hilb_rel_late,
        "hilb_growth": hilb_growth,
        "T_p2p": t_p2p,
        "T_hilb": t_hilb,
        "PLV": plv,
    }


def perm_spearman(x, y, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    obs = stats.spearmanr(x, y).statistic
    cnt = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        r = stats.spearmanr(x, yp).statistic
        if abs(r) >= abs(obs):
            cnt += 1
    return float(obs), float((cnt + 1) / (n_perm + 1))


def perm_diff_medians(a, b, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    obs = float(np.median(a) - np.median(b))
    pool = np.concatenate([a, b])
    na = len(a)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(pool)
        d = np.median(p[:na]) - np.median(p[na:])
        if abs(d) >= abs(obs):
            cnt += 1
    return obs, float((cnt + 1) / (n_perm + 1))


def main():
    files = sorted(glob.glob(os.path.join(RAW_DIR, "**", "*.txt"), recursive=True))
    print(f"Found {len(files)} raw TSV files in {RAW_DIR}")

    rows = []
    for fpath in files:
        meta = parse_filename(fpath)
        df = pd.read_csv(fpath, sep="\t")
        t_col = df.columns[0]
        # Verify time unit: Sanchez TIME column is 0, 1, 2... (10 min/frame) OR minutes?
        t_vals = pd.to_numeric(df[t_col], errors="coerce").to_numpy()
        dt_raw = np.nanmedian(np.diff(t_vals[np.isfinite(t_vals)]))
        t_min = t_vals * 10.0 if dt_raw <= 2.0 else t_vals

        for col in df.columns[1:]:
            y_vals = pd.to_numeric(df[col], errors="coerce").to_numpy()
            metrics = compute_trace_metrics(t_min, y_vals, meta["T_drive"])
            if metrics is None:
                continue
            raw_date, norm_date, canon_id = extract_date_and_id(col)
            rec = dict(meta)
            rec.update({
                "col_name": col,
                "raw_date": raw_date,
                "norm_date": norm_date,
                "canon_id": canon_id,
            })
            rec.update(metrics)
            rows.append(rec)

    df_all = pd.DataFrame(rows)
    df_all.to_csv(os.path.join(OUT_DIR, "attack1_sanchez_all_tracks.csv"), index=False)
    print(f"Parsed {len(df_all)} valid explant tracks across {len(files)} files.")

    summary = {"total_tracks": int(len(df_all)), "n_files": int(len(files))}

    # =========================================================================
    # ATTACK 1A: PAIRED WITHIN-EXPLANT centerROI vs globalROI DECOMPOSITION
    # =========================================================================
    print("\n" + "=" * 80)
    print("ATTACK 1A: SPATIAL WAVE-FLATTENING CONFOUNDER (centerROI vs globalROI vs intactPSM)")
    print("=" * 80)

    c_df = df_all[(df_all["reporter"] == "LUVELU") & (df_all["assay"] == "spreadout") & (df_all["is_center"])].copy()
    g_df = df_all[(df_all["reporter"] == "LUVELU") & (df_all["assay"] == "spreadout") & (~df_all["is_center"]) & (df_all["conc"] == 2.0) & (df_all["drug_code"] == "D")].copy()

    # Summary table for centerROI vs globalROI at T=130 and T=170
    roi_comp = {}
    for label, sub in [("globalROI", g_df[g_df["T_drive"].isin([130, 170])]),
                       ("centerROI", c_df)]:
        roi_comp[label] = {}
        print(f"\n--- {label} (2.0 uM DAPT vs CTRL at 130m and 170m) ---")
        for td in [130, 170]:
            for arm in ["CTRL", "DAPT"]:
                s = sub[(sub["T_drive"] == td) & (sub["arm"] == arm)]
                rec = {
                    "n": int(len(s)),
                    "n_dates": int(s["norm_date"].nunique()),
                    "med_std_late": float(s["std_late_raw"].median()) if len(s) else None,
                    "med_rel_late": float(s["rel_late"].median()) if len(s) else None,
                    "med_growth_abs": float(s["growth_abs"].median()) if len(s) else None,
                    "med_growth_rel": float(s["growth_rel"].median()) if len(s) else None,
                    "med_hilb_growth": float(s["hilb_growth"].median()) if len(s) else None,
                    "med_baseline_ratio": float(s["baseline_ratio"].median()) if len(s) else None,
                    "med_mean_late": float(s["mean_late"].median()) if len(s) else None,
                    "med_PLV": float(s["PLV"].median()) if len(s) else None,
                }
                roi_comp[label][f"{td}_{arm}"] = rec
                if len(s):
                    print(f"  T={td} {arm:4s} (n={len(s):2d}, dates={s['norm_date'].nunique():2d}): "
                          f"STD_late={rec['med_std_late']:6.1f} | RelAmp(STD/mean)={rec['med_rel_late']:.4f} | "
                          f"Growth_abs(L/E)={rec['med_growth_abs']:.3f} | Growth_rel={rec['med_growth_rel']:.3f} | "
                          f"Hilb_L/E={rec['med_hilb_growth']:.3f} | Mean_L/E={rec['med_baseline_ratio']:.3f} | PLV={rec['med_PLV']:.3f}")

        # Statistical tests for DAPT vs CTRL at 130m and 170m, and 170m DAPT vs 130m DAPT
        for td in [130, 170]:
            d = sub[(sub["T_drive"] == td) & (sub["arm"] == "DAPT")]
            c = sub[(sub["T_drive"] == td) & (sub["arm"] == "CTRL")]
            for metric in ["std_late_raw", "rel_late", "growth_abs", "growth_rel", "hilb_growth"]:
                u = stats.mannwhitneyu(d[metric], c[metric], alternative="two-sided")
                ratio = float(d[metric].median() / max(c[metric].median(), 1e-9))
                roi_comp[label][f"DAPT_vs_CTRL_{td}_{metric}"] = {"ratio": ratio, "p": float(u.pvalue)}
                if metric in ["growth_abs", "rel_late", "hilb_growth"]:
                    print(f"    -> {label} T={td} DAPT/CTRL [{metric}]: ratio={ratio:.3f}x, MWU p={u.pvalue:.4g}")

        d170 = sub[(sub["T_drive"] == 170) & (sub["arm"] == "DAPT")]
        d130 = sub[(sub["T_drive"] == 130) & (sub["arm"] == "DAPT")]
        for metric in ["std_late_raw", "rel_late", "growth_abs", "growth_rel", "hilb_growth"]:
            u = stats.mannwhitneyu(d170[metric], d130[metric], alternative="two-sided")
            ratio = float(d170[metric].median() / max(d130[metric].median(), 1e-9))
            roi_comp[label][f"170_vs_130_DAPT_{metric}"] = {"ratio": ratio, "p": float(u.pvalue)}
            if metric in ["growth_abs", "rel_late", "hilb_growth"]:
                print(f"    -> {label} 170m/130m DAPT [{metric}]: ratio={ratio:.3f}x, MWU p={u.pvalue:.4g}")

    # EXACT SAME-EXPLANT MATCHING between centerROI and globalROI!
    print("\n--- EXACT PAIRED SAME-EXPLANT MATCH (centerROI vs globalROI) ---")
    matched_rows = []
    for _, crow in c_df.iterrows():
        cid = crow["canon_id"]
        gmatch = g_df[(g_df["T_drive"] == crow["T_drive"]) & (g_df["arm"] == crow["arm"]) & (g_df["canon_id"] == cid)]
        if len(gmatch) == 0:
            # Try matching on date + well suffix (W##)
            wm = re.search(r"(W\d+)", cid)
            if wm:
                w = wm.group(1)
                gmatch = g_df[(g_df["T_drive"] == crow["T_drive"]) & (g_df["arm"] == crow["arm"]) &
                              (g_df["norm_date"] == crow["norm_date"]) & (g_df["canon_id"].str.contains(w))]
        if len(gmatch) >= 1:
            grow = gmatch.iloc[0]
            matched_rows.append({
                "T_drive": crow["T_drive"],
                "arm": crow["arm"],
                "date": crow["norm_date"],
                "center_col": crow["col_name"],
                "global_col": grow["col_name"],
                "c_std_late": crow["std_late_raw"],
                "g_std_late": grow["std_late_raw"],
                "c_rel_late": crow["rel_late"],
                "g_rel_late": grow["rel_late"],
                "c_growth_abs": crow["growth_abs"],
                "g_growth_abs": grow["growth_abs"],
                "c_growth_rel": crow["growth_rel"],
                "g_growth_rel": grow["growth_rel"],
                "c_hilb_growth": crow["hilb_growth"],
                "g_hilb_growth": grow["hilb_growth"],
                "c_mean_late": crow["mean_late"],
                "g_mean_late": grow["mean_late"],
                "spatial_coherence_ratio_late": grow["rel_late"] / max(crow["rel_late"], 1e-9),
                "spatial_coherence_growth": grow["growth_rel"] / max(crow["growth_rel"], 1e-9),
            })

    df_match = pd.DataFrame(matched_rows)
    df_match.to_csv(os.path.join(OUT_DIR, "attack1_center_vs_global_matched.csv"), index=False)
    print(f"Matched {len(df_match)} / {len(c_df)} centerROI explants to exact same globalROI explant!")
    matched_summary = {}
    if len(df_match):
        for (td, arm), grp in df_match.groupby(["T_drive", "arm"]):
            rec = {
                "n": int(len(grp)),
                "c_growth_abs": float(grp["c_growth_abs"].median()),
                "g_growth_abs": float(grp["g_growth_abs"].median()),
                "c_growth_rel": float(grp["c_growth_rel"].median()),
                "g_growth_rel": float(grp["g_growth_rel"].median()),
                "c_rel_late": float(grp["c_rel_late"].median()),
                "g_rel_late": float(grp["g_rel_late"].median()),
                "g_over_c_rel_late": float(grp["spatial_coherence_ratio_late"].median()),
                "g_over_c_growth_rel": float(grp["spatial_coherence_growth"].median()),
            }
            matched_summary[f"{td}_{arm}"] = rec
            print(f"  Paired T={td} {arm:4s} (n={len(grp):2d}): "
                  f"center Growth_abs={rec['c_growth_abs']:.3f}, global Growth_abs={rec['g_growth_abs']:.3f} | "
                  f"center RelLate={rec['c_rel_late']:.4f}, global RelLate={rec['g_rel_late']:.4f} | "
                  f"global/center RelLate={rec['g_over_c_rel_late']:.3f} | global/center GrowthRel={rec['g_over_c_growth_rel']:.3f}")

        # Test whether global/center coherence ratio jumps more at 170m DAPT vs 130m DAPT and vs CTRL!
        g170d = df_match[(df_match["T_drive"] == 170) & (df_match["arm"] == "DAPT")]
        g130d = df_match[(df_match["T_drive"] == 130) & (df_match["arm"] == "DAPT")]
        g170c = df_match[(df_match["T_drive"] == 170) & (df_match["arm"] == "CTRL")]
        g130c = df_match[(df_match["T_drive"] == 130) & (df_match["arm"] == "CTRL")]
        if len(g170d) and len(g130d):
            u_sc = stats.mannwhitneyu(g170d["spatial_coherence_ratio_late"], g130d["spatial_coherence_ratio_late"])
            u_sg = stats.mannwhitneyu(g170d["spatial_coherence_growth"], g130d["spatial_coherence_growth"])
            print(f"  Spatial averaging ratio (global/center RelLate) 170m DAPT vs 130m DAPT: "
                  f"{g170d['spatial_coherence_ratio_late'].median():.3f} vs {g130d['spatial_coherence_ratio_late'].median():.3f} (MWU p={u_sc.pvalue:.4g})")
            print(f"  Spatial growth ratio (global/center GrowthRel) 170m DAPT vs 130m DAPT: "
                  f"{g170d['spatial_coherence_growth'].median():.3f} vs {g130d['spatial_coherence_growth'].median():.3f} (MWU p={u_sg.pvalue:.4g})")
            matched_summary["spatial_coherence_170_vs_130_p"] = float(u_sc.pvalue)
            matched_summary["spatial_growth_170_vs_130_p"] = float(u_sg.pvalue)
        if len(g170d) and len(g170c):
            u_c170 = stats.mannwhitneyu(g170d["c_growth_rel"], g170c["c_growth_rel"])
            u_g170 = stats.mannwhitneyu(g170d["g_growth_rel"], g170c["g_growth_rel"])
            print(f"  Paired T=170 DAPT vs CTRL: center Growth_rel {g170d['c_growth_rel'].median():.3f} vs {g170c['c_growth_rel'].median():.3f} (p={u_c170.pvalue:.4g}); "
                  f"global Growth_rel {g170d['g_growth_rel'].median():.3f} vs {g170c['g_growth_rel'].median():.3f} (p={u_g170.pvalue:.4g})")

    summary["roi_comparison"] = roi_comp
    summary["paired_center_vs_global"] = matched_summary

    # =========================================================================
    # ATTACK 1B: 3D intactPSM & AXIN2 & MLN4924 INDEPENDENT COHORTS
    # =========================================================================
    print("\n" + "=" * 80)
    print("ATTACK 1B: 3D intactPSM, AXIN2 (Wnt reporter), AND MLN4924 (ORTHOGONAL DRUG)")
    print("=" * 80)

    other_cohorts = {}
    for name, mask in [
        ("intactPSM_170m", (df_all["assay"] == "intactPSM")),
        ("AXIN2_170m", (df_all["reporter"] == "AXIN2-GSAGS-ACHILLES")),
        ("MLN4924_130m", (df_all["drug_code"] == "M") & (df_all["T_drive"] == 130)),
        ("MLN4924_170m", (df_all["drug_code"] == "M") & (df_all["T_drive"] == 170)),
    ]:
        sub = df_all[mask]
        trt = sub[sub["arm"] != "CTRL"]
        ctl = sub[sub["arm"] == "CTRL"]
        rec = {"n_trt": int(len(trt)), "n_ctl": int(len(ctl)),
               "dates_trt": int(trt["norm_date"].nunique()), "dates_ctl": int(ctl["norm_date"].nunique())}
        print(f"\n--- {name} (trt n={len(trt)} [{rec['dates_trt']}d], ctrl n={len(ctl)} [{rec['dates_ctl']}d]) ---")
        for m in ["std_late_raw", "rel_late", "growth_abs", "growth_rel", "hilb_growth", "baseline_ratio"]:
            mt = float(trt[m].median())
            mc = float(ctl[m].median())
            u = stats.mannwhitneyu(trt[m], ctl[m], alternative="two-sided")
            rec[m] = {"trt": mt, "ctl": mc, "ratio": mt / max(mc, 1e-9), "p": float(u.pvalue)}
            print(f"  {m:16s}: trt={mt:7.4f} vs ctl={mc:7.4f} | ratio={mt/max(mc,1e-9):.3f}x | MWU p={u.pvalue:.4g}")
        # Also date-level paired ratio for intactPSM!
        common_dates = sorted(set(trt["norm_date"]) & set(ctl["norm_date"]))
        if len(common_dates) >= 2:
            date_ratios = []
            for d in common_dates:
                rt = trt[trt["norm_date"] == d]["growth_rel"].median()
                rc = ctl[ctl["norm_date"] == d]["growth_rel"].median()
                gt = trt[trt["norm_date"] == d]["growth_abs"].median()
                gc = ctl[ctl["norm_date"] == d]["growth_abs"].median()
                date_ratios.append((d, rt / max(rc, 1e-9), gt / max(gc, 1e-9)))
            print(f"  Paired dates ({len(common_dates)}): " +
                  ", ".join([f"{d}: rel={r:.2f}x/abs={a:.2f}x" for d, r, a in date_ratios]))
            rec["paired_dates"] = [{"date": d, "rel_ratio": float(r), "abs_ratio": float(a)} for d, r, a in date_ratios]
        other_cohorts[name] = rec
    summary["other_cohorts"] = other_cohorts

    # =========================================================================
    # ATTACK 1C: STRICT PAIRED-DATE ANALYSIS ACROSS ALL 2.0D PERIODS (120..180m)
    # =========================================================================
    print("\n" + "=" * 80)
    print("ATTACK 1C: STRICT PAIRED-DATE & EXPLANT DETUNING ASYMMETRY (2.0D spreadout)")
    print("=" * 80)

    g2 = df_all[(df_all["reporter"] == "LUVELU") & (df_all["assay"] == "spreadout") &
                (~df_all["is_center"]) & (df_all["conc"] == 2.0) & (df_all["drug_code"] == "D")].copy()

    # Build paired-date table (1 row per independent experimental date & T_drive)
    date_rows = []
    for (td, dt_str), grp in g2.groupby(["T_drive", "norm_date"]):
        d = grp[grp["arm"] == "DAPT"]
        c = grp[grp["arm"] == "CTRL"]
        if len(d) > 0 and len(c) > 0:
            date_rows.append({
                "T_drive": int(td),
                "date": dt_str,
                "n_dapt": int(len(d)),
                "n_ctrl": int(len(c)),
                "dapt_std_late": float(d["std_late_raw"].median()),
                "ctrl_std_late": float(c["std_late_raw"].median()),
                "ratio_std_late": float(d["std_late_raw"].median() / max(c["std_late_raw"].median(), 1e-9)),
                "ratio_rel_late": float(d["rel_late"].median() / max(c["rel_late"].median(), 1e-9)),
                "ratio_growth_abs": float(d["growth_abs"].median() / max(c["growth_abs"].median(), 1e-9)),
                "ratio_growth_rel": float(d["growth_rel"].median() / max(c["growth_rel"].median(), 1e-9)),
                "ratio_hilb_growth": float(d["hilb_growth"].median() / max(c["hilb_growth"].median(), 1e-9)),
                "ratio_p2t_rel": float(d["p2t_rel_late"].median() / max(c["p2t_rel_late"].median(), 1e-9)),
                "ratio_baseline": float(d["baseline_ratio"].median() / max(c["baseline_ratio"].median(), 1e-9)),
                "dapt_growth_abs": float(d["growth_abs"].median()),
                "ctrl_growth_abs": float(c["growth_abs"].median()),
                "dapt_growth_rel": float(d["growth_rel"].median()),
                "ctrl_growth_rel": float(c["growth_rel"].median()),
            })

    df_dates = pd.DataFrame(date_rows).sort_values(["T_drive", "date"])
    df_dates.to_csv(os.path.join(OUT_DIR, "attack1_sanchez_paired_dates.csv"), index=False)
    print(f"Strict paired experimental dates (2.0D global spreadout): N = {len(df_dates)} dates")

    print("\nPer-T_drive medians (paired-date level & explant level):")
    for td, grp in df_dates.groupby("T_drive"):
        print(f"  T={td:3d}m (N_dates={len(grp):2d}, n_DAPT={grp['n_dapt'].sum():2d}, n_CTRL={grp['n_ctrl'].sum():2d}): "
              f"Ratio_STD={grp['ratio_std_late'].median():.3f} | Ratio_RelAmp={grp['ratio_rel_late'].median():.3f} | "
              f"Ratio_GrowthAbs={grp['ratio_growth_abs'].median():.3f} | Ratio_GrowthRel={grp['ratio_growth_rel'].median():.3f} | "
              f"Ratio_Baseline={grp['ratio_baseline'].median():.3f}")

    date_stats = {}
    print("\nPaired-date Spearman(T_drive, DAPT/CTRL metric) with n=5000 permutations:")
    for m in ["ratio_std_late", "ratio_rel_late", "ratio_growth_abs", "ratio_growth_rel",
              "ratio_hilb_growth", "ratio_p2t_rel", "ratio_baseline", "ctrl_growth_abs", "ctrl_growth_rel"]:
        r_raw = stats.spearmanr(df_dates["T_drive"], df_dates[m], nan_policy="omit")
        rho, p_perm = perm_spearman(df_dates["T_drive"], df_dates[m], n_perm=5000, seed=101)
        date_stats[m] = {"N_dates": int(len(df_dates)), "rho": float(rho), "p_param": float(r_raw.pvalue), "p_perm": float(p_perm)}
        print(f"  {m:20s}: rho={rho:+.4f}, param p={r_raw.pvalue:.4g}, perm5000 p={p_perm:.4g}")

    # Slow (160-180m) vs Fast (120-130m) at STRICT PAIRED-DATE LEVEL
    slow_d = df_dates[df_dates["T_drive"] >= 160]
    fast_d = df_dates[df_dates["T_drive"] <= 130]
    print(f"\nStrict paired-date Slow (>=160m, N={len(slow_d)}) vs Fast (<=130m, N={len(fast_d)}):")
    for m in ["ratio_std_late", "ratio_rel_late", "ratio_growth_abs", "ratio_growth_rel", "ratio_hilb_growth"]:
        u = stats.mannwhitneyu(slow_d[m], fast_d[m], alternative="two-sided")
        _, p_perm = perm_diff_medians(slow_d[m], fast_d[m], n_perm=5000, seed=202)
        s_med = float(slow_d[m].median())
        f_med = float(fast_d[m].median())
        a_det = (s_med - f_med) / (s_med + f_med)
        date_stats[f"slow_vs_fast_{m}"] = {
            "slow_med": s_med, "fast_med": f_med, "ratio": s_med / max(f_med, 1e-9),
            "A_det": float(a_det), "p_mwu": float(u.pvalue), "p_perm": float(p_perm)
        }
        print(f"  {m:20s}: slow={s_med:.3f} vs fast={f_med:.3f} ({s_med/f_med:.2f}x, A_det={a_det:+.3f}), "
              f"MWU p={u.pvalue:.4g}, perm p={p_perm:.4g}")

    # Exact matched-detuning 120m vs 170m at explant level AND date level
    d120 = g2[(g2["T_drive"] == 120) & (g2["arm"] == "DAPT")]
    d170 = g2[(g2["T_drive"] == 170) & (g2["arm"] == "DAPT")]
    c120 = g2[(g2["T_drive"] == 120) & (g2["arm"] == "CTRL")]
    c170 = g2[(g2["T_drive"] == 170) & (g2["arm"] == "CTRL")]
    print(f"\nMatched detuning 170m (n={len(d170)}) vs 120m (n={len(d120)}) explant-level:")
    explant_170_120 = {}
    for m in ["std_late_raw", "rel_late", "growth_abs", "growth_rel", "hilb_growth", "baseline_ratio"]:
        # Normalize each explant by its own date's CTRL median
        norm_170 = []
        for _, r in d170.iterrows():
            cm = c170[c170["norm_date"] == r["norm_date"]][m].median()
            if np.isfinite(cm) and cm > 0:
                norm_170.append(r[m] / cm)
        norm_120 = []
        for _, r in d120.iterrows():
            cm = c120[c120["norm_date"] == r["norm_date"]][m].median()
            if np.isfinite(cm) and cm > 0:
                norm_120.append(r[m] / cm)
        u = stats.mannwhitneyu(norm_170, norm_120, alternative="two-sided")
        _, p_perm = perm_diff_medians(norm_170, norm_120, n_perm=5000, seed=303)
        m170, m120 = float(np.median(norm_170)), float(np.median(norm_120))
        adet = (m170 - m120) / (m170 + m120)
        explant_170_120[m] = {"m170": m170, "m120": m120, "ratio": m170 / m120, "A_det": adet, "p_mwu": float(u.pvalue), "p_perm": float(p_perm)}
        print(f"  {m:16s} (CTRL-norm): 170m={m170:.3f} vs 120m={m120:.3f} ({m170/m120:.2f}x, A_det={adet:+.3f}), "
              f"MWU p={u.pvalue:.4g}, perm p={p_perm:.4g}")

    summary["paired_date_stats"] = date_stats
    summary["explant_170_vs_120"] = explant_170_120

    # =========================================================================
    # ATTACK 1D: CUMULATIVE DAPT DOSE & DUTY-CYCLE CONFOUNDER AUDIT
    # =========================================================================
    print("\n" + "=" * 80)
    print("ATTACK 1D: CUMULATIVE DAPT DOSE-RESPONSE & DUTY-CYCLE CONFOUNDER + CAND-007 PLV")
    print("=" * 80)

    g_dapt = df_all[(df_all["reporter"] == "LUVELU") & (df_all["assay"] == "spreadout") &
                    (~df_all["is_center"]) & (df_all["drug_code"] == "D")].copy()

    dose_table = []
    for (td, conc), grp in g_dapt.groupby(["T_drive", "conc"]):
        d = grp[grp["arm"] == "DAPT"]
        c = grp[grp["arm"] == "CTRL"]
        rec = {
            "T_drive": int(td),
            "conc": float(conc),
            "mean_DAPT_uM": float(conc * 30.0 / td),
            "n_dapt": int(len(d)),
            "n_ctrl": int(len(c)),
            "dapt_growth_abs": float(d["growth_abs"].median()) if len(d) else np.nan,
            "ctrl_growth_abs": float(c["growth_abs"].median()) if len(c) else np.nan,
            "dapt_growth_rel": float(d["growth_rel"].median()) if len(d) else np.nan,
            "ctrl_growth_rel": float(c["growth_rel"].median()) if len(c) else np.nan,
            "dapt_rel_late": float(d["rel_late"].median()) if len(d) else np.nan,
            "ctrl_rel_late": float(c["rel_late"].median()) if len(c) else np.nan,
            "dapt_base_ratio": float(d["baseline_ratio"].median()) if len(d) else np.nan,
            "ctrl_base_ratio": float(c["baseline_ratio"].median()) if len(c) else np.nan,
            "dapt_PLV": float(d["PLV"].median()) if len(d) else np.nan,
            "ctrl_PLV": float(c["PLV"].median()) if len(c) else np.nan,
        }
        dose_table.append(rec)
        print(f"  T={td:3d}m {conc:4.1f}uM (avgDAPT={rec['mean_DAPT_uM']:.3f}uM, nD={rec['n_dapt']:2d}, nC={rec['n_ctrl']:2d}): "
              f"GrowthAbs D={rec['dapt_growth_abs']:.3f}/C={rec['ctrl_growth_abs']:.3f} | "
              f"GrowthRel D={rec['dapt_growth_rel']:.3f}/C={rec['ctrl_growth_rel']:.3f} | "
              f"RelLate D={rec['dapt_rel_late']:.4f}/C={rec['ctrl_rel_late']:.4f} | "
              f"BaseRatio D={rec['dapt_base_ratio']:.3f} | PLV D={rec['dapt_PLV']:.3f}")

    pd.DataFrame(dose_table).to_csv(os.path.join(OUT_DIR, "attack1_dose_duty_cycle.csv"), index=False)
    summary["dose_table"] = dose_table

    # Direct dose-slope test at 130m vs 170m (0.5D/1.0D/2.0D) for growth_abs, growth_rel, rel_late, PLV
    dose_slopes = {}
    for td in [130, 150, 170]:
        sub = g_dapt[(g_dapt["T_drive"] == td) & (g_dapt["arm"] == "DAPT")]
        if sub["conc"].nunique() >= 2:
            dose_slopes[td] = {}
            for m in ["growth_abs", "growth_rel", "rel_late", "PLV"]:
                r = stats.spearmanr(sub["conc"], sub[m], nan_policy="omit")
                dose_slopes[td][m] = {"n": int(len(sub)), "rho": float(r.statistic), "p": float(r.pvalue)}
            print(f"  Dose-response slope at T={td}m (concs={sorted(sub['conc'].unique())}, n={len(sub)}): "
                  f"GrowthAbs rho={dose_slopes[td]['growth_abs']['rho']:+.3f} (p={dose_slopes[td]['growth_abs']['p']:.3g}) | "
                  f"GrowthRel rho={dose_slopes[td]['growth_rel']['rho']:+.3f} (p={dose_slopes[td]['growth_rel']['p']:.3g}) | "
                  f"RelLate rho={dose_slopes[td]['rel_late']['rho']:+.3f} (p={dose_slopes[td]['rel_late']['p']:.3g}) | "
                  f"PLV rho={dose_slopes[td]['PLV']['rho']:+.3f} (p={dose_slopes[td]['PLV']['p']:.3g})")
    summary["dose_slopes"] = dose_slopes

    # Check unperturbed CTRL correlation between period and amplitude
    all_ctrl = g2[g2["arm"] == "CTRL"]
    ctrl_valid = all_ctrl.dropna(subset=["T_hilb", "rel_late", "growth_rel", "growth_abs"])
    r_ctrl_abs = stats.spearmanr(ctrl_valid["T_hilb"], ctrl_valid["growth_abs"])
    r_ctrl_rel = stats.spearmanr(ctrl_valid["T_hilb"], ctrl_valid["rel_late"])
    print(f"\nUnperturbed CTRL (n={len(ctrl_valid)}) period vs amplitude:")
    print(f"  Spearman(T_hilb, growth_abs) = {r_ctrl_abs.statistic:+.4f} (p={r_ctrl_abs.pvalue:.4g})")
    print(f"  Spearman(T_hilb, rel_late)   = {r_ctrl_rel.statistic:+.4f} (p={r_ctrl_rel.pvalue:.4g})")
    summary["ctrl_period_amp"] = {
        "n": int(len(ctrl_valid)),
        "growth_abs_rho": float(r_ctrl_abs.statistic), "growth_abs_p": float(r_ctrl_abs.pvalue),
        "rel_late_rho": float(r_ctrl_rel.statistic), "rel_late_p": float(r_ctrl_rel.pvalue),
    }

    with open(os.path.join(OUT_DIR, "attack1_sanchez_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Attack #1 audit results to {OUT_DIR}/attack1_sanchez_summary.json")


if __name__ == "__main__":
    main()
