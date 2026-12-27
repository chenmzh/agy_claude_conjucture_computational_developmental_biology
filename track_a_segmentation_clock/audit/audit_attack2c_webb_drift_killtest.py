#!/usr/bin/env python3
"""
Red-Team Attack #2C: NUCLEAR CROSS-CELL DRIFT & FIRST-DIFFERENCE ZERO-OVERLAP KILL-TEST on Webb 2016 (CAND-002)
Tests whether the apparent directed lag A_k -> T_{k+1} (and even A_{k-1} -> T_{k+1}!) at low prominence is:
  (H0) Non-stationary culture trajectory artifact (amplitude rises/peaks early-mid while period slows over time!),
       tested via:
         1. Exact cycle-index trajectories mean/median A(k), y_p(k), T(k) for k=0..6
         2. CROSS-CELL CYCLE-INDEX MATCHED NULL (n=2,000): pair Cell i's amplitude trajectory A_i[k]
            with a DIFFERENT random Cell j's period trajectory T_j[k] at the same cycle indices k!
            (Zero causal coupling between Cell i and Cell j! Preserves exact population-level drift!)
         3. Within-cell LINEARLY DETRENDED AND FIRST-DIFFERENCED correlations on BOTH shared-endpoint
            AND strictly ZERO-OVERLAP metrics (`strict_yp_lag1`, `strict_Arise_lag1`, `strict_Ashared_lag2`)!
         4. Exact Explorer Savitzky-Golay (`savgol 61,2` high-pass + `11,2` smooth) extractor reproduction + kill-test!
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import signal, stats

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

RAW_XLSX = "raw_data/webb2016_her1.xlsx"
OUT_DIR = "audit"
DT_MIN = 2.0


def load_cells():
    sheets = pd.read_excel(RAW_XLSX, sheet_name=None)
    cells = []
    for day, df in sheets.items():
        for idx in range(df.shape[1] // 3):
            y = pd.to_numeric(df.iloc[:, 3 * idx + 2], errors="coerce").to_numpy(float)
            good = np.isfinite(y)
            i0, i1 = int(np.argmax(good)), len(y) - int(np.argmax(good[::-1]))
            y = y[i0:i1]
            if not np.all(np.isfinite(y)):
                xp = np.flatnonzero(np.isfinite(y))
                y = np.interp(np.arange(len(y)), xp, y[xp])
            cells.append({"day": str(day), "id": f"{day}_{idx}", "y": y})
    return cells


def extract_explorer_style(y):
    """Exact SavGol(61,2) high-pass + SavGol(11,2) smooth extractor matching Explorer's matched_controls_audit.py."""
    if len(y) < 70:
        return None
    ys = signal.savgol_filter(y - signal.savgol_filter(y, 61, 2), 11, 2)
    iqr = float(np.percentile(ys, 75) - np.percentile(ys, 25))
    pks, _ = signal.find_peaks(ys, distance=18, prominence=max(0.25 * iqr, 1e-6))
    if len(pks) < 4:
        return None
    trs = np.array([pks[k] + int(np.argmin(ys[pks[k]:pks[k + 1] + 1])) for k in range(len(pks) - 1)], dtype=int)
    T = np.diff(pks) * DT_MIN
    yp = ys[pks]
    yv = ys[trs]
    A_sh = 0.5 * (yp[:-1] + yp[1:]) - yv
    valid = (T >= 35.0) & (T <= 160.0)
    return {"pks": pks, "trs": trs, "T": T, "yp": yp, "yv": yv, "A_sh": A_sh, "valid": valid, "ys": ys}


def extract_gauss(y, sig=2.5, md=15, pf=0.08):
    hw = int(max(3, round(3 * sig)))
    kx = np.arange(-hw, hw + 1)
    kern = np.exp(-0.5 * (kx / sig) ** 2)
    kern /= kern.sum()
    ys = np.convolve(np.pad(y, hw, mode="reflect"), kern, mode="valid")
    scale = np.percentile(ys, 95) - np.percentile(ys, 5)
    pks, _ = signal.find_peaks(ys, distance=md, prominence=max(1e-6, pf * scale))
    if len(pks) < 4:
        return None
    trs = np.array([pks[k] + int(np.argmin(ys[pks[k]:pks[k + 1] + 1])) for k in range(len(pks) - 1)], dtype=int)
    T = np.diff(pks) * DT_MIN
    yp = ys[pks]
    yv = ys[trs]
    A_sh = 0.5 * (yp[:-1] + yp[1:]) - yv
    valid = (T >= 30.0) & (T <= 150.0)
    return {"pks": pks, "trs": trs, "T": T, "yp": yp, "yv": yv, "A_sh": A_sh, "valid": valid, "ys": ys}


def lin_detrend(v):
    x = np.arange(len(v), dtype=float)
    xc = x - x.mean()
    slope = np.dot(xc, v - v.mean()) / max(np.dot(xc, xc), 1e-12)
    return (v - v.mean()) - slope * xc


def eval_extractor(cells, ext_fn, name):
    print("\n" + "=" * 95)
    print(f"EXTRACTOR: {name}")
    print("=" * 95)
    extracted = []
    cyc_rows = []
    for c in cells:
        d = ext_fn(c["y"])
        if d is None:
            continue
        # Keep only valid contiguous or filtered cycles
        T = d["T"][d["valid"]]
        A = d["A_sh"][d["valid"]]
        # Also keep raw unmasked arrays for strict index alignment!
        T_u = np.where(d["valid"], d["T"], np.nan)
        A_u = np.where(d["valid"], d["A_sh"], np.nan)
        yp = d["yp"]
        yv = d["yv"]
        if len(T) >= 3:
            extracted.append({"day": c["day"], "id": c["id"], "T": T, "A": A, "T_u": T_u, "A_u": A_u, "yp": yp, "yv": yv})
        for k in range(len(d["T"])):
            if d["valid"][k]:
                cyc_rows.append({"day": c["day"], "id": c["id"], "k": k, "T": d["T"][k], "A": d["A_sh"][k], "yp": d["yp"][k]})

    df_c = pd.DataFrame(cyc_rows)
    print(f"Total valid cycles = {len(df_c)}, cells with >=3 cycles = {len(extracted)}")

    # 1. Print population trajectory by cycle index k!
    print("\n1) Population trajectory vs cycle index k (checks non-stationary culture drift!):")
    traj = {}
    for k in range(7):
        g = df_c[df_c["k"] == k]
        if len(g) >= 15:
            traj[k] = {"n": int(len(g)), "med_T": float(g["T"].median()), "med_A": float(g["A"].median()), "med_yp": float(g["yp"].median())}
            print(f"   k={k} (n={len(g):3d}): med_T={g['T'].median():5.1f} min | med_A={g['A'].median():6.1f} | med_yp={g['yp'].median():6.1f}")

    # 2. Compute per-cell metrics: RAW, LINEARLY DETRENDED, AND FIRST-DIFFERENCED
    #    for: shared_AT, shared_TA, Arise_Tafter, Arise_Tbefore, yp_Tnext, yp_Tprev, strict_yp_lag1, strict_Arise_lag1, strict_Ashared_lag2
    def cell_spearman(x, y, mode="raw", min_n=4):
        m = np.isfinite(x) & np.isfinite(y)
        if np.sum(m) < min_n:
            return np.nan
        xv, yv_ = x[m], y[m]
        if mode == "detrend":
            xv = lin_detrend(xv)
            yv_ = lin_detrend(yv_)
        elif mode == "diff":
            xv = np.diff(xv)
            yv_ = np.diff(yv_)
            if len(xv) < min_n - 1:
                return np.nan
        if np.std(xv) < 1e-12 or np.std(yv_) < 1e-12:
            return np.nan
        return float(stats.spearmanr(xv, yv_).statistic)

    metric_defs = [
        ("shared_AT",          lambda e: (e["A_u"][:-1], e["T_u"][1:])),
        ("shared_TA",          lambda e: (e["T_u"][:-1], e["A_u"][1:])),
        ("yp_Tnext",           lambda e: (e["yp"][:-1], e["T_u"])),
        ("yp_Tprev",           lambda e: (e["yp"][1:], e["T_u"])),
        ("Arise_Tafter",       lambda e: (e["yp"][1:-1] - e["yv"][:-1], e["T_u"][1:]) if len(e["yp"]) >= 4 else (np.array([]), np.array([]))),
        ("Arise_Tbefore",      lambda e: (e["yp"][1:-1] - e["yv"][:-1], e["T_u"][:-1]) if len(e["yp"]) >= 4 else (np.array([]), np.array([]))),
        ("strict_yp_lag1",     lambda e: (e["yp"][:-2], e["T_u"][1:]) if len(e["T_u"]) >= 2 else (np.array([]), np.array([]))),
        ("strict_Arise_lag1",  lambda e: (e["yp"][1:-2] - e["yv"][:-2], e["T_u"][2:]) if len(e["yp"]) >= 5 else (np.array([]), np.array([]))),
        ("strict_Ashared_lag2",lambda e: (e["A_u"][:-2], e["T_u"][2:]) if len(e["T_u"]) >= 3 else (np.array([]), np.array([]))),
    ]

    print("\n2) Per-cell median Spearman: RAW vs LINEARLY DETRENDED vs FIRST-DIFFERENCED (min_n=4 pairs):")
    print(f"{'Metric':21s} | {'RAW med (n, p)':>22s} | {'DETREND med (n, p)':>22s} | {'DIFF med (n, p)':>22s}")
    print("-" * 95)
    res_modes = {}
    for mname, fn in metric_defs:
        res_modes[mname] = {}
        parts = []
        for mode in ["raw", "detrend", "diff"]:
            vals = []
            for e in extracted:
                x, yv_ = fn(e)
                if len(x) >= 4:
                    r = cell_spearman(x, yv_, mode=mode, min_n=4)
                    if np.isfinite(r):
                        vals.append(r)
            if len(vals) >= 6:
                med = float(np.median(vals))
                p = float(stats.wilcoxon(vals).pvalue)
            else:
                med, p = np.nan, np.nan
            res_modes[mname][mode] = {"n": len(vals), "med": med, "p": p}
            parts.append(f"{med:+6.3f} ({len(vals):3d}, {p:7.2g})")
        print(f"{mname:21s} | {parts[0]:>22s} | {parts[1]:>22s} | {parts[2]:>22s}")

    # 3. CROSS-CELL CYCLE-INDEX MATCHED NULL (n=2,000)!
    # Pair Cell i's A/yp sequence with a RANDOM DIFFERENT Cell j's T sequence truncated to min(len_i, len_j)!
    print("\n3) CROSS-CELL CYCLE-INDEX MATCHED NULL (n=2,000): Cell i amplitude vs DIFFERENT Cell j period!")
    rng = np.random.default_rng(999)
    n_perm = 2000
    # Only use cells with len(T_u) >= 5 for clean pairing
    eligible = [e for e in extracted if np.sum(np.isfinite(e["T_u"])) >= 5]
    ne = len(eligible)
    cc_results = {}
    for mname, fn_pair in [
        ("shared_AT", lambda ei, ej, L: (ei["A_u"][:L-1], ej["T_u"][1:L])),
        ("shared_TA", lambda ei, ej, L: (ej["T_u"][:L-1], ei["A_u"][1:L])),
        ("yp_Tnext",  lambda ei, ej, L: (ei["yp"][:L], ej["T_u"][:L])),
        ("strict_yp_lag1", lambda ei, ej, L: (ei["yp"][:L-1], ej["T_u"][1:L])),
        ("Arise_Tafter", lambda ei, ej, L: (ei["yp"][1:L] - ei["yv"][:L-1], ej["T_u"][1:L])),
        ("strict_Ashared_lag2", lambda ei, ej, L: (ei["A_u"][:L-2], ej["T_u"][2:L])),
    ]:
        # Observed (same cell i == j)
        obs_vals = []
        for e in eligible:
            L = len(e["T_u"])
            x, yv_ = fn_pair(e, e, L)
            r = cell_spearman(x, yv_, mode="raw", min_n=4)
            if np.isfinite(r):
                obs_vals.append(r)
        obs_med = float(np.median(obs_vals)) if obs_vals else np.nan

        # Cross-cell null (derangement / random permutation j != i)
        null_meds = np.empty(n_perm)
        for b in range(n_perm):
            perm_j = rng.permutation(ne)
            vals_b = []
            for i in range(ne):
                j = perm_j[i]
                if j == i:
                    j = (j + 1) % ne
                L = min(len(eligible[i]["T_u"]), len(eligible[j]["T_u"]))
                if L < 5:
                    continue
                x, yv_ = fn_pair(eligible[i], eligible[j], L)
                r = cell_spearman(x, yv_, mode="raw", min_n=4)
                if np.isfinite(r):
                    vals_b.append(r)
            null_meds[b] = float(np.median(vals_b)) if vals_b else np.nan

        valid_n = null_meds[np.isfinite(null_meds)]
        nmed = float(np.median(valid_n))
        p_gt = float((np.sum(valid_n >= obs_med) + 1) / (len(valid_n) + 1))
        p_two = min(1.0, 2.0 * min(p_gt, 1.0 - p_gt + 1.0 / (len(valid_n) + 1)))
        cc_results[mname] = {"n_elig": ne, "obs_med": obs_med, "cross_cell_null_med": nmed, "cross_cell_null_sd": float(np.std(valid_n)), "p_obs_vs_crosscell": p_two}
        print(f"   {mname:21s} (N_elig={ne:3d}): OBS med={obs_med:+.4f} vs CROSS-CELL NULL med={nmed:+.4f} +- {np.std(valid_n):.4f} (p={p_two:.4g})")

    # 4. Also test Explorer's SavGol extractor on pure ZERO-SHEAR AR(6) surrogates with NO period slowing vs WITH period slowing!
    return {"n_cycles": int(len(df_c)), "traj": traj, "modes": res_modes, "cross_cell_null": cc_results}


def main():
    cells = load_cells()
    out = {}
    out["explorer_savgol61"] = eval_extractor(cells, extract_explorer_style, "EXACT EXPLORER SavGol(61,2) high-pass + SavGol(11,2)")
    out["gauss_prom0.08_WebbMatch"] = eval_extractor(cells, lambda y: extract_gauss(y, 2.5, 15, 0.08), "Gaussian(2.5) prom=0.08 (Webb cycle-count match)")
    out["gauss_prom0.04_low"] = eval_extractor(cells, lambda y: extract_gauss(y, 2.0, 12, 0.04), "Gaussian(2.0) prom=0.04 (low prominence)")
    with open(os.path.join(OUT_DIR, "attack2c_webb_drift_killtest.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved Attack #2C drift kill-test -> audit/attack2c_webb_drift_killtest.json")


if __name__ == "__main__":
    main()
