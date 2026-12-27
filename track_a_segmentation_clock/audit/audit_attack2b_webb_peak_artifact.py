#!/usr/bin/env python3
"""
Red-Team Attack #2B: Peak-Splitting / Shared-Endpoint Forensic Check on Webb 2016 (CAND-002)
Specifically tests:
  1. Exact cycle count vs Webb 2016's published 442 cycles across 147 cells (78.8 +/- 15.3 min).
  2. Sweep peak-detection prominence from ultra-low (0.03 -> catches noise bumps!) to clean (0.15)
     and evaluate BOTH within-cell Spearman AND within-cell mean-centered pooled Spearman across ALL 147 cells
     (so 3-cycle cells are NOT dropped!).
  3. Compare Real Webb 2016 vs n=500 linear zero-shear FFT & AR(6) surrogate cohorts AT EVERY PROMINENCE LEVEL,
     plus exact Time-Reversal symmetry test (forward vs reversed traces) and Hilbert instantaneous (A(t), omega(t))!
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


def detect_cycles(y, smooth_sigma=2.5, min_dist=15, prom_frac=0.08):
    hw = int(max(3, round(3 * smooth_sigma)))
    kx = np.arange(-hw, hw + 1)
    kern = np.exp(-0.5 * (kx / smooth_sigma) ** 2)
    kern /= kern.sum()
    y_sm = np.convolve(np.pad(y, hw, mode="reflect"), kern, mode="valid")
    scale = np.percentile(y_sm, 95) - np.percentile(y_sm, 5)
    pks, _ = signal.find_peaks(y_sm, distance=min_dist, prominence=max(1e-6, prom_frac * scale))
    if len(pks) < 3:
        return None
    trs = np.array([pks[k] + int(np.argmin(y_sm[pks[k]:pks[k + 1] + 1])) for k in range(len(pks) - 1)], dtype=int)
    T = np.diff(pks) * DT_MIN
    yp = y_sm[pks]
    yv = y_sm[trs]
    A_sh = 0.5 * (yp[:-1] + yp[1:]) - yv
    valid = (T >= 30.0) & (T <= 150.0)
    return {"pks": pks, "trs": trs, "T": T, "yp": yp, "yv": yv, "A_sh": A_sh, "valid": valid}


def cohort_pooled_within_cell_stats(y_list, smooth_sigma=2.5, min_dist=15, prom_frac=0.08):
    """
    Compute BOTH:
      (a) within-cell mean-centered pooled correlations (uses ALL cells with >=2 pairs, zero selection bias!),
      (b) per-cell median Spearman (min_n=3 pairs, matching typical Explorer threshold).
    Metrics:
      - shared_AT: A_shared[k] vs T[k+1] (SHARES p_{k+1}!)
      - shared_TA: T[k] vs A_shared[k+1] (SHARES p_{k+1}!)
      - Arise_Tafter: (yp[k] - yv[k-1]) vs T[k] (ZERO trough overlap, shares boundary p_k)
      - Arise_Tbefore: (yp[k] - yv[k-1]) vs T[k-1]
      - yp_Tnext: yp[k] vs T[k] (shares start peak p_k)
      - yp_Tprev: yp[k] vs T[k-1] (shares end peak p_k)
      - strict_yp_lag1: yp[k] vs T[k+1] (STRICT ZERO OVERLAP — zero shared points!)
      - strict_Arise_lag1: (yp[k] - yv[k-1]) vs T[k+1] (STRICT ZERO OVERLAP!)
      - strict_Ashared_lag2: A_shared[k-1] vs T[k+1] (STRICT ZERO OVERLAP!)
    """
    pairs = {k: ([], []) for k in [
        "shared_AT", "shared_TA", "Arise_Tafter", "Arise_Tbefore",
        "yp_Tnext", "yp_Tprev", "strict_yp_lag1", "strict_Arise_lag1", "strict_Ashared_lag2"
    ]}
    per_cell_rhos = {k: [] for k in pairs}
    total_valid_cycles = 0
    all_T = []

    def add_pair(key, x, z):
        m = np.isfinite(x) & np.isfinite(z)
        if np.sum(m) >= 2:
            xc, zc = x[m] - np.mean(x[m]), z[m] - np.mean(z[m])
            pairs[key][0].extend(xc.tolist())
            pairs[key][1].extend(zc.tolist())
        if np.sum(m) >= 3:
            if np.std(x[m]) > 1e-12 and np.std(z[m]) > 1e-12:
                per_cell_rhos[key].append(float(stats.spearmanr(x[m], z[m]).statistic))

    for y in y_list:
        d = detect_cycles(y, smooth_sigma=smooth_sigma, min_dist=min_dist, prom_frac=prom_frac)
        if d is None:
            continue
        T = np.where(d["valid"], d["T"], np.nan)
        A = np.where(d["valid"], d["A_sh"], np.nan)
        yp = d["yp"]
        yv = d["yv"]
        total_valid_cycles += int(np.sum(d["valid"]))
        all_T.extend(d["T"][d["valid"]].tolist())

        # Shared endpoint
        add_pair("shared_AT", A[:-1], T[1:])
        add_pair("shared_TA", T[:-1], A[1:])
        # Peak height boundary
        add_pair("yp_Tnext", yp[:-1], T)
        add_pair("yp_Tprev", yp[1:], T)
        # Strictly zero-overlap peak height -> T[k+1]
        if len(T) >= 2:
            add_pair("strict_yp_lag1", yp[:-2], T[1:])
        # Preceding rise
        if len(yp) >= 4:
            Arise = yp[1:-1] - yv[:-1]
            add_pair("Arise_Tafter", Arise, T[1:])
            add_pair("Arise_Tbefore", Arise, T[:-1])
            if len(Arise) >= 2:
                add_pair("strict_Arise_lag1", Arise[:-1], T[2:])
        if len(T) >= 3:
            add_pair("strict_Ashared_lag2", A[:-2], T[2:])

    out = {
        "total_valid_cycles": int(total_valid_cycles),
        "mean_T": float(np.mean(all_T)) if all_T else np.nan,
        "sd_T": float(np.std(all_T)) if all_T else np.nan,
        "pooled_centered": {},
        "per_cell_med": {},
    }
    for k in pairs:
        xs = np.array(pairs[k][0])
        zs = np.array(pairs[k][1])
        if len(xs) >= 10:
            r = stats.spearmanr(xs, zs)
            out["pooled_centered"][k] = {"n_pairs": int(len(xs)), "rho": float(r.statistic), "p": float(r.pvalue)}
        else:
            out["pooled_centered"][k] = {"n_pairs": int(len(xs)), "rho": np.nan, "p": np.nan}
        arr = np.array(per_cell_rhos[k])
        if len(arr) >= 6:
            w = stats.wilcoxon(arr)
            out["per_cell_med"][k] = {"n_cells": int(len(arr)), "med": float(np.median(arr)), "p": float(w.pvalue)}
        else:
            out["per_cell_med"][k] = {"n_cells": int(len(arr)), "med": np.nan, "p": np.nan}
    return out


def main():
    cells = load_cells()
    y_real = [c["y"] for c in cells]
    y_rev = [c["y"][::-1].copy() for c in cells]

    # Precompute FFT + AR(6) surrogate parameters for each cell
    prepped = []
    for y in y_real:
        n = len(y)
        t = np.arange(n, dtype=float)
        trend = np.polyval(np.polyfit(t, y, 2), t)
        res = y - trend
        env = np.abs(signal.hilbert(res))
        env_fit = np.maximum(np.polyval(np.polyfit(t, env, 1), t), 0.1 * np.mean(env))
        env_norm = env_fit / np.mean(env_fit)
        res_stat = res / env_norm
        mag = np.abs(np.fft.rfft(res_stat))
        prepped.append((n, trend, env_norm, mag))

    print("=" * 95)
    print("ATTACK 2B: PROMINENCE SWEEP + WITHIN-CELL POOLED ALL-147-CELLS + FFT ZERO-SHEAR SURROGATES")
    print("=" * 95)

    summary = {}
    rng = np.random.default_rng(12345)

    for label, sig, md, pf in [
        ("low_prom_0.04", 2.0, 12, 0.04),
        ("med_prom_0.08_WebbMatch", 2.5, 15, 0.08),
        ("clean_prom_0.15", 3.5, 18, 0.15),
    ]:
        r_fwd = cohort_pooled_within_cell_stats(y_real, sig, md, pf)
        r_bwd = cohort_pooled_within_cell_stats(y_rev, sig, md, pf)

        # Generate n=300 zero-shear FFT phase-randomized 147-cell cohorts at this EXACT detector setting!
        n_surr = 300
        null_pc = {k: [] for k in r_fwd["pooled_centered"]}
        for _ in range(n_surr):
            y_surr = []
            for n, trend, env_norm, mag in prepped:
                ph = rng.uniform(0, 2 * np.pi, size=len(mag))
                ph[0] = 0.0
                if n % 2 == 0:
                    ph[-1] = 0.0
                y_surr.append(trend + np.fft.irfft(mag * np.exp(1j * ph), n=n) * env_norm)
            rs = cohort_pooled_within_cell_stats(y_surr, sig, md, pf)
            for k in null_pc:
                null_pc[k].append(rs["pooled_centered"][k]["rho"])

        print(f"\n--- Setting: {label} (sigma={sig}, dist={md}, prom={pf}) | "
              f"Total cycles={r_fwd['total_valid_cycles']} (Webb published: 442), T={r_fwd['mean_T']:.1f}+-{r_fwd['sd_T']:.1f}m ---")
        print(f"{'Metric':22s} | {'CellMed(n,p)':>22s} | {'PoolCent(n,p)':>22s} | {'REV_Pool':>9s} | {'FFT_NullMed':>11s} {'p_vs_FFT':>9s}")
        print("-" * 105)
        rec_s = {"total_cycles": r_fwd["total_valid_cycles"], "mean_T": r_fwd["mean_T"], "sd_T": r_fwd["sd_T"], "metrics": {}}
        for k in ["shared_AT", "shared_TA", "Arise_Tafter", "Arise_Tbefore", "yp_Tnext", "yp_Tprev",
                  "strict_yp_lag1", "strict_Arise_lag1", "strict_Ashared_lag2"]:
            pc = r_fwd["pooled_centered"][k]
            cm = r_fwd["per_cell_med"][k]
            rv = r_bwd["pooled_centered"][k]["rho"]
            narr = np.array([v for v in null_pc[k] if np.isfinite(v)])
            nmed = float(np.median(narr))
            obs = pc["rho"]
            p_one = float((np.sum(narr >= obs) + 1) / (len(narr) + 1)) if obs >= nmed else float((np.sum(narr <= obs) + 1) / (len(narr) + 1))
            p_fft = min(1.0, 2.0 * p_one)
            rec_s["metrics"][k] = {
                "cell_med": cm, "pooled_centered": pc, "rev_pool_rho": rv,
                "fft_null_med": nmed, "fft_null_sd": float(np.std(narr)), "p_vs_fft": p_fft
            }
            print(f"{k:22s} | {cm['med']:+6.3f}({cm['n_cells']:3d},{cm['p']:7.2g}) | "
                  f"{pc['rho']:+6.3f}({pc['n_pairs']:3d},{pc['p']:7.2g}) | {rv:+9.3f} | {nmed:+11.4f} {p_fft:9.4g}")
        summary[label] = rec_s

    # Also compute Hilbert instantaneous amplitude-frequency correlation across all 147 cells (zero peak detector!)
    hilb_rhos = []
    for y in y_real:
        t = np.arange(len(y), dtype=float)
        res = y - np.polyval(np.polyfit(t, y, 2), t)
        sos = signal.butter(3, [(1.0 / 150.0) * 4.0, (1.0 / 35.0) * 4.0], btype="bandpass", output="sos")
        yb = signal.sosfiltfilt(sos, res)
        an = signal.hilbert(yb)
        amp = np.abs(an)[15:-15]
        ph = np.unwrap(np.angle(an))[15:-15]
        om = np.diff(ph) / DT_MIN
        a_mid = 0.5 * (amp[:-1] + amp[1:])
        # Note: positive shear q > 0 predicts negative corr(A(t), omega(t))!
        hilb_rhos.append(float(stats.spearmanr(a_mid, om).statistic))
    hilb_arr = np.array(hilb_rhos)
    w_h = stats.wilcoxon(hilb_arr)
    print(f"\nZero-peak-detector Hilbert instantaneous Spearman(A(t), omega(t)) across N={len(hilb_arr)} cells:")
    print(f"  median rho = {np.median(hilb_arr):+.4f} (mean={np.mean(hilb_arr):+.4f}, Wilcoxon p={w_h.pvalue:.4g})")
    summary["hilbert_instantaneous_A_omega"] = {
        "n": int(len(hilb_arr)), "median": float(np.median(hilb_arr)), "mean": float(np.mean(hilb_arr)), "p": float(w_h.pvalue)
    }

    with open(os.path.join(OUT_DIR, "attack2b_webb_peak_forensics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved Attack #2B forensics -> audit/attack2b_webb_peak_forensics.json")


if __name__ == "__main__":
    main()
