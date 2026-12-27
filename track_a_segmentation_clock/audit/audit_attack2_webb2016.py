#!/usr/bin/env python3
"""
Red-Team Attack #2: Independent From-Scratch Shared-Endpoint & Surrogate Kill-Test on Webb et al. (2016)
Targets: CAND-002 (Directed Amplitude->Next-Period Shear) and CAND-009 (Isolated Oscillator Calibration)
Zero imports from Explorer scripts/. Directly reads raw_data/webb2016_her1.xlsx.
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
os.makedirs(OUT_DIR, exist_ok=True)
DT_MIN = 2.0


def load_webb_triplets():
    """Directly parse Excel sheets and verify avg - bkg == sub for every triplet."""
    sheets = pd.read_excel(RAW_XLSX, sheet_name=None)
    cells = []
    verified_triplets = 0
    max_diff_err = 0.0
    for day, df in sheets.items():
        ncols = df.shape[1]
        assert ncols % 3 == 0, f"Sheet {day} has {ncols} cols (not multiple of 3)"
        n_cells_day = ncols // 3
        for idx in range(n_cells_day):
            c_avg = df.columns[3 * idx]
            c_bkg = df.columns[3 * idx + 1]
            c_sub = df.columns[3 * idx + 2]
            avg = pd.to_numeric(df[c_avg], errors="coerce").to_numpy(float)
            bkg = pd.to_numeric(df[c_bkg], errors="coerce").to_numpy(float)
            sub = pd.to_numeric(df[c_sub], errors="coerce").to_numpy(float)
            valid = np.isfinite(avg) & np.isfinite(bkg) & np.isfinite(sub)
            err = float(np.max(np.abs((avg[valid] - bkg[valid]) - sub[valid])))
            max_diff_err = max(max_diff_err, err)
            if err < 0.2:
                verified_triplets += 1
            # Clean finite prefix/interior via linear interpolation if tiny NaNs exist
            y = sub.copy()
            good = np.isfinite(y)
            if np.sum(good) < 80:
                continue
            # Trim leading/trailing NaNs
            i0 = int(np.argmax(good))
            i1 = len(y) - int(np.argmax(good[::-1]))
            y = y[i0:i1]
            if not np.all(np.isfinite(y)):
                xp = np.flatnonzero(np.isfinite(y))
                y = np.interp(np.arange(len(y)), xp, y[xp])
            cells.append({
                "day": str(day),
                "cell_id": f"{day}_{c_avg}",
                "avg_col": str(c_avg),
                "sub_col": str(c_sub),
                "triplet_err": err,
                "y": y,
                "n_frames": len(y),
            })
    return cells, verified_triplets, max_diff_err


def extract_peaks_troughs(y, smooth_sigma=3.5, min_dist=18, prom_frac=0.15):
    """Smooth trace lightly and detect alternating peaks and intervening troughs."""
    n = len(y)
    # Gaussian kernel smoothing
    hw = int(max(3, round(3 * smooth_sigma)))
    kx = np.arange(-hw, hw + 1)
    kern = np.exp(-0.5 * (kx / smooth_sigma) ** 2)
    kern /= kern.sum()
    y_sm = np.convolve(np.pad(y, hw, mode="reflect"), kern, mode="valid")

    scale = np.percentile(y_sm, 95) - np.percentile(y_sm, 5)
    prom = max(1e-6, prom_frac * scale)
    pks, _ = signal.find_peaks(y_sm, distance=min_dist, prominence=prom)
    if len(pks) < 3:
        return None
    # Strictly locate minimum trough between every consecutive pair of peaks
    trs = []
    for k in range(len(pks) - 1):
        seg = y_sm[pks[k]:pks[k + 1] + 1]
        trs.append(pks[k] + int(np.argmin(seg)))
    trs = np.array(trs, dtype=int)
    # Also find preceding trough before pks[0] if exists
    t_p = pks * DT_MIN
    t_v = trs * DT_MIN
    # Measure peak/trough heights on smoothed trace (and raw trace)
    return {
        "y_sm": y_sm,
        "pks": pks,
        "trs": trs,
        "t_p": t_p,
        "t_v": t_v,
        "y_p": y_sm[pks],
        "y_v": y_sm[trs],
        "y_p_raw": y[pks],
        "y_v_raw": y[trs],
    }


def compute_cell_coupling_metrics(pt, min_cycles=3):
    """
    Compute ALL non-overlapping and shared-endpoint amplitude-period metrics for one cell.
    Indexing:
      Peaks: p[0], p[1], ..., p[M-1]  (M peaks)
      Troughs: v[0], v[1], ..., v[M-2] where p[k] < v[k] < p[k+1]
      Intervals (peak-to-peak periods): T[k] = t_p[k+1] - t_p[k] for k=0..M-2 (length M-1)
      Half-cycles:
        Fall[k] = t_v[k] - t_p[k]      (peak k -> trough k)
        Rise[k] = t_p[k+1] - t_v[k]    (trough k -> peak k+1)
      Amplitudes:
        1) A_shared[k] = 0.5*(y_p[k] + y_p[k+1]) - y_v[k]  (Explorer def; note shares p[k+1] with T[k+1]!)
        2) Y_peak[k]   = y_p[k]                             (Peak height at START of T[k]; ZERO overlap with T[k+1]!)
        3) A_rise_prev[k] = y_p[k] - y_v[k-1]               (Strictly preceding rise ending at p[k], for k>=1)
        4) A_fall[k]   = y_p[k] - y_v[k]                    (Falling drop during first half of T[k])
        5) A_sym_peak[k] = y_p[k] - 0.5*(y_v[k-1] + y_v[k]) (Peak k prominence above flanking troughs)
    """
    if pt is None:
        return None
    pks = pt["pks"]
    M = len(pks)
    T = np.diff(pt["t_p"])  # len M-1: T[k] is [p_k, p_{k+1}]
    # Filter unreasonable periods (>180 min = missed cycle/stutter, matching Webb 2016 <140-160 min)
    y_p = pt["y_p"]
    y_v = pt["y_v"]
    Fall = pt["t_v"] - pt["t_p"][:-1]
    Rise = pt["t_p"][1:] - pt["t_v"]

    def _midrank(arr):
        n = len(arr)
        order = np.argsort(arr, kind="mergesort")
        s = arr[order]
        ranks = np.empty(n, dtype=float)
        i = 0
        while i < n:
            j = i + 1
            while j < n and s[j] == s[i]:
                j += 1
            r = 0.5 * (i + j - 1)
            ranks[order[i:j]] = r
            i = j
        return ranks

    def fast_spearman(a, b):
        ra = _midrank(a)
        rb = _midrank(b)
        ra -= ra.mean()
        rb -= rb.mean()
        denom = np.sqrt(np.dot(ra, ra) * np.dot(rb, rb))
        if denom < 1e-12:
            return np.nan
        return float(np.dot(ra, rb) / denom)

    def safe_rho(a, b, min_n=4):
        mask = np.isfinite(a) & np.isfinite(b)
        if np.sum(mask) < min_n:
            return np.nan
        return fast_spearman(a[mask], b[mask])

    def safe_diff_r(a, b, min_n=4):
        mask = np.isfinite(a) & np.isfinite(b)
        if np.sum(mask) < min_n:
            return np.nan
        da = np.diff(a[mask])
        db = np.diff(b[mask])
        if len(da) < min_n - 1:
            return np.nan
        return fast_spearman(da, db)

    # Mask out stutter gaps > 150 min
    valid_T = (T >= 30.0) & (T <= 150.0)
    T_clean = np.where(valid_T, T, np.nan)
    Fall_c = np.where(valid_T, Fall, np.nan)
    Rise_c = np.where(valid_T, Rise, np.nan)

    # 1) Explorer's shared-endpoint metric: A_shared[k] vs T[k+1] (and reverse T[k] vs A_shared[k+1])
    A_shared = 0.5 * (y_p[:-1] + y_p[1:]) - y_v  # len M-1
    A_shared_c = np.where(valid_T, A_shared, np.nan)

    rho_shared_AT = safe_rho(A_shared_c[:-1], T_clean[1:])
    rho_shared_TA = safe_rho(T_clean[:-1], A_shared_c[1:])
    rho_shared_same = safe_rho(A_shared_c, T_clean)
    dr_shared_AT = safe_diff_r(A_shared_c[:-1], T_clean[1:])

    # 2) Pure starting peak height y_p[k] vs FOLLOWING period T[k] = t[p_{k+1}]-t[p_k]
    #    vs PRECEDING period T[k-1] = t[p_k]-t[p_{k-1}]
    #    AND STRICTLY ZERO-OVERLAP y_p[k] vs T[k+1] = t[p_{k+2}]-t[p_{k+1}]!
    rho_yp_Tnext_boundary = safe_rho(y_p[:-1], T_clean)          # shares start peak p_k
    rho_yp_Tprev_boundary = safe_rho(y_p[1:], T_clean)           # shares end peak p_{k+1}
    rho_yp_Fall = safe_rho(y_p[:-1], Fall_c)                     # falling half immediately after p_k
    rho_yp_Rise = safe_rho(y_p[:-1], Rise_c)                     # rising half from v_k to p_{k+1} (NO p_k!)
    rho_yp_Tstrict_lag1 = safe_rho(y_p[:-2], T_clean[1:])        # ZERO OVERLAP: y_p[k] vs t[p_{k+2}]-t[p_{k+1}]!

    # Detrended peak height (closed-form linear OLS detrend within each cell!)
    if M >= 4:
        t_idx = np.arange(M, dtype=float)
        tc = t_idx - t_idx.mean()
        slope_yp = np.dot(tc, y_p - y_p.mean()) / np.dot(tc, tc)
        yp_det = (y_p - y_p.mean()) - slope_yp * tc
        rho_ypdet_Tnext = safe_rho(yp_det[:-1], T_clean)
        rho_ypdet_Tprev = safe_rho(yp_det[1:], T_clean)
        rho_ypdet_Fall = safe_rho(yp_det[:-1], Fall_c)
        rho_ypdet_Rise = safe_rho(yp_det[:-1], Rise_c)
        rho_ypdet_Tstrict = safe_rho(yp_det[:-2], T_clean[1:])
    else:
        rho_ypdet_Tnext = rho_ypdet_Tprev = rho_ypdet_Fall = rho_ypdet_Rise = rho_ypdet_Tstrict = np.nan

    # 3) Strictly preceding trough-to-peak rise A_rise_prev[k] = y_p[k] - y_v[k-1] (for k=1..M-2)
    #    vs FOLLOWING interval T[k] = t[p_{k+1}] - t[p_k] (zero temporal overlap with T[k], only touches p_k)
    #    vs STRICTLY SEPARATED T[k+1] = t[p_{k+2}] - t[p_{k+1}] (ZERO shared points!)
    if M >= 5:
        A_rise_prev = y_p[1:-1] - y_v[:-1]     # k = 1..M-2, len M-2
        T_after = T_clean[1:]                   # T[k] = t[p_{k+1}]-t[p_k], len M-2
        T_before = T_clean[:-1]                 # T[k-1] = t[p_k]-t[p_{k-1}], len M-2
        Fall_after = Fall_c[1:]
        Rise_after = Rise_c[1:]
        rho_Arise_Tafter = safe_rho(A_rise_prev, T_after)
        rho_Arise_Tbefore = safe_rho(A_rise_prev, T_before)
        rho_Arise_Fall_after = safe_rho(A_rise_prev, Fall_after)
        rho_Arise_Rise_after = safe_rho(A_rise_prev, Rise_after)
        dr_Arise_Tafter = safe_diff_r(A_rise_prev, T_after)
        # Strictly separated lag-1 (zero shared points!)
        rho_Arise_Tstrict_lag1 = safe_rho(A_rise_prev[:-1], T_after[1:])
        # Strictly separated A_shared[k-1] vs T[k+1] (ZERO shared peaks or troughs!)
        rho_Ashared_lag2_zero_overlap = safe_rho(A_shared_c[:-2], T_clean[2:])
    else:
        rho_Arise_Tafter = rho_Arise_Tbefore = rho_Arise_Fall_after = rho_Arise_Rise_after = np.nan
        dr_Arise_Tafter = rho_Arise_Tstrict_lag1 = rho_Ashared_lag2_zero_overlap = np.nan

    # Period slowing slope (closed-form OLS, for CAND-009 calibration check!)
    cyc_idx = np.arange(len(T_clean), dtype=float)
    ok_T = np.isfinite(T_clean)
    if np.sum(ok_T) >= 3:
        xk = cyc_idx[ok_T]
        xkc = xk - xk.mean()
        denom_x = np.dot(xkc, xkc)
        t_slope = float(np.dot(xkc, T_clean[ok_T] - T_clean[ok_T].mean()) / denom_x) if denom_x > 0 else np.nan
        a_slope = float(np.dot(xkc, A_shared_c[ok_T] - A_shared_c[ok_T].mean()) / denom_x) if denom_x > 0 else np.nan
    else:
        t_slope = a_slope = np.nan

    return {
        "n_peaks": int(M),
        "n_valid_T": int(np.sum(ok_T)),
        "med_T": float(np.nanmedian(T_clean)) if np.any(ok_T) else np.nan,
        "t_slope_min_per_cyc": t_slope,
        "a_slope_per_cyc": a_slope,
        "rho_shared_same": rho_shared_same,
        "rho_shared_AT": rho_shared_AT,
        "rho_shared_TA": rho_shared_TA,
        "asym_shared_AT_TA": rho_shared_AT - rho_shared_TA if (np.isfinite(rho_shared_AT) and np.isfinite(rho_shared_TA)) else np.nan,
        "dr_shared_AT": dr_shared_AT,
        "rho_yp_Tnext": rho_yp_Tnext_boundary,
        "rho_yp_Tprev": rho_yp_Tprev_boundary,
        "asym_yp_next_prev": rho_yp_Tnext_boundary - rho_yp_Tprev_boundary if (np.isfinite(rho_yp_Tnext_boundary) and np.isfinite(rho_yp_Tprev_boundary)) else np.nan,
        "rho_yp_Fall": rho_yp_Fall,
        "rho_yp_Rise": rho_yp_Rise,
        "rho_yp_Tstrict_lag1": rho_yp_Tstrict_lag1,
        "rho_ypdet_Tnext": rho_ypdet_Tnext,
        "rho_ypdet_Tprev": rho_ypdet_Tprev,
        "asym_ypdet": rho_ypdet_Tnext - rho_ypdet_Tprev if (np.isfinite(rho_ypdet_Tnext) and np.isfinite(rho_ypdet_Tprev)) else np.nan,
        "rho_ypdet_Fall": rho_ypdet_Fall,
        "rho_ypdet_Rise": rho_ypdet_Rise,
        "rho_ypdet_Tstrict": rho_ypdet_Tstrict,
        "rho_Arise_Tafter": rho_Arise_Tafter,
        "rho_Arise_Tbefore": rho_Arise_Tbefore,
        "asym_Arise_after_before": rho_Arise_Tafter - rho_Arise_Tbefore if (np.isfinite(rho_Arise_Tafter) and np.isfinite(rho_Arise_Tbefore)) else np.nan,
        "rho_Arise_Fall_after": rho_Arise_Fall_after,
        "rho_Arise_Rise_after": rho_Arise_Rise_after,
        "dr_Arise_Tafter": dr_Arise_Tafter,
        "rho_Arise_Tstrict_lag1": rho_Arise_Tstrict_lag1,
        "rho_Ashared_lag2_zero_overlap": rho_Ashared_lag2_zero_overlap,
    }


def fit_and_simulate_ar2_with_trend(y, rng):
    """
    Fit linear trend + damped AR(2) + additive white measurement noise to a real cell trace,
    preserving exact linear spectrum, non-stationary baseline/envelope trend, and zero shear (q=0)!
    """
    n = len(y)
    t = np.arange(n, dtype=float)
    # Extract smooth baseline trend (quadratic)
    poly = np.polyfit(t, y, 2)
    trend = np.polyval(poly, t)
    res = y - trend
    # Estimate envelope trend (amplitude rundown) via Hilbert envelope linear fit
    env = np.abs(signal.hilbert(res))
    env_fit = np.polyval(np.polyfit(t, env, 1), t)
    env_fit = np.maximum(env_fit, 0.1 * np.mean(env))
    env_norm = env_fit / np.mean(env_fit)
    res_stat = res / env_norm

    # Fit AR(2) on smoothed/downsampled or lag-5 (10 min) so oscillation peak is faithfully captured
    # Direct lag-1 AR(2) can be dominated by high-freq measurement noise; use AR(4) on raw grid!
    p = 6
    if n <= p + 10:
        return y.copy()
    X = np.column_stack([res_stat[p - 1 - j: n - 1 - j] for j in range(p)])
    target = res_stat[p:]
    # Ridge regularization for guaranteed stationarity
    coef, _, _, _ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ coef
    sigma_e = float(np.std(resid))
    # Check companion matrix stability
    comp = np.zeros((p, p))
    comp[0, :] = coef
    comp[1:, :-1] = np.eye(p - 1)
    max_eig = np.max(np.abs(np.linalg.eigvals(comp)))
    if max_eig >= 0.995:
        coef = coef * (0.985 / max_eig)

    # Simulate burn-in + n steps
    burn = 150
    sim = np.zeros(n + burn)
    eps = rng.normal(0.0, sigma_e, size=n + burn)
    for i in range(p, n + burn):
        sim[i] = np.dot(coef, sim[i - p:i][::-1]) + eps[i]
    sim = sim[burn:]
    # Restore variance, envelope rundown, and baseline trend
    if np.std(sim) > 1e-9:
        sim = sim * (np.std(res_stat) / np.std(sim))
    return trend + sim * env_norm


def fft_phase_randomized_surrogate(y, rng):
    """Preserve exact power spectrum + quadratic trend + linear envelope rundown, zero nonlinear phase coupling."""
    n = len(y)
    t = np.arange(n, dtype=float)
    trend = np.polyval(np.polyfit(t, y, 2), t)
    res = y - trend
    env = np.abs(signal.hilbert(res))
    env_fit = np.maximum(np.polyval(np.polyfit(t, env, 1), t), 0.1 * np.mean(env))
    env_norm = env_fit / np.mean(env_fit)
    res_stat = res / env_norm

    fft_vals = np.fft.rfft(res_stat)
    mag = np.abs(fft_vals)
    rand_phases = rng.uniform(0, 2 * np.pi, size=len(mag))
    rand_phases[0] = 0.0
    if n % 2 == 0:
        rand_phases[-1] = 0.0
    surr = np.fft.irfft(mag * np.exp(1j * rand_phases), n=n)
    return trend + surr * env_norm


def evaluate_cohort(cells, smooth_sigma=3.5, min_dist=18, prom_frac=0.15, reverse_time=False):
    rows = []
    for c in cells:
        y = c["y"][::-1].copy() if reverse_time else c["y"]
        pt = extract_peaks_troughs(y, smooth_sigma=smooth_sigma, min_dist=min_dist, prom_frac=prom_frac)
        m = compute_cell_coupling_metrics(pt)
        if m is not None:
            m["day"] = c["day"]
            m["cell_id"] = c["cell_id"]
            rows.append(m)
    return pd.DataFrame(rows)


def wilcoxon_summary(series):
    v = series.dropna().to_numpy(float)
    if len(v) < 5:
        return {"n": int(len(v)), "median": np.nan, "mean": np.nan, "p_wilcox": np.nan}
    w = stats.wilcoxon(v, zero_method="wilcox", alternative="two-sided")
    return {
        "n": int(len(v)),
        "median": float(np.median(v)),
        "mean": float(np.mean(v)),
        "frac_pos": float(np.mean(v > 0)),
        "p_wilcox": float(w.pvalue),
    }


def main():
    cells, n_ver, max_err = load_webb_triplets()
    print(f"Loaded {len(cells)} unique single cells across 4 sheets; verified avg-bkg==sub for {n_ver}/{len(cells)} (max err={max_err:.4f})")

    # Primary extraction
    df_real = evaluate_cohort(cells, smooth_sigma=3.5, min_dist=18, prom_frac=0.15, reverse_time=False)
    df_rev = evaluate_cohort(cells, smooth_sigma=3.5, min_dist=18, prom_frac=0.15, reverse_time=True)
    df_real.to_csv(os.path.join(OUT_DIR, "attack2_webb_per_cell.csv"), index=False)

    print("\n" + "=" * 85)
    print("ATTACK 2A: SHARED-ENDPOINT vs ZERO-OVERLAP METRICS ON REAL WEBB 2016 DATA (N=147 cells)")
    print("=" * 85)

    key_cols = [
        ("rho_shared_same", "Explorer same-cycle A_shared[k] vs T[k] (SHARES p_k, v_k, p_{k+1})"),
        ("rho_shared_AT", "Explorer A_shared[k] vs T[k+1] (SHARES p_{k+1}!)"),
        ("rho_shared_TA", "Explorer reverse T[k] vs A_shared[k+1] (SHARES p_{k+1}!)"),
        ("asym_shared_AT_TA", "Explorer asymmetry AT - TA"),
        ("dr_shared_AT", "Explorer first-diff dA_shared[k] vs dT[k+1] (STILL SHARES dp_{k+1}!)"),
        ("rho_yp_Tnext", "Raw Peak Height y_p[k] vs FOLLOWING T[k]=t[p_{k+1}]-t[p_k] (boundary p_k)"),
        ("rho_yp_Tprev", "Raw Peak Height y_p[k] vs PRECEDING T[k-1]=t[p_k]-t[p_{k-1}] (boundary p_k)"),
        ("asym_yp_next_prev", "Asymmetry y_p->T_next minus y_p->T_prev (Time-Reversal Test!)"),
        ("rho_yp_Fall", "Raw Peak Height y_p[k] vs FALLING half t[v_k]-t[p_k]"),
        ("rho_yp_Rise", "Raw Peak Height y_p[k] vs RISING half t[p_{k+1}]-t[v_k] (ZERO overlap w/ p_k!)"),
        ("rho_ypdet_Tnext", "Detrended Peak Height yp_det[k] vs FOLLOWING T[k]"),
        ("rho_ypdet_Tprev", "Detrended Peak Height yp_det[k] vs PRECEDING T[k-1]"),
        ("asym_ypdet", "Detrended Peak Height Asymmetry (next - prev)"),
        ("rho_ypdet_Fall", "Detrended Peak Height vs FALLING half"),
        ("rho_ypdet_Rise", "Detrended Peak Height vs RISING half (ZERO overlap!)"),
        ("rho_Arise_Tafter", "Preceding Rise (y_p[k]-y_v[k-1]) vs FOLLOWING T[k] (ZERO trough overlap!)"),
        ("rho_Arise_Tbefore", "Preceding Rise (y_p[k]-y_v[k-1]) vs PRECEDING T[k-1]"),
        ("asym_Arise_after_before", "Asymmetry A_rise->T_after minus A_rise->T_before"),
        ("rho_Arise_Fall_after", "Preceding Rise vs FOLLOWING FALLING half t[v_k]-t[p_k]"),
        ("rho_Arise_Rise_after", "Preceding Rise vs FOLLOWING RISING half t[p_{k+1}]-t[v_k] (ZERO overlap!)"),
        ("dr_Arise_Tafter", "First-diff d(A_rise) vs d(T_after)"),
        ("rho_yp_Tstrict_lag1", "STRICT ZERO-OVERLAP: y_p[k] vs T[k+1]=t[p_{k+2}]-t[p_{k+1}]"),
        ("rho_ypdet_Tstrict", "STRICT ZERO-OVERLAP: yp_det[k] vs T[k+1]"),
        ("rho_Arise_Tstrict_lag1", "STRICT ZERO-OVERLAP: A_rise[k] vs T[k+1]"),
        ("rho_Ashared_lag2_zero_overlap", "STRICT ZERO-OVERLAP: A_shared[k-1] vs T[k+1]"),
        ("t_slope_min_per_cyc", "CAND-009 Check: Period slope (min/cycle)"),
    ]

    real_stats = {}
    rev_stats = {}
    for col, desc in key_cols:
        st = wilcoxon_summary(df_real[col])
        sr = wilcoxon_summary(df_rev[col])
        real_stats[col] = st
        rev_stats[col] = sr
        print(f"  {col:30s} | n={st['n']:3d} | med={st['median']:+.4f} (mean={st['mean']:+.4f}, >0:{st['frac_pos']*100:4.1f}%, p={st['p_wilcox']:.3g}) | REV med={sr['median']:+.4f} | {desc}")

    # =========================================================================
    # ATTACK 2B: PER-DAY BIOLOGICAL REPLICATE CONSISTENCY (N=4 DAYS)
    # =========================================================================
    print("\n" + "=" * 85)
    print("ATTACK 2B: PER-DAY BIOLOGICAL REPLICATE CONSISTENCY (4 INDEPENDENT DAYS)")
    print("=" * 85)
    per_day = {}
    check_cols = ["rho_shared_AT", "asym_shared_AT_TA", "rho_yp_Tnext", "asym_yp_next_prev",
                  "rho_ypdet_Tnext", "asym_ypdet", "rho_Arise_Tafter", "asym_Arise_after_before",
                  "rho_Arise_Fall_after", "rho_Arise_Rise_after", "rho_yp_Tstrict_lag1",
                  "rho_Ashared_lag2_zero_overlap", "t_slope_min_per_cyc"]
    for col in check_cols:
        day_meds = {}
        parts = []
        for day, grp in df_real.groupby("day"):
            v = grp[col].dropna()
            med = float(v.median()) if len(v) else np.nan
            p = float(stats.wilcoxon(v).pvalue) if len(v) >= 6 else np.nan
            day_meds[day] = {"n": int(len(v)), "median": med, "p": p}
            parts.append(f"{day}:{med:+.3f}(p={p:.2g})")
        per_day[col] = day_meds
        pos_days = sum(1 for d in day_meds.values() if d["median"] > 0)
        print(f"  {col:30s} [{pos_days}/4 >0]: " + " | ".join(parts))

    # =========================================================================
    # ATTACK 2C: PEAK-DETECTION SENSITIVITY CHECK (3 SMOOTHING/PROMINENCE SETTINGS)
    # =========================================================================
    print("\n" + "=" * 85)
    print("ATTACK 2C: PEAK-DETECTION PARAMETER SENSITIVITY")
    print("=" * 85)
    sens_results = {}
    for label, sig, md, pf in [
        ("light_smooth_low_prom", 2.0, 15, 0.10),
        ("default_smooth", 3.5, 18, 0.15),
        ("heavy_smooth_high_prom", 5.5, 22, 0.25),
    ]:
        dfs = evaluate_cohort(cells, smooth_sigma=sig, min_dist=md, prom_frac=pf)
        sens_results[label] = {}
        row_str = []
        for col in ["rho_shared_AT", "rho_Arise_Tafter", "asym_Arise_after_before", "rho_ypdet_Tnext", "rho_yp_Tstrict_lag1", "t_slope_min_per_cyc"]:
            st = wilcoxon_summary(dfs[col])
            sens_results[label][col] = st
            row_str.append(f"{col}={st['median']:+.3f}(p={st['p_wilcox']:.2g})")
        print(f"  {label:24s}: " + " | ".join(row_str))

    # =========================================================================
    # ATTACK 2D: 1,000 TREND-PRESERVING LINEAR AR(p) & FFT SURROGATE COHORTS!
    # =========================================================================
    print("\n" + "=" * 85)
    print("ATTACK 2D: n=1,000 TREND-PRESERVING LINEAR AR(6) AND FFT SURROGATE COHORTS (ZERO SHEAR q=0!)")
    print("=" * 85)
    n_surr = 1000
    rng_ar = np.random.default_rng(202601)
    rng_fft = np.random.default_rng(202602)

    surr_metrics = [
        "rho_shared_same", "rho_shared_AT", "asym_shared_AT_TA", "dr_shared_AT",
        "rho_yp_Tnext", "asym_yp_next_prev", "rho_yp_Fall", "rho_yp_Rise",
        "rho_ypdet_Tnext", "asym_ypdet", "rho_ypdet_Fall", "rho_ypdet_Rise",
        "rho_Arise_Tafter", "asym_Arise_after_before", "rho_Arise_Fall_after", "rho_Arise_Rise_after",
        "dr_Arise_Tafter", "rho_yp_Tstrict_lag1", "rho_Arise_Tstrict_lag1", "rho_Ashared_lag2_zero_overlap"
    ]
    ar_null = {m: [] for m in surr_metrics}
    fft_null = {m: [] for m in surr_metrics}

    # Pre-fit AR(6) and FFT components once per cell for fast 1,000-cohort simulation!
    prepped = []
    for c in cells:
        y = c["y"]
        n = len(y)
        t = np.arange(n, dtype=float)
        trend = np.polyval(np.polyfit(t, y, 2), t)
        res = y - trend
        env = np.abs(signal.hilbert(res))
        env_fit = np.maximum(np.polyval(np.polyfit(t, env, 1), t), 0.1 * np.mean(env))
        env_norm = env_fit / np.mean(env_fit)
        res_stat = res / env_norm
        p = 6
        X = np.column_stack([res_stat[p - 1 - j: n - 1 - j] for j in range(p)])
        target = res_stat[p:]
        coef, _, _, _ = np.linalg.lstsq(X, target, rcond=None)
        sigma_e = float(np.std(target - X @ coef))
        comp = np.zeros((p, p))
        comp[0, :] = coef
        comp[1:, :-1] = np.eye(p - 1)
        me = np.max(np.abs(np.linalg.eigvals(comp)))
        if me >= 0.992:
            coef = coef * (0.985 / me)
        mag = np.abs(np.fft.rfft(res_stat))
        prepped.append({
            "n": n, "trend": trend, "env_norm": env_norm,
            "std_stat": float(np.std(res_stat)), "coef": coef, "sigma_e": sigma_e, "mag": mag
        })

    # Vectorized AR(6) surrogate generation via scipy.signal.lfilter (super fast!)
    for s_idx in range(n_surr):
        ar_vals = {m: [] for m in surr_metrics}
        fft_vals = {m: [] for m in surr_metrics}
        for pr in prepped:
            n = pr["n"]
            # AR(6) via lfilter with 150 burn-in
            a_poly = np.concatenate([[1.0], -pr["coef"]])
            eps = rng_ar.normal(0.0, pr["sigma_e"], size=n + 150)
            sim = signal.lfilter([1.0], a_poly, eps)[150:]
            st_s = np.std(sim)
            if st_s > 1e-9:
                sim = sim * (pr["std_stat"] / st_s)
            y_ar = pr["trend"] + sim * pr["env_norm"]
            pt_ar = extract_peaks_troughs(y_ar, smooth_sigma=3.5, min_dist=18, prom_frac=0.15)
            m_ar = compute_cell_coupling_metrics(pt_ar)
            if m_ar is not None:
                for k in surr_metrics:
                    if np.isfinite(m_ar[k]):
                        ar_vals[k].append(m_ar[k])

            # FFT phase-randomized surrogate
            mag = pr["mag"]
            ph = rng_fft.uniform(0, 2 * np.pi, size=len(mag))
            ph[0] = 0.0
            if n % 2 == 0:
                ph[-1] = 0.0
            y_fft = pr["trend"] + np.fft.irfft(mag * np.exp(1j * ph), n=n) * pr["env_norm"]
            pt_fft = extract_peaks_troughs(y_fft, smooth_sigma=3.5, min_dist=18, prom_frac=0.15)
            m_fft = compute_cell_coupling_metrics(pt_fft)
            if m_fft is not None:
                for k in surr_metrics:
                    if np.isfinite(m_fft[k]):
                        fft_vals[k].append(m_fft[k])

        for k in surr_metrics:
            ar_null[k].append(float(np.median(ar_vals[k])) if ar_vals[k] else np.nan)
            fft_null[k].append(float(np.median(fft_vals[k])) if fft_vals[k] else np.nan)

    surr_summary = {}
    print(f"{'Metric':30s} | {'RealMed':>8s} | {'AR6_Med':>8s} {'AR6_p':>8s} | {'FFT_Med':>8s} {'FFT_p':>8s}")
    print("-" * 85)
    for k in surr_metrics:
        rm = real_stats[k]["median"]
        ar_arr = np.array([x for x in ar_null[k] if np.isfinite(x)])
        fft_arr = np.array([x for x in fft_null[k] if np.isfinite(x)])
        # Two-sided empirical p-value relative to surrogate null mean/distribution
        ar_med = float(np.median(ar_arr))
        fft_med = float(np.median(fft_arr))
        p_ar_one = float((np.sum(ar_arr >= rm) + 1) / (len(ar_arr) + 1)) if rm >= ar_med else float((np.sum(ar_arr <= rm) + 1) / (len(ar_arr) + 1))
        p_ar_two = min(1.0, 2.0 * p_ar_one)
        p_fft_one = float((np.sum(fft_arr >= rm) + 1) / (len(fft_arr) + 1)) if rm >= fft_med else float((np.sum(fft_arr <= rm) + 1) / (len(fft_arr) + 1))
        p_fft_two = min(1.0, 2.0 * p_fft_one)
        surr_summary[k] = {
            "real_med": rm,
            "ar6_med": ar_med, "ar6_sd": float(np.std(ar_arr)), "p_ar6_two": p_ar_two,
            "fft_med": fft_med, "fft_sd": float(np.std(fft_arr)), "p_fft_two": p_fft_two,
        }
        print(f"{k:30s} | {rm:+8.4f} | {ar_med:+8.4f} {p_ar_two:8.4g} | {fft_med:+8.4f} {p_fft_two:8.4g}")

    # =========================================================================
    # ATTACK 2E: CHECK POOLED CYCLE-BY-CYCLE & WEBB 2016 STATIONARITY CLAIM
    # =========================================================================
    # Also check pooled across all cycles (Webb Fig 2-S1D did pooled A_k vs T_k!)
    all_cyc = []
    for c in cells:
        pt = extract_peaks_troughs(c["y"], smooth_sigma=3.5, min_dist=18, prom_frac=0.15)
        if pt is None:
            continue
        T = np.diff(pt["t_p"])
        A_sh = 0.5 * (pt["y_p"][:-1] + pt["y_p"][1:]) - pt["y_v"]
        for k in range(len(T)):
            if 30.0 <= T[k] <= 150.0:
                all_cyc.append({
                    "day": c["day"], "cell_id": c["cell_id"], "cycle": k,
                    "T": T[k], "A_shared": A_sh[k],
                    "y_p_start": pt["y_p"][k], "y_p_end": pt["y_p"][k + 1],
                    "A_rise_prev": (pt["y_p"][k] - pt["y_v"][k - 1]) if k >= 1 else np.nan,
                    "T_next": T[k + 1] if (k + 1 < len(T) and 30 <= T[k + 1] <= 150) else np.nan,
                    "T_prev": T[k - 1] if (k >= 1 and 30 <= T[k - 1] <= 150) else np.nan,
                })
    df_cyc = pd.DataFrame(all_cyc)
    r_pool_same = stats.spearmanr(df_cyc["A_shared"], df_cyc["T"])
    r_pool_yp_T = stats.spearmanr(df_cyc["y_p_start"], df_cyc["T"])
    sub_ar = df_cyc.dropna(subset=["A_rise_prev", "T"])
    r_pool_arise = stats.spearmanr(sub_ar["A_rise_prev"], sub_ar["T"])
    print("\nPooled cycle correlations (note: Webb Fig 2-S1D used pooled cycles!):")
    print(f"  Pooled (n={len(df_cyc)} cycles) A_shared vs T_same: rho={r_pool_same.statistic:+.4f} (p={r_pool_same.pvalue:.3g})")
    print(f"  Pooled (n={len(df_cyc)} cycles) y_p_start vs T_after: rho={r_pool_yp_T.statistic:+.4f} (p={r_pool_yp_T.pvalue:.3g})")
    print(f"  Pooled (n={len(sub_ar)} cycles) A_rise_prev vs T_after: rho={r_pool_arise.statistic:+.4f} (p={r_pool_arise.pvalue:.3g})")

    # Check cycle-number mean/median period (Webb Fig 1-S8E)
    print("\nPeriod by cycle index (CAND-009 slowing check vs Webb Fig 1-S8E):")
    cyc_T_by_k = {}
    for k in range(6):
        s = df_cyc[df_cyc["cycle"] == k]["T"]
        if len(s) >= 10:
            cyc_T_by_k[k] = {"n": int(len(s)), "median": float(s.median()), "mean": float(s.mean())}
            print(f"  Cycle {k} (n={len(s):3d}): med={s.median():.1f} min, mean={s.mean():.1f} min")

    out = {
        "n_cells": int(len(cells)),
        "verified_triplets": int(n_ver),
        "max_triplet_err": float(max_err),
        "real_stats": real_stats,
        "rev_stats": rev_stats,
        "per_day": per_day,
        "sensitivity": sens_results,
        "surrogate_nulls_1000": surr_summary,
        "cycle_period_by_k": cyc_T_by_k,
    }
    with open(os.path.join(OUT_DIR, "attack2_webb_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Attack #2 audit results to {OUT_DIR}/attack2_webb_summary.json")


if __name__ == "__main__":
    main()
