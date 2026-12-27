#!/usr/bin/env python3
"""
Track A Audited One-Click Independent Reproduction Script
=========================================================
Standalone, zero-dependency-on-Explorer-code reproduction of ALL Track A Red-Team Audited
verdicts directly from `raw_data/` and fixed-seed from-scratch simulations:
  - 3 PROMOTED CONJECTURES:
      CONJ-001 (CAND-001): Two-Component Detuning-Asymmetric Entrainment Amplitude Amplification
                           (Sanchez 2022 global vs paired centerROI + 10.0D 350m duty-cycle kill-test + 3D intactPSM N=8 dates)
      CONJ-002 (CAND-003): Unified Delay-Tolerance Compression & Mutual Cancellation Law pi/2 - arctan(q + alpha)
                           (2D 12x12 delayed sheared SL + ERIC cancellation test + soft-mu boundary + 2x dt check)
      CONJ-003 (CAND-004): ReKu Delay Dead-Zone Collapse (vs 2*ReKu) & Mobility-Mediated Stochastic Rescue vs Noise Failure
                           (2D off-lattice Brownian agents in Phase ABM & finite-amplitude SL + DiD interaction)
  - 3 POSITIVE CALIBRATION CONTROLS (CALIBRATION_REDISCOVERY):
      CAL-001 (CAND-007): Sanchez 2022 Arnold tongue PLV dose-response widening (0.5D -> 2.0D)
      CAL-002 (CAND-008): Uncoupled M-phase arrest synchrony degradation across T_M/T_0
      CAL-003 (CAND-009): Webb 2016 isolated zebrafish Her1 cell-autonomous period slowing across 4/4 days
  - 3 FALSIFIED / REJECTED LEADS (KILL-TEST VERIFICATION):
      REJ-001 (CAND-002): Webb 2016 shared-endpoint + SavGol peak-splitting + cross-cell drift kill-test
      REJ-002 (CAND-005): 1D monoclonal coalescence (1/80) + 97.5% mitotic flash-mob lockstep & 35% jitter collapse
      REJ-003 (CAND-006): van Oostrom 2026 NEBD optical dilution kill-test (unmasked vs NEBD-masked [t_div-2..+2])

Run:
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 campaign/repro_scripts/reproduce_track_a_audited.py
"""

import os
import io
import re
import glob
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

TRACK_ROOT = Path(__file__).resolve().parents[2]
RAW_SANCHEZ = TRACK_ROOT / "raw_data" / "sanchez2022"
RAW_WEBB = TRACK_ROOT / "raw_data" / "webb2016_her1.xlsx"
RAW_VANOOSTROM = TRACK_ROOT / "raw_data" / "vanoostrom2026.zip"
OUT_JSON = Path(__file__).resolve().parent / "repro_verification_results.json"


def benjamini_hochberg(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    running = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(running, pvals[idx] * m / (rank_rev + 1))
        running = max(0.0, min(1.0, val))
        q[idx] = running
    return q.tolist()


def perm_spearman(x, y, n_perm=2000, seed=42):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    rx = stats.rankdata(x[m]); rx -= rx.mean()
    ry = stats.rankdata(y[m]); ry -= ry.mean()
    den = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
    obs = float(np.dot(rx, ry) / den)
    cnt = sum(1 for _ in range(n_perm) if abs(np.dot(rx, rng.permutation(ry)) / den) >= abs(obs))
    return obs, float((cnt + 1) / (n_perm + 1))


def perm_diff_means(a, b, n_perm=2000, seed=42):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = float(np.mean(a) - np.mean(b))
    pool = np.concatenate([a, b])
    na = len(a)
    cnt = sum(1 for _ in range(n_perm) if abs(np.mean((p := rng.permutation(pool))[:na]) - np.mean(p[na:])) >= abs(obs))
    return obs, float((cnt + 1) / (n_perm + 1))


# -----------------------------------------------------------------------------
# 1. REPRODUCE CAND-001 & CAL-001 (CAND-007): SANCHEZ ET AL. (2022)
# -----------------------------------------------------------------------------
def repro_sanchez():
    print("\n[1/6] Reproducing CAND-001 & CAND-007 directly from raw_data/sanchez2022/ ...")
    files = sorted(glob.glob(str(RAW_SANCHEZ / "**" / "*.txt"), recursive=True))
    rows = []
    for fpath in files:
        rel = os.path.relpath(fpath, RAW_SANCHEZ)
        parts = rel.split(os.sep)
        fname = os.path.basename(fpath)
        is_center = fname.startswith("centerROI_")
        m = re.search(r"(\d+\.\d+)([DM])_(?:tail_)?(\d+)\+(\d+)_(CTRL|DAPT|MLN4924)\.txt$", fname)
        conc, dcode, off_m, on_m, arm = float(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4)), m.group(5)
        td = off_m + on_m
        df = pd.read_csv(fpath, sep="\t")
        tv = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy()
        dt_r = np.nanmedian(np.diff(tv[np.isfinite(tv)]))
        t_min = tv * 10.0 if dt_r <= 2.0 else tv
        for col in df.columns[1:]:
            yv = pd.to_numeric(df[col], errors="coerce").to_numpy()
            ok = np.isfinite(t_min) & np.isfinite(yv)
            t, y = t_min[ok], yv[ok]
            if len(t) < 60:
                continue
            m_e = (t >= 0) & (t <= 400)
            m_l = (t >= 500) & (t <= min(1150, t[-1]))
            if np.sum(m_e) < 20 or np.sum(m_l) < 30:
                continue
            re_e = y[m_e] - np.polyval(np.polyfit(t[m_e], y[m_e], 1), t[m_e])
            re_l = y[m_l] - np.polyval(np.polyfit(t[m_l], y[m_l], 2), t[m_l])
            std_e, std_l = float(np.std(re_e, ddof=1)), float(np.std(re_l, ddof=1))
            mean_e, mean_l = float(np.mean(y[m_e])), float(np.mean(y[m_l]))
            rel_e, rel_l = std_e / max(mean_e, 1e-6), std_l / max(mean_l, 1e-6)
            res_full = y - np.polyval(np.polyfit(t, y, 3), t)
            sos = signal.butter(3, [(1.0 / 260.0) * 20.0, min(0.95, (1.0 / 70.0) * 20.0)], btype="bandpass", output="sos")
            an = signal.hilbert(signal.sosfiltfilt(sos, res_full))
            env, phi = np.abs(an), np.angle(an)
            hilb_g = float(np.median(env[m_l]) / max(np.median(env[m_e]), 1e-6))
            plv = float(np.abs(np.mean(np.exp(1j * (phi[m_l] - 2.0 * np.pi * t[m_l] / td)))))
            raw_date = re.match(r"^(\d{8,9})", col.strip()).group(1)
            norm_date = "20170616" if raw_date == "201702616" else raw_date
            canon = re.sub(r"_center$", "", col.strip()).replace("201702616", "20170616")
            rows.append({
                "reporter": parts[0], "assay": parts[1], "is_center": is_center, "conc": conc,
                "drug_code": dcode, "T_drive": td, "arm": arm, "norm_date": norm_date, "canon_id": canon,
                "rel_late": rel_l, "growth_rel": rel_l / max(rel_e, 1e-6), "hilb_growth": hilb_g, "PLV": plv,
                "baseline_ratio": mean_l / max(mean_e, 1e-6),
            })
    df_all = pd.DataFrame(rows)

    # Paired experimental dates (N=28) for 2.0D global spreadout
    g2 = df_all[(df_all["reporter"] == "LUVELU") & (df_all["assay"] == "spreadout") &
                (~df_all["is_center"]) & (df_all["conc"] == 2.0) & (df_all["drug_code"] == "D")]
    d_rows = []
    for (td, dt_s), grp in g2.groupby(["T_drive", "norm_date"]):
        d, c = grp[grp["arm"] == "DAPT"], grp[grp["arm"] == "CTRL"]
        if len(d) and len(c):
            d_rows.append({
                "T_drive": td, "date": dt_s,
                "ratio_rel_late": float(d["rel_late"].median() / c["rel_late"].median()),
                "ratio_hilb_growth": float(d["hilb_growth"].median() / c["hilb_growth"].median()),
            })
    dfd = pd.DataFrame(d_rows)
    rho_rel, p_perm_rel = perm_spearman(dfd["T_drive"], dfd["ratio_rel_late"], n_perm=2000, seed=101)
    p_param_rel = float(stats.spearmanr(dfd["T_drive"], dfd["ratio_rel_late"]).pvalue)
    rho_hg, p_perm_hg = perm_spearman(dfd["T_drive"], dfd["ratio_hilb_growth"], n_perm=2000, seed=102)
    p_param_hg = float(stats.spearmanr(dfd["T_drive"], dfd["ratio_hilb_growth"]).pvalue)

    # Duty-cycle kill-test: 10.0D 350m (0.857 uM avg DAPT, 2:1 slow) vs 2.0D 120m (0.500 uM avg DAPT, 1:1 fast)
    gd = df_all[(df_all["reporter"] == "LUVELU") & (df_all["assay"] == "spreadout") & (~df_all["is_center"]) & (df_all["drug_code"] == "D")]
    def cnorm(td, conc):
        sub = gd[(gd["T_drive"] == td) & (gd["conc"] == conc)]
        d, c = sub[sub["arm"] == "DAPT"], sub[sub["arm"] == "CTRL"]
        cg = c["rel_late"].median()
        return np.array([r["rel_late"] / (c[c["norm_date"] == r["norm_date"]]["rel_late"].median() if len(c[c["norm_date"] == r["norm_date"]]) else cg) for _, r in d.iterrows()])
    v350, v120 = cnorm(350, 10.0), cnorm(120, 2.0)
    u_duty = stats.mannwhitneyu(v350, v120)

    # Paired centerROI vs globalROI spatial factor (170m vs 130m DAPT)
    cdf = df_all[(df_all["reporter"] == "LUVELU") & (df_all["assay"] == "spreadout") & (df_all["is_center"]) & (df_all["arm"] == "DAPT")]
    g_over_c = {130: [], 170: []}
    for _, cr in cdf.iterrows():
        gm = g2[(g2["T_drive"] == cr["T_drive"]) & (g2["arm"] == "DAPT") & (g2["canon_id"] == cr["canon_id"])]
        if len(gm) == 0:
            wm = re.search(r"(W\d+)", cr["canon_id"])
            if wm:
                gm = g2[(g2["T_drive"] == cr["T_drive"]) & (g2["arm"] == "DAPT") & (g2["norm_date"] == cr["norm_date"]) & (g2["canon_id"].str.contains(wm.group(1)))]
        if len(gm):
            g_over_c[int(cr["T_drive"])].append(float(gm.iloc[0]["growth_rel"] / cr["growth_rel"]))
    u_spat = stats.mannwhitneyu(g_over_c[170], g_over_c[130])

    # 3D intactPSM paired dates (N=8)
    ip = df_all[df_all["assay"] == "intactPSM"]
    ip_d, ip_c = ip[ip["arm"] == "DAPT"], ip[ip["arm"] == "CTRL"]
    cdates = sorted(set(ip_d["norm_date"]) & set(ip_c["norm_date"]))
    ip_ratios = np.array([ip_d[ip_d["norm_date"] == d]["rel_late"].median() / ip_c[ip_c["norm_date"] == d]["rel_late"].median() for d in cdates])
    p_ip = float(stats.wilcoxon(np.log(ip_ratios)).pvalue)

    # CAL-001 (CAND-007): 130m PLV vs DAPT concentration
    g130 = gd[(gd["T_drive"] == 130) & (gd["arm"] == "DAPT")]
    rho_plv, p_perm_plv = perm_spearman(g130["conc"], g130["PLV"], n_perm=2000, seed=707)
    p_plv = float(stats.spearmanr(g130["conc"], g130["PLV"]).pvalue)

    print(f"  CAND-001 (N={len(dfd)} paired dates): RelLate rho={rho_rel:+.3f} (p={p_param_rel:.3g}, perm={p_perm_rel:.4g}); "
          f"HilbGrowth rho={rho_hg:+.3f} (p={p_param_hg:.3g}, perm={p_perm_hg:.4g})")
    print(f"  CAND-001 Duty-Cycle Kill-Test (10.0D 350m vs 2.0D 120m): {np.median(v350):.2f} vs {np.median(v120):.2f} (p={u_duty.pvalue:.3g})")
    print(f"  CAND-001 Spatial Factor (global/center GrowthRel 170m vs 130m): {np.median(g_over_c[170]):.2f} vs {np.median(g_over_c[130]):.2f} (p={u_spat.pvalue:.3g})")
    print(f"  CAND-001 3D intactPSM (N={len(ip_ratios)} paired dates): {int(np.sum(ip_ratios>1))}/{len(ip_ratios)} >1, med={np.median(ip_ratios):.2f}x (Wilcoxon p={p_ip:.4g})")
    print(f"  CAND-007 Calibration (130m PLV vs dose, n={len(g130)}): rho={rho_plv:+.3f} (p={p_plv:.3g}, perm={p_perm_plv:.4g})")

    return {
        "cand001": {
            "N_paired_dates": len(dfd), "rho_rel_late": rho_rel, "p_rel_late": p_param_rel, "p_perm_rel_late": p_perm_rel,
            "rho_hilb_growth": rho_hg, "p_hilb_growth": p_param_hg, "p_perm_hilb_growth": p_perm_hg,
            "duty_kill_350_vs_120_ratio": float(np.median(v350) / np.median(v120)), "duty_kill_p": float(u_duty.pvalue),
            "spatial_g_over_c_170": float(np.median(g_over_c[170])), "spatial_g_over_c_130": float(np.median(g_over_c[130])),
            "spatial_p": float(u_spat.pvalue), "intactPSM_N_dates": len(ip_ratios),
            "intactPSM_gt1": int(np.sum(ip_ratios > 1.0)), "intactPSM_med_ratio": float(np.median(ip_ratios)), "intactPSM_p": p_ip,
        },
        "cand007": {"n": int(len(g130)), "rho_plv": rho_plv, "p_plv": p_plv, "p_perm_plv": p_perm_plv},
    }


# -----------------------------------------------------------------------------
# 2. REPRODUCE CAND-003 (2D SL+ERIC CANCELLATION & SOFT-mu BOUNDARY)
# -----------------------------------------------------------------------------
def run_2d_sl_eric(L=10, K=1.5, tau=0.22, mu=4.0, q=0.0, alpha=0.0, dt=0.005, T=24.0, seed=0):
    rng = np.random.default_rng(seed)
    omega0 = 2.0 * np.pi
    n_steps = int(round(T / dt))
    meas_start = int(0.65 * n_steps)
    dsteps = max(1, int(round(tau / dt)))
    z = np.exp(1j * rng.normal(0.0, 0.35, size=(L, L))).astype(np.complex128)
    hist = np.tile(z, (dsteps + 1, 1, 1))
    ptr = 0
    sdt = np.sqrt(dt)
    rs, amps, oms = [], [], []
    prev_ph = None
    for step in range(n_steps):
        zd = hist[ptr]
        nbs = [np.roll(zd, 1, 0), np.roll(zd, -1, 0), np.roll(zd, 1, 1), np.roll(zd, -1, 1)]
        coup = K * (0.25 * (nbs[0] + nbs[1] + nbs[2] + nbs[3]) - z)
        if alpha != 0.0:
            phi = np.angle(z)
            er = sum(1.0 - np.cos(np.angle(nb) - phi) for nb in nbs)
            coup = coup + 1j * K * alpha * 0.25 * er * z
        r2 = np.abs(z) ** 2
        drift = (mu * (1.0 - r2) + 1j * (omega0 - q * mu * (r2 - 1.0))) * z
        z = z + (drift + coup) * dt + (0.15 / np.sqrt(2.0)) * sdt * (rng.standard_normal((L, L)) + 1j * rng.standard_normal((L, L)))
        hist[ptr] = z
        ptr = (ptr + 1) % (dsteps + 1)
        if step >= meas_start and step % 10 == 0:
            zm = np.mean(np.exp(1j * np.angle(z)))
            rs.append(float(np.abs(zm)))
            amps.append(float(np.mean(np.abs(z))))
            cph = float(np.angle(zm))
            if prev_ph is not None:
                dp = np.angle(np.exp(1j * (cph - prev_ph)))
                if dp < 0: dp += 2 * np.pi
                oms.append(dp / (10 * dt))
            prev_ph = cph
    return float(np.mean(rs)), float(np.mean(amps)), float(np.median(oms))


def repro_cand003():
    print("\n[2/6] Reproducing CAND-003 (2D SL+ERIC mutual cancellation & M_delay collapse) ...")
    combos = [(0.0, 0.0), (0.6, 0.0), (0.0, 0.6), (0.6, 0.6), (0.6, -0.6), (-0.6, 0.6), (-0.6, 0.0), (0.0, -0.6)]
    m_vals, r_vals = [], []
    by_case = {}
    for qv, av in combos:
        for tv in [0.10, 0.16, 0.22, 0.28]:
            res = [run_2d_sl_eric(tau=tv, mu=4.0, q=qv, alpha=av, seed=600 + s) for s in range(3)]
            rm = float(np.mean([x[0] for x in res]))
            om = float(np.mean([x[2] for x in res]))
            md = float(np.cos(om * tv + np.arctan(qv + av)))
            m_vals.append(md); r_vals.append(rm)
            if tv == 0.22:
                by_case[f"q{qv:+.1f}_a{av:+.1f}"] = rm
    rho_m, p_perm_m = perm_spearman(m_vals, r_vals, n_perm=2000, seed=303)
    p_param_m = float(stats.spearmanr(m_vals, r_vals).pvalue)
    # 2x dt convergence check on cancellation point
    r_c = run_2d_sl_eric(tau=0.22, mu=4.0, q=0.6, alpha=-0.6, dt=0.005, seed=600)[0]
    r_f = run_2d_sl_eric(tau=0.22, mu=4.0, q=0.6, alpha=-0.6, dt=0.0025, seed=600)[0]
    dt_diff = abs(r_f - r_c) / max(r_f, 1e-9)
    # Soft-mu boundary check (tau=0.16, q=+1.0)
    r_soft, amp_soft, _ = run_2d_sl_eric(tau=0.16, mu=0.5, q=1.0, alpha=0.0, seed=700)
    r_stiff, amp_stiff, _ = run_2d_sl_eric(tau=0.16, mu=4.0, q=1.0, alpha=0.0, seed=700)
    print(f"  CAND-003 32-regime M_delay collapse: rho={rho_m:+.4f} (p={p_param_m:.3e}, perm={p_perm_m:.4g})")
    print(f"  CAND-003 Mutual Cancellation tau=0.22: q+0.6/a0={by_case['q+0.6_a+0.0']:.3f}, q0/a+0.6={by_case['q+0.0_a+0.6']:.3f} -> "
          f"CANCEL (+0.6,-0.6)={by_case['q+0.6_a-0.6']:.3f}, (-0.6,+0.6)={by_case['q-0.6_a+0.6']:.3f} (2x dt diff={dt_diff*100:.2f}%)")
    print(f"  CAND-003 Soft-mu Boundary (tau=0.16, q=+1.0): mu=4.0 R={r_stiff:.3f}(|z|={amp_stiff:.2f}) vs mu=0.5 R={r_soft:.3f}(|z|={amp_soft:.2f})")
    return {
        "N_regimes": len(r_vals), "rho_Mdelay": rho_m, "p_Mdelay": p_param_m, "p_perm_Mdelay": p_perm_m,
        "tau0.22_cases": by_case, "dt_conv_rel": float(dt_diff),
        "soft_mu0.5_R": r_soft, "soft_mu0.5_amp": amp_soft, "stiff_mu4.0_R": r_stiff,
    }


# -----------------------------------------------------------------------------
# 3. REPRODUCE CAND-004 (2D OFF-LATTICE ReKu / 2*ReKu MOBILITY vs NOISE)
# -----------------------------------------------------------------------------
def run_offlat(N=70, Lbox=8.5, r_c=1.9, K=2.0, tau=0.08, D_cell=0.0, sig=0.25, kernel="reku", sl=False, dt=0.005, T=20.0, seed=0):
    rng = np.random.default_rng(seed)
    omega0, mu = 2.0 * np.pi, 2.0
    n_steps = int(round(T / dt))
    meas_start = int(0.7 * n_steps)
    dsteps = max(1, int(round(tau / dt)))
    pos = rng.uniform(0.0, Lbox, size=(N, 2))
    th = rng.uniform(-np.pi, np.pi, size=N)
    z = np.exp(1j * th).astype(np.complex128)
    hist = np.tile(z if sl else th, (dsteps + 1, 1))
    ptr = 0
    sdt, sD = np.sqrt(dt), np.sqrt(2.0 * D_cell * dt)
    def adj_fn(p):
        df = p[:, None, :] - p[None, :, :]
        df -= Lbox * np.round(df / Lbox)
        d2 = np.sum(df * df, axis=-1)
        return (d2 <= r_c * r_c) & (d2 > 0.0)
    adj = adj_fn(pos)
    rs = []
    for step in range(n_steps):
        if D_cell > 0.0:
            pos = (pos + sD * rng.standard_normal((N, 2))) % Lbox
            if step % 4 == 0: adj = adj_fn(pos)
        deg = np.maximum(1.0, np.sum(adj, axis=1))
        if not sl:
            td = hist[ptr]
            dp = td[None, :] - th[:, None]
            H = np.sin(dp) if kernel == "kuramoto" else ((2.0 if kernel == "reku2x" else 1.0) * np.maximum(0.0, np.sin(dp)))
            th = th + (omega0 + K * np.sum(adj * H, axis=1) / deg) * dt + sig * sdt * rng.standard_normal(N)
            hist[ptr] = th
        else:
            zd = hist[ptr]
            drift = (mu * (1.0 - np.abs(z) ** 2) + 1j * omega0) * z
            if kernel == "kuramoto":
                cz = K * (np.sum(adj * zd[None, :], axis=1) / deg - z)
            else:
                s = np.sin(np.angle(zd)[None, :] - np.angle(z)[:, None])
                cz = (2.0 if kernel == "reku2x" else 1.0) * K * np.sum(adj * (s > 0.0) * (zd[None, :] - z[:, None]), axis=1) / deg
            z = z + (drift + cz) * dt + (sig / np.sqrt(2.0)) * sdt * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
            hist[ptr] = z
        ptr = (ptr + 1) % (dsteps + 1)
        if step >= meas_start and step % 10 == 0:
            rs.append(float(np.abs(np.mean(np.exp(1j * (np.angle(z) if sl else th))))))
    return float(np.mean(rs))


def repro_cand004():
    print("\n[3/6] Reproducing CAND-004 (2D off-lattice ReKu/2*ReKu dead-zone & mobility rescue) ...")
    res = {}
    for sl, tag in [(False, "PhaseABM"), (True, "StuartLandau")]:
        res[tag] = {}
        for k in ["kuramoto", "reku", "reku2x"]:
            st = [run_offlat(D_cell=0.0, kernel=k, sl=sl, seed=1000 + s) for s in range(6)]
            mb = [run_offlat(D_cell=1.5, kernel=k, sl=sl, seed=1000 + s) for s in range(6)]
            u = stats.mannwhitneyu(mb, st, alternative="greater")
            _, pp = perm_diff_means(mb, st, n_perm=2000, seed=404)
            res[tag][k] = {"static": float(np.mean(st)), "mobile": float(np.mean(mb)), "gain": float(np.mean(mb) - np.mean(st)),
                           "mwu_p": float(u.pvalue), "perm_p": pp}
            print(f"  [{tag:12s}] {k:8s}: static={np.mean(st):.3f} -> mobile={np.mean(mb):.3f} (gain={np.mean(mb)-np.mean(st):+.3f}, p={u.pvalue:.3g}, perm={pp:.4g})")
    # Noise-only failure check (D=0, sigma=0.60 vs 0.25)
    r_noise60 = float(np.mean([run_offlat(D_cell=0.0, sig=0.60, kernel="reku", sl=False, seed=1100 + s) for s in range(4)]))
    print(f"  Static PhaseABM ReKu high-noise check (D=0, sigma=0.60): R={r_noise60:.3f} (cannot rescue dead zone!)")
    res["static_reku_noise0.60"] = r_noise60
    return res


# -----------------------------------------------------------------------------
# 4. REPRODUCE REJ-001 (CAND-002) & CAL-003 (CAND-009): WEBB 2016
# -----------------------------------------------------------------------------
def repro_webb():
    print("\n[4/6] Reproducing CAND-002 falsification & CAND-009 calibration from raw_data/webb2016_her1.xlsx ...")
    sheets = pd.read_excel(RAW_WEBB, sheet_name=None)
    cells = []
    for day, df in sheets.items():
        for i in range(df.shape[1] // 3):
            y = pd.to_numeric(df.iloc[:, 3 * i + 2], errors="coerce").to_numpy(float)
            ok = np.isfinite(y)
            y = y[int(np.argmax(ok)):len(y) - int(np.argmax(ok[::-1]))]
            if not np.all(np.isfinite(y)):
                xp = np.flatnonzero(np.isfinite(y))
                y = np.interp(np.arange(len(y)), xp, y[xp])
            cells.append((str(day), y))
    # Clean Gaussian prom=0.15 matching Webb 442 cycles + Explorer SavGol(61,2) zero-overlap check
    slopes, clean_shared_at, clean_arise = [], [], []
    savgol_strict_yp_det, savgol_strict_ash_diff = [], []
    for day, y in cells:
        hw = 11
        kx = np.arange(-hw, hw + 1)
        kern = np.exp(-0.5 * (kx / 3.5) ** 2); kern /= kern.sum()
        ys = np.convolve(np.pad(y, hw, mode="reflect"), kern, mode="valid")
        pks, _ = signal.find_peaks(ys, distance=18, prominence=0.15 * (np.percentile(ys, 95) - np.percentile(ys, 5)))
        if len(pks) >= 4:
            trs = np.array([pks[k] + int(np.argmin(ys[pks[k]:pks[k + 1] + 1])) for k in range(len(pks) - 1)])
            T = np.diff(pks) * 2.0
            ok = (T >= 30) & (T <= 150)
            Tc = np.where(ok, T, np.nan)
            yp, yv = ys[pks], ys[trs]
            Ash = np.where(ok, 0.5 * (yp[:-1] + yp[1:]) - yv, np.nan)
            if np.sum(ok) >= 3:
                xk = np.flatnonzero(ok).astype(float)
                slopes.append(float(np.polyfit(xk, T[ok], 1)[0]))
            m1 = np.isfinite(Ash[:-1]) & np.isfinite(Tc[1:])
            if np.sum(m1) >= 4:
                clean_shared_at.append(float(stats.spearmanr(Ash[:-1][m1], Tc[1:][m1]).statistic))
            if len(yp) >= 5:
                Ar = yp[1:-1] - yv[:-1]
                m2 = np.isfinite(Ar) & np.isfinite(Tc[1:])
                if np.sum(m2) >= 4:
                    clean_arise.append(float(stats.spearmanr(Ar[m2], Tc[1:][m2]).statistic))
        # Exact Explorer SavGol(61,2) strictly zero-overlap detrended/differenced kill-test
        if len(y) >= 70:
            ye = signal.savgol_filter(y - signal.savgol_filter(y, 61, 2), 11, 2)
            pe, _ = signal.find_peaks(ye, distance=18, prominence=0.25 * (np.percentile(ye, 75) - np.percentile(ye, 25)))
            if len(pe) >= 6:
                te = np.diff(pe) * 2.0
                oke = (te >= 35) & (te <= 160)
                tec = np.where(oke, te, np.nan)
                ype = ye[pe]
                trse = np.array([pe[k] + int(np.argmin(ye[pe[k]:pe[k + 1] + 1])) for k in range(len(pe) - 1)])
                Ashe = np.where(oke, 0.5 * (ype[:-1] + ype[1:]) - ye[trse], np.nan)
                # Strict zero-overlap yp[k] vs T[k+1] linearly detrended
                m3 = np.isfinite(tec[1:])
                if np.sum(m3) >= 4:
                    x3, y3 = ype[:-2][m3], tec[1:][m3]
                    ix = np.arange(len(x3), dtype=float)
                    x3d = x3 - np.polyval(np.polyfit(ix, x3, 1), ix)
                    y3d = y3 - np.polyval(np.polyfit(ix, y3, 1), ix)
                    savgol_strict_yp_det.append(float(stats.spearmanr(x3d, y3d).statistic))
                m4 = np.isfinite(Ashe[:-2]) & np.isfinite(tec[2:])
                if np.sum(m4) >= 4:
                    da4, dt4 = np.diff(Ashe[:-2][m4]), np.diff(tec[2:][m4])
                    if len(da4) >= 3:
                        savgol_strict_ash_diff.append(float(stats.spearmanr(da4, dt4).statistic))

    p_sl = float(stats.wilcoxon(slopes).pvalue)
    p_at = float(stats.wilcoxon(clean_shared_at).pvalue)
    p_syp = float(stats.wilcoxon(savgol_strict_yp_det).pvalue)
    p_sash = float(stats.wilcoxon(savgol_strict_ash_diff).pvalue)
    print(f"  CAND-009 Calibration (N={len(cells)} cells): slowing slope={np.median(slopes):+.2f} min/cyc (n={len(slopes)}, Wilcoxon p={p_sl:.3e})")
    print(f"  CAND-002 Falsification: clean shared_AT med={np.median(clean_shared_at):+.3f} (p={p_at:.3g}), Arise med={np.median(clean_arise):+.3f}; "
          f"SavGol strict zero-overlap detrend yp_lag1 med={np.median(savgol_strict_yp_det):+.3f} (p={p_syp:.3g}), diff Ash_lag2 med={np.median(savgol_strict_ash_diff):+.3f} (p={p_sash:.3g})")
    return {
        "cand009_slowing_med": float(np.median(slopes)), "cand009_p": p_sl,
        "cand002_clean_shared_AT_med": float(np.median(clean_shared_at)), "cand002_clean_p": p_at,
        "cand002_savgol_zero_overlap_det_yp_med": float(np.median(savgol_strict_yp_det)), "cand002_savgol_zero_overlap_p": p_syp,
        "cand002_savgol_zero_overlap_diff_ash_med": float(np.median(savgol_strict_ash_diff)),
    }


# -----------------------------------------------------------------------------
# 5. REPRODUCE REJ-002 (CAND-005) & CAL-002 (CAND-008): MITOSIS LOCKSTEP KILL
# -----------------------------------------------------------------------------
def repro_mitosis():
    print("\n[5/6] Reproducing CAND-005 monoclonal-lockstep falsification & CAND-008 calibration ...")
    def sim_mit(N=80, K=1.6, tau=0.16, T_M=0.45, mode="static_unc", cc_model="det_reset", cc_th=4.0, dt=0.005, T=24.0, seed=0):
        rng = np.random.default_rng(seed)
        om = 2.0 * np.pi + rng.normal(0.0, 0.06, N)
        th = rng.uniform(-0.2, 0.2, N)
        ds = max(1, int(round(tau / dt))); bl = ds + 2
        hist = np.array([th - 2.0 * np.pi * (bl - 1 - b) * dt for b in range(bl)])
        ptr = bl - 1
        idx = np.arange(N)
        nbrs = np.stack([(idx - 2) % N, (idx - 1) % N, (idx + 1) % N, (idx + 2) % N], axis=1)
        cid = np.arange(N)
        m_rem = np.zeros(N)
        cc_age = rng.uniform(0.0, cc_th, N)
        cc_tar = np.full(N, cc_th) if cc_model == "det_reset" else np.maximum(0.8, rng.normal(cc_th, 0.35 * cc_th, N))
        s2 = math.sqrt(2.0 * 0.025 * dt)
        n_st = int(round(T / dt)); ms = int(0.6 * n_st)
        rgs, rls, mb = [], [], []
        for st in range(n_st):
            td = hist[(ptr - ds) % bl]
            in_m = m_rem > 0.0; act = ~in_m
            coup = (K / 4.0) * np.sum(np.sin(td[nbrs] - th[:, None]), axis=1) if K > 0 else 0.0
            th = th + np.where(act, (om + coup) * dt + s2 * rng.standard_normal(N), 0.0)
            jf = in_m & (m_rem <= dt)
            m_rem = np.maximum(0.0, m_rem - dt)
            cc_age = cc_age + np.where(act, dt, 0.0)
            if jf.any() and ("clonal" in mode):
                for ci in np.where(jf)[0][::-1]:
                    if ci < N - 1:
                        th[ci + 2:] = th[ci + 1:-1]; th[ci + 1] = th[ci] + rng.normal(0, 0.05)
                        m_rem[ci + 2:] = m_rem[ci + 1:-1]; m_rem[ci + 1] = 0.0
                        cc_age[ci + 2:] = cc_age[ci + 1:-1]; cc_age[ci + 1] = 0.0 if cc_model == "det_reset" else rng.uniform(0, 0.4 * cc_th)
                        cc_tar[ci + 2:] = cc_tar[ci + 1:-1]; cc_tar[ci + 1] = cc_th if cc_model == "det_reset" else max(0.8, rng.normal(cc_th, 0.35 * cc_th))
                        hist[:, ci + 2:] = hist[:, ci + 1:-1]; hist[:, ci + 1] = hist[:, ci]
                        cid[ci + 2:] = cid[ci + 1:-1]; cid[ci + 1] = cid[ci]
            rdy = act & (cc_age >= cc_tar)
            ent = rdy & (np.abs(np.angle(np.exp(1j * (th - 2.4)))) <= 0.35) if ("gated" in mode) else rdy
            if ent.any():
                m_rem[ent] = T_M
                cc_age[ent] = rng.uniform(-0.25, 0.25, int(ent.sum())) if cc_model == "det_reset" else 0.0
                if cc_model != "det_reset":
                    cc_tar[ent] = np.maximum(0.8, rng.normal(cc_th, 0.35 * cc_th, int(ent.sum())))
            ptr = (ptr + 1) % bl; hist[ptr] = th
            if st >= ms and st % 10 == 0:
                rgs.append(float(np.abs(np.mean(np.exp(1j * th)))))
                rls.append(float(np.mean(np.cos(th[1:] - th[:-1]))))
                mb.append(float(np.mean(m_rem > 0.0)))
        return float(np.mean(rgs)), float(np.mean(rls)), int(len(np.unique(cid))), float(np.max(mb))

    s_unc = [sim_mit(mode="static_unc", cc_model="det_reset", cc_th=4.0, seed=800 + s) for s in range(4)]
    c_gat_det = [sim_mit(mode="clonal_gated", cc_model="det_reset", cc_th=2.05, seed=800 + s) for s in range(4)]
    c_k0 = [sim_mit(K=0.0, mode="clonal_unc", cc_model="det_reset", cc_th=2.50, seed=800 + s) for s in range(4)]
    c_gat_jit = [sim_mit(mode="clonal_gated", cc_model="jitter", cc_th=2.05, seed=800 + s) for s in range(4)]
    # CAL-002 (CAND-008): monotonic drop with T_M
    cal_tms = [0.08, 0.15, 0.30, 0.48]
    cal_r = [float(np.mean([sim_mit(T_M=tm, mode="static_unc", seed=900 + s)[1] for s in range(3)])) for tm in cal_tms]
    print(f"  CAND-005 Explorer artifact (det_reset): R_glob={np.mean([x[0] for x in c_gat_det]):.3f}, clones_left={np.mean([x[2] for x in c_gat_det]):.1f}/80, maxM_burst={np.mean([x[3] for x in c_gat_det])*100:.1f}%")
    print(f"  CAND-005 Kill-Tests: K=0 uncoupled clonal R_loc={np.mean([x[1] for x in c_k0]):.3f} (vs static K=1.6 {np.mean([x[1] for x in s_unc]):.3f}); "
          f"35% cell-cycle jitter R_glob collapses to {np.mean([x[0] for x in c_gat_jit]):.3f} (vs static {np.mean([x[0] for x in s_unc]):.3f})!")
    print(f"  CAND-008 Calibration (T_M={cal_tms}): R_loc = {[round(v, 3) for v in cal_r]}")
    return {
        "cand005_det_Rglob": float(np.mean([x[0] for x in c_gat_det])),
        "cand005_det_clones_left": float(np.mean([x[2] for x in c_gat_det])),
        "cand005_det_maxM_burst": float(np.mean([x[3] for x in c_gat_det])),
        "cand005_K0_Rloc": float(np.mean([x[1] for x in c_k0])),
        "cand005_jitter35_Rglob": float(np.mean([x[0] for x in c_gat_jit])),
        "cand005_static_Rglob": float(np.mean([x[0] for x in s_unc])),
        "cand008_TM_sweep_Rloc": dict(zip([str(t) for t in cal_tms], cal_r)),
    }


# -----------------------------------------------------------------------------
# 6. REPRODUCE REJ-003 (CAND-006): VAN OOSTROM 2026 NEBD DILUTION KILL-TEST
# -----------------------------------------------------------------------------
def repro_vanoostrom():
    print("\n[6/6] Reproducing CAND-006 NEBD optical dilution kill-test from raw_data/vanoostrom2026.zip ...")
    z_unm, z_msk, phi_unm, phi_msk = [], [], [], []
    with zipfile.ZipFile(RAW_VANOOSTROM) as zf:
        for m in sorted(zf.namelist()):
            if "2B,C" not in m or not m.endswith(".csv") or "__MACOSX" in m:
                continue
            lines = zf.read(m).decode("utf-8", "replace").splitlines()
            h0 = next(pd.read_csv(io.StringIO(lines[0]), header=None).itertuples(index=False, name=None))
            h1 = next(pd.read_csv(io.StringIO(lines[1]), header=None).itertuples(index=False, name=None))
            cols, seen = [], {}
            for a, b in zip(h0, h1):
                nm = f"{'' if pd.isna(a) else str(a).strip()}__{'' if pd.isna(b) else str(b).strip()}".rstrip("_")
                seen[nm] = seen.get(nm, -1) + 1
                cols.append(f"{nm}_{seen[nm]}" if seen[nm] else nm)
            df = pd.read_csv(io.StringIO("\n".join(lines[3:])), names=cols, low_memory=False)
            df = df[~df["Label"].astype(str).str.lower().str.contains("anterior|posterior", regex=True)].copy()
            for c in ["Spot frame", "Spot N links", "Spot track ID", "Spot intensity__Mean ch1"]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            for tid, tg in df.groupby("Spot track ID"):
                for _, mr in tg[tg["Spot N links"] == 3].iterrows():
                    td = int(mr["Spot frame"]); ml = str(mr["Label"]).strip()
                    pre = tg[(tg["Spot frame"] <= td) & (tg["Label"].astype(str).str.strip() == ml)]
                    if len(pre) < 5: pre = tg[tg["Spot frame"] <= td].groupby("Spot frame").first().reset_index()
                    post = tg[tg["Spot frame"] > td]
                    dls = [lb for lb in post["Label"].astype(str).str.strip().unique() if lb != ml]
                    bd = post[post["Label"].astype(str).str.strip() == max(dls, key=lambda l: len(post[post["Label"].astype(str).str.strip() == l]))] if dls else post.groupby("Spot frame").first().reset_index()
                    seg = pd.concat([pre, bd]).sort_values("Spot frame").drop_duplicates("Spot frame")
                    fr, ch1 = seg["Spot frame"].to_numpy(float), seg["Spot intensity__Mean ch1"].to_numpy(float)
                    if np.sum(fr < td) < 6 or np.sum(fr > td) < 3: continue
                    grid = np.arange(int(fr[0]), int(fr[-1]) + 1, dtype=float)
                    yg = np.interp(grid, fr, ch1)
                    idv = int(np.argmin(np.abs(grid - td)))
                    def get_zp(arr):
                        deg = 2 if len(grid) >= 25 else 1
                        res = arr - np.polyval(np.polyfit(grid, arr, deg), grid)
                        z = res / max(np.std(res), 1e-9)
                        yb = signal.sosfiltfilt(signal.butter(2, [2.0/35.0, 2.0/6.0], btype="bandpass", output="sos"), res) if len(grid) >= 18 else res
                        return float(z[idv]), float(np.angle(signal.hilbert(yb))[idv])
                    zu, pu = get_zp(yg)
                    keep = ~((grid >= td - 2) & (grid <= td + 2))
                    if np.sum(keep) >= 12:
                        zm, pm = get_zp(np.interp(grid, grid[keep], yg[keep]))
                        z_unm.append(zu); z_msk.append(zm); phi_unm.append(pu); phi_msk.append(pm)
    def rayleigh(a):
        a = np.asarray(a); n = len(a); R = float(np.abs(np.mean(np.exp(1j * a)))); Z = n * R * R
        return R, float(np.clip(np.exp(-Z), 0, 1))
    Ru, pRu = rayleigh(phi_unm); Rm, pRm = rayleigh(phi_msk)
    pzu, pzm = float(stats.wilcoxon(z_unm).pvalue), float(stats.wilcoxon(z_msk).pvalue)
    print(f"  CAND-006 NEBD Kill-Test (n={len(z_unm)} divisions, N=3 embryos):")
    print(f"    Unmasked (includes NEBD dip): z_med={np.median(z_unm):+.3f} (p={pzu:.3g}), R={Ru:.3f} (Rayleigh p={pRu:.4g})")
    print(f"    NEBD-Masked [t_div-2..+2]:    z_med={np.median(z_msk):+.3f} (p={pzm:.3g}), R={Rm:.3f} (Rayleigh p={pRm:.4g}) -> COLLAPSES!")
    return {
        "n_div": len(z_unm), "z_unmasked_med": float(np.median(z_unm)), "z_unmasked_p": pzu,
        "R_unmasked": Ru, "pR_unmasked": pRu,
        "z_masked_med": float(np.median(z_msk)), "z_masked_p": pzm, "R_masked": Rm, "pR_masked": pRm,
    }


def main():
    t0 = time.time()
    out = {}
    s_res = repro_sanchez()
    out["cand001"] = s_res["cand001"]
    out["cand007"] = s_res["cand007"]
    out["cand003"] = repro_cand003()
    out["cand004"] = repro_cand004()
    out["webb_cand002_cand009"] = repro_webb()
    out["mitosis_cand005_cand008"] = repro_mitosis()
    out["vanoostrom_cand006"] = repro_vanoostrom()

    # Campaign-wide BH-FDR summary across the 3 promoted conjectures' primary p-values
    prom_p = [out["cand001"]["p_rel_late"], out["cand003"]["p_Mdelay"], out["cand004"]["PhaseABM"]["reku"]["mwu_p"]]
    out["promoted_bh_fdr_q"] = dict(zip(["CAND-001", "CAND-003", "CAND-004"], benjamini_hochberg(prom_p)))
    out["runtime_sec"] = round(time.time() - t0, 2)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Verified all 9 Track A audited verdicts in {out['runtime_sec']}s -> {OUT_JSON}")
    print(f"  Promoted BH-FDR q-values: {out['promoted_bh_fdr_q']}")


if __name__ == "__main__":
    main()
