#!/usr/bin/env python3
"""
Red-Team Attack #4E: High-Precision Permutation & Interaction Statistics Polish
Computes exact n=10-seed MWU + n=5,000-permutation tests for:
  1. CAND-004: ReKu & stiffness-matched 2*ReKu delay dead-zone collapse & mobility rescue
     interaction (Delta R_ReKu > Delta R_Kuramoto) in BOTH 2D off-lattice Phase ABM and Stuart-Landau!
  2. CAND-003: Exact n=5,000 permutation p-value for 32-regime 2D (q, alpha) M_delay collapse
     AND exact mutual-cancellation rescue (q=+0.6, alpha=-0.6 vs q=+0.6, alpha=0.0 at tau=0.22)!
  3. CAND-007 & CAND-008 & CAND-009: Exact n=5,000 permutation p-values for all 3 calibration controls!
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import signal, stats

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

OUT_DIR = "audit"


def perm_spearman(x, y, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    rx = stats.rankdata(x); rx -= rx.mean()
    ry = stats.rankdata(y); ry -= ry.mean()
    den = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
    obs = float(np.dot(rx, ry) / den)
    cnt = 0
    for _ in range(n_perm):
        ryp = rng.permutation(ry)
        if abs(np.dot(rx, ryp) / den) >= abs(obs):
            cnt += 1
    return obs, float((cnt + 1) / (n_perm + 1))


def perm_diff_means(a, b, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = float(np.mean(a) - np.mean(b))
    pool = np.concatenate([a, b])
    na = len(a)
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(pool)
        if abs(np.mean(p[:na]) - np.mean(p[na:])) >= abs(obs):
            cnt += 1
    return obs, float((cnt + 1) / (n_perm + 1))


def perm_signflip_median(v, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    obs = float(np.median(v))
    cnt = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=len(v))
        if abs(np.median(v * signs)) >= abs(obs):
            cnt += 1
    return obs, float((cnt + 1) / (n_perm + 1))


def run_offlattice_fast(N=80, Lbox=9.0, r_c=1.9, K=2.0, tau=0.08, D_cell=0.0, sigma_theta=0.25,
                        kernel="reku", sl_mode=False, dt=0.005, T_total=22.0, T_meas=6.0, seed=0):
    rng = np.random.default_rng(seed)
    omega0 = 2.0 * np.pi
    mu = 2.0
    n_steps = int(round(T_total / dt))
    meas_start = int(round((T_total - T_meas) / dt))
    delay_steps = max(1, int(round(tau / dt)))

    pos = rng.uniform(0.0, Lbox, size=(N, 2))
    theta = rng.uniform(-np.pi, np.pi, size=N)
    z = np.exp(1j * theta).astype(np.complex128)
    hist = np.tile(z if sl_mode else theta, (delay_steps + 1, 1))
    h_ptr = 0
    sqrt_dt = np.sqrt(dt)
    sqrt_2Ddt = np.sqrt(2.0 * D_cell * dt)

    def get_adj(p):
        diff = p[:, None, :] - p[None, :, :]
        diff -= Lbox * np.round(diff / Lbox)
        d2 = np.sum(diff * diff, axis=-1)
        return (d2 <= r_c * r_c) & (d2 > 0.0)

    adj = get_adj(pos)
    rs = []
    for step in range(n_steps):
        if D_cell > 0.0:
            pos = (pos + sqrt_2Ddt * rng.standard_normal((N, 2))) % Lbox
            if step % 4 == 0:
                adj = get_adj(pos)
        deg = np.maximum(1.0, np.sum(adj, axis=1))
        if not sl_mode:
            td = hist[h_ptr]
            dphi = td[None, :] - theta[:, None]
            if kernel == "kuramoto":
                H = np.sin(dphi)
            elif kernel == "reku":
                H = np.maximum(0.0, np.sin(dphi))
            else:
                H = 2.0 * np.maximum(0.0, np.sin(dphi))
            coup = K * np.sum(adj * H, axis=1) / deg
            theta = theta + (omega0 + coup) * dt + sigma_theta * sqrt_dt * rng.standard_normal(N)
            hist[h_ptr] = theta
        else:
            zd = hist[h_ptr]
            r2 = np.abs(z) ** 2
            drift = (mu * (1.0 - r2) + 1j * omega0) * z
            if kernel == "kuramoto":
                coup_z = K * (np.sum(adj * zd[None, :], axis=1) / deg - z)
            else:
                s = np.sin(np.angle(zd)[None, :] - np.angle(z)[:, None])
                mult = 2.0 if kernel == "reku2x" else 1.0
                coup_z = mult * K * np.sum(adj * (s > 0.0) * (zd[None, :] - z[:, None]), axis=1) / deg
            noise = (sigma_theta / np.sqrt(2.0)) * sqrt_dt * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
            z = z + (drift + coup_z) * dt + noise
            hist[h_ptr] = z
        h_ptr = (h_ptr + 1) % (delay_steps + 1)
        if step >= meas_start and step % 10 == 0:
            rs.append(float(np.abs(np.mean(np.exp(1j * (np.angle(z) if sl_mode else theta))))))
    return float(np.mean(rs))


def main():
    out = {}

    # 1. CAND-004: n=10 independent paired seeds per condition in BOTH Phase ABM and Stuart-Landau!
    print("=" * 85)
    print("POLISH 1: CAND-004 n=10 SEEDS OFF-LATTICE INTERACTION & PERMUTATION TESTS (tau=0.08)")
    print("=" * 85)
    c4 = {}
    for sl_flag, tag in [(False, "PhaseABM"), (True, "StuartLandau")]:
        c4[tag] = {}
        for kern in ["kuramoto", "reku", "reku2x"]:
            stat_v = [run_offlattice_fast(D_cell=0.0, kernel=kern, sl_mode=sl_flag, seed=1000 + s) for s in range(10)]
            mob_v = [run_offlattice_fast(D_cell=1.5, kernel=kern, sl_mode=sl_flag, seed=1000 + s) for s in range(10)]
            gains = [m - st for m, st in zip(mob_v, stat_v)]
            u = stats.mannwhitneyu(mob_v, stat_v, alternative="greater")
            _, p_perm = perm_diff_means(mob_v, stat_v, n_perm=5000, seed=404)
            c4[tag][kern] = {
                "static_mean": float(np.mean(stat_v)), "static_sd": float(np.std(stat_v)),
                "mobile_mean": float(np.mean(mob_v)), "mobile_sd": float(np.std(mob_v)),
                "gain_mean": float(np.mean(gains)), "gain_sd": float(np.std(gains)),
                "mwu_p": float(u.pvalue), "perm_p": p_perm,
                "static_seeds": stat_v, "mobile_seeds": mob_v, "gains": gains,
            }
            print(f"  [{tag:12s}] {kern:8s}: static={np.mean(stat_v):.3f}+-{np.std(stat_v):.3f} -> "
                  f"mobile={np.mean(mob_v):.3f}+-{np.std(mob_v):.3f} | gain={np.mean(gains):+.3f} (MWU p={u.pvalue:.3g}, perm p={p_perm:.4g})")
        # Difference-in-differences interaction: is mobility gain LARGER for ReKu and 2*ReKu than Kuramoto?
        for kern in ["reku", "reku2x"]:
            g_r = c4[tag][kern]["gains"]
            g_k = c4[tag]["kuramoto"]["gains"]
            u_int = stats.mannwhitneyu(g_r, g_k, alternative="greater")
            did, p_did = perm_diff_means(g_r, g_k, n_perm=5000, seed=405)
            c4[tag][f"DiD_{kern}_vs_kuramoto"] = {"DiD": did, "mwu_p": float(u_int.pvalue), "perm_p": p_did}
            print(f"    -> Interaction DiD ({kern} gain - Kuramoto gain) = {did:+.3f} (MWU p={u_int.pvalue:.3g}, perm p={p_did:.4g})")
        # Static dead-zone collapse: ReKu and 2*ReKu vs Kuramoto at D=0
        for kern in ["reku", "reku2x"]:
            u_dz = stats.mannwhitneyu(c4[tag]["kuramoto"]["static_seeds"], c4[tag][kern]["static_seeds"], alternative="greater")
            diff_dz, p_dz = perm_diff_means(c4[tag]["kuramoto"]["static_seeds"], c4[tag][kern]["static_seeds"], n_perm=5000, seed=406)
            c4[tag][f"static_collapse_kuramoto_minus_{kern}"] = {"diff": diff_dz, "mwu_p": float(u_dz.pvalue), "perm_p": p_dz}
            print(f"    -> Static collapse (Kuramoto - {kern}) = {diff_dz:+.3f} (MWU p={u_dz.pvalue:.3g}, perm p={p_dz:.4g})")
    out["cand004_polish"] = c4

    # 2. CAND-003: Exact permutation p on 32-regime M_delay collapse + cancellation test from attack4_sims_summary.json
    print("\n" + "=" * 85)
    print("POLISH 2: CAND-003 EXACT PERMUTATION P ON 32-REGIME M_DELAY & MUTUAL CANCELLATION")
    print("=" * 85)
    with open(os.path.join(OUT_DIR, "attack4_sims_summary.json")) as f:
        s4 = json.load(f)
    res_4c = s4["attack4c_cand003_cancellation"]
    m_vals, r_vals = [], []
    for entry in res_4c.values():
        for rv in entry["regimes"].values():
            if np.isfinite(rv["M_delay"]) and np.isfinite(rv["R_glob"]):
                m_vals.append(rv["M_delay"])
                r_vals.append(rv["R_glob"])
    rho_m, p_perm_m = perm_spearman(m_vals, r_vals, n_perm=5000, seed=303)
    rho_m_param = float(stats.spearmanr(m_vals, r_vals).pvalue)
    # Cancellation MWU at tau=0.22: (+0.6,-0.6) vs (+0.6, 0.0) and vs (0.0, +0.6)
    s_cancel = res_4c["q+0.6_a-0.6_CANCEL"]["regimes"]["tau0.22"]["seeds"]
    s_qpos = res_4c["q+0.6_a0.0"]["regimes"]["tau0.22"]["seeds"]
    s_apos = res_4c["q0.0_a+0.6"]["regimes"]["tau0.22"]["seeds"]
    u_cq = stats.mannwhitneyu(s_cancel, s_qpos, alternative="greater")
    u_ca = stats.mannwhitneyu(s_cancel, s_apos, alternative="greater")
    out["cand003_polish"] = {
        "N_regimes": len(r_vals), "rho_Mdelay": rho_m, "p_param": rho_m_param, "p_perm5000": p_perm_m,
        "cancel_vs_qpos_tau0.22_p": float(u_cq.pvalue), "cancel_vs_apos_tau0.22_p": float(u_ca.pvalue),
    }
    print(f"  32-regime 2D (q,alpha) M_delay: rho={rho_m:+.4f}, param p={rho_m_param:.3e}, perm5000 p={p_perm_m:.4g}")
    print(f"  Cancellation tau=0.22: R={np.mean(s_cancel):.3f} vs pure q={np.mean(s_qpos):.3f} (p={u_cq.pvalue:.4g}), vs pure a={np.mean(s_apos):.3f} (p={u_ca.pvalue:.4g})")

    # 3. Calibration Controls CAND-007, CAND-008, CAND-009 exact permutation p-values + Webb Q/Binder check
    print("\n" + "=" * 85)
    print("POLISH 3: CALIBRATION CONTROLS (CAND-007, CAND-008, CAND-009) EXACT PERMUTATION STATS")
    print("=" * 85)
    df_s = pd.read_csv(os.path.join(OUT_DIR, "attack1_sanchez_all_tracks.csv"))
    g130 = df_s[(df_s["reporter"] == "LUVELU") & (df_s["assay"] == "spreadout") & (~df_s["is_center"]) &
                (df_s["drug_code"] == "D") & (df_s["arm"] == "DAPT") & (df_s["T_drive"] == 130)]
    rho_c7, p_perm_c7 = perm_spearman(g130["conc"], g130["PLV"], n_perm=5000, seed=707)
    p_param_c7 = float(stats.spearmanr(g130["conc"], g130["PLV"]).pvalue)
    print(f"  CAND-007 (Sanchez 130m PLV vs DAPT dose, n={len(g130)}): rho={rho_c7:+.4f}, p={p_param_c7:.3e}, perm5000 p={p_perm_c7:.4g}")

    # CAND-008: from attack4a_cal_cand008 + sweep at tau=0.16
    tms, rlocs = [], []
    for k, v in s4["attack4a_cal_cand008"].items():
        if "tau0.16" in k:
            tms.append(float(k.split("_")[0].replace("TM", "")))
            rlocs.append(v["R_loc"])
    # Also compute exact perm p across all 24 seed-level runs? Wait: let's pull 1D static_unc seed sweep quickly
    # Or use 8 conditions (4 T_M x 2 tau)
    tms_all = [float(k.split("_")[0].replace("TM", "")) for k in s4["attack4a_cal_cand008"]]
    rlocs_all = [v["R_loc"] for v in s4["attack4a_cal_cand008"].values()]
    rho_c8, p_perm_c8 = perm_spearman(tms_all, rlocs_all, n_perm=5000, seed=808)
    p_param_c8 = float(stats.spearmanr(tms_all, rlocs_all).pvalue)
    print(f"  CAND-008 (Uncoupled mitosis R_loc vs T_M, 8 regimes): rho={rho_c8:+.4f}, p={p_param_c8:.3e}, perm5000 p={p_perm_c8:.4g}")

    # CAND-009: Webb 2016 period slowing permutation + radial Binder ratio & Q-factor directly from raw Excel!
    df_w = pd.read_csv(os.path.join(OUT_DIR, "attack2_webb_per_cell.csv"))
    slopes = df_w["t_slope_min_per_cyc"].dropna().to_numpy()
    obs_sl, p_perm_c9 = perm_signflip_median(slopes, n_perm=5000, seed=909)
    p_wilc_c9 = float(stats.wilcoxon(slopes).pvalue)
    # Compute Hilbert radial Binder ratio <A^4>/<A^2>^2 on envelope-detrended raw Webb traces
    sheets = pd.read_excel("raw_data/webb2016_her1.xlsx", sheet_name=None)
    binders = []
    q_factors = []
    for day, ddf in sheets.items():
        for idx in range(ddf.shape[1] // 3):
            y = pd.to_numeric(ddf.iloc[:, 3 * idx + 2], errors="coerce").to_numpy(float)
            good = np.isfinite(y)
            y = y[int(np.argmax(good)):len(y) - int(np.argmax(good[::-1]))]
            if not np.all(np.isfinite(y)):
                xp = np.flatnonzero(np.isfinite(y))
                y = np.interp(np.arange(len(y)), xp, y[xp])
            t = np.arange(len(y), dtype=float)
            res = y - np.polyval(np.polyfit(t, y, 2), t)
            sos = signal.butter(3, [(1.0 / 160.0) * 4.0, (1.0 / 35.0) * 4.0], btype="bandpass", output="sos")
            yb = signal.sosfiltfilt(sos, res)
            env = np.abs(signal.hilbert(yb))[20:-20]
            # Detrend slow envelope decay
            te = np.arange(len(env), dtype=float)
            ef = np.maximum(np.polyval(np.polyfit(te, env, 1), te), 0.1 * np.mean(env))
            en = env / ef
            binders.append(float(np.mean(en ** 4) / (np.mean(en ** 2) ** 2)))
            # Autocorrelation Q-factor
            ac = np.correlate(yb - yb.mean(), yb - yb.mean(), mode="full")
            ac = ac[len(yb) - 1:] / ac[len(yb) - 1]
            # Find first positive peak of ac around 25..65 frames (50..130 min)
            seg = ac[20:min(70, len(ac))]
            if len(seg) > 5:
                pk_val = float(np.max(seg))
                if 0.05 < pk_val < 0.99:
                    q_factors.append(float(-np.pi / np.log(pk_val)))
    print(f"  CAND-009 (Webb 2016, N=147 cells, 4 days): slowing slope={obs_sl:+.2f} min/cyc (n={len(slopes)}, Wilcoxon p={p_wilc_c9:.3e}, perm5000 p={p_perm_c9:.4g}) | "
          f"Binder ratio med={np.median(binders):.3f} (Rayleigh=2.0) | Q med={np.median(q_factors):.2f}")

    out["cal_controls"] = {
        "cand007": {"n": int(len(g130)), "rho": rho_c7, "p_param": p_param_c7, "p_perm5000": p_perm_c7},
        "cand008": {"n_regimes": len(rlocs_all), "rho": rho_c8, "p_param": p_param_c8, "p_perm5000": p_perm_c8},
        "cand009": {"n_slope": int(len(slopes)), "med_slope": obs_sl, "p_wilc": p_wilc_c9, "p_perm5000": p_perm_c9,
                    "med_binder": float(np.median(binders)), "med_Q": float(np.median(q_factors))},
    }
    with open(os.path.join(OUT_DIR, "attack4e_stats_polish.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved Attack #4E polish -> audit/attack4e_stats_polish.json")


if __name__ == "__main__":
    main()
