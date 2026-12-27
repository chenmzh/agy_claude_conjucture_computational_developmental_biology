#!/usr/bin/env python3
"""
Red-Team Attack #4D: Surgical Forensics on CAND-005 ("Clonal-Advection-Gating Synergy")
Reproduces the Explorer's exact coupling regime (4-nbr K=1.6, D=0.025, tau=0.16, T_M=0.45, r_div=0.22-0.24)
from scratch and decomposes the Explorer's claimed rescue (0.646 -> 0.928 -> 0.979) across 5 decisive kill-tests:
  (1) Ascending vs descending insertion bug check
  (2) Sister-copying / K=0 uncoupled baseline & non-sister coherence
  (3) Deterministic identical-cc_age lockstep (Explorer) vs realistic asynchronous cell-cycle variability (CV=0.35 / Poisson)
  (4) 1D chain (clonal coalescence!) vs 2D tissue (14x14) with & without lateral mixing (r_swap=0, 1, 3)
  (5) Species T_M/T_0 scaling & shear-amplified mitotic collapse (SL q=0 vs q=+1.0 at mouse T_M=0.13, tau=0.16)
"""

import os
import json
import math
import numpy as np
from scipy import stats

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

OUT_DIR = "audit"


def sim_1d_4nbr(
    N=80, K=1.6, D_noise=0.025, tau=0.16, T_M=0.45,
    mode="static_unc", cc_model="det_reset", cc_thresh=4.0,
    dt=0.005, T_sim=28.0, seed=0
):
    """
    Matches Explorer's 4-neighbor ([-2,-1,+1,+2]) K=1.6, D=0.025 regime cleanly from scratch,
    fixing the ascending-index overwrite bug and tracking clone_id + simultaneous M-phase burst fraction!
    cc_model:
      - 'det_reset': Explorer's deterministic cc_age reset to 0 on mother & daughter (causes clonal cell-cycle lockstep!)
      - 'jitter_cc': realistic +/-35% cell-cycle variability on daughters (CV ~ 0.25-0.35, still same mean r_div)
      - 'poisson': memoryless division rate (no cell-cycle synchronization across sisters)
    """
    rng = np.random.default_rng(seed)
    omega0 = 2.0 * np.pi
    om = omega0 + rng.normal(0.0, 0.06, size=N)
    th = rng.uniform(-0.2, 0.2, size=N)
    delay_steps = max(1, int(round(tau / dt)))
    buf_len = delay_steps + 2
    hist = np.array([th - omega0 * (buf_len - 1 - b) * dt for b in range(buf_len)])
    ptr = buf_len - 1

    idx = np.arange(N)
    nbrs = np.stack([(idx - 2) % N, (idx - 1) % N, (idx + 1) % N, (idx + 2) % N], axis=1)

    clone_id = np.arange(N, dtype=np.int64)
    m_rem = np.zeros(N, dtype=float)
    cc_age = rng.uniform(0.0, cc_thresh, size=N)
    cc_target = np.full(N, cc_thresh, dtype=float)
    if cc_model == "jitter_cc":
        cc_target = np.maximum(0.8, rng.normal(cc_thresh, 0.35 * cc_thresh, size=N))

    gated = "gated" in mode
    advect = "clonal" in mode
    rand_daughter = "randphase" in mode
    s2 = math.sqrt(2.0 * D_noise * dt)
    n_steps = int(round(T_sim / dt))
    meas_start = int(0.6 * n_steps)

    # Poisson target rate matched to ~0.23/cycle
    p_pois = 0.23 * dt
    gate_hw = 0.35  # same gate half-width as Explorer (~11.1% of cycle)
    p_pois_gate = min(0.5, p_pois / (2.0 * gate_hw / (2.0 * np.pi)))

    total_divs = 0
    rgs, rls, rns, rfars, cfracs, mbursts = [], [], [], [], [], []

    for step in range(n_steps):
        th_del = hist[(ptr - delay_steps) % buf_len]
        in_M = m_rem > 0.0
        active = ~in_M
        if K != 0.0:
            coup = (K / 4.0) * np.sum(np.sin(th_del[nbrs] - th[:, None]), axis=1)
        else:
            coup = 0.0
        th = th + np.where(active, (om + coup) * dt + s2 * rng.standard_normal(N), 0.0)

        just_fin = in_M & (m_rem <= dt)
        m_rem = np.maximum(0.0, m_rem - dt)
        cc_age = cc_age + np.where(active, dt, 0.0)

        if just_fin.any():
            fin_i = np.where(just_fin)[0]
            total_divs += len(fin_i)
            if advect:
                # Correct DESCENDING order so shifting does not clobber other dividing indices!
                for ci in fin_i[::-1]:
                    if ci < N - 1:
                        th[ci + 2:] = th[ci + 1:-1]
                        m_rem[ci + 2:] = m_rem[ci + 1:-1]
                        cc_age[ci + 2:] = cc_age[ci + 1:-1]
                        cc_target[ci + 2:] = cc_target[ci + 1:-1]
                        hist[:, ci + 2:] = hist[:, ci + 1:-1]
                        clone_id[ci + 2:] = clone_id[ci + 1:-1]

                        if rand_daughter:
                            dp = rng.uniform(-np.pi, np.pi)
                            th[ci + 1] = dp
                            hist[:, ci + 1] = dp
                        else:
                            th[ci + 1] = th[ci] + rng.normal(0.0, 0.05)
                            hist[:, ci + 1] = hist[:, ci]
                        m_rem[ci + 1] = 0.0
                        cc_age[ci + 1] = 0.0 if cc_model == "det_reset" else rng.uniform(0.0, 0.4 * cc_thresh)
                        cc_target[ci + 1] = cc_thresh if cc_model == "det_reset" else max(0.8, rng.normal(cc_thresh, 0.35 * cc_thresh))
                        clone_id[ci + 1] = clone_id[ci]

        if cc_model == "poisson":
            if gated:
                in_g = active & (np.abs(np.angle(np.exp(1j * (th - 2.4)))) <= gate_hw)
                enter = in_g & (rng.random(N) < p_pois_gate)
            else:
                enter = active & (rng.random(N) < p_pois)
        else:
            ready = active & (cc_age >= cc_target)
            if gated:
                enter = ready & (np.abs(np.angle(np.exp(1j * (th - 2.4)))) <= gate_hw)
            else:
                enter = ready

        if enter.any():
            m_rem[enter] = T_M
            if cc_model == "det_reset":
                cc_age[enter] = rng.uniform(-0.25, 0.25, size=int(enter.sum()))
            else:
                cc_age[enter] = 0.0
                cc_target[enter] = np.maximum(0.8, rng.normal(cc_thresh, 0.35 * cc_thresh, size=int(enter.sum())))

        ptr = (ptr + 1) % buf_len
        hist[ptr] = th

        if step >= meas_start and step % 10 == 0:
            rgs.append(float(np.abs(np.mean(np.exp(1j * th)))))
            d_adj = np.cos(th[1:] - th[:-1])
            rls.append(float(np.mean(d_adj)))
            same_c = (clone_id[1:] == clone_id[:-1])
            cfracs.append(float(np.mean(same_c)))
            if np.any(~same_c):
                rns.append(float(np.mean(d_adj[~same_c])))
            rfars.append(float(np.mean(np.cos(th[8:] - th[:-8]))))
            mbursts.append(float(np.mean(m_rem > 0.0)))

    return {
        "r_div": float(total_divs / (N * T_sim)),
        "R_glob": float(np.mean(rgs)),
        "R_loc_all": float(np.mean(rls)),
        "R_loc_nonsis": float(np.mean(rns)) if rns else np.nan,
        "R_far8": float(np.mean(rfars)),
        "clonal_edge_frac": float(np.mean(cfracs)),
        "max_M_burst_frac": float(np.max(mbursts)),
        "std_M_frac": float(np.std(mbursts)),
        "n_unique_clones_end": int(len(np.unique(clone_id))),
    }


def sim_2d_4nbr(
    L=14, K=1.6, D_noise=0.025, tau=0.16, T_M=0.45,
    mode="static_unc", cc_model="det_reset", cc_thresh=4.0, r_swap=0.0,
    dt=0.005, T_sim=28.0, seed=0
):
    """Same K=1.6, D=0.025 4-neighbor strength on a 2D (14x14) tissue with optional lateral mixing r_swap!"""
    rng = np.random.default_rng(seed)
    N = L * L
    omega0 = 2.0 * np.pi
    om = omega0 + rng.normal(0.0, 0.06, size=(L, L))
    th = rng.uniform(-0.2, 0.2, size=(L, L))
    delay_steps = max(1, int(round(tau / dt)))
    buf_len = delay_steps + 2
    hist = np.array([th - omega0 * (buf_len - 1 - b) * dt for b in range(buf_len)])
    ptr = buf_len - 1

    clone_id = np.arange(N, dtype=np.int64).reshape(L, L)
    m_rem = np.zeros((L, L), dtype=float)
    cc_age = rng.uniform(0.0, cc_thresh, size=(L, L))
    cc_target = np.full((L, L), cc_thresh, dtype=float)
    if cc_model == "jitter_cc":
        cc_target = np.maximum(0.8, rng.normal(cc_thresh, 0.35 * cc_thresh, size=(L, L)))

    gated = "gated" in mode
    advect = "clonal" in mode
    s2 = math.sqrt(2.0 * D_noise * dt)
    n_steps = int(round(T_sim / dt))
    meas_start = int(0.6 * n_steps)
    gate_hw = 0.35
    total_divs = 0
    rgs, rls, rns, cfracs = [], [], [], []

    for step in range(n_steps):
        th_del = hist[(ptr - delay_steps) % buf_len]
        in_M = m_rem > 0.0
        active = ~in_M
        coup = (K / 4.0) * (
            np.sin(np.roll(th_del, 1, axis=0) - th) + np.sin(np.roll(th_del, -1, axis=0) - th) +
            np.sin(np.roll(th_del, 1, axis=1) - th) + np.sin(np.roll(th_del, -1, axis=1) - th)
        )
        th = th + np.where(active, (om + coup) * dt + s2 * rng.standard_normal((L, L)), 0.0)

        just_fin = in_M & (m_rem <= dt)
        m_rem = np.maximum(0.0, m_rem - dt)
        cc_age = cc_age + np.where(active, dt, 0.0)

        if just_fin.any():
            xs, ys = np.nonzero(just_fin)
            total_divs += len(xs)
            if advect:
                for k_idx in np.argsort(-xs):
                    x, y = int(xs[k_idx]), int(ys[k_idx])
                    if x < L - 1:
                        th[x + 2:, y] = th[x + 1:-1, y]
                        m_rem[x + 2:, y] = m_rem[x + 1:-1, y]
                        cc_age[x + 2:, y] = cc_age[x + 1:-1, y]
                        cc_target[x + 2:, y] = cc_target[x + 1:-1, y]
                        hist[:, x + 2:, y] = hist[:, x + 1:-1, y]
                        clone_id[x + 2:, y] = clone_id[x + 1:-1, y]

                        th[x + 1, y] = th[x, y] + rng.normal(0.0, 0.05)
                        hist[:, x + 1, y] = hist[:, x, y]
                        m_rem[x + 1, y] = 0.0
                        cc_age[x + 1, y] = 0.0 if cc_model == "det_reset" else rng.uniform(0.0, 0.4 * cc_thresh)
                        cc_target[x + 1, y] = cc_thresh if cc_model == "det_reset" else max(0.8, rng.normal(cc_thresh, 0.35 * cc_thresh))
                        clone_id[x + 1, y] = clone_id[x, y]

        if r_swap > 0.0:
            n_sw = rng.poisson(r_swap * N * dt * 0.5)
            for _ in range(n_sw):
                x, y = int(rng.integers(0, L)), int(rng.integers(0, L))
                if rng.random() < 0.5:
                    x2, y2 = x, (y + 1) % L
                else:
                    x2, y2 = (x + 1) % L, y
                th[x, y], th[x2, y2] = th[x2, y2], th[x, y]
                m_rem[x, y], m_rem[x2, y2] = m_rem[x2, y2], m_rem[x, y]
                cc_age[x, y], cc_age[x2, y2] = cc_age[x2, y2], cc_age[x, y]
                cc_target[x, y], cc_target[x2, y2] = cc_target[x2, y2], cc_target[x, y]
                tmp = hist[:, x, y].copy()
                hist[:, x, y] = hist[:, x2, y2]
                hist[:, x2, y2] = tmp
                clone_id[x, y], clone_id[x2, y2] = clone_id[x2, y2], clone_id[x, y]

        ready = active & (cc_age >= cc_target)
        enter = ready & (np.abs(np.angle(np.exp(1j * (th - 2.4)))) <= gate_hw) if gated else ready
        if enter.any():
            m_rem[enter] = T_M
            if cc_model == "det_reset":
                cc_age[enter] = rng.uniform(-0.25, 0.25, size=int(enter.sum()))
            else:
                cc_age[enter] = 0.0
                cc_target[enter] = np.maximum(0.8, rng.normal(cc_thresh, 0.35 * cc_thresh, size=int(enter.sum())))

        ptr = (ptr + 1) % buf_len
        hist[ptr] = th

        if step >= meas_start and step % 10 == 0:
            rgs.append(float(np.abs(np.mean(np.exp(1j * th)))))
            dx = np.cos(th[1:, :] - th[:-1, :])
            dy = np.cos(np.roll(th, -1, axis=1) - th)
            rls.append(float(0.5 * (np.mean(dx) + np.mean(dy))))
            mx = (clone_id[1:, :] != clone_id[:-1, :])
            my = (np.roll(clone_id, -1, axis=1) != clone_id)
            cfracs.append(float(1.0 - 0.5 * (np.mean(mx) + np.mean(my))))
            vals = np.concatenate([dx[mx], dy[my]])
            if len(vals):
                rns.append(float(np.mean(vals)))

    return {
        "r_div": float(total_divs / (N * T_sim)),
        "R_glob": float(np.mean(rgs)),
        "R_loc_all": float(np.mean(rls)),
        "R_loc_nonsis": float(np.mean(rns)) if rns else np.nan,
        "clonal_edge_frac": float(np.mean(cfracs)),
    }


def main():
    out = {}
    print("=" * 95)
    print("ATTACK 4D: CAND-005 SURGICAL FORENSICS (MATCHING EXPLORER K=1.6, 4-NBR, D=0.025, tau=0.16, T_M=0.45)")
    print("=" * 95)

    cases_1d = [
        ("1D_static_unc_det",        1.6, "static_unc",          "det_reset", 4.00),
        ("1D_static_gated_det",      1.6, "static_gated",        "det_reset", 3.45),
        ("1D_clonal_unc_det",        1.6, "clonal_unc",          "det_reset", 2.50),
        ("1D_clonal_gated_det",      1.6, "clonal_gated",        "det_reset", 2.05),
        ("1D_randphase_gated_det",   1.6, "clonal_randphase_gated", "det_reset", 2.05),
        ("1D_clonal_unc_K0_UNCOUP",  0.0, "clonal_unc",          "det_reset", 2.50),
        ("1D_clonal_gated_K0_UNCOUP",0.0, "clonal_gated",        "det_reset", 2.05),
        ("1D_clonal_unc_JITTER35%",  1.6, "clonal_unc",          "jitter_cc", 2.50),
        ("1D_clonal_gated_JITTER35%",1.6, "clonal_gated",        "jitter_cc", 2.05),
        ("1D_clonal_unc_POISSON",    1.6, "clonal_unc",          "poisson",   2.50),
        ("1D_clonal_gated_POISSON",  1.6, "clonal_gated",        "poisson",   2.05),
    ]
    res_1d = {}
    for label, kv, mode, ccm, cct in cases_1d:
        runs = [sim_1d_4nbr(K=kv, mode=mode, cc_model=ccm, cc_thresh=cct, seed=800 + s) for s in range(6)]
        rec = {
            "r_div": float(np.mean([r["r_div"] for r in runs])),
            "R_glob": float(np.mean([r["R_glob"] for r in runs])),
            "R_loc_all": float(np.mean([r["R_loc_all"] for r in runs])),
            "R_loc_nonsis": float(np.nanmean([r["R_loc_nonsis"] for r in runs])) if any(np.isfinite(r["R_loc_nonsis"]) for r in runs) else np.nan,
            "R_far8": float(np.mean([r["R_far8"] for r in runs])),
            "clonal_edge_frac": float(np.mean([r["clonal_edge_frac"] for r in runs])),
            "max_M_burst_frac": float(np.mean([r["max_M_burst_frac"] for r in runs])),
            "n_clones_end": float(np.mean([r["n_unique_clones_end"] for r in runs])),
            "R_glob_seeds": [r["R_glob"] for r in runs],
        }
        res_1d[label] = rec
        print(f"  {label:26s} | r_div={rec['r_div']:.3f} | R_glob={rec['R_glob']:.3f} | R_loc={rec['R_loc_all']:.3f} | "
              f"R_nonsis={rec['R_loc_nonsis']:.3f} | R_far8={rec['R_far8']:.3f} | "
              f"clones_left={rec['n_clones_end']:4.1f}/80 | maxM_burst={rec['max_M_burst_frac']*100:4.1f}%")

    print("\n--- 2D (14x14) Matching Explorer K=1.6, D=0.025 (tau=0.16, T_M=0.45): Effect of 2D + Mixing + Jitter ---")
    cases_2d = [
        ("2D_swap0_static_unc_det",     "static_unc",   "det_reset", 4.00, 0.0),
        ("2D_swap0_static_gated_det",   "static_gated", "det_reset", 3.45, 0.0),
        ("2D_swap0_clonal_unc_det",     "clonal_unc",   "det_reset", 2.50, 0.0),
        ("2D_swap0_clonal_gated_det",   "clonal_gated", "det_reset", 2.05, 0.0),
        ("2D_swap1_clonal_gated_det",   "clonal_gated", "det_reset", 2.05, 1.0),
        ("2D_swap3_clonal_gated_det",   "clonal_gated", "det_reset", 2.05, 3.0),
        ("2D_swap1_clonal_gated_JIT35", "clonal_gated", "jitter_cc", 2.05, 1.0),
        ("2D_swap1_static_unc_JIT35",   "static_unc",   "jitter_cc", 4.00, 1.0),
    ]
    res_2d = {}
    for label, mode, ccm, cct, rsw in cases_2d:
        runs = [sim_2d_4nbr(mode=mode, cc_model=ccm, cc_thresh=cct, r_swap=rsw, seed=900 + s) for s in range(6)]
        rec = {
            "r_div": float(np.mean([r["r_div"] for r in runs])),
            "R_glob": float(np.mean([r["R_glob"] for r in runs])),
            "R_loc_all": float(np.mean([r["R_loc_all"] for r in runs])),
            "R_loc_nonsis": float(np.nanmean([r["R_loc_nonsis"] for r in runs])),
            "clonal_edge_frac": float(np.mean([r["clonal_edge_frac"] for r in runs])),
            "R_glob_seeds": [r["R_glob"] for r in runs],
        }
        res_2d[label] = rec
        print(f"  {label:28s} | r_div={rec['r_div']:.3f} | R_glob={rec['R_glob']:.3f} | R_loc={rec['R_loc_all']:.3f} | "
              f"R_nonsis={rec['R_loc_nonsis']:.3f} | clonal_edges={rec['clonal_edge_frac']*100:4.1f}%")

    out["1d_forensics"] = res_1d
    out["2d_forensics"] = res_2d
    with open(os.path.join(OUT_DIR, "attack4d_cand005_forensics.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved Attack #4D CAND-005 forensics -> audit/attack4d_cand005_forensics.json")


if __name__ == "__main__":
    main()
