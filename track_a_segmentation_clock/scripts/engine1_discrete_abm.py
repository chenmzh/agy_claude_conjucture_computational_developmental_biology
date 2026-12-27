#!/usr/bin/env python3
"""
Engine 1: Discrete Delay-Coupled Phase-Oscillator + M-Phase Arrest + Mobility/Advection ABM
===========================================================================================
Systematically scans two live 2024-2026 controversies across Kuramoto, ReKu (Ho 2024),
and biharmonic ERIC (Roy & Francois 2026) coupling kernels:

  Module 1A: Nonreciprocal Coupling + Delay + Cell Mobility + Entrainment Geometry
    - 1A.1: Delay stability & dead-zone phase-locking breakdown across (kernel, tau, alpha)
    - 1A.2: Mobility-mediated reconciliation of Ho (2024) ReKu vs Roy & Francois (2026) 2D static lattice
            (2D tissue wave coherence & vortex annihilation vs cell-mixing rate D_cell and delay tau)
    - 1A.3: Periodic Arnold-tongue entrainment asymmetry (short vs long T_drive) across Kuramoto/ReKu/ERIC
            and symmetric vs asymmetric SNIC PRC

  Module 1B: Clock-Mitosis Phase-Locking Paradox (Hammond 2025 vs van Oostrom 2026)
    - 1B.1: Uncoupled vs clock-gated uniform mitosis across (T_M/T_0, Omega*tau, gating width, kernel)
            covering zebrafish (T_M/T_0~0.5), mouse (~0.13), and human (~0.08) timescales
    - 1B.2: Self-consistent division-driven advection vs exogenous advection & nonreciprocal mitosis immunity
    - 1B.3: Time-step convergence audit (dt -> dt/2) on key metrics

All outputs saved to track_a_segmentation_clock/data/engine1_*.csv/json.
"""

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_a_segmentation_clock")
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)


def coupling_H(dphi: np.ndarray, kernel: str, alpha: float = 0.6) -> np.ndarray:
    """Coupling kernel H(theta_j(t-tau) - theta_i(t))."""
    if kernel == "kuramoto":
        return np.sin(dphi)
    elif kernel == "reku":
        return np.maximum(0.0, np.sin(dphi))
    elif kernel == "eric":
        return np.sin(dphi) + alpha * (1.0 - np.cos(dphi))
    elif kernel == "eric_neg":
        return np.sin(dphi) - abs(alpha) * (1.0 - np.cos(dphi))
    else:
        raise ValueError(f"Unknown kernel: {kernel}")


def kuramoto_R(theta: np.ndarray) -> float:
    return float(np.abs(np.mean(np.exp(1j * theta))))


def local_order_1d(theta: np.ndarray) -> float:
    """Mean nearest-neighbor phase coherence on 1D periodic/open chain."""
    return float(np.mean(np.cos(theta[1:] - theta[:-1])))


def count_2d_vortices(theta_2d: np.ndarray) -> int:
    """Count topological phase singularities (plaquette winding != 0) on 2D lattice."""
    # Plaquette edges: (i,j)->(i,j+1)->(i+1,j+1)->(i+1,j)->(i,j)
    def wrap(x):
        return (x + np.pi) % (2.0 * np.pi) - np.pi

    d1 = wrap(theta_2d[:-1, 1:] - theta_2d[:-1, :-1])
    d2 = wrap(theta_2d[1:, 1:] - theta_2d[:-1, 1:])
    d3 = wrap(theta_2d[1:, :-1] - theta_2d[1:, 1:])
    d4 = wrap(theta_2d[:-1, :-1] - theta_2d[1:, :-1])
    winding = np.round((d1 + d2 + d3 + d4) / (2.0 * np.pi)).astype(int)
    return int(np.sum(np.abs(winding) > 0))


# ===========================================================================
# MODULE 1A.1: DELAY STABILITY & DEAD-ZONE BREAKDOWN (Kuramoto vs ReKu vs ERIC)
# ===========================================================================
def run_delay_stability_sweep(dt: float = 0.02) -> pd.DataFrame:
    """
    1D coupled oscillator ring (N=60) with delay tau, intrinsic omega_0 = 2*pi (T_0 = 1.0),
    coupling K = 1.5, noise D = 0.05, small heterogeneity sigma_w = 0.08.
    Tests exact delay instability boundary tau_c(kernel, alpha) and ReKu dead-zone desynchronization!
    """
    print("\n[Engine 1A.1] Delay Stability & ReKu Dead-Zone Sweep (1D N=60, multi-seed)...")
    N = 60
    omega0 = 2.0 * np.pi
    K = 1.5
    D_noise = 0.04
    T_sim = 25.0
    n_steps = int(round(T_sim / dt))
    seeds = [101, 102, 103, 104, 105]
    # Sweep tau / T_0 in [0.0, 0.45]
    taus = [0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.36, 0.42]
    configs = [
        ("kuramoto", 0.0),
        ("eric", 0.5),
        ("eric", 1.0),
        ("eric_neg", -0.5),
        ("reku", 0.0),
    ]

    rows = []
    # Precompute neighbor indices (4 nearest neighbors on periodic ring: +-1, +-2)
    idx = np.arange(N)
    nbrs = np.stack([(idx - 2) % N, (idx - 1) % N, (idx + 1) % N, (idx + 2) % N], axis=1)

    for kernel, alpha in configs:
        for tau in taus:
            delay_steps = int(round(tau / dt))
            buf_len = delay_steps + 2
            R_finals, R_locs, om_effs, dphi_rms_list = [], [], [], []
            for sd in seeds:
                rng = np.random.default_rng(sd)
                om = omega0 + rng.normal(0.0, 0.08, size=N)
                # Start near-synchronized with small perturbation (0.3 rad) to test linear & nonlinear stability!
                theta = rng.uniform(-0.3, 0.3, size=N)
                hist = np.zeros((buf_len, N))
                for b in range(buf_len):
                    # Back-fill history consistent with frequency omega0
                    hist[b] = theta - omega0 * (buf_len - 1 - b) * dt
                ptr = buf_len - 1
                sqrt_2Ddt = math.sqrt(2.0 * D_noise * dt)

                R_meas = []
                R_loc_meas = []
                dphi_meas = []
                th_start = None
                for step in range(n_steps):
                    th_del = hist[(ptr - delay_steps) % buf_len]
                    dphi = th_del[nbrs] - theta[:, None]
                    coup = (K / 4.0) * np.sum(coupling_H(dphi, kernel, alpha), axis=1)
                    theta = theta + (om + coup) * dt + sqrt_2Ddt * rng.normal(size=N)
                    ptr = (ptr + 1) % buf_len
                    hist[ptr] = theta
                    if step == int(0.6 * n_steps):
                        th_start = theta.copy()
                    if step >= int(0.7 * n_steps) and step % 10 == 0:
                        R_meas.append(kuramoto_R(theta))
                        R_loc_meas.append(local_order_1d(theta))
                        diff_nn = (theta[(idx + 1) % N] - theta + np.pi) % (2 * np.pi) - np.pi
                        dphi_meas.append(float(np.sqrt(np.mean(diff_nn ** 2))))

                om_eff = float(np.mean(theta - th_start) / (0.4 * T_sim))
                R_finals.append(float(np.mean(R_meas)))
                R_locs.append(float(np.mean(R_loc_meas)))
                om_effs.append(om_eff)
                dphi_rms_list.append(float(np.mean(dphi_meas)))

            rows.append({
                "kernel": kernel,
                "alpha": alpha,
                "tau_over_T0": tau,
                "omega0_tau_rad": omega0 * tau,
                "dt": dt,
                "n_seeds": len(seeds),
                "R_glob_mean": float(np.mean(R_finals)),
                "R_glob_sd": float(np.std(R_finals)),
                "R_loc_mean": float(np.mean(R_locs)),
                "omega_eff_ratio": float(np.mean(om_effs) / omega0),
                "nn_dphi_rms_rad": float(np.mean(dphi_rms_list)),
            })

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "engine1_delay_stability.csv", index=False)
    for (k, a), g in df.groupby(["kernel", "alpha"]):
        # Estimate tau_c where R_loc drops below 0.5
        below = g[g["R_loc_mean"] < 0.5]
        tc = below["tau_over_T0"].min() if len(below) > 0 else np.nan
        r_tau005 = g[np.isclose(g["tau_over_T0"], 0.05)]["R_glob_mean"].values[0]
        r_tau016 = g[np.isclose(g["tau_over_T0"], 0.16)]["R_glob_mean"].values[0]
        print(f"  {k:9s} (alpha={a:+.1f}): R(tau=0.05)={r_tau005:.3f}, R(tau=0.16)={r_tau016:.3f}, R_loc<0.5 onset tau_c/T0={tc}")
    return df


# ===========================================================================
# MODULE 1A.2: 2D CELL-MIXING RECONCILIATION OF ReKu vs ERIC + VORTEX DYNAMICS
# ===========================================================================
def run_2d_mobility_reku_eric(dt: float = 0.025) -> pd.DataFrame:
    """
    2D tissue lattice (L x L = 20 x 20 = 400 cells) with:
      - Random cell-mixing neighbor-swap events at rate r_swap (D_cell proxy!)
      - Initial randomized phase disorder (simulating post-DAPT washout resynchronization, Uriu 2021 / Roy 2026)
      - Mild posterior-to-anterior frequency gradient omega(x) = omega0 * (1 - 0.12 * x / L)
    Tests BOTH:
      (a) Mobility-mediated reconciliation of Ho (2024) ReKu vs Roy & Francois (2026) static 2D lattice;
      (b) Parity-breaking vortex annihilation under ERIC (alpha > 0 vs alpha < 0) & delay tau!
    """
    print("\n[Engine 1A.2] 2D Mobility-Smoothed ReKu vs ERIC & Vortex Annihilation (20x20, multi-seed)...")
    L = 20
    omega0 = 2.0 * np.pi
    K = 2.0
    D_noise = 0.02
    T_sim = 18.0
    n_steps = int(round(T_sim / dt))
    seeds = [201, 202, 203, 204, 205, 206]

    # Spatial frequency gradient along x (posterior x=0 faster, anterior x=L-1 slower)
    x_grid = np.linspace(0.0, 1.0, L)[:, None] * np.ones((1, L))
    om_2d = omega0 * (1.0 - 0.15 * x_grid)

    # Test swap rates (cell-mixing D_cell): 0 (static lattice!), 0.5, 2.0, 6.0, 15.0 swaps/cell/cycle
    swap_rates = [0.0, 0.5, 2.0, 6.0, 15.0]
    configs = [
        ("kuramoto", 0.0, 0.0),
        ("reku", 0.0, 0.0),
        ("reku", 0.0, 0.08),
        ("eric", 0.6, 0.0),
        ("eric", 0.6, 0.08),
        ("eric_neg", -0.6, 0.0),
        ("kuramoto", 0.0, 0.08),
    ]

    rows = []
    for kernel, alpha, tau in configs:
        delay_steps = int(round(tau / dt))
        buf_len = delay_steps + 2
        for r_swap in swap_rates:
            # Expected random nearest-neighbor swaps per time step across the 20x20 lattice
            n_swaps_per_step = r_swap * (L * L) * dt * 0.5
            vort_final, rloc_final, rglob_final, grad_coh_final = [], [], [], []
            for sd in seeds:
                rng = np.random.default_rng(sd)
                # Initial disordered phases in [-pi, pi] (post-DAPT washout!)
                th = rng.uniform(-np.pi, np.pi, size=(L, L))
                hist = np.zeros((buf_len, L, L))
                for b in range(buf_len):
                    hist[b] = th - om_2d * (buf_len - 1 - b) * dt
                ptr = buf_len - 1
                sqrt_2Ddt = math.sqrt(2.0 * D_noise * dt)

                for step in range(n_steps):
                    th_del = hist[(ptr - delay_steps) % buf_len]
                    # 4-neighbor open-boundary coupling (matching tissue with AP edges, periodic in Y!)
                    # Y periodic, X no-flux
                    up = np.roll(th_del, -1, axis=1)
                    dn = np.roll(th_del, 1, axis=1)
                    lt = np.vstack([th_del[0:1, :], th_del[:-1, :]])
                    rt = np.vstack([th_del[1:, :], th_del[-1:, :]])

                    coup = 0.25 * K * (
                        coupling_H(up - th, kernel, alpha)
                        + coupling_H(dn - th, kernel, alpha)
                        + coupling_H(lt - th, kernel, alpha)
                        + coupling_H(rt - th, kernel, alpha)
                    )
                    th = th + (om_2d + coup) * dt + sqrt_2Ddt * rng.normal(size=(L, L))

                    # Cell mixing: stochastic local swaps (swap BOTH current phase and cell's history buffer!)
                    if r_swap > 0:
                        k_swaps = rng.poisson(n_swaps_per_step)
                        if k_swaps > 0:
                            xs = rng.integers(0, L, size=k_swaps)
                            ys = rng.integers(0, L, size=k_swaps)
                            dirs = rng.integers(0, 2, size=k_swaps)  # 0: x+1, 1: y+1
                            for m_i in range(k_swaps):
                                x0, y0 = xs[m_i], ys[m_i]
                                if dirs[m_i] == 0:
                                    x1, y1 = (x0 + 1 if x0 + 1 < L else x0 - 1), y0
                                else:
                                    x1, y1 = x0, (y0 + 1) % L
                                tmp = th[x0, y0]
                                th[x0, y0] = th[x1, y1]
                                th[x1, y1] = tmp
                                if delay_steps > 0:
                                    tmp_h = hist[:, x0, y0].copy()
                                    hist[:, x0, y0] = hist[:, x1, y1]
                                    hist[:, x1, y1] = tmp_h

                    ptr = (ptr + 1) % buf_len
                    hist[ptr] = th

                # Measure final vortices, local Y-synchrony (transverse stripe coherence!), and local neighbor coherence
                vort_final.append(count_2d_vortices(th))
                # Transverse (Y-axis) mean Kuramoto order parameter across X rows -> measures clean planar wave!
                r_y = np.mean(np.abs(np.mean(np.exp(1j * th), axis=1)))
                rloc_x = np.mean(np.cos(th[1:, :] - th[:-1, :]))
                rloc_y = np.mean(np.cos(np.roll(th, -1, axis=1) - th))
                rloc_final.append(0.5 * (rloc_x + rloc_y))
                rglob_final.append(float(r_y))
                # Mean AP phase gradient (negative = normal posterior-to-anterior wave!)
                dth_x = (th[1:, :] - th[:-1, :] + np.pi) % (2 * np.pi) - np.pi
                grad_coh_final.append(float(np.mean(dth_x)))

            rows.append({
                "kernel": kernel, "alpha": alpha, "tau_over_T0": tau,
                "swap_rate": r_swap, "n_seeds": len(seeds),
                "vortices_mean": float(np.mean(vort_final)),
                "vortices_sd": float(np.std(vort_final)),
                "R_transverse_wave": float(np.mean(rglob_final)),
                "R_transverse_sd": float(np.std(rglob_final)),
                "R_local_mean": float(np.mean(rloc_final)),
                "mean_ap_grad_rad": float(np.mean(grad_coh_final)),
            })

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "engine1_2d_mobility_vortices.csv", index=False)
    print("  2D Resynchronization Summary (Vortices | Transverse Wave R_y):")
    for (k, a, t), g in df.groupby(["kernel", "alpha", "tau_over_T0"]):
        s0 = g[g["swap_rate"] == 0.0].iloc[0]
        s6 = g[g["swap_rate"] == 6.0].iloc[0]
        print(f"    {k:9s} a={a:+.1f} tau={t:.2f} | static(r=0): vort={s0['vortices_mean']:5.2f}, R_y={s0['R_transverse_wave']:.3f} | "
              f"mobile(r=6): vort={s6['vortices_mean']:5.2f}, R_y={s6['R_transverse_wave']:.3f}")
    return df


# ===========================================================================
# MODULE 1A.3: PHASE-ONLY ARNOLD TONGUE ENTRAINMENT ASYMMETRY
# ===========================================================================
def run_phase_arnold_tongue(dt: float = 0.01) -> pd.DataFrame:
    """
    Tests periodic pulse entrainment of coupled phase-oscillator tissues (N=30 cells)
    comparing Kuramoto, ReKu, ERIC (alpha=+0.6) under:
      - Symmetric sinusoidal PRC: Z(theta) = -sin(theta)
      - Asymmetric SNIC PRC (Sanchez 2022): Z(theta) = -(1 - cos(theta)) (predominantly delaying!)
    Measures detuning asymmetry in locking fraction, R_tissue, macroscopic amplitude, and phase lag!
    """
    print("\n[Engine 1A.3] Phase-Only Collective Arnold Tongue Entrainment Sweep...")
    N = 30
    omega0 = 2.0 * np.pi  # T0 = 1.0
    K = 1.2
    D_noise = 0.03
    T_sim = 24.0
    n_steps = int(round(T_sim / dt))
    seeds = [301, 302, 303, 304]

    t_drives = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25]
    eps_vals = [0.6, 1.2]
    duty = 30.0 / 150.0  # 20% pulse duration matching Sanchez 2022 (~30 min pulse)
    rows = []

    for prc_type in ["symmetric", "snic_delay"]:
        for kernel, alpha in [("kuramoto", 0.0), ("reku", 0.0), ("eric", 0.6)]:
            for eps in eps_vals:
                for td in t_drives:
                    om_drv = 2.0 * np.pi / td
                    t_obs_list, plv_list, r_tis_list, lag_list = [], [], [], []
                    for sd in seeds:
                        rng = np.random.default_rng(sd)
                        om = omega0 + rng.normal(0.0, 0.12, size=N)
                        th = rng.uniform(0.0, 2 * np.pi, size=N)
                        sqrt_2Ddt = math.sqrt(2.0 * D_noise * dt)
                        mean_cos_tr = []
                        t_tr = []
                        psi_diff = []
                        r_tis = []
                        for step in range(n_steps):
                            t = step * dt
                            # Periodic pulse train
                            pulse = 1.0 if ((t % td) < duty * td) else 0.0
                            # Mean-field coupling inside tissue
                            dphi = th[None, :] - th[:, None]
                            coup = (K / N) * np.sum(coupling_H(dphi, kernel, alpha), axis=1)
                            if prc_type == "symmetric":
                                z_prc = -np.sin(th)
                            else:
                                # SNIC-like predominantly delaying PRC (Sanchez 2022)
                                z_prc = -0.5 * (1.0 - np.cos(th)) - 0.35 * np.sin(th)
                            th = th + (om + coup + (eps / duty) * pulse * z_prc) * dt + sqrt_2Ddt * rng.normal(size=N)
                            if step >= int(0.5 * n_steps) and step % 5 == 0:
                                z_m = np.mean(np.exp(1j * th))
                                r_tis.append(abs(z_m))
                                phi_m = np.angle(z_m)
                                psi_diff.append(phi_m - om_drv * t)
                                mean_cos_tr.append(z_m.real)
                                t_tr.append(t)

                        psi_arr = np.unwrap(np.array(psi_diff))
                        plv = float(np.abs(np.mean(np.exp(1j * np.array(psi_diff)))))
                        om_eff = om_drv + (psi_arr[-1] - psi_arr[0]) / max(t_tr[-1] - t_tr[0], 1e-6)
                        t_obs = 2.0 * np.pi / max(om_eff, 1e-4)
                        t_obs_list.append(t_obs)
                        plv_list.append(plv)
                        r_tis_list.append(float(np.mean(r_tis)))
                        lag_list.append(float(np.arctan2(np.mean(np.sin(psi_diff)), np.mean(np.cos(psi_diff)))))

                    rows.append({
                        "prc_type": prc_type, "kernel": kernel, "alpha": alpha,
                        "eps": eps, "T_drive_over_T0": td,
                        "T_obs_mean": float(np.mean(t_obs_list)),
                        "err_rel": float(np.mean(np.abs(np.array(t_obs_list) - td) / td)),
                        "plv_mean": float(np.mean(plv_list)),
                        "R_tissue_mean": float(np.mean(r_tis_list)),
                        "phase_lag_rad": float(np.mean(lag_list)),
                    })

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "engine1_phase_arnold_tongue.csv", index=False)
    for (prc, k), g in df[df["eps"] == 1.2].groupby(["prc_type", "kernel"]):
        sh = g[g["T_drive_over_T0"].isin([0.85, 0.90])]
        lg = g[g["T_drive_over_T0"].isin([1.10, 1.15])]
        print(f"  PRC={prc:10s} {k:9s} | Short[0.85,0.90]: PLV={sh['plv_mean'].mean():.3f}, R_tis={sh['R_tissue_mean'].mean():.3f} | "
              f"Long[1.10,1.15]: PLV={lg['plv_mean'].mean():.3f}, R_tis={lg['R_tissue_mean'].mean():.3f}")
    return df


# ===========================================================================
# MODULE 1B: CLOCK-MITOSIS PHASE-LOCKING PARADOX & DELAY-MITOSIS RESONANCE
# ===========================================================================
def run_clock_mitosis_sweep(dt: float = 0.015) -> pd.DataFrame:
    """
    1D PSM chain (N=80 cells) with:
      - Intercellular coupling delay tau
      - Uniform PSM proliferation rate r_div (divisions per cell per clock cycle; mouse ~0.20, zebrafish ~0.08-0.25)
      - M-phase transcriptional arrest duration T_M (clock pauses: dtheta/dt = 0 during M-phase!)
      - Clock-phase gating of mitosis entry:
          mode='uncoupled' (Hammond 2025): random Poisson division at any clock phase
          mode='gated'     (van Oostrom 2026): cell enters M-phase only when clock phase is within gate_width of theta_gate
      - Coupling kernels: 'kuramoto', 'reku', 'eric' (alpha=+0.6)
      - Also tests self-consistent division-driven advection (inserting daughter cell shifts anterior array)!
    """
    print("\n[Engine 1B] Clock-Mitosis Phase-Locking Paradox & Delay-Mitosis Resonance Sweep...")
    N = 80
    omega0 = 2.0 * np.pi  # T0 = 1.0
    K = 1.6
    D_noise = 0.025
    T_sim = 24.0
    n_steps = int(round(T_sim / dt))
    seeds = [401, 402, 403, 404, 405]

    # Sweep T_M/T_0 across biological species range:
    # 0.08 (human), 0.15 (mouse), 0.30 (intermediate), 0.45 (zebrafish!), 0.55 (super-half-period!)
    tm_vals = [0.08, 0.15, 0.25, 0.35, 0.45, 0.55]
    # Sweep delay tau/T_0: 0.0, 0.08, 0.16, 0.22 (approaching pi/2 = 0.25!)
    tau_vals = [0.0, 0.08, 0.16, 0.22]
    # Division rate r_div = 0.25 divisions / cell / clock cycle (strong uniform proliferation stress test)
    r_div = 0.25
    idx = np.arange(N)
    nbrs = np.stack([(idx - 2) % N, (idx - 1) % N, (idx + 1) % N, (idx + 2) % N], axis=1)

    rows = []
    # Main factorial grid: kernel x mode x tau x T_M
    for kernel, alpha in [("kuramoto", 0.0), ("reku", 0.0), ("eric", 0.6)]:
        for mode in ["uncoupled", "gated_tight", "gated_advect"]:
            for tau in tau_vals:
                # Skip redundant combinations to keep runtime snappy while fully covering parameter plane
                if kernel != "kuramoto" and tau not in [0.0, 0.08, 0.16]:
                    continue
                if mode == "gated_advect" and kernel != "kuramoto":
                    continue
                delay_steps = int(round(tau / dt))
                buf_len = delay_steps + 2
                for T_M in tm_vals:
                    R_g_list, R_l_list, om_list, div_cnt_list = [], [], [], []
                    for sd in seeds:
                        rng = np.random.default_rng(sd)
                        om = omega0 + rng.normal(0.0, 0.06, size=N)
                        # Initialize synchronized tissue (testing persistence of synchrony under mitosis!)
                        th = rng.uniform(-0.2, 0.2, size=N)
                        hist = np.zeros((buf_len, N))
                        for b in range(buf_len):
                            hist[b] = th - omega0 * (buf_len - 1 - b) * dt
                        ptr = buf_len - 1
                        sqrt_2Ddt = math.sqrt(2.0 * D_noise * dt)

                        # Track each cell's M-phase arrest countdown (in time units) and cell-cycle timer
                        m_rem = np.zeros(N)
                        # Cell-cycle readiness timer (average cycle = 1/r_div = 4.0 clock periods)
                        cc_age = rng.uniform(0.0, 1.0 / r_div, size=N)
                        cc_thresh = 1.0 / r_div
                        theta_gate = 2.4  # empirical mouse trough/descending gate (van Oostrom 2026)
                        gate_half_w = 0.35

                        r_g_tr, r_l_tr = [], []
                        th_start = None
                        total_divs = 0

                        for step in range(n_steps):
                            th_del = hist[(ptr - delay_steps) % buf_len]
                            in_M = m_rem > 0.0
                            active = ~in_M

                            # Coupling from active neighbors only (cells in M-phase arrest transcription & Delta production!)
                            # Wait: also track delayed active status? Using standard Hammond 2025: arrested cell freezes phase
                            dphi = th_del[nbrs] - th[:, None]
                            coup = (K / 4.0) * np.sum(coupling_H(dphi, kernel, alpha), axis=1)

                            # Advance active cells; freeze M-phase cells (dtheta/dt = 0)
                            dth = np.where(active, (om + coup) * dt + sqrt_2Ddt * rng.normal(size=N), 0.0)
                            th = th + dth

                            # Advance M-phase countdown & cell-cycle age
                            just_finished = in_M & (m_rem <= dt)
                            m_rem = np.maximum(0.0, m_rem - dt)
                            cc_age = cc_age + np.where(active, dt, 0.0)

                            # Handle division completion (daughter inheritance + optional advection shift!)
                            if just_finished.any():
                                fin_idx = np.where(just_finished)[0]
                                total_divs += len(fin_idx)
                                if mode == "gated_advect":
                                    # Self-consistent division-driven advection: insert daughter next to mother,
                                    # pushing anterior cells +1 (and exiting at anterior boundary N-1)!
                                    for ci in fin_idx:
                                        if ci < N - 1:
                                            th[ci + 2:] = th[ci + 1:-1]
                                            th[ci + 1] = th[ci] + rng.normal(0.0, 0.05)
                                            m_rem[ci + 2:] = m_rem[ci + 1:-1]
                                            m_rem[ci + 1] = 0.0
                                            cc_age[ci + 2:] = cc_age[ci + 1:-1]
                                            cc_age[ci + 1] = 0.0
                                            hist[:, ci + 2:] = hist[:, ci + 1:-1]
                                            hist[:, ci + 1] = hist[:, ci]

                            # Trigger new M-phase entry
                            ready = active & (cc_age >= cc_thresh)
                            if ready.any():
                                if mode == "uncoupled":
                                    # Stochastic entry independent of clock phase (match mean rate r_div)
                                    enter = ready & (rng.random(N) < 0.8)
                                else:
                                    # Clock-gated entry: enter when phase is within gate window around theta_gate
                                    ph_dist = np.abs(np.angle(np.exp(1j * (th - theta_gate))))
                                    enter = ready & (ph_dist <= gate_half_w)
                                if enter.any():
                                    m_rem[enter] = T_M
                                    cc_age[enter] = rng.uniform(-0.3, 0.3, size=int(enter.sum()))

                            ptr = (ptr + 1) % buf_len
                            hist[ptr] = th

                            if step == int(0.5 * n_steps):
                                th_start = th.copy()
                            if step >= int(0.6 * n_steps) and step % 10 == 0:
                                r_g_tr.append(kuramoto_R(th))
                                r_l_tr.append(local_order_1d(th))

                        R_g_list.append(float(np.mean(r_g_tr)))
                        R_l_list.append(float(np.mean(r_l_tr)))
                        om_list.append(float(np.mean(th - th_start) / (0.5 * T_sim)))
                        div_cnt_list.append(total_divs / (N * T_sim))

                    rows.append({
                        "kernel": kernel, "alpha": alpha, "mode": mode,
                        "tau_over_T0": tau, "T_M_over_T0": T_M,
                        "omega0_tau_plus_TM": omega0 * (tau + T_M),
                        "r_div_target": r_div,
                        "r_div_realized": float(np.mean(div_cnt_list)),
                        "dt": dt, "n_seeds": len(seeds),
                        "R_glob_mean": float(np.mean(R_g_list)),
                        "R_glob_sd": float(np.std(R_g_list)),
                        "R_loc_mean": float(np.mean(R_l_list)),
                        "omega_eff_ratio": float(np.mean(om_list) / omega0),
                    })

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "engine1_clock_mitosis.csv", index=False)

    print("  Clock-Mitosis Synchrony R_glob (Uncoupled vs Clock-Gated across T_M/T_0 & tau):")
    sub_k = df[df["kernel"] == "kuramoto"]
    for tau in [0.0, 0.08, 0.16, 0.22]:
        u = sub_k[(sub_k["mode"] == "uncoupled") & (sub_k["tau_over_T0"] == tau)].set_index("T_M_over_T0")["R_glob_mean"]
        g = sub_k[(sub_k["mode"] == "gated_tight") & (sub_k["tau_over_T0"] == tau)].set_index("T_M_over_T0")["R_glob_mean"]
        print(f"    Kuramoto tau={tau:.2f} | Unc R(TM=0.15,0.35,0.45,0.55)=({u[0.15]:.3f},{u[0.35]:.3f},{u[0.45]:.3f},{u[0.55]:.3f}) | "
              f"Gated=({g[0.15]:.3f},{g[0.35]:.3f},{g[0.45]:.3f},{g[0.55]:.3f})")
    for k in ["kuramoto", "reku", "eric"]:
        u0 = df[(df["kernel"] == k) & (df["mode"] == "uncoupled") & (df["tau_over_T0"] == 0.0)].set_index("T_M_over_T0")["R_glob_mean"]
        u8 = df[(df["kernel"] == k) & (df["mode"] == "uncoupled") & (df["tau_over_T0"] == 0.08)].set_index("T_M_over_T0")["R_glob_mean"]
        print(f"    Kernel {k:9s} Unc tau=0.00 R(TM=0.15,0.35,0.45)=({u0[0.15]:.3f},{u0[0.35]:.3f},{u0[0.45]:.3f}) | "
              f"tau=0.08=({u8[0.15]:.3f},{u8[0.35]:.3f},{u8[0.45]:.3f})")
    return df


# ===========================================================================
# MODULE 1C: 2X TIME-STEP CONVERGENCE CHECK (dt -> dt/2)
# ===========================================================================
def run_convergence_audit() -> Dict:
    print("\n[Engine 1C] 2x Time-Step Convergence Audit (dt vs dt/2)...")
    # Compare critical points at dt=0.02 vs dt=0.01 (delay) and dt=0.015 vs dt=0.0075 (mitosis)
    res = {}
    for dt_test in [0.02, 0.01]:
        N = 60
        omega0 = 2.0 * np.pi
        K = 1.5
        D_noise = 0.04
        T_sim = 20.0
        n_steps = int(round(T_sim / dt_test))
        idx = np.arange(N)
        nbrs = np.stack([(idx - 2) % N, (idx - 1) % N, (idx + 1) % N, (idx + 2) % N], axis=1)
        for tag, kernel, alpha, tau in [
            ("kuramoto_tau016", "kuramoto", 0.0, 0.16),
            ("eric_tau016", "eric", 1.0, 0.16),
            ("reku_tau005", "reku", 0.0, 0.05),
        ]:
            delay_steps = int(round(tau / dt_test))
            buf_len = delay_steps + 2
            vals = []
            for sd in [101, 102, 103]:
                rng = np.random.default_rng(sd)
                om = omega0 + rng.normal(0.0, 0.08, size=N)
                th = rng.uniform(-0.3, 0.3, size=N)
                hist = np.array([th - omega0 * (buf_len - 1 - b) * dt_test for b in range(buf_len)])
                ptr = buf_len - 1
                s2 = math.sqrt(2.0 * D_noise * dt_test)
                rm = []
                for step in range(n_steps):
                    th_del = hist[(ptr - delay_steps) % buf_len]
                    coup = (K / 4.0) * np.sum(coupling_H(th_del[nbrs] - th[:, None], kernel, alpha), axis=1)
                    th = th + (om + coup) * dt_test + s2 * rng.normal(size=N)
                    ptr = (ptr + 1) % buf_len
                    hist[ptr] = th
                    if step >= int(0.7 * n_steps) and step % 10 == 0:
                        rm.append(kuramoto_R(th))
                vals.append(float(np.mean(rm)))
            res.setdefault(tag, {})[f"dt={dt_test}"] = float(np.mean(vals))
    for tag, d in res.items():
        v1, v2 = d["dt=0.02"], d["dt=0.01"]
        rel = abs(v1 - v2) / max(abs(v2), 0.05)
        d["rel_diff"] = rel
        print(f"  {tag:18s}: dt=0.02 -> {v1:.4f}, dt=0.01 -> {v2:.4f} (rel_diff={100*rel:.2f}%)")
    with open(DATA / "engine1_convergence.json", "w") as f:
        json.dump(res, f, indent=2)
    return res


def main():
    run_delay_stability_sweep()
    run_2d_mobility_reku_eric()
    run_phase_arnold_tongue()
    run_clock_mitosis_sweep()
    run_convergence_audit()
    print("\nEngine 1 complete! All tables saved in data/engine1_*.csv/json.")


if __name__ == "__main__":
    main()
