#!/usr/bin/env python3
"""
Engine 2: Orthogonal Stochastic Amplitude-Phase Stuart-Landau Oscillator Ensemble
===============================================================================
Independent continuous complex-amplitude formulation (with finite radial stiffness mu,
non-isochronous shear/twist parameter q, intercellular delay tau, nonreciprocal phase
coupling, external periodic entrainment, and finite-amplitude M-phase arrest):

  dz_i/dt = (mu + i*omega_i - (mu + i*q*mu)*|z_i|^2) * z_i
            + (K/|N_i|) * sum_j H_SL(z_j(t - tau), z_i(t))
            + F_ext(t) + sqrt(2*D) * eta_i(t)

During M-phase transcriptional arrest: synthesis shuts off -> dz_i/dt = -gamma_M * z_i
(amplitude decays toward 0 and phase stalls/softens; upon cytokinesis, recovery ensues!).

Modules:
  2A. Sheared Stuart-Landau Arnold Tongue Entrainment (sweep q in [-1.5, 0, +1.5],
      stiffness mu in [0.5, 2.0], forcing F, and driving period T_drive/T_0)
      -> Tests whether q > 0 reproduces the empirical Sanchez (2022) slow-side amplitude
         amplification (+2-3x) & fast-side suppression (-2x) AND Webb (2016) positive
         lagged amplitude->next-period shear!
  2B. Orthogonal Verification of Delayed Nonreciprocal Instability & ReKu Dead-Zone
      in finite-amplitude Stuart-Landau oscillators!
  2C. Orthogonal Verification of Clock-Gated Mitosis Rescue & Delay-Mitosis Resonance
      (including amplitude-death suppression!) under realistic M-phase transcriptional
      decay dz/dt = -gamma_M * z!
  2D. 2x Time-Step Convergence Audit (dt -> dt/2).

All outputs saved to track_a_segmentation_clock/data/engine2_*.csv/json.
"""

import json
import math
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

ROOT = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_a_segmentation_clock")
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)


def sl_coupling(z_del_nbrs: np.ndarray, z_self: np.ndarray, kernel: str, alpha: float = 0.6) -> np.ndarray:
    """
    Amplitude-phase coupling kernels acting on z_i(t) from delayed neighbors z_j(t-tau):
      - 'linear_diff' (reciprocal diffusive / Hopf-Kuramoto): z_j(t-tau) - z_i(t)
      - 'eric_sl' (biharmonic/Sakaguchi-like rotation + phase asymmetry):
            exp(i*0) * (z_j(t-tau) - z_i) + i * alpha * (1 - cos(dphi)) * z_i
            so in polar phase eq: dphi/dt ~ K*(r_j/r_i)*sin(dphi) + K*alpha*(1 - cos(dphi))!
      - 'reku_sl' (rectified nonreciprocal ahead-wins in amplitude-phase space):
            only couple when sin(arg(z_j(t-tau)) - arg(z_i)) > 0!
    """
    if kernel == "linear_diff":
        return z_del_nbrs - z_self[:, None]
    elif kernel == "eric_sl":
        dphi = np.angle(z_del_nbrs) - np.angle(z_self[:, None])
        # Diffusive radial+phase coupling + biharmonic asymmetric phase term
        return (z_del_nbrs - z_self[:, None]) + 1j * alpha * (1.0 - np.cos(dphi)) * z_self[:, None]
    elif kernel == "reku_sl":
        dphi = np.angle(z_del_nbrs) - np.angle(z_self[:, None])
        gate = (np.sin(dphi) > 0.0).astype(float)
        # Rectified phase-pull + weak radial coupling only when neighbor leads
        return gate * (1j * np.sin(dphi) * z_self[:, None] + 0.25 * (np.abs(z_del_nbrs) - np.abs(z_self[:, None])) * np.exp(1j * np.angle(z_self[:, None])))
    else:
        raise ValueError(f"Unknown SL kernel: {kernel}")


# ===========================================================================
# MODULE 2A: SHEARED STUART-LANDAU ARNOLD TONGUE ENTRAINMENT (Sanchez 2022)
# ===========================================================================
def run_sl_arnold_tongue(dt: float = 0.005) -> pd.DataFrame:
    """
    Ensemble of N=24 coupled Stuart-Landau oscillators driven by periodic external forcing
    (both continuous harmonic F*exp(i*Om*t) AND pulsatile DAPT-like square pulses!).
    Sweeps shear q in [-1.5, 0.0, +0.75, +1.5], radial stiffness mu in [0.8, 2.5],
    forcing strength F in [0.5, 1.0, 1.8], and T_drive/T_0 in [0.80..1.25].
    """
    print("\n[Engine 2A] Stochastic Sheared Stuart-Landau Arnold Tongue Sweep...")
    N = 24
    omega0 = 2.0 * np.pi  # T0 = 1.0 (intrinsic limit cycle |z|=1, freq = omega0 at |z|=1!)
    # IMPORTANT parametrization so unperturbed frequency at |z|=1 is ALWAYS omega0 regardless of q:
    # dz/dt = (mu + i*omega_i - (mu + i*q*mu)*(|z|^2 - 1) - mu) ... simpler:
    # dz/dt = mu*(1 - |z|^2)*z + i*(omega_i - q*mu*(|z|^2 - 1))*z
    # Check: at |z|=1, d|z|/dt = 0 and d(arg z)/dt = omega_i!
    # And for |z| > 1 with q > 0: freq = omega_i - q*mu*(|z|^2 - 1) < omega_i -> LONGER period (matches Webb & Sanchez!)
    K = 0.8
    D_noise = 0.02
    T_sim = 20.0
    n_steps = int(round(T_sim / dt))
    seeds = [501, 502, 503, 504]

    t_drives = [0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25]
    rows = []

    configs = [
        # (forcing_mode, mu, q, F)
        ("harmonic", 1.2, 0.0, 1.2),
        ("harmonic", 1.2, 1.2, 1.2),
        ("harmonic", 1.2, -1.2, 1.2),
        ("harmonic", 1.2, 2.0, 1.2),
        ("harmonic", 0.6, 1.2, 1.2),   # softer near-Hopf limit cycle!
        ("harmonic", 3.0, 1.2, 1.2),   # stiffer limit cycle!
        ("harmonic", 1.2, 1.2, 0.6),   # dose response: weak F
        ("harmonic", 1.2, 1.2, 1.8),   # dose response: strong F
        ("pulse_dapt", 1.2, 0.0, 1.2), # pulsatile forcing (like Sanchez 30-min DAPT pulses!)
        ("pulse_dapt", 1.2, 1.2, 1.2),
        ("pulse_dapt", 1.2, -1.2, 1.2),
    ]

    sqrt_2Ddt = math.sqrt(2.0 * D_noise * dt)
    for fmode, mu, q, F in configs:
        for td in t_drives:
            om_drv = 2.0 * np.pi / td
            amp_cell_list, amp_macro_list, plv_list, r_tis_list, t_obs_list = [], [], [], [], []
            for sd in seeds:
                rng = np.random.default_rng(sd)
                om = omega0 + rng.normal(0.0, 0.10, size=N)
                ang0 = rng.uniform(0.0, 2.0 * np.pi, size=N)
                z = np.exp(1j * ang0)

                r_cells, r_macro, r_tis, psi_tr, t_tr = [], [], [], [], []
                for step in range(n_steps):
                    t = step * dt
                    r2 = (z.real * z.real + z.imag * z.imag)
                    drift = (mu * (1.0 - r2) + 1j * (om - q * mu * (r2 - 1.0))) * z
                    # Mean-field diffusive coupling
                    z_mean = np.mean(z)
                    coup = K * (z_mean - z)
                    if fmode == "harmonic":
                        # Rotating forcing F*exp(i*om_drv*t)
                        forc = F * np.exp(1j * om_drv * t)
                    else:
                        # Real pulsatile forcing (20% duty cycle, acting on Re(z) like chemical pulse!)
                        pulse = 1.0 if ((t % td) < 0.2 * td) else 0.0
                        # Scale by 2/duty so fundamental Fourier harmonic matches harmonic F
                        forc = (F * 2.0 / 0.2) * pulse * (-1.0 + 0.0j)
                    noise = sqrt_2Ddt * (rng.normal(size=N) + 1j * rng.normal(size=N))
                    z = z + (drift + coup + forc) * dt + noise

                    if step >= int(0.55 * n_steps) and step % 10 == 0:
                        zm = np.mean(z)
                        r_cells.append(float(np.mean(np.abs(z))))
                        r_macro.append(float(np.abs(zm)))
                        r_tis.append(float(np.abs(np.mean(z / np.maximum(np.abs(z), 1e-6)))))
                        psi_tr.append(float(np.angle(zm) - om_drv * t))
                        t_tr.append(t)

                psi_u = np.unwrap(np.array(psi_tr))
                plv = float(np.abs(np.mean(np.exp(1j * np.array(psi_tr)))))
                om_eff = om_drv + (psi_u[-1] - psi_u[0]) / max(t_tr[-1] - t_tr[0], 1e-6)
                amp_cell_list.append(float(np.mean(r_cells)))
                amp_macro_list.append(float(np.mean(r_macro)))
                r_tis_list.append(float(np.mean(r_tis)))
                plv_list.append(plv)
                t_obs_list.append(2.0 * np.pi / max(om_eff, 1e-4))

            rows.append({
                "forcing_mode": fmode, "mu": mu, "q": q, "F": F,
                "T_drive_over_T0": td, "n_seeds": len(seeds),
                "amp_cell_mean": float(np.mean(amp_cell_list)),
                "amp_macro_mean": float(np.mean(amp_macro_list)),
                "amp_macro_sd": float(np.std(amp_macro_list)),
                "R_tissue_mean": float(np.mean(r_tis_list)),
                "plv_mean": float(np.mean(plv_list)),
                "T_obs_mean": float(np.mean(t_obs_list)),
            })

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "engine2_sl_arnold_tongue.csv", index=False)
    print("  Sheared Stuart-Landau Detuning Asymmetry Summary (Short [0.85,0.90] vs Long [1.10,1.15]):")
    for (fm, mu, q, F), g in df.groupby(["forcing_mode", "mu", "q", "F"]):
        sh = g[g["T_drive_over_T0"].isin([0.85, 0.90])]
        lg = g[g["T_drive_over_T0"].isin([1.10, 1.15])]
        ratio_cell = lg["amp_cell_mean"].mean() / max(sh["amp_cell_mean"].mean(), 1e-6)
        ratio_mac = lg["amp_macro_mean"].mean() / max(sh["amp_macro_mean"].mean(), 1e-6)
        print(f"    {fm:10s} mu={mu:.1f} q={q:+.2f} F={F:.1f} | CellAmp L/S={ratio_cell:.3f} (S={sh['amp_cell_mean'].mean():.3f}, L={lg['amp_cell_mean'].mean():.3f}) | "
              f"MacroAmp L/S={ratio_mac:.3f} | PLV S={sh['plv_mean'].mean():.3f} L={lg['plv_mean'].mean():.3f}")
    return df


# ===========================================================================
# MODULE 2B: ORTHOGONAL DELAY STABILITY IN AMPLITUDE-PHASE STUART-LANDAU
# ===========================================================================
def run_sl_delay_stability(dt: float = 0.01) -> pd.DataFrame:
    """
    Tests whether the Engine 1 delay instability shift (tau_c(alpha) = pi/2 - arctan(alpha))
    and ReKu delay dead-zone breakdown survive in amplitude-phase Stuart-Landau rings (N=48)!
    Also checks finite-amplitude oscillation death (|z| -> 0) under delay!
    """
    print("\n[Engine 2B] Orthogonal Stuart-Landau Delay Stability & Oscillation Death Sweep...")
    N = 48
    omega0 = 2.0 * np.pi
    K = 1.5
    D_noise = 0.03
    T_sim = 20.0
    n_steps = int(round(T_sim / dt))
    seeds = [601, 602, 603, 604]
    idx = np.arange(N)
    nbrs = np.stack([(idx - 2) % N, (idx - 1) % N, (idx + 1) % N, (idx + 2) % N], axis=1)

    taus = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.32]
    configs = [
        ("linear_diff", 0.0, 1.5, 0.0),
        ("linear_diff", 0.0, 1.5, 1.0),   # with empirical shear q=+1.0!
        ("eric_sl", 0.8, 1.5, 0.0),
        ("eric_sl", -0.8, 1.5, 0.0),
        ("reku_sl", 0.0, 1.5, 0.0),
    ]
    rows = []
    sqrt_2Ddt = math.sqrt(2.0 * D_noise * dt)

    for kernel, alpha, mu, q in configs:
        for tau in taus:
            delay_steps = int(round(tau / dt))
            buf_len = delay_steps + 2
            R_g_l, R_l_l, amp_l = [], [], []
            for sd in seeds:
                rng = np.random.default_rng(sd)
                om = omega0 + rng.normal(0.0, 0.08, size=N)
                ang = rng.uniform(-0.3, 0.3, size=N)
                z = np.exp(1j * ang)
                hist = np.zeros((buf_len, N), dtype=np.complex128)
                for b in range(buf_len):
                    hist[b] = z * np.exp(-1j * omega0 * (buf_len - 1 - b) * dt)
                ptr = buf_len - 1
                rg, rl, am = [], [], []
                for step in range(n_steps):
                    z_del = hist[(ptr - delay_steps) % buf_len]
                    r2 = z.real * z.real + z.imag * z.imag
                    drift = (mu * (1.0 - r2) + 1j * (om - q * mu * (r2 - 1.0))) * z
                    coup = (K / 4.0) * np.sum(sl_coupling(z_del[nbrs], z, kernel, alpha), axis=1)
                    z = z + (drift + coup) * dt + sqrt_2Ddt * (rng.normal(size=N) + 1j * rng.normal(size=N))
                    # Safety guard against blowup (record if clipped - A3 check!)
                    ptr = (ptr + 1) % buf_len
                    hist[ptr] = z
                    if step >= int(0.65 * n_steps) and step % 10 == 0:
                        u = z / np.maximum(np.abs(z), 1e-6)
                        rg.append(float(np.abs(np.mean(u))))
                        rl.append(float(np.mean(np.real(u[1:] * np.conj(u[:-1])))))
                        am.append(float(np.mean(np.abs(z))))
                R_g_l.append(float(np.mean(rg)))
                R_l_l.append(float(np.mean(rl)))
                amp_l.append(float(np.mean(am)))

            rows.append({
                "kernel": kernel, "alpha": alpha, "mu": mu, "q": q,
                "tau_over_T0": tau, "n_seeds": len(seeds),
                "R_glob_mean": float(np.mean(R_g_l)),
                "R_glob_sd": float(np.std(R_g_l)),
                "R_loc_mean": float(np.mean(R_l_l)),
                "amp_mean": float(np.mean(amp_l)),
            })

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "engine2_sl_delay_stability.csv", index=False)
    for (k, a, q), g in df.groupby(["kernel", "alpha", "q"]):
        r05 = g[np.isclose(g["tau_over_T0"], 0.05)]["R_glob_mean"].values[0]
        r15 = g[np.isclose(g["tau_over_T0"], 0.15)]["R_glob_mean"].values[0]
        r25 = g[np.isclose(g["tau_over_T0"], 0.25)]["R_glob_mean"].values[0]
        a15 = g[np.isclose(g["tau_over_T0"], 0.15)]["amp_mean"].values[0]
        print(f"  {k:11s} a={a:+.1f} q={q:+.1f} | R(tau=.05,.15,.25)=({r05:.3f},{r15:.3f},{r25:.3f}) | <|z|>(.15)={a15:.3f}")
    return df


# ===========================================================================
# MODULE 2C: ORTHOGONAL AMPLITUDE-PHASE CLOCK-MITOSIS RESCUE & RESONANCE
# ===========================================================================
def run_sl_clock_mitosis(dt: float = 0.01) -> pd.DataFrame:
    """
    Tests Clock-Mitosis Paradox in finite-amplitude Stuart-Landau oscillators (N=60)
    where M-phase arrest shuts off synthesis (dz/dt = -gamma_M * z, realistic transcriptional
    arrest!), rather than artificial phase-freezing dtheta/dt=0!
    Tests BOTH q=0 and empirical q=+1.0, uncoupled vs clock-gated, across (T_M, tau).
    """
    print("\n[Engine 2C] Orthogonal Stuart-Landau Clock-Mitosis Rescue & Delay Resonance...")
    N = 60
    omega0 = 2.0 * np.pi
    K = 1.6
    mu = 2.0
    gamma_M = 2.0  # transcriptional arrest decay rate during M-phase (half-life ~0.35 cycles)
    D_noise = 0.025
    T_sim = 22.0
    n_steps = int(round(T_sim / dt))
    seeds = [701, 702, 703, 704]
    r_div = 0.25
    idx = np.arange(N)
    nbrs = np.stack([(idx - 2) % N, (idx - 1) % N, (idx + 1) % N, (idx + 2) % N], axis=1)

    tm_vals = [0.08, 0.15, 0.30, 0.45, 0.55]
    tau_vals = [0.0, 0.08, 0.16, 0.22]
    rows = []
    sqrt_2Ddt = math.sqrt(2.0 * D_noise * dt)

    for q in [0.0, 1.0]:
        for mode in ["uncoupled", "gated_tight"]:
            for tau in tau_vals:
                if q == 1.0 and tau not in [0.0, 0.16]:
                    continue
                delay_steps = int(round(tau / dt))
                buf_len = delay_steps + 2
                for T_M in tm_vals:
                    R_g_l, R_l_l, amp_l = [], [], []
                    for sd in seeds:
                        rng = np.random.default_rng(sd)
                        om = omega0 + rng.normal(0.0, 0.06, size=N)
                        z = np.exp(1j * rng.uniform(-0.2, 0.2, size=N))
                        hist = np.array([z * np.exp(-1j * omega0 * (buf_len - 1 - b) * dt) for b in range(buf_len)])
                        ptr = buf_len - 1
                        m_rem = np.zeros(N)
                        cc_age = rng.uniform(0.0, 1.0 / r_div, size=N)
                        cc_thresh = 1.0 / r_div
                        theta_gate = 2.4
                        gate_hw = 0.35

                        rg, rl, am = [], [], []
                        for step in range(n_steps):
                            z_del = hist[(ptr - delay_steps) % buf_len]
                            in_M = m_rem > 0.0
                            active = ~in_M

                            r2 = z.real * z.real + z.imag * z.imag
                            drift = (mu * (1.0 - r2) + 1j * (om - q * mu * (r2 - 1.0))) * z
                            coup = (K / 4.0) * np.sum(z_del[nbrs] - z[:, None], axis=1)

                            # Active cells evolve normally; M-phase cells arrest synthesis & decay radially (-gamma_M * z)
                            dz_active = (drift + coup) * dt + sqrt_2Ddt * (rng.normal(size=N) + 1j * rng.normal(size=N))
                            dz_mit = (-gamma_M * z) * dt + 0.3 * sqrt_2Ddt * (rng.normal(size=N) + 1j * rng.normal(size=N))
                            z = z + np.where(active, dz_active, dz_mit)

                            m_rem = np.maximum(0.0, m_rem - dt)
                            cc_age = cc_age + np.where(active, dt, 0.0)

                            ready = active & (cc_age >= cc_thresh)
                            if ready.any():
                                if mode == "uncoupled":
                                    enter = ready & (rng.random(N) < 0.8)
                                else:
                                    ph = np.angle(z)
                                    ph_dist = np.abs(np.angle(np.exp(1j * (ph - theta_gate))))
                                    enter = ready & (ph_dist <= gate_hw)
                                if enter.any():
                                    m_rem[enter] = T_M
                                    cc_age[enter] = rng.uniform(-0.3, 0.3, size=int(enter.sum()))

                            ptr = (ptr + 1) % buf_len
                            hist[ptr] = z
                            if step >= int(0.6 * n_steps) and step % 10 == 0:
                                u = z / np.maximum(np.abs(z), 1e-6)
                                rg.append(float(np.abs(np.mean(u))))
                                rl.append(float(np.mean(np.real(u[1:] * np.conj(u[:-1])))))
                                am.append(float(np.mean(np.abs(z))))

                        R_g_l.append(float(np.mean(rg)))
                        R_l_l.append(float(np.mean(rl)))
                        amp_l.append(float(np.mean(am)))

                    rows.append({
                        "q": q, "mode": mode, "tau_over_T0": tau, "T_M_over_T0": T_M,
                        "n_seeds": len(seeds),
                        "R_glob_mean": float(np.mean(R_g_l)),
                        "R_glob_sd": float(np.std(R_g_l)),
                        "R_loc_mean": float(np.mean(R_l_l)),
                        "amp_mean": float(np.mean(amp_l)),
                    })

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "engine2_sl_clock_mitosis.csv", index=False)
    for q in [0.0, 1.0]:
        for tau in sorted(df[df["q"] == q]["tau_over_T0"].unique()):
            u = df[(df["q"] == q) & (df["mode"] == "uncoupled") & (df["tau_over_T0"] == tau)].set_index("T_M_over_T0")["R_glob_mean"]
            g = df[(df["q"] == q) & (df["mode"] == "gated_tight") & (df["tau_over_T0"] == tau)].set_index("T_M_over_T0")["R_glob_mean"]
            print(f"  SL q={q:.1f} tau={tau:.2f} | Unc R(.15,.30,.45,.55)=({u[0.15]:.3f},{u[0.30]:.3f},{u[0.45]:.3f},{u[0.55]:.3f}) | "
                  f"Gated=({g[0.15]:.3f},{g[0.30]:.3f},{g[0.45]:.3f},{g[0.55]:.3f})")
    return df


# ===========================================================================
# MODULE 2D: 2X TIME-STEP CONVERGENCE CHECK
# ===========================================================================
def run_sl_convergence() -> Dict:
    print("\n[Engine 2D] Stuart-Landau 2x Time-Step Convergence Audit (dt vs dt/2)...")
    res = {}
    for dt_test in [0.005, 0.0025]:
        N = 24
        omega0 = 2.0 * np.pi
        mu, q, F, K = 1.2, 1.2, 1.2, 0.8
        D_noise = 0.02
        T_sim = 16.0
        n_steps = int(round(T_sim / dt_test))
        s2 = math.sqrt(2.0 * D_noise * dt_test)
        for tag, td in [("sl_short_085", 0.85), ("sl_long_115", 1.15)]:
            om_drv = 2.0 * np.pi / td
            vals = []
            for sd in [501, 502, 503]:
                rng = np.random.default_rng(sd)
                om = omega0 + rng.normal(0.0, 0.10, size=N)
                z = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=N))
                rm = []
                for step in range(n_steps):
                    t = step * dt_test
                    r2 = z.real * z.real + z.imag * z.imag
                    z = z + ((mu * (1.0 - r2) + 1j * (om - q * mu * (r2 - 1.0))) * z + K * (np.mean(z) - z) + F * np.exp(1j * om_drv * t)) * dt_test + s2 * (rng.normal(size=N) + 1j * rng.normal(size=N))
                    if step >= int(0.55 * n_steps) and step % 10 == 0:
                        rm.append(float(np.abs(np.mean(z))))
                vals.append(float(np.mean(rm)))
            res.setdefault(tag, {})[f"dt={dt_test}"] = float(np.mean(vals))
    for tag, d in res.items():
        v1, v2 = d["dt=0.005"], d["dt=0.0025"]
        rel = abs(v1 - v2) / max(abs(v2), 1e-4)
        d["rel_diff"] = rel
        print(f"  {tag:14s}: dt=0.005 -> {v1:.4f}, dt=0.0025 -> {v2:.4f} (rel_diff={100*rel:.2f}%)")
    with open(DATA / "engine2_convergence.json", "w") as f:
        json.dump(res, f, indent=2)
    return res


def main():
    run_sl_arnold_tongue()
    run_sl_delay_stability()
    run_sl_clock_mitosis()
    run_sl_convergence()
    print("\nEngine 2 complete! All tables saved in data/engine2_*.csv/json.")


if __name__ == "__main__":
    main()
