#!/usr/bin/env python3
"""
Red-Team Attack #4: Independent From-Scratch Simulation Audit of CAND-003, CAND-004, CAND-005, CAND-008
Zero imports from Explorer scripts/. Pure independent NumPy/SciPy implementation with:
  - Attack 4A (CAND-005): Trivial sister-copying kill-test (R_loc vs R_loc_nonsister vs R_glob vs R_far, K=0 control,
                          random-phase daughter insertion, 2D lateral mixing, and 2x dt convergence)
  - Attack 4B (CAND-004): ReKu delay dead-zone vs stiffness-matched 2*ReKu, 2D continuous off-lattice Brownian
                          agents, and (intrinsic noise sigma_theta x mobility D_cell) phase diagram in Phase ABM & SL
  - Attack 4C (CAND-003): Unified Omega*tau_c = pi/2 - arctan(q + alpha) additive cancellation test (q + alpha = 0)
                          in 2D delayed sheared SL + ERIC, soft-mu amplitude-death boundary, and 2x dt convergence
  - Calibration (CAND-008): Monotonic uncoupled mitosis dephasing across T_M/T_0 and tau/T_0.
"""

import os
import json
import time
import numpy as np
from scipy import stats

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

OUT_DIR = "audit"
os.makedirs(OUT_DIR, exist_ok=True)


def order_param_glob(theta):
    return float(np.abs(np.mean(np.exp(1j * theta))))


def order_param_loc_1d(theta, periodic=False):
    if periodic:
        d = np.roll(theta, -1) - theta
    else:
        d = theta[1:] - theta[:-1]
    return float(np.mean(np.cos(d)))


def order_param_far_1d(theta, sep=5):
    return float(np.mean(np.cos(theta[sep:] - theta[:-sep])))


# =============================================================================
# ATTACK 4A: CAND-005 TRIVIAL SISTER-COPYING KILL-TEST & 2D LATERAL MIXING
# =============================================================================
def run_mitosis_1d_sim(
    N=60, K=1.5, omega0=2 * np.pi, tau=0.16, T_M=0.45,
    r_div_target=0.24, sigma_theta=0.25,
    mode="static_unc",  # static_unc, static_gated, clonal_unc, clonal_gated, randphase_gated
    dt=0.005, T_total=45.0, T_meas=15.0, seed=0
):
    """
    Completely independent 1D open-chain delayed phase oscillator with M-phase arrest.
    Tracks explicit `clone_id` per cell so we can cleanly separate sister-pair coherence
    from NON-SISTER neighbor coherence (`R_loc_nonsister`) and `R_glob` / `R_far`!
    """
    rng = np.random.default_rng(seed)
    n_steps = int(round(T_total / dt))
    meas_start = int(round((T_total - T_meas) / dt))
    delay_steps = max(1, int(round(tau / dt)))

    # Initial synchronized state + small perturbation (steady-state maintenance test)
    theta = rng.normal(0.0, 0.2, size=N)
    hist = np.tile(theta, (delay_steps + 1, 1))
    h_ptr = 0

    # Unique clone lineage IDs (initially all distinct: 0..N-1)
    # Track `last_sister_step` between adjacent indices (or store clone_id + div_age)
    clone_id = np.arange(N, dtype=np.int64)
    next_clone_id = N
    # Track pairwise recent-sister flag: cell_uid and parent_uid
    cell_uid = np.arange(N, dtype=np.int64)
    sister_uid = np.full(N, -1, dtype=np.int64)
    next_uid = N

    # M-phase arrest countdown timer per cell (>0 means in M-phase: dtheta/dt = 0)
    m_timer = np.zeros(N, dtype=float)
    # Gated divisions wait for preferred clock phase window |wrap(theta - phi_gate)| < width
    gated = mode in ("static_gated", "clonal_gated", "randphase_gated")
    clonal_insert = mode in ("clonal_unc", "clonal_gated", "randphase_gated")
    rand_daughter = (mode == "randphase_gated")

    # Rate-matching calibration: if gated, boost proposal rate when inside gate window so
    # realized divisions per cell per cycle strictly matches r_div_target!
    gate_half_width = np.pi / 4.0  # 25% of cycle -> 4x proposal boost inside gate!
    gate_frac = (2.0 * gate_half_width) / (2.0 * np.pi)
    p_base = r_div_target * dt  # per cell per step (since T0 = 1.0)
    p_gate = min(0.5, p_base / gate_frac)

    div_count = 0
    r_glob_list = []
    r_loc_all_list = []
    r_loc_nonsis_list = []
    r_far_list = []
    sis_edge_frac_list = []

    sqrt_dt = np.sqrt(dt)
    for step in range(n_steps):
        th_del = hist[h_ptr]  # theta(t - tau)

        # Open-chain nearest-neighbor delayed Kuramoto coupling
        coup = np.zeros(N, dtype=float)
        if K != 0.0:
            # Left neighbor (i-1 -> i)
            coup[1:] += np.sin(th_del[:-1] - theta[1:])
            # Right neighbor (i+1 -> i)
            coup[:-1] += np.sin(th_del[1:] - theta[:-1])
            deg = np.full(N, 2.0)
            deg[0] = deg[-1] = 1.0
            coup = K * coup / deg

        active = (m_timer <= 0.0)
        dth = np.where(active, (omega0 + coup) * dt + sigma_theta * sqrt_dt * rng.standard_normal(N), 0.0)
        theta = theta + dth

        # Update M-phase countdown & detect mitosis completion!
        was_in_m = (m_timer > 0.0)
        m_timer = np.maximum(0.0, m_timer - dt)
        finished_m = was_in_m & (m_timer <= 0.0)

        # Trigger new M-phase entries among active cells
        if gated:
            ph_wrap = np.angle(np.exp(1j * theta))
            in_gate = active & (np.abs(ph_wrap) <= gate_half_width)
            enter_m = in_gate & (rng.random(N) < p_gate)
        else:
            enter_m = active & (rng.random(N) < p_base)

        if np.any(enter_m):
            m_timer[enter_m] = T_M
            div_count += int(np.sum(enter_m))

        # Handle clonal daughter insertion when cells finish M-phase (keep tissue size N fixed by ejecting anterior end N-1)
        if clonal_insert and np.any(finished_m):
            idxs = np.flatnonzero(finished_m)
            # Process from right to left so indices remain valid
            for idx in idxs[::-1]:
                if idx >= N - 1:
                    continue
                # Shift cells [idx+1 .. N-2] -> [idx+2 .. N-1] (advection toward anterior end N-1)
                theta[idx + 2:] = theta[idx + 1:N - 1]
                hist[:, idx + 2:] = hist[:, idx + 1:N - 1]
                m_timer[idx + 2:] = m_timer[idx + 1:N - 1]
                clone_id[idx + 2:] = clone_id[idx + 1:N - 1]
                cell_uid[idx + 2:] = cell_uid[idx + 1:N - 1]
                sister_uid[idx + 2:] = sister_uid[idx + 1:N - 1]

                # Daughter at idx+1 inherits mother's phase (or random phase in control!)
                if rand_daughter:
                    d_ph = rng.uniform(-np.pi, np.pi)
                    theta[idx + 1] = d_ph
                    hist[:, idx + 1] = d_ph
                else:
                    theta[idx + 1] = theta[idx]
                    hist[:, idx + 1] = hist[:, idx]
                m_timer[idx + 1] = 0.0
                # Tag mother (idx) and daughter (idx+1) as exact sisters AND same clone!
                m_uid = cell_uid[idx]
                d_uid = next_uid
                next_uid += 1
                cell_uid[idx + 1] = d_uid
                sister_uid[idx] = d_uid
                sister_uid[idx + 1] = m_uid
                clone_id[idx + 1] = clone_id[idx]

        # Push updated theta into delay ring buffer
        hist[h_ptr] = theta
        h_ptr = (h_ptr + 1) % (delay_steps + 1)

        if step >= meas_start and (step % 10 == 0):
            r_glob_list.append(order_param_glob(theta))
            d_adj = np.cos(theta[1:] - theta[:-1])
            r_loc_all_list.append(float(np.mean(d_adj)))
            # Identify edges that are direct sisters OR same clone!
            is_sister_edge = (sister_uid[:-1] == cell_uid[1:]) | (clone_id[:-1] == clone_id[1:])
            sis_edge_frac_list.append(float(np.mean(is_sister_edge)))
            nonsis = ~is_sister_edge
            if np.any(nonsis):
                r_loc_nonsis_list.append(float(np.mean(d_adj[nonsis])))
            r_far_list.append(order_param_far_1d(theta, sep=6))

    r_div_realized = div_count / (N * T_total)
    return {
        "r_div_realized": float(r_div_realized),
        "R_glob": float(np.mean(r_glob_list)),
        "R_loc_all": float(np.mean(r_loc_all_list)),
        "R_loc_nonsister": float(np.mean(r_loc_nonsis_list)) if r_loc_nonsis_list else np.nan,
        "R_far_sep6": float(np.mean(r_far_list)),
        "clonal_edge_frac": float(np.mean(sis_edge_frac_list)),
    }


def run_mitosis_2d_mixing_sim(
    L=14, K=1.5, omega0=2 * np.pi, tau=0.16, T_M=0.45,
    r_div_target=0.24, sigma_theta=0.25, r_swap=0.0,
    mode="static_unc", dt=0.005, T_total=35.0, T_meas=12.0, seed=0
):
    """
    2D (L x L) tissue with anterior-posterior clonal insertion along x-axis + lateral cell mixing swaps (r_swap)!
    Tests whether clonal-advection-gating synergy survives 2D lateral cell mixing!
    """
    rng = np.random.default_rng(seed)
    N = L * L
    n_steps = int(round(T_total / dt))
    meas_start = int(round((T_total - T_meas) / dt))
    delay_steps = max(1, int(round(tau / dt)))

    theta = rng.normal(0.0, 0.2, size=(L, L))
    hist = np.tile(theta, (delay_steps + 1, 1, 1))
    h_ptr = 0
    clone_id = np.arange(N, dtype=np.int64).reshape(L, L)
    m_timer = np.zeros((L, L), dtype=float)

    gated = mode in ("static_gated", "clonal_gated")
    clonal_insert = mode in ("clonal_unc", "clonal_gated")
    gate_hw = np.pi / 4.0
    p_base = r_div_target * dt
    p_gate = min(0.5, p_base / (2.0 * gate_hw / (2.0 * np.pi)))
    sqrt_dt = np.sqrt(dt)

    r_glob_l, r_loc_l, r_nonsis_l = [], [], []
    div_count = 0

    for step in range(n_steps):
        th_del = hist[h_ptr]
        # 4-neighbor open-x, periodic-y lattice
        coup = np.zeros((L, L), dtype=float)
        deg = np.zeros((L, L), dtype=float)
        # x neighbors (open AP axis)
        coup[1:, :] += np.sin(th_del[:-1, :] - theta[1:, :])
        deg[1:, :] += 1.0
        coup[:-1, :] += np.sin(th_del[1:, :] - theta[:-1, :])
        deg[:-1, :] += 1.0
        # y neighbors (periodic ML axis)
        coup += np.sin(np.roll(th_del, 1, axis=1) - theta) + np.sin(np.roll(th_del, -1, axis=1) - theta)
        deg += 2.0
        coup = K * coup / deg

        active = (m_timer <= 0.0)
        theta = theta + np.where(active, (omega0 + coup) * dt + sigma_theta * sqrt_dt * rng.standard_normal((L, L)), 0.0)

        was_in_m = (m_timer > 0.0)
        m_timer = np.maximum(0.0, m_timer - dt)
        finished_m = was_in_m & (m_timer <= 0.0)

        if gated:
            in_gate = active & (np.abs(np.angle(np.exp(1j * theta))) <= gate_hw)
            enter_m = in_gate & (rng.random((L, L)) < p_gate)
        else:
            enter_m = active & (rng.random((L, L)) < p_base)
        if np.any(enter_m):
            m_timer[enter_m] = T_M
            div_count += int(np.sum(enter_m))

        # Clonal insertion pushes row x+1..L-1 anteriorly in column y
        if clonal_insert and np.any(finished_m):
            xs, ys = np.nonzero(finished_m)
            order = np.argsort(-xs)
            for idx in order:
                x, y = int(xs[idx]), int(ys[idx])
                if x >= L - 1:
                    continue
                theta[x + 2:, y] = theta[x + 1:L - 1, y]
                hist[:, x + 2:, y] = hist[:, x + 1:L - 1, y]
                m_timer[x + 2:, y] = m_timer[x + 1:L - 1, y]
                clone_id[x + 2:, y] = clone_id[x + 1:L - 1, y]
                theta[x + 1, y] = theta[x, y]
                hist[:, x + 1, y] = hist[:, x, y]
                m_timer[x + 1, y] = 0.0
                clone_id[x + 1, y] = clone_id[x, y]

        # Lateral/isotropic cell mixing swaps (Poisson expected n_swaps = r_swap * N * dt / 2)
        if r_swap > 0.0:
            n_sw = rng.poisson(r_swap * N * dt * 0.5)
            for _ in range(n_sw):
                x = int(rng.integers(0, L))
                y = int(rng.integers(0, L))
                if rng.random() < 0.5:
                    x2, y2 = x, (y + 1) % L
                else:
                    x2, y2 = min(L - 1, x + 1), y
                if (x, y) != (x2, y2):
                    theta[x, y], theta[x2, y2] = theta[x2, y2], theta[x, y]
                    tmp = hist[:, x, y].copy()
                    hist[:, x, y] = hist[:, x2, y2]
                    hist[:, x2, y2] = tmp
                    m_timer[x, y], m_timer[x2, y2] = m_timer[x2, y2], m_timer[x, y]
                    clone_id[x, y], clone_id[x2, y2] = clone_id[x2, y2], clone_id[x, y]

        hist[h_ptr] = theta
        h_ptr = (h_ptr + 1) % (delay_steps + 1)

        if step >= meas_start and (step % 10 == 0):
            r_glob_l.append(float(np.abs(np.mean(np.exp(1j * theta)))))
            dx = np.cos(theta[1:, :] - theta[:-1, :])
            dy = np.cos(np.roll(theta, -1, axis=1) - theta)
            r_loc_l.append(float(0.5 * (np.mean(dx) + np.mean(dy))))
            nx_mask = (clone_id[1:, :] != clone_id[:-1, :])
            ny_mask = (np.roll(clone_id, -1, axis=1) != clone_id)
            vals = np.concatenate([dx[nx_mask], dy[ny_mask]])
            if len(vals):
                r_nonsis_l.append(float(np.mean(vals)))

    return {
        "r_div_realized": float(div_count / (N * T_total)),
        "R_glob": float(np.mean(r_glob_l)),
        "R_loc_all": float(np.mean(r_loc_l)),
        "R_loc_nonsister": float(np.mean(r_nonsis_l)) if r_nonsis_l else np.nan,
    }


# =============================================================================
# ATTACK 4B: CAND-004 ReKu DEAD-ZONE & (NOISE sigma_theta x MOBILITY D_cell)
# =============================================================================
def run_offlattice_2d_reku_sim(
    N=100, Lbox=10.0, r_c=1.9, K=2.0, omega0=2 * np.pi, tau=0.08,
    D_cell=0.0, sigma_theta=0.25, kernel="reku",
    sl_mode=False, mu=2.0, q_shear=0.0,
    dt=0.005, T_total=25.0, T_meas=8.0, seed=0
):
    """
    Independent continuous 2D periodic box off-lattice Brownian mobile agents (zero lattice!).
    Tests Kuramoto, ReKu, stiffness-matched 2*ReKu in BOTH Phase ABM and Finite-Amplitude Stuart-Landau!
    """
    rng = np.random.default_rng(seed)
    n_steps = int(round(T_total / dt))
    meas_start = int(round((T_total - T_meas) / dt))
    delay_steps = max(1, int(round(tau / dt)))

    pos = rng.uniform(0.0, Lbox, size=(N, 2))
    # Random initial phases (full disorder -> tests synchronization from scratch!)
    theta = rng.uniform(-np.pi, np.pi, size=N)
    z = np.exp(1j * theta).astype(np.complex128)

    if sl_mode:
        hist_z = np.tile(z, (delay_steps + 1, 1))
    else:
        hist_th = np.tile(theta, (delay_steps + 1, 1))
    h_ptr = 0

    sqrt_dt = np.sqrt(dt)
    sqrt_2Ddt = np.sqrt(2.0 * D_cell * dt)
    r_glob_list = []
    amp_list = []

    # Recompute neighbor matrix every step if mobile, once if static
    def get_neighbors(p):
        diff = p[:, None, :] - p[None, :, :]
        diff -= Lbox * np.round(diff / Lbox)
        dist2 = np.sum(diff * diff, axis=-1)
        adj = (dist2 <= r_c * r_c) & (dist2 > 0.0)
        return adj

    adj = get_neighbors(pos)
    for step in range(n_steps):
        if D_cell > 0.0:
            pos = (pos + sqrt_2Ddt * rng.standard_normal((N, 2))) % Lbox
            if step % 2 == 0:
                adj = get_neighbors(pos)

        deg = np.maximum(1.0, np.sum(adj, axis=1))

        if not sl_mode:
            th_del = hist_th[h_ptr]
            dphi = th_del[None, :] - theta[:, None]  # j(t-tau) - i(t)
            if kernel == "kuramoto":
                H = np.sin(dphi)
            elif kernel == "reku":
                H = np.maximum(0.0, np.sin(dphi))
            elif kernel == "reku2x":
                H = 2.0 * np.maximum(0.0, np.sin(dphi))
            else:
                raise ValueError(kernel)
            coup = K * np.sum(adj * H, axis=1) / deg
            theta = theta + (omega0 + coup) * dt + sigma_theta * sqrt_dt * rng.standard_normal(N)
            hist_th[h_ptr] = theta
        else:
            z_del = hist_z[h_ptr]
            r2 = np.abs(z) ** 2
            # Intrinsic SL drift
            drift = (mu * (1.0 - r2) + 1j * (omega0 - q_shear * mu * (r2 - 1.0))) * z
            if kernel == "kuramoto":
                # Reciprocal linear diffusive coupling z_j(t-tau) - z_i
                coup_z = K * (np.sum(adj * z_del[None, :], axis=1) / deg - z)
            elif kernel in ("reku", "reku2x"):
                # Phase-rectified SL coupling: active only when sin(arg(z_j(t-tau)) - arg(z_i)) > 0
                ph_i = np.angle(z)
                ph_j = np.angle(z_del)
                s = np.sin(ph_j[None, :] - ph_i[:, None])
                mult = 2.0 if kernel == "reku2x" else 1.0
                mask = (s > 0.0).astype(float)
                # Rectified diffusive coupling projected onto active ahead neighbors
                coup_z = mult * K * np.sum(adj * mask * (z_del[None, :] - z[:, None]), axis=1) / deg
            noise = (sigma_theta / np.sqrt(2.0)) * sqrt_dt * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
            z = z + (drift + coup_z) * dt + noise
            # Check for numerical blowup without silent clipping
            if np.any(np.abs(z) > 10.0) or not np.all(np.isfinite(z)):
                return {"R_glob": np.nan, "mean_amp": np.nan, "blew_up": True}
            hist_z[h_ptr] = z

        h_ptr = (h_ptr + 1) % (delay_steps + 1)

        if step >= meas_start and (step % 10 == 0):
            if not sl_mode:
                r_glob_list.append(order_param_glob(theta))
            else:
                r_glob_list.append(order_param_glob(np.angle(z)))
                amp_list.append(float(np.mean(np.abs(z))))

    return {
        "R_glob": float(np.mean(r_glob_list)),
        "mean_amp": float(np.mean(amp_list)) if amp_list else 1.0,
        "blew_up": False,
    }


# =============================================================================
# ATTACK 4C: CAND-003 UNIFIED DELAY COMPRESSION (q + alpha CANCELLATION TEST!)
# =============================================================================
def run_2d_sl_eric_delay(
    L=12, K=1.5, omega0=2 * np.pi, tau=0.16, mu=3.0, q_shear=0.0, alpha_eric=0.0,
    sigma_eta=0.15, dt=0.005, T_total=30.0, T_meas=10.0, seed=0
):
    """
    2D periodic lattice of delayed sheared Stuart-Landau oscillators with OPTIONAL explicit
    biharmonic ERIC coupling alpha_eric (so we can test q and alpha SIMULTANEOUSLY, including q + alpha = 0 cancellation!).
    In weak-coupling polar expansion around |z|=1:
      linear_diff + i*alpha*(1 - Re(z_j*conj(z_i)/(|z_j||z_i|)))*z_i
    gives phase coupling: K * [sin(dphi) + (q + alpha)*(1 - cos(dphi))] -> stability boundary pi/2 - arctan(q + alpha)!
    """
    rng = np.random.default_rng(seed)
    n_steps = int(round(T_total / dt))
    meas_start = int(round((T_total - T_meas) / dt))
    delay_steps = max(1, int(round(tau / dt)))

    # Perturbed synchronized IC (stability test!)
    th0 = rng.normal(0.0, 0.35, size=(L, L))
    z = np.exp(1j * th0).astype(np.complex128)
    hist_z = np.tile(z, (delay_steps + 1, 1, 1))
    h_ptr = 0
    sqrt_dt = np.sqrt(dt)

    r_list, amp_list, om_list = [], [], []
    prev_mean_ph = None

    for step in range(n_steps):
        zd = hist_z[h_ptr]
        # 4 nearest neighbors on periodic 2D lattice
        nbs = [
            np.roll(zd, 1, axis=0), np.roll(zd, -1, axis=0),
            np.roll(zd, 1, axis=1), np.roll(zd, -1, axis=1),
        ]
        # Reciprocal linear diffusive coupling: 0.25 * sum(z_nb - z)
        z_nb_mean = 0.25 * (nbs[0] + nbs[1] + nbs[2] + nbs[3])
        coup = K * (z_nb_mean - z)

        # Explicit biharmonic ERIC phase-asymmetry term: i * K * alpha * (1/4) * sum(1 - cos(dphi)) * z
        if alpha_eric != 0.0:
            ph_i = np.angle(z)
            eric_term = np.zeros((L, L), dtype=float)
            for nb in nbs:
                eric_term += (1.0 - np.cos(np.angle(nb) - ph_i))
            coup = coup + 1j * K * alpha_eric * (0.25 * eric_term) * z

        r2 = np.abs(z) ** 2
        drift = (mu * (1.0 - r2) + 1j * (omega0 - q_shear * mu * (r2 - 1.0))) * z
        noise = (sigma_eta / np.sqrt(2.0)) * sqrt_dt * (rng.standard_normal((L, L)) + 1j * rng.standard_normal((L, L)))
        z = z + (drift + coup) * dt + noise

        if np.any(np.abs(z) > 10.0) or not np.all(np.isfinite(z)):
            return {"R_glob": np.nan, "mean_amp": np.nan, "Omega_eff": np.nan, "blew_up": True}

        hist_z[h_ptr] = z
        h_ptr = (h_ptr + 1) % (delay_steps + 1)

        if step >= meas_start and (step % 10 == 0):
            zm = np.mean(np.exp(1j * np.angle(z)))
            r_list.append(float(np.abs(zm)))
            amp_list.append(float(np.mean(np.abs(z))))
            cur_ph = float(np.angle(zm))
            if prev_mean_ph is not None:
                dph = np.angle(np.exp(1j * (cur_ph - prev_mean_ph)))
                if dph < 0:
                    dph += 2 * np.pi
                om_list.append(dph / (10 * dt))
            prev_mean_ph = cur_ph

    return {
        "R_glob": float(np.mean(r_list)),
        "mean_amp": float(np.mean(amp_list)),
        "Omega_eff": float(np.median(om_list)) if om_list else np.nan,
        "blew_up": False,
    }


def main():
    t0 = time.time()
    results = {}

    # =========================================================================
    # EXECUTE ATTACK 4A: CAND-005 SISTER-COPYING KILL-TEST + 2D MIXING + CAND-008
    # =========================================================================
    print("=" * 85)
    print("ATTACK 4A: CAND-005 TRIVIAL SISTER-COPYING ARTIFACT KILL-TEST & 2D LATERAL MIXING")
    print("=" * 85)

    modes_1d = [
        ("static_unc_K1.5", 1.5, "static_unc"),
        ("static_gated_K1.5", 1.5, "static_gated"),
        ("clonal_unc_K1.5", 1.5, "clonal_unc"),
        ("clonal_gated_K1.5", 1.5, "clonal_gated"),
        ("randphase_gated_K1.5", 1.5, "randphase_gated"),
        ("clonal_unc_K0_UNCOUPLED", 0.0, "clonal_unc"),
        ("clonal_gated_K0_UNCOUPLED", 0.0, "clonal_gated"),
    ]
    res_4a_1d = {}
    for label, Kval, mode in modes_1d:
        runs = [run_mitosis_1d_sim(K=Kval, tau=0.16, T_M=0.45, r_div_target=0.24, mode=mode, dt=0.005, seed=100 + s)
                for s in range(8)]
        rec = {
            "n_seeds": 8,
            "r_div": float(np.mean([r["r_div_realized"] for r in runs])),
            "R_glob_mean": float(np.mean([r["R_glob"] for r in runs])),
            "R_glob_sd": float(np.std([r["R_glob"] for r in runs])),
            "R_loc_all_mean": float(np.mean([r["R_loc_all"] for r in runs])),
            "R_loc_nonsis_mean": float(np.nanmean([r["R_loc_nonsister"] for r in runs])),
            "R_far_mean": float(np.mean([r["R_far_sep6"] for r in runs])),
            "clonal_edge_frac": float(np.mean([r["clonal_edge_frac"] for r in runs])),
            "R_glob_seeds": [r["R_glob"] for r in runs],
            "R_loc_nonsis_seeds": [r["R_loc_nonsister"] for r in runs],
        }
        res_4a_1d[label] = rec
        print(f"  {label:26s} | r_div={rec['r_div']:.3f} | R_glob={rec['R_glob_mean']:.3f}+-{rec['R_glob_sd']:.3f} | "
              f"R_loc_all={rec['R_loc_all_mean']:.3f} | R_loc_NONSIS={rec['R_loc_nonsis_mean']:.3f} | "
              f"R_far(d=6)={rec['R_far_mean']:.3f} | clonal_edges={rec['clonal_edge_frac']*100:4.1f}%")

    # Statistical comparisons for 4A 1D
    u_static_gate = stats.mannwhitneyu(res_4a_1d["static_gated_K1.5"]["R_glob_seeds"], res_4a_1d["static_unc_K1.5"]["R_glob_seeds"])
    u_clonal_vs_static = stats.mannwhitneyu(res_4a_1d["clonal_unc_K1.5"]["R_glob_seeds"], res_4a_1d["static_unc_K1.5"]["R_glob_seeds"])
    u_gated_vs_unc_clonal_glob = stats.mannwhitneyu(res_4a_1d["clonal_gated_K1.5"]["R_glob_seeds"], res_4a_1d["clonal_unc_K1.5"]["R_glob_seeds"])
    u_gated_vs_unc_clonal_ns = stats.mannwhitneyu(res_4a_1d["clonal_gated_K1.5"]["R_loc_nonsis_seeds"], res_4a_1d["clonal_unc_K1.5"]["R_loc_nonsis_seeds"])
    print(f"  -> Static gated vs unc R_glob p={u_static_gate.pvalue:.4g}")
    print(f"  -> Clonal unc vs static unc R_glob p={u_clonal_vs_static.pvalue:.4g}")
    print(f"  -> Clonal gated vs clonal unc: R_glob p={u_gated_vs_unc_clonal_glob.pvalue:.4g}, R_loc_NONSISTER p={u_gated_vs_unc_clonal_ns.pvalue:.4g}")

    # 2x dt convergence check on clonal_gated_K1.5
    runs_dt2 = [run_mitosis_1d_sim(K=1.5, tau=0.16, T_M=0.45, r_div_target=0.24, mode="clonal_gated", dt=0.0025, seed=100 + s)
                for s in range(4)]
    dt_coarse = float(np.mean(res_4a_1d["clonal_gated_K1.5"]["R_glob_seeds"][:4]))
    dt_fine = float(np.mean([r["R_glob"] for r in runs_dt2]))
    rel_dt_4a = abs(dt_fine - dt_coarse) / max(dt_fine, 1e-9)
    print(f"  -> 2x dt convergence (clonal_gated R_glob): dt=0.005={dt_coarse:.4f} vs dt=0.0025={dt_fine:.4f} (rel diff={rel_dt_4a*100:.2f}%)")

    # 2D Lateral Cell Mixing Stress Test on CAND-005!
    print("\n--- 2D (14x14) Clonal-Advection + Gating Under Lateral Cell Mixing (r_swap = 0, 1.0, 4.0) ---")
    res_4a_2d = {}
    for r_sw in [0.0, 1.0, 4.0]:
        for mode in ["static_unc", "static_gated", "clonal_unc", "clonal_gated"]:
            runs = [run_mitosis_2d_mixing_sim(L=14, tau=0.16, T_M=0.45, r_swap=r_sw, mode=mode, seed=200 + s) for s in range(6)]
            key = f"swap{r_sw}_{mode}"
            rec = {
                "r_div": float(np.mean([r["r_div_realized"] for r in runs])),
                "R_glob": float(np.mean([r["R_glob"] for r in runs])),
                "R_loc_all": float(np.mean([r["R_loc_all"] for r in runs])),
                "R_loc_nonsis": float(np.nanmean([r["R_loc_nonsister"] for r in runs])),
                "R_glob_seeds": [r["R_glob"] for r in runs],
            }
            res_4a_2d[key] = rec
            print(f"  r_swap={r_sw:3.1f} {mode:14s} | r_div={rec['r_div']:.3f} | R_glob={rec['R_glob']:.3f} | "
                  f"R_loc_all={rec['R_loc_all']:.3f} | R_loc_NONSIS={rec['R_loc_nonsis']:.3f}")

    # Calibration CAND-008: Uncoupled mitosis across species T_M/T_0 (0.08 human, 0.13 mouse, 0.48 zebrafish) & tau
    print("\n--- CAND-008 Calibration & Species T_M/T_0 Sweep (static_unc, 1D N=60, n=6 seeds) ---")
    res_cal8 = {}
    for tm in [0.08, 0.13, 0.25, 0.48]:
        for tau_v in [0.0, 0.16]:
            runs = [run_mitosis_1d_sim(K=1.5, tau=tau_v, T_M=tm, r_div_target=0.24, mode="static_unc", seed=300 + s) for s in range(6)]
            key = f"TM{tm:.2f}_tau{tau_v:.2f}"
            res_cal8[key] = {
                "R_glob": float(np.mean([r["R_glob"] for r in runs])),
                "R_loc": float(np.mean([r["R_loc_all"] for r in runs])),
            }
            print(f"  T_M={tm:.2f}, tau={tau_v:.2f}: R_glob={res_cal8[key]['R_glob']:.3f}, R_loc={res_cal8[key]['R_loc']:.3f}")

    results["attack4a_cand005_1d"] = res_4a_1d
    results["attack4a_cand005_2d_mixing"] = res_4a_2d
    results["attack4a_dt_conv_rel"] = float(rel_dt_4a)
    results["attack4a_cal_cand008"] = res_cal8

    # =========================================================================
    # EXECUTE ATTACK 4B: CAND-004 ReKu DEAD-ZONE & (NOISE x MOBILITY) SURFACE
    # =========================================================================
    print("\n" + "=" * 85)
    print("ATTACK 4B: CAND-004 ReKu DELAY DEAD-ZONE, 2*ReKu STIFFNESS MATCH & (NOISE x MOBILITY)")
    print("=" * 85)

    res_4b_offlat = {}
    # 1. Off-lattice 2D Brownian agents: Kuramoto vs ReKu vs 2*ReKu across tau and D_cell (Phase ABM)
    print("--- 2D Off-Lattice Brownian Agents (N=100, sigma_theta=0.25, n=6 seeds): Kuramoto vs ReKu vs 2*ReKu ---")
    for tau_v in [0.0, 0.05, 0.08]:
        for D_v in [0.0, 1.5]:
            for kern in ["kuramoto", "reku", "reku2x"]:
                runs = [run_offlattice_2d_reku_sim(N=100, tau=tau_v, D_cell=D_v, sigma_theta=0.25, kernel=kern, sl_mode=False, seed=400 + s)
                        for s in range(6)]
                key = f"phase_tau{tau_v:.2f}_D{D_v:.1f}_{kern}"
                vals = [r["R_glob"] for r in runs]
                res_4b_offlat[key] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals)), "seeds": vals}
                print(f"  Phase tau={tau_v:.2f} D={D_v:3.1f} {kern:9s}: R_glob = {np.mean(vals):.3f} +- {np.std(vals):.3f}")

    # 2. KILL-TEST: Does INTRINSIC NOISE sigma_theta alone (D_cell=0) rescue ReKu dead zone, OR does mobility D_cell uniquely rescue?
    # Test in BOTH Phase ABM and Finite-Amplitude Stuart-Landau at tau=0.08!
    print("\n--- KILL-TEST: (Intrinsic Phase Noise sigma_theta x Mobility D_cell) Phase Diagram at tau=0.08 ---")
    res_4b_noise_vs_mob = {}
    for sl_flag, tag in [(False, "PhaseABM"), (True, "StuartLandau")]:
        print(f"  [{tag} at tau=0.08, N=80, n=5 seeds]:")
        for sig in [0.05, 0.25, 0.60, 1.10]:
            row_parts = []
            for D_v in [0.0, 1.5]:
                for kern in ["kuramoto", "reku", "reku2x"]:
                    runs = [run_offlattice_2d_reku_sim(N=80, tau=0.08, D_cell=D_v, sigma_theta=sig, kernel=kern, sl_mode=sl_flag, seed=500 + s)
                            for s in range(5)]
                    m = float(np.nanmean([r["R_glob"] for r in runs]))
                    res_4b_noise_vs_mob[f"{tag}_sig{sig:.2f}_D{D_v:.1f}_{kern}"] = m
                    row_parts.append(f"D={D_v:.1f} {kern}={m:.3f}")
            print(f"    sigma={sig:.2f}: " + " | ".join(row_parts))

    # 2x dt convergence check for off-lattice ReKu mobile delayed
    r_c = [run_offlattice_2d_reku_sim(N=100, tau=0.08, D_cell=1.5, sigma_theta=0.25, kernel="reku", dt=0.005, seed=400 + s)["R_glob"] for s in range(4)]
    r_f = [run_offlattice_2d_reku_sim(N=100, tau=0.08, D_cell=1.5, sigma_theta=0.25, kernel="reku", dt=0.0025, seed=400 + s)["R_glob"] for s in range(4)]
    rel_dt_4b = abs(np.mean(r_f) - np.mean(r_c)) / max(np.mean(r_f), 1e-9)
    print(f"  -> 2x dt convergence (off-lattice ReKu tau=0.08 D=1.5): dt=0.005={np.mean(r_c):.4f} vs dt=0.0025={np.mean(r_f):.4f} (rel diff={rel_dt_4b*100:.2f}%)")

    results["attack4b_cand004_offlattice"] = res_4b_offlat
    results["attack4b_cand004_noise_vs_mobility"] = res_4b_noise_vs_mob
    results["attack4b_dt_conv_rel"] = float(rel_dt_4b)

    # =========================================================================
    # EXECUTE ATTACK 4C: CAND-003 UNIFIED (q + alpha) CANCELLATION & SOFT-mu BOUNDARY
    # =========================================================================
    print("\n" + "=" * 85)
    print("ATTACK 4C: CAND-003 UNIFIED DELAY COMPRESSION pi/2 - arctan(q + alpha) CANCELLATION TEST")
    print("=" * 85)

    res_4c = {}
    # Test 2D 12x12 lattice at stiff mu=4.0 across (q, alpha) pairs including MUTUAL CANCELLATION (+0.6, -0.6)!
    combos = [
        ("q0.0_a0.0", 0.0, 0.0),
        ("q+0.6_a0.0", +0.6, 0.0),
        ("q0.0_a+0.6", 0.0, +0.6),
        ("q+0.6_a+0.6", +0.6, +0.6),
        ("q+0.6_a-0.6_CANCEL", +0.6, -0.6),
        ("q-0.6_a+0.6_CANCEL", -0.6, +0.6),
        ("q-0.6_a0.0", -0.6, 0.0),
        ("q0.0_a-0.6", 0.0, -0.6),
    ]
    print("--- Stiff Stuart-Landau (mu=4.0, 2D 12x12, K=1.5, n=5 seeds) ---")
    for label, qv, av in combos:
        # Predicted critical tau/T_0 (bare omega0): (pi/2 - arctan(q+a)) / (2*pi)
        tau_c_bare = (0.5 * np.pi - np.arctan(qv + av)) / (2.0 * np.pi)
        parts = []
        res_4c[label] = {"q": qv, "alpha": av, "q_plus_a": qv + av, "tau_c_bare": float(tau_c_bare), "regimes": {}}
        for tau_v in [0.10, 0.16, 0.22, 0.28]:
            runs = [run_2d_sl_eric_delay(L=12, tau=tau_v, mu=4.0, q_shear=qv, alpha_eric=av, dt=0.005, seed=600 + s) for s in range(5)]
            rm = float(np.nanmean([r["R_glob"] for r in runs]))
            am = float(np.nanmean([r["mean_amp"] for r in runs]))
            om = float(np.nanmean([r["Omega_eff"] for r in runs]))
            m_delay = float(np.cos(om * tau_v + np.arctan(qv + av))) if np.isfinite(om) else np.nan
            res_4c[label]["regimes"][f"tau{tau_v:.2f}"] = {"R_glob": rm, "mean_amp": am, "Omega_eff": om, "M_delay": m_delay,
                                                           "seeds": [r["R_glob"] for r in runs]}
            parts.append(f"t={tau_v:.2f}:R={rm:.3f}(|z|={am:.2f})")
        print(f"  {label:20s} [q+a={qv+av:+.1f}, tc_bare={tau_c_bare:.3f}]: " + " | ".join(parts))

    # Soft-mu failure boundary test (oscillation death!)
    print("\n--- Soft-mu Amplitude-Death Boundary Test (tau=0.16, 2D 12x12, K=1.5, n=4 seeds) ---")
    res_4c_soft = {}
    for mu_v in [0.5, 1.0, 2.0, 4.0]:
        parts = []
        for qv in [0.0, +0.6, +1.0]:
            runs = [run_2d_sl_eric_delay(L=12, tau=0.16, mu=mu_v, q_shear=qv, alpha_eric=0.0, dt=0.005, seed=700 + s) for s in range(4)]
            rm = float(np.nanmean([r["R_glob"] for r in runs]))
            am = float(np.nanmean([r["mean_amp"] for r in runs]))
            res_4c_soft[f"mu{mu_v:.1f}_q{qv:+.1f}"] = {"R_glob": rm, "mean_amp": am}
            parts.append(f"q={qv:+.1f}:R={rm:.3f}(|z|={am:.2f})")
        print(f"  mu={mu_v:.1f}: " + " | ".join(parts))

    # 2x dt convergence for 4C
    rc_4c = [run_2d_sl_eric_delay(L=12, tau=0.16, mu=4.0, q_shear=+0.6, alpha_eric=-0.6, dt=0.005, seed=600 + s)["R_glob"] for s in range(4)]
    rf_4c = [run_2d_sl_eric_delay(L=12, tau=0.16, mu=4.0, q_shear=+0.6, alpha_eric=-0.6, dt=0.0025, seed=600 + s)["R_glob"] for s in range(4)]
    rel_dt_4c = abs(np.mean(rf_4c) - np.mean(rc_4c)) / max(np.mean(rf_4c), 1e-9)
    print(f"  -> 2x dt convergence (2D SL cancellation q=+0.6,a=-0.6 tau=0.16): dt=0.005={np.mean(rc_4c):.4f} vs dt=0.0025={np.mean(rf_4c):.4f} (rel diff={rel_dt_4c*100:.2f}%)")

    # Compute M_delay collapse across all 32 regimes of 4C
    m_vals, r_vals, naive_vals = [], [], []
    for label, entry in res_4c.items():
        for tk, rv in entry["regimes"].items():
            tau_v = float(tk.replace("tau", ""))
            if np.isfinite(rv["M_delay"]) and np.isfinite(rv["R_glob"]):
                m_vals.append(rv["M_delay"])
                r_vals.append(rv["R_glob"])
                naive_vals.append(float(np.cos(rv["Omega_eff"] * tau_v)))
    rho_m = stats.spearmanr(m_vals, r_vals)
    rho_naive = stats.spearmanr(naive_vals, r_vals)
    print(f"  -> Independent 2D (q, alpha) M_delay collapse (N={len(r_vals)} regimes): "
          f"M_delay rho={rho_m.statistic:+.4f} (p={rho_m.pvalue:.3g}) vs naive cos(Omega*tau) rho={rho_naive.statistic:+.4f} (p={rho_naive.pvalue:.3g})")

    results["attack4c_cand003_cancellation"] = res_4c
    results["attack4c_cand003_soft_mu"] = res_4c_soft
    results["attack4c_dt_conv_rel"] = float(rel_dt_4c)
    results["attack4c_Mdelay_collapse"] = {
        "N": len(r_vals), "rho_Mdelay": float(rho_m.statistic), "p_Mdelay": float(rho_m.pvalue),
        "rho_naive": float(rho_naive.statistic), "p_naive": float(rho_naive.pvalue),
    }

    with open(os.path.join(OUT_DIR, "attack4_sims_summary.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nCompleted Attack #4 independent simulation suite in {time.time() - t0:.1f}s -> {OUT_DIR}/attack4_sims_summary.json")


if __name__ == "__main__":
    main()
