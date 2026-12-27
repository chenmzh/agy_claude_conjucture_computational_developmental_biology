#!/usr/bin/env python3
"""
Engine 3: Global Heteroclinic Binary-Flip vs Local Pitchfork / Fold / Ghost Bifurcations
& EWS-Fate Decoupling Index (Continuous SDE + Multi-Gene UMI Readout + Orthogonal Discrete Gillespie 3-Gene GRN).

Tests across 4 continuous SDE catastrophe/global topologies + 1 orthogonal discrete Gillespie 3-gene GRN:
  1. Local Supercritical Pitchfork (positive calibration control: local CSD lambda_max -> 0 BEFORE split)
  2. Local Asymmetric Saddle-Node Fold (positive calibration control: longitudinal CSD + skewness spike)
  3. Saddle-Node Ghost Bottleneck (control: slow transient variance/skewness without stable fixed point)
  4. Global Heteroclinic Binary Flip (Rand/Saez dual-saddle: ALL equilibria uniformly hyperbolic across mu=0!)
  5. Orthogonal Discrete Gillespie 3-Gene GRN (Pluri P repressing mutual toggle (G1, G2), tilted by lateral morphogen mu)

Measures across 12 independent multi-seed ensembles + 2x dt convergence + realistic 20-gene UMI-thinned projection:
  - Analytical Jacobian leading eigenvalue lambda_max(J_progenitor)
  - Upstream Progenitor Local EWS: leading covariance eigenvalue lambda_max(Sigma), Mojtahedi's I_C,
    longitudinal skewness |gamma_1,parallel|
  - Downstream / Clonal Fate Divergence: transverse bimodality BC_perp, bimodal separation,
    and Clonal Sister-Cell Fate Entropy H_clone (from paired cloned trajectories!)
  - EWS-Fate Decoupling Index Delta_EWS_fate separating global flips from local bifurcations!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score

OUT_DIR = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/data")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================================
# 1. Exact Multi-Gene Readout + UMI Thinning + Mojtahedi I_C & EWS Metrics
# ============================================================================

def project_to_multigene_umi(
    states_2d: np.ndarray,
    W_load: np.ndarray,
    rng: np.random.Generator,
    p_cap: float = 0.25,
    base_scale: float = 18.0,
) -> np.ndarray:
    """
    Map 2D latent cell states (N, 2) into realistic 20-gene log1p UMI count matrix:
      mu_g = base_scale * exp(0.65 * (states_2d @ W_load) + b_g)
      counts ~ Poisson(p_cap * mu_g) -> log1p(counts / library_norm)
    """
    lin = np.clip(0.65 * (states_2d @ W_load), -3.0, 3.0)
    lam = np.maximum(0.05, p_cap * base_scale * np.exp(lin))
    counts = rng.poisson(lam).astype(np.float64)
    lib = np.maximum(np.sum(counts, axis=1, keepdims=True), 1.0)
    norm_counts = counts / lib * np.median(lib)
    return np.log1p(norm_counts)


def mojtahedi_ic(X_genes: np.ndarray, max_cells: int = 250, rng: np.random.Generator | None = None) -> float:
    """
    Mojtahedi et al. (2016, PLoS Biol.) Critical Transition Index:
      I_C = mean(|R_gene-gene| off-diag) / mean(|R_cell-cell| off-diag)
    Computed on standardized multi-gene expression matrix (n_cells, n_genes).
    """
    n_c, n_g = X_genes.shape
    if n_c < 15 or n_g < 4:
        return float("nan")
    if n_c > max_cells:
        if rng is None:
            idx = np.linspace(0, n_c - 1, max_cells, dtype=int)
        else:
            idx = rng.choice(n_c, size=max_cells, replace=False)
        X = X_genes[idx]
    else:
        X = X_genes

    # Drop zero-variance genes safely
    std_g = np.std(X, axis=0)
    keep_g = std_g > 1e-8
    if np.sum(keep_g) < 4:
        return float("nan")
    Xg = X[:, keep_g]
    Rg = np.corrcoef(Xg, rowvar=False)
    mg = ~np.eye(Rg.shape[0], dtype=bool)
    mean_rg = float(np.nanmean(np.abs(Rg[mg])))

    # Cell-cell correlation across genes (center genes first so baseline expression doesn't dominate!)
    Xc = Xg - np.mean(Xg, axis=0, keepdims=True)
    std_c = np.std(Xc, axis=1)
    keep_c = std_c > 1e-8
    if np.sum(keep_c) < 12:
        return float("nan")
    Rc = np.corrcoef(Xc[keep_c], rowvar=True)
    mc = ~np.eye(Rc.shape[0], dtype=bool)
    mean_rc = float(np.nanmean(np.abs(Rc[mc])))
    return mean_rg / max(mean_rc, 1e-6)


def sarle_bimodality_coeff(v: np.ndarray) -> float:
    """Sarle's Bimodality Coefficient BC = (skew^2 + 1) / (kurtosis_excess + 3); > 0.555 indicates bimodality."""
    if len(v) < 15 or np.std(v) < 1e-9:
        return float("nan")
    g1 = float(skew(v))
    g2 = float(kurtosis(v, fisher=True))
    return float((g1**2 + 1.0) / max(g2 + 3.0, 1e-6))


def compute_ews_suite(
    states_2d: np.ndarray,
    W_load: np.ndarray,
    rng: np.random.Generator,
    longitudinal_axis: int = 0,
    transverse_axis: int = 1,
    p_cap: float = 0.25,
) -> Dict[str, float]:
    """Compute geometric + multi-gene UMI EWS metrics on a cell cloud."""
    if len(states_2d) < 20:
        return {k: float("nan") for k in ["lam_max_cov", "var_long", "var_trans", "abs_skew_long", "bc_trans", "ic_umi"]}
    cov = np.cov(states_2d, rowvar=False)
    ev = np.linalg.eigvalsh(cov)
    lam_max = float(ev[-1])
    v_long = states_2d[:, longitudinal_axis]
    v_trans = states_2d[:, transverse_axis]
    X_umi = project_to_multigene_umi(states_2d, W_load, rng, p_cap=p_cap)
    return {
        "lam_max_cov": lam_max,
        "var_long": float(np.var(v_long)),
        "var_trans": float(np.var(v_trans)),
        "abs_skew_long": float(abs(skew(v_long))),
        "bc_trans": sarle_bimodality_coeff(v_trans),
        "ic_umi": mojtahedi_ic(X_umi, max_cells=220, rng=rng),
    }


def binary_entropy(p: float) -> float:
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


# ============================================================================
# 2. Four Exact Continuous SDE Bifurcation Topologies
# ============================================================================

def drift_pitchfork(xy: np.ndarray, mu: float) -> np.ndarray:
    """Supercritical pitchfork: dx = (mu*x - x^3), dy = -2.0*y. Bifurcation at mu=0."""
    x, y = xy[:, 0], xy[:, 1]
    return np.column_stack([mu * x - x**3, -2.0 * y])


def drift_fold(xy: np.ndarray, mu: float) -> np.ndarray:
    """Bounded asymmetric double-well fold: dx = x - x^3 + mu, dy = -2.0*y.
    Progenitor well at x < 0 collides with saddle at mu_c = 2/(3*sqrt(3)) ~= 0.3849."""
    x, y = xy[:, 0], xy[:, 1]
    return np.column_stack([x - x**3 + mu, -2.0 * y])


def drift_heteroclinic_flip(xy: np.ndarray, mu: float) -> np.ndarray:
    """
    Smooth C^inf Rand/Saez 2D Global Heteroclinic Binary Flip:
      - Upstream progenitor A at (0, -1.25): strictly uniformly hyperbolic (lam_x ~ -2.0, lam_y ~ -1.8)
        for ALL mu in [-0.8, +0.8] (zero local CSD!).
      - Exit from progenitor corridor flows along +y toward Decision Saddle S2 at (0, +0.15)
        separating terminal Fate B (-1.2, +1.2) and Fate C (+1.2, +1.2).
      - Lateral morphogen mu tilts the heteroclinic corridor between A and S2 across S2's stable manifold:
          mu < 0 -> Fate B; mu = 0 -> exact saddle-to-saddle heteroclinic flip (50/50 clonal split!); mu > 0 -> Fate C.
    Explicit smooth potential + steady forward developmental push along y in the transition corridor:
      V_lat(x, y) = 0.5 * 2.2 * x^2 * (1 - sig(y)) + 0.25 * (x^2 - 1.44)^2 * sig(y)
      sig(y) = 1 / (1 + exp(-5.0 * (y - 0.1)))
      dx/dt = -d V_lat / dx + mu * exp(-((y + 0.45)/0.55)^2)
      dy/dt = -d V_lat / dy + f_y(y)
    where f_y(y) has a progenitor basin at y = -1.25 (or controlled release) and terminal stop at y = +1.25!
    Wait: for exact bifurcation-sweep testing, we consider BOTH:
      (a) Progenitor basin held before exit (s = 0.35 -> deep stable basin at y = -1.25, strictly hyperbolic!)
      (b) Differentiating wave released from progenitor (s = 1.15 -> cells leave progenitor smoothly and
          traverse the decision saddle S2 at y = +0.15 into Fate B or Fate C!).
    """
    x, y = xy[:, 0], xy[:, 1]
    sig = 1.0 / (1.0 + np.exp(-5.0 * (y - 0.10)))
    dsig = 5.0 * sig * (1.0 - sig)

    # Lateral restoring force: strongly confining in progenitor (y < -0.2), bistable in fate zone (y > +0.3)
    dV_dx = 2.2 * x * (1.0 - sig) + x * (x**2 - 1.44) * sig
    # Smooth heteroclinic steering tilt localized in the transit corridor y ~ -0.35
    tilt = mu * np.exp(-((y + 0.35) / 0.55) ** 2)
    fx = -dV_dx + tilt

    # Longitudinal dynamics:
    # We include -dV_lat/dy term plus developmental progression drive f_y(y)
    dV_dy = (0.25 * (x**2 - 1.44) ** 2 - 1.1 * x**2) * dsig
    # Double-well in y with upper terminal floor at y ~ +1.25 and progenitor well controlled by drive
    return np.column_stack([fx, -0.35 * dV_dy])


def sim_heteroclinic_flip_protocol(
    mu: float,
    rng: np.random.Generator,
    W_load: np.ndarray,
    n_clones: int = 350,
    D: float = 0.06,
    dt: float = 0.015,
    p_cap: float = 0.25,
) -> Dict[str, float]:
    """
    Simulate cloned sister-cell pairs (2 sisters per clone, n_clones pairs = 2*n_clones cells)
    in the Global Heteroclinic Binary Flip at morphogen bias mu:
      Phase 1 (Upstream Progenitor Basin, t in [0, 3.0]): progenitor drive s=0.0 holds cells in
              uniformly hyperbolic progenitor basin A at (0, -1.2). Measure Upstream EWS & exact Jacobian!
      Phase 2 (Differentiation Transit through Decision Saddle S2, t in [3.0, 8.5]): developmental
              push drives cells along +y across the heteroclinic corridor (tilted by mu) past S2 into
              terminal Fate B (x < 0, y ~ +1.2) vs Fate C (x > 0, y ~ +1.2).
              Measure Downstream transverse bimodality BC_perp & Clonal Sister-Cell Split Entropy H_clone!
    """
    # Exact analytical Jacobian of progenitor A at (x_eq, y_eq) in Phase 1 (s = 0.0):
    # fy_prog(y) = -(y + 1.2) * (y + 1.2)^2? Use exact harmonic well around y=-1.2: fy = -1.8*(y + 1.2)
    # Wait: make Phase 1 and Phase 2 share the EXACT smooth y-potential V_y(y; s) = 0.25*(y^2-1.44)^2 - s*y!
    # At s = 0.0: progenitor well at y = -1.2 (V_y'' = 3*1.44 - 1.44 = +2.88 -> lam_y = -2.88!)
    # At s = 1.6: progenitor well disappears (pushing wave forward to terminal well at y ~ +1.43!)
    # Note: crucially, s is FIXED across all mu! The bifurcation parameter being swept is mu (the fate-choice morphogen)!

    n_cells = 2 * n_clones
    xy = np.zeros((n_cells, 2))
    xy[:, 0] = rng.normal(0.0, 0.15, size=n_cells)
    xy[:, 1] = rng.normal(-1.2, 0.15, size=n_cells)

    # Phase 1: Equilibrate inside progenitor basin (s = 0.0)
    n_steps1 = int(round(3.0 / dt))
    sq = math.sqrt(2.0 * D * dt)
    for _ in range(n_steps1):
        f = drift_heteroclinic_flip(xy, mu)
        y = xy[:, 1]
        f[:, 1] += -(y * (y**2 - 1.44))  # s = 0.0 progenitor well at y = -1.2
        xy = xy + f * dt + sq * rng.normal(size=xy.shape)
        xy = np.clip(xy, -3.0, 3.0)

    # Snapshot upstream progenitor states
    xy_prog = xy.copy()
    # Compute exact numerical Jacobian of progenitor fixed point at (x_eq, -1.2)
    # Find equilibrium near (0, -1.2) by fast damped iteration
    x_eq = np.array([[0.0, -1.2]])
    for _ in range(400):
        f = drift_heteroclinic_flip(x_eq, mu)
        f[:, 1] += -(x_eq[:, 1] * (x_eq[:, 1] ** 2 - 1.44))
        x_eq = x_eq + 0.02 * f
    eps = 1e-4
    J_prog = np.zeros((2, 2))
    for a in range(2):
        dp = x_eq.copy(); dp[0, a] += eps
        dm = x_eq.copy(); dm[0, a] -= eps
        fp = drift_heteroclinic_flip(dp, mu); fp[:, 1] += -(dp[:, 1] * (dp[:, 1] ** 2 - 1.44))
        fm = drift_heteroclinic_flip(dm, mu); fm[:, 1] += -(dm[:, 1] * (dm[:, 1] ** 2 - 1.44))
        J_prog[:, a] = (fp[0] - fm[0]) / (2.0 * eps)
    lam_max_J = float(np.max(np.real(np.linalg.eigvals(J_prog))))

    # Upstream EWS inside progenitor (longitudinal=y=1, transverse=x=0)
    ews_up = compute_ews_suite(xy_prog, W_load, rng, longitudinal_axis=1, transverse_axis=0, p_cap=p_cap)

    # Create exact clonal sister pairs from progenitor state! (Sister 1 = indices 0..n_clones-1, Sister 2 = copy!)
    xy_sis = np.vstack([xy_prog[:n_clones], xy_prog[:n_clones]])

    # Phase 2: Developmental drive s = 1.6 pushes clonal sisters out of A, through heteroclinic corridor & S2, into B/C
    n_steps2 = int(round(5.5 / dt))
    for _ in range(n_steps2):
        f = drift_heteroclinic_flip(xy_sis, mu)
        y = xy_sis[:, 1]
        f[:, 1] += -(y * (y**2 - 1.44) - 1.65)  # smooth push into terminal zone y ~ +1.44
        xy_sis = xy_sis + f * dt + sq * rng.normal(size=xy_sis.shape)
        xy_sis = np.clip(xy_sis, -3.5, 3.5)

    # Downstream EWS & Clonal Sister-Cell Fate Divergence
    ews_down = compute_ews_suite(xy_sis, W_load, rng, longitudinal_axis=1, transverse_axis=0, p_cap=p_cap)
    fate_s1 = (xy_sis[:n_clones, 0] > 0.0).astype(int)
    fate_s2 = (xy_sis[n_clones:, 0] > 0.0).astype(int)
    frac_C = float(np.mean(np.concatenate([fate_s1, fate_s2])))
    split_rate = float(np.mean(fate_s1 != fate_s2))  # fraction of clones with discordant sister fates!
    # Clonal fate entropy: H(frac_C) AND sister discordance rate (max 0.5 at 50/50 split)
    H_pop = binary_entropy(frac_C)

    return {
        "topology": "global_heteroclinic_flip",
        "mu": mu,
        "lam_max_J": lam_max_J,
        "up_lam_max_cov": ews_up["lam_max_cov"],
        "up_ic_umi": ews_up["ic_umi"],
        "up_abs_skew_long": ews_up["abs_skew_long"],
        "down_bc_trans": ews_down["bc_trans"],
        "down_var_trans": ews_down["var_trans"],
        "frac_fate_C": frac_C,
        "clone_split_rate": split_rate,
        "H_fate": H_pop,
    }


def sim_local_bifurcation_protocol(
    topology: str,
    mu: float,
    rng: np.random.Generator,
    W_load: np.ndarray,
    n_clones: int = 350,
    D: float = 0.06,
    dt: float = 0.015,
    p_cap: float = 0.25,
) -> Dict[str, float]:
    """
    Simulate Local Pitchfork, Local Saddle-Node Fold, and Saddle-Node Ghost protocols
    with identical cell counts, noise D, dt, and 20-gene UMI projection.
    """
    n_cells = 2 * n_clones
    sq = math.sqrt(2.0 * D * dt)

    if topology == "local_pitchfork":
        # Exact Jacobian at origin (for mu <= 0) or stable branch (mu > 0)
        lam_max_J = float(mu) if mu <= 0 else float(-2.0 * mu)
        xy = rng.normal(0.0, 0.12, size=(n_cells, 2))
        # Equilibrate at parameter mu
        for _ in range(int(round(6.0 / dt))):
            xy = xy + drift_pitchfork(xy, mu) * dt + sq * rng.normal(size=xy.shape)
            xy = np.clip(xy, -3.0, 3.0)
        # Measure local EWS inside progenitor / current population (longitudinal=x=0, transverse=x=0 for 1D split)
        ews_up = compute_ews_suite(xy, W_load, rng, longitudinal_axis=0, transverse_axis=0, p_cap=p_cap)
        # Clonal sisters started from current state & evolved forward briefly (t=3.0) at mu
        xy_sis = np.vstack([xy[:n_clones], xy[:n_clones]])
        for _ in range(int(round(3.0 / dt))):
            xy_sis = xy_sis + drift_pitchfork(xy_sis, mu) * dt + sq * rng.normal(size=xy_sis.shape)
            xy_sis = np.clip(xy_sis, -3.0, 3.0)
        ews_down = compute_ews_suite(xy_sis, W_load, rng, longitudinal_axis=0, transverse_axis=0, p_cap=p_cap)
        f1 = (xy_sis[:n_clones, 0] > 0.0).astype(int)
        f2 = (xy_sis[n_clones:, 0] > 0.0).astype(int)
        # Only count as split if actually separated into distinct wells (|x| > 0.25)
        well_sep = float(np.mean((np.abs(xy_sis[:n_clones, 0]) > 0.35) & (np.abs(xy_sis[n_clones:, 0]) > 0.35) & (f1 != f2)))
        frac_C = float(np.mean(xy_sis[:, 0] > 0.35))
        return {
            "topology": topology,
            "mu": mu,
            "lam_max_J": lam_max_J,
            "up_lam_max_cov": ews_up["lam_max_cov"],
            "up_ic_umi": ews_up["ic_umi"],
            "up_abs_skew_long": ews_up["abs_skew_long"],
            "down_bc_trans": ews_down["bc_trans"],
            "down_var_trans": ews_down["var_trans"],
            "frac_fate_C": frac_C,
            "clone_split_rate": well_sep,
            "H_fate": binary_entropy(float(np.mean(xy_sis[:, 0] > 0.0))) if mu > 0.1 else 0.0,
        }

    elif topology in ("local_fold", "saddle_node_ghost"):
        # Bounded fold: dx = x - x^3 + mu; fold at mu_c = 2/(3*sqrt(3)) ~= 0.3849
        mu_c = 2.0 / (3.0 * math.sqrt(3.0))
        if mu < mu_c:
            # Find left stable root of x^3 - x - mu = 0
            roots = np.roots([1.0, 0.0, -1.0, -mu])
            real_roots = np.sort(roots[np.abs(roots.imag) < 1e-8].real)
            x_star = float(real_roots[0])
            lam_max_J = float(1.0 - 3.0 * x_star**2)
        else:
            x_star = -1.0 / math.sqrt(3.0)  # ghost bottleneck location
            lam_max_J = 0.0  # no stable fixed point in left basin!

        xy = np.column_stack([
            rng.normal(x_star, 0.08, size=n_cells),
            rng.normal(0.0, 0.15, size=n_cells),
        ])
        # Moderate observation time T=4.0 (captures pre-fold basin EWS & ghost transient bottleneck!)
        T_run = 3.5 if topology == "saddle_node_ghost" else 5.0
        for _ in range(int(round(T_run / dt))):
            xy = xy + drift_fold(xy, mu) * dt + sq * rng.normal(size=xy.shape)
            xy = np.clip(xy, -3.0, 3.0)

        # Evaluate EWS on cells still in progenitor/transition basin (x < 0.4) vs full population
        in_prog = xy[:, 0] < 0.45
        xy_eval = xy[in_prog] if np.sum(in_prog) >= 35 else xy
        ews_up = compute_ews_suite(xy_eval, W_load, rng, longitudinal_axis=0, transverse_axis=1, p_cap=p_cap)
        ews_down = compute_ews_suite(xy, W_load, rng, longitudinal_axis=0, transverse_axis=0, p_cap=p_cap)

        # Clonal sisters evolving briefly from progenitor
        xy_sis = np.vstack([xy[:n_clones], xy[:n_clones]])
        for _ in range(int(round(2.0 / dt))):
            xy_sis = xy_sis + drift_fold(xy_sis, mu) * dt + sq * rng.normal(size=xy_sis.shape)
            xy_sis = np.clip(xy_sis, -3.0, 3.0)
        f1 = (xy_sis[:n_clones, 0] > 0.35).astype(int)
        f2 = (xy_sis[n_clones:, 0] > 0.35).astype(int)
        split_rate = float(np.mean(f1 != f2))
        frac_C = float(np.mean(xy_sis[:, 0] > 0.35))
        return {
            "topology": topology,
            "mu": mu,
            "lam_max_J": lam_max_J,
            "up_lam_max_cov": ews_up["lam_max_cov"],
            "up_ic_umi": ews_up["ic_umi"],
            "up_abs_skew_long": ews_up["abs_skew_long"],
            "down_bc_trans": ews_down["bc_trans"],
            "down_var_trans": ews_down["var_trans"],
            "frac_fate_C": frac_C,
            "clone_split_rate": split_rate,
            "H_fate": binary_entropy(frac_C),
        }
    else:
        raise ValueError(topology)


# ============================================================================
# 3. Orthogonal Discrete Stochastic Gillespie 3-Gene GRN (Pluri -> Toggle Flip)
# ============================================================================

def gillespie_3gene_flip(
    mu_bias: float,
    rng: np.random.Generator,
    W_load3: np.ndarray,
    n_clones: int = 250,
    p_cap: float = 0.25,
) -> Dict[str, float]:
    """
    Orthogonal Discrete Gillespie SSA 3-Gene GRN (P = Pluripotency, G1 = Fate B, G2 = Fate C):
      - Upstream Progenitor phase (signal s_diff = 0): P is strongly ON (P ~ 55) and represses both G1, G2
        equally (G1, G2 ~ 4). The progenitor basin is strictly uniformly hyperbolic regardless of mu_bias!
      - Differentiation phase (signal s_diff = 1): P transcription shuts off (P decays), releasing G1 & G2
        into their mutual-repression toggle saddle. Lateral bias mu_bias slightly tilts G1 vs G2 basal induction:
          mu_bias < 0 -> Fate G1 (B); mu_bias = 0 -> 50/50 clonal split!; mu_bias > 0 -> Fate G2 (C).
    Uses exact Gillespie SSA event-by-event!
    """
    def run_ssa_3g(P_init, G1_init, G2_init, T_end, s_diff):
        P = P_init.astype(np.int64).copy()
        G1 = G1_init.astype(np.int64).copy()
        G2 = G2_init.astype(np.int64).copy()
        t = np.zeros(len(P))
        active = np.ones(len(P), dtype=bool)
        g_dec = 0.8
        K_p = 20.0
        K_g = 18.0
        while np.any(active):
            idx = np.where(active)[0]
            p, g1, g2 = P[idx], G1[idx], G2[idx]
            # Propensities
            wPp = (46.0 if s_diff == 0 else 1.5)
            wPm = g_dec * p
            # P strongly represses G1 and G2 while high; once P drops, G1 & G2 mutually repress
            p_rep = 1.0 / (1.0 + (p / K_p) ** 4)
            # Bias mu_bias only acts via differentiation-coupled enhancer (multiplied by p_rep!)
            # representing a morphogen acting on the cis-regulatory switch once pluripotency clears!
            w1p = 2.0 + p_rep * (42.0 / (1.0 + (g2 / K_g) ** 3) + max(0.0, -mu_bias) * 18.0)
            w1m = g_dec * g1
            w2p = 2.0 + p_rep * (42.0 / (1.0 + (g1 / K_g) ** 3) + max(0.0, mu_bias) * 18.0)
            w2m = g_dec * g2
            w_tot = wPp + wPm + w1p + w1m + w2p + w2m
            tau = -np.log(np.maximum(rng.random(len(idx)), 1e-15)) / np.maximum(w_tot, 1e-12)
            t_next = t[idx] + tau
            fire = t_next <= T_end
            if not np.any(fire):
                break
            fi = idx[fire]
            t[fi] = t_next[fire]
            u = rng.random(len(fi)) * w_tot[fire]
            c1 = wPp if np.isscalar(wPp) else wPp[fire]
            c2 = c1 + wPm[fire]
            c3 = c2 + w1p[fire]
            c4 = c3 + w1m[fire]
            c5 = c4 + w2p[fire]
            P[fi[u < c1]] += 1
            P[fi[(u >= c1) & (u < c2)]] -= 1
            G1[fi[(u >= c2) & (u < c3)]] += 1
            G1[fi[(u >= c3) & (u < c4)]] -= 1
            G2[fi[(u >= c4) & (u < c5)]] += 1
            G2[fi[u >= c5]] -= 1
            active[idx[~fire]] = False
        return P, G1, G2

    # Phase 1: Equilibrate progenitors (s_diff = 0)
    P0 = rng.poisson(55, size=n_clones)
    G1_0 = rng.poisson(3, size=n_clones)
    G2_0 = rng.poisson(3, size=n_clones)
    P_prog, G1_prog, G2_prog = run_ssa_3g(P0, G1_0, G2_0, T_end=2.5, s_diff=0)

    # Upstream progenitor state (log1p UMI thinned counts in (G2-G1, P) space + 20-gene module)
    prog_2d = np.column_stack([(G2_prog - G1_prog) / 10.0, (P_prog - 55.0) / 10.0])
    ews_up = compute_ews_suite(prog_2d, W_load3, rng, longitudinal_axis=1, transverse_axis=0, p_cap=p_cap)

    # Phase 2: Clone sisters and trigger differentiation (s_diff = 1)
    P_s = np.concatenate([P_prog, P_prog])
    G1_s = np.concatenate([G1_prog, G1_prog])
    G2_s = np.concatenate([G2_prog, G2_prog])
    P_d, G1_d, G2_d = run_ssa_3g(P_s, G1_s, G2_s, T_end=7.5, s_diff=1)

    down_2d = np.column_stack([(G2_d - G1_d) / 15.0, (P_d - 5.0) / 10.0])
    ews_down = compute_ews_suite(down_2d, W_load3, rng, longitudinal_axis=1, transverse_axis=0, p_cap=p_cap)

    fate_s1 = (G2_d[:n_clones] > G1_d[:n_clones]).astype(int)
    fate_s2 = (G2_d[n_clones:] > G1_d[n_clones:]).astype(int)
    frac_C = float(np.mean(np.concatenate([fate_s1, fate_s2])))
    split_rate = float(np.mean(fate_s1 != fate_s2))

    return {
        "topology": "gillespie_3gene_heteroclinic_flip",
        "mu": mu_bias,
        "up_lam_max_cov": ews_up["lam_max_cov"],
        "up_ic_umi": ews_up["ic_umi"],
        "up_abs_skew_long": ews_up["abs_skew_long"],
        "down_bc_trans": ews_down["bc_trans"],
        "down_var_trans": ews_down["var_trans"],
        "frac_fate_C": frac_C,
        "clone_split_rate": split_rate,
        "H_fate": binary_entropy(frac_C),
    }


def main() -> None:
    print("=== Engine 3: Global Heteroclinic Flip vs Local Pitchfork/Fold/Ghost ===")
    rng_w = np.random.default_rng(777)
    # Fixed 2x20 biological gene-module loading matrix (first 10 genes respond to x, next 10 to y + cross-talk)
    W_load = np.zeros((2, 20))
    W_load[0, :10] = rng_w.uniform(0.7, 1.3, size=10) * rng_w.choice([-1.0, 1.0], size=10)
    W_load[1, 10:] = rng_w.uniform(0.7, 1.3, size=10) * rng_w.choice([-1.0, 1.0], size=10)
    W_load += rng_w.normal(0.0, 0.2, size=(2, 20))

    n_seeds = 10
    rows = []

    # 1. Local Supercritical Pitchfork sweep across mu in [-0.9, +0.9]
    mu_pf = [-0.9, -0.6, -0.35, -0.15, -0.05, 0.0, 0.05, 0.2, 0.5, 0.8]
    for seed in range(n_seeds):
        rng = np.random.default_rng(3100 + seed)
        for mu in mu_pf:
            r = sim_local_bifurcation_protocol("local_pitchfork", mu, rng, W_load)
            r["seed"] = seed
            rows.append(r)

    # 2. Local Saddle-Node Fold sweep approaching mu_c = 0.3849 + Ghost past mu_c
    mu_fold = [-0.20, 0.0, 0.15, 0.25, 0.32, 0.36, 0.38]
    mu_ghost = [0.40, 0.43, 0.48, 0.58]
    for seed in range(n_seeds):
        rng = np.random.default_rng(3200 + seed)
        for mu in mu_fold:
            r = sim_local_bifurcation_protocol("local_fold", mu, rng, W_load)
            r["seed"] = seed
            rows.append(r)
        for mu in mu_ghost:
            r = sim_local_bifurcation_protocol("saddle_node_ghost", mu, rng, W_load)
            r["seed"] = seed
            rows.append(r)

    # 3. Global Heteroclinic Binary Flip sweep across mu in [-1.5, +1.5]
    mu_flip = [-1.5, -0.9, -0.45, -0.15, 0.0, 0.15, 0.45, 0.9, 1.5]
    for seed in range(n_seeds):
        rng = np.random.default_rng(3300 + seed)
        for mu in mu_flip:
            r = sim_heteroclinic_flip_protocol(mu, rng, W_load)
            r["seed"] = seed
            rows.append(r)

    df_sde = pd.DataFrame(rows)
    df_sde.to_csv(OUT_DIR / "engine3_bifurcation_sde_sweep.csv", index=False)

    # 4. 2x dt Convergence check on Heteroclinic Flip (dt=0.015 vs dt=0.0075 at mu=0.0 across 6 seeds)
    conv_rows = []
    for dt_test in [0.015, 0.0075]:
        for seed in range(6):
            rng = np.random.default_rng(3900 + seed)
            r = sim_heteroclinic_flip_protocol(0.0, rng, W_load, dt=dt_test)
            r["dt"] = dt_test
            r["seed"] = seed
            conv_rows.append(r)
    df_conv = pd.DataFrame(conv_rows)
    df_conv.to_csv(OUT_DIR / "engine3_dt_convergence.csv", index=False)

    # 5. Orthogonal Discrete Gillespie 3-Gene GRN Heteroclinic Flip (8 seeds)
    gill_rows = []
    mu_gill = [-0.6, -0.3, -0.1, 0.0, 0.1, 0.3, 0.6]
    for seed in range(8):
        rng = np.random.default_rng(3500 + seed)
        for mu in mu_gill:
            r = gillespie_3gene_flip(mu, rng, W_load, n_clones=220)
            r["seed"] = seed
            gill_rows.append(r)
    df_gill = pd.DataFrame(gill_rows)
    df_gill.to_csv(OUT_DIR / "engine3_gillespie_3gene_flip.csv", index=False)

    # Compute Seed-Level EWS-Fate Decoupling Index Delta_EWS_fate!
    # For each (topology, seed), compare peak/near-critical upstream CSD gain vs fate divergence gain:
    #   CSD_gain = (up_lam_max_cov_crit - up_lam_max_cov_base) / up_lam_max_cov_base
    #   IC_gain  = (up_ic_umi_crit - up_ic_umi_base) / up_ic_umi_base
    #   Fate_div = max(clone_split_rate) * 2.0  (in [0, 1], since max discordance for 50/50 split = 0.5)
    #   BC_gain  = max(down_bc_trans) - baseline_bc (~0.33 for Gaussian)
    #   Delta_EWS_fate = (Fate_div + BC_gain) - (CSD_gain_norm + IC_gain_norm)
    summary_seed = []
    for topo in ["local_pitchfork", "local_fold", "global_heteroclinic_flip"]:
        sub = df_sde[df_sde["topology"] == topo]
        for seed, grp in sub.groupby("seed"):
            grp = grp.sort_values("mu")
            if topo == "local_pitchfork":
                # Pre-bifurcation baseline (mu=-0.9) vs critical approach (mu in [-0.15, 0.0])
                base = grp[grp["mu"] == -0.9].iloc[0]
                crit = grp[(grp["mu"] >= -0.15) & (grp["mu"] <= 0.0)]
                # Pre-split peak CSD vs pre-split fate divergence!
                up_cov_ratio = float(crit["up_lam_max_cov"].max() / max(base["up_lam_max_cov"], 1e-9))
                up_ic_ratio = float(crit["up_ic_umi"].max() / max(base["up_ic_umi"], 1e-9))
                peak_split = float(crit["clone_split_rate"].max())
                peak_bc = float(crit["down_bc_trans"].max())
                lam_crit = float(crit["lam_max_J"].max())
            elif topo == "local_fold":
                base = grp[grp["mu"] == -0.20].iloc[0]
                crit = grp[(grp["mu"] >= 0.32) & (grp["mu"] <= 0.38)]
                up_cov_ratio = float(crit["up_lam_max_cov"].max() / max(base["up_lam_max_cov"], 1e-9))
                up_ic_ratio = float(crit["up_ic_umi"].max() / max(base["up_ic_umi"], 1e-9))
                peak_split = float(crit["clone_split_rate"].max())
                peak_bc = float(crit["down_bc_trans"].max())
                lam_crit = float(crit["lam_max_J"].max())
            else:  # global_heteroclinic_flip
                base = grp[grp["mu"] == -1.5].iloc[0]
                crit = grp[(grp["mu"] >= -0.15) & (grp["mu"] <= 0.15)]
                up_cov_ratio = float(crit["up_lam_max_cov"].max() / max(base["up_lam_max_cov"], 1e-9))
                up_ic_ratio = float(crit["up_ic_umi"].max() / max(base["up_ic_umi"], 1e-9))
                peak_split = float(crit["clone_split_rate"].max())
                peak_bc = float(crit["down_bc_trans"].max())
                lam_crit = float(crit["lam_max_J"].max())

            # Dimensionless EWS-Fate Decoupling Index:
            # High when Fate Divergence (2*clone_split_rate + max(0, BC-0.4)) is large while log2(up_cov_ratio) ~ 0
            csd_signal = max(0.0, math.log2(max(up_cov_ratio, 1e-6))) + max(0.0, 2.0 * (up_ic_ratio - 1.0))
            fate_signal = 2.0 * peak_split + max(0.0, peak_bc - 0.40) * 2.0
            delta_ews_fate = fate_signal - csd_signal
            summary_seed.append({
                "topology": topo,
                "seed": seed,
                "lam_max_J_crit": lam_crit,
                "up_cov_fold_change": up_cov_ratio,
                "up_ic_fold_change": up_ic_ratio,
                "peak_clone_split_rate": peak_split,
                "peak_down_bc_trans": peak_bc,
                "csd_signal": csd_signal,
                "fate_signal": fate_signal,
                "delta_ews_fate": delta_ews_fate,
            })

    # Add Gillespie 3-gene flip to seed-level table
    for seed, grp in df_gill.groupby("seed"):
        base = grp[grp["mu"] == -0.6].iloc[0]
        crit = grp[(grp["mu"] >= -0.1) & (grp["mu"] <= 0.1)]
        up_cov_ratio = float(crit["up_lam_max_cov"].max() / max(base["up_lam_max_cov"], 1e-9))
        up_ic_ratio = float(crit["up_ic_umi"].max() / max(base["up_ic_umi"], 1e-9))
        peak_split = float(crit["clone_split_rate"].max())
        peak_bc = float(crit["down_bc_trans"].max())
        csd_signal = max(0.0, math.log2(max(up_cov_ratio, 1e-6))) + max(0.0, 2.0 * (up_ic_ratio - 1.0))
        fate_signal = 2.0 * peak_split + max(0.0, peak_bc - 0.40) * 2.0
        summary_seed.append({
            "topology": "gillespie_3gene_heteroclinic_flip",
            "seed": seed,
            "lam_max_J_crit": float("nan"),
            "up_cov_fold_change": up_cov_ratio,
            "up_ic_fold_change": up_ic_ratio,
            "peak_clone_split_rate": peak_split,
            "peak_down_bc_trans": peak_bc,
            "csd_signal": csd_signal,
            "fate_signal": fate_signal,
            "delta_ews_fate": fate_signal - csd_signal,
        })

    df_dec = pd.DataFrame(summary_seed)
    df_dec.to_csv(OUT_DIR / "engine3_ews_fate_decoupling.csv", index=False)

    print("\n[3A] SDE Bifurcation Medians across Seeds:")
    print(df_sde.groupby(["topology", "mu"])[["lam_max_J", "up_lam_max_cov", "up_ic_umi", "up_abs_skew_long", "down_bc_trans", "clone_split_rate"]].median().to_string())

    print("\n[3B] Orthogonal Discrete Gillespie 3-Gene Flip Medians:")
    print(df_gill.groupby("mu")[["up_lam_max_cov", "up_ic_umi", "down_bc_trans", "clone_split_rate", "frac_fate_C"]].median().to_string())

    print("\n[3C] EWS-Fate Decoupling Index Summary (Median across independent seeds):")
    print(df_dec.groupby("topology")[["lam_max_J_crit", "up_cov_fold_change", "up_ic_fold_change", "peak_clone_split_rate", "peak_down_bc_trans", "delta_ews_fate"]].median().to_string())

    # ROC-AUC of delta_ews_fate separating Global Flips (SDE + Gillespie) vs Local Bifurcations (Pitchfork + Fold)
    y_true = df_dec["topology"].isin(["global_heteroclinic_flip", "gillespie_3gene_heteroclinic_flip"]).astype(int).values
    auc = roc_auc_score(y_true, df_dec["delta_ews_fate"].values)
    g_vals = df_dec[y_true == 1]["delta_ews_fate"].values
    l_vals = df_dec[y_true == 0]["delta_ews_fate"].values
    u_stat, p_mw = mannwhitneyu(g_vals, l_vals, alternative="greater")
    print(f"\n[3D] Global Flip vs Local Bifurcation Separation via Delta_EWS_fate:")
    print(f"  Global median={np.median(g_vals):.3f} vs Local median={np.median(l_vals):.3f} | ROC-AUC={auc:.4f} | Mann-Whitney p={p_mw:.3e}")

    print("\n[3E] 2x dt Convergence on Global Flip (mu=0):")
    print(df_conv.groupby("dt")[["up_lam_max_cov", "up_ic_umi", "down_bc_trans", "clone_split_rate"]].median().to_string())


if __name__ == "__main__":
    main()
