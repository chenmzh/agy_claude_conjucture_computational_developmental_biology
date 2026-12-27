#!/usr/bin/env python3
"""
Tier-3 Custom Diagnostic Probe & Stage 3 OOD / Convergence / Permutation Re-Sweep
=================================================================================
Implements two reusable, coordinate-invariant diagnostic probes:
  1. CovariantPullbackCurlProbe:
       - Computes Euclidean curl ratio eta_euc, deterministic pullback eta_det_pb,
         full Covariant Thermodynamic Pullback eta_cov = curl(D^{-1}(F - div D)),
         Phantom Curl Attribution Fraction Phi_phantom = 1 - eta_cov / eta_euc,
         local anisotropy kappa(G), and automatic conditioning-ceiling flag (kappa_p90 > 50).
  2. EwsFateDecouplingAndSeparatrixProbe:
       - Computes the EWS-Fate Decoupling Index Delta_EWS_fate AND the
         Separatrix-Corridor Variance Inversion Ratio
           rho_sep = lam_max(Sigma_bipotent) / mean(lam_max(Sigma_unipotent_B), lam_max(Sigma_unipotent_C))
         with n=1000 structure-preserving permutation null.

Executes Stage 3 OOD & Convergence Verification across:
  - OOD 1: Unseen exponential-trigonometric non-conformal warp + unseen asymmetric potential
           + 2x grid refinement (61 -> 121) + 2x LAP path refinement (35 -> 70)
           + ROC-AUC discrimination of omega=0 equilibrium vs omega>0 genuine curl!
  - OOD 2: Unseen Negative-Binomial overdispersed UMI capture thinning (r=3, p_cap=0.20) on
           discrete Gillespie CME across 10 seeds + ROC-AUC equilibrium/toggle vs oscillator!
  - OOD 3: Prospective mechanistic test of Separatrix-Corridor Variance Inversion (rho_sep < 1)
           in BOTH continuum SDE Global Heteroclinic Flip AND discrete Gillespie 3-Gene GRN
           (heterogeneous progenitor cloud straddling decision saddle, 1000-perm null),
           directly compared against real LARRY LSK & LK cohorts!
  - OOD 4: Unified Tier-3 Probe re-sweep & hyperparameter/boundary-erosion sensitivity audit
           (k in {25, 35, 50}, interior core 90% vs 75%, held-out batches/wells) across
           Pijuan-Sala 2019, Packer 2019, and LARRY 2020!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.decomposition import PCA
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

BASE = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry")
RAW = BASE / "raw_data"
DATA = BASE / "data"
DATA.mkdir(parents=True, exist_ok=True)


# ============================================================================
# Probe A: CovariantPullbackCurlProbe (Analytical Grid + Point-Cloud Modes)
# ============================================================================

class CovariantPullbackCurlProbe:
    """Reusable Tier-3 diagnostic probe quantifying metric-induced phantom curl & covariant correction."""

    @staticmethod
    def _curl_and_gnorm_grid(F: np.ndarray, dx: float, dy: float, sl) -> float:
        dF1_1 = np.gradient(F[..., 0], dx, axis=0, edge_order=2)
        dF1_2 = np.gradient(F[..., 0], dy, axis=1, edge_order=2)
        dF2_1 = np.gradient(F[..., 1], dx, axis=0, edge_order=2)
        dF2_2 = np.gradient(F[..., 1], dy, axis=1, edge_order=2)
        curl = dF2_1 - dF1_2
        gn = np.sqrt(dF1_1**2 + dF1_2**2 + dF2_1**2 + dF2_2**2)
        return float(np.sqrt(np.mean(curl[sl] ** 2)) / (np.sqrt(np.mean(gn[sl] ** 2)) + 1e-12))

    @classmethod
    def audit_grid_field(
        cls, F_tilde: np.ndarray, G: np.ndarray, D_scalar: float, dx: float, dy: float, trim: int = 6
    ) -> Dict[str, float]:
        sl = (slice(trim, -trim), slice(trim, -trim))
        G_inv = np.linalg.inv(G)
        divG0 = np.gradient(G[..., 0, 0], dx, axis=0, edge_order=2) + np.gradient(G[..., 0, 1], dy, axis=1, edge_order=2)
        divG1 = np.gradient(G[..., 1, 0], dx, axis=0, edge_order=2) + np.gradient(G[..., 1, 1], dy, axis=1, edge_order=2)
        divG = np.stack([divG0, divG1], axis=-1)

        omega_det = np.einsum("...ij,...j->...i", G_inv, F_tilde)
        omega_cov = np.einsum("...ij,...j->...i", G_inv, F_tilde - D_scalar * divG)

        eta_euc = cls._curl_and_gnorm_grid(F_tilde, dx, dy, sl)
        eta_det = cls._curl_and_gnorm_grid(omega_det, dx, dy, sl)
        eta_cov = cls._curl_and_gnorm_grid(omega_cov, dx, dy, sl)

        detG = G[..., 0, 0] * G[..., 1, 1] - G[..., 0, 1] ** 2
        trG = G[..., 0, 0] + G[..., 1, 1]
        disc = np.sqrt(np.maximum(0.0, (trG / 2.0) ** 2 - detG))
        kappa = (trG / 2.0 + disc) / np.maximum(1e-12, trG / 2.0 - disc)

        return {
            "eta_euc": eta_euc,
            "eta_det_pb": eta_det,
            "eta_cov": eta_cov,
            "phantom_attribution_frac": float(1.0 - eta_cov / max(eta_euc, 1e-12)),
            "suppression_ratio": float(eta_euc / max(eta_cov, 1e-12)),
            "median_kappa": float(np.median(kappa[sl])),
            "p90_kappa": float(np.percentile(kappa[sl], 90)),
            "ill_conditioned_flag": bool(np.percentile(kappa[sl], 90) > 50.0),
        }

    @staticmethod
    def audit_point_cloud(
        X_iso: np.ndarray,
        Y_emb: np.ndarray,
        V_iso: np.ndarray,
        k_nb: int = 35,
        interior_pct: float = 90.0,
        n_perm: int = 1000,
        seed: int = 700,
    ) -> Dict[str, float]:
        n, d = X_iso.shape
        nn_x = NearestNeighbors(n_neighbors=k_nb).fit(X_iso)
        dist_x, idx_x = nn_x.kneighbors(X_iso)

        G_all = np.zeros((n, 2, 2))
        V_emb = np.zeros((n, 2))
        W_cov = np.zeros((n, 2))
        kappa = np.zeros(n)

        for i in range(n):
            nb = idx_x[i, 1:]
            dX = X_iso[nb] - X_iso[i]
            dY = Y_emb[nb] - Y_emb[i]
            w = np.exp(-0.5 * (dist_x[i, 1:] / (np.median(dist_x[i, 1:]) + 1e-9)) ** 2)
            WdX = dX * w[:, None]
            A = WdX.T @ dX + 1e-2 * (np.trace(WdX.T @ dX) / d) * np.eye(d)
            J = np.linalg.solve(A, WdX.T @ dY).T
            G = J @ J.T
            G_all[i] = G
            V_emb[i] = J @ V_iso[i]
            ev = np.linalg.eigvalsh(G)
            kappa[i] = max(ev[-1], 1e-12) / max(ev[0], 1e-12)
            G_reg = G + 1e-4 * np.trace(G) * np.eye(2)
            W_cov[i] = np.linalg.solve(G_reg, V_emb[i])

        nn_y = NearestNeighbors(n_neighbors=k_nb).fit(Y_emb)
        dist_y, idx_y = nn_y.kneighbors(Y_emb)
        D_ops = np.zeros((n, 2, k_nb - 1))
        for i in range(n):
            nb = idx_y[i, 1:]
            dC = Y_emb[nb] - Y_emb[i]
            w = np.exp(-0.5 * (dist_y[i, 1:] / (np.median(dist_y[i, 1:]) + 1e-9)) ** 2)
            WdC = dC * w[:, None]
            A = WdC.T @ dC + 1e-5 * np.trace(WdC.T @ dC) * np.eye(2)
            D_ops[i] = np.linalg.solve(A, WdC.T)

        nb_idx = idx_y[:, 1:]
        r_y = np.linalg.norm(Y_emb - np.median(Y_emb, axis=0), axis=1)
        mask = r_y <= np.percentile(r_y, interior_pct)

        def eval_eta(fld: np.ndarray) -> float:
            dF = fld[nb_idx] - fld[:, None, :]
            gT = np.einsum("nmk,nkl->nml", D_ops, dF)
            c = gT[:, 0, 1] - gT[:, 1, 0]
            gn = np.sqrt(np.sum(gT**2, axis=(1, 2)))
            return float(np.sqrt(np.mean(c[mask] ** 2)) / (np.sqrt(np.mean(gn[mask] ** 2)) + 1e-12))

        eta_euc = eval_eta(V_emb)
        eta_cov = eval_eta(W_cov)

        # 1000-permutation metric-shuffle null
        perm_p = float("nan")
        perm_med = float("nan")
        if n_perm > 0:
            rng = np.random.default_rng(seed)
            G_inv_all = np.array([np.linalg.inv(G_all[i] + 1e-4 * np.trace(G_all[i]) * np.eye(2)) for i in range(n)])
            perm_etas = np.zeros(n_perm)
            for pi in range(n_perm):
                pm = rng.permutation(n)
                wp = np.einsum("nij,nj->ni", G_inv_all[pm], V_emb)
                perm_etas[pi] = eval_eta(wp)
            perm_med = float(np.median(perm_etas))
            perm_p = float((1 + np.sum(perm_etas <= eta_cov)) / (n_perm + 1))

        return {
            "k_nb": k_nb,
            "interior_pct": interior_pct,
            "median_kappa": float(np.median(kappa[mask])),
            "p90_kappa": float(np.percentile(kappa[mask], 90)),
            "ill_conditioned_flag": bool(np.percentile(kappa[mask], 90) > 50.0),
            "eta_euc": eta_euc,
            "eta_cov": eta_cov,
            "phantom_attribution_frac": float(1.0 - eta_cov / max(eta_euc, 1e-12)),
            "suppression_ratio": float(eta_euc / max(eta_cov, 1e-12)),
            "perm_null_median": perm_med,
            "perm_p": perm_p,
        }


# ============================================================================
# OOD 1: Unseen Exponential-Trigonometric Warp + Unseen Asymmetric Landscape
# ============================================================================

def ood_warp_forward(x: np.ndarray, alpha: float, beta_w: float) -> np.ndarray:
    """
    Globally invertible unseen non-polynomial triangular warp:
      u2 = alpha * x2 + beta_w * (exp(0.35 * x1) - 1.0)
      y1 = x1 + beta_w * sin(0.6 * u2)
      y2 = u2
    """
    x1, x2 = x[..., 0], x[..., 1]
    u2 = alpha * x2 + beta_w * (np.exp(0.35 * x1) - 1.0)
    y1 = x1 + beta_w * np.sin(0.6 * u2)
    return np.stack([y1, u2], axis=-1)


def ood_warp_inverse(y: np.ndarray, alpha: float, beta_w: float) -> np.ndarray:
    y1, y2 = y[..., 0], y[..., 1]
    u2 = y2
    x1 = y1 - beta_w * np.sin(0.6 * u2)
    x2 = (u2 - beta_w * (np.exp(0.35 * x1) - 1.0)) / alpha
    return np.stack([x1, x2], axis=-1)


def ood_grad_V_asym(x: np.ndarray) -> np.ndarray:
    """Unseen asymmetric rotated double-well potential with quartic cross-coupling."""
    x1, x2 = x[..., 0], x[..., 1]
    # V = 0.25*(x1^2 - 1.1)^2 + 0.55*x2^2 + 0.50*x1*x2 + 0.12*x1^2*x2 - 0.10*x1
    d1 = x1 * (x1**2 - 1.1) + 0.50 * x2 + 0.24 * x1 * x2 - 0.10
    d2 = 1.10 * x2 + 0.50 * x1 + 0.12 * x1**2
    return np.stack([d1, d2], axis=-1)


def ood_F_true(x: np.ndarray, omega: float = 0.0) -> np.ndarray:
    F = -ood_grad_V_asym(x)
    if abs(omega) > 0:
        x1, x2 = x[..., 0], x[..., 1]
        env = np.exp(-0.30 * (x1**2 + x2**2))
        F = F + omega * np.stack([-(x2 - 0.1) * env, (x1 + 0.1) * env], axis=-1)
    return F


def ood_pushforward(y: np.ndarray, alpha: float, beta_w: float, omega: float, D: float) -> Tuple[np.ndarray, np.ndarray]:
    x = ood_warp_inverse(y, alpha, beta_w)
    eps = 1e-5
    f0 = ood_warp_forward(x, alpha, beta_w)
    J = np.zeros(x.shape[:-1] + (2, 2))
    L = np.zeros(x.shape[:-1] + (2,))
    for a in range(2):
        dx = np.zeros_like(x); dx[..., a] = eps
        fp = ood_warp_forward(x + dx, alpha, beta_w)
        fm = ood_warp_forward(x - dx, alpha, beta_w)
        J[..., :, a] = (fp - fm) / (2.0 * eps)
        L += (fp - 2.0 * f0 + fm) / (eps**2)
    Fx = ood_F_true(x, omega=omega)
    F_tilde = np.einsum("...ij,...j->...i", J, Fx) + D * L
    G = np.einsum("...ik,...jk->...ij", J, J)
    return F_tilde, G


def run_ood1_unseen_warp_and_lap() -> Dict[str, object]:
    rows = []
    # Sweep 16 OOD configs: 8 detailed-balance (omega=0) vs 8 genuine non-gradient (omega in {0.6, 1.0})
    for omega in [0.0, 0.6, 1.0]:
        for alpha, beta_w in [(1.8, 0.30), (2.5, 0.40), (3.2, 0.45), (3.8, 0.50)]:
            for D in [0.15, 0.30]:
                n_grid = 81
                gx = np.linspace(-1.5, 1.5, 25)
                X1, X2 = np.meshgrid(gx, gx, indexing="ij")
                py = ood_warp_forward(np.stack([X1, X2], axis=-1), alpha, beta_w)
                y1 = np.linspace(*np.percentile(py[..., 0], [10, 90]), n_grid)
                y2 = np.linspace(*np.percentile(py[..., 1], [10, 90]), n_grid)
                Y1, Y2 = np.meshgrid(y1, y2, indexing="ij")
                Y = np.stack([Y1, Y2], axis=-1)
                Ft, G = ood_pushforward(Y, alpha, beta_w, omega, D)
                res = CovariantPullbackCurlProbe.audit_grid_field(Ft, G, D, float(y1[1] - y1[0]), float(y2[1] - y2[0]))
                res.update({"omega": omega, "alpha": alpha, "beta_w": beta_w, "D": D, "n_grid": n_grid})
                rows.append(res)

    df_ood1 = pd.DataFrame(rows)
    df_ood1.to_csv(DATA / "tier3_ood1_unseen_warp_sweep.csv", index=False)

    # ROC-AUC of eta_euc vs eta_cov distinguishing omega>0 vs omega==0 across all OOD warp configs!
    y_true = (df_ood1["omega"] > 0).astype(int).values
    auc_euc = float(roc_auc_score(y_true, df_ood1["eta_euc"].values))
    auc_det = float(roc_auc_score(y_true, df_ood1["eta_det_pb"].values))
    auc_cov = float(roc_auc_score(y_true, df_ood1["eta_cov"].values))

    # 2x grid convergence on OOD warp (n_grid=61 vs 121 at alpha=3.2, beta_w=0.45, D=0.30, omega=0)
    conv_grid = []
    for ng in [61, 121]:
        gx = np.linspace(-1.5, 1.5, 25)
        X1, X2 = np.meshgrid(gx, gx, indexing="ij")
        py = ood_warp_forward(np.stack([X1, X2], axis=-1), 3.2, 0.45)
        y1 = np.linspace(*np.percentile(py[..., 0], [10, 90]), ng)
        y2 = np.linspace(*np.percentile(py[..., 1], [10, 90]), ng)
        Y1, Y2 = np.meshgrid(y1, y2, indexing="ij")
        Ft, G = ood_pushforward(np.stack([Y1, Y2], axis=-1), 3.2, 0.45, 0.0, 0.30)
        r = CovariantPullbackCurlProbe.audit_grid_field(Ft, G, 0.30, float(y1[1] - y1[0]), float(y2[1] - y2[0]))
        r["n_grid"] = ng
        conv_grid.append(r)

    # OOD LAP 2x path-refinement convergence (n_pts = 35 vs 70) on unseen warp & unseen asymmetric double-well!
    # Find two exact minima of unseen V_asym numerically
    def find_min(x0):
        x = np.array(x0, dtype=float)
        for _ in range(800):
            x = x - 0.02 * ood_grad_V_asym(x)
        return x

    xA = find_min([-1.1, 0.5])
    xB = find_min([1.1, -0.5])
    yA = ood_warp_forward(xA, 3.0, 0.40)
    yB = ood_warp_forward(xB, 3.0, 0.40)
    chord = float(np.linalg.norm(yB - yA))

    def solve_lap_ood(ys, ye, mode, n_pts):
        T = 4.5
        dt = T / (n_pts - 1)
        tl = np.linspace(0, 1, n_pts)[:, None]
        init = (1 - tl) * ys + tl * ye
        perp = np.array([-(ye[1] - ys[1]), ye[0] - ys[0]])
        perp /= np.linalg.norm(perp) + 1e-12
        inner0 = init[1:-1] + 0.05 * np.sin(np.pi * tl[1:-1]) * perp

        def act(flat):
            path = np.vstack([ys, flat.reshape(-1, 2), ye])
            mids = 0.5 * (path[:-1] + path[1:])
            yd = (path[1:] - path[:-1]) / dt
            Fm, Gm = ood_pushforward(mids, 3.0, 0.40, 0.0, 0.0)
            diff = yd - Fm
            if mode == "euclidean":
                val = np.sum(diff**2, axis=-1)
            else:
                val = np.einsum("ni,nij,nj->n", diff, np.linalg.inv(Gm), diff)
            return float(0.5 * np.sum(val) * dt)

        res = minimize(act, inner0.ravel(), method="BFGS", options={"maxiter": 400, "gtol": 1e-6})
        return np.vstack([ys, res.x.reshape(-1, 2), ye])

    lap_conv = []
    for n_pts in [35, 70]:
        pf_e = solve_lap_ood(yA, yB, "euclidean", n_pts)
        pr_e = solve_lap_ood(yB, yA, "euclidean", n_pts)
        cl_e = np.vstack([pf_e, pr_e[1:]])
        area_e = float(0.5 * abs(np.sum(cl_e[:-1, 0] * cl_e[1:, 1] - cl_e[1:, 0] * cl_e[:-1, 1])) / chord**2)

        pf_r = solve_lap_ood(yA, yB, "riemannian", n_pts)
        pr_r = solve_lap_ood(yB, yA, "riemannian", n_pts)
        cl_r = np.vstack([pf_r, pr_r[1:]])
        area_r = float(0.5 * abs(np.sum(cl_r[:-1, 0] * cl_r[1:, 1] - cl_r[1:, 0] * cl_r[:-1, 1])) / chord**2)
        lap_conv.append({"n_pts": n_pts, "ood_lap_area_euc": area_e, "ood_lap_area_riem": area_r, "suppression": area_e / max(area_r, 1e-12)})

    return {
        "auc_euc_eq_vs_noneq": auc_euc,
        "auc_det_pb_eq_vs_noneq": auc_det,
        "auc_cov_eq_vs_noneq": auc_cov,
        "db_median_eta_euc": float(df_ood1[df_ood1["omega"] == 0]["eta_euc"].median()),
        "db_median_eta_det_pb": float(df_ood1[df_ood1["omega"] == 0]["eta_det_pb"].median()),
        "db_median_eta_cov": float(df_ood1[df_ood1["omega"] == 0]["eta_cov"].median()),
        "noneq_median_eta_cov": float(df_ood1[df_ood1["omega"] > 0]["eta_cov"].median()),
        "grid_2x_convergence": conv_grid,
        "lap_2x_convergence": lap_conv,
    }


# ============================================================================
# OOD 2: Unseen Negative-Binomial Overdispersed UMI Thinning on Gillespie CME
# ============================================================================

def run_ood2_nb_overdispersed_umi() -> Dict[str, object]:
    """Import Engine 2's exact Gillespie SSA & test unseen NB (Gamma-Poisson) overdispersed UMI capture."""
    import sys
    sys.path.insert(0, str(BASE / "scripts"))
    from engine2_gillespie_umi_validation import gillespie_advance_batch, apply_transform, estimate_grid_fields_and_curl

    rows = []
    n_cells = 18000
    dt_obs = 0.08
    p_cap = 0.20
    nb_r = 3.0  # strong technical Gamma-Poisson overdispersion!
    for sys_name in ["detailed_balance_cme", "biophysical_toggle_cme", "asymmetric_oscillator_cme"]:
        for seed in range(10):
            rng = np.random.default_rng(8100 + seed + (100 if sys_name == "biophysical_toggle_cme" else 200 if sys_name == "asymmetric_oscillator_cme" else 0))
            n1_0 = rng.integers(12, 68, size=n_cells)
            n2_0 = rng.integers(12, 68, size=n_cells)
            n1_0, n2_0 = gillespie_advance_batch(n1_0, n2_0, 0.20, sys_name, rng)
            n1_1, n2_1 = gillespie_advance_batch(n1_0, n2_0, dt_obs, sys_name, rng)
            X0 = np.column_stack([n1_0, n2_0]).astype(float)
            X1 = np.column_stack([n1_1, n2_1]).astype(float)
            dX = X1 - X0
            # Gamma-Poisson (Negative Binomial) per-cell capture rate heterogeneity!
            cell_gamma = rng.gamma(shape=nb_r, scale=1.0 / nb_r, size=(n_cells, 1))
            lam0 = np.maximum(0.05, p_cap * cell_gamma * X0)
            U0 = rng.poisson(lam0).astype(float) / (p_cap * cell_gamma)
            U1 = np.maximum(0.0, U0 + dX + rng.normal(0.0, np.sqrt(np.maximum(np.abs(dX), 0.1) * (1.0 - p_cap) / p_cap)))

            Y0 = apply_transform(U0, "log1p_plus_warp", alpha=2.8, shear=0.45)
            Y1 = apply_transform(U1, "log1p_plus_warp", alpha=2.8, shear=0.45)
            res = estimate_grid_fields_and_curl(Y0, Y1, dt_obs, n_bins=15, min_count=25)
            res.update({"system": sys_name, "seed": seed, "p_cap": p_cap, "nb_r": nb_r})
            rows.append(res)

    df_nb = pd.DataFrame(rows)
    df_nb.to_csv(DATA / "tier3_ood2_nb_umi_gillespie.csv", index=False)

    # ROC-AUC classifying genuine oscillator (1) vs detailed_balance + toggle (0) under warped NB-UMI!
    y_osc = (df_nb["system"] == "asymmetric_oscillator_cme").astype(int).values
    auc_euc = float(roc_auc_score(y_osc, df_nb["eta_euc"].values))
    auc_cov = float(roc_auc_score(y_osc, df_nb["eta_cov"].values))
    sub_db = df_nb[df_nb["system"] == "detailed_balance_cme"]
    sub_tog = df_nb[df_nb["system"] == "biophysical_toggle_cme"]
    sub_osc = df_nb[df_nb["system"] == "asymmetric_oscillator_cme"]

    return {
        "nb_dispersion_r": nb_r,
        "p_cap": p_cap,
        "db_eta_euc_med": float(sub_db["eta_euc"].median()),
        "db_eta_cov_med": float(sub_db["eta_cov"].median()),
        "db_wilcoxon_p": float(wilcoxon(sub_db["eta_euc"], sub_db["eta_cov"], alternative="greater").pvalue),
        "toggle_eta_euc_med": float(sub_tog["eta_euc"].median()),
        "toggle_eta_cov_med": float(sub_tog["eta_cov"].median()),
        "toggle_wilcoxon_p": float(wilcoxon(sub_tog["eta_euc"], sub_tog["eta_cov"], alternative="greater").pvalue),
        "osc_eta_euc_med": float(sub_osc["eta_euc"].median()),
        "osc_eta_cov_med": float(sub_osc["eta_cov"].median()),
        "roc_auc_euc_osc_vs_nonosc": auc_euc,
        "roc_auc_cov_osc_vs_nonosc": auc_cov,
    }


# ============================================================================
# OOD 3: Prospective Mechanistic Test of Separatrix-Corridor Variance Inversion
# ============================================================================

def separatrix_variance_inversion_test(
    prog_coords: np.ndarray,
    fate_s1: np.ndarray,
    fate_s2: np.ndarray,
    n_perm: int = 1000,
    seed: int = 900,
) -> Dict[str, float]:
    """
    Probe B (Separatrix-Corridor Variance Inversion Ratio rho_sep):
      Given progenitor states (n_clones, 2) and binary terminal sister fates (fate_s1, fate_s2 in {0,1}):
      Classify each independent clone as:
        - bipotent_split: fate_s1 != fate_s2
        - unipotent_0: fate_s1 == 0 and fate_s2 == 0
        - unipotent_1: fate_s1 == 1 and fate_s2 == 1
      Compute rho_sep = lam_max(Sigma_bipotent) / mean(lam_max(Sigma_uni0), lam_max(Sigma_uni1))
      and 1000-permutation null (permuting clone class labels across clones!).
    """
    cls = np.where(fate_s1 != fate_s2, 2, np.where(fate_s1 == 0, 0, 1))
    n0, n1, n2 = int(np.sum(cls == 0)), int(np.sum(cls == 1)), int(np.sum(cls == 2))
    if min(n0, n1, n2) < 15:
        return {"n_uni0": n0, "n_uni1": n1, "n_bip": n2, "rho_sep": float("nan"), "perm_p": float("nan")}

    def lam_max(arr):
        return float(np.linalg.eigvalsh(np.cov(arr, rowvar=False))[-1])

    lb = lam_max(prog_coords[cls == 2])
    l0 = lam_max(prog_coords[cls == 0])
    l1 = lam_max(prog_coords[cls == 1])
    rho_obs = lb / (0.5 * (l0 + l1))

    rng = np.random.default_rng(seed)
    perm_r = np.zeros(n_perm)
    for pi in range(n_perm):
        sh = rng.permutation(cls)
        perm_r[pi] = lam_max(prog_coords[sh == 2]) / (0.5 * (lam_max(prog_coords[sh == 0]) + lam_max(prog_coords[sh == 1])))
    perm_p = float((1 + np.sum(perm_r <= rho_obs)) / (n_perm + 1))

    # Also check transverse-axis variance specifically (axis 0)
    vb = float(np.var(prog_coords[cls == 2, 0]))
    v0 = float(np.var(prog_coords[cls == 0, 0]))
    v1 = float(np.var(prog_coords[cls == 1, 0]))

    return {
        "n_uni0": n0, "n_uni1": n1, "n_bip": n2,
        "lam_bip": lb, "lam_uni0": l0, "lam_uni1": l1,
        "rho_sep": rho_obs,
        "trans_var_ratio": vb / (0.5 * (v0 + v1)),
        "perm_null_median": float(np.median(perm_r)),
        "perm_p": perm_p,
    }


def run_ood3_separatrix_inversion_orthogonal() -> Dict[str, object]:
    """
    Test Separatrix-Corridor Variance Inversion (rho_sep < 1) prospectively across:
      (A) Continuum SDE Global Heteroclinic Flip (heterogeneous progenitor cloud straddling separatrix!)
      (B) Discrete Gillespie 3-Gene GRN (Pluri -> Mutual Toggle with heterogeneous progenitor bias!)
      (C) Real LARRY Day 2 clones (ALL, LSK, LK) — unified Probe B verification!
    """
    import sys
    sys.path.insert(0, str(BASE / "scripts"))
    from engine3_global_vs_local_bifurcations import drift_heteroclinic_flip

    # (A) Continuum SDE Global Heteroclinic Flip with heterogeneous clonal progenitor cloud (10 seeds!)
    sde_rows = []
    for seed in range(10):
        rng = np.random.default_rng(8300 + seed)
        n_clones = 800
        # Heterogeneous Day-2-like progenitor population (slightly broader transverse spread across separatrix!)
        # Mirroring biological heterogeneity in HSC/MPP progenitors before decision saddle S2:
        xy0 = np.column_stack([rng.normal(0.0, 0.45, size=n_clones), rng.normal(-0.85, 0.25, size=n_clones)])
        # Clone sisters and differentiate forward across decision saddle S2!
        xy_sis = np.vstack([xy0, xy0])
        dt = 0.015
        sq = math.sqrt(2.0 * 0.06 * dt)
        for _ in range(int(round(5.0 / dt))):
            f = drift_heteroclinic_flip(xy_sis, mu=0.0)
            y = xy_sis[:, 1]
            f[:, 1] += -(y * (y**2 - 1.44) - 1.65)
            xy_sis = xy_sis + f * dt + sq * rng.normal(size=xy_sis.shape)
            xy_sis = np.clip(xy_sis, -3.5, 3.5)
        f1 = (xy_sis[:n_clones, 0] > 0.0).astype(int)
        f2 = (xy_sis[n_clones:, 0] > 0.0).astype(int)
        res = separatrix_variance_inversion_test(xy0, f1, f2, n_perm=1000, seed=8400 + seed)
        res["seed"] = seed
        res["engine"] = "SDE_heteroclinic_flip"
        sde_rows.append(res)

    # (B) Discrete Gillespie 3-Gene GRN with heterogeneous progenitor (G1, G2) priming!
    gill_rows = []
    for seed in range(8):
        rng = np.random.default_rng(8500 + seed)
        n_clones = 700
        # Progenitor cloud with modest heterogeneity in basal (G1, G2) around P ~ 45 before differentiation signal!
        P0 = rng.poisson(45, size=n_clones)
        # Heterogeneous clonal priming around midline
        bias_c = rng.normal(0.0, 4.0, size=n_clones)
        G1_0 = rng.poisson(np.clip(8.0 - bias_c, 1.0, 22.0))
        G2_0 = rng.poisson(np.clip(8.0 + bias_c, 1.0, 22.0))
        prog_2d = np.column_stack([(G2_0 - G1_0) / 8.0, (P0 - 45.0) / 8.0])

        # Clone sisters and run exact Gillespie SSA with s_diff = 1 (P shuts off -> toggle saddle!)
        P = np.concatenate([P0, P0]).astype(np.int64)
        G1 = np.concatenate([G1_0, G1_0]).astype(np.int64)
        G2 = np.concatenate([G2_0, G2_0]).astype(np.int64)
        t = np.zeros(len(P))
        active = np.ones(len(P), dtype=bool)
        g_dec, K_p, K_g = 0.8, 20.0, 18.0
        while np.any(active):
            idx = np.where(active)[0]
            p, g1, g2 = P[idx], G1[idx], G2[idx]
            wPp = 1.5
            wPm = g_dec * p
            p_rep = 1.0 / (1.0 + (p / K_p) ** 4)
            w1p = 2.0 + p_rep * (42.0 / (1.0 + (g2 / K_g) ** 3))
            w1m = g_dec * g1
            w2p = 2.0 + p_rep * (42.0 / (1.0 + (g1 / K_g) ** 3))
            w2m = g_dec * g2
            w_tot = wPp + wPm + w1p + w1m + w2p + w2m
            tau = -np.log(np.maximum(rng.random(len(idx)), 1e-15)) / np.maximum(w_tot, 1e-12)
            t_next = t[idx] + tau
            fire = t_next <= 6.5
            if not np.any(fire):
                break
            fi = idx[fire]
            t[fi] = t_next[fire]
            u = rng.random(len(fi)) * w_tot[fire]
            c1 = wPp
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

        f1 = (G2[:n_clones] > G1[:n_clones]).astype(int)
        f2 = (G2[n_clones:] > G1[n_clones:]).astype(int)
        res = separatrix_variance_inversion_test(prog_2d, f1, f2, n_perm=1000, seed=8600 + seed)
        res["seed"] = seed
        res["engine"] = "Gillespie_3gene_flip"
        gill_rows.append(res)

    df_sep = pd.DataFrame(sde_rows + gill_rows)
    df_sep.to_csv(DATA / "tier3_ood3_separatrix_inversion.csv", index=False)

    # (C) Also run unified Probe B on real LARRY Day 2 clones (ALL, LSK, LK)
    d2 = pd.read_csv(DATA / "empirical_larry_d2_clones_nm.csv")
    larry_probe_b = {}
    for tag, sub in [("ALL", d2), ("LSK", d2[d2["d2_start_pop"] == "Lin-Kit+Sca1+"]), ("LK", d2[d2["d2_start_pop"] == "Lin-Kit+Sca1-"])]:
        # Map clone_class to synthetic binary sister pair representation matching exact classes
        f1 = np.where(sub["clone_class"] == "unipotent_Mono", 1, 0)
        f2 = np.where(sub["clone_class"].isin(["unipotent_Mono", "bipotent_split"]), 1, 0)
        coords = sub[["d2_trans", "d2_long"]].values
        larry_probe_b[tag] = separatrix_variance_inversion_test(coords, f1, f2, n_perm=1000, seed=8700)

    return {
        "SDE_heteroclinic_median_rho_sep": float(df_sep[df_sep["engine"] == "SDE_heteroclinic_flip"]["rho_sep"].median()),
        "SDE_heteroclinic_median_trans_var_ratio": float(df_sep[df_sep["engine"] == "SDE_heteroclinic_flip"]["trans_var_ratio"].median()),
        "SDE_seeds_all_below_1": bool((df_sep[df_sep["engine"] == "SDE_heteroclinic_flip"]["rho_sep"] < 1.0).all()),
        "Gillespie_3gene_median_rho_sep": float(df_sep[df_sep["engine"] == "Gillespie_3gene_flip"]["rho_sep"].median()),
        "Gillespie_3gene_median_trans_var_ratio": float(df_sep[df_sep["engine"] == "Gillespie_3gene_flip"]["trans_var_ratio"].median()),
        "Gillespie_seeds_all_below_1": bool((df_sep[df_sep["engine"] == "Gillespie_3gene_flip"]["rho_sep"] < 1.0).all()),
        "LARRY_empirical_probe_b": larry_probe_b,
    }


# ============================================================================
# OOD 4: Unified Tier-3 Probe Sensitivity & Boundary-Erosion Audit on Real Data
# ============================================================================

def run_ood4_empirical_sensitivity() -> Dict[str, object]:
    """
    Hyperparameter (k_nb in {25, 35, 50}) & Boundary-Erosion (interior 90% vs 75%)
    sensitivity audit of Probe A across Pijuan-Sala 2019 (native UMAP) and Packer 2019 (Spectral),
    plus held-out Well 1 vs Well 2 check on LARRY 2020!
    """
    import sys
    sys.path.insert(0, str(BASE / "scripts"))
    from empirical_pijuansala_umap_curl import load_pijuansala
    from empirical_packer19_celegans import load_packer_small, normalize_hvg_pca
    from empirical_larry_clonal_hematopoiesis import apply_warp_2d, kernel_field_curl_and_pullback

    sens_rows = []

    # 1. Pijuan-Sala 2019 (PCA-10 -> Native X_umap): sweep k in {25, 35, 50} and interior in {90%, 75%}
    X_pca, X_umap, df_ps = load_pijuansala()
    X10 = X_pca[:, :10]
    stage = df_ps["stage_num"].values
    # Build smooth stage-gradient in X10 once
    nn = NearestNeighbors(n_neighbors=35).fit(X10)
    dx, ix = nn.kneighbors(X10)
    v_iso = np.zeros_like(X10)
    for i in range(len(X10)):
        nb = ix[i, 1:]
        dX = X10[nb] - X10[i]
        dt = stage[nb] - stage[i]
        w = np.exp(-0.5 * (dx[i, 1:] / (np.median(dx[i, 1:]) + 1e-9)) ** 2)
        WdX = dX * w[:, None]
        A = WdX.T @ dX + 1e-2 * (np.trace(WdX.T @ dX) / 10) * np.eye(10)
        v_iso[i] = np.linalg.solve(A, WdX.T @ dt)
    v_sm = np.array([(np.exp(-0.5 * (dx[i] / (np.median(dx[i, 1:]) + 1e-9)) ** 2) / np.sum(np.exp(-0.5 * (dx[i] / (np.median(dx[i, 1:]) + 1e-9)) ** 2))) @ v_iso[ix[i]] for i in range(len(X10))])

    for k_nb, int_pct in [(25, 90.0), (35, 90.0), (50, 90.0), (35, 75.0)]:
        r = CovariantPullbackCurlProbe.audit_point_cloud(X10, X_umap, v_sm, k_nb=k_nb, interior_pct=int_pct, n_perm=500, seed=9100 + k_nb)
        r["dataset"] = "PijuanSala19_UMAP"
        sens_rows.append(r)

    # 2. Packer 2019 C. elegans (PCA-10 -> Spectral_Laplacian): sweep k in {25, 35, 50} and interior in {90%, 75%}
    X_sp, df_pk, _ = load_packer_small()
    _, X_pk_pca = normalize_hvg_pca(X_sp, n_hvg=1000, n_pcs=12)
    rng = np.random.default_rng(5100)
    keep_idx = []
    for _, grp in df_pk.groupby("batch"):
        keep_idx.extend(rng.choice(grp.index.values, size=min(len(grp), 350), replace=False).tolist())
    keep_idx = np.sort(np.array(keep_idx))
    Xp10 = X_pk_pca[keep_idx, :10]
    t_pk = df_pk["embryo_time"].values[keep_idx]
    Y_pk_spec = SpectralEmbedding(n_neighbors=25, n_components=2, random_state=42).fit_transform(Xp10)
    nn_p = NearestNeighbors(n_neighbors=35).fit(Xp10)
    dx_p, ix_p = nn_p.kneighbors(Xp10)
    vp = np.zeros_like(Xp10)
    for i in range(len(Xp10)):
        nb = ix_p[i, 1:]
        dX = Xp10[nb] - Xp10[i]
        dt = t_pk[nb] - t_pk[i]
        w = np.exp(-0.5 * (dx_p[i, 1:] / (np.median(dx_p[i, 1:]) + 1e-9)) ** 2)
        WdX = dX * w[:, None]
        A = WdX.T @ dX + 1e-2 * (np.trace(WdX.T @ dX) / 10) * np.eye(10)
        vp[i] = np.linalg.solve(A, WdX.T @ dt)
    vp_sm = np.array([(np.exp(-0.5 * (dx_p[i] / (np.median(dx_p[i, 1:]) + 1e-9)) ** 2) / np.sum(np.exp(-0.5 * (dx_p[i] / (np.median(dx_p[i, 1:]) + 1e-9)) ** 2))) @ vp[ix_p[i]] for i in range(len(Xp10))])

    for k_nb, int_pct in [(25, 90.0), (35, 90.0), (50, 90.0), (35, 75.0)]:
        r = CovariantPullbackCurlProbe.audit_point_cloud(Xp10, Y_pk_spec, vp_sm, k_nb=k_nb, interior_pct=int_pct, n_perm=500, seed=9200 + k_nb)
        r["dataset"] = "Packer19_Spectral"
        sens_rows.append(r)

    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(DATA / "tier3_ood4_empirical_sensitivity.csv", index=False)

    # 3. LARRY 2020 Held-Out Biological Replicate Split: Well 1 vs Well 2 (independent culture wells!)
    trans = pd.read_csv(DATA / "empirical_larry_clonal_transitions.csv")
    well_rows = []
    for well_id in [1, 2]:
        sub = trans[trans["well_t2"] == well_id]
        for alpha, shear, tag in [(1.0, 0.0, "native"), (2.5, 0.35, "warped2.5")]:
            Y0 = apply_warp_2d(sub[["x0", "y0"]].values, alpha, shear)
            Y1 = apply_warp_2d(sub[["x1", "y1"]].values, alpha, shear)
            r = kernel_field_curl_and_pullback(Y0, Y1, sub["dt"].values, n_bins=12, min_ess=15.0, bw_frac=0.26)
            well_rows.append({
                "well": well_id,
                "layout": tag,
                "n_transitions": len(sub),
                "median_kappa_D": r["median_kappa_D"],
                "eta_euc": r["eta_euc"],
                "eta_cov": r["eta_cov"],
                "suppression": r["eta_euc"] / max(r["eta_cov"], 1e-12),
            })
    df_wells = pd.DataFrame(well_rows)
    df_wells.to_csv(DATA / "tier3_ood4_larry_heldout_wells.csv", index=False)

    return {
        "sensitivity_table": sens_rows,
        "larry_heldout_wells": well_rows,
    }


def main() -> None:
    print("=== Tier-3 Custom Diagnostic Probe & Stage 3 OOD / Convergence Audit ===")
    ood1 = run_ood1_unseen_warp_and_lap()
    print("\n[OOD 1] Unseen Exp-Trig Warp + Asymmetric Potential + 2x Grid/LAP Convergence:")
    print(json.dumps(ood1, indent=2))

    ood2 = run_ood2_nb_overdispersed_umi()
    print("\n[OOD 2] Unseen Negative-Binomial Overdispersed UMI Thinning (r=3, p_cap=0.20) on Gillespie CME:")
    print(json.dumps(ood2, indent=2))

    ood3 = run_ood3_separatrix_inversion_orthogonal()
    print("\n[OOD 3] Prospective Separatrix-Corridor Variance Inversion (SDE + Gillespie 3-Gene + LARRY):")
    print(json.dumps(ood3, indent=2))

    ood4 = run_ood4_empirical_sensitivity()
    print("\n[OOD 4] Empirical Sensitivity (k_nb & Boundary Erosion) + LARRY Held-Out Wells:")
    print(pd.DataFrame(ood4["sensitivity_table"])[["dataset", "k_nb", "interior_pct", "median_kappa", "eta_euc", "eta_cov", "suppression_ratio", "perm_p"]].to_string(index=False))
    print(pd.DataFrame(ood4["larry_heldout_wells"]).to_string(index=False))

    summary = {"ood1_unseen_warp_lap": ood1, "ood2_nb_umi_cme": ood2, "ood3_separatrix_inversion": ood3, "ood4_empirical_sensitivity": ood4}
    (DATA / "tier3_probe_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved data/tier3_probe_summary.json")


if __name__ == "__main__":
    main()
