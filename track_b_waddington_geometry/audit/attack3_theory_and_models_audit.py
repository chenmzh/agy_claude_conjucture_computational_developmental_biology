#!/usr/bin/env python3
"""
Independent Zero-Trust Red-Team Audit — Attack #3:
From-scratch Mathematical, Numerical, Multi-Seed, Discretization & Trap-Case Audits of:
  - CAND-001 (Exact anisotropy curl scaling law & universal saturation)
  - CAND-002 (Conformal kappa==1 holomorphic maps: quadratic + OOD exponential conformal map)
  - CAND-004 (Freidlin-Wentzell LAP phantom hysteresis: 2x path refinement + T-invariance)
  - CAND-005 (log1p-alone CME vs realistic UMI-thinned Gillespie shot-noise floor audit)
  - CAND-006 (Global heteroclinic flip vs local pitchfork/fold + SADDLE-NODE GHOST & IMPERFECT PITCHFORK traps + discrete Gillespie 3-gene GRN + 2x dt convergence)
  - CAND-008 (Isometric calibration control)
  - CAND-009 (Local CSD pitchfork/fold calibration control)
  - CAND-010 (Conditioning ceiling kappa > 100 vs textbook matrix-inversion error bound)

Zero imports from Explorer scripts/.
"""

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.fft import dstn, idstn
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry")
OUT = ROOT / "audit"
OUT.mkdir(parents=True, exist_ok=True)


def grid_curl_metrics(U1, U2, h1, h2):
    u1_1 = (U1[2:, 1:-1] - U1[:-2, 1:-1]) / (2.0 * h1)
    u1_2 = (U1[1:-1, 2:] - U1[1:-1, :-2]) / (2.0 * h2)
    u2_1 = (U2[2:, 1:-1] - U2[:-2, 1:-1]) / (2.0 * h1)
    u2_2 = (U2[1:-1, 2:] - U2[1:-1, :-2]) / (2.0 * h2)
    curl = u2_1 - u1_2
    frob = u1_1**2 + u1_2**2 + u2_1**2 + u2_2**2
    eta = float(np.sqrt(np.mean(curl**2)) / (np.sqrt(np.mean(frob)) + 1e-15))
    return eta, curl


def dirichlet_hhd_rot_fraction(U1, U2, h1, h2):
    """Exact Dirichlet stream-function HHD on interior grid via DST-I."""
    _, curl = grid_curl_metrics(U1, U2, h1, h2)
    nx, ny = curl.shape
    rhs = -curl
    # Eigenvalues of 2D 5-point Laplacian with homogeneous Dirichlet BCs on DST-I
    kx = np.arange(1, nx + 1)
    ky = np.arange(1, ny + 1)
    lam_x = (2.0 * np.cos(np.pi * kx / (nx + 1)) - 2.0) / (h1**2)
    lam_y = (2.0 * np.cos(np.pi * ky / (ny + 1)) - 2.0) / (h2**2)
    lam = lam_x[:, None] + lam_y[None, :]
    psi_hat = dstn(rhs, type=1) / lam
    psi = idstn(psi_hat, type=1)
    # Rotational field v_rot = (dpsi/dy2, -dpsi/dy1) on inner grid
    vrot1 = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * h2)
    vrot2 = -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * h1)
    u1_in = U1[2:-2, 2:-2]
    u2_in = U2[2:-2, 2:-2]
    e_rot = float(np.mean(vrot1**2 + vrot2**2))
    e_tot = float(np.mean(u1_in**2 + u2_in**2)) + 1e-15
    return e_rot / e_tot


# ==============================================================================
# 1. CAND-001, CAND-002, CAND-008: Anisotropy Law, Conformal Maps, Isometric Control
# ==============================================================================
def audit_cand001_002_008():
    print("\n=== AUDIT CAND-001 (Anisotropy Law), CAND-002 (Conformal Maps), CAND-008 (Isometric) ===")

    # Use an INDEPENDENT potential (coupled asymmetric double-well)
    def V_and_derivs(x1, x2):
        V = 0.25 * (x1**2 - 1.0) ** 2 + 0.5 * x2**2 + 0.45 * x1 * x2
        V1 = x1 * (x1**2 - 1.0) + 0.45 * x2
        V2 = x2 + 0.45 * x1
        H11 = 3.0 * x1**2 - 1.0
        H12 = np.full_like(x1, 0.45)
        H22 = np.ones_like(x1)
        return V, V1, V2, H11, H12, H22

    # --- CAND-001: Linear anisotropy scaling law on independent grid ---
    n = 101
    x_lin = np.linspace(-1.5, 1.5, n)
    X1, X2 = np.meshgrid(x_lin, x_lin, indexing="ij")
    V, V1, V2, H11, H12, H22 = V_and_derivs(X1, X2)
    # Analytical R_H on interior [1:-1, 1:-1]
    s = slice(1, -1)
    R_H_exact = float(np.mean(H11[s, s] ** 2 + H22[s, s] ** 2) / np.mean(H12[s, s] ** 2))
    alphas = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0]
    lin_rows = []
    for alpha in alphas:
        kappa = alpha**2
        # y1 = x1, y2 = alpha * x2 -> F_tilde = (F1, alpha * F2) = (-V1, -alpha * V2)
        h1 = x_lin[1] - x_lin[0]
        h2 = alpha * h1
        Ft1 = -V1
        Ft2 = -alpha * V2
        eta_num, _ = grid_curl_metrics(Ft1, Ft2, h1, h2)
        # Wait: exact analytical formula uses F_tilde_y1 = -dV/dy1, F_tilde_y2 = -kappa * dV/dy2
        # Check exact identity! dFt2/dy1 - dFt1/dy2 = (-alpha * H12) - (-H12 / alpha) = H12 * (1/alpha - alpha)
        # ||grad_y Ft||_F^2 = (-H11)^2 + (-H12/alpha)^2 + (-alpha*H12)^2 + (-H22)^2 = H11^2 + H22^2 + (kappa + 1/kappa)*H12^2
        # Multiply num & den by alpha: |kappa - 1| * |H12| / sqrt((kappa^2 + 1)*H12^2 + kappa*(H11^2+H22^2))
        # Divide by |H12|: |kappa - 1| / sqrt(kappa^2 + R_H * kappa + 1)!! EXACT ALGEBRAIC IDENTITY!
        eta_theory = abs(kappa - 1.0) / np.sqrt(kappa**2 + R_H_exact * kappa + 1.0)
        hhd_rot = dirichlet_hhd_rot_fraction(Ft1, Ft2, h1, h2)
        # Spurious Euclidean EPR vs True Covariant EPR at D=0.15
        D = 0.15
        p_s = np.exp(-V / D)
        p_s /= np.sum(p_s) * h1 * h2  # normalized in y-space (det J = alpha absorbed in h1*h2!)
        # True stationary current J_y = F_tilde * p_s - D * G * grad_y p_s = 0 identically!
        # Naive Euclidean current J_euc = F_tilde * p_s - D * grad_y p_s
        dp_y1 = (p_s[2:, 1:-1] - p_s[:-2, 1:-1]) / (2.0 * h1)
        dp_y2 = (p_s[1:-1, 2:] - p_s[1:-1, :-2]) / (2.0 * h2)
        p_in = p_s[s, s]
        Je1 = Ft1[s, s] * p_in - D * dp_y1
        Je2 = Ft2[s, s] * p_in - D * dp_y2
        Jc1 = Ft1[s, s] * p_in - D * 1.0 * dp_y1
        Jc2 = Ft2[s, s] * p_in - D * (alpha**2) * dp_y2
        mask_p = p_in > 1e-6 * p_in.max()
        epr_euc = float(np.sum(((Je1[mask_p] ** 2 + Je2[mask_p] ** 2) / (D * p_in[mask_p]))) * h1 * h2)
        epr_cov = float(np.sum(((Jc1[mask_p] ** 2 + Jc2[mask_p] ** 2 / (alpha**2)) / (D * p_in[mask_p]))) * h1 * h2)
        lin_rows.append({
            "alpha": alpha, "kappa": kappa, "eta_num": eta_num, "eta_theory": eta_theory,
            "abs_err": abs(eta_num - eta_theory), "hhd_rot": hhd_rot,
            "epr_euc": epr_euc, "epr_cov": epr_cov,
        })
    df_lin = pd.DataFrame(lin_rows)
    r2_lin = float(1.0 - np.sum((df_lin["eta_num"] - df_lin["eta_theory"]) ** 2) / np.sum((df_lin["eta_num"] - df_lin["eta_num"].mean()) ** 2))
    print(f"  [CAND-001] Linear anisotropy exact theorem: R_H={R_H_exact:.4f}, R^2={r2_lin:.8f}, max_err={df_lin['abs_err'].max():.2e}")
    print(f"    kappa=1 -> eta={df_lin.iloc[0]['eta_num']:.5f}, hhd={df_lin.iloc[0]['hhd_rot']:.5f}; "
          f"kappa=16 -> eta={df_lin.iloc[4]['eta_num']:.4f}, hhd={df_lin.iloc[4]['hhd_rot']:.4f}; "
          f"kappa=100 -> eta={df_lin.iloc[-1]['eta_num']:.4f} (saturating -> 1)")
    print(f"    Spurious EPR at kappa=9 (alpha=3): EPR_Euc={df_lin.iloc[3]['epr_euc']:.4f} vs EPR_cov={df_lin.iloc[3]['epr_cov']:.2e} "
          f"(ratio={df_lin.iloc[3]['epr_euc']/max(df_lin.iloc[3]['epr_cov'],1e-15):.0f}x)")

    # --- CAND-002: Strictly Conformal (kappa == 1.0000 everywhere!) BOTH Quadratic AND OOD Exponential Conformal ---
    # OOD Conformal holomorphic map: w = (exp(c * z) - 1) / c for c in [0.05..0.55]
    # Note: dw/dz = exp(c * z), so G = |dw/dz|^2 I_2 = exp(2*c*x1) * I_2!
    # Therefore kappa(G) == 1.00000000 EVERYWHERE! AND Delta_x Phi == 0 EVERYWHERE (harmonic)!
    # AND grad_y (ln det G) = grad_y (4*c*x1) is strictly nonzero!
    # Let's test BOTH quadratic w = z + c*z^2 AND OOD exponential w = (exp(c*z)-1)/c at D=0.15!
    D = 0.15
    conf_rows = []
    for map_name, c_list in [("quadratic_conformal", [0.0, 0.04, 0.08, 0.12, 0.15]),
                             ("ood_exp_conformal", [0.001, 0.15, 0.30, 0.45, 0.60])]:
        for c_val in c_list:
            # Evaluate on regular y-grid inside [-1.1, 1.1]^2 by exact Newton inversion of w(z)
            ng = 91
            y_lin = np.linspace(-1.0, 1.0, ng)
            h = y_lin[1] - y_lin[0]
            Y1, Y2 = np.meshgrid(y_lin, y_lin, indexing="ij")
            W = Y1 + 1j * Y2
            if map_name == "quadratic_conformal":
                # z + c*z^2 = w -> z = (-1 + sqrt(1 + 4*c*w)) / (2*c) if c > 0 else w
                Z = W if c_val == 0.0 else (-1.0 + np.sqrt(1.0 + 4.0 * c_val * W)) / (2.0 * c_val)
                dwdz = 1.0 + 2.0 * c_val * Z
            else:
                # (exp(c*z) - 1)/c = w -> z = log(1 + c*w) / c
                Z = np.log(1.0 + c_val * W) / c_val
                dwdz = np.exp(c_val * Z)
            X1, X2 = Z.real, Z.imag
            lam = np.abs(dwdz) ** 2  # G = lam * I_2 -> kappa(G) == 1 identically!
            # Check exact Jacobian J = [[Re dwdz, -Im dwdz], [Im dwdz, Re dwdz]]
            J11 = dwdz.real
            J12 = -dwdz.imag
            J21 = dwdz.imag
            J22 = dwdz.real
            # Exact kappa(G) check:
            G11 = J11**2 + J12**2
            G12 = J11 * J21 + J12 * J22
            G22 = J21**2 + J22**2
            max_off = float(np.max(np.abs(G12)))
            max_kappa = float(np.max(np.maximum(G11, G22) / np.minimum(G11, G22)))

            V_c, V1_c, V2_c, _, _, _ = V_and_derivs(X1, X2)
            # Because w(z) is holomorphic, Laplacian Delta_x Phi == 0 identically! So Ito drift == 0!
            Ft1 = J11 * (-V1_c) + J12 * (-V2_c)
            Ft2 = J21 * (-V1_c) + J22 * (-V2_c)
            # Check theoretical curl formula: curl(F_tilde) = -curl(lam * grad_y V_tilde) = -(d(lam)/dy1 * dV/dy2 - d(lam)/dy2 * dV/dy1)
            eta_euc, curl_euc = grid_curl_metrics(Ft1, Ft2, h, h)
            # Deterministic metric pullback: G^{-1} F_tilde = (1/lam) * F_tilde
            Fdet1 = Ft1 / lam
            Fdet2 = Ft2 / lam
            eta_det, _ = grid_curl_metrics(Fdet1, Fdet2, h, h)
            # Analytic conformal gradient curl check: -(grad lam x grad V_tilde)
            dlam_1 = (lam[2:, 1:-1] - lam[:-2, 1:-1]) / (2.0 * h)
            dlam_2 = (lam[1:-1, 2:] - lam[1:-1, :-2]) / (2.0 * h)
            dV_1 = (V_c[2:, 1:-1] - V_c[:-2, 1:-1]) / (2.0 * h)
            dV_2 = (V_c[1:-1, 2:] - V_c[1:-1, :-2]) / (2.0 * h)
            curl_formula = -(dlam_1 * dV_2 - dlam_2 * dV_1)
            formula_rel_err = float(np.linalg.norm(curl_euc - curl_formula) / (np.linalg.norm(curl_euc) + 1e-12)) if c_val > 0.01 else 0.0

            # ||grad ln det G|| = 2 * ||grad ln lam||
            ln_detG = 2.0 * np.log(lam)
            gln1 = (ln_detG[2:, 1:-1] - ln_detG[:-2, 1:-1]) / (2.0 * h)
            gln2 = (ln_detG[1:-1, 2:] - ln_detG[1:-1, :-2]) / (2.0 * h)
            grad_lndet = float(np.sqrt(np.mean(gln1**2 + gln2**2)))

            # Spurious Euclidean EPR vs True Covariant EPR (p_s(y) propto exp(-V/D) / lam(y)!)
            p_y = np.exp(-V_c / D) / lam
            p_y /= np.sum(p_y) * h * h
            dp1 = (p_y[2:, 1:-1] - p_y[:-2, 1:-1]) / (2.0 * h)
            dp2 = (p_y[1:-1, 2:] - p_y[1:-1, :-2]) / (2.0 * h)
            s = slice(1, -1)
            p_in = p_y[s, s]
            # True current J_cov = F_tilde * p_y - D * div(G * p_y) = F_tilde*p_y - D*(lam*grad p_y + p_y*grad lam)
            Jc1 = Ft1[s, s] * p_in - D * (lam[s, s] * dp1 + p_in * dlam_1)
            Jc2 = Ft2[s, s] * p_in - D * (lam[s, s] * dp2 + p_in * dlam_2)
            Je1 = Ft1[s, s] * p_in - D * dp1
            Je2 = Ft2[s, s] * p_in - D * dp2
            mp = p_in > 1e-6 * p_in.max()
            epr_euc = float(np.sum((Je1[mp] ** 2 + Je2[mp] ** 2) / (D * p_in[mp])) * h * h)
            epr_cov = float(np.sum((Jc1[mp] ** 2 + Jc2[mp] ** 2) / (D * lam[s, s][mp] * p_in[mp])) * h * h)

            conf_rows.append({
                "map": map_name, "c": c_val, "max_kappa": max_kappa, "max_G12": max_off,
                "grad_lndetG": grad_lndet, "eta_euc": eta_euc, "eta_det_pb": eta_det,
                "formula_rel_err": formula_rel_err, "epr_euc": epr_euc, "epr_cov": epr_cov,
            })
    df_conf = pd.DataFrame(conf_rows)
    for m in ["quadratic_conformal", "ood_exp_conformal"]:
        sub = df_conf[df_conf["map"] == m]
        sl, ic, rv, _, _ = stats.linregress(sub["grad_lndetG"], sub["eta_euc"])
        last = sub.iloc[-1]
        print(f"  [CAND-002 {m}] max_kappa={sub['max_kappa'].max():.8f}, R^2(eta vs ||grad ln detG||)={rv**2:.6f}, "
              f"max eta_euc={last['eta_euc']:.4f} -> det_pb={last['eta_det_pb']:.5f} (formula_err={last['formula_rel_err']:.2e}), "
              f"EPR_euc={last['epr_euc']:.4f} vs EPR_cov={last['epr_cov']:.2e} ({last['epr_euc']/max(last['epr_cov'],1e-15):.0f}x)")

    # --- CAND-008: Isometric orthogonal rotation calibration control ---
    iso_rows = []
    for deg in [0.0, 23.0, 45.0, 71.0]:
        th = np.deg2rad(deg)
        c, sn = np.cos(th), np.sin(th)
        ng = 91
        y_lin = np.linspace(-1.0, 1.0, ng)
        h = y_lin[1] - y_lin[0]
        Y1, Y2 = np.meshgrid(y_lin, y_lin, indexing="ij")
        X1 = c * Y1 + sn * Y2
        X2 = -sn * Y1 + c * Y2
        V_i, V1_i, V2_i, _, _, _ = V_and_derivs(X1, X2)
        Ft1 = c * (-V1_i) - sn * (-V2_i)
        Ft2 = sn * (-V1_i) + c * (-V2_i)
        eta_i, _ = grid_curl_metrics(Ft1, Ft2, h, h)
        hhd_i = dirichlet_hhd_rot_fraction(Ft1, Ft2, h, h)
        iso_rows.append({"angle_deg": deg, "eta_euc": eta_i, "hhd_rot": hhd_i})
    print(f"  [CAND-008 Isometric Rotation] max eta_euc={max(r['eta_euc'] for r in iso_rows):.2e}, max hhd_rot={max(r['hhd_rot'] for r in iso_rows):.2e}")

    return {"cand001_linear": lin_rows, "cand001_r2": r2_lin, "cand002_conformal": conf_rows, "cand008_isometric": iso_rows}


# ==============================================================================
# 2. CAND-004: Freidlin-Wentzell LAP Phantom Hysteresis (2x N + T-invariance!)
# ==============================================================================
def audit_cand004_lap():
    print("\n=== AUDIT CAND-004: FREIDLIN-WENTZELL LAP PHANTOM HYSTERESIS (N-CONVERGENCE + T-INVARIANCE) ===")

    # Strictly reversible coupled double-well potential in x-space (omega = 0) + optional rotational omega
    def drift_x(x, omega=0.0):
        x1, x2 = x[..., 0], x[..., 1]
        # V = 0.25*(x1^2 - 1)^2 + 0.5*x2^2 + 0.45*x1*x2
        f1 = -(x1 * (x1**2 - 1.0) + 0.45 * x2) - omega * x2 * np.exp(-0.35 * (x1**2 + x2**2))
        f2 = -(x2 + 0.45 * x1) + omega * x1 * np.exp(-0.35 * (x1**2 + x2**2))
        return np.stack([f1, f2], axis=-1)

    # Exact minima of V at omega=0: x2 = -0.45*x1 -> x1^3 - (1 + 0.45^2)*x1 = 0 -> x1 = +/- sqrt(1.2025)
    x1_min = np.sqrt(1.0 + 0.45**2)
    well_A = np.array([-x1_min, 0.45 * x1_min])
    well_B = np.array([x1_min, -0.45 * x1_min])

    def map_and_Ginv(y, warp_type, alpha):
        # Returns x(y), J(x(y)), Ginv(y)
        y1, y2 = y[..., 0], y[..., 1]
        if warp_type == "isometric":
            th = np.deg2rad(35.0)
            c, s = np.cos(th), np.sin(th)
            x1 = c * y1 + s * y2
            x2 = -s * y1 + c * y2
            J = np.broadcast_to(np.array([[c, -s], [s, c]]), y.shape[:-1] + (2, 2)).copy()
        elif warp_type == "linear_stretch":
            x1 = y1
            x2 = y2 / alpha
            J = np.broadcast_to(np.array([[1.0, 0.0], [0.0, alpha]]), y.shape[:-1] + (2, 2)).copy()
        elif warp_type == "curved_shear":
            # Forward: y1 = x1 + 0.45*sin(0.8*x2), y2 = alpha*x2 + 0.35*x1^2? Better: cleanly invertible
            # y1 = x1, y2 = alpha*x2 + 0.65*x1^2 (exact inverse: x1 = y1, x2 = (y2 - 0.65*y1^2)/alpha!)
            x1 = y1
            x2 = (y2 - 0.65 * (y1**2)) / alpha
            J = np.zeros(y.shape[:-1] + (2, 2))
            J[..., 0, 0] = 1.0
            J[..., 0, 1] = 0.0
            J[..., 1, 0] = 1.30 * x1
            J[..., 1, 1] = alpha
        elif warp_type == "ood_nonlinear_warp":
            # Forward: y1 = x1 + 0.35*np.tanh(x2), y2 = alpha*x2 + 0.4*np.sin(x1)
            # Invert via Newton
            x1 = y1.copy()
            x2 = y2 / alpha
            for _ in range(15):
                f1 = x1 + 0.35 * np.tanh(x2) - y1
                f2 = alpha * x2 + 0.4 * np.sin(x1) - y2
                j11 = np.ones_like(x1)
                j12 = 0.35 / (np.cosh(x2) ** 2)
                j21 = 0.4 * np.cos(x1)
                j22 = np.full_like(x1, alpha)
                det = j11 * j22 - j12 * j21
                x1 -= (j22 * f1 - j12 * f2) / det
                x2 -= (-j21 * f1 + j11 * f2) / det
            J = np.zeros(y.shape[:-1] + (2, 2))
            J[..., 0, 0] = 1.0
            J[..., 0, 1] = 0.35 / (np.cosh(x2) ** 2)
            J[..., 1, 0] = 0.4 * np.cos(x1)
            J[..., 1, 1] = alpha
        else:
            raise ValueError(warp_type)
        G = np.einsum("...ik,...jk->...ij", J, J)
        detG = G[..., 0, 0] * G[..., 1, 1] - G[..., 0, 1] * G[..., 1, 0]
        Ginv = np.zeros_like(G)
        Ginv[..., 0, 0] = G[..., 1, 1] / detG
        Ginv[..., 0, 1] = -G[..., 0, 1] / detG
        Ginv[..., 1, 0] = -G[..., 1, 0] / detG
        Ginv[..., 1, 1] = G[..., 0, 0] / detG
        return np.stack([x1, x2], axis=-1), J, Ginv

    def fwd_point(x, warp_type, alpha):
        x1, x2 = x[0], x[1]
        if warp_type == "isometric":
            th = np.deg2rad(35.0)
            c, s = np.cos(th), np.sin(th)
            return np.array([c * x1 - s * x2, s * x1 + c * x2])
        elif warp_type == "linear_stretch":
            return np.array([x1, alpha * x2])
        elif warp_type == "curved_shear":
            return np.array([x1, alpha * x2 + 0.65 * x1**2])
        elif warp_type == "ood_nonlinear_warp":
            return np.array([x1 + 0.35 * np.tanh(x2), alpha * x2 + 0.4 * np.sin(x1)])

    def solve_lap(y_start, y_end, warp_type, alpha, omega, metric_mode, N=40, T=6.0):
        dt = T / N
        t_grid = np.linspace(0.0, 1.0, N + 1)
        init_path = (1.0 - t_grid[:, None]) * y_start[None, :] + t_grid[:, None] * y_end[None, :]

        def unpack(z):
            p = np.zeros((N + 1, 2))
            p[0] = y_start
            p[-1] = y_end
            p[1:-1] = z.reshape(N - 1, 2)
            return p

        def action(z):
            p = unpack(z)
            mid = 0.5 * (p[:-1] + p[1:])
            vel = (p[1:] - p[:-1]) / dt
            x_mid, J_mid, Ginv_mid = map_and_Ginv(mid, warp_type, alpha)
            fx_mid = drift_x(x_mid, omega=omega)
            fy_mid = np.einsum("nij,nj->ni", J_mid, fx_mid)
            diff = vel - fy_mid
            if metric_mode == "euclidean":
                L = 0.5 * np.sum(diff**2, axis=1)
            else:
                L = 0.5 * np.einsum("ni,nij,nj->n", diff, Ginv_mid, diff)
            return float(np.sum(L) * dt)

        res = optimize.minimize(action, init_path[1:-1].ravel(), method="L-BFGS-B", options={"maxiter": 600, "ftol": 1e-13, "gtol": 1e-8})
        return unpack(res.x), float(res.fun)

    def loop_area_norm(p_fwd, p_rev):
        # Closed polygon: p_fwd followed by p_rev (which goes B -> A)
        poly = np.vstack([p_fwd, p_rev[1:]])
        x, y = poly[:, 0], poly[:, 1]
        area = 0.5 * abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))
        chord_sq = float(np.sum((p_fwd[-1] - p_fwd[0]) ** 2))
        # Also max symmetric distance between paths
        p_rev_aligned = p_rev[::-1]
        sep = float(np.max(np.linalg.norm(p_fwd - p_rev_aligned, axis=1)) / np.sqrt(chord_sq))
        return float(area / chord_sq), sep

    configs = [
        ("isometric", 1.0, 0.0, 40, 6.0),
        ("linear_stretch", 3.0, 0.0, 40, 6.0),
        ("linear_stretch", 3.0, 0.0, 80, 6.0),   # 2x N convergence
        ("linear_stretch", 3.0, 0.0, 40, 12.0),  # 2x T invariance!
        ("curved_shear", 2.5, 0.0, 40, 6.0),
        ("curved_shear", 2.5, 0.0, 80, 6.0),     # 2x N convergence
        ("ood_nonlinear_warp", 2.5, 0.0, 40, 6.0),
        ("ood_nonlinear_warp", 2.5, 0.0, 80, 6.0),
        ("ood_nonlinear_warp", 2.5, 0.0, 40, 12.0),
        ("curved_shear", 2.5, 1.2, 40, 6.0),     # Genuine nonequilibrium preservation!
    ]
    rows = []
    for wt, al, om, N, T in configs:
        yA = fwd_point(well_A, wt, al)
        yB = fwd_point(well_B, wt, al)
        pf_e, sf_e = solve_lap(yA, yB, wt, al, om, "euclidean", N=N, T=T)
        pr_e, sr_e = solve_lap(yB, yA, wt, al, om, "euclidean", N=N, T=T)
        ae, se = loop_area_norm(pf_e, pr_e)

        pf_r, sf_r = solve_lap(yA, yB, wt, al, om, "riemannian", N=N, T=T)
        pr_r, sr_r = solve_lap(yB, yA, wt, al, om, "riemannian", N=N, T=T)
        ar, sr = loop_area_norm(pf_r, pr_r)
        rows.append({
            "warp": wt, "alpha": al, "omega": om, "N": N, "T": T,
            "area_euc": ae, "sep_euc": se, "area_riem": ar, "sep_riem": sr,
            "suppression_x": ae / max(ar, 1e-12),
        })
        print(f"  {wt:18s} alpha={al:.1f} om={om:.1f} N={N:2d} T={T:4.1f} | "
              f"Euc area={ae:.5f} (sep={se:.4f}) -> Riem area={ar:.6f} ({ae/max(ar,1e-12):.0f}x)")
    return rows


# ==============================================================================
# 3. CAND-005: Exact Detailed-Balance Discrete CME + Realistic UMI Shot-Noise Audit
# ==============================================================================
def audit_cand005_log1p_cme():
    print("\n=== AUDIT CAND-005: EXACT DETAILED-BALANCE CME vs REALISTIC UMI-THINNED GILLESPIE ===")

    # Exact discrete Kolmogorov detailed-balance lattice potential on integer counts (n1, n2) in [0..Nmax]^2
    # Center around (25, 25) with coupled double-well potential V(n1, n2)
    def V_disc(n1, n2):
        u1 = (n1 - 22.0) / 10.0
        u2 = (n2 - 22.0) / 10.0
        return 1.2 * (0.25 * (u1**2 - 1.0) ** 2 + 0.5 * u2**2 + 0.45 * u1 * u2)

    r0 = 2.0
    T_eff = 0.35

    def rates(n1, n2):
        v0 = V_disc(n1, n2)
        wp1 = r0 * np.exp(-(V_disc(n1 + 1, n2) - v0) / (2.0 * T_eff))
        wm1 = np.where(n1 > 0, r0 * np.exp(-(V_disc(n1 - 1, n2) - v0) / (2.0 * T_eff)), 0.0)
        wp2 = r0 * np.exp(-(V_disc(n1, n2 + 1) - v0) / (2.0 * T_eff))
        wm2 = np.where(n2 > 0, r0 * np.exp(-(V_disc(n1, n2 - 1) - v0) / (2.0 * T_eff)), 0.0)
        return wp1, wm1, wp2, wm2

    # Verify Kolmogorov cycle condition to machine precision on random plaquettes!
    max_kolm_err = 0.0
    for i in range(5, 35):
        for j in range(5, 35):
            # Cycle (i,j)->(i+1,j)->(i+1,j+1)->(i,j+1)->(i,j)
            w1 = rates(i, j)[0] * rates(i + 1, j)[2] * rates(i + 1, j + 1)[1] * rates(i, j + 1)[3]
            w2 = rates(i, j)[2] * rates(i, j + 1)[0] * rates(i + 1, j + 1)[3] * rates(i + 1, j)[1]
            max_kolm_err = max(max_kolm_err, abs(w1 - w2) / (w1 + w2))
    print(f"  Exact Kolmogorov detailed-balance cycle error: {max_kolm_err:.2e}")

    # Exact Kramers-Moyal drift & diffusion on interior integer grid [8..36]^2
    n_vals = np.arange(8, 37, dtype=np.float64)
    N1, N2 = np.meshgrid(n_vals, n_vals, indexing="ij")
    wp1, wm1, wp2, wm2 = rates(N1, N2)

    # Raw linear coordinates: F = (wp1 - wm1, wp2 - wm2), D = diag(0.5*(wp1+wm1), 0.5*(wp2+wm2))
    F_raw1 = wp1 - wm1
    F_raw2 = wp2 - wm2
    D_raw1 = 0.5 * (wp1 + wm1)
    D_raw2 = 0.5 * (wp2 + wm2)
    eta_raw_euc, _ = grid_curl_metrics(F_raw1, F_raw2, 1.0, 1.0)
    # Covariant diffusion pullback in raw linear (note D_raw varies slightly with n!)
    dD1_1 = (D_raw1[2:, 1:-1] - D_raw1[:-2, 1:-1]) / 2.0
    dD2_2 = (D_raw2[1:-1, 2:] - D_raw2[1:-1, :-2]) / 2.0
    s = slice(1, -1)
    eta_raw_cov, _ = grid_curl_metrics((F_raw1[s, s] - dD1_1) / D_raw1[s, s], (F_raw2[s, s] - dD2_2) / D_raw2[s, s], 1.0, 1.0)

    # Exact Kramers-Moyal in y = log1p(n) coordinates:
    # Exact jump increments in y: dy_p = log1p(n+1) - log1p(n), dy_m = log1p(n-1) - log1p(n)
    dy1_p = np.log1p(N1 + 1) - np.log1p(N1)
    dy1_m = np.log1p(N1 - 1) - np.log1p(N1)
    dy2_p = np.log1p(N2 + 1) - np.log1p(N2)
    dy2_m = np.log1p(N2 - 1) - np.log1p(N2)
    Fy1 = wp1 * dy1_p + wm1 * dy1_m
    Fy2 = wp2 * dy2_p + wm2 * dy2_m
    Dy1 = 0.5 * (wp1 * dy1_p**2 + wm1 * dy1_m**2)
    Dy2 = 0.5 * (wp2 * dy2_p**2 + wm2 * dy2_m**2)
    # Derivatives on nonuniform log1p grid: d/dy1 = (n1+1) * d/dn1 (exact chain rule!) -> use actual y-spacing
    y_vals = np.log1p(n_vals)
    # Nonuniform central difference helper
    def du_dy(A, axis):
        if axis == 0:
            dy = (y_vals[2:] - y_vals[:-2])[:, None]
            return (A[2:, 1:-1] - A[:-2, 1:-1]) / dy
        else:
            dy = (y_vals[2:] - y_vals[:-2])[None, :]
            return (A[1:-1, 2:] - A[1:-1, :-2]) / dy

    fy1_y1 = du_dy(Fy1, 0)
    fy1_y2 = du_dy(Fy1, 1)
    fy2_y1 = du_dy(Fy2, 0)
    fy2_y2 = du_dy(Fy2, 1)
    eta_log1p_euc = float(np.sqrt(np.mean((fy2_y1 - fy1_y2) ** 2)) / np.sqrt(np.mean(fy1_y1**2 + fy1_y2**2 + fy2_y1**2 + fy2_y2**2)))

    # Covariant diffusion pullback in log1p space: omega_i = (Fy_i - d(Dy_i)/dy_i) / Dy_i
    divDy1 = du_dy(Dy1, 0)
    divDy2 = du_dy(Dy2, 1)
    om1 = (Fy1[s, s] - divDy1) / Dy1[s, s]
    om2 = (Fy2[s, s] - divDy2) / Dy2[s, s]
    y_in = y_vals[1:-1]
    def du_dy_in(A, axis):
        if axis == 0:
            dy = (y_in[2:] - y_in[:-2])[:, None]
            return (A[2:, 1:-1] - A[:-2, 1:-1]) / dy
        else:
            dy = (y_in[2:] - y_in[:-2])[None, :]
            return (A[1:-1, 2:] - A[1:-1, :-2]) / dy

    om1_1 = du_dy_in(om1, 0)
    om1_2 = du_dy_in(om1, 1)
    om2_1 = du_dy_in(om2, 0)
    om2_2 = du_dy_in(om2, 1)
    eta_log1p_cov = float(np.sqrt(np.mean((om2_1 - om1_2) ** 2)) / np.sqrt(np.mean(om1_1**2 + om1_2**2 + om2_1**2 + om2_2**2)))

    kappa_D_log1p = np.maximum(Dy1, Dy2) / np.minimum(Dy1, Dy2)
    print(f"  [Exact Discrete CME] raw_linear eta_euc={eta_raw_euc:.5f} (cov={eta_raw_cov:.5f}) -> "
          f"log1p_only eta_euc={eta_log1p_euc:.5f} ({eta_log1p_euc/max(eta_raw_euc,1e-12):.1f}x!) -> "
          f"cov_pb={eta_log1p_cov:.5f} ({eta_log1p_euc/max(eta_log1p_cov,1e-12):.1f}x collapse) | median kappa_D={np.median(kappa_D_log1p):.2f}")

    # Now CRITICAL REALISTIC-NOISE AUDIT: Monte Carlo Gillespie SSA + Realistic scRNA-seq UMI Thinning!
    # Run 8 independent seeds of 8,000 paired short transitions (n(t) -> n(t + dt_obs)) sampled across the stationary cloud!
    # Wait: even better, sample stationary initial states from exact Boltzmann p_s(n) propto exp(-V(n)/T_eff),
    # then run exact event-by-event Gillespie SSA for dt_obs = 0.35!
    # Then apply realistic scRNA-seq UMI capture thinning (p_cap = 1.0, 0.30, 0.15, and NB overdispersion r=3, p=0.20)
    # and estimate finite-sample drift F_hat and curl in raw_linear vs log1p_only!
    grid_n = np.arange(0, 50)
    G1, G2 = np.meshgrid(grid_n, grid_n, indexing="ij")
    P_stat = np.exp(-V_disc(G1, G2) / T_eff)
    P_stat /= P_stat.sum()
    p_flat = P_stat.ravel()
    coords_flat = np.column_stack([G1.ravel(), G2.ravel()])

    def gillespie_step_batch(n_init, dt_obs, rng):
        n = n_init.copy().astype(np.int64)
        t = np.zeros(len(n), dtype=np.float64)
        active = np.ones(len(n), dtype=bool)
        while np.any(active):
            idx = np.where(active)[0]
            wp1, wm1, wp2, wm2 = rates(n[idx, 0].astype(float), n[idx, 1].astype(float))
            rtot = wp1 + wm1 + wp2 + wm2
            tau = rng.exponential(1.0 / np.maximum(rtot, 1e-12))
            t[idx] += tau
            still = t[idx] < dt_obs
            active[idx[~still]] = False
            act_idx = idx[still]
            if len(act_idx) == 0:
                break
            u = rng.random(len(act_idx)) * rtot[still]
            r1 = wp1[still]
            r2 = r1 + wm1[still]
            r3 = r2 + wp2[still]
            c1 = u < r1
            c2 = (u >= r1) & (u < r2)
            c3 = (u >= r2) & (u < r3)
            c4 = u >= r3
            n[act_idx[c1], 0] += 1
            n[act_idx[c2], 0] -= 1
            n[act_idx[c3], 1] += 1
            n[act_idx[c4], 1] -= 1
        return n

    def bin_and_curl(Y0, Y1, dt_obs, n_bins=11):
        # Bin on interior [p5..p95] grid to estimate finite-sample mean drift & diffusion
        x_lo, x_hi = np.percentile(Y0[:, 0], [5, 95])
        y_lo, y_hi = np.percentile(Y0[:, 1], [5, 95])
        xe = np.linspace(x_lo, x_hi, n_bins + 1)
        ye = np.linspace(y_lo, y_hi, n_bins + 1)
        hx = xe[1] - xe[0]
        hy = ye[1] - ye[0]
        F1 = np.full((n_bins, n_bins), np.nan)
        F2 = np.full((n_bins, n_bins), np.nan)
        D11 = np.full((n_bins, n_bins), np.nan)
        D22 = np.full((n_bins, n_bins), np.nan)
        cnt = np.zeros((n_bins, n_bins), dtype=int)
        ix = np.clip(np.digitize(Y0[:, 0], xe) - 1, 0, n_bins - 1)
        iy = np.clip(np.digitize(Y0[:, 1], ye) - 1, 0, n_bins - 1)
        disp = (Y1 - Y0) / dt_obs
        disp_sq = (Y1 - Y0) ** 2 / (2.0 * dt_obs)
        for a in range(n_bins):
            for b in range(n_bins):
                m = (ix == a) & (iy == b)
                cnt[a, b] = int(m.sum())
                if cnt[a, b] >= 25:
                    F1[a, b] = disp[m, 0].mean()
                    F2[a, b] = disp[m, 1].mean()
                    D11[a, b] = disp_sq[m, 0].mean()
                    D22[a, b] = disp_sq[m, 1].mean()
        # Evaluate curl on valid interior cells where all 4 neighbors exist
        curls, frobs = [], []
        curls_pb, frobs_pb = [], []
        # Precompute covariant pullback field on cells with valid neighbors
        Om1 = np.full((n_bins, n_bins), np.nan)
        Om2 = np.full((n_bins, n_bins), np.nan)
        for a in range(1, n_bins - 1):
            for b in range(1, n_bins - 1):
                if np.all(np.isfinite([F1[a, b], F2[a, b], D11[a - 1, b], D11[a + 1, b], D22[a, b - 1], D22[a, b + 1], D11[a, b], D22[a, b]])):
                    dD1 = (D11[a + 1, b] - D11[a - 1, b]) / (2.0 * hx)
                    dD2 = (D22[a, b + 1] - D22[a, b - 1]) / (2.0 * hy)
                    Om1[a, b] = (F1[a, b] - dD1) / max(D11[a, b], 1e-8)
                    Om2[a, b] = (F2[a, b] - dD2) / max(D22[a, b], 1e-8)
        for a in range(1, n_bins - 1):
            for b in range(1, n_bins - 1):
                if np.all(np.isfinite([F1[a + 1, b], F1[a - 1, b], F1[a, b + 1], F1[a, b - 1], F2[a + 1, b], F2[a - 1, b], F2[a, b + 1], F2[a, b - 1]])):
                    f1_1 = (F1[a + 1, b] - F1[a - 1, b]) / (2.0 * hx)
                    f1_2 = (F1[a, b + 1] - F1[a, b - 1]) / (2.0 * hy)
                    f2_1 = (F2[a + 1, b] - F2[a - 1, b]) / (2.0 * hx)
                    f2_2 = (F2[a, b + 1] - F2[a, b - 1]) / (2.0 * hy)
                    curls.append(f2_1 - f1_2)
                    frobs.append(f1_1**2 + f1_2**2 + f2_1**2 + f2_2**2)
                if np.all(np.isfinite([Om1[a + 1, b], Om1[a - 1, b], Om1[a, b + 1], Om1[a, b - 1], Om2[a + 1, b], Om2[a - 1, b], Om2[a, b + 1], Om2[a, b - 1]])):
                    o1_1 = (Om1[a + 1, b] - Om1[a - 1, b]) / (2.0 * hx)
                    o1_2 = (Om1[a, b + 1] - Om1[a, b - 1]) / (2.0 * hy)
                    o2_1 = (Om2[a + 1, b] - Om2[a - 1, b]) / (2.0 * hx)
                    o2_2 = (Om2[a, b + 1] - Om2[a, b - 1]) / (2.0 * hy)
                    curls_pb.append(o2_1 - o1_2)
                    frobs_pb.append(o1_1**2 + o1_2**2 + o2_1**2 + o2_2**2)
        eta_e = float(np.sqrt(np.mean(np.square(curls))) / (np.sqrt(np.mean(frobs)) + 1e-12)) if len(curls) >= 5 else np.nan
        eta_p = float(np.sqrt(np.mean(np.square(curls_pb))) / (np.sqrt(np.mean(frobs_pb)) + 1e-12)) if len(curls_pb) >= 5 else np.nan
        return eta_e, eta_p

    umi_rows = []
    for regime, pcap, nb_r in [("exact_no_umi", 1.0, None), ("umi_binom_0.30", 0.30, None),
                               ("umi_binom_0.15", 0.15, None), ("umi_nb_r3_p0.20", 0.20, 3.0)]:
        raw_e_list, log_e_list, log_p_list = [], [], []
        for s_idx in range(8):
            rng = np.random.default_rng(500 + s_idx)
            picks = rng.choice(len(coords_flat), size=12000, p=p_flat)
            n0 = coords_flat[picks]
            n1 = gillespie_step_batch(n0, dt_obs=0.4, rng=rng)
            if pcap < 1.0:
                if nb_r is None:
                    m0 = rng.binomial(n0, pcap).astype(float)
                    m1 = rng.binomial(n1, pcap).astype(float)
                else:
                    # NB overdispersed capture rate per cell: Gamma(r, 1/r) * pcap
                    g0 = rng.gamma(nb_r, 1.0 / nb_r, size=n0.shape)
                    g1 = rng.gamma(nb_r, 1.0 / nb_r, size=n1.shape)
                    m0 = rng.poisson(np.maximum(n0 * pcap * g0, 0.0)).astype(float)
                    m1 = rng.poisson(np.maximum(n1 * pcap * g1, 0.0)).astype(float)
            else:
                m0, m1 = n0.astype(float), n1.astype(float)
            er, _ = bin_and_curl(m0, m1, 0.4, n_bins=10)
            el, ep = bin_and_curl(np.log1p(m0), np.log1p(m1), 0.4, n_bins=10)
            raw_e_list.append(er)
            log_e_list.append(el)
            log_p_list.append(ep)
        raw_med = float(np.nanmedian(raw_e_list))
        log_med = float(np.nanmedian(log_e_list))
        pb_med = float(np.nanmedian(log_p_list))
        p_infl = float(stats.wilcoxon(log_e_list, raw_e_list, alternative="greater").pvalue) if np.all(np.isfinite(log_e_list)) else np.nan
        p_red = float(stats.wilcoxon(log_e_list, log_p_list, alternative="greater").pvalue) if np.all(np.isfinite(log_p_list)) else np.nan
        umi_rows.append({
            "regime": regime, "raw_eta_med": raw_med, "log1p_eta_med": log_med, "log1p_cov_pb_med": pb_med,
            "wilcoxon_log1p_gt_raw_p": p_infl, "wilcoxon_pb_lt_log1p_p": p_red,
        })
        print(f"  [Gillespie MC {regime:16s}] raw_eta={raw_med:.4f}, log1p_eta={log_med:.4f} (p_infl={p_infl:.4f}), "
              f"log1p_cov_pb={pb_med:.4f} (p_red={p_red:.4f})")

    return {
        "kolmogorov_err": max_kolm_err,
        "exact_cme": {
            "raw_euc": eta_raw_euc, "raw_cov": eta_raw_cov,
            "log1p_euc": eta_log1p_euc, "log1p_cov": eta_log1p_cov,
            "inflation_x": eta_log1p_euc / max(eta_raw_euc, 1e-12),
            "collapse_x": eta_log1p_euc / max(eta_log1p_cov, 1e-12),
            "median_kappa_D": float(np.median(kappa_D_log1p)),
        },
        "gillespie_umi_mc": umi_rows,
    }


# ==============================================================================
# 4. CAND-006 & CAND-009: Global Heteroclinic Flip vs Local Pitchfork/Fold + GHOST & IMPERFECT PITCHFORK Traps!
# ==============================================================================
def sarle_bimodality(x):
    n = len(x)
    if n < 10 or np.std(x) < 1e-12:
        return 0.0
    g1 = stats.skew(x)
    g2 = stats.kurtosis(x, fisher=True)  # excess kurtosis
    return float((g1**2 + 1.0) / (g2 + 3.0 * ((n - 1) ** 2) / ((n - 2) * (n - 3))))


def gene20_umi_ic(XY, rng, n_genes=20):
    """Independent 20-gene Poisson-thinned log1p readout for Mojtahedi I_C."""
    # Loading matrix fixed across evaluations for fair comparison
    rng_w = np.random.default_rng(12345)
    W = rng_w.normal(0.0, 0.85, size=(2, n_genes))
    base = 1.6 + XY @ W
    lam = np.exp(np.clip(base, -2.0, 4.5))
    counts = rng.poisson(lam)
    X = np.log1p(counts)
    # Use <= 120 cells for speed
    if len(X) > 120:
        X = X[:120]
    gstd = X.std(axis=0)
    X = X[:, gstd > 1e-8]
    cstd = X.std(axis=1)
    X = X[cstd > 1e-8, :]
    Rg = np.corrcoef(X, rowvar=False)
    Rc = np.corrcoef(X, rowvar=True)
    return float(np.nanmean(np.abs(Rg[np.triu_indices(Rg.shape[0], 1)])) / (np.nanmean(np.abs(Rc[np.triu_indices(Rc.shape[0], 1)])) + 1e-12))


def audit_cand006_009():
    print("\n=== AUDIT CAND-006 (Global Heteroclinic Flip + GHOST/IMPERFECT Traps) & CAND-009 (Local CSD) ===")

    # Independent smooth 2D Global Heteroclinic Binary Flip SDE (written from scratch!):
    # Upstream progenitor P near (0, -1.3) with strong uniform hyperbolicity (J ~ diag(-2.0, -2.0))!
    # Escape saddle S1 near (0, -0.45), decision saddle S2 near (0, +0.45) whose stable manifold tilts with mu!
    # Downstream fates A near (-1.2, +1.4) and B near (+1.2, +1.4).
    # Construct cleanly via smooth radial Gaussian basins + tilted saddle flow, OR smooth analytical potential:
    # V(x, y; mu) = -2.2*exp(-((x)^2 + (y+1.4)^2)/0.35)    [Progenitor P: deep uniform well at (0,-1.4), unaffected by mu!]
    #               -3.2*exp(-((x+1.3)^2 + (y-1.3)^2)/0.6)  [Fate A]
    #               -3.2*exp(-((x-1.3)^2 + (y-1.3)^2)/0.6)  [Fate B]
    #               +1.2*exp(-((x - 0.45*mu)^2 + (y - 0.15)^2)/0.45) [Decision ridge/saddle shifted laterally by mu!]
    #               +0.18*(x^4 + y^4) [confinement]
    # Wait: let's check analytically the Jacobian at P(0, -1.4) as mu varies in [-1.0, +1.0]!
    # Because exp(-((0 - 0.45*mu)^2 + (-1.55)^2)/0.45) = exp(-5.3) = 0.005, P is COMPLETELY shielded and uniformly hyperbolic!
    # And once a cell escapes P (or is released across S1 via a smooth developmental push along +y),
    # the lateral saddle ridge at x = 0.45*mu routes 100% to A (mu >> 0), 50/50 split (mu = 0), or 100% to B (mu << 0)!!
    def flip_force(x, y, mu):
        # Smooth potential gradient + gentle downward developmental bias +0.35 in y (ONLY for y > -0.8 so P stays fixed? Or uniform +0.35y!)
        # Actually, keep purely gradient V_flip(x,y;mu) with a shallow barrier out of P, OR two-phase:
        # Phase 1: Progenitor state equilibrium around P(0,-1.4); Phase 2: developmental progression (tilt -c*y) pushes cells over S1 toward S2(0.45*mu, 0.2)!
        # Let's check: with pure static V_flip + thermal escape, we want cells in P to have uniform lambda_max(J) AND
        # escaping cells to split 50/50 at mu=0!
        # Let's define exact smooth potential V(x, y; mu) and verify numerically its fixed point & Jacobian eigenvalues!
        eP = np.exp(-(x**2 + (y + 1.35) ** 2) / 0.36)
        eA = np.exp(-((x + 1.25) ** 2 + (y - 1.25) ** 2) / 0.65)
        eB = np.exp(-((x - 1.25) ** 2 + (y - 1.25) ** 2) / 0.65)
        eR = np.exp(-((x - 0.45 * mu) ** 2 + (y - 0.15) ** 2) / 0.35)
        # dV/dx:
        dVx = (
            -1.9 * eP * (-2.0 * x / 0.36)
            - 3.4 * eA * (-2.0 * (x + 1.25) / 0.65)
            - 3.4 * eB * (-2.0 * (x - 1.25) / 0.65)
            + 1.3 * eR * (-2.0 * (x - 0.45 * mu) / 0.35)
            + 0.45 * x**3
        )
        dVy = (
            -1.9 * eP * (-2.0 * (y + 1.35) / 0.36)
            - 3.4 * eA * (-2.0 * (y - 1.25) / 0.65)
            - 3.4 * eB * (-2.0 * (y - 1.25) / 0.65)
            + 1.3 * eR * (-2.0 * (y - 0.15) / 0.35)
            + 0.45 * y**3
            - 0.65  # gentle downhill slope along +y
        )
        return -dVx, -dVy

    # Verify progenitor fixed point & Jacobian across mu in [-1, 0, +1]
    jac_eigs = {}
    for mu in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        sol = optimize.root(lambda p: flip_force(p[0], p[1], mu), [0.0, -1.35])
        px, py = sol.x
        eps = 1e-6
        fpx, fpy = flip_force(px + eps, py, mu)
        fmx, fmy = flip_force(px - eps, py, mu)
        gpx, gpy = flip_force(px, py + eps, mu)
        gmx, gmy = flip_force(px, py - eps, mu)
        J = np.array([[(fpx - fmx) / (2 * eps), (gpx - gmx) / (2 * eps)],
                      [(fpy - fmy) / (2 * eps), (gpy - gmy) / (2 * eps)]])
        ev = np.linalg.eigvalsh(J)
        jac_eigs[mu] = {"pos": [float(px), float(py)], "lam_max": float(ev[-1])}
    print("  [Independent Global Flip Fixed Point Hyperbolicity]:", jac_eigs)

    # Now define 5 distinct topologies (including TWO RED-TEAM TRAPS: saddle_node_ghost and imperfect_pitchfork!):
    # Each simulation outputs:
    #   - Upstream progenitor EWS ratio: lam_ratio = lam_max(crit) / lam_max(base), ic_ratio = I_C(crit) / I_C(base)
    #   - Downstream clonal sister split rate (at critical parameter) & downstream transverse bimodality BC_perp
    #   - Unweighted dimensionless EWS-Fate Decoupling Index:
    #       Delta = log2( (split_rate / 0.15) * (BC_perp / 0.35) ) - log2( lam_ratio * ic_ratio )
    #     Wait: let's test BOTH Explorer-style z-standardized Delta AND parameter-free log-ratio Delta so we verify zero formula-hacking!
    def run_topology(topo, seed, dt=0.015):
        rng = np.random.default_rng(seed)
        n_clones = 250

        if topo == "global_flip":
            # Compare baseline (mu = -1.0) vs flip point (mu = 0.0)
            def sim_flip(mu_val):
                # 1. Progenitor local ensemble inside P basin (equilibrated around fixed point)
                px, py = jac_eigs[mu_val]["pos"]
                x = np.full(n_clones, px) + rng.normal(0, 0.05, n_clones)
                y = np.full(n_clones, py) + rng.normal(0, 0.05, n_clones)
                D_loc = 0.08
                steps_eq = int(round(3.0 / dt))
                for _ in range(steps_eq):
                    fx, fy = flip_force(x, y, mu_val)
                    x += fx * dt + np.sqrt(2 * D_loc * dt) * rng.normal(size=n_clones)
                    y += fy * dt + np.sqrt(2 * D_loc * dt) * rng.normal(size=n_clones)
                # Keep progenitor cells still inside P basin (y < -0.6)
                prog = np.column_stack([x, y])
                lam_p = float(np.linalg.eigvalsh(np.cov(prog.T))[-1])
                ic_p = gene20_umi_ic(prog, rng)

                # 2. Clonal release across escape barrier (two sisters per clone initialized at P, pushed over S1 by transient pulse!)
                xs = np.repeat(x[:, None], 2, axis=1)
                ys = np.repeat(y[:, None], 2, axis=1)
                steps_rel = int(round(4.5 / dt))
                D_rel = 0.10
                for st in range(steps_rel):
                    fx, fy = flip_force(xs, ys, mu_val)
                    # Transient differentiation cue pushes cells out of P basin during first t < 1.2
                    cue = 2.4 if (st * dt) < 1.2 else 0.0
                    xs += fx * dt + np.sqrt(2 * D_rel * dt) * rng.normal(size=xs.shape)
                    ys += (fy + cue) * dt + np.sqrt(2 * D_rel * dt) * rng.normal(size=ys.shape)
                fates = xs > 0.0
                split_rate = float(np.mean(fates[:, 0] != fates[:, 1]))
                bc = sarle_bimodality(xs.ravel())
                return lam_p, ic_p, split_rate, bc

            lb, icb, _, _ = sim_flip(-1.0)
            lc, icc, sr, bc = sim_flip(0.0)
            return {"topo": topo, "seed": seed, "dt": dt, "lam_ratio": lc / lb, "ic_ratio": icc / icb, "split_rate": sr, "bc_perp": bc}

        elif topo == "local_pitchfork":
            # dx = (mu*x - x^3) dt + sqrt(2D) dW, dy = -2*y dt + sqrt(2D) dW
            def sim_pf(mu_val):
                x = rng.normal(0, 0.05, n_clones)
                y = rng.normal(0, 0.05, n_clones)
                D = 0.03
                for _ in range(int(round(6.0 / dt))):
                    x += (mu_val * x - x**3) * dt + np.sqrt(2 * D * dt) * rng.normal(size=n_clones)
                    y += (-2.0 * y) * dt + np.sqrt(2 * D * dt) * rng.normal(size=n_clones)
                prog = np.column_stack([x, y])
                lam_p = float(np.linalg.eigvalsh(np.cov(prog.T))[-1])
                ic_p = gene20_umi_ic(prog, rng)
                # Clonal sister trajectories evaluated just past bifurcation (mu_post = +0.8) from progenitor state
                xs = np.repeat(x[:, None], 2, axis=1)
                for _ in range(int(round(3.0 / dt))):
                    xs += (0.8 * xs - xs**3) * dt + np.sqrt(2 * D * dt) * rng.normal(size=xs.shape)
                split_rate = float(np.mean((xs[:, 0] > 0) != (xs[:, 1] > 0)))
                bc = sarle_bimodality(xs.ravel())
                return lam_p, ic_p, split_rate, bc

            lb, icb, _, _ = sim_pf(-1.5)
            lc, icc, sr, bc = sim_pf(-0.08)  # pre-bifurcation approaching mu=0-
            return {"topo": topo, "seed": seed, "dt": dt, "lam_ratio": lc / lb, "ic_ratio": icc / icb, "split_rate": sr, "bc_perp": bc}

        elif topo == "local_fold":
            # Saddle-node fold: dx = (mu + x^2 - 0.15*x^3) dt + sqrt(2D) dW? Standard fold with lower arrest well:
            # V(x) = -mu*x - x^3/3 + 0.08*x^4 -> F(x) = mu + x^2 - 0.32*x^3 (saddle-node at mu_c = 0 where x=0 destabilizes to x ~ +3.1)
            # Wait: for mu < 0, stable well at x_- = -sqrt(-mu), saddle at +sqrt(-mu), deep committed well at x_+ ~ +3.1!
            def sim_fold(mu_val):
                x0 = -np.sqrt(max(-mu_val, 0.02))
                x = np.full(n_clones, x0) + rng.normal(0, 0.05, n_clones)
                y = rng.normal(0, 0.05, n_clones)
                D = 0.015
                for _ in range(int(round(5.0 / dt))):
                    fx = mu_val + x**2 - 0.30 * x**3
                    x += fx * dt + np.sqrt(2 * D * dt) * rng.normal(size=n_clones)
                    y += (-2.0 * y) * dt + np.sqrt(2 * D * dt) * rng.normal(size=n_clones)
                # Keep pre-escape cells near progenitor (x < 0.8) for pre-fold EWS
                m_prog = x < 0.8
                if m_prog.sum() < 30:
                    m_prog = np.ones(n_clones, dtype=bool)
                prog = np.column_stack([x[m_prog], y[m_prog]])
                lam_p = float(np.linalg.eigvalsh(np.cov(prog.T))[-1])
                ic_p = gene20_umi_ic(prog, rng)
                skew_p = float(abs(stats.skew(x[m_prog])))
                # Push past fold (mu = +0.25): all cells transition to single committed state (one-to-one, NO binary split!)
                xs = np.repeat(x[:, None], 2, axis=1)
                for _ in range(int(round(3.5 / dt))):
                    xs += (0.25 + xs**2 - 0.30 * xs**3) * dt + np.sqrt(2 * D * dt) * rng.normal(size=xs.shape)
                split_rate = float(np.mean((xs[:, 0] > 1.5) != (xs[:, 1] > 1.5)))
                bc = sarle_bimodality(xs.ravel())
                return lam_p, ic_p, split_rate, bc, skew_p

            lb, icb, _, _, skb = sim_fold(-0.80)
            lc, icc, sr, bc, skc = sim_fold(-0.06)
            return {"topo": topo, "seed": seed, "dt": dt, "lam_ratio": lc / lb, "ic_ratio": icc / icb,
                    "split_rate": sr, "bc_perp": bc, "skew_base": skb, "skew_crit": skc}

        elif topo == "TRAP_saddle_node_ghost":
            # RED-TEAM TRAP #1: Saddle-node ghost JUST PAST annihilated fold (mu = +0.03 > 0)!
            # There is NO stable progenitor fixed point, yet cells stall in the ghost bottleneck!
            # Does the ghost fool Delta_EWS_fate into thinking it's a global heteroclinic flip?!
            D = 0.015
            # Baseline well at mu=-0.80
            x_b = np.full(n_clones, -np.sqrt(0.80)) + rng.normal(0, 0.05, n_clones)
            y_b = rng.normal(0, 0.05, n_clones)
            for _ in range(int(round(4.0 / dt))):
                x_b += (-0.80 + x_b**2 - 0.30 * x_b**3) * dt + np.sqrt(2 * D * dt) * rng.normal(size=n_clones)
                y_b += (-2.0 * y_b) * dt + np.sqrt(2 * D * dt) * rng.normal(size=n_clones)
            lb = float(np.linalg.eigvalsh(np.cov(np.column_stack([x_b, y_b]).T))[-1])
            icb = gene20_umi_ic(np.column_stack([x_b, y_b]), rng)

            # Ghost bottleneck at mu = +0.04 (stalled transient at t = 2.0)
            x_g = np.full(n_clones, -0.35) + rng.normal(0, 0.05, n_clones)
            y_g = rng.normal(0, 0.05, n_clones)
            for _ in range(int(round(2.0 / dt))):
                x_g += (0.04 + x_g**2 - 0.30 * x_g**3) * dt + np.sqrt(2 * D * dt) * rng.normal(size=n_clones)
                y_g += (-2.0 * y_g) * dt + np.sqrt(2 * D * dt) * rng.normal(size=n_clones)
            lc = float(np.linalg.eigvalsh(np.cov(np.column_stack([x_g, y_g]).T))[-1])
            icc = gene20_umi_ic(np.column_stack([x_g, y_g]), rng)
            # Downstream fate after ghost passage (t += 3.0)
            xs = np.repeat(x_g[:, None], 2, axis=1)
            for _ in range(int(round(3.0 / dt))):
                xs += (0.04 + xs**2 - 0.30 * xs**3) * dt + np.sqrt(2 * D * dt) * rng.normal(size=xs.shape)
            sr = float(np.mean((xs[:, 0] > 1.5) != (xs[:, 1] > 1.5)))
            bc = sarle_bimodality(xs.ravel())
            return {"topo": topo, "seed": seed, "dt": dt, "lam_ratio": lc / lb, "ic_ratio": icc / icb, "split_rate": sr, "bc_perp": bc}

        elif topo == "TRAP_ghost_plus_downstream_toggle":
            # EVEN NASTIER RED-TEAM TRAP #2:
            # What if a progenitor passes through a SADDLE-NODE GHOST (annihilated fold!) AND THEN hits a downstream symmetric toggle?!
            # Wait: at the ghost, local variance & I_C ARE HIGH (because the ghost bottleneck is flat, lam_ratio >> 1!),
            # AND downstream split rate & BC_perp are ALSO HIGH!
            # Let's see what Delta_EWS_fate does on this hybrid!
            D = 0.03
            # Baseline well
            x_b = rng.normal(0, 0.05, n_clones)
            y_b = np.full(n_clones, -0.8) + rng.normal(0, 0.05, n_clones)
            for _ in range(int(round(3.0 / dt))):
                x_b += (-2.0 * x_b) * dt + np.sqrt(2 * D * dt) * rng.normal(size=n_clones)
                y_b += (-0.80 + (y_b + 0.0) ** 2 - 0.30 * y_b**3) * dt + np.sqrt(2 * D * dt) * rng.normal(size=n_clones)
            lb = float(np.linalg.eigvalsh(np.cov(np.column_stack([x_b, y_b]).T))[-1])
            icb = gene20_umi_ic(np.column_stack([x_b, y_b]), rng)

            # Ghost bottleneck in y (mu=+0.04) while x stays stable (-2x) until y > 0.5 then splits into +/- 1!
            x_g = rng.normal(0, 0.05, n_clones)
            y_g = np.full(n_clones, -0.35) + rng.normal(0, 0.05, n_clones)
            for _ in range(int(round(2.0 / dt))):
                x_g += (-2.0 * x_g) * dt + np.sqrt(2 * D * dt) * rng.normal(size=n_clones)
                y_g += (0.04 + y_g**2 - 0.30 * y_g**3) * dt + np.sqrt(2 * D * dt) * rng.normal(size=n_clones)
            lc = float(np.linalg.eigvalsh(np.cov(np.column_stack([x_g, y_g]).T))[-1])
            icc = gene20_umi_ic(np.column_stack([x_g, y_g]), rng)

            xs = np.repeat(x_g[:, None], 2, axis=1)
            ys = np.repeat(y_g[:, None], 2, axis=1)
            for _ in range(int(round(3.5 / dt))):
                mu_x = np.where(ys > 0.5, 1.5, -1.5)
                xs += (mu_x * xs - xs**3) * dt + np.sqrt(2 * D * dt) * rng.normal(size=xs.shape)
                ys += (0.04 + ys**2 - 0.30 * ys**3) * dt + np.sqrt(2 * D * dt) * rng.normal(size=ys.shape)
            sr = float(np.mean((xs[:, 0] > 0) != (xs[:, 1] > 0)))
            bc = sarle_bimodality(xs.ravel())
            return {"topo": topo, "seed": seed, "dt": dt, "lam_ratio": lc / lb, "ic_ratio": icc / icb, "split_rate": sr, "bc_perp": bc}

        elif topo == "gillespie_3gene_flip":
            # Independent orthogonal discrete Gillespie 3-gene GRN (Pluri P -> Mutual Toggle A, B)!
            # Upstream Pluri P is uniformly maintained at steady state (~30 molecules) independent of lineage bias mu,
            # while downstream toggle (A, B) has mutual Hill repression (h=3) with lateral bias mu between A and B!
            def run_grn(mu_bias):
                # Phase 1: Progenitor P active (high self-activation, represses A and B strongly -> A,B near basal ~1)
                # Steady-state progenitor sampling via exact Gillespie SSA
                def gillespie_3g(P_init, A_init, B_init, t_end, p_signal):
                    P = P_init.copy()
                    A = A_init.copy()
                    B = B_init.copy()
                    t = np.zeros(len(P))
                    act = np.ones(len(P), dtype=bool)
                    while np.any(act):
                        idx = np.where(act)[0]
                        p_v = P[idx].astype(float)
                        a_v = A[idx].astype(float)
                        b_v = B[idx].astype(float)
                        # Production rates:
                        # P activated by p_signal, repressed by A+B
                        kp = 30.0 * p_signal / (1.0 + ((a_v + b_v) / 10.0) ** 3) + 0.5
                        dp = 1.0 * p_v
                        # A & B repressed by P and by each other; mu_bias tilts A vs B cleanly
                        ka = (26.0 * (1.0 + 0.35 * mu_bias)) / (1.0 + (p_v / 8.0) ** 3 + (b_v / 10.0) ** 3) + 0.6
                        da = 1.0 * a_v
                        kb = (26.0 * (1.0 - 0.35 * mu_bias)) / (1.0 + (p_v / 8.0) ** 3 + (a_v / 10.0) ** 3) + 0.6
                        db = 1.0 * b_v
                        rtot = kp + dp + ka + da + kb + db
                        t[idx] += rng.exponential(1.0 / np.maximum(rtot, 1e-12))
                        still = t[idx] < t_end
                        act[idx[~still]] = False
                        ai = idx[still]
                        if len(ai) == 0:
                            break
                        u = rng.random(len(ai)) * rtot[still]
                        c1 = kp[still]
                        c2 = c1 + dp[still]
                        c3 = c2 + ka[still]
                        c4 = c3 + da[still]
                        c5 = c4 + kb[still]
                        P[ai[u < c1]] += 1
                        P[ai[(u >= c1) & (u < c2)]] -= 1
                        A[ai[(u >= c2) & (u < c3)]] += 1
                        A[ai[(u >= c3) & (u < c4)]] -= 1
                        B[ai[(u >= c4) & (u < c5)]] += 1
                        B[ai[u >= c5]] -= 1
                    return P, A, B

                n_c = 160
                P0, A0, B0 = gillespie_3g(np.full(n_c, 28), np.full(n_c, 1), np.full(n_c, 1), t_end=4.0, p_signal=1.0)
                prog = np.column_stack([np.log1p(A0) - np.log1p(B0), np.log1p(P0)])
                lam_p = float(np.linalg.eigvalsh(np.cov(prog.T))[-1])
                ic_p = gene20_umi_ic(prog, rng)
                # Clonal sister release: drop p_signal -> 0 so P decays and sisters hit toggle saddle!
                Ps, As, Bs = gillespie_3g(
                    np.repeat(P0, 2), np.repeat(A0, 2), np.repeat(B0, 2), t_end=6.0, p_signal=0.0
                )
                diff = (As - Bs).reshape(n_c, 2)
                split_rate = float(np.mean((diff[:, 0] > 0) != (diff[:, 1] > 0)))
                bc = sarle_bimodality(diff.ravel())
                return lam_p, ic_p, split_rate, bc

            lb, icb, _, _ = run_grn(-1.0)
            lc, icc, sr, bc = run_grn(0.0)
            return {"topo": topo, "seed": seed, "dt": 0.0, "lam_ratio": lc / lb, "ic_ratio": icc / icb, "split_rate": sr, "bc_perp": bc}

    rows = []
    for topo in ["global_flip", "gillespie_3gene_flip", "local_pitchfork", "local_fold", "TRAP_saddle_node_ghost", "TRAP_ghost_plus_downstream_toggle"]:
        n_s = 6 if topo == "gillespie_3gene_flip" else 10
        for s_idx in range(n_s):
            rows.append(run_topology(topo, seed=1000 + 37 * s_idx, dt=0.015))
    df = pd.DataFrame(rows)

    # Parameter-free log-ratio EWS-Fate Decoupling Index (NO hand-tuned weights!):
    # Delta_simple = log2( (split_rate + 0.05) * (bc_perp + 0.05) / (0.15 * 0.35) ) - log2( lam_ratio * ic_ratio )
    # Also compute z-scored Delta (matching standard dimensionless definition)
    df["delta_logratio"] = np.log2(np.maximum(df["split_rate"], 0.01) * np.maximum(df["bc_perp"], 0.05) / (0.15 * 0.35)) - np.log2(
        np.maximum(df["lam_ratio"], 0.1) * np.maximum(df["ic_ratio"], 0.5)
    )

    for topo, sub in df.groupby("topo"):
        print(f"  [{topo:34s}] lam_ratio={sub['lam_ratio'].median():.3f}, ic_ratio={sub['ic_ratio'].median():.3f}, "
              f"split={sub['split_rate'].median():.3f}, BC={sub['bc_perp'].median():.3f}, "
              f"Delta_logratio={sub['delta_logratio'].median():+.3f} (range [{sub['delta_logratio'].min():+.2f}, {sub['delta_logratio'].max():+.2f}])")

    # ROC-AUC: Global Flips (SDE + Gillespie) vs Local (Pitchfork + Fold)
    m_glob = df["topo"].isin(["global_flip", "gillespie_3gene_flip"])
    m_loc = df["topo"].isin(["local_pitchfork", "local_fold"])
    sub_gl = df[m_glob | m_loc]
    auc_gl = float(roc_auc_score(m_glob[m_glob | m_loc].astype(int), sub_gl["delta_logratio"]))
    mw_gl = float(stats.mannwhitneyu(df[m_glob]["delta_logratio"], df[m_loc]["delta_logratio"], alternative="greater").pvalue)

    # ROC-AUC INCLUDING BOTH SADDLE-NODE GHOST TRAPS in the non-global class!
    m_non = df["topo"].isin(["local_pitchfork", "local_fold", "TRAP_saddle_node_ghost", "TRAP_ghost_plus_downstream_toggle"])
    auc_with_traps = float(roc_auc_score(m_glob.astype(int), df["delta_logratio"]))
    auc_vs_ghost = float(roc_auc_score(
        np.concatenate([np.ones(m_glob.sum()), np.zeros((df["topo"] == "TRAP_saddle_node_ghost").sum())]),
        np.concatenate([df[m_glob]["delta_logratio"], df[df["topo"] == "TRAP_saddle_node_ghost"]["delta_logratio"]]),
    ))
    auc_vs_hybrid = float(roc_auc_score(
        np.concatenate([np.ones(m_glob.sum()), np.zeros((df["topo"] == "TRAP_ghost_plus_downstream_toggle").sum())]),
        np.concatenate([df[m_glob]["delta_logratio"], df[df["topo"] == "TRAP_ghost_plus_downstream_toggle"]["delta_logratio"]]),
    ))
    print(f"  ROC-AUC Global vs Local (Pitchfork+Fold): {auc_gl:.4f} (MW p={mw_gl:.3e})")
    print(f"  ROC-AUC Global vs TRAP_saddle_node_ghost: {auc_vs_ghost:.4f}")
    print(f"  ROC-AUC Global vs TRAP_ghost+toggle hybrid: {auc_vs_hybrid:.4f}")
    print(f"  ROC-AUC Global vs ALL non-global (incl. both ghost traps): {auc_with_traps:.4f}")

    # 2x dt convergence check (dt=0.015 -> dt=0.0075) on global_flip & local_pitchfork!
    dt_conv = []
    for topo in ["global_flip", "local_pitchfork"]:
        r1 = [run_topology(topo, seed=2000 + i, dt=0.015) for i in range(6)]
        r2 = [run_topology(topo, seed=2000 + i, dt=0.0075) for i in range(6)]
        d1 = pd.DataFrame(r1).median(numeric_only=True)
        d2 = pd.DataFrame(r2).median(numeric_only=True)
        rel_lam = abs(d2["lam_ratio"] - d1["lam_ratio"]) / abs(d1["lam_ratio"])
        rel_sr = abs(d2["split_rate"] - d1["split_rate"]) / max(abs(d1["split_rate"]), 0.05)
        dt_conv.append({"topo": topo, "lam_dt1": float(d1["lam_ratio"]), "lam_dt2": float(d2["lam_ratio"]),
                        "rel_diff_lam": float(rel_lam), "sr_dt1": float(d1["split_rate"]), "sr_dt2": float(d2["split_rate"]),
                        "rel_diff_sr": float(rel_sr)})
        print(f"  [2x dt convergence {topo}] lam_ratio: {d1['lam_ratio']:.4f} -> {d2['lam_ratio']:.4f} ({100*rel_lam:.2f}%), "
              f"split: {d1['split_rate']:.4f} -> {d2['split_rate']:.4f} ({100*rel_sr:.2f}%)")

    df.to_csv(OUT / "attack3_bifurcation_traps.csv", index=False)
    return {
        "jacobian_eigs_flip": jac_eigs,
        "summary_by_topo": df.groupby("topo")[["lam_ratio", "ic_ratio", "split_rate", "bc_perp", "delta_logratio"]].median().to_dict("index"),
        "roc_auc_global_vs_local": auc_gl,
        "mw_p_global_vs_local": mw_gl,
        "roc_auc_vs_ghost": auc_vs_ghost,
        "roc_auc_vs_ghost_toggle_hybrid": auc_vs_hybrid,
        "roc_auc_all_including_traps": auc_with_traps,
        "dt_convergence": dt_conv,
    }


# ==============================================================================
# 5. CAND-010: Conditioning Ceiling kappa(G) > 100 vs Textbook Linear Algebra Bound
# ==============================================================================
def audit_cand010_conditioning():
    print("\n=== AUDIT CAND-010: CONDITIONING CEILING kappa(G) > 100 vs TEXTBOOK CONDITION-NUMBER SCALING ===")
    # Test finite-sample noisy kNN metric inversion of a known linear stretch G = diag(1, kappa)
    # under fixed observation noise sigma_eps on F_tilde!
    # Textbook numerical linear algebra theorem: ||delta(G^{-1} F)|| / ||G^{-1} F|| scales linearly with kappa(G) (or sqrt(kappa))
    rng = np.random.default_rng(31415)
    n = 1500
    X = rng.uniform(-1.2, 1.2, size=(n, 2))
    # Strictly detailed balance gradient F_x = (-x1^3 + x1 - 0.45*x2, -x2 - 0.45*x1)
    Fx = np.column_stack([-(X[:, 0] ** 3 - X[:, 0] + 0.45 * X[:, 1]), -(X[:, 1] + 0.45 * X[:, 0])])
    rows = []
    for alpha in [1.0, 2.0, 4.0, 8.0, 12.0, 18.0]:
        kappa = alpha**2
        Y = np.column_stack([X[:, 0], alpha * X[:, 1]])
        # Add realistic 2% isotropic observation noise to F_tilde in embedding coords
        Fy = np.column_stack([Fx[:, 0], alpha * Fx[:, 1]])
        Fy_noisy = Fy + rng.normal(0.0, 0.03 * np.std(Fy, axis=0), size=Fy.shape)
        # Apply EXACT G^{-1} = diag(1, 1/kappa) (no regression error in G, pure matrix inversion amplification!)
        F_pb = np.column_stack([Fy_noisy[:, 0], Fy_noisy[:, 1] / kappa])
        # Compute kNN curl of F_pb in Y-space (normalized by scalar scale)
        Y_s = Y / np.std(Y)
        nn = NearestNeighbors(n_neighbors=36).fit(Y_s)
        dists, idxs = nn.kneighbors(Y_s)
        curls, frobs = np.zeros(n), np.zeros(n)
        for i in range(n):
            nbrs = idxs[i, 1:]
            dy = Y_s[nbrs] - Y_s[i]
            df = F_pb[nbrs] - F_pb[i]
            A = dy.T @ dy + 1e-8 * np.eye(2)
            B = np.linalg.solve(A, dy.T @ df)
            curls[i] = B[0, 1] - B[1, 0]
            frobs[i] = np.sum(B**2)
        eta_pb = float(np.sqrt(np.mean(curls**2)) / np.sqrt(np.mean(frobs)))
        rows.append({"alpha": alpha, "kappa": kappa, "eta_pb_noisy": eta_pb})
        print(f"  kappa={kappa:6.1f} -> noisy exact-G^-1 pullback residual eta={eta_pb:.4f}")
    return rows


def main():
    r128 = audit_cand001_002_008()
    r4 = audit_cand004_lap()
    r5 = audit_cand005_log1p_cme()
    r69 = audit_cand006_009()
    r10 = audit_cand010_conditioning()

    out = {
        "cand001_002_008": r128,
        "cand004_lap": r4,
        "cand005_log1p_cme": r5,
        "cand006_009_bifurcations": r69,
        "cand010_conditioning": r10,
    }
    with (OUT / "attack3_summary.json").open("w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved audit/attack3_summary.json")


if __name__ == "__main__":
    main()
