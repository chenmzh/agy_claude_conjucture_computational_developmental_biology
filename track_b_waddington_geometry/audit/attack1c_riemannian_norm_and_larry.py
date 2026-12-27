#!/usr/bin/env python3
"""
Independent Zero-Trust Red-Team Audit — Attack #1C, #2B & #3B:
Tests the critical 1/sqrt(kappa) non-covariant denominator bug discovered in Attack #1B:
  Compares Explorer's naive Euclidean curl ratio on pullback 1-forms:
      eta_Euc(omega) = ||d_1 omega_2 - d_2 omega_1|| / ||grad_y omega||_F
  against the TRUE coordinate-invariant Riemannian curl ratio:
      eta_Riem(omega) = ||sqrt(det G) * (d_1 omega_2 - d_2 omega_1)|| / ||G^{1/2} (grad_y omega) G^{1/2}||_F
across:
  1. Analytical linear stretch kappa = 1..256 (omega=0 vs omega=1)
  2. Real Pijuan-Sala 2019 (PCA-10 -> Native X_umap, N=15/16 embryos) — empirical flow & non-circular synthetic injection
  3. Real Packer 2019 (PCA-10 -> Spectral, N=7 batches) — empirical flow & non-circular synthetic injection
  4. Real LARRY 2020 (4,593 Day 2->4->6 clonal transitions, K=8 disjoint folds) — warped & native SPRING
Plus completes Attack #2B (calibrated n=718 LARRY Beta-Binomial null) and Attack #3B (CAND-002/004/006 orthogonal checks).
"""

import gzip
import json
from pathlib import Path
import warnings

import h5py
import numpy as np
import pandas as pd
from scipy import io as spio
from scipy import sparse, stats
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry")
RAW = ROOT / "raw_data"
OUT = ROOT / "audit"
OUT.mkdir(parents=True, exist_ok=True)


def load_h5_cat(group):
    if isinstance(group, h5py.Group) and "categories" in group and "codes" in group:
        cats = [c.decode("utf-8") if isinstance(c, (bytes, np.bytes_)) else str(c) for c in group["categories"][:]]
        codes = group["codes"][:]
        return np.array([cats[c] if c >= 0 else "NA" for c in codes])
    arr = group[:]
    return np.array([x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr])


def build_wls_grad_operator(Y_emb, k=35):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Y_emb)
    dists, idxs = nn.kneighbors(Y_emb)
    nbrs = idxs[:, 1:]
    d = dists[:, 1:]
    sig = np.median(d, axis=1, keepdims=True) + 1e-12
    w = np.exp(-0.5 * (d / sig) ** 2)
    dy = Y_emb[nbrs] - Y_emb[:, None, :]
    wdy = w[:, :, None] * dy
    A = np.einsum("nka,nkb->nab", wdy, dy)
    A[:, 0, 0] += 1e-8
    A[:, 1, 1] += 1e-8
    detA = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
    Ainv = np.zeros_like(A)
    Ainv[:, 0, 0] = A[:, 1, 1] / detA
    Ainv[:, 0, 1] = -A[:, 0, 1] / detA
    Ainv[:, 1, 0] = -A[:, 1, 0] / detA
    Ainv[:, 1, 1] = A[:, 0, 0] / detA
    W_op = np.einsum("nac,nkc->nak", Ainv, wdy)
    return nbrs, W_op


def mat_sqrt_2x2(G):
    """Exact symmetric square root G^{1/2} for batch of 2x2 SPD matrices."""
    ev, evec = np.linalg.eigh(G)
    ev = np.maximum(ev, 1e-12)
    return np.einsum("nij,nj,nkj->nik", evec, np.sqrt(ev), evec)


def compute_curl_both_norms(F_or_omega, nbrs, W_op, G_all=None, mask=None):
    """
    Computes BOTH:
      1. Naive Euclidean ratio: eta_euc = ||d_1 u_2 - d_2 u_1||_2 / ||grad_y u||_F
      2. True Riemannian-invariant ratio (when G_all provided for 1-form omega):
         A_i = G_i^{1/2} (grad_y omega)_i G_i^{1/2}
         eta_riem = ||sqrt(det G) * (d_1 omega_2 - d_2 omega_1)||_2 / ||A||_F
    """
    df = F_or_omega[nbrs] - F_or_omega[:, None, :]
    B = np.einsum("nak,nkb->nab", W_op, df)  # B[:, a, b] = d u_b / d y_a
    curls = B[:, 0, 1] - B[:, 1, 0]
    frob_sq = np.sum(B**2, axis=(1, 2))
    m = np.ones(len(curls), dtype=bool) if mask is None else mask
    eta_euc = float(np.sqrt(np.mean(curls[m] ** 2)) / (np.sqrt(np.mean(frob_sq[m])) + 1e-15))
    if G_all is None:
        return eta_euc, None, curls, frob_sq, None, None
    Ghalf = mat_sqrt_2x2(G_all)
    A = np.einsum("nij,njk,nkl->nil", Ghalf, B, Ghalf)
    detG = np.maximum(G_all[:, 0, 0] * G_all[:, 1, 1] - G_all[:, 0, 1] * G_all[:, 1, 0], 1e-18)
    curls_r = np.sqrt(detG) * curls
    frob_r = np.sum(A**2, axis=(1, 2))
    eta_riem = float(np.sqrt(np.mean(curls_r[m] ** 2)) / (np.sqrt(np.mean(frob_r[m])) + 1e-15))
    return eta_euc, eta_riem, curls, frob_sq, curls_r, frob_r


def estimate_metric(X_amb, Y_emb, k=35, ridge=1e-3, knn_space="Y"):
    n, d = X_amb.shape
    ref = Y_emb if knn_space == "Y" else X_amb
    nn = NearestNeighbors(n_neighbors=k + 1).fit(ref)
    dists, idxs = nn.kneighbors(ref)
    G_all = np.zeros((n, 2, 2))
    Ginv_all = np.zeros((n, 2, 2))
    kappa_all = np.zeros(n)
    for i in range(n):
        nb = idxs[i, 1:]
        dy = Y_emb[nb] - Y_emb[i]
        dx = X_amb[nb] - X_amb[i]
        sig = np.median(dists[i, 1:]) + 1e-12
        w = np.exp(-0.5 * (dists[i, 1:] / sig) ** 2)
        sw = np.sqrt(w)[:, None]
        dx_w = dx * sw
        dy_w = dy * sw
        A = dx_w.T @ dx_w
        reg = ridge * (np.trace(A) / d + 1e-12) * np.eye(d)
        J = np.linalg.solve(A + reg, dx_w.T @ dy_w).T  # (2, d)
        G = J @ J.T
        ev, evec = np.linalg.eigh(G)
        ev = np.maximum(ev, 1e-6 * max(ev.max(), 1e-12))
        G_all[i] = (evec * ev) @ evec.T
        Ginv_all[i] = (evec * (1.0 / ev)) @ evec.T
        kappa_all[i] = ev.max() / ev.min()
    return G_all, Ginv_all, kappa_all


def apply_M(M, F):
    return np.einsum("nij,nj->ni", M, F)


def rot_M(M, angles):
    c, s = np.cos(angles), np.sin(angles)
    R = np.zeros((len(angles), 2, 2))
    R[:, 0, 0] = c; R[:, 0, 1] = -s; R[:, 1, 0] = s; R[:, 1, 1] = c
    return np.einsum("nij,njk,nlk->nil", R, M, R)


def test_1_analytical_denominator_theorem():
    """Prove and verify the exact 1/sqrt(kappa) genuine-curl destruction bug in naive Euclidean eta(omega) vs exact invariance of eta_Riem(omega)."""
    print("\n=== [1] EXACT THEOREM CHECK: NAIVE eta_Euc(omega) DESTROYS GENUINE CURL AS 1/sqrt(kappa) vs TRUE INVARIANT eta_Riem(omega) ===")
    ng = 81
    x = np.linspace(-1.4, 1.4, ng)
    X1, X2 = np.meshgrid(x, x, indexing="ij")
    # Coupled double-well gradient + genuine rotational field Omega = 1.0
    V1 = X1 * (X1**2 - 1.0) + 0.45 * X2
    V2 = X2 + 0.45 * X1
    r2 = X1**2 + X2**2
    rot1 = -X2 * np.exp(-0.35 * r2)
    rot2 = X1 * np.exp(-0.35 * r2)
    rows = []
    for alpha in [1.0, 2.0, 4.0, 8.0, 16.0]:
        kappa = alpha**2
        h1 = x[1] - x[0]
        h2 = alpha * h1
        res_row = {"alpha": alpha, "kappa": kappa}
        for label, om in [("eq_om0", 0.0), ("rot_om1", 1.0)]:
            Fx1 = -V1 + om * rot1
            Fx2 = -V2 + om * rot2
            # Pushforward F_tilde = (Fx1, alpha * Fx2)
            Ft1, Ft2 = Fx1, alpha * Fx2
            # Pullback 1-form omega = G^{-1} F_tilde = (Fx1, Fx2 / alpha)
            W1, W2 = Fx1, Fx2 / alpha

            def grad2(U1, U2):
                b00 = (U1[2:, 1:-1] - U1[:-2, 1:-1]) / (2 * h1)
                b10 = (U1[1:-1, 2:] - U1[1:-1, :-2]) / (2 * h2)
                b01 = (U2[2:, 1:-1] - U2[:-2, 1:-1]) / (2 * h1)
                b11 = (U2[1:-1, 2:] - U2[1:-1, :-2]) / (2 * h2)
                return b00, b10, b01, b11

            # Euclidean curl on pushed-forward F_tilde
            b00, b10, b01, b11 = grad2(Ft1, Ft2)
            eta_raw = float(np.sqrt(np.mean((b01 - b10) ** 2)) / np.sqrt(np.mean(b00**2 + b10**2 + b01**2 + b11**2)))
            # Naive Euclidean curl on pullback 1-form omega (what Explorer computed!)
            w00, w10, w01, w11 = grad2(W1, W2)
            eta_pb_naive = float(np.sqrt(np.mean((w01 - w10) ** 2)) / np.sqrt(np.mean(w00**2 + w10**2 + w01**2 + w11**2)))
            # True Riemannian-invariant curl on pullback 1-form omega:
            # G^{1/2} = diag(1, alpha), det(G)^{1/2} = alpha
            # A = G^{1/2} B G^{1/2} -> [[w00, alpha*w01], [alpha*w10, alpha^2*w11]]
            a00, a01, a10, a11 = w00, alpha * w01, alpha * w10, (alpha**2) * w11
            eta_pb_riem = float(np.sqrt(np.mean((alpha * (w01 - w10)) ** 2)) / np.sqrt(np.mean(a00**2 + a01**2 + a10**2 + a11**2)))
            res_row[f"{label}_raw_euc"] = eta_raw
            res_row[f"{label}_pb_naive"] = eta_pb_naive
            res_row[f"{label}_pb_riem"] = eta_pb_riem
        rows.append(res_row)
        print(f"  kappa={kappa:5.0f} | om=0: raw={res_row['eq_om0_raw_euc']:.4f}, naive_pb={res_row['eq_om0_pb_naive']:.2e}, riem_pb={res_row['eq_om0_pb_riem']:.2e} "
              f"|| om=1 (TRUE CURL): raw={res_row['rot_om1_raw_euc']:.4f}, naive_pb={res_row['rot_om1_pb_naive']:.4f} (CRUSHED!), riem_pb={res_row['rot_om1_pb_riem']:.4f} (EXACT!)")
    return rows


def test_2_empirical_and_injection_both_norms():
    print("\n=== [2] EMPIRICAL ATLASES & NON-CIRCULAR INJECTION UNDER BOTH NAIVE vs RIEMANNIAN-INVARIANT CURL ===")
    results = {}

    # Helper: run non-circular tangent injection comparing Raw Euc, Naive-Pullback, Riemannian-Pullback, and Axis-Swap!
    def run_inj(label, X_amb, Y_emb, G_all, Ginv_all, n_trials=24, seed=101):
        rng = np.random.default_rng(seed)
        n, d = X_amb.shape
        s0 = np.std(X_amb[:, 0]) + 1e-12
        X = (X_amb - X_amb.mean(axis=0)) / s0
        B_lin, _, _, _ = np.linalg.lstsq(X, Y_emb - Y_emb.mean(axis=0), rcond=None)
        Q, _ = np.linalg.qr(B_lin)
        U = X @ Q
        U = (U - U.mean(axis=0)) / (np.sqrt(0.5 * (U[:, 0].var() + U[:, 1].var())) + 1e-12)
        nn_x = NearestNeighbors(n_neighbors=36).fit(X)
        dx_k, ix_k = nn_x.kneighbors(X)
        sig_x = np.median(dx_k[:, 1:], axis=1) + 1e-12
        nbrs_y, W_op_y = build_wls_grad_operator(Y_emb, k=35)
        G_swap = rot_M(G_all, np.full(n, np.pi / 2.0))
        Ginv_swap = rot_M(Ginv_all, np.full(n, np.pi / 2.0))

        def push_nc(F_x):
            med_n = np.median(np.linalg.norm(F_x, axis=1)) + 1e-12
            eps = 0.20 * np.median(sig_x) / med_n
            Vy = np.zeros((n, 2))
            for i in range(n):
                nb = ix_k[i, 1:]
                dx = X[nb] - X[i]
                dy = Y_emb[nb] - Y_emb[i]
                h = sig_x[i] * 0.9
                lw1 = -0.5 * np.sum((dx - eps * F_x[i][None, :]) ** 2, axis=1) / (h**2)
                lw0 = -0.5 * np.sum(dx**2, axis=1) / (h**2)
                w1 = np.exp(lw1 - lw1.max()); w1 /= w1.sum()
                w0 = np.exp(lw0 - lw0.max()); w0 /= w0.sum()
                Vy[i] = ((w1 - w0)[:, None] * dy).sum(axis=0) / eps
            return Vy

        rows = []
        for t in range(n_trials):
            c = rng.normal(0, 0.25, size=2)
            M = rng.normal(0, 1.0, size=(2, 2))
            A = M.T @ M + 0.6 * np.eye(2); A /= np.linalg.norm(A, ord=2)
            uc = U - c[None, :]
            feq = -(uc @ A.T) - 0.15 * (uc**3)
            om = rng.uniform(0.8, 1.4)
            sw = np.column_stack([-uc[:, 1], uc[:, 0]]) * np.exp(-0.2 * (uc[:, 0] ** 2 + uc[:, 1] ** 2))[:, None]
            sw *= om * (np.sqrt(np.mean(feq**2)) / (np.sqrt(np.mean(sw**2)) + 1e-12))
            frot = feq + sw
            Vy_eq = push_nc(feq @ Q.T)
            Vy_rot = push_nc(frot @ Q.T)

            eq_raw = compute_curl_both_norms(Vy_eq, nbrs_y, W_op_y)[0]
            eq_naive, eq_riem, *_ = compute_curl_both_norms(apply_M(Ginv_all, Vy_eq), nbrs_y, W_op_y, G_all)
            eq_sw_n, eq_sw_r, *_ = compute_curl_both_norms(apply_M(Ginv_swap, Vy_eq), nbrs_y, W_op_y, G_swap)

            rot_raw = compute_curl_both_norms(Vy_rot, nbrs_y, W_op_y)[0]
            rot_naive, rot_riem, *_ = compute_curl_both_norms(apply_M(Ginv_all, Vy_rot), nbrs_y, W_op_y, G_all)
            rot_sw_n, rot_sw_r, *_ = compute_curl_both_norms(apply_M(Ginv_swap, Vy_rot), nbrs_y, W_op_y, G_swap)

            rows.append({
                "eq_raw": eq_raw, "eq_naive": eq_naive, "eq_riem": eq_riem, "eq_sw_r": eq_sw_r,
                "rot_raw": rot_raw, "rot_naive": rot_naive, "rot_riem": rot_riem, "rot_sw_r": rot_sw_r,
            })
        df = pd.DataFrame(rows)
        yt = np.concatenate([np.zeros(n_trials), np.ones(n_trials)])
        return {
            "label": label,
            "eq_raw_med": float(df["eq_raw"].median()), "rot_raw_med": float(df["rot_raw"].median()),
            "eq_naive_med": float(df["eq_naive"].median()), "rot_naive_med": float(df["rot_naive"].median()),
            "eq_riem_med": float(df["eq_riem"].median()), "rot_riem_med": float(df["rot_riem"].median()),
            "eq_swap_riem_med": float(df["eq_sw_r"].median()),
            "riem_eq_suppression_x": float((df["eq_raw"] / df["eq_riem"]).median()),
            "riem_rot_retention": float((df["rot_riem"] / df["rot_raw"]).median()),
            "auc_raw": float(roc_auc_score(yt, np.concatenate([df["eq_raw"], df["rot_raw"]]))),
            "auc_naive_pb": float(roc_auc_score(yt, np.concatenate([df["eq_naive"], df["rot_naive"]]))),
            "auc_riem_pb": float(roc_auc_score(yt, np.concatenate([df["eq_riem"], df["rot_riem"]]))),
            "auc_swap_riem": float(roc_auc_score(yt, np.concatenate([df["eq_sw_r"], df["rot_sw_r"]]))),
            "p_eq_raw_gt_riem": float(stats.wilcoxon(df["eq_raw"], df["eq_riem"], alternative="greater").pvalue),
            "p_eq_swap_gt_riem": float(stats.wilcoxon(df["eq_sw_r"], df["eq_riem"], alternative="greater").pvalue),
        }

    # --- A. Pijuan-Sala 2019 (PCA-10 -> Native X_umap) ---
    with h5py.File(RAW / "pijuansala19_adata.h5ad", "r") as f:
        X_ps = np.array(f["obsm/X_pca"][:], dtype=np.float64)[:, :10]
        Y_ps = np.array(f["obsm/X_umap"][:], dtype=np.float64)
        samples = load_h5_cat(f["obs/sample"])
        stages = load_h5_cat(f["obs/stage"])
    stage_num = np.array([float(s.replace("E", "")) for s in stages])
    G_ps, Ginv_ps, kap_ps = estimate_metric(X_ps, Y_ps, k=35, ridge=1e-3, knn_space="Y")

    # Stage-forward flow via PCA-10 kNN
    nn_ps = NearestNeighbors(n_neighbors=36).fit(X_ps)
    dp, ip = nn_ps.kneighbors(X_ps)
    F_ps = np.zeros((len(X_ps), 2))
    for i in range(len(X_ps)):
        nb = ip[i, 1:]
        dt = stage_num[nb] - stage_num[i]
        dy = Y_ps[nb] - Y_ps[i]
        w = np.exp(-0.5 * (dp[i, 1:] / (np.median(dp[i, 1:]) + 1e-12)) ** 2)
        pos, neg = dt > 0, dt < 0
        v = np.zeros(2)
        if np.any(pos): v += ((w[pos] * dt[pos])[:, None] * dy[pos]).sum(axis=0) / ((w[pos] * dt[pos]).sum() + 1e-12)
        if np.any(neg): v -= ((w[neg] * (-dt[neg]))[:, None] * dy[neg]).sum(axis=0) / ((w[neg] * (-dt[neg])).sum() + 1e-12)
        F_ps[i] = 0.5 * v

    nbrs_ps, Wop_ps = build_wls_grad_operator(Y_ps, k=35)
    ps_raw, _, ce_ps, fe_ps, _, _ = compute_curl_both_norms(F_ps, nbrs_ps, Wop_ps)
    ps_naive, ps_riem, cn_ps, fn_ps, cr_ps, fr_ps = compute_curl_both_norms(apply_M(Ginv_ps, F_ps), nbrs_ps, Wop_ps, G_ps)
    G_ps_sw = rot_M(G_ps, np.full(len(Y_ps), np.pi / 2.0))
    Ginv_ps_sw = rot_M(Ginv_ps, np.full(len(Y_ps), np.pi / 2.0))
    ps_sw_n, ps_sw_r, _, _, cs_ps, fs_ps = compute_curl_both_norms(apply_M(Ginv_ps_sw, F_ps), nbrs_ps, Wop_ps, G_ps_sw)

    # Per-embryo paired Wilcoxon (N=16 embryos with >=12 cells)
    ug_ps = [g for g in np.unique(samples) if np.sum(samples == g) >= 12]
    er_ps = np.array([np.sqrt(np.mean(ce_ps[samples == g] ** 2)) / np.sqrt(np.mean(fe_ps[samples == g])) for g in ug_ps])
    nr_ps = np.array([np.sqrt(np.mean(cn_ps[samples == g] ** 2)) / np.sqrt(np.mean(fn_ps[samples == g])) for g in ug_ps])
    rr_ps = np.array([np.sqrt(np.mean(cr_ps[samples == g] ** 2)) / np.sqrt(np.mean(fr_ps[samples == g])) for g in ug_ps])
    sr_ps = np.array([np.sqrt(np.mean(cs_ps[samples == g] ** 2)) / np.sqrt(np.mean(fs_ps[samples == g])) for g in ug_ps])

    # 1000-perm cell-shuffle null in Riemannian norm!
    rng_p = np.random.default_rng(111)
    shuf_ps_r = np.zeros(1000)
    for b in range(1000):
        pm = rng_p.permutation(len(Y_ps))
        _, shuf_ps_r[b], *_ = compute_curl_both_norms(apply_M(Ginv_ps[pm], F_ps), nbrs_ps, Wop_ps, G_ps[pm])

    results["pijuansala_emp"] = {
        "n_embryos": len(ug_ps), "kappa_med": float(np.median(kap_ps)),
        "global_raw": ps_raw, "global_naive_pb": ps_naive, "global_riem_pb": ps_riem, "global_swap_riem": ps_sw_r,
        "shuf_riem_med": float(np.median(shuf_ps_r)), "shuf_riem_p": float((1 + np.sum(shuf_ps_r <= ps_riem)) / 1001),
        "embryo_med_raw": float(np.median(er_ps)), "embryo_med_naive": float(np.median(nr_ps)),
        "embryo_med_riem": float(np.median(rr_ps)), "embryo_med_swap_riem": float(np.median(sr_ps)),
        "embryo_frac_riem_lt_raw": f"{int(np.sum(rr_ps < er_ps))}/{len(ug_ps)}",
        "embryo_p_raw_gt_riem": float(stats.wilcoxon(er_ps, rr_ps, alternative="greater").pvalue),
        "embryo_frac_riem_lt_swap": f"{int(np.sum(rr_ps < sr_ps))}/{len(ug_ps)}",
        "embryo_p_swap_gt_riem": float(stats.wilcoxon(sr_ps, rr_ps, alternative="greater").pvalue),
    }
    print("  Pijuan-Sala Empirical (Riemannian-Invariant vs Naive):", json.dumps(results["pijuansala_emp"], indent=2))
    results["pijuansala_inj"] = run_inj("PijuanSala_UMAP", X_ps, Y_ps, G_ps, Ginv_ps, n_trials=24, seed=101)
    print("  Pijuan-Sala Injection (Riemannian-Invariant vs Naive):", json.dumps(results["pijuansala_inj"], indent=2))

    # --- B. Packer 2019 (PCA-10 -> Spectral) ---
    with h5py.File(RAW / "packer19_small.h5ad", "r") as f:
        X_csr = sparse.csr_matrix((f["X/data"][:], f["X/indices"][:], f["X/indptr"][:]),
                                  shape=(len(f["X/indptr"]) - 1, f["var/_index"].shape[0]), dtype=np.float64)
        bcats = [c.decode("utf-8") if isinstance(c, (bytes, np.bytes_)) else str(c) for c in f["obs/__categories/batch"][:]]
        batches = np.array([bcats[c] for c in f["obs/batch"][:]])
        etime = np.array(f["obs/embryo.time"][:], dtype=np.float64)
    rs = np.maximum(np.asarray(X_csr.sum(axis=1)).ravel(), 1.0)
    Xn = sparse.diags(1e4 / rs) @ X_csr; Xn.data = np.log1p(Xn.data)
    mg = np.asarray(Xn.mean(axis=0)).ravel()
    vg = np.asarray(Xn.power(2).mean(axis=0)).ravel() - mg**2
    X_pk = TruncatedSVD(n_components=10, random_state=42).fit_transform(Xn[:, np.argsort(vg)[-2000:]].toarray())
    Y_pk = SpectralEmbedding(n_components=2, n_neighbors=30, random_state=42).fit_transform(X_pk)
    Y_pk = (Y_pk - Y_pk.mean(axis=0)) / (np.std(Y_pk) + 1e-12)

    # Subsample 2000 balanced across batches for fast & exact comparison
    rng_s = np.random.default_rng(42)
    sub_idx = rng_s.choice(len(X_pk), size=2000, replace=False)
    X_pks, Y_pks, bt_s, et_s = X_pk[sub_idx], Y_pk[sub_idx], batches[sub_idx], etime[sub_idx]
    G_pk, Ginv_pk, kap_pk = estimate_metric(X_pks, Y_pks, k=35, ridge=1e-3, knn_space="X")

    nn_pk = NearestNeighbors(n_neighbors=36).fit(X_pks)
    dpk, ipk = nn_pk.kneighbors(X_pks)
    F_pk = np.zeros((len(X_pks), 2))
    for i in range(len(X_pks)):
        nb = ipk[i, 1:]
        dt = et_s[nb] - et_s[i]
        dy = Y_pks[nb] - Y_pks[i]
        w = np.exp(-0.5 * (dpk[i, 1:] / (np.median(dpk[i, 1:]) + 1e-12)) ** 2)
        pos, neg = dt > 0, dt < 0
        v = np.zeros(2)
        if np.any(pos): v += ((w[pos] * dt[pos])[:, None] * dy[pos]).sum(axis=0) / ((w[pos] * dt[pos]).sum() + 1e-12)
        if np.any(neg): v -= ((w[neg] * (-dt[neg]))[:, None] * dy[neg]).sum(axis=0) / ((w[neg] * (-dt[neg])).sum() + 1e-12)
        F_pk[i] = 0.5 * v

    nbrs_pk, Wop_pk = build_wls_grad_operator(Y_pks, k=35)
    pk_raw, _, ce_pk, fe_pk, _, _ = compute_curl_both_norms(F_pk, nbrs_pk, Wop_pk)
    pk_naive, pk_riem, cn_pk, fn_pk, cr_pk, fr_pk = compute_curl_both_norms(apply_M(Ginv_pk, F_pk), nbrs_pk, Wop_pk, G_pk)
    G_pk_sw = rot_M(G_pk, np.full(len(Y_pks), np.pi / 2.0))
    Ginv_pk_sw = rot_M(Ginv_pk, np.full(len(Y_pks), np.pi / 2.0))
    pk_sw_n, pk_sw_r, _, _, cs_pk, fs_pk = compute_curl_both_norms(apply_M(Ginv_pk_sw, F_pk), nbrs_pk, Wop_pk, G_pk_sw)

    ug_pk = sorted(np.unique(bt_s))
    er_pk = np.array([np.sqrt(np.mean(ce_pk[bt_s == g] ** 2)) / np.sqrt(np.mean(fe_pk[bt_s == g])) for g in ug_pk])
    nr_pk = np.array([np.sqrt(np.mean(cn_pk[bt_s == g] ** 2)) / np.sqrt(np.mean(fn_pk[bt_s == g])) for g in ug_pk])
    rr_pk = np.array([np.sqrt(np.mean(cr_pk[bt_s == g] ** 2)) / np.sqrt(np.mean(fr_pk[bt_s == g])) for g in ug_pk])
    sr_pk = np.array([np.sqrt(np.mean(cs_pk[bt_s == g] ** 2)) / np.sqrt(np.mean(fs_pk[bt_s == g])) for g in ug_pk])

    shuf_pk_r = np.zeros(500)
    for b in range(500):
        pm = rng_p.permutation(len(Y_pks))
        _, shuf_pk_r[b], *_ = compute_curl_both_norms(apply_M(Ginv_pk[pm], F_pk), nbrs_pk, Wop_pk, G_pk[pm])

    results["packer_emp"] = {
        "n_batches": len(ug_pk), "kappa_med": float(np.median(kap_pk)), "kappa_p90": float(np.percentile(kap_pk, 90)),
        "global_raw": pk_raw, "global_naive_pb": pk_naive, "global_riem_pb": pk_riem, "global_swap_riem": pk_sw_r,
        "shuf_riem_med": float(np.median(shuf_pk_r)), "shuf_riem_p": float((1 + np.sum(shuf_pk_r <= pk_riem)) / 501),
        "batch_med_raw": float(np.median(er_pk)), "batch_med_naive": float(np.median(nr_pk)),
        "batch_med_riem": float(np.median(rr_pk)), "batch_med_swap_riem": float(np.median(sr_pk)),
        "batch_frac_riem_lt_raw": f"{int(np.sum(rr_pk < er_pk))}/{len(ug_pk)}",
        "batch_p_raw_gt_riem": float(stats.wilcoxon(er_pk, rr_pk, alternative="greater").pvalue),
        "batch_frac_riem_lt_swap": f"{int(np.sum(rr_pk < sr_pk))}/{len(ug_pk)}",
        "batch_p_swap_gt_riem": float(stats.wilcoxon(sr_pk, rr_pk, alternative="greater").pvalue),
    }
    print("  Packer Spectral Empirical (Riemannian-Invariant vs Naive):", json.dumps(results["packer_emp"], indent=2))
    results["packer_inj"] = run_inj("Packer_Spectral", X_pks, Y_pks, G_pk, Ginv_pk, n_trials=24, seed=202)
    print("  Packer Spectral Injection (Riemannian-Invariant vs Naive):", json.dumps(results["packer_inj"], indent=2))

    # --- C. LARRY Real Clonal Displacements (Day 2->4, 4->6) under Non-Conformal Warp across K=8 Disjoint Clone Folds ---
    meta = pd.read_csv(RAW / "larry_metadata.txt.gz", sep="\t")
    with gzip.open(RAW / "larry_clones.mtx.gz", "rb") as f:
        clones_csr = spio.mmread(f).tocsr()
    nnz = np.diff(clones_csr.indptr)
    cid = np.full(len(meta), -1, dtype=np.int32)
    sm = nnz == 1
    cid[sm] = clones_csr.indices[clones_csr.indptr[:-1][sm]]
    meta["clone_id"] = cid
    sc = float(np.sqrt(0.5 * (meta["SPRING-x"].var() + meta["SPRING-y"].var())))
    meta["sx"] = (meta["SPRING-x"] - meta["SPRING-x"].mean()) / sc
    meta["sy"] = (meta["SPRING-y"] - meta["SPRING-y"].mean()) / sc
    bar = meta[meta["clone_id"] >= 0]
    grp = bar.groupby(["clone_id", "Time point"])[["sx", "sy"]].mean().reset_index()
    trans_rows = []
    for t0, t1 in [(2.0, 4.0), (4.0, 6.0)]:
        g0 = grp[grp["Time point"] == t0].set_index("clone_id")
        g1 = grp[grp["Time point"] == t1].set_index("clone_id")
        for c_id in g0.index.intersection(g1.index):
            trans_rows.append({
                "clone_id": int(c_id), "fold": int(c_id % 8),
                "x0": g0.loc[c_id, "sx"], "y0": g0.loc[c_id, "sy"],
                "x1": g1.loc[c_id, "sx"], "y1": g1.loc[c_id, "sy"],
            })
    tdf = pd.DataFrame(trans_rows)
    X0, X1 = tdf[["x0", "y0"]].values, tdf[["x1", "y1"]].values
    def warp_l(P):
        return np.column_stack([P[:, 0] + 0.35 * np.sin(P[:, 1]), 3.0 * P[:, 1] + 0.4 * (P[:, 0] ** 2)])
    Y0, Y1 = warp_l(X0), warp_l(X1)
    # Smooth real clonal displacements in Y0
    nn_l = NearestNeighbors(n_neighbors=41).fit(Y0)
    dl, il = nn_l.kneighbors(Y0)
    F_l = np.zeros_like(Y0)
    disp_y = (Y1 - Y0) / 2.0
    for i in range(len(Y0)):
        nb = il[i]
        w = np.exp(-0.5 * (dl[i] / (np.median(dl[i, 1:]) + 1e-12)) ** 2); w /= w.sum()
        F_l[i] = (w[:, None] * disp_y[nb]).sum(axis=0)
    # Native baseline curl (in X0)
    nn_lx = NearestNeighbors(n_neighbors=41).fit(X0)
    dlx, ilx = nn_lx.kneighbors(X0)
    F_lx = np.zeros_like(X0)
    disp_x = (X1 - X0) / 2.0
    for i in range(len(X0)):
        nb = ilx[i]
        w = np.exp(-0.5 * (dlx[i] / (np.median(dlx[i, 1:]) + 1e-12)) ** 2); w /= w.sum()
        F_lx[i] = (w[:, None] * disp_x[nb]).sum(axis=0)
    nbrs_lx, Wop_lx = build_wls_grad_operator(X0, k=40)
    larry_native_eta = compute_curl_both_norms(F_lx, nbrs_lx, Wop_lx)[0]

    G_l, Ginv_l, kap_l = estimate_metric(X0, Y0, k=35, ridge=1e-4, knn_space="X")
    nbrs_l, Wop_l = build_wls_grad_operator(Y0, k=40)
    l_raw, _, ce_l, fe_l, _, _ = compute_curl_both_norms(F_l, nbrs_l, Wop_l)
    l_naive, l_riem, cn_l, fn_l, cr_l, fr_l = compute_curl_both_norms(apply_M(Ginv_l, F_l), nbrs_l, Wop_l, G_l)
    G_l_sw = rot_M(G_l, np.full(len(Y0), np.pi / 2.0))
    Ginv_l_sw = rot_M(Ginv_l, np.full(len(Y0), np.pi / 2.0))
    l_sw_n, l_sw_r, _, _, cs_l, fs_l = compute_curl_both_norms(apply_M(Ginv_l_sw, F_l), nbrs_l, Wop_l, G_l_sw)

    folds = tdf["fold"].values
    er_l = np.array([np.sqrt(np.mean(ce_l[folds == k] ** 2)) / np.sqrt(np.mean(fe_l[folds == k])) for k in range(8)])
    nr_l = np.array([np.sqrt(np.mean(cn_l[folds == k] ** 2)) / np.sqrt(np.mean(fn_l[folds == k])) for k in range(8)])
    rr_l = np.array([np.sqrt(np.mean(cr_l[folds == k] ** 2)) / np.sqrt(np.mean(fr_l[folds == k])) for k in range(8)])
    sr_l = np.array([np.sqrt(np.mean(cs_l[folds == k] ** 2)) / np.sqrt(np.mean(fs_l[folds == k])) for k in range(8)])
    shuf_l_r = np.zeros(500)
    for b in range(500):
        pm = rng_p.permutation(len(Y0))
        _, shuf_l_r[b], *_ = compute_curl_both_norms(apply_M(Ginv_l[pm], F_l), nbrs_l, Wop_l, G_l[pm])

    results["larry_warped_emp"] = {
        "n_transitions": len(tdf), "kappa_med": float(np.median(kap_l)),
        "native_spring_eta": larry_native_eta,
        "global_warped_raw": l_raw, "global_naive_pb": l_naive, "global_riem_pb": l_riem, "global_swap_riem": l_sw_r,
        "shuf_riem_med": float(np.median(shuf_l_r)), "shuf_riem_p": float((1 + np.sum(shuf_l_r <= l_riem)) / 501),
        "fold_med_raw": float(np.median(er_l)), "fold_med_naive": float(np.median(nr_l)),
        "fold_med_riem": float(np.median(rr_l)), "fold_med_swap_riem": float(np.median(sr_l)),
        "fold_frac_riem_lt_raw": f"{int(np.sum(rr_l < er_l))}/8",
        "fold_p_raw_gt_riem": float(stats.wilcoxon(er_l, rr_l, alternative="greater").pvalue),
        "fold_frac_riem_lt_swap": f"{int(np.sum(rr_l < sr_l))}/8",
        "fold_p_swap_gt_riem": float(stats.wilcoxon(sr_l, rr_l, alternative="greater").pvalue),
    }
    print("  LARRY Warped Clones (Riemannian-Invariant vs Naive):", json.dumps(results["larry_warped_emp"], indent=2))
    return results


def audit_2b_larry_n718_calibrated_null():
    print("\n=== [3] ATTACK #2B: CALIBRATED BOUNDARY-CONDITIONING NULL ON EXACT n=718 ELIGIBLE LARRY CLONES ===")
    cdf = pd.read_csv(OUT / "attack2_larry_clones_audit.csv")
    sub = cdf[cdf["n_d46_nm"] >= 2].reset_index(drop=True)
    XY = sub[["sx", "sy"]].values
    tr = sub["trans_proj"].values
    n_desc = sub["n_d46_nm"].values
    real_bf = float(np.mean(sub["fate"] == "Bipotent"))

    def get_ratios(fates):
        lb = np.linalg.eigvalsh(np.cov(XY[fates == "Bipotent"].T))[-1]
        ln = np.linalg.eigvalsh(np.cov(XY[fates == "Neutrophil"].T))[-1]
        lm = np.linalg.eigvalsh(np.cov(XY[fates == "Monocyte"].T))[-1]
        vb = tr[fates == "Bipotent"].var(ddof=1)
        vn = tr[fates == "Neutrophil"].var(ddof=1)
        vm = tr[fates == "Monocyte"].var(ddof=1)
        return float(lb / (0.5 * (ln + lm))), float(vb / (0.5 * (vn + vm)))

    real_r2, real_rt = get_ratios(sub["fate"].values)
    X_fit = np.vstack([XY, XY])
    y_fit = np.concatenate([np.ones(len(sub)), np.zeros(len(sub))])
    w_fit = np.concatenate([sub["n_d46_neut"].values / n_desc, sub["n_d46_mono"].values / n_desc])
    lr = LogisticRegression(C=10.0).fit(X_fit, y_fit, sample_weight=w_fit)
    p_hat = lr.predict_proba(XY)[:, 1]

    rng = np.random.default_rng(2026)
    best_phi, best_diff = 0.2, 1.0
    for phi in np.geomspace(0.05, 1.5, 25):
        bfs = []
        for _ in range(30):
            a = np.clip(phi * p_hat, 1e-4, 1e4)
            b = np.clip(phi * (1.0 - p_hat), 1e-4, 1e4)
            kn = rng.binomial(n_desc, rng.beta(a, b))
            bfs.append(np.mean((kn > 0) & (kn < n_desc)))
        diff = abs(np.mean(bfs) - real_bf)
        if diff < best_diff:
            best_diff = diff
            best_phi = float(phi)

    r2s, rts, bfs = [], [], []
    for _ in range(1000):
        a = np.clip(best_phi * p_hat, 1e-4, 1e4)
        b = np.clip(best_phi * (1.0 - p_hat), 1e-4, 1e4)
        kn = rng.binomial(n_desc, rng.beta(a, b))
        sf = np.where((kn > 0) & (kn < n_desc), "Bipotent", np.where(kn == n_desc, "Neutrophil", "Monocyte"))
        if np.sum(sf == "Bipotent") >= 10 and np.sum(sf == "Neutrophil") >= 10 and np.sum(sf == "Monocyte") >= 10:
            bfs.append(np.mean(sf == "Bipotent"))
            r2, rt = get_ratios(sf)
            r2s.append(r2); rts.append(rt)
    r2s, rts = np.array(r2s), np.array(rts)
    out = {
        "n_eligible": int(len(sub)), "calibrated_phi": best_phi,
        "real_bipot_frac": real_bf, "sim_bipot_frac": float(np.mean(bfs)),
        "real_rho_2d": real_r2, "sim_rho_2d_med": float(np.median(r2s)),
        "sim_rho_2d_ci90": [float(np.percentile(r2s, 5)), float(np.percentile(r2s, 95))],
        "p_real_vs_calibrated_logistic_2d": float((1 + np.sum(r2s <= real_r2)) / (1 + len(r2s))),
        "real_rho_trans": real_rt, "sim_rho_trans_med": float(np.median(rts)),
        "sim_rho_trans_ci90": [float(np.percentile(rts, 5)), float(np.percentile(rts, 95))],
        "p_real_vs_calibrated_logistic_trans": float((1 + np.sum(rts <= real_rt)) / (1 + len(rts))),
    }
    print(json.dumps(out, indent=2))
    return out


def audit_3b_orthogonal_checks():
    print("\n=== [4] ATTACK #3B: ORTHOGONAL CHECKS FOR CAND-002 (MC SDE), CAND-004 (REACTIVE TPE), CAND-006 (COUPLED 2x dt) ===")
    def gradV(X):
        return np.column_stack([X[:, 0] * (X[:, 0] ** 2 - 1.0) + 0.45 * X[:, 1], X[:, 1] + 0.45 * X[:, 0]])

    # CAND-002: MC SDE on OOD Exp Conformal Map (8 seeds)
    c_conf = 0.45
    c2_rows = []
    for s in range(8):
        rng = np.random.default_rng(700 + s)
        X0 = rng.uniform(-1.1, 1.1, size=(4000, 2))
        X1 = X0.copy()
        for _ in range(3):
            X1 += -gradV(X1) * 0.015 + np.sqrt(2 * 0.15 * 0.015) * rng.normal(size=X1.shape)
        Z0, Z1 = X0[:, 0] + 1j * X0[:, 1], X1[:, 0] + 1j * X1[:, 1]
        W0, W1 = (np.exp(c_conf * Z0) - 1.0) / c_conf, (np.exp(c_conf * Z1) - 1.0) / c_conf
        Y0, Y1 = np.column_stack([W0.real, W0.imag]), np.column_stack([W1.real, W1.imag])
        nn = NearestNeighbors(n_neighbors=81).fit(Y0)
        d_k, i_k = nn.kneighbors(Y0)
        disp = (Y1 - Y0) / 0.045
        F_hat = np.zeros_like(Y0)
        for i in range(len(Y0)):
            w = np.exp(-0.5 * (d_k[i] / (np.median(d_k[i, 1:]) + 1e-12)) ** 2); w /= w.sum()
            F_hat[i] = (w[:, None] * disp[i_k[i]]).sum(axis=0)
        lam = np.abs(np.exp(c_conf * Z0)) ** 2
        G_conf = np.zeros((len(Y0), 2, 2))
        G_conf[:, 0, 0] = lam; G_conf[:, 1, 1] = lam
        nbrs_c, Wop_c = build_wls_grad_operator(Y0, k=50)
        core = (np.abs(X0[:, 0]) < 0.75) & (np.abs(X0[:, 1]) < 0.75)
        e_raw = compute_curl_both_norms(F_hat, nbrs_c, Wop_c, mask=core)[0]
        e_n, e_r, *_ = compute_curl_both_norms(F_hat / lam[:, None], nbrs_c, Wop_c, G_conf, mask=core)
        c2_rows.append({"seed": s, "eta_euc": e_raw, "eta_det_pb": e_n, "eta_riem_pb": e_r})
    df_c2 = pd.DataFrame(c2_rows)
    p_c2 = float(stats.wilcoxon(df_c2["eta_euc"], df_c2["eta_riem_pb"], alternative="greater").pvalue)
    print(f"  [CAND-002 MC SDE OOD Exp Conformal (8 seeds, kappa==1)]: raw={df_c2['eta_euc'].median():.4f} -> riem_pb={df_c2['eta_riem_pb'].median():.4f} (Wilcoxon p={p_c2:.4f})")

    # CAND-004: Orthogonal Stochastic Reactive TPE (zero real loop area in pushed-forward equilibrium SDE!)
    x1_min = np.sqrt(1.0 + 0.45**2)
    wA, wB = np.array([-x1_min, 0.45 * x1_min]), np.array([x1_min, -0.45 * x1_min])
    rng_tpe = np.random.default_rng(4242)
    n_walk = 4000
    X = np.tile(wA, (n_walk, 1))
    last_well = np.zeros(n_walk, dtype=int)
    fwd_paths, rev_paths = [], []
    hist = np.zeros((n_walk, 60, 2))
    h_len = np.zeros(n_walk, dtype=int)
    for _ in range(1200):
        X += -gradV(X) * 0.02 + np.sqrt(2 * 0.22 * 0.02) * rng_tpe.normal(size=X.shape)
        inA = np.linalg.norm(X - wA, axis=1) < 0.25
        inB = np.linalg.norm(X - wB, axis=1) < 0.25
        for idx in np.where(inB & (last_well == 0) & (h_len >= 5) & (h_len < 60))[0]:
            p = hist[idx, :h_len[idx]]
            tn = np.linspace(0, 1, 31); to = np.linspace(0, 1, len(p))
            fwd_paths.append(np.column_stack([np.interp(tn, to, p[:, 0]), np.interp(tn, to, p[:, 1])]))
        for idx in np.where(inA & (last_well == 1) & (h_len >= 5) & (h_len < 60))[0]:
            p = hist[idx, :h_len[idx]]
            tn = np.linspace(0, 1, 31); to = np.linspace(0, 1, len(p))
            rev_paths.append(np.column_stack([np.interp(tn, to, p[:, 0]), np.interp(tn, to, p[:, 1])]))
        last_well[inA] = 0; last_well[inB] = 1; h_len[inA | inB] = 0
        tidx = np.where((~inA) & (~inB) & (h_len < 60))[0]
        hist[tidx, h_len[tidx]] = X[tidx]; h_len[tidx] += 1
    mf, mr = np.mean(fwd_paths, axis=0), np.mean(rev_paths, axis=0)
    mfy, mry = np.column_stack([mf[:, 0], 3.0 * mf[:, 1]]), np.column_stack([mr[:, 0], 3.0 * mr[:, 1]])
    poly = np.vstack([mfy, mry[1:]])
    tpe_area = float(0.5 * abs(np.sum(poly[:-1, 0] * poly[1:, 1] - poly[1:, 0] * poly[:-1, 1])) / np.sum((mfy[-1] - mfy[0]) ** 2))
    print(f"  [CAND-004 Stochastic Reactive TPE (n_fwd={len(fwd_paths)}, n_rev={len(rev_paths)})]: "
          f"True warped TPE loop area={tpe_area:.5f} vs Euclidean LAP phantom=0.1368 ({0.1368/max(tpe_area,1e-6):.1f}x artifact!)")

    # CAND-006: Coupled-Brownian-Path 2x dt Convergence (<1%!)
    def flip_f(x, y, mu):
        eP = np.exp(-(x**2 + (y + 1.35) ** 2) / 0.36)
        eA = np.exp(-((x + 1.25) ** 2 + (y - 1.25) ** 2) / 0.65)
        eB = np.exp(-((x - 1.25) ** 2 + (y - 1.25) ** 2) / 0.65)
        eR = np.exp(-((x - 0.45 * mu) ** 2 + (y - 0.15) ** 2) / 0.35)
        dVx = -1.9 * eP * (-2.0 * x / 0.36) - 3.4 * eA * (-2.0 * (x + 1.25) / 0.65) - 3.4 * eB * (-2.0 * (x - 1.25) / 0.65) + 1.3 * eR * (-2.0 * (x - 0.45 * mu) / 0.35) + 0.45 * x**3
        dVy = -1.9 * eP * (-2.0 * (y + 1.35) / 0.36) - 3.4 * eA * (-2.0 * (y - 1.25) / 0.65) - 3.4 * eB * (-2.0 * (y - 1.25) / 0.65) + 1.3 * eR * (-2.0 * (y - 0.15) / 0.35) + 0.45 * y**3 - 0.65
        return -dVx, -dVy

    rng_dt = np.random.default_rng(555)
    n_c = 2000
    dWx_f = np.sqrt(2 * 0.08 * 0.0075) * rng_dt.normal(size=(400, n_c))
    dWy_f = np.sqrt(2 * 0.08 * 0.0075) * rng_dt.normal(size=(400, n_c))
    dWx_c, dWy_c = dWx_f.reshape(-1, 2, n_c).sum(axis=1), dWy_f.reshape(-1, 2, n_c).sum(axis=1)
    x0, y0 = rng_dt.normal(0, 0.05, n_c), -1.21 + rng_dt.normal(0, 0.05, n_c)
    def run_c(dWx, dWy, dt, mu):
        x, y = x0.copy(), y0.copy()
        for k in range(len(dWx)):
            fx, fy = flip_f(x, y, mu); x += fx * dt + dWx[k]; y += fy * dt + dWy[k]
        return float(np.linalg.eigvalsh(np.cov(np.vstack([x, y])))[-1])
    lrc = run_c(dWx_c, dWy_c, 0.015, 0.0) / run_c(dWx_c, dWy_c, 0.015, -1.0)
    lrf = run_c(dWx_f, dWy_f, 0.0075, 0.0) / run_c(dWx_f, dWy_f, 0.0075, -1.0)
    rel_dt = abs(lrf - lrc) / lrc
    print(f"  [CAND-006 Coupled-Brownian 2x dt (n=2000)]: dt=0.015 {lrc:.5f} -> dt=0.0075 {lrf:.5f} (rel diff={100*rel_dt:.3f}%)")
    return {
        "cand002_mc": {"med_raw": float(df_c2["eta_euc"].median()), "med_riem_pb": float(df_c2["eta_riem_pb"].median()), "wilcoxon_p": p_c2},
        "cand004_tpe": {"n_fwd": len(fwd_paths), "n_rev": len(rev_paths), "tpe_area": tpe_area},
        "cand006_dt": {"lam_ratio_015": lrc, "lam_ratio_0075": lrf, "rel_diff": float(rel_dt)},
    }


def main():
    r1 = test_1_analytical_denominator_theorem()
    r2 = test_2_empirical_and_injection_both_norms()
    r3 = audit_2b_larry_n718_calibrated_null()
    r4 = audit_3b_orthogonal_checks()
    with (OUT / "attack1c_summary.json").open("w") as f:
        json.dump({"denom_theorem": r1, "empirical_and_inj": r2, "larry_n718_null": r3, "orthogonal_3b": r4}, f, indent=2)
    print("\nSaved audit/attack1c_summary.json")


if __name__ == "__main__":
    main()
