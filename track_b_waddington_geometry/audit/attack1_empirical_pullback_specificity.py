#!/usr/bin/env python3
"""
Independent Zero-Trust Red-Team Audit — Attack #1:
Metric-Pullback Specificity, Scrambled-Metric/Rotated-Frame Null Controls,
Non-Circular Synthetic Ground-Truth Injection on Real Empirical Atlases,
and OOD Exp-Trig Grid Convergence & Noise-Linear Ito Residual (CAND-003, CAND-001, CAND-010).

Zero imports from Explorer scripts/. Reads raw_data/ directly.
"""

import gzip
import json
import os
from pathlib import Path
import warnings

import h5py
import numpy as np
import pandas as pd
from scipy import io as spio
from scipy import sparse, stats
from sklearn.decomposition import TruncatedSVD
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


def load_pijuansala():
    with h5py.File(RAW / "pijuansala19_adata.h5ad", "r") as f:
        X_pca = np.array(f["obsm/X_pca"][:], dtype=np.float64)
        X_umap = np.array(f["obsm/X_umap"][:], dtype=np.float64)
        samples = load_h5_cat(f["obs/sample"])
        stages = load_h5_cat(f["obs/stage"])
        batches = load_h5_cat(f["obs/sequencing.batch"])
        celltypes = load_h5_cat(f["obs/celltype"])
        data = f["X/data"][:]
        indices = f["X/indices"][:]
        indptr = f["X/indptr"][:]
        X_csr = sparse.csr_matrix((data, indices, indptr), shape=(len(indptr) - 1, f["var/index"].shape[0]))
        libsize = np.asarray(X_csr.sum(axis=1)).ravel()
    stage_map = {s: float(s.replace("E", "")) for s in np.unique(stages)}
    stage_num = np.array([stage_map[s] for s in stages], dtype=np.float64)
    return {
        "X_pca": X_pca,
        "X_umap": X_umap,
        "samples": samples,
        "stage_num": stage_num,
        "batches": batches,
        "celltypes": celltypes,
        "libsize": libsize,
    }


def load_packer():
    with h5py.File(RAW / "packer19_small.h5ad", "r") as f:
        data = f["X/data"][:]
        indices = f["X/indices"][:]
        indptr = f["X/indptr"][:]
        n_cells = len(indptr) - 1
        n_genes = f["var/_index"].shape[0]
        X_csr = sparse.csr_matrix((data, indices, indptr), shape=(n_cells, n_genes), dtype=np.float64)
        batch_cats = [c.decode("utf-8") if isinstance(c, (bytes, np.bytes_)) else str(c) for c in f["obs/__categories/batch"][:]]
        batch_codes = f["obs/batch"][:]
        batches = np.array([batch_cats[c] for c in batch_codes])
        etime = np.array(f["obs/embryo.time"][:], dtype=np.float64)
        numi = np.array(f["obs/n.umi"][:], dtype=np.float64)
        # Standard library-size log1p + top 2000 HVG + PCA-15
        row_sums = np.asarray(X_csr.sum(axis=1)).ravel()
        row_sums[row_sums == 0] = 1.0
        scale = 1e4 / row_sums
        X_norm = sparse.diags(scale) @ X_csr
        X_norm.data = np.log1p(X_norm.data)
        mean = np.asarray(X_norm.mean(axis=0)).ravel()
        mean_sq = np.asarray(X_norm.power(2).mean(axis=0)).ravel()
        var = mean_sq - mean**2
        top_idx = np.argsort(var)[-2000:]
        X_sub = X_norm[:, top_idx].toarray()
        X_sub -= X_sub.mean(axis=0, keepdims=True)
        svd = TruncatedSVD(n_components=15, random_state=42)
        X_pca = svd.fit_transform(X_sub)
    return {"X_pca": X_pca, "batches": batches, "etime": etime, "numi": numi}


def estimate_local_pushforward_metric(X_amb, Y_emb, k=35, ridge=1e-4):
    """
    Independent WLS estimation of local map differential J = dY/dX (2 x d_amb)
    and pushforward inverse metric G = J J^T (2 x 2) at every cell in Y_emb.
    """
    n, d = X_amb.shape
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Y_emb)
    dists, idxs = nn.kneighbors(Y_emb)
    G_all = np.zeros((n, 2, 2))
    Ginv_all = np.zeros((n, 2, 2))
    kappa_all = np.zeros(n)
    J_all = np.zeros((n, 2, d))
    for i in range(n):
        nbrs = idxs[i, 1:]
        dy = Y_emb[nbrs] - Y_emb[i]  # (k, 2)
        dx = X_amb[nbrs] - X_amb[i]  # (k, d)
        # Gaussian weights in embedding space
        sig = np.median(dists[i, 1:]) + 1e-12
        w = np.exp(-0.5 * (dists[i, 1:] / sig) ** 2)
        sw = np.sqrt(w)[:, None]
        dx_w = dx * sw
        dy_w = dy * sw
        # Ridge solve: (dx_w^T dx_w + reg I) J^T = dx_w^T dy_w
        A = dx_w.T @ dx_w
        reg = ridge * (np.trace(A) / d + 1e-12) * np.eye(d)
        JT = np.linalg.solve(A + reg, dx_w.T @ dy_w)  # (d, 2)
        J = JT.T  # (2, d)
        G = J @ J.T
        eigvals, eigvecs = np.linalg.eigh(G)
        eigvals = np.maximum(eigvals, 1e-8 * max(eigvals.max(), 1e-12))
        G_reg = (eigvecs * eigvals) @ eigvecs.T
        G_inv = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
        J_all[i] = J
        G_all[i] = G_reg
        Ginv_all[i] = G_inv
        kappa_all[i] = eigvals.max() / eigvals.min()
    return J_all, G_all, Ginv_all, kappa_all


def build_wls_grad_operator(Y_emb, k=35):
    """
    Precompute exact local Gaussian-WLS gradient operator for Y_emb:
    For any 2D vector field F (n, 2), at every cell i:
      B_i[a, b] = dF_b / dy_a = sum_{m=1..k} W_op[i, a, m] * (F[nbrs[i, m], b] - F[i, b])
    Returns (nbrs (n, k), W_op (n, 2, k)).
    """
    n = Y_emb.shape[0]
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Y_emb)
    dists, idxs = nn.kneighbors(Y_emb)
    nbrs = idxs[:, 1:]  # (n, k)
    d = dists[:, 1:]  # (n, k)
    sig = np.median(d, axis=1, keepdims=True) + 1e-12
    w = np.exp(-0.5 * (d / sig) ** 2)  # (n, k)
    dy = Y_emb[nbrs] - Y_emb[:, None, :]  # (n, k, 2)
    # Normal matrix A_i = sum_m w_{im} dy_{im} dy_{im}^T + 1e-8 I
    wdy = w[:, :, None] * dy  # (n, k, 2)
    A = np.einsum("nka,nkb->nab", wdy, dy)
    A[:, 0, 0] += 1e-8
    A[:, 1, 1] += 1e-8
    detA = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
    Ainv = np.zeros_like(A)
    Ainv[:, 0, 0] = A[:, 1, 1] / detA
    Ainv[:, 0, 1] = -A[:, 0, 1] / detA
    Ainv[:, 1, 0] = -A[:, 1, 0] / detA
    Ainv[:, 1, 1] = A[:, 0, 0] / detA
    # W_op[i, a, m] = sum_c Ainv[i, a, c] * w[i, m] * dy[i, m, c]
    W_op = np.einsum("nac,nkc->nak", Ainv, wdy)  # (n, 2, k)
    return nbrs, W_op


def compute_curl_fast(F_vec, nbrs, W_op, mask=None):
    df = F_vec[nbrs] - F_vec[:, None, :]  # (n, k, 2)
    B = np.einsum("nak,nkb->nab", W_op, df)  # B[:, a, b] = dF_b / dy_a
    curls = B[:, 0, 1] - B[:, 1, 0]
    frob_sq = np.sum(B**2, axis=(1, 2))
    if mask is None:
        eta = float(np.sqrt(np.mean(curls**2)) / (np.sqrt(np.mean(frob_sq)) + 1e-15))
    else:
        eta = float(np.sqrt(np.mean(curls[mask] ** 2)) / (np.sqrt(np.mean(frob_sq[mask])) + 1e-15))
    return eta, curls, frob_sq


def compute_pointcloud_curl_ratio(Y_emb, F_vec, k=35, mask=None):
    nbrs, W_op = build_wls_grad_operator(Y_emb, k=k)
    return compute_curl_fast(F_vec, nbrs, W_op, mask=mask)


def build_empirical_time_flow(Y_emb, time_var, k=35):
    """
    Construct empirical developmental-time velocity field in embedding space via
    local forward-in-time neighbor displacement (independent of Explorer's implementation).
    """
    n = Y_emb.shape[0]
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Y_emb)
    dists, idxs = nn.kneighbors(Y_emb)
    V = np.zeros((n, 2))
    for i in range(n):
        nbrs = idxs[i, 1:]
        dy = Y_emb[nbrs] - Y_emb[i]
        dt = time_var[nbrs] - time_var[i]
        sig = np.median(dists[i, 1:]) + 1e-12
        w = np.exp(-0.5 * (dists[i, 1:] / sig) ** 2)
        pos = dt > 0
        neg = dt < 0
        v_fwd = np.zeros(2)
        if np.any(pos):
            wp = w[pos] * dt[pos]
            v_fwd += (wp[:, None] * dy[pos]).sum(axis=0) / (wp.sum() + 1e-12)
        if np.any(neg):
            wn = w[neg] * (-dt[neg])
            v_fwd -= (wn[:, None] * dy[neg]).sum(axis=0) / (wn.sum() + 1e-12)
        V[i] = 0.5 * v_fwd
    return V


def apply_matrix_field(M_all, F_vec):
    return np.einsum("nij,nj->ni", M_all, F_vec)


def rotate_matrix_field(Ginv_all, angles):
    """Rotate each 2x2 symmetric matrix Ginv_i by R(theta_i) Ginv_i R(theta_i)^T, preserving exact eigenvalues & norms."""
    c = np.cos(angles)
    s = np.sin(angles)
    R = np.zeros((len(angles), 2, 2))
    R[:, 0, 0] = c
    R[:, 0, 1] = -s
    R[:, 1, 0] = s
    R[:, 1, 1] = c
    return np.einsum("nij,njk,nlk->nil", R, Ginv_all, R)


def run_null_specificity_battery(name, Y_emb, F_emp, Ginv_all, group_labels, min_group_size=12, k_curl=35, n_perm=1000, seed=123):
    """
    Attack #1(a): Compare true G^{-1} pullback against 4 increasingly tough norm-matched nulls:
      1. Cell-shuffled G^{-1} (n_perm=1000; preserves global eigenvalue multiset, breaks spatial alignment)
      2. Per-cell random orthogonal frame rotation (preserves exact local eigenvalues & norms at every cell)
      3. Global coherent frame rotation R(theta_0) G^{-1} R(theta_0)^T across 35 uniform angles in (0, pi),
         INCLUDING deterministic worst-case axis swap theta_0 = pi/2 (zero added roughness, identical norms!)
         AND smooth random angle field theta(y) = a0 + a1*y1 + a2*y2 (n_smooth=500)
      4. Isotropic det-matched & trace-matched scalar scaling (tests whether scalar rescaling alone explains curl drop)
    Evaluated BOTH globally AND per independent biological replicate (embryo/batch)!
    """
    rng = np.random.default_rng(seed)
    n = len(Y_emb)
    nbrs, W_op = build_wls_grad_operator(Y_emb, k=k_curl)

    # Global curl
    eta_euc_glob, curls_euc, frob_euc = compute_curl_fast(F_emp, nbrs, W_op)
    F_pb = apply_matrix_field(Ginv_all, F_emp)
    eta_pb_glob, curls_pb, frob_pb = compute_curl_fast(F_pb, nbrs, W_op)

    # Axis-swap (theta = pi/2): exact same smoothness & norms, orthogonal anisotropy axes!
    Ginv_swap = rotate_matrix_field(Ginv_all, np.full(n, np.pi / 2.0))
    F_swap = apply_matrix_field(Ginv_swap, F_emp)
    eta_swap_glob, curls_swap, frob_swap = compute_curl_fast(F_swap, nbrs, W_op)

    # Isotropic det-matched scaling: det(Ginv)^{1/2} I_2
    dets = np.linalg.det(Ginv_all)
    iso_scale = np.sqrt(np.maximum(dets, 1e-18))
    F_iso = F_emp * iso_scale[:, None]
    eta_iso_glob, curls_iso, frob_iso = compute_curl_fast(F_iso, nbrs, W_op)

    # Trace-matched isotropic scaling: 0.5*tr(Ginv) I_2
    tr_scale = 0.5 * (Ginv_all[:, 0, 0] + Ginv_all[:, 1, 1])
    F_tr = F_emp * tr_scale[:, None]
    eta_tr_glob, curls_tr, frob_tr = compute_curl_fast(F_tr, nbrs, W_op)

    # Coherent global rotation grid (35 angles in (0, pi), excluding 0)
    angles_grid = np.linspace(np.pi / 36.0, np.pi - np.pi / 36.0, 35)
    eta_coh_rot = np.array([
        compute_curl_fast(apply_matrix_field(rotate_matrix_field(Ginv_all, np.full(n, ang)), F_emp), nbrs, W_op)[0]
        for ang in angles_grid
    ])

    yn = (Y_emb - Y_emb.mean(axis=0)) / (Y_emb.std(axis=0) + 1e-12)
    eta_shuf = np.zeros(n_perm)
    for b in range(n_perm):
        perm = rng.permutation(n)
        eta_shuf[b], _, _ = compute_curl_fast(apply_matrix_field(Ginv_all[perm], F_emp), nbrs, W_op)

    n_smooth = 500
    eta_smooth_rot = np.zeros(n_smooth)
    eta_cell_rot = np.zeros(n_smooth)
    for b in range(n_smooth):
        a0 = rng.uniform(0.25, np.pi - 0.25)
        a1, a2 = rng.normal(0.0, 0.3, size=2)
        ang_s = a0 + a1 * yn[:, 0] + a2 * yn[:, 1]
        eta_smooth_rot[b], _, _ = compute_curl_fast(
            apply_matrix_field(rotate_matrix_field(Ginv_all, ang_s), F_emp), nbrs, W_op
        )
        ang_c = rng.uniform(0.0, np.pi, size=n)
        eta_cell_rot[b], _, _ = compute_curl_fast(
            apply_matrix_field(rotate_matrix_field(Ginv_all, ang_c), F_emp), nbrs, W_op
        )

    # Replicate-level (embryo / batch) paired comparisons!
    uniq_groups = [g for g in np.unique(group_labels) if np.sum(group_labels == g) >= min_group_size]
    rep_rows = []
    for g in uniq_groups:
        m = group_labels == g
        e_euc = np.sqrt(np.mean(curls_euc[m] ** 2)) / (np.sqrt(np.mean(frob_euc[m])) + 1e-15)
        e_pb = np.sqrt(np.mean(curls_pb[m] ** 2)) / (np.sqrt(np.mean(frob_pb[m])) + 1e-15)
        e_swap = np.sqrt(np.mean(curls_swap[m] ** 2)) / (np.sqrt(np.mean(frob_swap[m])) + 1e-15)
        e_iso = np.sqrt(np.mean(curls_iso[m] ** 2)) / (np.sqrt(np.mean(frob_iso[m])) + 1e-15)
        e_tr = np.sqrt(np.mean(curls_tr[m] ** 2)) / (np.sqrt(np.mean(frob_tr[m])) + 1e-15)
        rep_rows.append({
            "replicate": str(g),
            "n_cells": int(m.sum()),
            "eta_euc": float(e_euc),
            "eta_true_pb": float(e_pb),
            "eta_swap_pi2": float(e_swap),
            "eta_iso_det": float(e_iso),
            "eta_iso_trace": float(e_tr),
        })
    df_rep = pd.DataFrame(rep_rows)

    def paired_wilcoxon(a, b):
        diff = a - b
        if np.all(diff == 0):
            return 1.0
        return float(stats.wilcoxon(a, b, alternative="greater").pvalue)

    res = {
        "dataset": name,
        "n_cells": int(n),
        "n_replicates": int(len(df_rep)),
        "global": {
            "eta_euc": eta_euc_glob,
            "eta_true_pb": eta_pb_glob,
            "eta_swap_pi2": eta_swap_glob,
            "eta_iso_det": eta_iso_glob,
            "eta_iso_trace": eta_tr_glob,
            "coh_rot_median": float(np.median(eta_coh_rot)),
            "coh_rot_min": float(np.min(eta_coh_rot)),
            "coh_rot_frac_gt_true": float(np.mean(eta_coh_rot > eta_pb_glob)),
            "cell_shuffled_median": float(np.median(eta_shuf)),
            "cell_shuffled_p": float((1 + np.sum(eta_shuf <= eta_pb_glob)) / (1 + n_perm)),
            "smooth_rot_median": float(np.median(eta_smooth_rot)),
            "smooth_rot_p": float((1 + np.sum(eta_smooth_rot <= eta_pb_glob)) / (1 + n_smooth)),
            "cell_rot_median": float(np.median(eta_cell_rot)),
            "cell_rot_p": float((1 + np.sum(eta_cell_rot <= eta_pb_glob)) / (1 + n_smooth)),
        },
        "replicates": {
            "median_euc": float(df_rep["eta_euc"].median()),
            "median_true_pb": float(df_rep["eta_true_pb"].median()),
            "median_swap_pi2": float(df_rep["eta_swap_pi2"].median()),
            "median_iso_det": float(df_rep["eta_iso_det"].median()),
            "median_iso_trace": float(df_rep["eta_iso_trace"].median()),
            "frac_pb_lt_euc": f"{int((df_rep['eta_true_pb'] < df_rep['eta_euc']).sum())}/{len(df_rep)}",
            "wilcoxon_euc_gt_pb_p": paired_wilcoxon(df_rep["eta_euc"].values, df_rep["eta_true_pb"].values),
            "frac_pb_lt_swap": f"{int((df_rep['eta_true_pb'] < df_rep['eta_swap_pi2']).sum())}/{len(df_rep)}",
            "wilcoxon_swap_gt_pb_p": paired_wilcoxon(df_rep["eta_swap_pi2"].values, df_rep["eta_true_pb"].values),
            "frac_pb_lt_iso_det": f"{int((df_rep['eta_true_pb'] < df_rep['eta_iso_det']).sum())}/{len(df_rep)}",
            "wilcoxon_iso_det_gt_pb_p": paired_wilcoxon(df_rep["eta_iso_det"].values, df_rep["eta_true_pb"].values),
            "frac_pb_lt_iso_tr": f"{int((df_rep['eta_true_pb'] < df_rep['eta_iso_trace']).sum())}/{len(df_rep)}",
            "wilcoxon_iso_tr_gt_pb_p": paired_wilcoxon(df_rep["eta_iso_trace"].values, df_rep["eta_true_pb"].values),
        },
    }
    return res, df_rep


def run_synthetic_injection_test(name, X_pca_10, Y_emb, Ginv_all, k_proj=35, k_curl=35, n_trials=24, seed=777):
    """
    Attack #1(b): NON-CIRCULAR Synthetic Ground-Truth Injection Test on REAL empirical coordinates!
    In PCA-10 space:
      - Construct 24 equilibrium gradient drifts F_eq(x) = -grad_x V(x) (true curl = 0)
      - Construct 24 matched non-equilibrium rotational drifts F_rot(x) = -grad_x V(x) + Omega * S * (x - x0)
        where S is a skew-symmetric rotational generator in the dominant 2D PCA subspace!
    Push BOTH forward onto the REAL empirical 2D manifold Y_emb using the NON-CIRCULAR
    scVelo/Dynamo-style transition-probability velocity projection in PCA space:
      P_{ij} ~ exp(cosine(x_j - x_i, F(x_i)) / temp) * kNN_kernel(x_i, x_j)
      OR exact local step projection: x_target = x_i + eps * F(x_i), find Gaussian weights over real PCA neighbors j
      to interpolate y_target = sum_j w_ij y_j, so v_emb(y_i) = (y_target - y_i) / eps!
    Notice: Gaussian kernel displacement projection NEVER uses J_all or G_all! Zero circularity!
    Also run direct pushforward J @ F as a secondary reference to measure exact projection discrepancy.
    """
    rng = np.random.default_rng(seed)
    n, d = X_pca_10.shape
    # Standardize PCA-10 isotropically (single global scalar = std of PC1, preserving Euclidean metric!)
    s0 = np.std(X_pca_10[:, 0]) + 1e-12
    X = (X_pca_10 - X_pca_10.mean(axis=0)) / s0

    # Precompute kNN in PCA space for non-circular displacement pushforward
    nn_x = NearestNeighbors(n_neighbors=k_proj + 1).fit(X)
    dists_x, idxs_x = nn_x.kneighbors(X)
    sig_x = np.median(dists_x[:, 1:], axis=1) + 1e-12  # (n,)

    # Precompute tangent plane basis via local PCA-2? Even better: define V(x) in full PCA-10
    # using smooth radial/quadratic/cubic potentials along top PCs, and rotational field in PC1-PC2!
    # Wait: make sure F_eq and F_rot live primarily in the manifold tangent space (PC1..PC4)
    # so the 2D embedding actually sees the field cleanly!
    def project_velocity_noncircular(F_x):
        # Scale step eps small relative to local neighbor spacing
        norms = np.linalg.norm(F_x, axis=1)
        med_norm = np.median(norms) + 1e-12
        eps = 0.25 * np.median(sig_x) / med_norm
        V_emb = np.zeros((n, 2))
        for i in range(n):
            nbrs = idxs_x[i, 1:]
            dx = X[nbrs] - X[i]  # (k, d)
            dy = Y_emb[nbrs] - Y_emb[i]  # (k, 2)
            # Target point in PCA space: x_i + eps * F_x[i]
            # Use local Gaussian kernel centered at target vs centered at x_i:
            # Better yet: exact local Taylor/RBF pushforward from neighbors in PCA space:
            # First-order unbiased non-circular velocity projection using cosine-similarity kernel OR
            # kernel mean shift delta_y = E[y | x + eps F] - E[y | x]
            target_dx = eps * F_x[i]
            h = sig_x[i] * 0.9
            log_w1 = -0.5 * np.sum((dx - target_dx[None, :]) ** 2, axis=1) / (h**2)
            log_w0 = -0.5 * np.sum(dx**2, axis=1) / (h**2)
            w1 = np.exp(log_w1 - log_w1.max())
            w1 /= w1.sum()
            w0 = np.exp(log_w0 - log_w0.max())
            w0 /= w0.sum()
            V_emb[i] = ((w1 - w0)[:, None] * dy).sum(axis=0) / eps
        return V_emb

    rows = []
    # Also compute true PCA-2 curl of F_eq and F_rot for reference
    for t in range(n_trials):
        # Random symmetric quadratic + quartic equilibrium potential on PC1..PC3
        # V(x) = 0.5 * (x - c)^T A (x - c) + 0.1 * ((x1-c1)^4 + (x2-c2)^4)
        c = rng.normal(0.0, 0.3, size=3)
        M = rng.normal(0.0, 1.0, size=(3, 3))
        A = M.T @ M + 0.5 * np.eye(3)
        A /= np.linalg.norm(A, ord=2)
        F_eq = np.zeros_like(X)
        xc = X[:, :3] - c[None, :]
        grad_3 = -(xc @ A.T) - 0.25 * (xc**3)
        F_eq[:, :3] = grad_3

        # Matched rotational field: add divergence-free rotation in PC1-PC2 plane
        omega = rng.uniform(0.6, 1.4)
        F_rot = F_eq.copy()
        # Rotational stream function H = 0.5 * exp(-0.2*(x1^2+x2^2)) -> curl is strictly nonzero
        r2 = xc[:, 0] ** 2 + xc[:, 1] ** 2
        damp = np.exp(-0.15 * r2)
        F_rot[:, 0] += -omega * xc[:, 1] * damp
        F_rot[:, 1] += omega * xc[:, 0] * damp

        # Project BOTH via non-circular kernel-shift pushforward
        V_eq_emb = project_velocity_noncircular(F_eq)
        V_rot_emb = project_velocity_noncircular(F_rot)

        # Evaluate Euclidean vs True G^{-1} Pullback vs Axis-Swap Null
        eta_eq_euc, _, _ = compute_pointcloud_curl_ratio(Y_emb, V_eq_emb, k=k_curl)
        eta_eq_pb, _, _ = compute_pointcloud_curl_ratio(Y_emb, apply_matrix_field(Ginv_all, V_eq_emb), k=k_curl)

        eta_rot_euc, _, _ = compute_pointcloud_curl_ratio(Y_emb, V_rot_emb, k=k_curl)
        eta_rot_pb, _, _ = compute_pointcloud_curl_ratio(Y_emb, apply_matrix_field(Ginv_all, V_rot_emb), k=k_curl)

        Ginv_swap = rotate_matrix_field(Ginv_all, np.full(n, np.pi / 2.0))
        eta_eq_swap, _, _ = compute_pointcloud_curl_ratio(Y_emb, apply_matrix_field(Ginv_swap, V_eq_emb), k=k_curl)
        eta_rot_swap, _, _ = compute_pointcloud_curl_ratio(Y_emb, apply_matrix_field(Ginv_swap, V_rot_emb), k=k_curl)

        rows.append({
            "trial": t,
            "omega": float(omega),
            "eta_eq_euc": eta_eq_euc,
            "eta_eq_pb": eta_eq_pb,
            "eta_eq_swap": eta_eq_swap,
            "eta_rot_euc": eta_rot_euc,
            "eta_rot_pb": eta_rot_pb,
            "eta_rot_swap": eta_rot_swap,
            "eq_reduction_factor": eta_eq_euc / max(eta_eq_pb, 1e-12),
            "rot_retention_ratio": eta_rot_pb / max(eta_rot_euc, 1e-12),
            "pb_rot_to_eq_ratio": eta_rot_pb / max(eta_eq_pb, 1e-12),
            "euc_rot_to_eq_ratio": eta_rot_euc / max(eta_eq_euc, 1e-12),
        })

    df = pd.DataFrame(rows)
    y_true = np.concatenate([np.zeros(n_trials), np.ones(n_trials)])
    auc_euc = float(roc_auc_score(y_true, np.concatenate([df["eta_eq_euc"], df["eta_rot_euc"]])))
    auc_pb = float(roc_auc_score(y_true, np.concatenate([df["eta_eq_pb"], df["eta_rot_pb"]])))
    auc_swap = float(roc_auc_score(y_true, np.concatenate([df["eta_eq_swap"], df["eta_rot_swap"]])))

    summary = {
        "dataset": name,
        "n_trials": n_trials,
        "median_eq_euc": float(df["eta_eq_euc"].median()),
        "median_eq_pb": float(df["eta_eq_pb"].median()),
        "median_eq_swap": float(df["eta_eq_swap"].median()),
        "median_rot_euc": float(df["eta_rot_euc"].median()),
        "median_rot_pb": float(df["eta_rot_pb"].median()),
        "median_rot_swap": float(df["eta_rot_swap"].median()),
        "median_eq_suppression_x": float(df["eq_reduction_factor"].median()),
        "median_rot_retention": float(df["rot_retention_ratio"].median()),
        "median_euc_signal_to_phantom": float(df["euc_rot_to_eq_ratio"].median()),
        "median_pb_signal_to_phantom": float(df["pb_rot_to_eq_ratio"].median()),
        "wilcoxon_eq_euc_gt_pb_p": float(stats.wilcoxon(df["eta_eq_euc"], df["eta_eq_pb"], alternative="greater").pvalue),
        "wilcoxon_eq_swap_gt_pb_p": float(stats.wilcoxon(df["eta_eq_swap"], df["eta_eq_pb"], alternative="greater").pvalue),
        "roc_auc_euc": auc_euc,
        "roc_auc_pb": auc_pb,
        "roc_auc_swap": auc_swap,
    }
    return summary, df


def verify_ood_exptrig_and_ito_linear():
    """
    Independent from-scratch verification of:
      (1) Noise-linear Ito-curvature residual eta_det_pb proportional to D on curved non-harmonic warp
      (2) OOD unseen exponential-trigonometric warp + unseen asymmetric potential:
          61 -> 121 grid convergence (~4x = 2^2) and exact collapse under Covariant Thermodynamic Pullback
    """
    # Unseen asymmetric 2D potential V(x1, x2)
    def V_grad(x1, x2):
        # V = 0.25*(x1^2 - 1)^2 + 0.5*x2^2 + 0.35*x1*x2 + 0.12*x1^3 - 0.15*x2^3 + 0.1*x2^4
        dV1 = x1 * (x1**2 - 1.0) + 0.35 * x2 + 0.36 * x1**2
        dV2 = x2 + 0.35 * x1 - 0.45 * x2**2 + 0.4 * x2**3
        return dV1, dV2

    # Unseen smooth non-harmonic exponential-trigonometric diffeomorphism Phi(x1, x2):
    # y1 = x1 + a * sin(0.6 * x2) * exp(0.15 * x1)
    # y2 = b * x2 + c * cos(0.5 * x1)
    # Use a=0.45, b=2.4, c=0.35 -> det(J) = (1 + 0.15*a*sin(0.6*x2)*exp(0.15*x1))*b + 0.5*c*sin(0.5*x1)*0.6*a*cos(0.6*x2)*exp(0.15*x1) > 1.5 everywhere on [-1.6, 1.6]^2!
    a, b, c = 0.45, 2.4, 0.35

    def phi_and_derivs(x1, x2):
        e = np.exp(0.15 * x1)
        s2 = np.sin(0.6 * x2)
        c2 = np.cos(0.6 * x2)
        s1 = np.sin(0.5 * x1)
        c1 = np.cos(0.5 * x1)

        y1 = x1 + a * s2 * e
        y2 = b * x2 + c * c1

        # First derivatives (Jacobian J_{ij} = dy_i / dx_j)
        J11 = 1.0 + 0.15 * a * s2 * e
        J12 = 0.6 * a * c2 * e
        J21 = -0.5 * c * s1
        J22 = np.full_like(x1, b)

        # Laplacians Delta_x y_i = d^2 y_i / dx1^2 + d^2 y_i / dx2^2 (exact Ito drift = D * Delta_x Phi)
        lap1 = (0.15**2) * a * s2 * e - (0.6**2) * a * s2 * e
        lap2 = -(0.5**2) * c * c1
        return y1, y2, J11, J12, J21, J22, lap1, lap2

    def invert_phi(Y1, Y2, n_iter=25):
        # Newton inversion to machine precision
        x1 = Y1.copy()
        x2 = Y2 / b
        for _ in range(n_iter):
            y1, y2, J11, J12, J21, J22, _, _ = phi_and_derivs(x1, x2)
            r1 = y1 - Y1
            r2 = y2 - Y2
            det = J11 * J22 - J12 * J21
            dx1 = (J22 * r1 - J12 * r2) / det
            dx2 = (-J21 * r1 + J11 * r2) / det
            x1 -= dx1
            x2 -= dx2
        return x1, x2

    def eval_on_y_grid(n_grid, D, omega=0.0):
        # Define interior y-box safely inside image of [-1.4, 1.4]^2
        y1_lin = np.linspace(-1.2, 1.2, n_grid)
        y2_lin = np.linspace(-2.5, 2.5, n_grid)
        h1 = y1_lin[1] - y1_lin[0]
        h2 = y2_lin[1] - y2_lin[0]
        Y1, Y2 = np.meshgrid(y1_lin, y2_lin, indexing="ij")
        X1, X2 = invert_phi(Y1, Y2)
        y1_chk, y2_chk, J11, J12, J21, J22, lap1, lap2 = phi_and_derivs(X1, X2)
        inv_err = float(np.max(np.abs(y1_chk - Y1) + np.abs(y2_chk - Y2)))
        assert inv_err < 1e-12, f"Newton inversion error {inv_err}"

        dV1, dV2 = V_grad(X1, X2)
        Fx1 = -dV1 - omega * X2 * np.exp(-0.3 * (X1**2 + X2**2))
        Fx2 = -dV2 + omega * X1 * np.exp(-0.3 * (X1**2 + X2**2))

        # Exact Ito pushforward drift in y-space: F_tilde = J F_x + D * Delta_x Phi
        Ft1 = J11 * Fx1 + J12 * Fx2 + D * lap1
        Ft2 = J21 * Fx1 + J22 * Fx2 + D * lap2

        # Pushforward diffusion tensor G = J J^T (so D_y = D * G)
        G11 = J11**2 + J12**2
        G12 = J11 * J21 + J12 * J22
        G22 = J21**2 + J22**2
        detG = G11 * G22 - G12**2
        Gi11 = G22 / detG
        Gi12 = -G12 / detG
        Gi22 = G11 / detG

        # Numerical divergence of G in y-space via 2nd-order central differences (interior)
        def d_dy1(A):
            return (A[2:, 1:-1] - A[:-2, 1:-1]) / (2.0 * h1)

        def d_dy2(A):
            return (A[1:-1, 2:] - A[1:-1, :-2]) / (2.0 * h2)

        divG1 = d_dy1(G11) + d_dy2(G12)
        divG2 = d_dy1(G12) + d_dy2(G22)

        # Deterministic pullback G^{-1} F_tilde
        Fdet1 = Gi11 * Ft1 + Gi12 * Ft2
        Fdet2 = Gi12 * Ft1 + Gi22 * Ft2

        # Full Covariant Thermodynamic Pullback: omega_cov = G^{-1} (F_tilde - D * div G)
        s = slice(1, -1)
        Fcov1 = Gi11[s, s] * (Ft1[s, s] - D * divG1) + Gi12[s, s] * (Ft2[s, s] - D * divG2)
        Fcov2 = Gi12[s, s] * (Ft1[s, s] - D * divG1) + Gi22[s, s] * (Ft2[s, s] - D * divG2)

        def curl_eta(U1, U2):
            u1_y1 = (U1[2:, 1:-1] - U1[:-2, 1:-1]) / (2.0 * h1)
            u1_y2 = (U1[1:-1, 2:] - U1[1:-1, :-2]) / (2.0 * h2)
            u2_y1 = (U2[2:, 1:-1] - U2[:-2, 1:-1]) / (2.0 * h1)
            u2_y2 = (U2[1:-1, 2:] - U2[1:-1, :-2]) / (2.0 * h2)
            curl = u2_y1 - u1_y2
            frob = u1_y1**2 + u1_y2**2 + u2_y1**2 + u2_y2**2
            return float(np.sqrt(np.mean(curl**2)) / np.sqrt(np.mean(frob)))

        # Evaluate on common inner core [2:-2, 2:-2]
        eta_euc = curl_eta(Ft1[s, s], Ft2[s, s])
        eta_det = curl_eta(Fdet1[s, s], Fdet2[s, s])
        eta_cov = curl_eta(Fcov1, Fcov2)
        return {"n_grid": n_grid, "D": D, "omega": omega, "eta_euc": eta_euc, "eta_det_pb": eta_det, "eta_cov_pb": eta_cov}

    # 1. Noise-linear Ito residual sweep
    D_vals = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    ito_rows = [eval_on_y_grid(81, D, omega=0.0) for D in D_vals]
    df_ito = pd.DataFrame(ito_rows)
    slope, intercept, r_val, _, _ = stats.linregress(df_ito["D"], df_ito["eta_det_pb"])

    # 2. Grid convergence 61 -> 121 at D=0.20, omega=0.0 AND omega=0.8 (genuine curl)
    g61_eq = eval_on_y_grid(61, 0.20, omega=0.0)
    g121_eq = eval_on_y_grid(121, 0.20, omega=0.0)
    g61_rot = eval_on_y_grid(61, 0.20, omega=0.8)
    g121_rot = eval_on_y_grid(121, 0.20, omega=0.8)

    return {
        "ito_linear_sweep": ito_rows,
        "ito_slope": float(slope),
        "ito_intercept": float(intercept),
        "ito_r2": float(r_val**2),
        "grid_conv_eq_61": g61_eq,
        "grid_conv_eq_121": g121_eq,
        "grid_conv_ratio_61_to_121": float(g61_eq["eta_cov_pb"] / max(g121_eq["eta_cov_pb"], 1e-15)),
        "grid_conv_rot_61": g61_rot,
        "grid_conv_rot_121": g121_rot,
    }


def main():
    print("=== ATTACK #1: INDEPENDENT METRIC-PULLBACK SPECIFICITY & SYNTHETIC INJECTION AUDIT ===")

    # 1. Pijuan-Sala 2019 (PCA-10 -> Native X_umap)
    print("\n[1] Loading Pijuan-Sala 2019 raw_data/pijuansala19_adata.h5ad ...")
    ps = load_pijuansala()
    X_ps10 = ps["X_pca"][:, :10]
    Y_ps = ps["X_umap"]
    _, G_ps, Ginv_ps, kap_ps = estimate_local_pushforward_metric(X_ps10, Y_ps, k=35, ridge=1e-3)
    F_ps = build_empirical_time_flow(Y_ps, ps["stage_num"], k=35)
    print(f"  Pijuan-Sala kappa median={np.median(kap_ps):.2f}, p90={np.percentile(kap_ps, 90):.2f}")

    ps_null, ps_rep_df = run_null_specificity_battery(
        "PijuanSala_PCA10_UMAP", Y_ps, F_ps, Ginv_ps, ps["samples"], min_group_size=12, k_curl=35, n_perm=500, seed=101
    )
    ps_rep_df.to_csv(OUT / "attack1_pijuansala_replicates.csv", index=False)
    print("  Pijuan-Sala Empirical Null Battery:")
    print(json.dumps(ps_null, indent=2))

    ps_inj, ps_inj_df = run_synthetic_injection_test(
        "PijuanSala_PCA10_UMAP", X_ps10, Y_ps, Ginv_ps, k_proj=35, k_curl=35, n_trials=24, seed=202
    )
    ps_inj_df.to_csv(OUT / "attack1_pijuansala_synthetic_injection.csv", index=False)
    print("  Pijuan-Sala Non-Circular Synthetic Injection Test:")
    print(json.dumps(ps_inj, indent=2))

    # Also test Pijuan-Sala PCA-2 -> Native UMAP (Explorer claimed null sub-result!)
    _, _, Ginv_ps2, kap_ps2 = estimate_local_pushforward_metric(ps["X_pca"][:, :2], Y_ps, k=35, ridge=1e-3)
    ps2_null, _ = run_null_specificity_battery(
        "PijuanSala_PCA2_UMAP", Y_ps, F_ps, Ginv_ps2, ps["samples"], min_group_size=12, k_curl=35, n_perm=200, seed=102
    )
    print(f"  Pijuan-Sala PCA-2 check: global euc={ps2_null['global']['eta_euc']:.4f} -> pb={ps2_null['global']['eta_true_pb']:.4f}, rep wilcoxon p={ps2_null['replicates']['wilcoxon_euc_gt_pb_p']:.4f}")

    # 2. Packer 2019 C. elegans (PCA-10 -> Spectral Embedding)
    print("\n[2] Loading Packer 2019 raw_data/packer19_small.h5ad ...")
    pk = load_packer()
    X_pk10 = pk["X_pca"][:, :10]
    # Subsample deterministically to 3000 cells balanced across batches OR run full 6188?
    # SpectralEmbedding on 6188 cells is fast (~3-5s with n_neighbors=30). Let's run ALL 6188 cells!
    se = SpectralEmbedding(n_components=2, n_neighbors=30, random_state=42)
    Y_pk_spec = se.fit_transform(X_pk10)
    # Standardize Y_pk_spec globally by scalar std so coordinates are O(1)
    Y_pk_spec = (Y_pk_spec - Y_pk_spec.mean(axis=0)) / (np.std(Y_pk_spec) + 1e-12)
    _, G_pk, Ginv_pk, kap_pk = estimate_local_pushforward_metric(X_pk10, Y_pk_spec, k=35, ridge=1e-3)
    F_pk = build_empirical_time_flow(Y_pk_spec, pk["etime"], k=35)
    print(f"  Packer Spectral kappa median={np.median(kap_pk):.2f}, p90={np.percentile(kap_pk, 90):.2f}")

    # Also check PCA-2 curl baseline on Packer
    Y_pk_pca2 = pk["X_pca"][:, :2]
    F_pk_pca2 = build_empirical_time_flow(Y_pk_pca2, pk["etime"], k=35)
    eta_pk_pca2, _, _ = compute_pointcloud_curl_ratio(Y_pk_pca2, F_pk_pca2, k=35)
    print(f"  Packer PCA-2 baseline curl={eta_pk_pca2:.4f}")

    pk_null, pk_rep_df = run_null_specificity_battery(
        "Packer_PCA10_Spectral", Y_pk_spec, F_pk, Ginv_pk, pk["batches"], min_group_size=50, k_curl=35, n_perm=200, seed=303
    )
    pk_rep_df.to_csv(OUT / "attack1_packer_replicates.csv", index=False)
    print("  Packer Spectral Empirical Null Battery:")
    print(json.dumps(pk_null, indent=2))

    # Synthetic injection on Packer Spectral (use 2000-cell stratified subset for fast kNN projection or full 6188; 6188 takes ~10s, let's check!)
    rng_sub = np.random.default_rng(42)
    sub_idx = rng_sub.choice(len(X_pk10), size=2000, replace=False)
    _, _, Ginv_pk_sub, _ = estimate_local_pushforward_metric(X_pk10[sub_idx], Y_pk_spec[sub_idx], k=35, ridge=1e-3)
    pk_inj, pk_inj_df = run_synthetic_injection_test(
        "Packer_PCA10_Spectral_n2000", X_pk10[sub_idx], Y_pk_spec[sub_idx], Ginv_pk_sub, k_proj=35, k_curl=35, n_trials=24, seed=404
    )
    pk_inj_df.to_csv(OUT / "attack1_packer_synthetic_injection.csv", index=False)
    print("  Packer Spectral Non-Circular Synthetic Injection Test:")
    print(json.dumps(pk_inj, indent=2))

    # 3. Independent OOD Exp-Trig Warp + Noise-Linear Ito Residual
    print("\n[3] Verifying OOD Exp-Trig Warp Grid Convergence (61->121) & Noise-Linear Ito Residual ...")
    ood_res = verify_ood_exptrig_and_ito_linear()
    print(json.dumps(ood_res, indent=2))

    summary = {
        "pijuansala_null": ps_null,
        "pijuansala_pca2_null": ps2_null,
        "pijuansala_injection": ps_inj,
        "packer_pca2_curl": eta_pk_pca2,
        "packer_null": pk_null,
        "packer_injection": pk_inj,
        "ood_exptrig_ito": ood_res,
    }
    with (OUT / "attack1_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved audit/attack1_summary.json")


if __name__ == "__main__":
    main()
