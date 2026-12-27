#!/usr/bin/env python3
"""
Empirical Cohort 2 (Packer et al. 2019, Science — C. elegans Invariant-Lineage Embryogenesis):
  - packer19_small.h5ad: 6,188 cells x 20,222 genes (raw UMI counts), N=7 independent biological
    collection batches, continuous embryo.time, 28 terminal sensory neuron types, 66 invariant lineages.
  - packer19_annotation.csv.gz: 89,701-cell full-embryo metadata (514 invariant lineages, 36 cell types)
    for full-embryo lineage bifurcation vs convergence context.

Tests (strictly at the biological replicate unit: N=7 independent batches & independent lineages!):
  1. Pillar 1 (Metric-Induced Phantom Curl & Covariant Pullback along real embryo.time flow):
       Compare isometric PCA vs nonlinear embeddings (Isomap, SpectralEmbedding) across N=7 batches;
       evaluate Euclidean curl ratio eta_euc vs Covariant Metric-Pullback eta_cov + 1000-perm null
       + n.umi / Size_Factor confounder audit.
  2. Pillar 2 (Local EWS vs Lineage Fate Divergence along real C. elegans embryogenesis):
       Compute Mojtahedi I_C, leading covariance eigenvalue lam_max(Sigma), longitudinal skewness,
       transverse bimodality BC_perp, and lineage/cell-type fate entropy along embryo.time windows
       within each of the N=7 batches AND across independent lineage bifurcation vs convergence groups!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import skew, kurtosis, spearmanr, wilcoxon, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap, SpectralEmbedding
from sklearn.neighbors import NearestNeighbors

RAW_H5 = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/raw_data/packer19_small.h5ad")
RAW_ANN = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/raw_data/packer19_annotation.csv.gz")
OUT = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/data")
OUT.mkdir(parents=True, exist_ok=True)


def load_packer_small() -> Tuple[sparse.csr_matrix, pd.DataFrame, np.ndarray]:
    with h5py.File(RAW_H5, "r") as f:
        data = f["X/data"][:]
        indices = f["X/indices"][:]
        indptr = f["X/indptr"][:]
        shape = tuple(f["X"].attrs["shape"])
        X = sparse.csr_matrix((data, indices, indptr), shape=shape)

        def dec(arr):
            return [x.decode() if isinstance(x, bytes) else str(x) for x in arr]

        batches_cat = dec(f["obs/__categories/batch"][:])
        batch_codes = f["obs/batch"][:]
        timebin_cat = dec(f["obs/__categories/embryo.time.bin"][:])
        timebin_codes = f["obs/embryo.time.bin"][:]

        df = pd.DataFrame({
            "cell": dec(f["obs/cell"][:]),
            "batch": [batches_cat[c] if 0 <= c < len(batches_cat) else "NA" for c in batch_codes],
            "embryo_time": f["obs/embryo.time"][:].astype(float),
            "embryo_time_bin": [timebin_cat[c] if 0 <= c < len(timebin_cat) else "NA" for c in timebin_codes],
            "cell_type": dec(f["obs/cell.type"][:]),
            "lineage": dec(f["obs/lineage"][:]),
            "n_umi": f["obs/n.umi"][:].astype(float),
            "size_factor": f["obs/Size_Factor"][:].astype(float),
            "n_genes": f["obs/num_genes_expressed"][:].astype(float),
        })
        genes = np.array(dec(f["var/gene_short_name"][:]))
    return X, df, genes


def normalize_hvg_pca(X: sparse.csr_matrix, n_hvg: int = 1000, n_pcs: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """Standard CPM/10k + log1p normalization, top-variance HVGs, isometric PCA."""
    lib = np.asarray(X.sum(axis=1)).ravel()
    scale = 1e4 / np.maximum(lib, 1.0)
    X_norm = X.multiply(scale[:, None]).tocsr()
    X_norm.data = np.log1p(X_norm.data)

    # Compute gene means and variances cleanly on sparse matrix
    mean_g = np.asarray(X_norm.mean(axis=0)).ravel()
    X_sq = X_norm.copy()
    X_sq.data = X_sq.data ** 2
    var_g = np.asarray(X_sq.mean(axis=0)).ravel() - mean_g**2
    # Require expression in >= 25 cells to avoid rare noise genes
    nnz_g = np.diff(X_norm.tocsc().indptr)
    valid_g = nnz_g >= 25
    score = np.where(valid_g, var_g / (mean_g + 0.05), -1.0)
    hvg_idx = np.argsort(score)[-n_hvg:]
    X_hvg = X_norm[:, hvg_idx].toarray()
    X_pca = PCA(n_components=n_pcs, random_state=42).fit_transform(X_hvg)
    return X_hvg, X_pca


def mojtahedi_ic(X_mat: np.ndarray, max_cells: int = 180, rng: np.random.Generator | None = None) -> float:
    n_c, n_g = X_mat.shape
    if n_c < 15 or n_g < 10:
        return float("nan")
    if n_c > max_cells:
        idx = rng.choice(n_c, size=max_cells, replace=False) if rng is not None else np.linspace(0, n_c - 1, max_cells, dtype=int)
        X = X_mat[idx]
    else:
        X = X_mat
    # Top 80 most variable genes inside this window (standard Mojtahedi protocol)
    vg = np.var(X, axis=0)
    keep = np.where(vg > 1e-8)[0]
    if len(keep) < 15:
        return float("nan")
    top = keep[np.argsort(vg[keep])[-min(80, len(keep)):]]
    Xg = X[:, top]
    Rg = np.corrcoef(Xg, rowvar=False)
    mg = ~np.eye(Rg.shape[0], dtype=bool)
    mean_rg = float(np.nanmean(np.abs(Rg[mg])))

    Xc = Xg - np.mean(Xg, axis=0, keepdims=True)
    sc = np.std(Xc, axis=1)
    kc = sc > 1e-8
    if np.sum(kc) < 12:
        return float("nan")
    Rc = np.corrcoef(Xc[kc], rowvar=True)
    mc = ~np.eye(Rc.shape[0], dtype=bool)
    mean_rc = float(np.nanmean(np.abs(Rc[mc])))
    return mean_rg / max(mean_rc, 1e-6)


def sarle_bc(v: np.ndarray) -> float:
    if len(v) < 15 or np.std(v) < 1e-9:
        return float("nan")
    g1 = float(skew(v))
    g2 = float(kurtosis(v, fisher=True))
    return float((g1**2 + 1.0) / max(g2 + 3.0, 1e-6))


def pillar1_embedding_curl_audit(X_pca: np.ndarray, df: pd.DataFrame) -> Dict[str, object]:
    """
    Compare isometric PCA-2 vs Isomap vs SpectralEmbedding on Packer 2019 (subsampled to 2,200
    balanced cells across all 7 batches for fast exact manifold embedding, then audited per batch!).
    """
    rng = np.random.default_rng(5100)
    # Stratified subsample across the 7 batches (up to 350 cells/batch -> ~2,200 cells preserving all 7 batches!)
    keep_idx = []
    for b, grp in df.groupby("batch"):
        n_take = min(len(grp), 350)
        keep_idx.extend(rng.choice(grp.index.values, size=n_take, replace=False).tolist())
    keep_idx = np.sort(np.array(keep_idx))

    X_iso = X_pca[keep_idx, :10]
    X_pca2 = X_pca[keep_idx, :2]
    t_emb = df["embryo_time"].values[keep_idx]
    batches = df["batch"].values[keep_idx]
    n_umi = df["n_umi"].values[keep_idx]

    print(f"[Packer P1] Computing manifold embeddings on {len(keep_idx)} batch-stratified cells (7 batches)...")
    Y_iso = Isomap(n_neighbors=25, n_components=2).fit_transform(X_iso)
    Y_spec = SpectralEmbedding(n_neighbors=25, n_components=2, random_state=42).fit_transform(X_iso)

    # Also compute developmental time gradient in isometric PCA-10 (clean developmental drift)
    n, d = X_iso.shape
    k_nb = 35
    nn_x = NearestNeighbors(n_neighbors=k_nb).fit(X_iso)
    dist_x, idx_x = nn_x.kneighbors(X_iso)

    v_iso_grad = np.zeros((n, d))
    for i in range(n):
        nb = idx_x[i, 1:]
        dX = X_iso[nb] - X_iso[i]
        dt = t_emb[nb] - t_emb[i]
        w = np.exp(-0.5 * (dist_x[i, 1:] / (np.median(dist_x[i, 1:]) + 1e-9)) ** 2)
        WdX = dX * w[:, None]
        A = WdX.T @ dX + 1e-2 * (np.trace(WdX.T @ dX) / d) * np.eye(d)
        v_iso_grad[i] = np.linalg.solve(A, WdX.T @ dt)

    # Smooth gently in X_iso
    v_iso_sm = np.zeros_like(v_iso_grad)
    for i in range(n):
        nb = idx_x[i]
        w = np.exp(-0.5 * (dist_x[i] / (np.median(dist_x[i, 1:]) + 1e-9)) ** 2)
        v_iso_sm[i] = (w / np.sum(w)) @ v_iso_grad[nb]

    emb_results = {}
    batch_rows = []
    for emb_name, Y in [("PCA_isometric", X_pca2), ("Isomap", Y_iso), ("Spectral_Laplacian", Y_spec)]:
        G_all = np.zeros((n, 2, 2))
        V_emb = np.zeros((n, 2))
        W_cov = np.zeros((n, 2))
        kappa = np.zeros(n)

        for i in range(n):
            nb = idx_x[i, 1:]
            dX = X_iso[nb] - X_iso[i]
            dY = Y[nb] - Y[i]
            w = np.exp(-0.5 * (dist_x[i, 1:] / (np.median(dist_x[i, 1:]) + 1e-9)) ** 2)
            WdX = dX * w[:, None]
            A = WdX.T @ dX + 1e-2 * (np.trace(WdX.T @ dX) / d) * np.eye(d)
            J = np.linalg.solve(A, WdX.T @ dY).T  # (2, d)
            G = J @ J.T
            G_all[i] = G
            V_emb[i] = J @ v_iso_sm[i]
            ev = np.linalg.eigvalsh(G)
            kappa[i] = max(ev[-1], 1e-12) / max(ev[0], 1e-12)
            G_reg = G + 1e-4 * np.trace(G) * np.eye(2)
            W_cov[i] = np.linalg.solve(G_reg, V_emb[i])

        # Local curl operator in Y
        nn_y = NearestNeighbors(n_neighbors=k_nb).fit(Y)
        dist_y, idx_y = nn_y.kneighbors(Y)
        D_ops = np.zeros((n, 2, k_nb - 1))
        for i in range(n):
            nb = idx_y[i, 1:]
            dC = Y[nb] - Y[i]
            w = np.exp(-0.5 * (dist_y[i, 1:] / (np.median(dist_y[i, 1:]) + 1e-9)) ** 2)
            WdC = dC * w[:, None]
            A = WdC.T @ dC + 1e-5 * np.trace(WdC.T @ dC) * np.eye(2)
            D_ops[i] = np.linalg.solve(A, WdC.T)

        nb_idx = idx_y[:, 1:]

        def eval_field_curls(fld):
            dF = fld[nb_idx] - fld[:, None, :]
            gT = np.einsum("nmk,nkl->nml", D_ops, dF)
            c = gT[:, 0, 1] - gT[:, 1, 0]
            gn = np.sqrt(np.sum(gT**2, axis=(1, 2)))
            return c, gn

        c_euc, g_euc = eval_field_curls(V_emb)
        c_cov, g_cov = eval_field_curls(W_cov)

        r_y = np.linalg.norm(Y - np.median(Y, axis=0), axis=1)
        interior = r_y <= np.percentile(r_y, 90)

        def eta_m(c, g, m):
            return float(np.sqrt(np.mean(c[m] ** 2)) / (np.sqrt(np.mean(g[m] ** 2)) + 1e-12))

        eta_euc_all = eta_m(c_euc, g_euc, interior)
        eta_cov_all = eta_m(c_cov, g_cov, interior)

        # Per-batch metrics (N = 7 independent biological batches!)
        for b in sorted(np.unique(batches)):
            bm = interior & (batches == b)
            if np.sum(bm) < 25:
                continue
            batch_rows.append({
                "embedding": emb_name,
                "batch": b,
                "n_cells": int(np.sum(bm)),
                "median_kappa": float(np.median(kappa[bm])),
                "median_umi": float(np.median(n_umi[bm])),
                "eta_euc": eta_m(c_euc, g_euc, bm),
                "eta_cov": eta_m(c_cov, g_cov, bm),
            })

        # 1000-permutation null shuffling metric tensor G_inv across cells (for nonlinear embeddings)
        perm_p = float("nan")
        perm_med = float("nan")
        if emb_name != "PCA_isometric":
            G_inv_all = np.array([np.linalg.inv(G_all[i] + 1e-4 * np.trace(G_all[i]) * np.eye(2)) for i in range(n)])
            perm_etas = np.zeros(1000)
            for pi in range(1000):
                pm = rng.permutation(n)
                wp = np.einsum("nij,nj->ni", G_inv_all[pm], V_emb)
                cp, gp = eval_field_curls(wp)
                perm_etas[pi] = eta_m(cp, gp, interior)
            perm_med = float(np.median(perm_etas))
            perm_p = float((1 + np.sum(perm_etas <= eta_cov_all)) / 1001.0)

        emb_results[emb_name] = {
            "median_kappa": float(np.median(kappa[interior])),
            "p90_kappa": float(np.percentile(kappa[interior], 90)),
            "eta_euc": eta_euc_all,
            "eta_cov": eta_cov_all,
            "suppression_ratio": eta_euc_all / (eta_cov_all + 1e-12),
            "perm_null_median_eta_cov": perm_med,
            "perm_null_p": perm_p,
        }

    df_b = pd.DataFrame(batch_rows)
    df_b.to_csv(OUT / "empirical_packer19_batch_curl.csv", index=False)

    # Batch-level paired Wilcoxon (N=7 independent batches!)
    for emb_name in ["Isomap", "Spectral_Laplacian"]:
        sub_e = df_b[df_b["embedding"] == emb_name].sort_values("batch")
        sub_p = df_b[df_b["embedding"] == "PCA_isometric"].sort_values("batch")
        common = set(sub_e["batch"]) & set(sub_p["batch"])
        sub_e = sub_e[sub_e["batch"].isin(common)].sort_values("batch")
        sub_p = sub_p[sub_p["batch"].isin(common)].sort_values("batch")
        if len(sub_e) >= 5:
            p_vs_pca = float(wilcoxon(sub_e["eta_euc"], sub_p["eta_euc"], alternative="greater").pvalue)
            p_euc_cov = float(wilcoxon(sub_e["eta_euc"], sub_e["eta_cov"], alternative="greater").pvalue)
            rho_umi, p_umi = spearmanr(sub_e["median_umi"], sub_e["eta_euc"])
            emb_results[emb_name].update({
                "n_batches": len(sub_e),
                "batch_wilcoxon_vs_pca_p": p_vs_pca,
                "batch_wilcoxon_euc_vs_cov_p": p_euc_cov,
                "batch_spearman_umi_vs_curl": float(rho_umi),
                "batch_spearman_umi_p": float(p_umi),
            })

    return emb_results


def pillar2_lineage_ews_and_convergence(X_hvg: np.ndarray, X_pca: np.ndarray, df: pd.DataFrame) -> Dict[str, object]:
    """
    Pillar 2 on C. elegans invariant lineages:
      (A) Within each of the N=7 independent batches, track EWS (Mojtahedi I_C, leading PCA eigenvalue
          lam_max(Sigma), longitudinal skewness, transverse bimodality BC_perp) vs cell-type/lineage
          Shannon entropy along developmental time bins!
      (B) Convergent vs Non-Convergent Terminal Cell-Type Audit:
          In C. elegans, several terminal sensory neuron types arise from bilateral/convergent distinct
          lineage branches (lineage string containing '/' like 'ABalppppaad/ABpraaapaad' OR multiple
          distinct lineage strings mapping to the same cell_type). Compare late-vs-early EWS trajectories
          across independent terminal cell types (replicate unit = distinct terminal neuron types!).
    """
    rng = np.random.default_rng(5200)
    # Part A: Developmental time-window trajectory within each batch (N=7 batches)
    # Define 6 continuous embryo.time bins covering neurogenesis [150, 270, 330, 390, 450, 520, 750]
    t_edges = [150.0, 270.0, 330.0, 390.0, 450.0, 520.0, 750.0]
    t_labels = ["150-270", "270-330", "330-390", "390-450", "450-520", "520-750"]
    t_mids = [210.0, 300.0, 360.0, 420.0, 485.0, 600.0]

    # Define global progression axis via linear regression of embryo_time on top 10 PCs
    valid_t = np.isfinite(df["embryo_time"].values)
    X10 = X_pca[:, :10]
    w_time, _, _, _ = np.linalg.lstsq(np.column_stack([X10[valid_t], np.ones(np.sum(valid_t))]), df["embryo_time"].values[valid_t], rcond=None)
    u_long = w_time[:10] / (np.linalg.norm(w_time[:10]) + 1e-12)
    # Transverse subspace: orthogonal complement of u_long in PC1-PC10
    proj_long = X10 @ u_long
    X_orth = X10 - np.outer(proj_long, u_long)

    time_rows = []
    for b in sorted(df["batch"].unique()):
        for bi in range(len(t_labels)):
            m = (df["batch"] == b) & (df["embryo_time"] >= t_edges[bi]) & (df["embryo_time"] < t_edges[bi + 1])
            idx = np.where(m.values)[0]
            if len(idx) < 30:
                continue
            # Local covariance in PC1-PC10 & transverse leading axis
            cov10 = np.cov(X10[idx], rowvar=False)
            lam_max = float(np.linalg.eigvalsh(cov10)[-1])
            # Leading transverse PC inside this window
            cov_orth = np.cov(X_orth[idx], rowvar=False)
            ev_o, vec_o = np.linalg.eigh(cov_orth)
            v_trans = X_orth[idx] @ vec_o[:, -1]
            bc_trans = sarle_bc(v_trans)
            sk_long = float(abs(skew(proj_long[idx])))
            ic_val = mojtahedi_ic(X_hvg[idx], max_cells=160, rng=rng)

            # Fate Shannon entropy (over annotated terminal cell_types != 'NA')
            cts = df["cell_type"].values[idx]
            known = cts[cts != "NA"]
            if len(known) >= 10:
                _, cnts = np.unique(known, return_counts=True)
                p = cnts / np.sum(cnts)
                H_fate = float(-np.sum(p * np.log2(p)))
                frac_committed = float(len(known) / len(idx))
            else:
                H_fate = 0.0
                frac_committed = float(len(known) / len(idx))

            time_rows.append({
                "batch": b,
                "time_bin": t_labels[bi],
                "time_mid": t_mids[bi],
                "n_cells": len(idx),
                "median_umi": float(np.median(df["n_umi"].values[idx])),
                "lam_max_cov": lam_max,
                "ic_mojtahedi": ic_val,
                "abs_skew_long": sk_long,
                "bc_trans": bc_trans,
                "H_fate": H_fate,
                "frac_committed": frac_committed,
            })

    df_time = pd.DataFrame(time_rows)
    df_time.to_csv(OUT / "empirical_packer19_time_ews.csv", index=False)

    # Part B: Independent Terminal Neuron Types (Early committed vs Late terminal maturation)
    # Test whether independent cell types show rising transverse separation vs flat/declining within-type I_C
    # AND inspect convergent multi-lineage cell types in the full 89,701-cell annotation!
    ct_rows = []
    for ct, grp in df[df["cell_type"] != "NA"].groupby("cell_type"):
        if len(grp) < 60:
            continue
        t_med = float(grp["embryo_time"].median())
        early = grp[grp["embryo_time"] <= t_med].index.values
        late = grp[grp["embryo_time"] > t_med].index.values
        if len(early) < 25 or len(late) < 25:
            continue
        # Check if multiple distinct non-NA lineage strings or convergent '/' pair feed this cell type
        lins = [x for x in grp["lineage"].unique() if x != "NA"]
        is_convergent = any("/" in x for x in lins) or (len(lins) >= 2)
        lam_e = float(np.linalg.eigvalsh(np.cov(X10[early], rowvar=False))[-1])
        lam_l = float(np.linalg.eigvalsh(np.cov(X10[late], rowvar=False))[-1])
        ic_e = mojtahedi_ic(X_hvg[early], max_cells=150, rng=rng)
        ic_l = mojtahedi_ic(X_hvg[late], max_cells=150, rng=rng)
        ct_rows.append({
            "cell_type": ct,
            "n_cells": len(grp),
            "n_lineages": len(lins),
            "is_convergent": is_convergent,
            "t_median": t_med,
            "lam_early": lam_e,
            "lam_late": lam_l,
            "lam_ratio_late_early": lam_l / max(lam_e, 1e-9),
            "ic_early": ic_e,
            "ic_late": ic_l,
            "ic_ratio_late_early": ic_l / max(ic_e, 1e-9),
        })
    df_ct = pd.DataFrame(ct_rows)
    df_ct.to_csv(OUT / "empirical_packer19_celltype_convergence.csv", index=False)

    # Full 89,701-cell annotation lineage convergence statistics (exact context!)
    ann = pd.read_csv(RAW_ANN, low_memory=False)
    valid_ann = ann.dropna(subset=["cell.type", "lineage"])
    ct_lin_counts = valid_ann.groupby("cell.type")["lineage"].nunique()
    n_conv_types_full = int((ct_lin_counts >= 2).sum())

    # Summarize time-bin medians across batches & Spearman correlations across time
    time_med = df_time.groupby("time_mid")[["lam_max_cov", "ic_mojtahedi", "abs_skew_long", "bc_trans", "H_fate", "frac_committed", "median_umi"]].median()
    rho_t_ic, p_t_ic = spearmanr(df_time["time_mid"], df_time["ic_mojtahedi"])
    rho_t_lam, p_t_lam = spearmanr(df_time["time_mid"], df_time["lam_max_cov"])
    rho_t_fate, p_t_fate = spearmanr(df_time["time_mid"], df_time["H_fate"])
    rho_umi_ic, p_umi_ic = spearmanr(df_time["median_umi"], df_time["ic_mojtahedi"])

    return {
        "n_time_batch_windows": len(df_time),
        "n_batches_observed": int(df_time["batch"].nunique()),
        "n_terminal_cell_types_tested": len(df_ct),
        "full_89k_celltypes_with_multilin_convergence": n_conv_types_full,
        "full_89k_total_celltypes": int(len(ct_lin_counts)),
        "spearman_time_vs_ic": float(rho_t_ic),
        "spearman_time_vs_ic_p": float(p_t_ic),
        "spearman_time_vs_lam_max": float(rho_t_lam),
        "spearman_time_vs_lam_max_p": float(p_t_lam),
        "spearman_time_vs_H_fate": float(rho_t_fate),
        "spearman_time_vs_H_fate_p": float(p_t_fate),
        "confounder_spearman_umi_vs_ic": float(rho_umi_ic),
        "confounder_spearman_umi_vs_ic_p": float(p_umi_ic),
        "time_medians": time_med.reset_index().to_dict(orient="records"),
        "celltype_late_vs_early_ic_wilcoxon_p": float(wilcoxon(df_ct["ic_early"], df_ct["ic_late"]).pvalue) if len(df_ct) >= 6 else float("nan"),
        "celltype_median_ic_ratio_late_early": float(df_ct["ic_ratio_late_early"].median()) if len(df_ct) else float("nan"),
        "celltype_median_lam_ratio_late_early": float(df_ct["lam_ratio_late_early"].median()) if len(df_ct) else float("nan"),
    }


def main() -> None:
    print("=== Empirical Cohort 2: Packer et al. 2019 C. elegans Embryogenesis ===")
    X, df, genes = load_packer_small()
    print(f"Loaded packer19_small: {X.shape[0]} cells x {X.shape[1]} genes, {df['batch'].nunique()} batches.")
    X_hvg, X_pca = normalize_hvg_pca(X, n_hvg=1000, n_pcs=20)

    p1 = pillar1_embedding_curl_audit(X_pca, df)
    p2 = pillar2_lineage_ews_and_convergence(X_hvg, X_pca, df)

    summary = {"pillar1_embedding_curl": p1, "pillar2_lineage_ews": p2}
    (OUT / "empirical_packer19_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n--- Packer 2019 Pillar 1 (Embedding Phantom Curl across N=7 Batches) ---")
    for k, v in p1.items():
        print(f"  {k}: {v}")
    print("\n--- Packer 2019 Pillar 2 (Lineage EWS vs Fate Divergence) ---")
    for k, v in p2.items():
        if k != "time_medians":
            print(f"  {k}: {v}")
    print("  Time-bin medians:")
    print(pd.DataFrame(p2["time_medians"]).to_string(index=False))


if __name__ == "__main__":
    main()
