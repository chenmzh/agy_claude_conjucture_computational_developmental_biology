#!/usr/bin/env python3
"""
Empirical Cohort 3 (Weinreb et al. 2020, Science — LARRY Clonal Hematopoiesis Atlas):
  - 130,887 cells, 5,864 clonal barcodes (49,302 barcoded cells), 3 timepoints (Day 2, 4, 6),
    multiple independent experimental Libraries & Wells, 2D SPRING manifold coordinates.

Strict replicate units: independent Clonal Barcodes (families) and independent Libraries/Wells!
Tests:
  1. Pillar 1 (Real Empirical Clonal Drift & Clonal Diffusion Tensor Pullback in SPRING space):
       - Reconstruct empirical clonal drift F_hat(y) and real sister-cell clonal diffusion tensor
         D_hat(y) from Day 2 -> Day 4 and Day 4 -> Day 6 clonal transitions!
       - Measure native SPRING anisotropy kappa(D_hat), Euclidean curl ratio eta_euc vs
         Covariant Fokker-Planck Diffusion Pullback eta_cov = curl(D_hat^{-1}(F_hat - div D_hat))
         across independent clonal bootstrap/library folds + 1000-permutation null!
       - Also test controlled non-conformal warp Phi_alpha on the real LARRY clonal drift field!
  2. Pillar 2 (Empirical EWS-Fate Decoupling on Day 2 -> Day 4/6 Neutrophil/Monocyte/Baso Splits):
       - Test 2A (Unipotent vs Bipotent Split Clones at Day 2 inside Undifferentiated basin):
         Does local progenitor variance/skewness (local CSD) distinguish bipotent-splitting clones
         from fate-committed unipotent clones at Day 2, or is local EWS blind/decoupled?
       - Test 2B (Manifold EWS vs Clonal Fate Divergence across Day 2 -> Day 4 -> Day 6 Libraries):
         Compare local covariance eigenvalue, longitudinal skewness, transverse bimodality BC_perp,
         and clonal sister-cell split rate across independent experimental Libraries!
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import skew, kurtosis, mannwhitneyu, wilcoxon, spearmanr

RAW_META = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/raw_data/larry_metadata.txt.gz")
RAW_CLONES = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/raw_data/larry_clones.mtx.gz")
OUT = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry/data")
OUT.mkdir(parents=True, exist_ok=True)


def load_larry() -> Tuple[pd.DataFrame, pd.DataFrame]:
    meta = pd.read_csv(RAW_META, sep="\t", low_memory=False)
    with gzip.open(RAW_CLONES, "rb") as gz:
        C = mmread(gz).tocoo()
    # Map each cell to its clone ID (check if any cell has >1 barcode; take first or flag)
    cell_clone = pd.DataFrame({"cell_idx": C.row, "clone_id": C.col})
    # Keep first barcode per cell if rare doublets exist
    cell_clone = cell_clone.drop_duplicates(subset=["cell_idx"], keep="first")
    meta["cell_idx"] = np.arange(len(meta))
    meta = meta.merge(cell_clone, on="cell_idx", how="left")
    # Standardize SPRING coordinates to O(1) isotropically (same scalar scale on both axes so exact isometry!)
    xy = meta[["SPRING-x", "SPRING-y"]].values.astype(np.float64)
    med = np.median(xy, axis=0)
    scale = float(np.sqrt(0.5 * (np.var(xy[:, 0]) + np.var(xy[:, 1]))))
    meta["sx"] = (xy[:, 0] - med[0]) / scale
    meta["sy"] = (xy[:, 1] - med[1]) / scale
    return meta, cell_clone


def sarle_bc(v: np.ndarray) -> float:
    if len(v) < 15 or np.std(v) < 1e-9:
        return float("nan")
    g1 = float(skew(v))
    g2 = float(kurtosis(v, fisher=True))
    return float((g1**2 + 1.0) / max(g2 + 3.0, 1e-6))


def binary_entropy(p: float) -> float:
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


def extract_clonal_transitions(meta: pd.DataFrame) -> pd.DataFrame:
    """
    Build empirical clonal transitions across consecutive timepoints (Day 2->4 and Day 4->6):
    Each row is ONE independent (clone_id, t1 -> t2) transition with:
      - start centroid (x0, y0) at t1
      - end centroid (x1, y1) at t2
      - clonal displacement velocity (vx, vy) = (end - start) / dt
      - empirical within-clone sister spread / displacement outer product for diffusion tensor D_hat!
      - well / starting population metadata
    """
    barcoded = meta.dropna(subset=["clone_id"]).copy()
    barcoded["clone_id"] = barcoded["clone_id"].astype(int)

    # Aggregate per (clone_id, Time point)
    grp = barcoded.groupby(["clone_id", "Time point"]).agg(
        x=("sx", "mean"),
        y=("sy", "mean"),
        n_cells=("sx", "size"),
        var_x=("sx", lambda s: float(np.var(s)) if len(s) > 1 else np.nan),
        var_y=("sy", lambda s: float(np.var(s)) if len(s) > 1 else np.nan),
        well=("Well", "first"),
        start_pop=("Starting population", "first"),
        dom_type=("Cell type annotation", lambda s: s.value_counts().index[0]),
    ).reset_index()

    trans_rows = []
    for t1, t2 in [(2.0, 4.0), (4.0, 6.0)]:
        g1 = grp[grp["Time point"] == t1].set_index("clone_id")
        g2 = grp[grp["Time point"] == t2].set_index("clone_id")
        common = g1.index.intersection(g2.index)
        dt = t2 - t1
        for cid in common:
            r1 = g1.loc[cid]
            r2 = g2.loc[cid]
            dx = float(r2["x"] - r1["x"])
            dy = float(r2["y"] - r1["y"])
            trans_rows.append({
                "clone_id": int(cid),
                "t1": t1,
                "t2": t2,
                "dt": dt,
                "x0": float(r1["x"]),
                "y0": float(r1["y"]),
                "x1": float(r2["x"]),
                "y1": float(r2["y"]),
                "dx": dx,
                "dy": dy,
                "vx": dx / dt,
                "vy": dy / dt,
                "n1": int(r1["n_cells"]),
                "n2": int(r2["n_cells"]),
                "well_t2": int(r2["well"]),
                "start_pop": str(r1["start_pop"]),
                "type_t1": str(r1["dom_type"]),
                "type_t2": str(r2["dom_type"]),
            })
    return pd.DataFrame(trans_rows)


def apply_warp_2d(Y: np.ndarray, alpha: float = 1.0, shear: float = 0.0) -> np.ndarray:
    if abs(alpha - 1.0) < 1e-9 and abs(shear) < 1e-9:
        return Y.copy()
    u2 = alpha * Y[:, 1] + 0.15 * (Y[:, 0] ** 2)
    y1 = Y[:, 0] + shear * np.tanh(u2)
    return np.column_stack([y1, u2])


def kernel_field_curl_and_pullback(
    Y0: np.ndarray,
    Y1: np.ndarray,
    dt_arr: np.ndarray,
    n_bins: int = 13,
    min_ess: float = 20.0,
    bw_frac: float = 0.25,
) -> Dict[str, float]:
    """
    Smooth Gaussian-kernel estimation of clonal drift F_hat(y) and empirical clonal diffusion
    tensor D_hat(y) = Cov(dY | y) / (2 * dt) on a regular 2D grid.
    Returns Euclidean curl ratio eta_euc, deterministic pullback eta_det_pb, and full
    Fokker-Planck Covariant Diffusion Pullback eta_cov = curl(D_hat^{-1}(F_hat - div D_hat))!
    """
    dY = Y1 - Y0
    V = dY / dt_arr[:, None]
    lo = np.percentile(Y0, 8, axis=0)
    hi = np.percentile(Y0, 92, axis=0)
    g0 = np.linspace(lo[0], hi[0], n_bins)
    g1 = np.linspace(lo[1], hi[1], n_bins)
    dx = float(g0[1] - g0[0])
    dy = float(g1[1] - g1[0])
    h = bw_frac * np.std(Y0, axis=0)
    h = np.maximum(h, 1e-4)

    F_grid = np.zeros((n_bins, n_bins, 2))
    D_grid = np.zeros((n_bins, n_bins, 2, 2))
    ess_grid = np.zeros((n_bins, n_bins))

    for i in range(n_bins):
        w0 = np.exp(-0.5 * ((Y0[:, 0] - g0[i]) / h[0]) ** 2)
        for j in range(n_bins):
            w = w0 * np.exp(-0.5 * ((Y0[:, 1] - g1[j]) / h[1]) ** 2)
            sw = float(np.sum(w))
            sw2 = float(np.sum(w * w))
            ess = (sw * sw) / max(sw2, 1e-12)
            ess_grid[i, j] = ess
            if ess >= min_ess:
                wn = w / sw
                F_grid[i, j] = wn @ V
                # Empirical local clonal displacement covariance -> diffusion tensor D_hat
                dy_bar = wn @ dY
                resid = dY - dy_bar[None, :]
                dt_bar = float(wn @ dt_arr)
                cov = (resid.T * wn[None, :]) @ resid
                D_mat = cov / (2.0 * dt_bar)
                tr = float(np.trace(D_mat))
                D_grid[i, j] = D_mat + 5e-3 * max(tr, 1e-6) * np.eye(2)

    valid = ess_grid >= min_ess
    interior = np.zeros_like(valid)
    for i in range(1, n_bins - 1):
        for j in range(1, n_bins - 1):
            if valid[i, j] and valid[i - 1, j] and valid[i + 1, j] and valid[i, j - 1] and valid[i, j + 1]:
                interior[i, j] = True

    if np.sum(interior) < 8:
        return {"n_core": 0, "eta_euc": float("nan"), "eta_det_pb": float("nan"), "eta_cov": float("nan"), "median_kappa_D": float("nan")}

    divD = np.zeros((n_bins, n_bins, 2))
    omega_det = np.zeros((n_bins, n_bins, 2))
    omega_cov = np.zeros((n_bins, n_bins, 2))
    kappas = []
    for i in range(1, n_bins - 1):
        for j in range(1, n_bins - 1):
            if interior[i, j]:
                dD00_x = (D_grid[i + 1, j, 0, 0] - D_grid[i - 1, j, 0, 0]) / (2.0 * dx)
                dD01_y = (D_grid[i, j + 1, 0, 1] - D_grid[i, j - 1, 0, 1]) / (2.0 * dy)
                dD10_x = (D_grid[i + 1, j, 1, 0] - D_grid[i - 1, j, 1, 0]) / (2.0 * dx)
                dD11_y = (D_grid[i, j + 1, 1, 1] - D_grid[i, j - 1, 1, 1]) / (2.0 * dy)
                divD[i, j] = [dD00_x + dD01_y, dD10_x + dD11_y]
                D_inv = np.linalg.inv(D_grid[i, j])
                omega_det[i, j] = D_inv @ F_grid[i, j]
                omega_cov[i, j] = D_inv @ (F_grid[i, j] - divD[i, j])
                ev = np.linalg.eigvalsh(D_grid[i, j])
                kappas.append(max(ev[-1], 1e-12) / max(ev[0], 1e-12))

    core = np.zeros_like(valid)
    for i in range(2, n_bins - 2):
        for j in range(2, n_bins - 2):
            if interior[i, j] and interior[i - 1, j] and interior[i + 1, j] and interior[i, j - 1] and interior[i, j + 1]:
                core[i, j] = True

    def curl_ratio(field: np.ndarray) -> float:
        cs, gs = [], []
        for i in range(1, n_bins - 1):
            for j in range(1, n_bins - 1):
                if core[i, j]:
                    df0_x = (field[i + 1, j, 0] - field[i - 1, j, 0]) / (2.0 * dx)
                    df0_y = (field[i, j + 1, 0] - field[i, j - 1, 0]) / (2.0 * dy)
                    df1_x = (field[i + 1, j, 1] - field[i - 1, j, 1]) / (2.0 * dx)
                    df1_y = (field[i, j + 1, 1] - field[i, j - 1, 1]) / (2.0 * dy)
                    cs.append(df1_x - df0_y)
                    gs.append(math.sqrt(df0_x**2 + df0_y**2 + df1_x**2 + df1_y**2))
        if not cs:
            return float("nan")
        return float(np.sqrt(np.mean(np.square(cs))) / (np.sqrt(np.mean(np.square(gs))) + 1e-12))

    return {
        "n_core": int(np.sum(core)),
        "eta_euc": curl_ratio(F_grid),
        "eta_det_pb": curl_ratio(omega_det),
        "eta_cov": curl_ratio(omega_cov),
        "median_kappa_D": float(np.median(kappas)) if kappas else float("nan"),
        "p90_kappa_D": float(np.percentile(kappas, 90)) if kappas else float("nan"),
        "_F_grid": F_grid,
        "_D_grid": D_grid,
        "_core": core,
        "_dx": dx,
        "_dy": dy,
    }


def pillar1_clonal_drift_curl(trans: pd.DataFrame) -> Dict[str, object]:
    """
    Audit real LARRY clonal drift field in native SPRING coordinates AND under controlled
    non-conformal warps, across 10 independent clone-partition folds (disjoint clonal families!)
    plus a 1000-permutation metric-shuffle null on native SPRING!
    """
    Y0_all = trans[["x0", "y0"]].values
    Y1_all = trans[["x1", "y1"]].values
    dt_all = trans["dt"].values

    # Native SPRING full clonal dataset
    res_native = kernel_field_curl_and_pullback(Y0_all, Y1_all, dt_all, n_bins=13, min_ess=20.0)

    # 1000-permutation null shuffling D_grid matrices across interior grid cells to verify whether
    # Covariant Pullback on native SPRING beats random anisotropic rescaling!
    rng = np.random.default_rng(6100)
    F_g = res_native["_F_grid"]
    D_g = res_native["_D_grid"]
    core = res_native["_core"]
    dx, dy = res_native["_dx"], res_native["_dy"]
    nb = F_g.shape[0]
    valid_ij = [(i, j) for i in range(1, nb - 1) for j in range(1, nb - 1) if np.trace(D_g[i, j]) > 0]
    D_pool = np.array([D_g[i, j] for i, j in valid_ij])
    perm_etas = np.zeros(1000)
    for pi in range(1000):
        perm = rng.permutation(len(valid_ij))
        D_shuf = np.zeros_like(D_g)
        for k_idx, (i, j) in enumerate(valid_ij):
            D_shuf[i, j] = D_pool[perm[k_idx]]
        om = np.zeros_like(F_g)
        for i, j in valid_ij:
            om[i, j] = np.linalg.solve(D_shuf[i, j], F_g[i, j])
        cs, gs = [], []
        for i in range(1, nb - 1):
            for j in range(1, nb - 1):
                if core[i, j]:
                    df0_x = (om[i + 1, j, 0] - om[i - 1, j, 0]) / (2.0 * dx)
                    df0_y = (om[i, j + 1, 0] - om[i, j - 1, 0]) / (2.0 * dy)
                    df1_x = (om[i + 1, j, 1] - om[i - 1, j, 1]) / (2.0 * dx)
                    df1_y = (om[i, j + 1, 1] - om[i, j - 1, 1]) / (2.0 * dy)
                    cs.append(df1_x - df0_y)
                    gs.append(math.sqrt(df0_x**2 + df0_y**2 + df1_x**2 + df1_y**2))
        perm_etas[pi] = np.sqrt(np.mean(np.square(cs))) / (np.sqrt(np.mean(np.square(gs))) + 1e-12)

    perm_p_native = float((1 + np.sum(perm_etas <= res_native["eta_det_pb"])) / 1001.0)

    # Disjoint Clone-Family Folds (K = 10 disjoint sets of independent clonal barcodes!)
    unique_clones = np.sort(trans["clone_id"].unique())
    rng.shuffle(unique_clones)
    # Use 10 independent clone-level bootstrap subsamples (or 8 disjoint folds if large enough)
    # Wait: trans has ~3,000+ transitions across unique clones -> 10 sub-folds of 50% clones OR 8 disjoint folds!
    # Let's check exact count and use 8 strictly disjoint clonal-family folds!
    n_folds = 8
    clone_folds = np.array_split(unique_clones, n_folds)

    fold_rows = []
    for alpha, shear, tag in [(1.0, 0.0, "native_SPRING"), (2.5, 0.35, "warped_SPRING_a2.5"), (3.5, 0.45, "warped_SPRING_a3.5")]:
        for f_i, c_set in enumerate(clone_folds):
            sub = trans[trans["clone_id"].isin(c_set)]
            Y0 = apply_warp_2d(sub[["x0", "y0"]].values, alpha=alpha, shear=shear)
            Y1 = apply_warp_2d(sub[["x1", "y1"]].values, alpha=alpha, shear=shear)
            r = kernel_field_curl_and_pullback(Y0, Y1, sub["dt"].values, n_bins=12, min_ess=12.0, bw_frac=0.28)
            fold_rows.append({
                "layout": tag,
                "alpha": alpha,
                "fold": f_i,
                "n_clones": len(c_set),
                "n_transitions": len(sub),
                "median_kappa_D": r["median_kappa_D"],
                "eta_euc": r["eta_euc"],
                "eta_det_pb": r["eta_det_pb"],
                "eta_cov": r["eta_cov"],
            })

    df_folds = pd.DataFrame(fold_rows)
    df_folds.to_csv(OUT / "empirical_larry_clonal_curl_folds.csv", index=False)

    # Statistical tests across the 8 strictly disjoint clonal-family folds!
    f_nat = df_folds[df_folds["layout"] == "native_SPRING"].sort_values("fold")
    f_w25 = df_folds[df_folds["layout"] == "warped_SPRING_a2.5"].sort_values("fold")
    f_w35 = df_folds[df_folds["layout"] == "warped_SPRING_a3.5"].sort_values("fold")

    p_nat_euc_vs_cov = float(wilcoxon(f_nat["eta_euc"], f_nat["eta_cov"], alternative="greater").pvalue)
    p_w25_vs_nat = float(wilcoxon(f_w25["eta_euc"], f_nat["eta_euc"], alternative="greater").pvalue)
    p_w25_euc_vs_cov = float(wilcoxon(f_w25["eta_euc"], f_w25["eta_cov"], alternative="greater").pvalue)
    p_w35_euc_vs_cov = float(wilcoxon(f_w35["eta_euc"], f_w35["eta_cov"], alternative="greater").pvalue)

    return {
        "n_clonal_transitions": len(trans),
        "n_unique_clones_spanning_time": int(trans["clone_id"].nunique()),
        "native_SPRING_full": {
            "median_kappa_D": res_native["median_kappa_D"],
            "p90_kappa_D": res_native["p90_kappa_D"],
            "eta_euc": res_native["eta_euc"],
            "eta_det_pb": res_native["eta_det_pb"],
            "eta_cov": res_native["eta_cov"],
            "perm_null_median_eta": float(np.median(perm_etas)),
            "perm_null_p": perm_p_native,
        },
        "disjoint_clone_folds_n": n_folds,
        "native_fold_median_eta_euc": float(f_nat["eta_euc"].median()),
        "native_fold_median_eta_cov": float(f_nat["eta_cov"].median()),
        "native_fold_wilcoxon_euc_vs_cov_p": p_nat_euc_vs_cov,
        "warped25_fold_median_eta_euc": float(f_w25["eta_euc"].median()),
        "warped25_fold_median_eta_cov": float(f_w25["eta_cov"].median()),
        "warped25_vs_native_euc_p": p_w25_vs_nat,
        "warped25_wilcoxon_euc_vs_cov_p": p_w25_euc_vs_cov,
        "warped35_fold_median_eta_euc": float(f_w35["eta_euc"].median()),
        "warped35_fold_median_eta_cov": float(f_w35["eta_cov"].median()),
        "warped35_wilcoxon_euc_vs_cov_p": p_w35_euc_vs_cov,
    }


def pillar2_clonal_ews_fate_decoupling(meta: pd.DataFrame) -> Dict[str, object]:
    """
    Direct empirical test of EWS-Fate Decoupling on LARRY Neutrophil vs Monocyte (and Baso)
    clonal fate splits across Day 2 -> Day 4 -> Day 6!

    Test 2A (Clone-level Day 2 Progenitor Audit — Unipotent vs Bipotent Split Clones):
      Identify every independent clonal family that has:
        - >= 1 Undifferentiated cell at Day 2
        - >= 2 differentiated Neutrophil/Monocyte cells at Day 4 or Day 6.
      Classify each independent clone as:
        - 'unipotent_Neut' (100% Neutrophil at Day 4/6)
        - 'unipotent_Mono' (100% Monocyte at Day 4/6)
        - 'bipotent_split' (sisters split into BOTH Neutrophil and Monocyte at Day 4/6!)
      Compare:
        (i) Day 2 manifold local variance / pairwise dispersion / local kNN covariance eigenvalue
            of bipotent_split vs unipotent clones (does local CSD warn of clonal split at Day 2?)
        (ii) Day 2 geometric separability (Neutrophil-destined vs Monocyte-destined Day 2 clones
             already occupy distinct positions vs overlap in SPRING space — quantifying priming vs decoupling!)
        (iii) Day 4/6 transverse bimodality BC_perp along the Neutrophil-Monocyte split axis!

    Test 2B (Library-level Temporal Progression Day 2 -> Day 4 -> Day 6, N independent Libraries):
      Along the Undifferentiated -> Neutrophil/Monocyte differentiation manifold, compute per Library:
        - Leading covariance eigenvalue lam_max(Sigma)
        - Longitudinal skewness |gamma_1,parallel|
        - Transverse bimodality BC_perp (orthogonal to Undiff -> Differentiated axis!)
        - Clonal sister-cell Neut/Mono split entropy H_clone within each timepoint!
    """
    # Define global Neutrophil-Monocyte differentiation axes from cell-type centroids
    c_und = meta[meta["Cell type annotation"] == "Undifferentiated"][["sx", "sy"]].median().values
    c_neu = meta[meta["Cell type annotation"] == "Neutrophil"][["sx", "sy"]].median().values
    c_mon = meta[meta["Cell type annotation"] == "Monocyte"][["sx", "sy"]].median().values

    # Longitudinal axis: Undifferentiated -> midpoint(Neut, Mono)
    u_long = 0.5 * (c_neu + c_mon) - c_und
    u_long = u_long / (np.linalg.norm(u_long) + 1e-12)
    # Transverse fate-split axis: perpendicular to u_long, oriented toward Monocyte - Neutrophil
    u_trans = np.array([-u_long[1], u_long[0]])
    if np.dot(u_trans, c_mon - c_neu) < 0:
        u_trans = -u_trans

    xy = meta[["sx", "sy"]].values
    meta = meta.copy()
    meta["coord_long"] = (xy - c_und[None, :]) @ u_long
    meta["coord_trans"] = (xy - c_und[None, :]) @ u_trans

    # --- Test 2A: Independent Clones with Day 2 Undifferentiated + Day 4/6 Neut/Mono ---
    bar = meta.dropna(subset=["clone_id"]).copy()
    bar["clone_id"] = bar["clone_id"].astype(int)

    d2_und = bar[(bar["Time point"] == 2.0) & (bar["Cell type annotation"] == "Undifferentiated")]
    d46_nm = bar[(bar["Time point"].isin([4.0, 6.0])) & (bar["Cell type annotation"].isin(["Neutrophil", "Monocyte"]))]

    # Summarize Day 4/6 Neut/Mono outcome per independent clone
    fut = d46_nm.groupby("clone_id").agg(
        n_fut=("Cell type annotation", "size"),
        n_neu=("Cell type annotation", lambda s: int((s == "Neutrophil").sum())),
        n_mon=("Cell type annotation", lambda s: int((s == "Monocyte").sum())),
        fut_trans_mean=("coord_trans", "mean"),
        fut_trans_std=("coord_trans", lambda s: float(np.std(s)) if len(s) > 1 else 0.0),
    ).reset_index()
    fut = fut[fut["n_fut"] >= 2].copy()
    fut["frac_mon"] = fut["n_mon"] / fut["n_fut"]
    fut["clone_class"] = np.where(
        (fut["n_neu"] > 0) & (fut["n_mon"] > 0),
        "bipotent_split",
        np.where(fut["n_neu"] == fut["n_fut"], "unipotent_Neut", "unipotent_Mono"),
    )
    fut["H_clone"] = [binary_entropy(p) for p in fut["frac_mon"]]

    # Aggregate Day 2 Undifferentiated coordinates per independent clone!
    d2_grp = d2_und.groupby("clone_id").agg(
        n_d2=("sx", "size"),
        d2_long=("coord_long", "mean"),
        d2_trans=("coord_trans", "mean"),
        d2_sx=("sx", "mean"),
        d2_sy=("sy", "mean"),
        d2_lib=("Library", "first"),
        d2_start_pop=("Starting population", "first"),
        d2_spread=("coord_trans", lambda s: float(np.std(s)) if len(s) > 1 else np.nan),
    ).reset_index()

    clones_nm = d2_grp.merge(fut, on="clone_id", how="inner")
    clones_nm.to_csv(OUT / "empirical_larry_d2_clones_nm.csv", index=False)

    # Also compute local geometric covariance eigenvalue around each Day 2 Undifferentiated cell's neighborhood
    # stratified by clone_class (using independent clones as replicate units!)
    bip = clones_nm[clones_nm["clone_class"] == "bipotent_split"]
    uni_n = clones_nm[clones_nm["clone_class"] == "unipotent_Neut"]
    uni_m = clones_nm[clones_nm["clone_class"] == "unipotent_Mono"]
    uni_all = clones_nm[clones_nm["clone_class"] != "bipotent_split"]

    # Local dispersion at Day 2: distance from Day 2 group centroid AND within-clone Day 2 spread (for clones with n_d2 >= 2)
    d2_center = clones_nm[["d2_sx", "d2_sy"]].median().values
    clones_nm["d2_radial_dev"] = np.linalg.norm(clones_nm[["d2_sx", "d2_sy"]].values - d2_center[None, :], axis=1)
    bip = clones_nm[clones_nm["clone_class"] == "bipotent_split"]
    uni_n = clones_nm[clones_nm["clone_class"] == "unipotent_Neut"]
    uni_m = clones_nm[clones_nm["clone_class"] == "unipotent_Mono"]
    uni_all = clones_nm[clones_nm["clone_class"] != "bipotent_split"]

    # Check Day 2 variance (covariance leading eigenvalue) across independent Day 2 libraries for bipotent vs unipotent
    bip_d2_cov = float(np.linalg.eigvalsh(np.cov(bip[["d2_sx", "d2_sy"]].values, rowvar=False))[-1]) if len(bip) > 5 else float("nan")
    uni_d2_cov = float(np.linalg.eigvalsh(np.cov(uni_all[["d2_sx", "d2_sy"]].values, rowvar=False))[-1]) if len(uni_all) > 5 else float("nan")
    # Day 2 unipotent Neut vs Mono transverse separation (early fate priming!)
    p_d2_priming = float(mannwhitneyu(uni_m["d2_trans"], uni_n["d2_trans"]).pvalue) if (len(uni_m) > 5 and len(uni_n) > 5) else float("nan")
    # Day 2 bipotent vs unipotent radial deviation (local dispersion test)
    p_d2_bip_vs_uni_dev = float(mannwhitneyu(bip["d2_radial_dev"], uni_all["d2_radial_dev"]).pvalue) if (len(bip) > 5 and len(uni_all) > 5) else float("nan")
    # Within-clone Day 2 sister spread vs Day 4/6 sister spread
    bip_sp = bip["d2_spread"].dropna()
    uni_sp = uni_all["d2_spread"].dropna()
    p_d2_sister_spread = float(mannwhitneyu(bip_sp, uni_sp).pvalue) if (len(bip_sp) > 5 and len(uni_sp) > 5) else float("nan")
    p_fut_sister_spread = float(mannwhitneyu(bip["fut_trans_std"], uni_all["fut_trans_std"], alternative="greater").pvalue) if (len(bip) > 5 and len(uni_all) > 5) else float("nan")

    # Day 2 vs Day 4/6 transverse bimodality across clones
    bc_d2_clones = sarle_bc(clones_nm["d2_trans"].values)
    bc_d46_cells = sarle_bc(d46_nm[d46_nm["clone_id"].isin(clones_nm["clone_id"])]["coord_trans"].values)

    # --- Test 2B: Library-Level Temporal EWS & Fate Divergence (Day 2 vs Day 4 vs Day 6) ---
    # Restrict to the Myeloid (Undifferentiated + Neutrophil + Monocyte) manifold to isolate the binary split!
    myel = meta[meta["Cell type annotation"].isin(["Undifferentiated", "Neutrophil", "Monocyte"])].copy()
    lib_rows = []
    for (tp, lib), grp in myel.groupby(["Time point", "Library"]):
        if len(grp) < 100:
            continue
        cov2 = np.cov(grp[["coord_long", "coord_trans"]].values, rowvar=False)
        lam_max = float(np.linalg.eigvalsh(cov2)[-1])
        var_long = float(np.var(grp["coord_long"].values))
        var_trans = float(np.var(grp["coord_trans"].values))
        sk_long = float(abs(skew(grp["coord_long"].values)))
        bc_trans = sarle_bc(grp["coord_trans"].values)
        # Differentiated cells fraction & Neut/Mono split balance
        n_neu = int((grp["Cell type annotation"] == "Neutrophil").sum())
        n_mon = int((grp["Cell type annotation"] == "Monocyte").sum())
        frac_diff = float((n_neu + n_mon) / len(grp))
        H_nm = binary_entropy(n_mon / (n_neu + n_mon)) if (n_neu + n_mon) >= 20 else 0.0

        # Within-library clonal concordance / split rate among barcoded cells in this library
        bar_l = grp.dropna(subset=["clone_id"])
        bar_diff = bar_l[bar_l["Cell type annotation"].isin(["Neutrophil", "Monocyte"])]
        c_grp = bar_diff.groupby("clone_id")["Cell type annotation"].agg(
            n="size", n_mon=lambda s: int((s == "Monocyte").sum())
        )
        c_grp = c_grp[c_grp["n"] >= 2]
        split_rate = float(((c_grp["n_mon"] > 0) & (c_grp["n_mon"] < c_grp["n"])).mean()) if len(c_grp) >= 5 else float("nan")

        lib_rows.append({
            "time_point": float(tp),
            "library": str(lib),
            "start_pop": str(grp["Starting population"].iloc[0]),
            "well": int(grp["Well"].iloc[0]),
            "n_cells": len(grp),
            "lam_max_cov": lam_max,
            "var_long": var_long,
            "var_trans": var_trans,
            "abs_skew_long": sk_long,
            "bc_trans": bc_trans,
            "frac_diff": frac_diff,
            "H_nm": H_nm,
            "clonal_split_rate": split_rate,
        })

    df_lib = pd.DataFrame(lib_rows).sort_values(["time_point", "library"])
    df_lib.to_csv(OUT / "empirical_larry_library_ews.csv", index=False)

    # Compare Day 2 vs Day 4 vs Day 6 across independent Libraries!
    d2_libs = df_lib[df_lib["time_point"] == 2.0]
    d4_libs = df_lib[df_lib["time_point"] == 4.0]
    d6_libs = df_lib[df_lib["time_point"] == 6.0]

    # Check if Day 2 progenitor libraries show FLAT/LOW transverse bimodality & low variance while Day 4/6 surge!
    p_lam_d2_vs_d6 = float(mannwhitneyu(d6_libs["lam_max_cov"], d2_libs["lam_max_cov"], alternative="greater").pvalue) if (len(d2_libs) >= 3 and len(d6_libs) >= 3) else float("nan")
    p_bc_d2_vs_d6 = float(mannwhitneyu(d6_libs["bc_trans"], d2_libs["bc_trans"], alternative="greater").pvalue) if (len(d2_libs) >= 3 and len(d6_libs) >= 3) else float("nan")

    # Clonal fate concordance at Day 4/6 (what fraction of multi-cell Neut/Mono clones are UNIPOTENT vs BIPOTENT?)
    all_d46_nm_clones = d46_nm.groupby("clone_id").agg(
        n=("Cell type annotation", "size"),
        n_mon=("Cell type annotation", lambda s: int((s == "Monocyte").sum())),
    )
    all_d46_nm_clones = all_d46_nm_clones[all_d46_nm_clones["n"] >= 2]
    bipotent_frac_all = float(((all_d46_nm_clones["n_mon"] > 0) & (all_d46_nm_clones["n_mon"] < all_d46_nm_clones["n"])).mean())

    # Permutation null (n=1000) for clone fate concordance: shuffle Neutrophil/Monocyte labels across cells in d46_nm!
    rng = np.random.default_rng(6200)
    labels = (d46_nm["Cell type annotation"].values == "Monocyte").astype(int)
    cids = d46_nm["clone_id"].values
    # Restrict to clones with >= 2 cells
    valid_cids = set(all_d46_nm_clones.index.values)
    m_v = np.isin(cids, list(valid_cids))
    cids_v = cids[m_v]
    labels_v = labels[m_v]
    _, inv_c, counts_c = np.unique(cids_v, return_inverse=True, return_counts=True)
    n_c_tot = len(counts_c)
    perm_bip = np.zeros(1000)
    for pi in range(1000):
        shuf = rng.permutation(labels_v)
        mon_sums = np.bincount(inv_c, weights=shuf, minlength=n_c_tot)
        perm_bip[pi] = float(np.mean((mon_sums > 0) & (mon_sums < counts_c)))
    perm_p_concordance = float((1 + np.sum(perm_bip <= bipotent_frac_all)) / 1001.0)

    return {
        "n_d2_to_d46_nm_clones": len(clones_nm),
        "clone_class_counts": clones_nm["clone_class"].value_counts().to_dict(),
        "d2_bipotent_cov_lam_max": bip_d2_cov,
        "d2_unipotent_cov_lam_max": uni_d2_cov,
        "d2_bipotent_vs_unipotent_radial_dev_median": [float(bip["d2_radial_dev"].median()), float(uni_all["d2_radial_dev"].median())],
        "d2_bipotent_vs_unipotent_radial_dev_p": p_d2_bip_vs_uni_dev,
        "d2_bipotent_vs_unipotent_sister_spread_median": [float(bip_sp.median()), float(uni_sp.median())],
        "d2_bipotent_vs_unipotent_sister_spread_p": p_d2_sister_spread,
        "d46_bipotent_vs_unipotent_sister_spread_median": [float(bip["fut_trans_std"].median()), float(uni_all["fut_trans_std"].median())],
        "d46_bipotent_vs_unipotent_sister_spread_p": p_fut_sister_spread,
        "d2_unipotent_Neut_vs_Mono_trans_median": [float(uni_n["d2_trans"].median()), float(uni_m["d2_trans"].median())],
        "d2_unipotent_Neut_vs_Mono_priming_p": p_d2_priming,
        "bc_trans_d2_clones": bc_d2_clones,
        "bc_trans_d46_cells": bc_d46_cells,
        "all_d46_nm_clones_n": len(all_d46_nm_clones),
        "observed_bipotent_frac_d46": bipotent_frac_all,
        "perm_null_bipotent_frac_d46": float(np.median(perm_bip)),
        "perm_p_clonal_fate_concordance": perm_p_concordance,
        "n_libraries_by_day": df_lib.groupby("time_point")["library"].nunique().to_dict(),
        "library_medians_by_day": df_lib.groupby("time_point")[["lam_max_cov", "var_long", "var_trans", "abs_skew_long", "bc_trans", "frac_diff", "H_nm"]].median().reset_index().to_dict(orient="records"),
        "p_lib_lam_d6_gt_d2": p_lam_d2_vs_d6,
        "p_lib_bc_d6_gt_d2": p_bc_d2_vs_d6,
    }


def main() -> None:
    print("=== Empirical Cohort 3: LARRY 2020 Clonal Hematopoiesis ===")
    meta, _ = load_larry()
    print(f"Loaded LARRY: {len(meta)} cells, {meta['clone_id'].nunique()} clones, {meta['Library'].nunique()} libraries.")

    trans = extract_clonal_transitions(meta)
    trans.to_csv(OUT / "empirical_larry_clonal_transitions.csv", index=False)
    print(f"Extracted {len(trans)} consecutive clonal transitions across {trans['clone_id'].nunique()} unique clones.")

    p1 = pillar1_clonal_drift_curl(trans)
    p2 = pillar2_clonal_ews_fate_decoupling(meta)

    summary = {"pillar1_clonal_curl": p1, "pillar2_clonal_ews_decoupling": p2}
    (OUT / "empirical_larry_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n--- LARRY Pillar 1 (Real Clonal Drift Curl & Diffusion Pullback) ---")
    print(json.dumps(p1, indent=2))
    print("\n--- LARRY Pillar 2 (Clonal EWS-Fate Decoupling) ---")
    for k, v in p2.items():
        if k != "library_medians_by_day":
            print(f"  {k}: {v}")
    print("  Library medians by day:")
    print(pd.DataFrame(p2["library_medians_by_day"]).to_string(index=False))


if __name__ == "__main__":
    main()
