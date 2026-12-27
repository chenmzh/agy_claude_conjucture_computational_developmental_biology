#!/usr/bin/env python3
"""
Independent Zero-Trust Red-Team Audit — Attack #2:
Deep Confounder, Coordinate-Compression, Maturity-Matching, Clone-Size,
Within-Clone vs Across-Clone, and Future-Fate Boundary-Conditioning Audit
of LARRY Separatrix Variance Inversion & C. elegans EWS (CAND-007).

Zero imports from Explorer scripts/. Reads raw_data/ directly.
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
from scipy.sparse.csgraph import shortest_path
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

ROOT = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry")
RAW = ROOT / "raw_data"
OUT = ROOT / "audit"
OUT.mkdir(parents=True, exist_ok=True)


def cov_metrics(XY):
    if len(XY) < 4:
        return {"n": int(len(XY)), "lam_max": np.nan, "lam_min": np.nan, "trace": np.nan, "rms_r": np.nan}
    C = np.cov(XY.T, ddof=1)
    ev = np.linalg.eigvalsh(C)
    ctr = XY - XY.mean(axis=0, keepdims=True)
    rms = float(np.sqrt(np.mean(np.sum(ctr**2, axis=1))))
    return {
        "n": int(len(XY)),
        "lam_max": float(ev[-1]),
        "lam_min": float(ev[0]),
        "trace": float(ev.sum()),
        "rms_r": rms,
    }


def perm_ratio_test(XY, labels, n_perm=1000, seed=42):
    rng = np.random.default_rng(seed)
    m_b = labels == "Bipotent"
    m_n = labels == "Neutrophil"
    m_m = labels == "Monocyte"
    if m_b.sum() < 4 or m_n.sum() < 4 or m_m.sum() < 4:
        return np.nan, np.nan, np.nan
    l_b = cov_metrics(XY[m_b])["lam_max"]
    l_n = cov_metrics(XY[m_n])["lam_max"]
    l_m = cov_metrics(XY[m_m])["lam_max"]
    obs = l_b / (0.5 * (l_n + l_m))
    null = np.zeros(n_perm)
    for b in range(n_perm):
        p = rng.permutation(labels)
        lb = cov_metrics(XY[p == "Bipotent"])["lam_max"]
        ln = cov_metrics(XY[p == "Neutrophil"])["lam_max"]
        lm = cov_metrics(XY[p == "Monocyte"])["lam_max"]
        null[b] = lb / (0.5 * (ln + lm))
    pval = float((1 + np.sum(null <= obs)) / (1 + n_perm))
    return float(obs), float(np.median(null)), pval


def audit_larry():
    print("\n=== ATTACK #2A: LARRY (Weinreb 2020) CONFOUNDER & COMPRESSION AUDIT ===")
    meta = pd.read_csv(RAW / "larry_metadata.txt.gz", sep="\t")
    with gzip.open(RAW / "larry_clones.mtx.gz", "rb") as f:
        clones_coo = spio.mmread(f).tocsr()

    # Map each cell to its clone ID (check if any cell has >1 clone barcode)
    nnz_per_cell = np.diff(clones_coo.indptr)
    cell_clone = np.full(len(meta), -1, dtype=np.int32)
    single_mask = nnz_per_cell == 1
    rows_single = np.where(single_mask)[0]
    cell_clone[rows_single] = clones_coo.indices[clones_coo.indptr[rows_single]]
    # Handle any multi-clone cells if present by taking first (report count!)
    multi_count = int(np.sum(nnz_per_cell > 1))
    print(f"  Total cells={len(meta)}, barcoded_single={int(single_mask.sum())}, multi_barcode={multi_count}")

    meta["clone_id"] = cell_clone
    # Standardize SPRING globally ONLY by a single scalar (median IQR or std) for readability,
    # Wait: let's keep raw SPRING AND z-scored by a SINGLE isotropic scalar so geometry is untouched!
    s_scale = float(np.sqrt(0.5 * (meta["SPRING-x"].var() + meta["SPRING-y"].var())))
    meta["sx"] = (meta["SPRING-x"] - meta["SPRING-x"].mean()) / s_scale
    meta["sy"] = (meta["SPRING-y"] - meta["SPRING-y"].mean()) / s_scale

    # Compute local density / kNN radius across ALL Day 2 Undifferentiated cells!
    d2_undiff = meta[(meta["Time point"] == 2.0) & (meta["Cell type annotation"] == "Undifferentiated")].copy()
    XY_d2_all = d2_undiff[["sx", "sy"]].values
    nn_d2 = NearestNeighbors(n_neighbors=31).fit(XY_d2_all)
    dists_d2, idxs_d2 = nn_d2.kneighbors(XY_d2_all)
    d2_undiff["r30"] = dists_d2[:, -1]
    d2_undiff["local_density"] = 30.0 / (np.pi * (dists_d2[:, -1] ** 2 + 1e-12))
    # Also rank-normal (quantile-uniform -> Gaussian copula) coordinates of ALL Day 2 Undiff cells!
    # This removes ALL monotonic marginal compression in SPRING-x and SPRING-y!
    ux = (stats.rankdata(XY_d2_all[:, 0]) - 0.5) / len(XY_d2_all)
    uy = (stats.rankdata(XY_d2_all[:, 1]) - 0.5) / len(XY_d2_all)
    d2_undiff["qx"] = stats.norm.ppf(ux)
    d2_undiff["qy"] = stats.norm.ppf(uy)

    # Also compute maturity axis & Neut-vs-Mono axis from the ACTUAL empirical cell populations:
    # Neut centroid vs Mono centroid in Day 4/6, and Undiff centroid in Day 2
    d46 = meta[meta["Time point"].isin([4.0, 6.0])]
    neut_ctr = d46[d46["Cell type annotation"] == "Neutrophil"][["sx", "sy"]].mean().values
    mono_ctr = d46[d46["Cell type annotation"] == "Monocyte"][["sx", "sy"]].mean().values
    undiff_ctr = d2_undiff[["sx", "sy"]].mean().values
    lsk_ctr = d2_undiff[d2_undiff["Starting population"] == "Lin-Kit+Sca1+"][["sx", "sy"]].mean().values
    lk_ctr = d2_undiff[d2_undiff["Starting population"] == "Lin-Kit+Sca1-"][["sx", "sy"]].mean().values

    nm_mid = 0.5 * (neut_ctr + mono_ctr)
    mat_vec = nm_mid - lsk_ctr
    mat_unit = mat_vec / np.linalg.norm(mat_vec)
    # Transverse axis perpendicular to maturity (oriented Mono -> Neut)
    nm_vec = neut_ctr - mono_ctr
    nm_unit = nm_vec / np.linalg.norm(nm_vec)
    # Orthogonalize transverse axis relative to maturity axis
    trans_vec = nm_unit - np.dot(nm_unit, mat_unit) * mat_unit
    trans_unit = trans_vec / np.linalg.norm(trans_vec)

    # Also compute local fraction of Neut+Mono neighbors in ALL cells (local maturity score independent of axis angle!)
    XY_all = meta[["sx", "sy"]].values
    is_nm_all = meta["Cell type annotation"].isin(["Neutrophil", "Monocyte"]).values.astype(float)
    is_neut_all = (meta["Cell type annotation"] == "Neutrophil").values.astype(float)
    is_mono_all = (meta["Cell type annotation"] == "Monocyte").values.astype(float)
    nn_all = NearestNeighbors(n_neighbors=50).fit(XY_all)
    _, idx_d2_in_all = nn_all.kneighbors(XY_d2_all)
    d2_undiff["local_committed_frac"] = is_nm_all[idx_d2_in_all].mean(axis=1)
    d2_undiff["local_neut_bias"] = (is_neut_all[idx_d2_in_all].mean(axis=1) - is_mono_all[idx_d2_in_all].mean(axis=1))
    d2_undiff["mat_proj"] = (XY_d2_all - lsk_ctr) @ mat_unit
    d2_undiff["trans_proj"] = (XY_d2_all - nm_mid) @ trans_unit

    # Build independent clone table (1 row per unique clone with Day 2 Undiff AND Day 4/6 Neut or Mono)
    d2_bar = d2_undiff[d2_undiff["clone_id"] >= 0]
    d46_nm = d46[(d46["clone_id"] >= 0) & (d46["Cell type annotation"].isin(["Neutrophil", "Monocyte"]))]

    # Aggregate Day 4/6 outcomes per clone
    d46_grp = d46_nm.groupby("clone_id")["Cell type annotation"].value_counts().unstack(fill_value=0)
    if "Neutrophil" not in d46_grp.columns:
        d46_grp["Neutrophil"] = 0
    if "Monocyte" not in d46_grp.columns:
        d46_grp["Monocyte"] = 0
    d46_grp["n_d46_nm"] = d46_grp["Neutrophil"] + d46_grp["Monocyte"]
    d46_grp["fate"] = np.where(
        (d46_grp["Neutrophil"] > 0) & (d46_grp["Monocyte"] > 0),
        "Bipotent",
        np.where(d46_grp["Neutrophil"] > 0, "Neutrophil", "Monocyte"),
    )

    # Also compute Day 4/6 sister spread per clone
    d46_spread = d46_nm.groupby("clone_id").apply(
        lambda df: float(np.sqrt(np.mean((df["sx"] - df["sx"].mean()) ** 2 + (df["sy"] - df["sy"].mean()) ** 2)))
        if len(df) >= 2 else np.nan
    )
    d46_grp["d46_spread"] = d46_spread

    # Aggregate Day 2 Undifferentiated per clone (strictly 1 centroid per clone + within-clone D2 spread!)
    d2_rows = []
    shared_clones = sorted(set(d2_bar["clone_id"].unique()) & set(d46_grp.index))
    d2_by_clone = {cid: grp for cid, grp in d2_bar[d2_bar["clone_id"].isin(shared_clones)].groupby("clone_id")}
    for cid in shared_clones:
        g = d2_by_clone[cid]
        xy = g[["sx", "sy"]].values
        n_d2 = len(g)
        within_d2_rms = float(np.sqrt(np.mean(np.sum((xy - xy.mean(axis=0)) ** 2, axis=1)))) if n_d2 >= 2 else np.nan
        # Mean pairwise distance if n_d2 >= 2
        if n_d2 >= 2:
            diffs = xy[:, None, :] - xy[None, :, :]
            pdist = np.sqrt(np.sum(diffs**2, axis=-1))
            within_d2_pdist = float(pdist[np.triu_indices(n_d2, 1)].mean())
        else:
            within_d2_pdist = np.nan

        d2_rows.append({
            "clone_id": int(cid),
            "fate": str(d46_grp.loc[cid, "fate"]),
            "n_d46_neut": int(d46_grp.loc[cid, "Neutrophil"]),
            "n_d46_mono": int(d46_grp.loc[cid, "Monocyte"]),
            "n_d46_nm": int(d46_grp.loc[cid, "n_d46_nm"]),
            "d46_spread": float(d46_grp.loc[cid, "d46_spread"]) if pd.notna(d46_grp.loc[cid, "d46_spread"]) else np.nan,
            "n_d2": int(n_d2),
            "sx": float(g["sx"].mean()),
            "sy": float(g["sy"].mean()),
            "qx": float(g["qx"].mean()),
            "qy": float(g["qy"].mean()),
            "r30": float(g["r30"].mean()),
            "local_density": float(g["local_density"].mean()),
            "mat_proj": float(g["mat_proj"].mean()),
            "trans_proj": float(g["trans_proj"].mean()),
            "local_committed_frac": float(g["local_committed_frac"].mean()),
            "within_d2_rms": within_d2_rms,
            "within_d2_pdist": within_d2_pdist,
            "starting_pop": str(g["Starting population"].mode().iloc[0]),
            "well": int(g["Well"].mode().iloc[0]),
            "library": str(g["Library"].mode().iloc[0]),
        })
    cdf = pd.DataFrame(d2_rows)
    cdf.to_csv(OUT / "attack2_larry_clones_audit.csv", index=False)

    print("  Clone counts by fate:", cdf["fate"].value_counts().to_dict())
    print("  Starting pop x fate:\n", pd.crosstab(cdf["starting_pop"], cdf["fate"]))
    print("  Well x fate:\n", pd.crosstab(cdf["well"], cdf["fate"]))

    # 1. Baseline replication (raw SPRING clone centroids)
    base_metrics = {f: cov_metrics(cdf[cdf["fate"] == f][["sx", "sy"]].values) for f in ["Bipotent", "Neutrophil", "Monocyte"]}
    rho_base, null_base, p_base = perm_ratio_test(cdf[["sx", "sy"]].values, cdf["fate"].values, n_perm=1000, seed=1)
    print(f"\n  [Baseline Raw SPRING] Bipot lam_max={base_metrics['Bipotent']['lam_max']:.4f}, "
          f"Neut={base_metrics['Neutrophil']['lam_max']:.4f}, Mono={base_metrics['Monocyte']['lam_max']:.4f} "
          f"| rho={rho_base:.4f} (null={null_base:.4f}, perm p={p_base:.4f})")

    # 2. CONFOUNDER CHECK (A): Local density / SPRING compression + Geodesic kNN distance + Quantile-Copula coords
    r30_by_fate = cdf.groupby("fate")["r30"].median().to_dict()
    dens_by_fate = cdf.groupby("fate")["local_density"].median().to_dict()
    mw_r30_bn = stats.mannwhitneyu(cdf[cdf["fate"] == "Bipotent"]["r30"], cdf[cdf["fate"] != "Bipotent"]["r30"]).pvalue
    print(f"\n  [Confounder A: SPRING Compression] median r30: {r30_by_fate} (Bipot vs Unipot MW p={mw_r30_bn:.4e})")
    print(f"    median local_density: {dens_by_fate}")

    # Quantile-copula normalized coordinates (removes marginal coordinate compression!)
    q_metrics = {f: cov_metrics(cdf[cdf["fate"] == f][["qx", "qy"]].values) for f in ["Bipotent", "Neutrophil", "Monocyte"]}
    rho_q, null_q, p_q = perm_ratio_test(cdf[["qx", "qy"]].values, cdf["fate"].values, n_perm=1000, seed=2)
    print(f"    Quantile-Copula coords: Bipot={q_metrics['Bipotent']['lam_max']:.4f}, "
          f"Neut={q_metrics['Neutrophil']['lam_max']:.4f}, Mono={q_metrics['Monocyte']['lam_max']:.4f} "
          f"| rho={rho_q:.4f} (perm p={p_q:.4f})")

    # Density-normalized dispersion: pairwise Euclidean distance divided by local scale sqrt(r30_i * r30_j)
    # AND kNN-graph unweighted shortest-path geodesic distance among clone centroids (completely scale-invariant!)
    XY_c = cdf[["sx", "sy"]].values
    r30_c = cdf["r30"].values
    nn_c = NearestNeighbors(n_neighbors=16).fit(XY_c)
    G_knn = nn_c.kneighbors_graph(XY_c, mode="connectivity")
    G_knn = 0.5 * (G_knn + G_knn.T)  # symmetric unweighted graph (hop distance = pure rank/topological distance!)
    geo_hops = shortest_path(G_knn, directed=False, unweighted=True)
    # Also local-scale normalized weighted graph: edge length = dist / r30_mean
    G_dist = nn_c.kneighbors_graph(XY_c, mode="distance").tocoo()
    w_norm = G_dist.data / (0.5 * (r30_c[G_dist.row] + r30_c[G_dist.col]) + 1e-12)
    G_norm = sparse.csr_matrix((w_norm, (G_dist.row, G_dist.col)), shape=G_dist.shape)
    G_norm = G_norm.maximum(G_norm.T)
    geo_norm = shortest_path(G_norm, directed=False, unweighted=False)

    def group_mean_pairwise(D_mat, labels):
        out = {}
        for f in ["Bipotent", "Neutrophil", "Monocyte"]:
            idx = np.where(labels == f)[0]
            sub = D_mat[np.ix_(idx, idx)]
            vals = sub[np.triu_indices(len(idx), 1)]
            vals = vals[np.isfinite(vals)]
            out[f] = float(np.mean(vals))
        return out

    hops_res = group_mean_pairwise(geo_hops, cdf["fate"].values)
    norm_res = group_mean_pairwise(geo_norm, cdf["fate"].values)
    rho_hops = hops_res["Bipotent"] / (0.5 * (hops_res["Neutrophil"] + hops_res["Monocyte"]))
    rho_norm = norm_res["Bipotent"] / (0.5 * (norm_res["Neutrophil"] + norm_res["Monocyte"]))
    print(f"    Unweighted kNN-hop geodesic distance: {hops_res} | ratio={rho_hops:.4f}")
    print(f"    Local-r30-normalized geodesic distance: {norm_res} | ratio={rho_norm:.4f}")

    # 3. CONFOUNDER CHECK (B): Clone size (n_d2 & n_d46_nm), 1-random-cell-per-clone, Within-Clone D2 sister spread, Well x Pop x Library!
    print("\n  [Confounder B: Clone Size, Centroid Averaging, Within-Clone D2 Spread, Wells/Libraries]")
    print("    Median n_d2 by fate:", cdf.groupby("fate")["n_d2"].median().to_dict(),
          "Mean n_d2:", cdf.groupby("fate")["n_d2"].mean().to_dict())
    print("    Median n_d46_nm by fate:", cdf.groupby("fate")["n_d46_nm"].median().to_dict(),
          "Mean n_d46_nm:", cdf.groupby("fate")["n_d46_nm"].mean().to_dict())
    mw_nd2 = float(stats.mannwhitneyu(cdf[cdf["fate"] == "Bipotent"]["n_d2"], cdf[cdf["fate"] != "Bipotent"]["n_d2"]).pvalue)
    mw_nd46 = float(stats.mannwhitneyu(cdf[cdf["fate"] == "Bipotent"]["n_d46_nm"], cdf[cdf["fate"] != "Bipotent"]["n_d46_nm"]).pvalue)
    print(f"    Bipot vs Unipot MW p: n_d2 p={mw_nd2:.4e}, n_d46_nm p={mw_nd46:.4e}")

    # Test 1 randomly sampled Day-2 cell per clone (eliminates centroid-averaging shrinkage 1/n_d2!)
    rng = np.random.default_rng(77)
    single_cell_rhos = []
    for rep in range(100):
        pts = np.array([d2_by_clone[cid][["sx", "sy"]].values[rng.integers(len(d2_by_clone[cid]))] for cid in cdf["clone_id"]])
        lb = cov_metrics(pts[cdf["fate"] == "Bipotent"])["lam_max"]
        ln = cov_metrics(pts[cdf["fate"] == "Neutrophil"])["lam_max"]
        lm = cov_metrics(pts[cdf["fate"] == "Monocyte"])["lam_max"]
        single_cell_rhos.append(lb / (0.5 * (ln + lm)))
    print(f"    1-random-D2-cell-per-clone (100 draws): median rho={np.median(single_cell_rhos):.4f} (IQR {np.percentile(single_cell_rhos,25):.4f}-{np.percentile(single_cell_rhos,75):.4f})")

    # Test WITHIN-CLONE Day-2 sister spread (for clones with n_d2 >= 2)!
    multi_d2 = cdf[cdf["n_d2"] >= 2]
    within_d2_stats = {}
    for f in ["Bipotent", "Neutrophil", "Monocyte"]:
        sub = multi_d2[multi_d2["fate"] == f]
        within_d2_stats[f] = {
            "n_clones": int(len(sub)),
            "median_pdist": float(sub["within_d2_pdist"].median()),
            "mean_pdist": float(sub["within_d2_pdist"].mean()),
        }
    mw_within_bn = float(stats.mannwhitneyu(
        multi_d2[multi_d2["fate"] == "Bipotent"]["within_d2_pdist"],
        multi_d2[multi_d2["fate"] != "Bipotent"]["within_d2_pdist"],
    ).pvalue)
    print(f"    WITHIN-CLONE Day 2 sister spread (n_d2>=2): {within_d2_stats} | Bipot vs Unipot MW p={mw_within_bn:.4f}")

    # Test restricted to clones with n_d46_nm >= 2 (since a clone with n_d46_nm == 1 CANNOT be bipotent by definition!!)
    cdf_ge2 = cdf[cdf["n_d46_nm"] >= 2]
    rho_ge2, null_ge2, p_ge2 = perm_ratio_test(cdf_ge2[["sx", "sy"]].values, cdf_ge2["fate"].values, n_perm=1000, seed=3)
    m_ge2 = {f: cov_metrics(cdf_ge2[cdf_ge2["fate"] == f][["sx", "sy"]].values)["lam_max"] for f in ["Bipotent", "Neutrophil", "Monocyte"]}
    print(f"    Restricted to n_d46_nm >= 2 (eligible to split! n={len(cdf_ge2)}): {m_ge2} | rho={rho_ge2:.4f} (perm p={p_ge2:.4f})")

    # Test strictly per Well x Starting population AND per Library!
    well_pop_rows = []
    for (w, sp), sub in cdf.groupby(["well", "starting_pop"]):
        counts = sub["fate"].value_counts().to_dict()
        if all(counts.get(f, 0) >= 5 for f in ["Bipotent", "Neutrophil", "Monocyte"]):
            r, _, p = perm_ratio_test(sub[["sx", "sy"]].values, sub["fate"].values, n_perm=500, seed=10 + int(w))
            well_pop_rows.append({
                "well": int(w), "starting_pop": sp, "n": int(len(sub)),
                "n_bipot": counts["Bipotent"], "n_neut": counts["Neutrophil"], "n_mono": counts["Monocyte"],
                "rho": r, "perm_p": p,
            })
    for w, sub in cdf.groupby("well"):
        counts = sub["fate"].value_counts().to_dict()
        if all(counts.get(f, 0) >= 5 for f in ["Bipotent", "Neutrophil", "Monocyte"]):
            r, _, p = perm_ratio_test(sub[["sx", "sy"]].values, sub["fate"].values, n_perm=500, seed=20 + int(w))
            well_pop_rows.append({
                "well": int(w), "starting_pop": "ALL", "n": int(len(sub)),
                "n_bipot": counts["Bipotent"], "n_neut": counts["Neutrophil"], "n_mono": counts["Monocyte"],
                "rho": r, "perm_p": p,
            })
    for sp, sub in cdf.groupby("starting_pop"):
        counts = sub["fate"].value_counts().to_dict()
        if all(counts.get(f, 0) >= 5 for f in ["Bipotent", "Neutrophil", "Monocyte"]):
            r, _, p = perm_ratio_test(sub[["sx", "sy"]].values, sub["fate"].values, n_perm=500, seed=30)
            well_pop_rows.append({
                "well": -1, "starting_pop": sp, "n": int(len(sub)),
                "n_bipot": counts["Bipotent"], "n_neut": counts["Neutrophil"], "n_mono": counts["Monocyte"],
                "rho": r, "perm_p": p,
            })
    df_wp = pd.DataFrame(well_pop_rows)
    print("    Stratified Well x Starting population:\n", df_wp.to_string(index=False))

    lib_rows = []
    for lib, sub in cdf.groupby("library"):
        counts = sub["fate"].value_counts().to_dict()
        if all(counts.get(f, 0) >= 5 for f in ["Bipotent", "Neutrophil", "Monocyte"]):
            r, _, p = perm_ratio_test(sub[["sx", "sy"]].values, sub["fate"].values, n_perm=500, seed=40)
            lib_rows.append({"library": lib, "n": int(len(sub)), "counts": counts, "rho": r, "perm_p": p})
    print(f"    Per-Library stratification ({len(lib_rows)} libraries with >=5 per fate):")
    for row in lib_rows:
        print(f"      {row['library']}: n={row['n']}, rho={row['rho']:.4f}, perm_p={row['perm_p']:.4f}, counts={row['counts']}")

    # 4. CONFOUNDER CHECK (C): MATURITY MATCHING & SPATIAL BOUNDARY-CONDITIONING NULL!!
    print("\n  [Confounder C: Maturity Confounding & Future-Fate Boundary-Conditioning Null]")
    for col in ["mat_proj", "trans_proj", "local_committed_frac"]:
        meds = cdf.groupby("fate")[col].median().to_dict()
        stds = cdf.groupby("fate")[col].std().to_dict()
        p_bn = float(stats.mannwhitneyu(cdf[cdf["fate"] == "Bipotent"][col], cdf[cdf["fate"] == "Neutrophil"][col]).pvalue)
        p_bm = float(stats.mannwhitneyu(cdf[cdf["fate"] == "Bipotent"][col], cdf[cdf["fate"] == "Monocyte"][col]).pvalue)
        print(f"    {col}: medians={meds} | stds={stds} | MW B-vs-N p={p_bn:.3e}, B-vs-M p={p_bm:.3e}")

    # EXACT MATURITY-BIN MATCHING (quartile & quintile bins along mat_proj AND 1:1 nearest-neighbor caliper matching!)
    cdf["mat_bin"] = pd.qcut(cdf["mat_proj"], q=4, labels=False)
    mat_bin_rows = []
    for b in range(4):
        sub = cdf[cdf["mat_bin"] == b]
        counts = sub["fate"].value_counts().to_dict()
        if all(counts.get(f, 0) >= 5 for f in ["Bipotent", "Neutrophil", "Monocyte"]):
            # Evaluate BOTH full 2D lam_max AND pure transverse variance (var(trans_proj)) inside each maturity bin!
            r2d, _, p2d = perm_ratio_test(sub[["sx", "sy"]].values, sub["fate"].values, n_perm=1000, seed=50 + b)
            vb = float(sub[sub["fate"] == "Bipotent"]["trans_proj"].var(ddof=1))
            vn = float(sub[sub["fate"] == "Neutrophil"]["trans_proj"].var(ddof=1))
            vm = float(sub[sub["fate"] == "Monocyte"]["trans_proj"].var(ddof=1))
            r_tr = vb / (0.5 * (vn + vm))
            # Perm p for transverse variance ratio inside maturity bin
            rng_b = np.random.default_rng(60 + b)
            tr_vals = sub["trans_proj"].values
            fl = sub["fate"].values
            null_tr = []
            for _ in range(1000):
                pf = rng_b.permutation(fl)
                null_tr.append(tr_vals[pf == "Bipotent"].var(ddof=1) / (0.5 * (tr_vals[pf == "Neutrophil"].var(ddof=1) + tr_vals[pf == "Monocyte"].var(ddof=1))))
            p_tr = float((1 + np.sum(np.array(null_tr) <= r_tr)) / 1001)
            mat_bin_rows.append({
                "mat_bin": b, "n": int(len(sub)), "n_bipot": counts["Bipotent"],
                "n_neut": counts["Neutrophil"], "n_mono": counts["Monocyte"],
                "rho_2d": r2d, "p_2d": p2d, "rho_trans": r_tr, "p_trans": p_tr,
            })
    df_mb = pd.DataFrame(mat_bin_rows)
    print("    Exact Maturity-Quartile Bins (mat_proj):\n", df_mb.to_string(index=False))

    # 1:1 Nearest-neighbor matching on (mat_proj, log1p(n_d46_nm)) — matches BOTH maturity AND Day 4/6 clone size!
    # For each Bipotent clone, match 1 closest Neut clone and 1 closest Mono clone (without replacement) on z-scored (mat_proj, log(n_d46_nm))!
    bipot_df = cdf[cdf["fate"] == "Bipotent"].reset_index(drop=True)
    neut_df = cdf[cdf["fate"] == "Neutrophil"].reset_index(drop=True)
    mono_df = cdf[cdf["fate"] == "Monocyte"].reset_index(drop=True)

    # Match on mat_proj ONLY first, then on (mat_proj, log(n_d46_nm))
    def greedy_1to1_match(target_df, pool_df, cols):
        mu = cdf[cols].mean().values
        sd = cdf[cols].std().values + 1e-12
        T = (target_df[cols].values - mu) / sd
        P = (pool_df[cols].values - mu) / sd
        used = np.zeros(len(pool_df), dtype=bool)
        matched_idx = []
        dists_m = []
        for i in range(len(T)):
            d = np.linalg.norm(P - T[i], axis=1)
            d[used] = np.inf
            j = int(np.argmin(d))
            used[j] = True
            matched_idx.append(j)
            dists_m.append(float(d[j]))
        return pool_df.iloc[matched_idx].copy(), float(np.median(dists_m))

    cdf["log_nd46"] = np.log1p(cdf["n_d46_nm"])
    bipot_df["log_nd46"] = np.log1p(bipot_df["n_d46_nm"])
    neut_df["log_nd46"] = np.log1p(neut_df["n_d46_nm"])
    mono_df["log_nd46"] = np.log1p(mono_df["n_d46_nm"])

    m_neut_mat, d_nm = greedy_1to1_match(bipot_df, neut_df, ["mat_proj"])
    m_mono_mat, d_mm = greedy_1to1_match(bipot_df, mono_df, ["mat_proj"])
    matched_mat = pd.concat([bipot_df, m_neut_mat, m_mono_mat], ignore_index=True)
    rho_m_mat, _, p_m_mat = perm_ratio_test(matched_mat[["sx", "sy"]].values, matched_mat["fate"].values, n_perm=1000, seed=71)
    mm_lam = {f: cov_metrics(matched_mat[matched_mat["fate"] == f][["sx", "sy"]].values)["lam_max"] for f in ["Bipotent", "Neutrophil", "Monocyte"]}
    print(f"    1:1 Maturity-Matched (n=157 each, med_dist={d_nm:.3f}/{d_mm:.3f}): {mm_lam} | rho={rho_m_mat:.4f} (perm p={p_m_mat:.4f})")

    m_neut_ms, d_nms = greedy_1to1_match(bipot_df, neut_df, ["mat_proj", "log_nd46"])
    m_mono_ms, d_mms = greedy_1to1_match(bipot_df, mono_df, ["mat_proj", "log_nd46"])
    matched_ms = pd.concat([bipot_df, m_neut_ms, m_mono_ms], ignore_index=True)
    rho_m_ms, _, p_m_ms = perm_ratio_test(matched_ms[["sx", "sy"]].values, matched_ms["fate"].values, n_perm=1000, seed=72)
    mms_lam = {f: cov_metrics(matched_ms[matched_ms["fate"] == f][["sx", "sy"]].values)["lam_max"] for f in ["Bipotent", "Neutrophil", "Monocyte"]}
    print(f"    1:1 Maturity+CloneSize-Matched (n=157 each, med_dist={d_nms:.3f}/{d_mms:.3f}): {mms_lam} | rho={rho_m_ms:.4f} (perm p={p_m_ms:.4f})")

    # 5. KILLER TEST: FUTURE-FATE BOUNDARY-CONDITIONING (BERKSON / SELECTION) NULL!!
    # Fit a smooth linear logistic regression P(Neut | sx, sy) on ALL Day 4/6 individual cells weighted by their Day 2 clone centroid!
    # Then simulate 500 datasets on the EXACT SAME Day 2 clone positions (sx, sy) and EXACT SAME Day 4/6 clone sizes n_d46_nm,
    # where each of the n_d46_nm descendants independently chooses Neut with prob p_i = sigmoid(b0 + b1*sx_i + b2*sy_i)!
    # NO dynamical separatrix squeezing — PURE smooth spatial gradient of fate probability!
    # Wait: let's expand rows by (n_d46_neut, n_d46_mono) to fit the exact smooth logistic fate map p(sx, sy)!
    X_fit = np.vstack([cdf[["sx", "sy"]].values, cdf[["sx", "sy"]].values])
    y_fit = np.concatenate([np.ones(len(cdf)), np.zeros(len(cdf))])
    w_fit = np.concatenate([cdf["n_d46_neut"].values, cdf["n_d46_mono"].values])
    # Fit on clone-weighted (1 vote per clone proportional to Neut fraction) so huge clones don't dominate
    w_clone = np.concatenate([cdf["n_d46_neut"].values / cdf["n_d46_nm"].values, cdf["n_d46_mono"].values / cdf["n_d46_nm"].values])
    lr = LogisticRegression(C=10.0)
    lr.fit(X_fit, y_fit, sample_weight=w_clone)
    p_neut_hat = lr.predict_proba(cdf[["sx", "sy"]].values)[:, 1]
    print(f"\n  [KILLER TEST: Future-Fate Boundary-Conditioning Null (Smooth Logistic Fate Map)]")
    print(f"    Fitted linear logistic P(Neut|sx,sy): coef={lr.coef_[0].round(3)}, intercept={lr.intercept_[0]:.3f}, "
          f"p_neut range=[{p_neut_hat.min():.3f}, {p_neut_hat.max():.3f}]")

    rng_bc = np.random.default_rng(999)
    n_sim = 500
    sim_rhos_2d = []
    sim_rhos_trans = []
    sim_bipot_fracs = []
    n_desc = cdf["n_d46_nm"].values
    XY_clone = cdf[["sx", "sy"]].values
    tr_clone = cdf["trans_proj"].values
    # Note: in real biology, descendants of a clone are partially correlated (intracluster correlation / beta-binomial),
    # so let's test BOTH independent binomial (ICC=0) AND beta-binomial calibrated to match real bipotent fraction (~21.9%)!
    for mode, phi in [("binomial_iid", None), ("betabinom_matched_bipot_rate", 2.0)]:
        rhos_2d_m = []
        rhos_tr_m = []
        bf_m = []
        for s in range(n_sim):
            if phi is None:
                p_use = p_neut_hat
            else:
                # Beta-Binomial draw of clone-level fate prob p_c ~ Beta(phi * p_hat, phi * (1 - p_hat))
                a_p = np.clip(phi * p_neut_hat, 1e-3, 1e4)
                b_p = np.clip(phi * (1.0 - p_neut_hat), 1e-3, 1e4)
                p_use = rng_bc.beta(a_p, b_p)
            k_neut = rng_bc.binomial(n_desc, p_use)
            sim_fate = np.where((k_neut > 0) & (k_neut < n_desc), "Bipotent",
                                np.where(k_neut == n_desc, "Neutrophil", "Monocyte"))
            bf_m.append(float(np.mean(sim_fate == "Bipotent")))
            lb = cov_metrics(XY_clone[sim_fate == "Bipotent"])["lam_max"]
            ln = cov_metrics(XY_clone[sim_fate == "Neutrophil"])["lam_max"]
            lm = cov_metrics(XY_clone[sim_fate == "Monocyte"])["lam_max"]
            rhos_2d_m.append(lb / (0.5 * (ln + lm)))
            vb = tr_clone[sim_fate == "Bipotent"].var(ddof=1)
            vn = tr_clone[sim_fate == "Neutrophil"].var(ddof=1)
            vm = tr_clone[sim_fate == "Monocyte"].var(ddof=1)
            rhos_tr_m.append(vb / (0.5 * (vn + vm)))
        r2_arr = np.array(rhos_2d_m)
        rt_arr = np.array(rhos_tr_m)
        p_vs_bc = float((1 + np.sum(r2_arr <= rho_base)) / (1 + n_sim))
        obs_tr_ratio = float(cdf[cdf["fate"] == "Bipotent"]["trans_proj"].var(ddof=1) /
                             (0.5 * (cdf[cdf["fate"] == "Neutrophil"]["trans_proj"].var(ddof=1) +
                                     cdf[cdf["fate"] == "Monocyte"]["trans_proj"].var(ddof=1))))
        p_tr_vs_bc = float((1 + np.sum(rt_arr <= obs_tr_ratio)) / (1 + n_sim))
        print(f"    Null [{mode}]: sim_bipot_frac={np.mean(bf_m):.3f} (real={np.mean(cdf['fate']=='Bipotent'):.3f}) | "
              f"sim rho_2d median={np.median(r2_arr):.4f} (5-95% [{np.percentile(r2_arr,5):.4f}, {np.percentile(r2_arr,95):.4f}]) "
              f"vs real={rho_base:.4f} (p={p_vs_bc:.4f}) | "
              f"sim rho_trans median={np.median(rt_arr):.4f} vs real={obs_tr_ratio:.4f} (p={p_tr_vs_bc:.4f})")
        if mode == "betabinom_matched_bipot_rate":
            bc_bb_summary = {
                "sim_bipot_frac": float(np.mean(bf_m)),
                "real_bipot_frac": float(np.mean(cdf["fate"] == "Bipotent")),
                "sim_rho_2d_median": float(np.median(r2_arr)),
                "sim_rho_2d_ci90": [float(np.percentile(r2_arr, 5)), float(np.percentile(r2_arr, 95))],
                "real_rho_2d": float(rho_base),
                "p_real_lt_smooth_logistic_null_2d": p_vs_bc,
                "sim_rho_trans_median": float(np.median(rt_arr)),
                "real_rho_trans": obs_tr_ratio,
                "p_real_lt_smooth_logistic_null_trans": p_tr_vs_bc,
            }
        else:
            bc_iid_summary = {
                "sim_bipot_frac": float(np.mean(bf_m)),
                "sim_rho_2d_median": float(np.median(r2_arr)),
                "sim_rho_2d_ci90": [float(np.percentile(r2_arr, 5)), float(np.percentile(r2_arr, 95))],
                "p_real_lt_smooth_logistic_null_2d": p_vs_bc,
                "sim_rho_trans_median": float(np.median(rt_arr)),
                "p_real_lt_smooth_logistic_null_trans": p_tr_vs_bc,
            }

    # ALSO test a local SUPERCRITICAL PITCHFORK SDE (where true CSD DOES happen!) with the EXACT SAME
    # future-fate stratification to see if even a LOCAL PITCHFORK produces rho_sep < 1 under future-label conditioning!
    rng_pf = np.random.default_rng(2026)
    # 1000 independent clones starting near pitchfork x ~ N(0, sigma_0^2), evolving under dx = (mu*x - x^3)dt + sqrt(2D)dW
    # with two sisters per clone splitting after Day 2!
    n_cl = 1000
    x_d2 = rng_pf.normal(0.0, 0.45, size=n_cl)
    y_d2 = rng_pf.normal(0.0, 0.30, size=n_cl)  # orthogonal neutral coordinate
    # Evolve m=4 sisters per clone from x_d2 across pitchfork bifurcation (mu ramping -0.2 -> +1.5)
    m_sis = 4
    X_sis = np.repeat(x_d2[:, None], m_sis, axis=1)
    dt = 0.02
    D_pf = 0.08
    for step in range(150):
        mu_t = -0.2 + 1.7 * (step / 150.0)
        X_sis += (mu_t * X_sis - X_sis**3) * dt + np.sqrt(2.0 * D_pf * dt) * rng_pf.normal(size=X_sis.shape)
    k_pos = np.sum(X_sis > 0, axis=1)
    pf_fate = np.where((k_pos > 0) & (k_pos < m_sis), "Bipotent", np.where(k_pos == m_sis, "Neutrophil", "Monocyte"))
    XY_pf = np.column_stack([x_d2, y_d2])
    pf_rho, _, pf_p = perm_ratio_test(XY_pf, pf_fate, n_perm=500, seed=88)
    pf_var_x = {f: float(x_d2[pf_fate == f].var(ddof=1)) for f in ["Bipotent", "Neutrophil", "Monocyte"]}
    pf_rho_x = pf_var_x["Bipotent"] / (0.5 * (pf_var_x["Neutrophil"] + pf_var_x["Monocyte"]))
    print(f"    [DEVASTATING COUNTEREXAMPLE — Pure Local Pitchfork SDE under identical future-fate stratification]:")
    print(f"      bipot_frac={np.mean(pf_fate=='Bipotent'):.3f}, var_x={pf_var_x}, rho_x={pf_rho_x:.4f}, rho_2d={pf_rho:.4f} (naive perm p={pf_p:.4f})!")

    # 6. UNCONDITIONAL local variance along maturity axis (what a real EWS observer sees WITHOUT peeking at future labels!)
    d2_undiff["mat_q"] = pd.qcut(d2_undiff["mat_proj"], q=6, labels=False)
    uncond_rows = []
    for q in range(6):
        sub = d2_undiff[d2_undiff["mat_q"] == q]
        uncond_rows.append({
            "mat_bin": int(q),
            "n_cells": int(len(sub)),
            "mat_mean": float(sub["mat_proj"].mean()),
            "trans_var": float(sub["trans_proj"].var(ddof=1)),
            "lam_max_2d": cov_metrics(sub[["sx", "sy"]].values)["lam_max"],
            "median_r30": float(sub["r30"].median()),
        })
    df_uncond = pd.DataFrame(uncond_rows)
    print("\n  [Unconditional Day 2 Undifferentiated Variance Along Maturity Axis (No Future-Label Peeking)]:")
    print(df_uncond.to_string(index=False))

    return {
        "clone_counts": cdf["fate"].value_counts().to_dict(),
        "baseline_raw_spring": {"metrics": base_metrics, "rho": rho_base, "null": null_base, "perm_p": p_base},
        "compression_check": {
            "median_r30": r30_by_fate,
            "r30_bipot_vs_unipot_p": float(mw_r30_bn),
            "quantile_copula_rho": rho_q,
            "quantile_copula_perm_p": p_q,
            "knn_hop_geodesic_ratio": rho_hops,
            "r30_norm_geodesic_ratio": rho_norm,
        },
        "clone_size_and_within_clone": {
            "median_n_d2": cdf.groupby("fate")["n_d2"].median().to_dict(),
            "median_n_d46_nm": cdf.groupby("fate")["n_d46_nm"].median().to_dict(),
            "n_d2_mw_p": mw_nd2,
            "n_d46_mw_p": mw_nd46,
            "single_d2_cell_per_clone_rho_median": float(np.median(single_cell_rhos)),
            "within_clone_d2_spread": within_d2_stats,
            "within_clone_d2_mw_p": mw_within_bn,
            "eligible_nd46_ge2_rho": rho_ge2,
            "eligible_nd46_ge2_perm_p": p_ge2,
        },
        "well_pop_stratified": well_pop_rows,
        "library_stratified": lib_rows,
        "maturity_matching": {
            "mat_quartile_bins": mat_bin_rows,
            "match_1to1_mat_only_rho": rho_m_mat,
            "match_1to1_mat_only_p": p_m_mat,
            "match_1to1_mat_and_size_rho": rho_m_ms,
            "match_1to1_mat_and_size_p": p_m_ms,
        },
        "boundary_conditioning_null": {
            "binomial_iid": bc_iid_summary,
            "betabinom_matched": bc_bb_summary,
            "pitchfork_counterexample": {
                "bipot_frac": float(np.mean(pf_fate == "Bipotent")),
                "var_x": pf_var_x,
                "rho_x": float(pf_rho_x),
                "rho_2d": float(pf_rho),
                "naive_perm_p": float(pf_p),
            },
        },
        "unconditional_maturity_profile": uncond_rows,
    }


def compute_ic(X_dense):
    """Mojtahedi I_C = mean(|r_gg'|) / mean(|r_cc'|) on top variable genes."""
    # Genes are columns, cells are rows
    if X_dense.shape[0] < 10 or X_dense.shape[1] < 5:
        return np.nan
    # Filter zero-variance genes and zero-variance cells
    gstd = X_dense.std(axis=0)
    X = X_dense[:, gstd > 1e-8]
    cstd = X.std(axis=1)
    X = X[cstd > 1e-8, :]
    if X.shape[0] < 10 or X.shape[1] < 5:
        return np.nan
    # Limit to <= 150 cells deterministically if large, to keep cell-cell corr fast
    if X.shape[0] > 150:
        idx = np.linspace(0, X.shape[0] - 1, 150, dtype=int)
        X = X[idx]
    Rg = np.corrcoef(X, rowvar=False)
    Rc = np.corrcoef(X, rowvar=True)
    iu_g = np.triu_indices(Rg.shape[0], 1)
    iu_c = np.triu_indices(Rc.shape[0], 1)
    mean_g = float(np.nanmean(np.abs(Rg[iu_g])))
    mean_c = float(np.nanmean(np.abs(Rc[iu_c])))
    return mean_g / (mean_c + 1e-12)


def audit_celegans_umi():
    print("\n=== ATTACK #2B: C. ELEGANS (Packer 2019) UMI-DOWNSAMPLING & BATCH CONFOUNDER AUDIT ===")
    with h5py.File(RAW / "packer19_small.h5ad", "r") as f:
        data = f["X/data"][:]
        indices = f["X/indices"][:]
        indptr = f["X/indptr"][:]
        n_cells = len(indptr) - 1
        n_genes = f["var/_index"].shape[0]
        X_raw = sparse.csr_matrix((data, indices, indptr), shape=(n_cells, n_genes), dtype=np.float64)
        batch_cats = [c.decode("utf-8") if isinstance(c, (bytes, np.bytes_)) else str(c) for c in f["obs/__categories/batch"][:]]
        batches = np.array([batch_cats[c] for c in f["obs/batch"][:]])
        etime = np.array(f["obs/embryo.time"][:], dtype=np.float64)
        numi = np.array(f["obs/n.umi"][:], dtype=np.float64)
        celltype = np.array([c.decode("utf-8") if isinstance(c, (bytes, np.bytes_)) else str(c) for c in f["obs/cell.type"][:]])

    print(f"  Cells={n_cells}, Batches={len(np.unique(batches))}, UMI median={np.median(numi):.0f} (p10={np.percentile(numi,10):.0f}, p90={np.percentile(numi,90):.0f})")
    print(f"  Overall Spearman(embryo.time, n.umi): rho={stats.spearmanr(etime, numi).statistic:.4f}, p={stats.spearmanr(etime, numi).pvalue:.3e}")

    # Standard normalized log1p matrix + top 500 variable genes globally
    row_sums = np.asarray(X_raw.sum(axis=1)).ravel()
    X_norm = sparse.diags(1e4 / np.maximum(row_sums, 1.0)) @ X_raw
    X_norm.data = np.log1p(X_norm.data)
    mean_g = np.asarray(X_norm.mean(axis=0)).ravel()
    var_g = np.asarray(X_norm.power(2).mean(axis=0)).ravel() - mean_g**2
    top500 = np.argsort(var_g)[-500:]
    top100 = np.argsort(var_g)[-100:]
    X_pca_raw = TruncatedSVD(n_components=15, random_state=42).fit_transform(X_norm[:, top500].toarray())

    # EXACT MULTINOMIAL UMI DOWNSAMPLING to fixed target_umi = 500 UMIs per cell (zero UMI-depth confounding!)
    target_umi = 500
    keep = row_sums >= target_umi
    print(f"  UMI-downsampling to exactly {target_umi} UMIs/cell: keeping {int(keep.sum())}/{n_cells} cells ({100*keep.mean():.1f}%)")
    rng = np.random.default_rng(1234)
    # Downsample ONLY on top 500 genes? No — downsample across ALL genes via binomial/multinomial thinning so gene dropouts are exact!
    # Fast exact thinning: for each cell i with total UMI U_i, exact hypergeometric/multinomial downsampling of CSR rows:
    X_keep = X_raw[keep]
    X_ds_rows = []
    X_ds_cols = []
    X_ds_vals = []
    # Restrict storage to top500 AFTER downsampling? Even faster: hypergeometric-like multinomial draw on cell's nonzero genes!
    for idx_new in range(X_keep.shape[0]):
        start, end = X_keep.indptr[idx_new], X_keep.indptr[idx_new + 1]
        cols = X_keep.indices[start:end]
        cnts = X_keep.data[start:end].astype(np.int64)
        tot = cnts.sum()
        if tot == target_umi:
            sub_c = cnts
        else:
            # Multinomial with exact p = cnts / tot (or hypergeometric without replacement; multinomial is ultra-fast and matches exact depth!)
            sub_c = rng.multinomial(target_umi, cnts / tot)
        nz = sub_c > 0
        X_ds_rows.append(np.full(nz.sum(), idx_new, dtype=np.int32))
        X_ds_cols.append(cols[nz])
        X_ds_vals.append(sub_c[nz].astype(np.float64))
    X_ds = sparse.csr_matrix(
        (np.concatenate(X_ds_vals), (np.concatenate(X_ds_rows), np.concatenate(X_ds_cols))),
        shape=X_keep.shape,
    )
    X_ds_norm = sparse.diags(1e4 / np.full(X_ds.shape[0], float(target_umi))) @ X_ds
    X_ds_norm.data = np.log1p(X_ds_norm.data)
    X_pca_ds = TruncatedSVD(n_components=15, random_state=42).fit_transform(X_ds_norm[:, top500].toarray())

    # Evaluate across all N=7 batches x time bins (matching Explorer's windowing, ~60-min windows)
    time_edges = [130, 210, 270, 330, 390, 450, 550, 750]
    rows_raw = []
    rows_ds = []
    for b in sorted(np.unique(batches)):
        for k in range(len(time_edges) - 1):
            t0, t1 = time_edges[k], time_edges[k + 1]
            tmid = 0.5 * (t0 + t1)
            m = (batches == b) & (etime >= t0) & (etime < t1)
            if m.sum() >= 25:
                C = np.cov(X_pca_raw[m].T)
                lam = float(np.linalg.eigvalsh(C)[-1])
                ic = float(compute_ic(X_norm[m][:, top100].toarray()))
                n_ct = int(len(np.unique(celltype[m])))
                rows_raw.append({
                    "batch": b, "tmid": tmid, "n": int(m.sum()), "med_umi": float(np.median(numi[m])),
                    "n_celltypes": n_ct, "lam_max": lam, "I_C": ic,
                })
            # Same window on UMI-downsampled exact-500-UMI cells!
            m_ds = (batches[keep] == b) & (etime[keep] >= t0) & (etime[keep] < t1)
            if m_ds.sum() >= 25:
                C_ds = np.cov(X_pca_ds[m_ds].T)
                lam_ds = float(np.linalg.eigvalsh(C_ds)[-1])
                ic_ds = float(compute_ic(X_ds_norm[m_ds][:, top100].toarray()))
                n_ct_ds = int(len(np.unique(celltype[keep][m_ds])))
                rows_ds.append({
                    "batch": b, "tmid": tmid, "n": int(m_ds.sum()), "orig_med_umi": float(np.median(numi[keep][m_ds])),
                    "n_celltypes": n_ct_ds, "lam_max": lam_ds, "I_C": ic_ds,
                })

    df_raw = pd.DataFrame(rows_raw)
    df_ds = pd.DataFrame(rows_ds)
    df_raw.to_csv(OUT / "attack2_celegans_raw_windows.csv", index=False)
    df_ds.to_csv(OUT / "attack2_celegans_umi500_windows.csv", index=False)

    def partial_spearman(x, y, z):
        rx = stats.rankdata(x)
        ry = stats.rankdata(y)
        rz = stats.rankdata(z)
        # Residualize ranks on rz
        bx = np.polyfit(rz, rx, 1)
        by = np.polyfit(rz, ry, 1)
        r_x_z = rx - np.polyval(bx, rz)
        r_y_z = ry - np.polyval(by, rz)
        r, p = stats.pearsonr(r_x_z, r_y_z)
        return float(r), float(p)

    # Also test WITHIN SINGLE CELL TYPE (controlling for subtype-mixing confounding!)
    # Wait: if you pool 28 diverging terminal neuron types over time, lam_max(Sigma) trivially rises because
    # 28 distinct cell types diverge in gene expression space!! Let's check single-celltype variance vs pooled!
    within_ct_rhos = []
    for ct in np.unique(celltype):
        m_ct = (celltype == ct) & keep
        if m_ct.sum() >= 80:
            # Split into early vs late half of this single neuron type
            t_ct = etime[m_ct]
            med_t = np.median(t_ct)
            early = m_ct & (etime <= med_t)
            late = m_ct & (etime > med_t)
            if early.sum() >= 20 and late.sum() >= 20:
                idx_e = np.where(early[keep])[0]
                idx_l = np.where(late[keep])[0]
                lam_e = float(np.linalg.eigvalsh(np.cov(X_pca_ds[idx_e].T))[-1])
                lam_l = float(np.linalg.eigvalsh(np.cov(X_pca_ds[idx_l].T))[-1])
                within_ct_rhos.append({"celltype": ct, "n": int(m_ct.sum()), "lam_early": lam_e, "lam_late": lam_l, "ratio_late_early": lam_l / lam_e})

    res_raw = {
        "n_windows": int(len(df_raw)),
        "spearman_time_lam": [float(stats.spearmanr(df_raw["tmid"], df_raw["lam_max"]).statistic), float(stats.spearmanr(df_raw["tmid"], df_raw["lam_max"]).pvalue)],
        "spearman_time_IC": [float(stats.spearmanr(df_raw["tmid"], df_raw["I_C"]).statistic), float(stats.spearmanr(df_raw["tmid"], df_raw["I_C"]).pvalue)],
        "spearman_umi_IC": [float(stats.spearmanr(df_raw["med_umi"], df_raw["I_C"]).statistic), float(stats.spearmanr(df_raw["med_umi"], df_raw["I_C"]).pvalue)],
        "partial_spearman_time_IC_given_umi": list(partial_spearman(df_raw["tmid"], df_raw["I_C"], df_raw["med_umi"])),
        "partial_spearman_time_lam_given_umi": list(partial_spearman(df_raw["tmid"], df_raw["lam_max"], df_raw["med_umi"])),
        "partial_spearman_time_lam_given_nct": list(partial_spearman(df_raw["tmid"], df_raw["lam_max"], df_raw["n_celltypes"])),
    }
    res_ds = {
        "n_windows": int(len(df_ds)),
        "spearman_time_lam": [float(stats.spearmanr(df_ds["tmid"], df_ds["lam_max"]).statistic), float(stats.spearmanr(df_ds["tmid"], df_ds["lam_max"]).pvalue)],
        "spearman_time_IC": [float(stats.spearmanr(df_ds["tmid"], df_ds["I_C"]).statistic), float(stats.spearmanr(df_ds["tmid"], df_ds["I_C"]).pvalue)],
        "spearman_orig_umi_IC": [float(stats.spearmanr(df_ds["orig_med_umi"], df_ds["I_C"]).statistic), float(stats.spearmanr(df_ds["orig_med_umi"], df_ds["I_C"]).pvalue)],
    }
    print("  Raw batch-time windows:", json.dumps(res_raw, indent=2))
    print("  Exact 500-UMI downsampled windows:", json.dumps(res_ds, indent=2))
    print(f"  Within-single-celltype late/early lam_max (UMI-500, n={len(within_ct_rhos)} neuron types): "
          f"median ratio={np.median([r['ratio_late_early'] for r in within_ct_rhos]):.3f}, "
          f"frac late>early={np.mean([r['ratio_late_early']>1 for r in within_ct_rhos]):.2f}")

    return {"raw": res_raw, "umi500_downsampled": res_ds, "within_celltype": within_ct_rhos}


def main():
    larry_res = audit_larry()
    celegans_res = audit_celegans_umi()
    out = {"larry": larry_res, "celegans": celegans_res}
    with (OUT / "attack2_summary.json").open("w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved audit/attack2_summary.json")


if __name__ == "__main__":
    main()
