#!/usr/bin/env python3
"""Generate 3 publication-quality multi-panel diagnostic figures in plots/ from saved CSV/JSON archives."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology/track_b_waddington_geometry")
DATA = BASE / "data"
PLOTS = BASE / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig1():
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.2))

    # Panel A: Exact anisotropy scaling law + Covariant Pullback collapse
    df1 = pd.read_csv(DATA / "engine1_metric_curl_sweep.csv")
    lin = df1[(df1["map_name"] == "anisotropic_linear") & (df1["D"] == 0.0)].sort_values("mean_kappa")
    nc_dw = df1[(df1["map_name"] == "nonconformal_shear") & (df1["landscape"] == "double_well") & (df1["D"] == 0.0) & (df1["omega"] == 0.0)].sort_values("mean_kappa")
    nc_tw = df1[(df1["map_name"] == "nonconformal_shear") & (df1["landscape"] == "triple_well") & (df1["D"] == 0.0) & (df1["omega"] == 0.0)].sort_values("mean_kappa")

    ax = axes[0, 0]
    k_grid = np.linspace(1.0, 16.5, 200)
    law_dw = (k_grid - 1.0) / np.sqrt(k_grid**2 + 12.6506 * k_grid + 1.0)
    ax.plot(k_grid, law_dw, "k-", lw=1.8, label=r"Exact Law $\frac{|\kappa-1|}{\sqrt{\kappa^2+R_H\kappa+1}}$ ($R^2=1.000$)")
    ax.scatter(lin["mean_kappa"], lin["eta_euc"], color="#d62728", s=45, zorder=5, label="Linear anisotropy (Euc)")
    ax.scatter(nc_dw["mean_kappa"], nc_dw["eta_euc"], color="#ff7f0e", marker="^", s=45, zorder=5, label="Curved shear double-well (Euc)")
    ax.scatter(nc_tw["mean_kappa"], nc_tw["eta_euc"], color="#9467bd", marker="s", s=40, zorder=5, label="Curved shear triple-well (Euc)")
    ax.plot(nc_dw["mean_kappa"], nc_dw["eta_cov_pullback"], "o--", color="#1f77b4", ms=5, label="Covariant Pullback (DB $\\to 0$)")
    ax.set_xlabel(r"Local Metric Anisotropy $\kappa(G) = \lambda_1/\lambda_2$")
    ax.set_ylabel(r"Curl Ratio $\eta = \|\nabla\times F\| / \|\nabla F\|_F$")
    ax.set_title("A. Closed-Form Phantom Curl Law & Covariant Collapse")
    ax.legend(frameon=False, loc="center right")

    # Panel B: Ito noise-linear residual (det pullback vs full covariant pullback)
    ax = axes[0, 1]
    sub_d = df1[(df1["map_name"] == "nonconformal_shear") & (df1["landscape"] == "double_well") & (df1["omega"] == 0.0) & (df1["param_val"] == 3.0)].sort_values("D")
    ax.plot(sub_d["D"], sub_d["eta_euc"], "o-", color="#d62728", lw=2, label=r"Naive Euclidean $\nabla\times\tilde{F}$")
    ax.plot(sub_d["D"], sub_d["eta_det_pullback"], "s-", color="#ff7f0e", lw=2, label=r"Det. Pullback $G^{-1}\tilde{F}$ ($R^2=0.9997 \propto D$)")
    ax.plot(sub_d["D"], sub_d["eta_cov_pullback"], "^-", color="#1f77b4", lw=2, label=r"Full Covariant $G^{-1}(\tilde{F}-D\,\mathrm{div}\,G)$")
    ax.set_xlabel(r"Stochastic Noise Amplitude $D$")
    ax.set_ylabel(r"Phantom Curl Ratio $\eta$ ($\omega = 0$)")
    ax.set_title("B. Noise-Linear Itô-Curvature Residual vs Full Pullback")
    ax.legend(frameon=False)

    # Panel C: Freidlin-Wentzell LAP Hysteresis (Euclidean vs Riemannian)
    ax = axes[1, 0]
    df_lap = pd.read_csv(DATA / "engine1_lap_hysteresis.csv")
    labels = ["Iso\n($\\omega=0$)", "Aniso 2x\n($\\omega=0$)", "Aniso 3.5x\n($\\omega=0$)", "Conf.\n($\\omega=0$)", "Shear 2.2\n($\\omega=0$)", "Shear 3.0\n($\\omega=0$)", "Iso\n($\\omega=1.2$)", "Shear\n($\\omega=1.2$)"]
    x = np.arange(len(df_lap))
    w = 0.36
    ax.bar(x - w / 2, df_lap["norm_area_euc"], width=w, color="#d62728", label="Euclidean LAP Area")
    ax.bar(x + w / 2, df_lap["norm_area_riem"], width=w, color="#1f77b4", label="Riemannian LAP Area")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(r"Normalized Loop Area $\mathcal{A}/\mathrm{chord}^2$")
    ax.set_title("C. Spurious Euclidean LAP Hysteresis vs Riemannian Metric")
    ax.legend(frameon=False, loc="upper left")

    # Panel D: Engine 2 Exact CME + OOD Negative-Binomial UMI Thinning
    ax = axes[1, 1]
    df_km = pd.read_csv(DATA / "engine2_cme_exact_km.csv")
    df_nb = pd.read_csv(DATA / "tier3_ood2_nb_umi_gillespie.csv")
    cats = ["DB CME\nraw", "DB CME\nlog1p", "DB CME\nlog1p+warp", "DB NB-UMI\n(r=3, p=0.2)", "Toggle NB-UMI\n(r=3, p=0.2)", "Osc NB-UMI\n(r=3, p=0.2)"]
    euc_vals = [
        df_km[(df_km["system"] == "detailed_balance_cme") & (df_km["mode"] == "raw_linear")]["eta_euc_exact_km"].values[0],
        df_km[(df_km["system"] == "detailed_balance_cme") & (df_km["mode"] == "log1p_only")]["eta_euc_exact_km"].values[0],
        df_km[(df_km["system"] == "detailed_balance_cme") & (df_km["mode"] == "log1p_plus_warp")]["eta_euc_exact_km"].values[0],
        df_nb[df_nb["system"] == "detailed_balance_cme"]["eta_euc"].median(),
        df_nb[df_nb["system"] == "biophysical_toggle_cme"]["eta_euc"].median(),
        df_nb[df_nb["system"] == "asymmetric_oscillator_cme"]["eta_euc"].median(),
    ]
    cov_vals = [
        df_km[(df_km["system"] == "detailed_balance_cme") & (df_km["mode"] == "raw_linear")]["eta_cov_exact_km"].values[0],
        df_km[(df_km["system"] == "detailed_balance_cme") & (df_km["mode"] == "log1p_only")]["eta_cov_exact_km"].values[0],
        df_km[(df_km["system"] == "detailed_balance_cme") & (df_km["mode"] == "log1p_plus_warp")]["eta_cov_exact_km"].values[0],
        df_nb[df_nb["system"] == "detailed_balance_cme"]["eta_cov"].median(),
        df_nb[df_nb["system"] == "biophysical_toggle_cme"]["eta_cov"].median(),
        df_nb[df_nb["system"] == "asymmetric_oscillator_cme"]["eta_cov"].median(),
    ]
    x = np.arange(len(cats))
    ax.bar(x - w / 2, euc_vals, width=w, color="#d62728", label="Euclidean Curl")
    ax.bar(x + w / 2, cov_vals, width=w, color="#1f77b4", label="Covariant Diffusion Pullback")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel(r"Curl Ratio $\eta$")
    ax.set_title("D. Discrete Gillespie CME: log1p & NB-UMI Thinning")
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(PLOTS / "fig1_phantom_curl_scaling_and_lap.png")
    plt.close(fig)


def make_fig2():
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.0))

    # Panel A: Pijuan-Sala 2019 (N=15 independent mouse embryos, PCA10 -> native X_umap)
    ax = axes[0, 0]
    df_ps = pd.read_csv(DATA / "empirical_pijuansala_samples_pca10.csv")
    for _, r in df_ps.iterrows():
        ax.plot([0, 1], [r["eta_umap_euc_trans"], r["eta_umap_cov_trans"]], "o-", color="#555555", alpha=0.55, lw=1.2)
    ax.scatter(np.zeros(len(df_ps)), df_ps["eta_umap_euc_trans"], color="#d62728", s=45, zorder=5, label="Native UMAP Euclidean")
    ax.scatter(np.ones(len(df_ps)), df_ps["eta_umap_cov_trans"], color="#1f77b4", s=45, zorder=5, label="Covariant Pullback")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Native UMAP\nEuclidean", "Native UMAP\nCovariant Pullback"])
    ax.set_ylabel(r"Developmental Flow Curl Ratio $\eta$")
    ax.set_title("A. Pijuan-Sala 2019 ($N=15$ Embryos, 15/15 drop, $p=3.1\\times 10^{-5}$)", fontsize=10)
    ax.set_xlim(-0.35, 1.35)

    # Panel B: Packer 2019 C. elegans (N=7 independent batches)
    ax = axes[0, 1]
    df_pk = pd.read_csv(DATA / "empirical_packer19_batch_curl.csv")
    embs = ["PCA_isometric", "Isomap", "Spectral_Laplacian"]
    x = np.arange(len(embs))
    w = 0.34
    e_med = [df_pk[df_pk["embedding"] == e]["eta_euc"].median() for e in embs]
    c_med = [df_pk[df_pk["embedding"] == e]["eta_cov"].median() for e in embs]
    ax.bar(x - w / 2, e_med, width=w, color="#d62728", alpha=0.85, label="Euclidean Curl")
    ax.bar(x + w / 2, c_med, width=w, color="#1f77b4", alpha=0.85, label="Covariant Pullback")
    for idx_e, e in enumerate(embs):
        sub = df_pk[df_pk["embedding"] == e]
        ax.scatter(np.full(len(sub), idx_e - w / 2), sub["eta_euc"], color="black", s=16, zorder=6)
        ax.scatter(np.full(len(sub), idx_e + w / 2), sub["eta_cov"], color="black", s=16, zorder=6)
    ax.set_xticks(x)
    ax.set_xticklabels(["PCA\n(Isometric)", "Isomap\n($\\kappa=1.5$)", "Spectral\n($\\kappa=24.3$)"])
    ax.set_ylabel(r"Batch-Level Curl Ratio $\eta$")
    ax.set_title("B. Packer 2019 C. elegans ($N=7$ Batches, 4.44x drop, $p=0.0078$)", fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.legend(frameon=False, loc="upper left")

    # Panel C: LARRY 2020 Clonal Hematopoiesis (K=8 disjoint clone folds)
    ax = axes[1, 0]
    df_lf = pd.read_csv(DATA / "empirical_larry_clonal_curl_folds.csv")
    lays = ["native_SPRING", "warped_SPRING_a2.5", "warped_SPRING_a3.5"]
    x = np.arange(len(lays))
    e_m = [df_lf[df_lf["layout"] == l]["eta_euc"].median() for l in lays]
    c_m = [df_lf[df_lf["layout"] == l]["eta_cov"].median() for l in lays]
    ax.bar(x - w / 2, e_m, width=w, color="#d62728", alpha=0.85, label="Euclidean Clonal Curl")
    ax.bar(x + w / 2, c_m, width=w, color="#1f77b4", alpha=0.85, label="Clonal Diffusion Pullback")
    for idx_l, l in enumerate(lays):
        sub = df_lf[df_lf["layout"] == l]
        ax.scatter(np.full(len(sub), idx_l - w / 2), sub["eta_euc"], color="black", s=16, zorder=6)
        ax.scatter(np.full(len(sub), idx_l + w / 2), sub["eta_cov"], color="black", s=16, zorder=6)
    ax.set_xticks(x)
    ax.set_xticklabels(["Native SPRING\n($\\kappa_D=2.0$)", "Warped SPRING\n($\\alpha=2.5$)", "Warped SPRING\n($\\alpha=3.5$)"])
    ax.set_ylabel(r"Clonal Drift Curl Ratio $\eta$")
    ax.set_title("C. LARRY 2020 Clonal Drift ($K=8$ Clone Folds, 8/8 drop, $p=0.0039$)", fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, loc="upper left")

    # Panel D: Tier-3 Sensitivity (k_nb and Boundary Erosion)
    ax = axes[1, 1]
    df_s = pd.read_csv(DATA / "tier3_ood4_empirical_sensitivity.csv")
    lbls = [f"{'PS19' if 'Pijuan' in r['dataset'] else 'PK19'}\nk={int(r['k_nb'])}, {int(r['interior_pct'])}%" for _, r in df_s.iterrows()]
    x = np.arange(len(df_s))
    ax.bar(x - w / 2, df_s["eta_euc"], width=w, color="#d62728", label="Euclidean")
    ax.bar(x + w / 2, df_s["eta_cov"], width=w, color="#1f77b4", label="Covariant Pullback")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.5)
    ax.set_ylabel(r"Curl Ratio $\eta$")
    ax.set_ylim(0, 1.15)
    ax.set_title("D. Tier-3 Probe Stability: $k$-NN & Boundary Erosion (All perm $p<0.01$)", fontsize=10)
    ax.legend(frameon=False, loc="upper left", ncol=2)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(PLOTS / "fig2_empirical_phantom_curl_3atlases.png")
    plt.close(fig)


def make_fig3():
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.0))

    # Panel A: Orthogonal Gillespie 3-Gene Flip vs Local Pitchfork
    ax = axes[0, 0]
    df_g = pd.read_csv(DATA / "engine3_gillespie_3gene_flip.csv")
    gm = df_g.groupby("mu")[["up_lam_max_cov", "up_ic_umi", "down_bc_trans", "clone_split_rate"]].median().reset_index()
    ax.plot(gm["mu"], gm["up_lam_max_cov"] / gm["up_lam_max_cov"].iloc[0], "o--", color="#1f77b4", lw=2, label=r"Upstream $\lambda_{\max}(\Sigma)$ (rel. — FLAT)")
    ax.plot(gm["mu"], gm["up_ic_umi"] / gm["up_ic_umi"].iloc[0], "s--", color="#2ca02c", lw=2, label=r"Upstream Mojtahedi $I_C$ (rel. — FLAT)")
    ax.plot(gm["mu"], gm["clone_split_rate"] * 2.0, "^-", color="#d62728", lw=2.3, label="Downstream Clonal Split ($2\\times$ rate)")
    ax.plot(gm["mu"], gm["down_bc_trans"], "d-", color="#ff7f0e", lw=2, label=r"Downstream Bimodality $BC_\perp$")
    ax.axvline(0.0, color="gray", ls=":", lw=1.2)
    ax.set_xlabel(r"Lateral Fate Morphogen Bias $\mu$")
    ax.set_ylabel("Normalized Metric / Divergence")
    ax.set_ylim(-0.04, 1.48)
    ax.set_title("A. Discrete Gillespie 3-Gene Global Flip: Local CSD Blindness")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.6)

    # Panel B: EWS-Fate Decoupling Index across 4 engines/topologies (ROC-AUC = 1.000)
    ax = axes[0, 1]
    df_dec = pd.read_csv(DATA / "engine3_ews_fate_decoupling.csv")
    order = ["local_fold", "local_pitchfork", "gillespie_3gene_heteroclinic_flip", "global_heteroclinic_flip"]
    names = ["Local\nFold", "Local\nPitchfork", "Gillespie 3-Gene\nGlobal Flip", "SDE Dual-Saddle\nGlobal Flip"]
    colors = ["#1f77b4", "#17becf", "#ff7f0e", "#d62728"]
    for i, (tp, col) in enumerate(zip(order, colors)):
        vals = df_dec[df_dec["topology"] == tp]["delta_ews_fate"].values
        ax.boxplot([vals], positions=[i], widths=0.45, patch_artist=True,
                   boxprops=dict(facecolor=col, alpha=0.55), medianprops=dict(color="black", lw=2))
        ax.scatter(np.full(len(vals), i) + np.random.default_rng(i).uniform(-0.08, 0.08, len(vals)), vals, color="black", s=16, zorder=5)
    ax.axhline(0.0, color="gray", ls="--", lw=1.2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel(r"EWS-Fate Decoupling Index $\Delta_{\mathrm{EWS\text{-}fate}}$")
    ax.set_title("B. Global Flip vs Local Bifurcation (ROC-AUC = 1.000, $p=7.7\\times 10^{-8}$)")

    # Panel C: Separatrix-Corridor Variance Inversion (SDE Boundary Sweep + Real LARRY LSK/LK)
    ax = axes[1, 0]
    df_sb = pd.read_csv(DATA / "tier3_separatrix_regime_boundary.csv")
    sbm = df_sb.groupby("y_start")[["rho_sep", "trans_var_ratio"]].median().reset_index()
    t3 = json.loads((DATA / "tier3_probe_summary.json").read_text())
    lp = t3["ood3_separatrix_inversion"]["LARRY_empirical_probe_b"]
    cats = ["SDE Funnel\n($y=-0.85$)", "SDE Corridor\n($y=-0.30$)", "SDE Saddle\n($y=+0.05$)", "LARRY ALL\n($n=718$)", "LARRY LSK\n($n=366$)", "LARRY LK\n($n=352$)"]
    vals_rho = [
        sbm.loc[sbm["y_start"] == -0.85, "rho_sep"].values[0],
        sbm.loc[sbm["y_start"] == -0.30, "rho_sep"].values[0],
        sbm.loc[sbm["y_start"] == 0.05, "rho_sep"].values[0],
        lp["ALL"]["rho_sep"],
        lp["LSK"]["rho_sep"],
        lp["LK"]["rho_sep"],
    ]
    bar_cols = ["#7f7f7f", "#ff7f0e", "#d62728", "#9467bd", "#1f77b4", "#2ca02c"]
    ax.bar(range(len(cats)), vals_rho, color=bar_cols, alpha=0.85, width=0.58)
    ax.axhline(1.0, color="black", ls="--", lw=1.4, label="Null / Local CSD Boundary ($\\rho_{\\mathrm{sep}}=1$)")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel(r"Separatrix Variance Ratio $\rho_{\mathrm{sep}} = \lambda_{\mathrm{bip}} / \bar{\lambda}_{\mathrm{uni}}$")
    ax.set_title("C. Separatrix-Corridor Variance Inversion (SDE Theory & Real LARRY)")
    ax.legend(frameon=False, loc="upper right", fontsize=8)

    # Panel D: Packer 2019 C. elegans Post-Commitment EWS Decoupling & UMI Confounding
    ax = axes[1, 1]
    pk = json.loads((DATA / "empirical_packer19_summary.json").read_text())
    tm = pd.DataFrame(pk["pillar2_lineage_ews"]["time_medians"])
    ax.plot(tm["time_mid"], tm["frac_committed"], "o-", color="#d62728", lw=2.3, label="Committed Neuron Fraction (jumps 210$\\to$300m)")
    ax.plot(tm["time_mid"], tm["lam_max_cov"] / tm["lam_max_cov"].max(), "s-", color="#1f77b4", lw=2, label=r"$\lambda_{\max}(\Sigma)$ (norm. — rises post-commit)")
    ax.plot(tm["time_mid"], tm["ic_mojtahedi"] / tm["ic_mojtahedi"].max(), "^-", color="#2ca02c", lw=2, label=r"Mojtahedi $I_C$ (norm. — UMI-confounded)")
    ax.plot(tm["time_mid"], tm["median_umi"] / tm["median_umi"].max(), "d--", color="#7f7f7f", lw=1.6, label=r"Median UMI Depth (drops $\rho=-0.36$)")
    ax.set_xlabel("Embryonic Time (minutes)")
    ax.set_ylabel("Normalized Trajectory Value")
    ax.set_title("D. C. elegans ($N=7$ Batches): Post-Commitment EWS & UMI Drift")
    ax.legend(frameon=False, loc="lower right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(PLOTS / "fig3_global_vs_local_ews_and_separatrix.png")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated 3 publication figures in plots/:")
    for p in sorted(PLOTS.glob("*.png")):
        print(" ", p.name, p.stat().st_size, "bytes")
