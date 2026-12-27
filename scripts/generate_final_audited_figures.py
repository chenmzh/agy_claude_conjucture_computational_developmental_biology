#!/usr/bin/env python3
"""
Generate publication-grade 4-panel audited summary figures (300 DPI PNG + SVG)
for Track A (Segmentation Clock) and Track B (Waddington Landscape Geometry),
strictly driven by verified Zero-Trust Red-Team Audit outputs on disk.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BASE = Path("/home/antigravity/chenmzh/agy_claude_conjucture_computational_developmental_biology")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PAL = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "grey": "#6E7781",
    "dark": "#1F2328",
    "light_grey": "#E6EDF3",
}


def build_track_a_figure() -> None:
    ta = BASE / "track_a_segmentation_clock"
    out_dir = ta / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    cat = json.loads((ta / "campaign/conjecture_catalog.json").read_text())
    a1_dates = pd.read_csv(ta / "audit/attack1_sanchez_paired_dates.csv")
    a1b = json.loads((ta / "audit/attack1b_sanchez_forensics.json").read_text())
    a3_nebd = pd.read_csv(ta / "audit/attack3_vanoostrom_nebd_audit.csv")
    a4 = json.loads((ta / "audit/attack4_sims_summary.json").read_text())
    a4e = json.loads((ta / "audit/attack4e_stats_polish.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.08, wspace=0.27, hspace=0.36)
    fig.suptitle(
        "Track A: Vertebrate Segmentation Clock — Audited Conjectures & Red-Team Falsifications",
        fontsize=13, fontweight="bold", y=0.965, color=PAL["dark"]
    )

    # ── Panel A: Funnel + NEBD Kill-Shot Inset ──────────────────────────────
    ax = axes[0, 0]
    fs = cat["funnel_summary"]
    stages = ["Raw\nLeads", "Deduped\nCandidates", "Promoted\n(CONJ)", "Calibration\n(CAL)", "Falsified\n(REJ)"]
    vals = [
        fs["raw_leads"],
        fs["unique_candidates"],
        fs["promoted_conjectures"],
        fs["calibration_rediscoveries"],
        fs["rejected_leads"],
    ]
    colors = [PAL["grey"], PAL["sky"], PAL["green"], PAL["blue"], PAL["vermilion"]]
    bars = ax.bar(stages, vals, color=colors, width=0.58, edgecolor=PAL["dark"], linewidth=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, str(v), ha="center", va="bottom",
                fontweight="bold", fontsize=9.5, color=PAL["dark"])
    ax.set_ylim(0, 14.8)
    ax.set_ylabel("Count")
    ax.set_title("A. 5-Gate Funnel & Red-Team Specificity")
    ax.text(
        0.68, 0.88,
        "Rejected by Red-Team:\n"
        "• REJ-001 (Webb): SavGol 2.46× over-split\n"
        "• REJ-002 (Mitosis): 1D clonal lockstep\n"
        "• REJ-003 (DevCell): NEBD optical dip (-1.13 SD)",
        transform=ax.transAxes, fontsize=7.6, va="top", ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor=PAL["vermilion"], lw=0.8)
    )

    # ── Panel B: CONJ-001 Sanchez 2022 Paired Dates & Spatial Decomposition ──
    ax = axes[0, 1]
    ax.axhline(1.0, color=PAL["grey"], ls="--", lw=1.0, zorder=1)
    ax.scatter(
        a1_dates["T_drive"], a1_dates["ratio_rel_late"],
        s=48, color=PAL["blue"], alpha=0.85, edgecolor="white", lw=0.6,
        label="2D spreadout RelLate (N=28 dates)"
    )
    # Period medians
    meds = a1_dates.groupby("T_drive")["ratio_rel_late"].median().reset_index()
    ax.plot(meds["T_drive"], meds["ratio_rel_late"], color=PAL["dark"], lw=1.8, marker="D", ms=4.5,
            label="Date median")

    ax.set_xlabel("Driving Period $T_{\\mathrm{drive}}$ (min)")
    ax.set_ylabel("DAPT / CTRL Amplitude Ratio (RelLate = STD / mean)")
    ax.set_title("B. CONJ-001 (NOVEL): Detuning Amplitude Asymmetry")
    ax.set_ylim(0.15, max(a1_dates["ratio_rel_late"].max() * 1.15, 4.2))
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)
    ax.text(
        0.97, 0.05,
        "Paired-date $\\rho=+0.545$, $q=0.0041$\n"
        "2D Global vs centerROI: >86% wave-flattening\n"
        "3D intactPSM tails: 8/8 dates >1 (1.43×, $p=0.0078$)\n"
        "Duty-cycle kill-test: 10D 350m vs 2D 120m = 2.32×",
        transform=ax.transAxes, fontsize=7.5, va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0F7FF", edgecolor=PAL["blue"], lw=0.8)
    )

    # ── Panel C: CONJ-002 Unified M_delay Collapse + Mutual Cancellation ───────
    ax = axes[1, 0]
    cancel_dict = a4["attack4c_cand003_cancellation"]
    xs, ys, cs, markers = [], [], [], []
    for k, entry in cancel_dict.items():
        q_val, a_val = entry["q"], entry["alpha"]
        for tk, reg in entry["regimes"].items():
            xs.append(reg["M_delay"])
            ys.append(reg["R_glob"])
            if abs(q_val + a_val) < 1e-6 and (abs(q_val) > 0):
                cs.append(PAL["green"])
                markers.append("*")
            elif abs(q_val) < 1e-6 and abs(a_val) < 1e-6:
                cs.append(PAL["dark"])
                markers.append("o")
            elif q_val + a_val > 0:
                cs.append(PAL["vermilion"])
                markers.append("^")
            else:
                cs.append(PAL["blue"])
                markers.append("s")

    for x, y, c, m in zip(xs, ys, cs, markers):
        sz = 110 if m == "*" else 48
        ax.scatter(x, y, c=c, marker=m, s=sz, edgecolor="white", lw=0.5, zorder=3)

    ax.axvline(0.0, color=PAL["grey"], ls="--", lw=1.0)
    ax.set_xlabel("Dimensionless Margin $\\mathcal{M}_{\\mathrm{delay}} = \\cos(\\Omega\\tau + \\arctan(q+\\alpha))$")
    ax.set_ylabel("Global Synchrony $R_{\\mathrm{glob}}$ (2D 12×12)")
    ax.set_title("C. CONJ-002 (PARTIAL_EXT): Delay Collapse & Cancellation")
    ax.set_ylim(-0.05, 1.08)
    legend_handles = [
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=PAL["vermilion"], ms=7, label="$q+\\alpha > 0$ (compressed)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=PAL["blue"], ms=6.5, label="$q+\\alpha < 0$ (extended)"),
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor=PAL["green"], ms=10, label="Cancellation $q+\\alpha=0$"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PAL["dark"], ms=6.5, label="Baseline $(0,0)$"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.9)
    ax.text(
        0.03, 0.94,
        "32 regimes: $\\rho = +0.974$, $q = 6.1\\times 10^{-20}$\n"
        "At $\\tau=0.22$: $(+0.6,0)\\to 0.016$, $(0,+0.6)\\to 0.011$\n"
        "vs. $(+0.6,-0.6)\\to 0.992$, $(-0.6,+0.6)\\to 0.988$",
        transform=ax.transAxes, fontsize=7.6, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F2FBF7", edgecolor=PAL["green"], lw=0.8)
    )

    # ── Panel D: CONJ-003 Off-Lattice 2D Brownian ReKu Rescue vs Noise ───────
    ax = axes[1, 1]
    p_abm = a4e["cand004_polish"]["PhaseABM"]
    p_sl = a4e["cand004_polish"]["StuartLandau"]
    groups = ["Kuramoto\n(Phase)", "ReKu\n(Phase)", "2×ReKu\n(Phase)", "Kuramoto\n(SL)", "ReKu\n(SL)", "2×ReKu\n(SL)"]
    static_m = [
        p_abm["kuramoto"]["static_mean"], p_abm["reku"]["static_mean"], p_abm["reku2x"]["static_mean"],
        p_sl["kuramoto"]["static_mean"], p_sl["reku"]["static_mean"], p_sl["reku2x"]["static_mean"],
    ]
    static_s = [
        p_abm["kuramoto"]["static_sd"], p_abm["reku"]["static_sd"], p_abm["reku2x"]["static_sd"],
        p_sl["kuramoto"]["static_sd"], p_sl["reku"]["static_sd"], p_sl["reku2x"]["static_sd"],
    ]
    mob_m = [
        p_abm["kuramoto"]["mobile_mean"], p_abm["reku"]["mobile_mean"], p_abm["reku2x"]["mobile_mean"],
        p_sl["kuramoto"]["mobile_mean"], p_sl["reku"]["mobile_mean"], p_sl["reku2x"]["mobile_mean"],
    ]
    mob_s = [
        p_abm["kuramoto"]["mobile_sd"], p_abm["reku"]["mobile_sd"], p_abm["reku2x"]["mobile_sd"],
        p_sl["kuramoto"]["mobile_sd"], p_sl["reku"]["mobile_sd"], p_sl["reku2x"]["mobile_sd"],
    ]
    x = np.arange(len(groups))
    w = 0.36
    ax.bar(x - w / 2, static_m, w, yerr=static_s, capsize=3, color=PAL["orange"], edgecolor=PAL["dark"],
           lw=0.6, label="Static ($D_{\\mathrm{cell}}=0$)", alpha=0.9)
    ax.bar(x + w / 2, mob_m, w, yerr=mob_s, capsize=3, color=PAL["blue"], edgecolor=PAL["dark"],
           lw=0.6, label="Mobile Brownian ($D_{\\mathrm{cell}}=1.5$)", alpha=0.9)
    ax.axvline(2.5, color=PAL["grey"], ls=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.0)
    ax.set_ylim(0, 1.34)
    ax.set_ylabel("Global Synchrony $R_{\\mathrm{glob}}$ ($\\tau=0.08$, $n=10$ seeds)")
    ax.set_title("D. CONJ-003 (NOVEL): Off-Lattice ReKu Dead-Zone Rescue")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
    ax.text(
        0.50, 0.96,
        "DiD Rescue (ReKu − Kuramoto): +0.311 (Phase, $q=0.0033$) | +0.302 (SL) | +0.294 (2×ReKu)\n"
        "Noise-only ($D=0, \\sigma_\\theta\\in[0.05,0.6]$) fails: static ReKu peaks at 0.348 (Phase) / 0.581 (SL)",
        transform=ax.transAxes, fontsize=7.3, va="top", ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFBF0", edgecolor=PAL["orange"], lw=0.8)
    )

    png_path = out_dir / "track_a_audited_landscape.png"
    svg_path = out_dir / "track_a_audited_landscape.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)
    print(f"[SAVED] {png_path} & {svg_path}")


def build_track_b_figure() -> None:
    tb = BASE / "track_b_waddington_geometry"
    out_dir = tb / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)

    cat = json.loads((tb / "campaign/conjecture_catalog.json").read_text())
    b1c = json.loads((tb / "audit/attack1c_summary.json").read_text())
    b3 = json.loads((tb / "audit/attack3_summary.json").read_text())
    df_traps = pd.read_csv(tb / "audit/attack3_bifurcation_traps.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.08, wspace=0.27, hspace=0.36)
    fig.suptitle(
        "Track B: Single-Cell Waddington Landscapes — Audited Conjectures & Red-Team Falsifications",
        fontsize=13, fontweight="bold", y=0.965, color=PAL["dark"]
    )

    # ── Panel A: Funnel & Falsification Accountability ──────────────────────
    ax = axes[0, 0]
    fs = cat["funnel_summary"]
    stages = ["Raw\nLeads", "Deduped\nCandidates", "Promoted\n(CONJ)", "Calibration\n(CAL)", "Falsified\n(REJ)"]
    vals = [
        fs["raw_leads"],
        fs["unique_candidates"],
        fs["promoted_conjectures"],
        fs["calibration_rediscoveries"],
        fs["rejected_leads"],
    ]
    colors = [PAL["grey"], PAL["sky"], PAL["green"], PAL["blue"], PAL["vermilion"]]
    bars = ax.bar(stages, vals, color=colors, width=0.58, edgecolor=PAL["dark"], linewidth=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, str(v), ha="center", va="bottom",
                fontweight="bold", fontsize=9.5, color=PAL["dark"])
    ax.set_ylim(0, 15.8)
    ax.set_ylabel("Count")
    ax.set_title("A. 5-Gate Funnel & Red-Team Specificity")
    ax.text(
        0.69, 0.90,
        "Rejected / Hardened by Red-Team:\n"
        "• REJ-001 (log1p UMI): NS under real capture ($p\\geq 0.23$)\n"
        "• REJ-002 (LARRY inv): Maturity-matched $p=0.244$,\n"
        "  kNN-hop ratio=1.026, logistic null $p=0.197$\n"
        "• CONJ-003 fixed $1/\\sqrt{\\kappa}$ denominator bug",
        transform=ax.transAxes, fontsize=7.2, va="top", ha="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF5F5", edgecolor=PAL["vermilion"], lw=0.8)
    )

    # ── Panel B: CONJ-001/002/003 Exact Phantom Curl & Covariant Fix ────────
    ax = axes[0, 1]
    lin = b3["cand001_002_008"]["cand001_linear"]
    kappas_lin = [r["kappa"] for r in lin]
    eta_num = [r["eta_num"] for r in lin]
    eta_th = [r["eta_theory"] for r in lin]

    dt = b1c["denom_theorem"]
    k_dt = [r["kappa"] for r in dt]
    rot_naive = [r["rot_om1_pb_naive"] for r in dt]
    rot_riem = [r["rot_om1_pb_riem"] for r in dt]

    ax.plot(kappas_lin, eta_th, color=PAL["vermilion"], lw=2.0, label="CONJ-001 Exact Theory ($\\Omega=0$ phantom)")
    ax.scatter(kappas_lin, eta_num, color=PAL["vermilion"], s=36, zorder=4, edgecolor="white", lw=0.5)
    ax.plot(k_dt, rot_naive, color=PAL["orange"], lw=1.8, ls="--", marker="s", ms=5,
            label="Naive $\\eta_{\\mathrm{Euc}}(\\omega)$ on true $\\Omega=1$ (92.3% crush)")
    ax.plot(k_dt, rot_riem, color=PAL["green"], lw=2.2, marker="o", ms=5.5,
            label="CONJ-003 $\\eta_{\\mathrm{Riem}}(\\omega_{\\mathrm{cov}})$ (100% retained)")
    ax.set_xscale("log")
    ax.set_xlabel("Metric Condition Number $\\kappa(G)$ (log scale)")
    ax.set_ylabel("Curl Ratio $\\eta$")
    ax.set_title("B. CONJ-001/002/003: Phantom Curl & Covariant Fix")
    ax.set_ylim(-0.04, 1.06)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.25), frameon=True, facecolor="white", framealpha=0.94, fontsize=7.3)
    ax.text(
        0.03, 0.96,
        "CONJ-002: Even conformal $\\kappa\\equiv 1$ gives\n"
        "  $\\eta_{\\mathrm{Euc}}=0.25$–$0.49$ (EPR $>25,000\\times$)\n"
        "LARRY real clones (8/8 folds): $0.886\\to 0.688$\n"
        "  beats $\\pi/2$-swap ($p=0.0039$) & shuffle ($p=0.001$)",
        transform=ax.transAxes, fontsize=7.3, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F2FBF7", edgecolor=PAL["green"], lw=0.8)
    )

    # ── Panel C: CONJ-004 Spurious Euclidean LAP Hysteresis Loops ───────────
    ax = axes[1, 0]
    lap = b3["cand004_lap"]
    rows_pick = []
    for r in lap:
        if r["warp"] == "isometric" and r["omega"] == 0.0:
            rows_pick.append(("Isometric\n$\\omega=0$", r["area_euc"], r["area_riem"]))
        elif r["warp"] == "linear_stretch" and r["omega"] == 0.0 and r["N"] == 80 and r["T"] == 6.0:
            rows_pick.append(("Stretch $\\alpha=3$\n$\\omega=0$ (N=80)", r["area_euc"], r["area_riem"]))
        elif r["warp"] == "linear_stretch" and r["omega"] == 0.0 and r["N"] == 40 and r["T"] == 12.0:
            rows_pick.append(("Stretch $\\alpha=3$\n$\\omega=0$ (T=12)", r["area_euc"], r["area_riem"]))
        elif r["warp"] == "ood_nonlinear_warp" and r["omega"] == 0.0 and r["N"] == 80:
            rows_pick.append(("OOD Nonlinear\n$\\omega=0$ (N=80)", r["area_euc"], r["area_riem"]))
        elif r["warp"] == "curved_shear" and r["omega"] > 0.5:
            rows_pick.append(("True Non-Eq\n$\\omega=1.2$", r["area_euc"], r["area_riem"]))

    labels_c = [p[0] for p in rows_pick]
    euc_vals = [max(p[1], 1e-5) for p in rows_pick]
    riem_vals = [max(p[2], 1e-5) for p in rows_pick]
    x = np.arange(len(labels_c))
    w = 0.36
    ax.bar(x - w / 2, euc_vals, w, color=PAL["vermilion"], edgecolor=PAL["dark"], lw=0.6,
           label="Euclidean LAP $\\mathcal{S}_{\\mathrm{Euc}}$")
    ax.bar(x + w / 2, riem_vals, w, color=PAL["blue"], edgecolor=PAL["dark"], lw=0.6,
           label="Riemannian LAP $\\mathcal{S}_{G}$")
    ax.axhline(0.0084, color=PAL["green"], ls="--", lw=1.4, label="Stochastic Reactive TPE ($\\omega=0$: 0.0084)")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 22.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_c, fontsize=7.5)
    ax.set_ylabel("Forward–Reverse Loop Area (log scale)")
    ax.set_title("C. CONJ-004 (NOVEL): Phantom LAP Hysteresis Loops")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3)
    ax.text(
        0.98, 0.96,
        "Reversible $\\omega=0$: 3,719× (N=80) / 1,431× (OOD)\n"
        "Euclidean LAP is 16.3× above reactive TPE\n"
        "True $\\omega=1.2$ preserved 100% (0.464)",
        transform=ax.transAxes, fontsize=7.2, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0F7FF", edgecolor=PAL["blue"], lw=0.8)
    )

    # ── Panel D: CONJ-005 Global Heteroclinic Flip vs Traps ─────────────────
    ax = axes[1, 1]
    topo_order = [
        ("local_fold", "Local\nFold", PAL["blue"]),
        ("local_pitchfork", "Local\nPitchfork", PAL["sky"]),
        ("TRAP_saddle_node_ghost", "Trap:\nSN Ghost", PAL["orange"]),
        ("TRAP_ghost_plus_downstream_toggle", "Trap: Ghost\n+Toggle", PAL["purple"]),
        ("global_flip", "Global Flip\n(SDE)", PAL["green"]),
        ("gillespie_3gene_flip", "Global Flip\n(Gillespie)", PAL["vermilion"]),
    ]
    data_groups = []
    tick_labels = []
    box_colors = []
    for key, lbl, col in topo_order:
        sub = df_traps[df_traps["topo"] == key]["delta_logratio"].dropna().values
        if len(sub) > 0:
            data_groups.append(sub)
            tick_labels.append(lbl)
            box_colors.append(col)

    bp = ax.boxplot(data_groups, patch_artist=True, widths=0.52,
                    medianprops=dict(color=PAL["dark"], lw=1.8),
                    whiskerprops=dict(color=PAL["dark"], lw=0.9),
                    capprops=dict(color=PAL["dark"], lw=0.9))
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
        patch.set_edgecolor(PAL["dark"])
        patch.set_linewidth(0.8)
    for i, vals_i in enumerate(data_groups, start=1):
        jitter = np.linspace(-0.12, 0.12, len(vals_i))
        ax.scatter(np.full_like(vals_i, i) + jitter, vals_i, s=16, color=PAL["dark"], alpha=0.65, zorder=4)

    ax.axhline(0.0, color=PAL["dark"], ls="--", lw=1.1)
    ax.axvline(4.5, color=PAL["grey"], ls=":", lw=1.1)
    ax.set_xticks(range(1, len(tick_labels) + 1))
    ax.set_xticklabels(tick_labels, fontsize=7.8)
    ax.set_ylabel("EWS–Fate Decoupling $\\Delta_{\\mathrm{EWS\\text{-}fate}}$")
    ax.set_title("D. CONJ-005 (NOVEL): Global Flip vs. Local / Ghost Traps")
    ax.text(
        0.03, 0.95,
        "Parameter-free separation across all 6 classes:\n"
        "ROC-AUC = 1.0000 ($p = 2.0\\times 10^{-7}$, $q = 2.0\\times 10^{-6}$)\n"
        "Beats Ghost + 50/50 Toggle trap ($\\Delta = -3.37$ vs $+2.49$)\n"
        "2× dt convergence shift: 0.134%",
        transform=ax.transAxes, fontsize=7.5, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F2FBF7", edgecolor=PAL["green"], lw=0.8)
    )

    png_path = out_dir / "track_b_audited_landscape.png"
    svg_path = out_dir / "track_b_audited_landscape.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)
    print(f"[SAVED] {png_path} & {svg_path}")


if __name__ == "__main__":
    build_track_a_figure()
    build_track_b_figure()
