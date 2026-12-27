#!/usr/bin/env python3
"""
Red-Team Attack #3: Independent From-Scratch NEBD Dilution Artifact & Embryo-Level Pseudoreplication Audit
Target: CAND-006 (van Oostrom et al. Nov 2026 Dev. Cell single-cell tracking dataset)
Zero imports from Explorer scripts/. Directly reads raw_data/vanoostrom2026.zip.
"""

import os
import io
import re
import json
import zipfile
import numpy as np
import pandas as pd
from scipy import signal, stats

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

RAW_ZIP = "raw_data/vanoostrom2026.zip"
OUT_DIR = "audit"
os.makedirs(OUT_DIR, exist_ok=True)


def read_mastodon_csv_from_zip(zf, member_name):
    """Parse 3-row Mastodon CSV header cleanly."""
    with zf.open(member_name) as f:
        raw = f.read().decode("utf-8", errors="replace")
    lines = raw.splitlines()
    h0 = next(pd.read_csv(io.StringIO(lines[0]), header=None).itertuples(index=False, name=None))
    h1 = next(pd.read_csv(io.StringIO(lines[1]), header=None).itertuples(index=False, name=None))
    cols = []
    seen = {}
    for a, b in zip(h0, h1):
        sa = "" if pd.isna(a) else str(a).strip()
        sb = "" if pd.isna(b) else str(b).strip()
        name = f"{sa}__{sb}" if sb else sa
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cols.append(name)
    body = "\n".join(lines[3:])
    df = pd.read_csv(io.StringIO(body), names=cols, low_memory=False)
    return df


def extract_clock_phase_and_z(frames, vals, mask_frames=None, period_frames=14.0):
    """
    Compute detrended z-score and Hilbert phase on a cell track.
    If mask_frames is provided (set of frames to EXCLUDE, e.g. NEBD window [t_div-2, t_div+2]),
    linearly interpolate across masked frames ONLY for filtering or fit a local sinusoid BEFORE t_div!
    """
    order = np.argsort(frames)
    f = frames[order].astype(float)
    y = vals[order].astype(float)
    if len(f) < 10:
        return None
    # Regularize onto integer frame grid
    f0, f1 = int(f[0]), int(f[-1])
    grid = np.arange(f0, f1 + 1, dtype=float)
    yg = np.interp(grid, f, y)

    # Smooth linear/quadratic trend
    deg = 2 if len(grid) >= 25 else 1
    tr = np.polyval(np.polyfit(grid, yg, deg), grid)
    res = yg - tr
    sd = np.std(res)
    if sd < 1e-9:
        return None
    z = res / sd

    # Bandpass around segmentation clock period (6..30 frames; ~10 min/frame -> 60..300 min)
    if len(grid) >= 18:
        low = max(0.01, (1.0 / 35.0) * 2.0)
        high = min(0.90, (1.0 / 6.0) * 2.0)
        sos = signal.butter(2, [low, high], btype="bandpass", output="sos")
        y_bp = signal.sosfiltfilt(sos, res)
    else:
        y_bp = res
    analytic = signal.hilbert(y_bp)
    # Convention: peak = 0, descending = +pi/2, trough = +-pi, ascending = -pi/2
    phi = np.angle(analytic)
    return {"grid": grid, "y": yg, "z": z, "y_bp": y_bp, "phi": phi}


def circular_stats(angles):
    a = np.asarray(angles, float)
    a = a[np.isfinite(a)]
    n = len(a)
    if n == 0:
        return {"n": 0, "R": np.nan, "mean_rad": np.nan, "rayleigh_p": np.nan}
    z = np.mean(np.exp(1j * a))
    R = float(np.abs(z))
    ang = float(np.angle(z))
    # Exact/asymptotic Rayleigh p-value
    Z = n * R * R
    p = float(np.exp(-Z) * (1.0 + (2.0 * Z - Z * Z) / (4.0 * n) - (24.0 * Z - 132.0 * Z * Z + 76.0 * Z ** 3 - 9.0 * Z ** 4) / (288.0 * n * n)))
    p = max(0.0, min(1.0, p))
    return {"n": int(n), "R": R, "mean_rad": ang, "rayleigh_p": p}


def main():
    with zipfile.ZipFile(RAW_ZIP) as zf:
        members = [n for n in sorted(zf.namelist()) if n.endswith(".csv") and "__MACOSX" not in n]
        print(f"Found {len(members)} CSVs inside {RAW_ZIP}")

        fig2bc_files = [m for m in members if "2B,C" in m]
        fig2fg_files = [m for m in members if "2F,G" in m]
        fig7de_files = [m for m in members if "7D,E" in m]

        # =====================================================================
        # ATTACK 3A: FIG 2B,C — NEBD OPTICAL DILUTION KILL-TEST & EMBRYO N=3
        # =====================================================================
        print("\n" + "=" * 85)
        print("ATTACK 3A: NEBD OPTICAL DILUTION ARTIFACT KILL-TEST (Fig 2B,C Mouse Embryos, N=3)")
        print("=" * 85)

        div_events = []
        peri_mitotic_profiles = []
        embryo_level_summary = {}

        for mpath in fig2bc_files:
            ename = os.path.basename(mpath).replace(" tracks.csv", "")
            df = read_mastodon_csv_from_zip(zf, mpath)
            # Filter out non-cell landmark tracks ("anterior", "posterior")
            labels = df["Label"].astype(str)
            non_landmark = ~labels.str.lower().str.contains("anterior|posterior", regex=True)
            df = df[non_landmark].copy()

            # Ensure numeric
            for col in ["Spot frame", "Spot N links", "Spot track ID", "Spot intensity__Mean ch1",
                        "Spot intensity__Mean ch2", "Spot position__X", "Spot position__Y", "Spot position__Z"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            # Verify time spacing / clock period on non-dividing & all tracks
            # Identify mitotic frames: Spot N links == 3
            mit_rows = df[df["Spot N links"] == 3].copy()
            print(f"\n[{ename}] Total cell spots={len(df)}, unique tracks={df['Spot track ID'].nunique()}, "
                  f"N_links==3 spots={len(mit_rows)}")

            # Reconstruct mother-to-daughter continuous lineages per Spot track ID!
            # In Mastodon, a dividing lineage shares the same `Spot track ID`!
            # Mother frames have <= t_div (1 spot/frame); daughters have > t_div (2 spots/frame with labels Xa, Xb).
            emb_events = []
            for tid, tgrp in df.groupby("Spot track ID"):
                m_spots = tgrp[tgrp["Spot N links"] == 3]
                if len(m_spots) == 0:
                    continue
                for _, mrow in m_spots.iterrows():
                    t_div = int(mrow["Spot frame"])
                    mlabel = str(mrow["Label"]).strip()
                    # Gather mother segment (frames <= t_div, matching mother label or single spot/frame before t_div)
                    pre = tgrp[tgrp["Spot frame"] <= t_div].copy()
                    # If multiple branches earlier in same track, pick spots with same label or nearest spatial chain
                    pre_same = pre[pre["Label"].astype(str).str.strip() == mlabel]
                    if len(pre_same) < 5:
                        # Fallback: deduplicate by frame choosing nearest to division position
                        pre_same = pre.sort_values("Spot frame").groupby("Spot frame").first().reset_index()

                    # Gather daughter segments (frames > t_div)
                    post = tgrp[tgrp["Spot frame"] > t_div].copy()
                    # Group daughters by label (e.g., Xa, Xb)
                    d_labels = [lb for lb in post["Label"].astype(str).str.strip().unique() if lb != mlabel]
                    # Pick daughter with longest post-division track to form full mother+daughter trace
                    best_d = None
                    if len(d_labels) > 0:
                        best_lb = max(d_labels, key=lambda lb: len(post[post["Label"].astype(str).str.strip() == lb]))
                        best_d = post[post["Label"].astype(str).str.strip() == best_lb]
                    else:
                        best_d = post.groupby("Spot frame").first().reset_index()

                    full_seg = pd.concat([pre_same, best_d], ignore_index=True).sort_values("Spot frame")
                    full_seg = full_seg.drop_duplicates(subset=["Spot frame"])

                    frames = full_seg["Spot frame"].to_numpy(float)
                    ch1 = full_seg["Spot intensity__Mean ch1"].to_numpy(float)
                    ch2 = full_seg["Spot intensity__Mean ch2"].to_numpy(float)
                    ratio = ch1 / np.maximum(ch2, 1e-6)

                    # Need interior division (at least 6 frames before and 4 frames after for full trace)
                    n_pre = int(np.sum(frames < t_div))
                    n_post = int(np.sum(frames > t_div))
                    if n_pre < 6 or n_post < 3:
                        continue

                    # Full-trace Hilbert phase & z-score (INCLUDES division frame t_div -> Explorer method!)
                    res_full = extract_clock_phase_and_z(frames, ch1)
                    res_ch2 = extract_clock_phase_and_z(frames, ch2)
                    res_rat = extract_clock_phase_and_z(frames, ratio)
                    if res_full is None or res_ch2 is None:
                        continue

                    grid = res_full["grid"]
                    idx_div = int(np.argmin(np.abs(grid - t_div)))

                    # Record peri-mitotic trajectory offsets dt in [-6, ..., +4]
                    prof = {"embryo": ename, "track_id": int(tid), "label": mlabel, "t_div": t_div}
                    for dt in range(-6, 5):
                        j = idx_div + dt
                        if 0 <= j < len(grid):
                            prof[f"ch1_z_{dt:+d}"] = float(res_full["z"][j])
                            prof[f"ch2_z_{dt:+d}"] = float(res_ch2["z"][j])
                            prof[f"rat_z_{dt:+d}"] = float(res_rat["z"][j]) if res_rat else np.nan
                            prof[f"ch1_raw_{dt:+d}"] = float(res_full["y"][j])
                            prof[f"ch2_raw_{dt:+d}"] = float(res_ch2["y"][j])
                            prof[f"phi_{dt:+d}"] = float(res_full["phi"][j])
                        else:
                            prof[f"ch1_z_{dt:+d}"] = np.nan
                            prof[f"ch2_z_{dt:+d}"] = np.nan
                            prof[f"rat_z_{dt:+d}"] = np.nan
                            prof[f"ch1_raw_{dt:+d}"] = np.nan
                            prof[f"ch2_raw_{dt:+d}"] = np.nan
                            prof[f"phi_{dt:+d}"] = np.nan
                    peri_mitotic_profiles.append(prof)

                    # NOW DO THE KILL-SHOT NEBD MASKING TEST!!
                    # Method A: Full-trace Hilbert phase AT t_div (unmasked — includes NEBD!)
                    phi_unmasked_0 = float(res_full["phi"][idx_div])
                    z_unmasked_0 = float(res_full["z"][idx_div])

                    # Method B: NEBD-MASKED linear interpolation across [t_div-2, t_div+2] BEFORE filtering/Hilbert!
                    ch1_masked = res_full["y"].copy()
                    nebd_mask = (grid >= t_div - 2) & (grid <= t_div + 2)
                    keep = ~nebd_mask
                    if np.sum(keep) >= 12:
                        ch1_interp = np.interp(grid, grid[keep], ch1_masked[keep])
                        res_masked = extract_clock_phase_and_z(grid, ch1_interp)
                        phi_masked_0 = float(res_masked["phi"][idx_div]) if res_masked else np.nan
                        z_masked_0 = float(res_masked["z"][idx_div]) if res_masked else np.nan
                    else:
                        phi_masked_0 = z_masked_0 = np.nan

                    # Method C: STRICT PRE-NEBD EXTRAPOLATION using ONLY frames <= t_div - 3!
                    # Estimate cell's oscillation phase from pre-NEBD frames (fit sinusoid / Hilbert on frames <= t_div-3)
                    # and propagate forward by (3 frames) * omega_embryo!
                    pre_only_mask = frames <= (t_div - 3)
                    phi_extrap_0 = np.nan
                    if np.sum(pre_only_mask) >= 10:
                        f_pre = frames[pre_only_mask]
                        y_pre = ch1[pre_only_mask]
                        # Fit linear trend + sinusoid at embryo clock period (find best period in 10..20 frames or fixed 14)
                        # Better: use empirical median period of this track/embryo (~14 frames -> check directly!)
                        res_pre = extract_clock_phase_and_z(f_pre, y_pre)
                        if res_pre is not None and len(res_pre["grid"]) >= 8:
                            # Use unwrapped phase slope over pre-NEBD frames (excluding last 1 edge frame -> at t_div-4)
                            pu = np.unwrap(res_pre["phi"])
                            g_pre = res_pre["grid"]
                            # Robust median instantaneous frequency (rad/frame)
                            dphi = np.diff(pu)
                            om = float(np.clip(np.median(dphi), 2 * np.pi / 22.0, 2 * np.pi / 8.0))
                            # Reference at t_div - 4 (away from Hilbert edge!)
                            ref_idx = max(0, len(g_pre) - 2)
                            dt_ext = t_div - g_pre[ref_idx]
                            phi_extrap_0 = float(np.angle(np.exp(1j * (res_pre["phi"][ref_idx] + om * dt_ext))))

                    # Method D: STRICT PRE-NEBD SINUSOIDAL LEAST-SQUARES FIT on frames <= t_div - 3!
                    # (ZERO Hilbert edge effect AND ZERO post-mitotic / NEBD data!)
                    phi_sin_extrap_0 = np.nan
                    if np.sum(pre_only_mask) >= 8:
                        f_pre = frames[pre_only_mask]
                        y_pre = ch1[pre_only_mask]
                        # Grid search frequency over T in [10, 20] frames (100-200 min) for each cell
                        best_sse = np.inf
                        best_phi0 = np.nan
                        for T_cand in np.linspace(11.0, 18.0, 29):
                            w = 2.0 * np.pi / T_cand
                            t_rel = f_pre - t_div  # negative values <= -3
                            X = np.column_stack([np.ones_like(t_rel), t_rel, np.cos(w * t_rel), np.sin(w * t_rel)])
                            beta, _, _, _ = np.linalg.lstsq(X, y_pre, rcond=None)
                            sse = float(np.sum((y_pre - X @ beta) ** 2))
                            if sse < best_sse:
                                best_sse = sse
                                # At t_rel = 0: cos_coef * cos(0) + sin_coef * sin(0) = A cos(phi0)
                                # y(t) ~ A cos(w*t_rel + phi0) = A cos(phi0) cos(w*t_rel) - A sin(phi0) sin(w*t_rel)
                                c_coef, s_coef = beta[2], beta[3]
                                best_phi0 = float(np.arctan2(-s_coef, c_coef))
                        phi_sin_extrap_0 = best_phi0

                    ev = {
                        "embryo": ename, "track_id": int(tid), "label": mlabel, "t_div": t_div,
                        "n_pre": n_pre, "n_post": n_post,
                        "ch1_z_m4": prof["ch1_z_-4"], "ch1_z_m3": prof["ch1_z_-3"],
                        "ch1_z_m2": prof["ch1_z_-2"], "ch1_z_m1": prof["ch1_z_-1"],
                        "ch1_z_0": z_unmasked_0, "ch1_z_p1": prof["ch1_z_+1"], "ch1_z_p2": prof["ch1_z_+2"],
                        "ch2_z_m3": prof["ch2_z_-3"], "ch2_z_0": prof["ch2_z_+0"], "ch2_z_p1": prof["ch2_z_+1"],
                        "rat_z_m3": prof["rat_z_-3"], "rat_z_0": prof["rat_z_+0"],
                        "phi_unmasked_0": phi_unmasked_0,
                        "phi_masked_0": phi_masked_0,
                        "z_masked_0": z_masked_0,
                        "phi_extrap_0": phi_extrap_0,
                        "phi_sin_extrap_0": phi_sin_extrap_0,
                        "phi_m3": prof["phi_-3"],
                        "phi_m2": prof["phi_-2"],
                    }
                    div_events.append(ev)
                    emb_events.append(ev)

            df_e = pd.DataFrame(emb_events)
            embryo_level_summary[ename] = {
                "n_div": int(len(df_e)),
                "unmasked": circular_stats(df_e["phi_unmasked_0"]),
                "nebd_masked": circular_stats(df_e["phi_masked_0"]),
                "pre_hilb_extrap": circular_stats(df_e["phi_extrap_0"]),
                "pre_sin_extrap": circular_stats(df_e["phi_sin_extrap_0"]),
                "med_ch1_z_0": float(df_e["ch1_z_0"].median()),
                "med_ch2_z_0": float(df_e["ch2_z_0"].median()),
                "med_ch1_z_m3": float(df_e["ch1_z_m3"].median()),
                "med_z_masked_0": float(df_e["z_masked_0"].median()),
            }

        df_div = pd.DataFrame(div_events)
        df_prof = pd.DataFrame(peri_mitotic_profiles)
        df_div.to_csv(os.path.join(OUT_DIR, "attack3_vanoostrom_nebd_audit.csv"), index=False)

        print(f"\nTotal audited interior mitotic divisions across N=3 mouse embryos: n = {len(df_div)}")
        print("\n--- PERI-MITOTIC INTENSITY PROFILE (ch1=Clock reporter, ch2=H2B nuclear chromatin!) ---")
        print(f"{'dt (frames)':>11s} | {'ch1_z med':>10s} {'ch1_z p':>10s} | {'ch2_z med':>10s} {'ch2_z p':>10s} | {'(ch1/ch2)_z':>11s} | {'ch1 raw ratio':>13s}")
        print("-" * 88)
        profile_summary = {}
        # Reference baseline at dt = -4..-3
        ref_ch1 = np.nanmedian(df_prof[["ch1_raw_-5", "ch1_raw_-4", "ch1_raw_-3"]].to_numpy(), axis=1)
        for dt in range(-5, 5):
            c1 = df_prof[f"ch1_z_{dt:+d}"].dropna()
            c2 = df_prof[f"ch2_z_{dt:+d}"].dropna()
            rt = df_prof[f"rat_z_{dt:+d}"].dropna()
            raw_ratio = df_prof[f"ch1_raw_{dt:+d}"].to_numpy() / np.maximum(ref_ch1, 1e-6)
            raw_ratio = raw_ratio[np.isfinite(raw_ratio)]
            p1 = float(stats.wilcoxon(c1).pvalue) if len(c1) >= 6 else np.nan
            p2 = float(stats.wilcoxon(c2).pvalue) if len(c2) >= 6 else np.nan
            profile_summary[f"dt_{dt:+d}"] = {
                "n": int(len(c1)), "ch1_z_med": float(c1.median()), "ch1_z_p": p1,
                "ch2_z_med": float(c2.median()), "ch2_z_p": p2,
                "rat_z_med": float(rt.median()), "ch1_raw_rel_pre": float(np.median(raw_ratio))
            }
            print(f"{dt:+11d} | {c1.median():+10.4f} {p1:10.4g} | {c2.median():+10.4f} {p2:10.4g} | {rt.median():+11.4f} | {np.median(raw_ratio):13.4f}")

        print("\n--- PHASE-LOCKING COMPARISON: UNMASKED vs NEBD-MASKED vs STRICT PRE-NEBD EXTRAPOLATION ---")
        phase_methods = {}
        for col, desc in [
            ("phi_unmasked_0", "Unmasked full trace (Explorer method — INCLUDES NEBD frames!)"),
            ("phi_masked_0", "NEBD-masked [t_div-2..+2] interpolated before Hilbert"),
            ("phi_extrap_0", "Strict Pre-NEBD (<= t_div-3) Hilbert forward extrapolation"),
            ("phi_sin_extrap_0", "Strict Pre-NEBD (<= t_div-3) sinusoid LSQ forward extrapolation"),
        ]:
            cs_pool = circular_stats(df_div[col])
            # Embryo-level vectors (N=3 independent biological replicates!)
            emb_means = []
            emb_strs = []
            for en in sorted(df_div["embryo"].unique()):
                sub = df_div[df_div["embryo"] == en][col].dropna()
                ce = circular_stats(sub)
                emb_means.append(ce["mean_rad"])
                emb_strs.append(f"{en}:R={ce['R']:.2f},ang={ce['mean_rad']:+.2f}(p={ce['rayleigh_p']:.2g})")
            cs_emb = circular_stats(emb_means)
            # Exact N=3 embryo-level Rayleigh p-value (Monte Carlo n=100,000 for exact small-N!)
            rng = np.random.default_rng(77)
            rand_ang = rng.uniform(-np.pi, np.pi, size=(100000, len(emb_means)))
            rand_R = np.abs(np.mean(np.exp(1j * rand_ang), axis=1))
            p_emb_exact = float((np.sum(rand_R >= cs_emb["R"]) + 1) / 100001)
            phase_methods[col] = {
                "pooled": cs_pool,
                "embryo_level_N3": {**cs_emb, "exact_N3_rayleigh_p": p_emb_exact},
                "per_embryo": emb_strs,
            }
            print(f"  {col:18s}: POOLED n={cs_pool['n']:2d} R={cs_pool['R']:.3f} ang={cs_pool['mean_rad']:+.2f} (Rayleigh p={cs_pool['rayleigh_p']:.4g}) | "
                  f"EMBRYO-LEVEL N=3 R={cs_emb['R']:.3f} (exact p={p_emb_exact:.4f})")
            print(f"      Per-embryo: {' | '.join(emb_strs)}")

        # Compare z_unmasked_0 vs z_masked_0!
        zm_u = df_div["ch1_z_0"].dropna()
        zm_m = df_div["z_masked_0"].dropna()
        print(f"\n  Clock z-score AT t_div: Unmasked med={zm_u.median():+.4f} (Wilcoxon p={stats.wilcoxon(zm_u).pvalue:.4g}) "
              f"vs NEBD-Masked med={zm_m.median():+.4f} (Wilcoxon p={stats.wilcoxon(zm_m).pvalue:.4g})")
        # Difference between t_div and t_div - 3 (did intensity drop suddenly right at mitosis?)
        diff_nebd = (df_div["ch1_z_0"] - df_div["ch1_z_m3"]).dropna()
        print(f"  Sudden drop ch1_z(0) - ch1_z(-3): med={diff_nebd.median():+.4f} (Wilcoxon p={stats.wilcoxon(diff_nebd).pvalue:.4g})")
        diff_h2b = (df_div["ch2_z_0"] - df_div["ch2_z_m3"]).dropna()
        print(f"  H2B chromatin spike ch2_z(0) - ch2_z(-3): med={diff_h2b.median():+.4f} (Wilcoxon p={stats.wilcoxon(diff_h2b).pvalue:.4g})")

        # =====================================================================
        # ATTACK 3B: FIG 2F,G (MOUSE G1-S) & FIG 7D,E (HUMAN AXIOLOIDS) AUDIT
        # =====================================================================
        print("\n" + "=" * 85)
        print("ATTACK 3B: MOUSE Fig 2F,G & HUMAN AXIOLOIDS Fig 7D,E (G1-S PHASE LOCKING & CHANNELS)")
        print("=" * 85)

        def audit_g1s_cohort(file_list, clock_col, fucci_col, label_name):
            g1s_phases = []
            per_sample = []
            for mpath in file_list:
                sname = os.path.basename(mpath).replace(".csv", "")
                df = read_mastodon_csv_from_zip(zf, mpath)
                df = df[~df["Label"].astype(str).str.lower().str.contains("anterior|posterior", regex=True)].copy()
                for c in ["Spot frame", "Spot track ID", clock_col, fucci_col]:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                samp_phis = []
                for tid, grp in df.groupby("Spot track ID"):
                    grp = grp.sort_values("Spot frame").drop_duplicates("Spot frame")
                    if len(grp) < 15:
                        continue
                    fr = grp["Spot frame"].to_numpy(float)
                    clk = grp[clock_col].to_numpy(float)
                    fuc = grp[fucci_col].to_numpy(float)
                    # Detect sharpest Cdt1 drop (G1->S degradation): maximum negative derivative of smoothed FUCCI
                    fuc_sm = np.convolve(np.pad(fuc, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
                    dfuc = np.diff(fuc_sm)
                    if np.std(fuc_sm) < 1e-6:
                        continue
                    drop_idx = int(np.argmin(dfuc))
                    # Require meaningful step drop (> 0.5 SD) and interior frame
                    if drop_idx < 3 or drop_idx > len(fr) - 4:
                        continue
                    if (fuc_sm[max(0, drop_idx - 2)] - fuc_sm[min(len(fr) - 1, drop_idx + 2)]) < 0.75 * np.std(fuc_sm):
                        continue
                    res_c = extract_clock_phase_and_z(fr, clk)
                    if res_c is None:
                        continue
                    j = int(np.argmin(np.abs(res_c["grid"] - fr[drop_idx])))
                    phi_g1s = float(res_c["phi"][j])
                    samp_phis.append(phi_g1s)
                    g1s_phases.append(phi_g1s)
                cs = circular_stats(samp_phis)
                per_sample.append({"sample": sname, **cs})
            cs_all = circular_stats(g1s_phases)
            print(f"  {label_name}: samples={len(per_sample)}, total G1-S events={cs_all['n']}, "
                  f"pooled R={cs_all['R']:.3f} (Rayleigh p={cs_all['rayleigh_p']:.4g})")
            return {"pooled": cs_all, "per_sample": per_sample}

        m_g1s = audit_g1s_cohort(fig2fg_files, "Spot intensity__Mean ch1", "Spot intensity__Mean ch3", "Mouse Fig 2F,G (ch1=Clock, ch3=FUCCI)")
        h_g1s = audit_g1s_cohort(fig7de_files, "Spot intensity__Mean ch3", "Spot intensity__Mean ch1", "Human Axioloids Fig 7D,E (ch3=HES7, ch1=FUCCI)")

        out = {
            "n_divisions_fig2bc": int(len(df_div)),
            "embryo_level_summary": embryo_level_summary,
            "peri_mitotic_profile": profile_summary,
            "phase_methods": phase_methods,
            "z_unmasked_med": float(zm_u.median()),
            "z_unmasked_p": float(stats.wilcoxon(zm_u).pvalue),
            "z_masked_med": float(zm_m.median()),
            "z_masked_p": float(stats.wilcoxon(zm_m).pvalue),
            "ch1_drop_0_vs_m3_med": float(diff_nebd.median()),
            "ch1_drop_0_vs_m3_p": float(stats.wilcoxon(diff_nebd).pvalue),
            "h2b_spike_0_vs_m3_med": float(diff_h2b.median()),
            "h2b_spike_0_vs_m3_p": float(stats.wilcoxon(diff_h2b).pvalue),
            "mouse_g1s": m_g1s,
            "human_axioloid_g1s": h_g1s,
        }
        with open(os.path.join(OUT_DIR, "attack3_vanoostrom_summary.json"), "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved Attack #3 audit results to {OUT_DIR}/attack3_vanoostrom_summary.json")


if __name__ == "__main__":
    main()
