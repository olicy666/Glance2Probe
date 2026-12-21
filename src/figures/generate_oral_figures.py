"""Generate ICML 2026 Oral-caliber figures (Fig 1-4) modeled on RodriNet (ICLR 2026 Oral),
SuperMimic (CoRL 2026), ReferSplat (ICML 2025 Oral), and SE(3)-DP (ICML 2025).

Design discipline:
- Times/STIX serif typography matching LaTeX body
- Low-saturation 4-hue semantic palette + cool slate grays on pure white
- Zero heavy outer borders, zero black bar outlines, zero boxed legends (frameon=False)
- Real white-studio Isaac Lab 3D renders + real TCP point cloud + real empirical traces
"""
from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, Polygon
from PIL import Image


def r1(x: float) -> str:
    return str(Decimal(str(round(float(x), 4))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.2,
    "axes.titlesize": 9.8,
    "axes.titleweight": "normal",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#64748B",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "text.color": "#1E293B",
    "axes.labelcolor": "#1E293B",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Unified low-saturation Oral semantic palette
C_NAVY  = "#2B5B84"  # PointNet++ (TCP-3D) / Geometry-Guided
C_TEAL  = "#2A8C7D"  # Decoupled Late Fusion / Open-Loop / Safe
C_TERRA = "#C45A3B"  # DINOv2-L / Blind contrast / Elastic risk
C_OCHRE = "#C88A2E"  # Hinged Doors / Unload window
C_SLATE = "#64748B"  # Secondary reference
C_LGRAY = "#94A3B8"  # Muted baselines
C_INK   = "#1E293B"  # Primary dark ink
C_SUB   = "#475569"  # Secondary ink
C_GRID  = "#EEF2F6"  # Whisper-light horizontal rules
C_RULE  = "#CBD5E1"  # Hairline dividers

DATA_ROOT  = Path("/Users/nahida/phd资料汇编/phys_spatial_reasoning/paper_v2/scripts/active_b1")
STUDIO_DIR = Path("/Users/nahida/.gemini/antigravity/brain/bae07333-54e1-45c4-ab51-17e0e719cc36/scratch/studio_renders")
OUT_DIR    = Path("/Users/nahida/phd资料汇编/phys_spatial_reasoning/paper_v3/figures")
QA_DIR     = Path("/Users/nahida/.gemini/antigravity/brain/bae07333-54e1-45c4-ab51-17e0e719cc36/scratch/fig_qa_oral")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QA_DIR.mkdir(parents=True, exist_ok=True)


def panel_title(ax, letter: str, text: str, pad: float = 7):
    ax.set_title(rf"$\mathbf{{({letter})}}$ {text}", loc="left", pad=pad, fontsize=9.8, color=C_INK)


def save_fig(fig, stem: str):
    for ext in ("pdf", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    fig.savefig(QA_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    plt.close(fig)
    print(f"Saved Oral figure: {stem}.pdf / .svg / QA .png")


# ==============================================================================
# FIGURE 2 — Matched Core: When Does Geometry Improve Identification?
# ==============================================================================
def make_fig2():
    bal = json.loads((DATA_ROOT / "results_b1_1_v4_2/v4_2_balanced_summary.json").read_text())
    did = json.loads((DATA_ROOT / "results_b1_1_v4_2/v4_2_paired_did_ci.json").read_text())

    budgets = ["B_Tight_450ms", "B_Main_650ms", "B_Mid_900ms", "B_Loose_1400ms"]
    x = np.arange(len(budgets))

    fig, axes = plt.subplots(1, 3, figsize=(9.8, 2.85), gridspec_kw={"width_ratios": [1.14, 1.02, 1.04]})
    fig.subplots_adjust(left=0.062, right=0.985, top=0.86, bottom=0.20, wspace=0.30)

    # --- (a) Coverage DiD vs. budget ---
    ax = axes[0]
    sp_m  = [did[b]["same_planner_DiD_pp"][0] for b in budgets]
    sp_lo = [did[b]["same_planner_DiD_pp"][0] - did[b]["same_planner_DiD_pp"][1] for b in budgets]
    sp_hi = [did[b]["same_planner_DiD_pp"][2] - did[b]["same_planner_DiD_pp"][0] for b in budgets]

    bb_m  = [did[b]["val_best_blind_DiD_pp"][0] for b in budgets]
    bb_lo = [did[b]["val_best_blind_DiD_pp"][0] - did[b]["val_best_blind_DiD_pp"][1] for b in budgets]
    bb_hi = [did[b]["val_best_blind_DiD_pp"][2] - did[b]["val_best_blind_DiD_pp"][0] for b in budgets]

    # Subtle highlight band on our primary 650 ms budget (SuperMimic Fig. 4 style)
    ax.axvspan(0.72, 1.28, color="#F1F5F9", zorder=0)
    ax.axhline(0.0, color=C_SLATE, linestyle="--", linewidth=0.75, zorder=1)

    ax.errorbar(x - 0.08, bb_m, yerr=[bb_lo, bb_hi], fmt="o-", color=C_NAVY, linewidth=1.7, markersize=5.2,
                capsize=2.4, elinewidth=0.95, capthick=0.85, label="Best-blind contrast", zorder=4)
    # Plot Same-Planner line + solid markers for 650/900/1400, hollow marker for 450 ms (CI crosses 0!)
    ax.plot(x + 0.08, sp_m, linestyle="--", color=C_TERRA, linewidth=1.45, zorder=3)
    ax.errorbar(x[1:] + 0.08, sp_m[1:], yerr=[sp_lo[1:], sp_hi[1:]], fmt="s", color=C_TERRA, markersize=4.6,
                capsize=2.4, elinewidth=0.95, capthick=0.85, label="Same-planner contrast", zorder=4)
    ax.errorbar([x[0] + 0.08], [sp_m[0]], yerr=[[sp_lo[0]], [sp_hi[0]]], fmt="s", color=C_TERRA,
                markerfacecolor="white", markeredgewidth=1.35, markersize=5.2,
                capsize=2.4, elinewidth=0.95, capthick=0.85, zorder=5)

    for xi, v, eh in zip(x, bb_m, bb_hi):
        ax.text(xi - 0.08 if xi == 0 else xi, v + eh + 1.0, f"+{r1(v)}", fontsize=7.9,
                color=C_NAVY, ha="center", va="bottom")
    ax.text(0.16, -4.1, "+1.7 (CI crosses 0)", fontsize=7.4, color=C_TERRA, style="italic", ha="left", va="center")

    ax.set_xticks(x)
    ax.set_xticklabels(["450 ms\n7.5 N·s", "650 ms\n10.5 N·s", "900 ms\n14.5 N·s", "1400 ms\n22.0 N·s"], fontsize=7.8)
    ax.set_xlim(-0.45, 3.45)
    ax.set_ylim(-6.2, 23.0)
    ax.set_yticks([-5, 0, 5, 10, 15, 20])
    ax.set_ylabel("Coverage DiD (pp, 95% CI)")
    panel_title(ax, "a", "Coverage DiD vs. budget")
    ax.grid(axis="y", color=C_GRID, linewidth=0.55, zorder=0)
    ax.legend(loc="upper right", frameon=False, handlelength=1.6, labelspacing=0.25, fontsize=7.8)

    # --- (b) Motion-diversity effect ---
    ax = axes[1]
    b_sub = ["B_Main_650ms", "B_Mid_900ms", "B_Loose_1400ms"]
    xs = np.arange(len(b_sub))
    w = 0.30
    ov   = [did[b]["same_planner_DiD_pp"][0] for b in b_sub]
    ov_e = np.array([[did[b]["same_planner_DiD_pp"][0] - did[b]["same_planner_DiD_pp"][1],
                      did[b]["same_planner_DiD_pp"][2] - did[b]["same_planner_DiD_pp"][0]] for b in b_sub]).T
    hd   = [did[b]["hinged_same_planner_DiD_pp"][0] for b in b_sub]
    hd_e = np.array([[did[b]["hinged_same_planner_DiD_pp"][0] - did[b]["hinged_same_planner_DiD_pp"][1],
                      did[b]["hinged_same_planner_DiD_pp"][2] - did[b]["hinged_same_planner_DiD_pp"][0]] for b in b_sub]).T

    b1 = ax.bar(xs - 0.17, ov, width=w, color=C_NAVY, edgecolor="none", alpha=0.90,
                yerr=ov_e, capsize=2.3, error_kw=dict(lw=0.85, ecolor=C_INK, capthick=0.8), label="All 5 families", zorder=3)
    b2 = ax.bar(xs + 0.17, hd, width=w, color=C_OCHRE, edgecolor="none", alpha=0.90,
                yerr=hd_e, capsize=2.3, error_kw=dict(lw=0.85, ecolor=C_INK, capthick=0.8), label="Hinged doors", zorder=3)

    for r, v, eh in zip(b1, ov, ov_e[1]):
        ax.text(r.get_x() + r.get_width()/2, v + eh + 1.1, f"+{r1(v)}", ha="center", va="bottom", fontsize=7.8, color=C_NAVY)
    for r, v, eh in zip(b2, hd, hd_e[1]):
        ax.text(r.get_x() + r.get_width()/2, v + eh + 1.1, f"+{r1(v)}", ha="center", va="bottom", fontsize=7.8, color="#8F5E10")

    ax.set_xticks(xs)
    ax.set_xticklabels(["650 ms", "900 ms", "1400 ms"], fontsize=8.3)
    ax.set_ylim(0, 41.0)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_ylabel("Same-planner DiD (pp)")
    panel_title(ax, "b", "Motion-diversity effect")
    ax.grid(axis="y", color=C_GRID, linewidth=0.55, zorder=0)
    ax.legend(loc="upper right", frameon=False, handlelength=1.2, labelspacing=0.25, fontsize=7.8)

    # --- (c) Geometry vs. adaptation (650 ms Balanced) — honest dot-and-CI lollipop plot! ---
    ax = axes[2]
    r650 = bal["budgets"]["B_Main_650ms"]["results"]
    keys_c = [
        ("Geo_Shuffled_Plan",   "Shuffled\ngeom.",   C_LGRAY),
        ("Blind_Emp_Plan",      "Empirical\nblind",  C_TERRA),
        ("Geo_Opt_NonAdaptive", "Geom.\nopen-loop",  C_TEAL),
        ("Geo_Plan_2Step",      "Geom.\nadaptive",   C_NAVY),
    ]
    cx = np.arange(len(keys_c))
    vals_c = [100.0 * r650[k]["success"] for k, _, _ in keys_c]
    err_c  = np.array([[100.0 * (r650[k]["success"] - r650[k]["ci95_slot_clustered"][0]),
                        100.0 * (r650[k]["ci95_slot_clustered"][1] - r650[k]["success"])] for k, _, _ in keys_c]).T

    for xi, v, el, eh, (_, _, col) in zip(cx, vals_c, err_c[0], err_c[1], keys_c):
        ax.vlines(xi, 52.0, v, color=col, linewidth=2.0, alpha=0.32, zorder=2)
        ax.errorbar([xi], [v], yerr=[[el], [eh]], fmt="o", color=col, markersize=6.6,
                    capsize=2.6, elinewidth=1.1, capthick=0.9, zorder=4)
        ax.text(xi, v + eh + 1.4, f"{r1(v)}%", ha="center", va="bottom", fontsize=8.0,
                fontweight="bold" if xi == 3 else "normal", color=col if xi >= 1 else C_SUB)

    # Hairline brackets for +1.0 pp (Adaptation) and +27.8 pp (Geometry)
    ax.plot([2.0, 2.0, 3.0, 3.0], [100.8, 102.2, 102.2, 100.8], color=C_TEAL, lw=0.85)
    ax.text(2.5, 102.9, "+1.0 pp (adapt.)", ha="center", va="bottom", fontsize=7.5, color=C_TEAL)

    ax.plot([1.0, 1.0, 3.0, 3.0], [109.2, 110.8, 110.8, 109.2], color=C_NAVY, lw=0.95)
    ax.text(2.0, 111.5, "+27.8 pp (geometry)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_NAVY)

    ax.set_xticks(cx)
    ax.set_xticklabels([lbl for _, lbl, _ in keys_c], fontsize=7.8)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(52, 119.5)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_ylabel("Safe identification (%)")
    panel_title(ax, "c", "Geometry vs. adaptation (650 ms)")
    ax.grid(axis="y", color=C_GRID, linewidth=0.55, zorder=0)

    save_fig(fig, "fig2_core_did")


# ==============================================================================
# FIGURE 3 — Vision Shift & Decoupled Late Fusion
# ==============================================================================
def make_fig3():
    p3 = json.loads((DATA_ROOT / "results_vision_full_d/vision_full_d_analysis_3seeds.json").read_text())
    seeds = ["2026", "2027", "2028"]
    agg = p3["multiseed_aggregate"]["B_Main_650ms"]["models"]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.15), gridspec_kw={"width_ratios": [1.22, 1.48, 0.96]})
    fig.subplots_adjust(left=0.058, right=0.985, top=0.87, bottom=0.18, wspace=0.44)

    # --- (a) ID -> OOD slopegraph (focal-only color discipline!) ---
    ax = axes[0]
    slope_models = [
        ("Oracle_Geo",       "Oracle",            C_SLATE, "--", 1.25, 0.85,  0.28, False),
        ("rgbd_late_fusion", "Glance2Probe-Fuse", C_TEAL,  "-",  2.15, 1.00,  0.34, True),
        ("pointnet2_xyz",    "Glance2Probe-3D",   C_NAVY,  "-",  2.15, 1.00, -0.46, True),
        ("dinov2_rgb",       "DINOv2-L (305M)",   C_TERRA, "-",  1.95, 1.00,  0.46, True),
        ("rgbd_fusion",      "Early RGB-D",       C_LGRAY, ":",  1.15, 0.85, -0.56, False),
        ("depth_2d",         "2D Depth",          C_LGRAY, "-",  1.00, 0.80, -0.20, False),
        ("xyz_image",        "XYZ Image",         C_LGRAY, "-",  1.00, 0.80,  0.00, False),
        ("rgb_scratch",      "RGB Scratch",       C_LGRAY, "-",  1.00, 0.80,  0.00, False),
    ]
    for key, lbl, col, ls, lw, alp, yoff, focal in slope_models:
        y_id = 100.0 * agg[key]["id"]["safeid_mean"]
        y_od = 100.0 * agg[key]["ood"]["safeid_mean"]
        ax.plot([0.0, 1.0], [y_id, y_od], color=col, linestyle=ls, linewidth=lw, alpha=alp,
                marker="o", markersize=4.8 if focal else 3.2, zorder=5 if focal else 3)
        if abs(yoff) > 0.14:
            ax.plot([1.03, 1.12], [y_od, y_od + yoff], color=col, lw=0.6, alpha=0.65)
        ax.text(1.14, y_od + yoff, f"{lbl} ({y_od:.1f})",
                fontsize=7.3 if focal else 6.9,
                fontweight="bold" if focal else "normal",
                color=col if focal else C_SUB, va="center", ha="left")

    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["In-dist.\n(ID)", "Out-of-dist.\n(OOD)"], fontsize=8.3)
    ax.set_xlim(-0.14, 2.75)
    ax.set_ylim(79.5, 96.2)
    ax.set_yticks([80, 84, 88, 92, 96])
    ax.set_ylabel("Safe identification (%)")
    panel_title(ax, "a", r"ID $\to$ OOD generalization")
    ax.grid(axis="y", color=C_GRID, linewidth=0.55, zorder=0)
    ax.axvline(0.0, color=C_RULE, lw=0.65, zorder=1)
    ax.axvline(1.0, color=C_RULE, lw=0.65, zorder=1)

    # --- (b) Shift-specific SafeID heatmap (calm single-hue Slate-Blues!) ---
    ax = axes[1]
    row_specs = [
        ("rgb_scratch",      "RGB Scratch"),
        ("xyz_image",        "XYZ Image"),
        ("depth_2d",         "2D Depth"),
        ("dinov2_rgb",       "DINOv2-L"),
        ("rgbd_fusion",      "Early RGB-D"),
        ("pointnet2_xyz",    "Glance2Probe-3D"),
        ("rgbd_late_fusion", "Glance2Probe-Fuse"),
    ]
    shifts = ["ood_appearance", "ood_geometry", "ood_viewpoint", "ood_depth_noise", "ood_combined"]
    s_lbls = ["Appear.", "Geom.", "Viewpt.", "Depth\nnoise", "Comb.\n(all 4)"]

    mat = np.zeros((len(row_specs), len(shifts)))
    for i, (key, _) in enumerate(row_specs):
        for j, sh in enumerate(shifts):
            mat[i, j] = np.mean([100.0 * p3["per_seed"][s]["budgets"]["B_Main_650ms"]["results"][key]["ood"]["by_ood_shift"][sh]["success"] for s in seeds])

    slate_blue_cmap = LinearSegmentedColormap.from_list(
        "oral_slate_blue", ["#F8FAFC", "#E1ECF5", "#B5D0E6", "#6D9BC3", "#2B5B84"]
    )
    im = ax.imshow(mat, cmap=slate_blue_cmap, vmin=72.0, vmax=95.8, aspect="auto")
    col_max = mat.max(axis=0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            is_best = (val >= col_max[j] - 0.05)
            txt_col = "white" if val >= 89.2 else C_INK
            ax.text(j, i, f"{r1(val)}", ha="center", va="center",
                    fontsize=8.2 if is_best else 7.8,
                    fontweight="bold" if is_best else "normal",
                    color=txt_col)
            if is_best:
                # Subtle hairline frame instead of chunky white boxes
                ax.add_patch(Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, fill=False,
                                       edgecolor="white" if val >= 89.2 else C_NAVY, lw=1.1))
            # Whisper-light cell grid
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, fill=False, edgecolor="white", lw=0.55))

    ax.set_xticks(np.arange(len(shifts)))
    ax.set_xticklabels(s_lbls, fontsize=7.9)
    ax.set_yticks(np.arange(len(row_specs)))
    ax.set_yticklabels([r[1] for r in row_specs], fontsize=8.1)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color(C_RULE); sp.set_linewidth(0.65)
    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03, aspect=22)
    cbar.outline.set_linewidth(0.5)
    cbar.outline.set_edgecolor(C_RULE)
    cbar.ax.tick_params(labelsize=7.2, length=2, width=0.5)
    cbar.set_ticks([75, 85, 95])
    panel_title(ax, "b", "Shift-specific safe ID (%)")

    # --- (c) Modality complementarity (Late Fusion - PointNet++) with 3 individual seed dots! ---
    ax = axes[2]
    per_seed_d = np.array([
        [100.0 * (p3["per_seed"][s]["budgets"]["B_Main_650ms"]["results"]["rgbd_late_fusion"]["ood"]["by_ood_shift"][sh]["success"] -
                  p3["per_seed"][s]["budgets"]["B_Main_650ms"]["results"]["pointnet2_xyz"]["ood"]["by_ood_shift"][sh]["success"])
         for s in seeds]
        for sh in shifts
    ])
    deltas = per_seed_d.mean(axis=1)
    yy = np.arange(len(shifts))[::-1]
    cols_c = [C_TEAL if d >= 0 else C_TERRA for d in deltas]

    ax.axvline(0.0, color=C_SLATE, linewidth=0.8, zorder=2)
    ax.barh(yy, deltas, height=0.52, color=cols_c, edgecolor="none", alpha=0.80, zorder=3)
    # Overlay actual 3 training seed dots cleanly (transparent empirical variance!)
    jitter = np.array([-0.12, 0.0, +0.12])
    for idx, y_i in enumerate(yy):
        col = cols_c[idx]
        ax.scatter(per_seed_d[idx], y_i + jitter, s=16, facecolor="white", edgecolor=col, linewidth=0.95, zorder=5)
        d = deltas[idx]
        # Place numeric mean outside the extreme of bar & seed dots!
        ext_pos = max(d, per_seed_d[idx].max())
        ext_neg = min(d, per_seed_d[idx].min())
        if d >= 0:
            ax.text(ext_pos + 0.16, y_i, f"{d:+.2f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color=C_TEAL)
        else:
            ax.text(ext_neg - 0.16, y_i, f"{d:+.2f}", va="center", ha="right", fontsize=7.8, fontweight="bold", color=C_TERRA)

    ax.set_yticks(yy)
    ax.set_yticklabels(["Appear.", "Geom.", "Viewpt.", "DNoise", "Comb."], fontsize=8.0)
    ax.set_xlim(-4.15, 5.15)
    ax.set_xticks([-2, 0, 2, 4])
    ax.set_xlabel(r"G2P-Fuse $-$ G2P-3D (pp)")
    panel_title(ax, "c", "Modality complementarity")
    ax.grid(axis="x", color=C_GRID, linewidth=0.55, zorder=0)

    save_fig(fig, "fig3_vision_ood_fusion")


def autocrop_white(img: np.ndarray, thresh: int = 246, pad: int = 10) -> np.ndarray:
    mask = np.any(img < thresh, axis=-1)
    if not mask.any():
        return img
    ys, xs = np.where(mask)
    y0 = max(0, int(ys.min()) - pad); y1 = min(img.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad); x1 = min(img.shape[1], int(xs.max()) + pad + 1)
    # Keep roughly square aspect for mechanism thumbnails
    h, w = y1 - y0, x1 - x0
    side = max(h, w)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    out = np.full((side, side, 3), 255, dtype=np.uint8)
    sy0 = max(0, cy - side // 2); sy1 = min(img.shape[0], sy0 + side)
    sx0 = max(0, cx - side // 2); sx1 = min(img.shape[1], sx0 + side)
    oy = (side - (sy1 - sy0)) // 2; ox = (side - (sx1 - sx0)) // 2
    out[oy:oy + (sy1 - sy0), ox:ox + (sx1 - sx0)] = img[sy0:sy1, sx0:sx1]
    return out


# ==============================================================================
# FIGURE 1 — Oral Teaser: Budgeted Physical Identification (Page 1)
# ==============================================================================
def make_fig1():
    fig = plt.figure(figsize=(10.5, 3.30), facecolor="white")
    # 3 clean stages separated ONLY by subtle hairline rules (RodriNet / SuperMimic style)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.34, 1.38, 1.00],
                          left=0.012, right=0.988, top=0.89, bottom=0.06, wspace=0.17)

    # ------------------------------------------------------------------
    # Stage (a): Five Ambiguous 3D Mechanisms (REAL white-studio Isaac Lab renders!)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_xlim(0, 10); ax_a.set_ylim(0, 10); ax_a.axis("off")
    panel_title(ax_a, "a", "Ambiguous 3D mechanisms", pad=5)

    mechs = [
        ("mech_0_drawer.png", "Drawer",      (0.10, 5.45, 3.05, 4.15), "pull"),
        ("mech_1_slider.png", "Slider",      (3.48, 5.45, 3.05, 4.15), "slide"),
        ("mech_2_door.png",   "Offset door", (6.86, 5.45, 3.05, 4.15), "hinge"),
        ("mech_3_knob.png",   "Rotary knob", (1.60, 1.35, 3.05, 4.00), "twist"),
        ("mech_4_latch.png",  "Push latch",  (5.35, 1.35, 3.05, 4.00), "push"),
    ]
    for fname, lbl, (x0, y0, w, h), kind in mechs:
        img = autocrop_white(np.array(Image.open(STUDIO_DIR / fname).convert("RGB")), thresh=245, pad=18)
        # Render crisp 3D thumbnail directly on pure white (ZERO heavy boxes!)
        img_h = h * 0.78
        ax_a.imshow(img, extent=[x0, x0 + w, y0 + h - img_h, y0 + h], aspect="auto", interpolation="lanczos", zorder=2)
        ax_a.text(x0 + w * 0.5, y0 + 0.36, lbl, ha="center", va="center", fontsize=8.0, color=C_INK)

        # Whisper-clean 3D kinematic cue arrow overlaid unobtrusively near handle
        cx_i, cy_i = x0 + w * 0.50, y0 + h - img_h * 0.48
        if kind == "pull":
            ax_a.annotate("", xy=(cx_i + 0.42, cy_i - 0.58), xytext=(cx_i - 0.05, cy_i - 0.02),
                          arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.35, mutation_scale=8), zorder=5)
        elif kind == "slide":
            ax_a.annotate("", xy=(cx_i + 0.78, cy_i + 0.08), xytext=(cx_i - 0.68, cy_i - 0.14),
                          arrowprops=dict(arrowstyle="<->", color=C_NAVY, lw=1.30, mutation_scale=8), zorder=5)
        elif kind == "hinge":
            ax_a.annotate("", xy=(cx_i + 0.62, cy_i - 0.65), xytext=(cx_i - 0.02, cy_i - 0.02),
                          arrowprops=dict(arrowstyle="-|>", connectionstyle="arc3,rad=0.35", color=C_OCHRE, lw=1.40, mutation_scale=8), zorder=5)
        elif kind == "twist":
            ax_a.annotate("", xy=(cx_i + 0.58, cy_i + 0.50), xytext=(cx_i - 0.50, cy_i + 0.56),
                          arrowprops=dict(arrowstyle="<->", connectionstyle="arc3,rad=-0.45", color=C_TEAL, lw=1.30, mutation_scale=8), zorder=5)
        elif kind == "push":
            ax_a.annotate("", xy=(cx_i - 0.10, cy_i + 0.04), xytext=(cx_i + 0.42, cy_i - 0.46),
                          arrowprops=dict(arrowstyle="-|>", color=C_NAVY, lw=1.35, mutation_scale=8), zorder=5)

    # Ultra-clean single-line latent regime strip at bottom (zero chunky boxes!)
    ax_a.plot([0.15, 9.85], [1.05, 1.05], color=C_RULE, lw=0.55)
    ax_a.text(5.0, 0.72, "4 visually identical latent regimes (24 SE(3) TCP modes):",
              ha="center", va="center", fontsize=7.4, color=C_SUB, style="italic")
    reg_items = [(C_NAVY, "Free"), (C_SLATE, "High-Res."), (C_OCHRE, "Elastic Lock"), (C_TERRA, "Rigid Lock")]
    for ri, (rc, rlbl) in enumerate(reg_items):
        rx = 0.78 + ri * 2.48
        ax_a.scatter([rx], [0.22], s=22, color=rc, zorder=4)
        ax_a.text(rx + 0.24, 0.22, rlbl, ha="left", va="center", fontsize=7.5, color=C_INK)

    # ------------------------------------------------------------------
    # Stage (b): Real TCP-3D Point Cloud -> Empirical Prior -> Real Load/Unload
    # ------------------------------------------------------------------
    sub_b = gs[0, 1].subgridspec(2, 2, height_ratios=[1.12, 0.96], width_ratios=[0.96, 1.18], hspace=0.42, wspace=0.26)

    # Top-left: REAL 2,048-point TCP-frame 3D point cloud of Offset Door
    ax_pc = fig.add_subplot(sub_b[0, 0])
    d1 = np.load(STUDIO_DIR / "fig1_real_data.npz")
    pts = d1["pts_2048"]
    # Clean isometric projection of TCP 3D point cloud (x, y, z) -> (u, v)
    th, el = np.deg2rad(-34), np.deg2rad(16)
    u_p = pts[:, 0] * np.cos(th) - pts[:, 1] * np.sin(th)
    v_p = pts[:, 2] * np.cos(el) + (pts[:, 0] * np.sin(th) + pts[:, 1] * np.cos(th)) * np.sin(el)
    depth_c = pts[:, 1]
    pc_cmap = LinearSegmentedColormap.from_list("pc_navy", ["#93C5FD", "#2B5B84", "#0F2942"])
    ax_pc.scatter(u_p, v_p, c=depth_c, cmap=pc_cmap, s=1.4, alpha=0.82, edgecolors="none", rasterized=True)
    # Minimal TCP frame triad at origin
    ax_pc.plot([0, 0.055], [0, -0.015], color=C_TERRA, lw=1.1)
    ax_pc.plot([0, 0.00], [0, 0.055], color=C_NAVY, lw=1.1)
    ax_pc.plot([0, -0.045], [0, -0.032], color=C_TEAL, lw=1.1)
    ax_pc.scatter([0], [0], s=14, color=C_OCHRE, zorder=6)
    ax_pc.set_aspect("equal", adjustable="datalim")
    ax_pc.axis("off")
    ax_pc.text(0.50, -0.10, "TCP 3D cloud (2,048 pts)", transform=ax_pc.transAxes,
               ha="center", va="top", fontsize=7.5, color=C_SUB)
    panel_title(ax_pc, "b", "3D prior & budgeted probe", pad=6)

    # Top-right: REAL 24-mode prior concentration (Blind q_emp vs Frozen PointNet++ q_pn2)
    ax_pr = fig.add_subplot(sub_b[0, 1])
    q_emp = d1["q_emp"]; q_pn2 = d1["q_pn2"]
    m_idx = np.arange(24)
    ax_pr.bar(m_idx, q_emp, width=0.72, color=C_TERRA, alpha=0.35, edgecolor="none", label="Blind prior", zorder=2)
    ax_pr.bar(m_idx, q_pn2, width=0.58, color=C_NAVY, alpha=0.92, edgecolor="none", label="Glance2Probe-3D", zorder=3)
    ax_pr.set_xlim(-0.8, 23.8); ax_pr.set_ylim(0, 0.62)
    ax_pr.set_xticks([0, 11, 23]); ax_pr.set_xticklabels(["1", "12", "24"], fontsize=7.2)
    ax_pr.set_yticks([0.0, 0.25, 0.50]); ax_pr.set_yticklabels(["0", ".25", ".5"], fontsize=7.2)
    ax_pr.set_xlabel("24 TCP modes", fontsize=7.5, labelpad=1)
    ax_pr.set_ylabel("Prior prob.", fontsize=7.5, labelpad=2)
    ax_pr.text(23.8, 0.45, "97.8% on 3\ndoor modes", fontsize=6.7, color=C_NAVY, ha="right", va="bottom", linespacing=0.95)
    ax_pr.legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=0.85, handletextpad=0.35, labelspacing=0.14, borderaxespad=0.1)

    # Bottom spanning both sub-columns: REAL empirical Load + 117 ms Unload waveform!
    ax_w = fig.add_subplot(sub_b[1, :])
    tr = json.loads((STUDIO_DIR / "arx_vs_source_elastic_traces.json").read_text())
    t_ms = np.array(tr["t_ms"])
    # Normalize each real trace by its own peak deflection so Free vs Elastic Lock separation is crystal clear!
    y_free = np.mean(tr["source_free"], axis=0); y_free = y_free / max(y_free.max(), 1e-6)
    y_el   = np.mean(tr["source_elastic"], axis=0); y_el = y_el / max(y_el.max(), 1e-6)

    ax_w.axvspan(166.7, 283.3, color="#FEF3C7", alpha=0.55, zorder=0)
    ax_w.axvline(166.7, color=C_SLATE, linestyle=":", lw=0.75, zorder=1)
    ax_w.plot(t_ms, y_free, color=C_NAVY, lw=1.75, label="Unlocked (persists)", zorder=3)
    ax_w.plot(t_ms, y_el, color=C_TEAL, lw=1.75, linestyle="--", label="Elastic lock (recoils)", zorder=3)
    ax_w.text(83.5, 1.13, "Load probe", ha="center", va="center", fontsize=7.2, color=C_SUB)
    ax_w.text(225.0, 1.13, "117 ms unload", ha="center", va="center", fontsize=7.2, color="#8F5E10")
    ax_w.text(286.0, y_free[-1] - 0.02, "Unlocked", ha="left", va="center", fontsize=7.3, color=C_NAVY, fontweight="bold")
    ax_w.text(286.0, y_el[-1] + 0.04, "Elastic\nlock", ha="left", va="center", fontsize=7.3, color=C_TEAL, fontweight="bold", linespacing=0.95)
    ax_w.set_xlim(0, 345); ax_w.set_ylim(-0.05, 1.25)
    ax_w.set_xticks([0, 167, 283]); ax_w.set_xticklabels(["0", "167", "283 ms"], fontsize=7.4)
    ax_w.set_yticks([0.0, 1.0]); ax_w.set_yticklabels(["0", "1"], fontsize=7.4)
    ax_w.set_ylabel("Norm. disp.", fontsize=7.6, labelpad=2)
    ax_w.set_xlabel(r"Frozen 2-step probe ($\leq$650 ms, $\leq$10.5 N$\cdot$s)", fontsize=7.6, labelpad=2)

    # ------------------------------------------------------------------
    # Stage (c): Clean SuperMimic-style Quantitative Dumbbell Summary (NO KPI boxes!)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    panel_title(ax_c, "c", "Safe identification gains", pad=6)

    rows = [
        ("Matched Core\n(650 ms)",        64.93, 92.71, C_TERRA, C_NAVY, "+27.8 pp", "−106 ms, −2.1 N·s"),
        ("5-Way OOD\n(43.2k views)",      90.26, 92.79, C_TERRA, C_TEAL, "+2.5 pp",  "+6.0 pp viewpoint"),
        ("Full-Arm Sim\n(480 rollouts)",  87.50, 91.67, C_TERRA, C_NAVY, "+4.2 pp",  "0/120 rigid FUR"),
    ]
    ys = np.array([2.0, 1.0, 0.0])
    for y, (lbl, v0, v1, c0, c1, gain, sub) in zip(ys, rows):
        # Connecting span arrow
        ax_c.annotate("", xy=(v1 - 0.9, y), xytext=(v0 + 0.9, y),
                      arrowprops=dict(arrowstyle="-|>", color=c1, lw=1.55, mutation_scale=9), zorder=3)
        ax_c.scatter([v0], [y], s=42, facecolor="white", edgecolor=c0, linewidth=1.5, zorder=4)
        ax_c.scatter([v1], [y], s=46, facecolor=c1, edgecolor=c1, linewidth=1.0, zorder=5)
        ax_c.text(v0, y - 0.24, f"{v0:.1f}%", ha="center", va="top", fontsize=7.4, color=c0)
        ax_c.text(v1 + 1.0, y, f"{v1:.1f}%", ha="left", va="center", fontsize=7.8, fontweight="bold", color=c1)
        ax_c.text((v0 + v1) * 0.5, y + 0.16, gain, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=c1)
        if y == 2.0:
            ax_c.text(82.5, y - 0.25, sub, ha="center", va="top", fontsize=6.9, color=C_SUB, style="italic")
        else:
            ax_c.text(62.0, y - 0.30, sub, ha="left", va="top", fontsize=6.9, color=C_SUB, style="italic")

    # Subtle legend dots at top
    ax_c.scatter([60.0], [2.62], s=26, facecolor="white", edgecolor=C_TERRA, lw=1.3)
    ax_c.text(62.2, 2.62, "Blind / DINOv2-L", va="center", ha="left", fontsize=7.2, color=C_TERRA)
    ax_c.scatter([83.0], [2.62], s=28, facecolor=C_NAVY, edgecolor=C_NAVY)
    ax_c.text(85.2, 2.62, "Glance2Probe", va="center", ha="left", fontsize=7.2, color=C_NAVY, fontweight="bold")

    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([r[0] for r in rows], fontsize=7.7)
    ax_c.set_xlim(58, 102.5)
    ax_c.set_ylim(-0.62, 2.88)
    ax_c.set_xticks([60, 70, 80, 90, 100])
    ax_c.set_xlabel("Safe identification (%)")
    ax_c.grid(axis="x", color=C_GRID, linewidth=0.55, zorder=0)

    # Whisper-thin vertical stage dividers across figure
    for x_div in (0.366, 0.722):
        fig.lines.append(plt.Line2D([x_div, x_div], [0.06, 0.89], transform=fig.transFigure,
                                    color=C_RULE, linewidth=0.65, linestyle="-"))

    save_fig(fig, "fig1_teaser")


# ==============================================================================
# FIGURE 4 — Zero-Shot Full-Arm Sim-to-Sim Transfer & Measured Elastic Recovery
# ==============================================================================
def make_fig4():
    summ = json.loads((DATA_ROOT / "results_arx_x5_fullarm/arx_x5_full_summary.json").read_text())
    recs = json.loads((DATA_ROOT / "results_arx_x5_fullarm/arx_x5_full_records.json").read_text())
    tr   = json.loads((STUDIO_DIR / "arx_vs_source_elastic_traces.json").read_text())
    meta = json.loads((STUDIO_DIR / "arx_studio_meta.json").read_text())

    def _ci95(pol):
        rs = [r for r in recs if r["policy"] == pol]
        mechs = sorted(set(r["mech_idx"] for r in rs))
        mv = np.array([np.mean([r["end_to_end_ok"] for r in rs if r["mech_idx"] == m]) for m in mechs])
        rng = np.random.default_rng(42)
        bs = np.mean(mv[rng.integers(0, len(mechs), size=(4000, len(mechs)))], axis=1)
        return 100.0 * float(mv.mean()), 100.0 * float(np.percentile(bs, 2.5)), 100.0 * float(np.percentile(bs, 97.5))

    fig = plt.figure(figsize=(10.5, 3.25), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.36, 1.08, 1.06],
                          left=0.012, right=0.988, top=0.88, bottom=0.22, wspace=0.27)

    # ------------------------------------------------------------------
    # (a) REAL White-Studio Isaac Lab 6-DoF ARX X5 Render + Projected 52 mm GripBar!
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    img_raw = np.array(Image.open(STUDIO_DIR / "arx_grasp_studio.png").convert("RGB"))
    H, W = img_raw.shape[:2]
    # Tight clean studio crop keeping full arm + upright Offset Door + generous white label margins
    x0, x1 = int(0.02 * W), int(0.90 * W)
    y0, y1 = int(0.06 * H), int(0.96 * H)
    img_crop = img_raw[y0:y1, x0:x1]
    ax.imshow(img_crop, extent=[x0, x1, y1, y0], interpolation="lanczos", zorder=1)

    # Draw exact 3D-projected translucent ochre 52 mm GripBar wireframe cube inside jaws!
    cc = np.array(meta["gripbar_corners_2d"])  # 8 corners: idx = 4*ix + 2*iy + iz
    edges = [(0,1),(2,3),(4,5),(6,7),(0,2),(1,3),(4,6),(5,7),(0,4),(1,5),(2,6),(3,7)]
    from scipy.spatial import ConvexHull
    hull = ConvexHull(cc)
    ax.add_patch(Polygon(cc[hull.vertices], closed=True, facecolor="#F59E0B", alpha=0.26, edgecolor="none", zorder=3))
    for i, j in edges:
        ax.plot([cc[i,0], cc[j,0]], [cc[i,1], cc[j,1]], color=C_OCHRE, lw=1.05, linestyle="--", alpha=0.95, zorder=4)

    # Minimal crisp callouts placed strictly in verified pure-white zones (zero arm/door overlap!)
    w_pt = meta["wrist"]; h_pt = meta["handle"]; b_pt = meta["base"]; hb_pt = meta["hinge_bot"]
    ax.annotate("Causal wrist F/T\n(0.045 N RMS)", xy=(w_pt[0], w_pt[1] - 14), xytext=(w_pt[0] - 95, y0 + 78),
                arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=0.95, mutation_scale=7),
                fontsize=7.5, color=C_TEAL, fontweight="bold", ha="center", va="center", linespacing=1.02, zorder=6)
    ax.annotate("52 mm GripBar\n(hidden from vision)", xy=(h_pt[0] - 8, h_pt[1] + 24), xytext=(h_pt[0] - 175, y1 - 155),
                arrowprops=dict(arrowstyle="-|>", color=C_OCHRE, lw=0.95, mutation_scale=7),
                fontsize=7.5, color="#8F5E10", fontweight="bold", ha="center", va="center", linespacing=1.02, zorder=6)
    ax.annotate("Offset door\n(brass hinges)", xy=(hb_pt[0], hb_pt[1] + 18), xytext=(x1 - 135, y1 - 155),
                arrowprops=dict(arrowstyle="-|>", color=C_SLATE, lw=0.85, mutation_scale=7),
                fontsize=7.4, color=C_SUB, ha="center", va="center", linespacing=1.02, zorder=6)
    ax.text(b_pt[0] + 10, y1 - 24, r"ARX X5 ($g=-9.81\,\mathrm{m/s}^2$)", ha="center", va="bottom",
            fontsize=7.4, color=C_INK)

    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.axis("off")
    panel_title(ax, "a", "Simulated 6-DoF ARX X5 execution", pad=6)
    ax.text(0.50, -0.14, r"Post-grasp probe: $\leq$650 ms, $\leq$10.5 N$\cdot$s (Khatib OSC, 1-tick delay)",
            transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=C_SUB, style="italic")

    # ------------------------------------------------------------------
    # (b) Zero-Shot E2E SafeID + Compact 2-Row Locked FUR Strip Below!
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    pols = [
        ("Blind_Emp",     "Blind",            C_LGRAY),
        ("DINOv2_RGB",    "DINOv2-L\n(305M)", C_TERRA),
        ("PointNet2_XYZ", "G2P-3D\n(0.66M)",  C_NAVY),
        ("Oracle_Geo",    "Oracle†",          C_SLATE),
    ]
    px = np.arange(len(pols))
    ms, elo, ehi, cnts, r_fur, e_fur = [], [], [], [], [], []
    for k, _, _ in pols:
        m, lo, hi = _ci95(k)
        ms.append(m); elo.append(m - lo); ehi.append(hi - m)
        cnts.append(summ["policies"][k]["stage_breakdown"]["OK"])
        rs = [r for r in recs if r["policy"] == k]
        r_fur.append(sum(1 for r in rs if r["regime"] == "RigidLk" and r["fur1_err"]))
        e_fur.append(sum(1 for r in rs if r["regime"] == "ElasticLk" and r["fur1_err"]))

    bars = ax.bar(px, ms, width=0.58, color=[c for _, _, c in pols], edgecolor="none", alpha=0.92,
                  yerr=[elo, ehi], capsize=2.4, error_kw=dict(lw=0.95, ecolor=C_INK, capthick=0.85), zorder=3)
    for rect, m, eh, c in zip(bars, ms, ehi, cnts):
        ax.text(rect.get_x() + rect.get_width()/2, m + eh + 1.5, f"{m:.1f}%", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold" if c == 110 else "normal", color=C_INK)
        ax.text(rect.get_x() + rect.get_width()/2, 8.0, f"{c}/120", ha="center", va="bottom",
                fontsize=7.1, color="white" if m > 65 else C_INK)

    ax.plot([1.0, 1.0, 2.0, 2.0], [106.5, 109.0, 109.0, 106.5], color=C_NAVY, lw=0.9)
    ax.text(1.5, 110.2, "+4.2 pp [+0.8, +7.5]", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY)

    ax.set_xticks(px)
    ax.set_xticklabels([lbl for _, lbl, _ in pols], fontsize=8.0)
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("End-to-end safe ID (%)")
    panel_title(ax, "b", "Zero-shot transfer (480 rollouts)", pad=6)
    ax.grid(axis="y", color=C_GRID, linewidth=0.55, zorder=0)

    # Compact aligned 2-row Locked FUR micro-strip cleanly below x-axis ticks!
    ax.text(-0.56, -0.28, "Rigid FUR:", transform=ax.get_xaxis_transform(), ha="right", va="center", fontsize=7.3, color=C_TEAL, fontweight="bold")
    ax.text(-0.56, -0.39, "Elastic FUR:", transform=ax.get_xaxis_transform(), ha="right", va="center", fontsize=7.3, color=C_TERRA, fontweight="bold")
    for xi, rf, ef in zip(px, r_fur, e_fur):
        ax.text(xi, -0.28, f"{rf}/30", transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=7.4, color=C_TEAL)
        ef_s = f"{ef}/30*" if xi >= 2 else f"{ef}/30"
        ax.text(xi, -0.39, ef_s, transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=7.4, color=C_TERRA, fontweight="bold")
    ax.text(1.5, -0.49, "*3/6 false unlocks on offset-door elastic locks", transform=ax.get_xaxis_transform(),
            ha="center", va="center", fontsize=6.9, color=C_SUB, style="italic")

    # ------------------------------------------------------------------
    # (c) REAL MEASURED Elastic-Lock Unload Traces (Source vs Full-Arm, n=5!)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    t_ms = np.array(tr["t_ms"])
    arx_el = np.array(tr["arx_elastic"])     # (5, 18) mm
    src_el = np.array(tr["source_elastic"])  # (5, 18) mm
    arx_fr = np.array(tr["arx_free"])        # (3, 18) mm

    # Normalize each trajectory by its own peak deflection so recovery fraction is directly comparable!
    arx_el_n = arx_el / np.maximum(arx_el.max(axis=1, keepdims=True), 1e-6)
    src_el_n = src_el / np.maximum(src_el.max(axis=1, keepdims=True), 1e-6)
    arx_fr_n = arx_fr / np.maximum(arx_fr.max(axis=1, keepdims=True), 1e-6)

    ax.axvspan(166.7, 283.3, color="#FEF3C7", alpha=0.55, zorder=0)
    ax.axvline(166.7, color=C_SLATE, linestyle=":", lw=0.8, zorder=1)

    # Shaded min-max range across n=5 real elastic-lock seeds + solid mean curve
    ax.fill_between(t_ms, arx_el_n.min(0), arx_el_n.max(0), color=C_TERRA, alpha=0.18, zorder=2)
    ax.plot(t_ms, arx_el_n.mean(0), color=C_TERRA, lw=2.0, zorder=4)
    ax.plot(t_ms, src_el_n.mean(0), color=C_TEAL,  lw=1.9, zorder=4)
    ax.plot(t_ms, arx_fr_n.mean(0), color=C_SLATE, lw=1.2, linestyle="--", alpha=0.8, zorder=3)

    # Direct curve labels (SuperMimic style, zero legend box!)
    ax.text(287, arx_fr_n.mean(0)[-1], "Full-arm\nfree", ha="left", va="center", fontsize=7.2, color=C_SLATE, linespacing=0.95)
    ax.text(287, arx_el_n.mean(0)[-1], "Full-arm\nelastic (31%)", ha="left", va="center", fontsize=7.3, color=C_TERRA, fontweight="bold", linespacing=0.95)
    ax.text(287, src_el_n.mean(0)[-1] + 0.03, "Source\nelastic (93%)", ha="left", va="center", fontsize=7.3, color=C_TEAL, fontweight="bold", linespacing=0.95)

    ax.text(83, 1.11, "Door load", ha="center", va="center", fontsize=7.5, color=C_SUB)
    ax.text(225, 1.11, "117 ms unload", ha="center", va="center", fontsize=7.5, color="#8F5E10")

    ax.set_xlim(0, 368); ax.set_ylim(-0.04, 1.22)
    ax.set_xticks([0, 100, 167, 283])
    ax.set_xticklabels(["0", "100", "167", "283"], fontsize=7.8)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(r"Norm. deflection ($d / d_{\max}$)")
    panel_title(ax, "c", "Measured elastic-lock unload", pad=6)
    ax.grid(axis="y", color=C_GRID, linewidth=0.55, zorder=0)

    save_fig(fig, "fig4_arx_fullarm")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
