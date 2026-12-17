#!/usr/bin/env python3
"""
v3 Figure 5: Counterfactual perturbation tests and structural-subgroup comparisons
for MuSRNet (Nature Communications double-column standard: 180 x 15mm, 300 DPI).

Fixes applied over v2:
  1. Increased bottom margin & centered legend cleanly below x-axis labels (eliminates
     bottom-legend vs. x-label overlap in panels d & e).
  2. Widened left margin & separated category tags (Exposure/Secondary/.../Charge) from
     subgroup labels ("Neutral -> charged" no longer clashes with "Charge").
  3. Computed panel a/b text positions from extrema of both seed dots and mean+/-sd, and
     expanded y-limits so labels never overlap seed dots or clip bottom axis spines.
  4. Moved panel c "Mean pert. prob." inset into open whitespace above both bars.
  5. Placed FDR q-value badges cleanly to the right of upper CI caps (zero crossing over
     CI bars; expanded panel e xlim so badge stays strictly inside axes).
All values (10-seed perturbation points, means +/- s.d., WT-WT negative retention,
and 11 structural-subgroup paired bootstrap CIs + BH-FDR q-values) are taken directly
from sn-article.tex (Sections 2.6 & 2.8) and the primary held-out evaluation.

Outputs:
  - figure_counterfactual_stratification_v3.pdf  (vector PDF, editable TrueType text)
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import matplotlib.patches as mpatches


def configure_nature_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "font.size": 6.4,
        "axes.titlesize": 6.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 6.2,
        "xtick.labelsize": 5.7,
        "ytick.labelsize": 5.8,
        "legend.fontsize": 5.8,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def style_axis(ax, grid_axis="x"):
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1E293B")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.45, linestyle="-", zorder=0)
        ax.set_axisbelow(True)


def build_figure5(out_pdf="figures/figure_counterfactual_stratification_v3.pdf"):
    configure_nature_style()

    COL_MUSR = "#B80F3A"
    COL_GNN  = "#0D9488"
    COL_CRD  = "#2563EB"
    COL_AMB  = "#D97706"
    COL_GRN  = "#15803D"

    cf_labels = ["Shuffle\nsite", "Shuffle\nmut. AA", "Reverse\nmutation", "Remove\ncontext"]
    cf_colors = [COL_CRD, COL_AMB, COL_GRN, COL_MUSR]

    mae_seeds = [
        [-0.0047, -0.0015, -0.0002, 0.0010, 0.0016, 0.0022, 0.0077, 0.0079, 0.0140, 0.0144],
        [0.0011, 0.0026, 0.0055, 0.0058, 0.0066, 0.0074, 0.0079, 0.0106, 0.0108, 0.0119],
        [0.0087] * 10,
        [-0.0062] * 10,
    ]
    mae_means = [0.0042, 0.0070, 0.0087, -0.0062]
    mae_sds   = [0.0065, 0.0035, 0.0000, 0.0000]

    ap_seeds = [
        [-0.0300, -0.0270, -0.0244, -0.0158, -0.0032, 0.0100, 0.0144, 0.0146, 0.0186, 0.0242],
        [-0.0063, 0.0025, 0.0025, 0.0054, 0.0068, 0.0074, 0.0074, 0.0095, 0.0181, 0.0194],
        [0.0293] * 10,
        [0.0072] * 10,
    ]
    ap_means = [-0.0019, 0.0073, 0.0293, 0.0072]
    ap_sds   = [0.0208, 0.0075, 0.0000, 0.0000]

    subgroups = [
        "Buried",
        "Exposed",
        "Helix",
        "Sheet",
        "Loop",
        "Short chain",
        "Long chain",
        "High resolution",
        "Low resolution",
        "Small → large",
        "Neutral → charged",
    ]
    category_tags = [
        (0, 1, "Exposure"),
        (2, 4, "Secondary"),
        (5, 6, "Length"),
        (7, 8, "Resolution"),
        (9, 9, "Volume"),
        (10, 10, "Charge"),
    ]

    d_gnn_m  = [0.0150, 0.0062, -0.0013, 0.0321, -0.0013, 0.0412, -0.0141, 0.0013, 0.0127, 0.0371, 0.0752]
    d_gnn_lo = [-0.0091, -0.0307, -0.0247, -0.0048, -0.0387, -0.0107, -0.0390, -0.0264, -0.0173, 0.0020, 0.0178]
    d_gnn_hi = [0.0455, 0.0484, 0.0217, 0.0898, 0.0412, 0.1091, 0.0078, 0.0290, 0.0489, 0.0770, 0.1597]

    d_crd_m  = [0.1333, 0.1358, 0.1042, 0.1472, 0.1421, 0.1857, 0.0854, 0.0854, 0.1755, 0.1608, 0.1896]
    d_crd_lo = [0.0998, 0.0871, 0.0703, 0.0962, 0.0948, 0.1158, 0.0552, 0.0507, 0.1380, 0.1205, 0.1012]
    d_crd_hi = [0.1736, 0.1895, 0.1356, 0.2203, 0.1953, 0.2741, 0.1140, 0.1217, 0.2201, 0.2068, 0.3076]

    e_gnn_m  = [0.0407, 0.0262, 0.0296, 0.0501, 0.0238, 0.0234, 0.0395, 0.0450, 0.0248, 0.0336, 0.0375]
    e_gnn_lo = [0.0200, 0.0007, 0.0037, 0.0155, -0.0001, -0.0058, 0.0154, 0.0200, 0.0040, 0.0133, 0.0070]
    e_gnn_hi = [0.0642, 0.0515, 0.0569, 0.0900, 0.0478, 0.0536, 0.0663, 0.0724, 0.0466, 0.0533, 0.0690]

    e_crd_m  = [0.0334, 0.0220, 0.0234, 0.0413, 0.0347, 0.0187, 0.0311, 0.0272, 0.0299, 0.0130, 0.0284]
    e_crd_lo = [0.0162, -0.0078, -0.0045, 0.0103, 0.0107, -0.0188, 0.0077, 0.0011, 0.0119, -0.0127, 0.0016]
    e_crd_hi = [0.0512, 0.0487, 0.0479, 0.0759, 0.0559, 0.0504, 0.0542, 0.0514, 0.0486, 0.0340, 0.0558]

    # Canvas: 180 x 158 mm (generous bottom margin for clean legend separation!)
    fig = plt.figure(figsize=(180 / 25.4, 158 / 25.4), facecolor="white")

    # Independent Row 1 & Row 2 gridspecs for optimal left-margin handling
    gs_r1 = GridSpec(1, 3, figure=fig, left=0.095, right=0.985, bottom=0.710, top=0.945,
                     width_ratios=[1.25, 1.25, 0.96], wspace=0.33)
    gs_r2 = GridSpec(1, 2, figure=fig, left=0.220, right=0.985, bottom=0.112, top=0.585,
                     width_ratios=[1.05, 1.00], wspace=0.10)

    def plot_cf_panel(ax, seeds_list, means, sds, ylim, yticks, ylabel, title, fmt):
        style_axis(ax, "y")
        ax.axhline(0.0, color="#334155", linestyle="--", linewidth=0.8, zorder=1)

        rng = np.random.default_rng(42)
        xs = np.arange(len(cf_labels))
        span = ylim[1] - ylim[0]
        for i, (pts, m, sd, c) in enumerate(zip(seeds_list, means, sds, cf_colors)):
            if sd > 0:
                jit = rng.uniform(-0.14, 0.14, size=len(pts))
                ax.scatter(np.full(len(pts), i) + jit, pts, color="#334155", alpha=0.55, s=11, zorder=3, linewidths=0)
                ax.errorbar(
                    i, m, yerr=sd, fmt="D", color=c, ecolor=c,
                    elinewidth=1.25, capsize=2.5, capthick=1.0,
                    markersize=5.2, markeredgecolor="white", markeredgewidth=0.55, zorder=5
                )
                lbl = f"{fmt.format(m)}\n±{abs(sd):.3f}"
                hi_y = max(max(pts), m + sd)
                lo_y = min(min(pts), m - sd)
            else:
                ax.scatter([i], [m], marker="D", color=c, s=32, edgecolor="white", linewidth=0.6, zorder=5)
                lbl = f"{fmt.format(m)}\n(det.)"
                hi_y = lo_y = m

            if m >= 0:
                ax.text(i, hi_y + 0.045 * span, lbl, ha="center", va="bottom",
                        fontsize=5.2, fontweight="bold", color=c, linespacing=1.04)
            else:
                ax.text(i, lo_y - 0.045 * span, lbl, ha="center", va="top",
                        fontsize=5.2, fontweight="bold", color=c, linespacing=1.04)

        ax.set_xlim(-0.55, 3.55)
        ax.set_xticks(xs)
        ax.set_xticklabels(cf_labels, fontsize=5.6, linespacing=1.05)
        ax.set_ylim(ylim)
        ax.set_yticks(yticks)
        ax.set_ylabel(ylabel, fontsize=6.1, labelpad=2.0)
        ax.set_title(title, fontsize=6.7, fontweight="bold", pad=6)

    ax_a = fig.add_subplot(gs_r1[0])
    plot_cf_panel(
        ax_a, mae_seeds, mae_means, mae_sds,
        ylim=(-0.0155, 0.0255), yticks=[-0.010, 0.000, 0.010, 0.020],
        ylabel=r"$\Delta$ shell-MAE (Å)",
        title="Counterfactual displacement", fmt="{:+.3f}",
    )

    ax_b = fig.add_subplot(gs_r1[1])
    plot_cf_panel(
        ax_b, ap_seeds, ap_means, ap_sds,
        ylim=(-0.050, 0.049), yticks=[-0.03, 0.00, 0.03],
        ylabel=r"$\Delta$ AUPRC",
        title="Counterfactual localization", fmt="{:+.3f}",
    )

    # Panel c: WT-WT negative control (inset cleanly placed in open space ABOVE bars!)
    ax_c = fig.add_subplot(gs_r1[2])
    style_axis(ax_c, "y")
    ax_c.axhline(1.0, color="#64748B", linestyle=":", linewidth=0.8, zorder=1)

    c_x = np.array([0, 1])
    c_vals = [0.959, 0.948]
    c_cols = [COL_CRD, COL_AMB]
    bars_c = ax_c.bar(c_x, c_vals, width=0.44, color=c_cols, alpha=0.88, edgecolor="none", zorder=3)
    for b, v in zip(bars_c, c_vals):
        ax_c.text(b.get_x() + b.get_width() / 2, v + 0.0028, f"{v:.3f}",
                  ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#0F172A")

    # Clean inset box above the bars (zero overlap with bars or dotted line!)
    ax_c.text(
        0.5, 0.980,
        "Mean pert. prob.\nWT–WT: 0.070 | Orig.: 0.074",
        ha="center", va="center", fontsize=5.1, color="#1E293B", linespacing=1.14,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.55),
        zorder=5,
    )

    ax_c.set_xlim(-0.55, 1.55)
    ax_c.set_xticks(c_x)
    ax_c.set_xticklabels(["Mean pred.\ndisplacement", "Mean pert.\nprobability"], fontsize=5.5, linespacing=1.05)
    ax_c.set_ylim(0.90, 1.012)
    ax_c.set_yticks([0.90, 0.95, 1.00])
    ax_c.set_ylabel("WT–WT / original ratio", fontsize=6.0, labelpad=2.0)
    ax_c.set_title("WT–WT negative control", fontsize=6.7, fontweight="bold", pad=6)

    # =========================================================================
    # ROW 2: Panels d, e (11 Structural subgroups forest plots)
    # =========================================================================
    ax_d = fig.add_subplot(gs_r2[0])
    ax_e = fig.add_subplot(gs_r2[1], sharey=ax_d)

    y_idx = np.arange(len(subgroups))[::-1]
    off = 0.17

    for ax, gnn_m, gnn_lo, gnn_hi, crd_m, crd_lo, crd_hi, xlim, xticks, xlabel, title, show_y in [
        (ax_d, d_gnn_m, d_gnn_lo, d_gnn_hi, d_crd_m, d_crd_lo, d_crd_hi,
         (-0.06, 0.34), [-0.05, 0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
         "MuSRNet shell-MAE advantage (Å)  [positive favours MuSRNet]",
         "Displacement advantage across structural strata", True),
        (ax_e, e_gnn_m, e_gnn_lo, e_gnn_hi, e_crd_m, e_crd_lo, e_crd_hi,
         (-0.028, 0.118), [-0.02, 0.00, 0.02, 0.04, 0.06, 0.08, 0.10],
         "MuSRNet AUPRC advantage  [positive favours MuSRNet]",
         "Localization advantage across structural strata", False),
    ]:
        style_axis(ax, "x")
        ax.axvspan(0.0, xlim[1], color="#F8FAFC", alpha=0.75, zorder=0)
        ax.axvline(0.0, color="#334155", linestyle="--", linewidth=0.85, zorder=2)

        for g_i, (r_start, r_end, cat_name) in enumerate(category_tags):
            y_top_band = y_idx[r_start] + 0.48
            y_bot_band = y_idx[r_end] - 0.48
            if g_i % 2 == 1:
                ax.axhspan(y_bot_band, y_top_band, color="#F1F5F9", alpha=0.65, zorder=0)
            if r_start > 0:
                ax.axhline(y_top_band, color="#CBD5E1", linewidth=0.55, linestyle="-", zorder=1)
            if show_y:
                yc_cat = 0.5 * (y_idx[r_start] + y_idx[r_end])
                # Far left of "Neutral -> charged" — zero overlap!
                ax.text(
                    -0.465, yc_cat, cat_name,
                    transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=5.3, fontweight="bold",
                    color="#475569",
                )

        for i, y in enumerate(y_idx):
            ax.errorbar(
                gnn_m[i], y + off,
                xerr=[[gnn_m[i] - gnn_lo[i]], [gnn_hi[i] - gnn_m[i]]],
                fmt="o", color=COL_GNN, ecolor=COL_GNN, elinewidth=1.15, capsize=2.0, capthick=0.9,
                markersize=3.7, markeredgecolor="white", markeredgewidth=0.4, zorder=4
            )
            ax.errorbar(
                crd_m[i], y - off,
                xerr=[[crd_m[i] - crd_lo[i]], [crd_hi[i] - crd_m[i]]],
                fmt="s", color=COL_CRD, ecolor=COL_CRD, elinewidth=1.15, capsize=2.0, capthick=0.9,
                markersize=3.5, markeredgecolor="white", markeredgewidth=0.4, zorder=4
            )

        ax.set_xlim(xlim)
        ax.set_xticks(xticks)
        ax.set_ylim(-0.65, len(subgroups) - 0.35)
        ax.set_yticks(y_idx)
        if show_y:
            ax.set_yticklabels(subgroups, fontsize=5.8)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_xlabel(xlabel, fontsize=5.9, labelpad=3.0)
        ax.set_title(title, fontsize=6.7, fontweight="bold", pad=6)

    # Clean non-overlapping FDR callouts placed directly right of upper CI caps!
    ax_d.text(
        0.168, y_idx[10] + off, r"$+$0.075 Å ($q = 0.006$)",
        fontsize=5.3, fontweight="bold", color="#0F766E", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.5),
        zorder=5
    )
    ax_d.text(0.182, y_idx[0] - off, "+0.133 Å", fontsize=5.3, color="#1D4ED8", va="center", ha="left")
    ax_d.text(0.197, y_idx[1] - off, "+0.136 Å", fontsize=5.3, color="#1D4ED8", va="center", ha="left")

    ax_e.text(
        0.068, y_idx[0] + off, r"$+$0.041 ($q = 0.011$)",
        fontsize=5.3, fontweight="bold", color="#0F766E", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.5),
        zorder=5
    )

    # Crisp figure-level panel labels
    for let, fx, fy in [
        ("a", 0.018, 0.975),
        ("b", 0.352, 0.975),
        ("c", 0.708, 0.975),
        ("d", 0.018, 0.618),
        ("e", 0.600, 0.618),
    ]:
        fig.text(fx, fy, let, fontsize=9.2, fontweight="bold", color="#0F172A", ha="left", va="top")

    # Shared legend cleanly centered in dedicated bottom strip (zero overlap with x-labels!)
    h_gnn = plt.Line2D([], [], marker="o", color=COL_GNN, markeredgecolor="white", markersize=4.5, lw=1.2, label="vs. Geometry-only GNN")
    h_crd = plt.Line2D([], [], marker="s", color=COL_CRD, markeredgecolor="white", markersize=4.3, lw=1.2, label="vs. Coordinate residual")
    h_dia = plt.Line2D([], [], marker="D", color="#334155", markeredgecolor="white", markersize=4.4, lw=0, label="Counterfactual mean ± s.d. (10 seeds)")
    fig.legend(
        handles=[h_gnn, h_crd, h_dia],
        loc="lower center", bbox_to_anchor=(0.56, 0.012),
        ncol=3, frameon=False, fontsize=5.7, handletextpad=0.35, columnspacing=1.3
    )

    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    import sys
    build_figure5(out_pdf=sys.argv[1])
