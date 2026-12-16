#!/usr/bin/env python3
"""
V2 Figure 4: Response-head, training-objective, and graph-context ablations
for MuSRNet (Nature Communications double-column standard: 180 x 124 mm, 300 DPI).

All values are taken directly from held-out evaluations reported in sn-article.tex
(Section 2.2 & Section 2.5). Zero synthetic or interpolated metrics are used.

Outputs:
  - figure_response_ablation_v2.pdf  (vector PDF, editable TrueType text)
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import matplotlib.patches as mpatches
import argparse
from pathlib import Path


def configure_nature_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "font.size": 6.6,
        "axes.titlesize": 7.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 6.6,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.1,
        "legend.fontsize": 5.9,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def add_panel_label(ax, label, x=-0.16, y=1.14):
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=9.2, fontweight="bold",
        va="top", ha="left", color="#0F172A",
    )


def style_axis(ax, grid_axis="x"):
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1E293B")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.5, linestyle="-", zorder=0)
        ax.set_axisbelow(True)


def build_figure4(out_dir, out_prefix="figure_response_ablation_v2"):
    configure_nature_style()

    # Palette consistent with MuSRNet manuscript (colorblind-safe)
    COL_FULL = "#B80F3A"    # Deep crimson (Full MuSRNet)
    COL_HURD = "#D97706"    # Warm amber (Pure hurdle)
    COL_DIR  = "#7C3AED"    # Muted violet (Direct displacement)
    COL_GLOB = "#64748B"    # Slate gray (Global loss)
    COL_GNN  = "#0D9488"    # Teal (Geometry-only GNN)
    COL_CRD  = "#2563EB"    # Royal blue (Coordinate residual)
    COL_ESM  = "#94A3B8"    # Light slate (ESM-only MLP)
    COL_NOCM = "#94A3B8"    # Without graph context c_m

    # Exact metrics from sn-article.tex (Section 2.5)
    variants = [
        "Full: bg+excess",
        "Pure hurdle",
        "Direct disp.",
        "Full: bg+excess",
    ]
    var_colors  = [COL_FULL, COL_HURD, COL_DIR, COL_GLOB]
    pooled_mae  = [0.317, 0.329, 0.342, 0.329]
    cluster_mae = [0.626, 0.654, 0.638, 0.652]
    pooled_ap   = [0.159, 0.161, 0.152, 0.157]
    cluster_ap  = [0.366, 0.374, 0.355, 0.349]

    # Canvas: 180 mm x 124 mm (Nature Communications double-column)
    fig = plt.figure(figsize=(220 / 25.4, 150 / 25.4), facecolor="white")

    outer = GridSpec(
        2, 1, figure=fig,
        height_ratios=[1.02, 1.05],
        hspace=0.44,
        left=0.125, right=0.985, top=0.925, bottom=0.095,
    )

    # -------------------------------------------------------------------------
    # ROW 1: a (Shell-MAE), b (AUPRC), c (Paired cluster effect sizes)
    # -------------------------------------------------------------------------
    row1 = GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer[0],
        width_ratios=[1.16, 1.16, 1.24], wspace=0.44
    )
    gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=row1[0], wspace=0.16)
    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=row1[1], wspace=0.16)

    y_pos = np.arange(len(variants))[::-1]  # Full at top

    def plot_lollipop_pair(gs_sub, vals_left, vals_right, ref_l, ref_r,
                           xlim_l, xlim_r, xticks_l, xticks_r,
                           title_l, title_r, panel_let, show_ylabels=True):
        ax_l = fig.add_subplot(gs_sub[0])
        ax_r = fig.add_subplot(gs_sub[1])

        for ax, vals, ref, xl, xt, tit, is_left in [
            (ax_l, vals_left, ref_l, xlim_l, xticks_l, title_l, True),
            (ax_r, vals_right, ref_r, xlim_r, xticks_r, title_r, False),
        ]:
            style_axis(ax, "x")
            ax.axvline(ref, color=COL_FULL, linestyle=":", linewidth=0.9, zorder=1)
            span = xl[1] - xl[0]
            for idx, (y, v, c) in enumerate(zip(y_pos, vals, var_colors)):
                ax.plot([ref, v], [y, y], color=c, linewidth=1.65, alpha=0.85, zorder=2)
                ax.scatter([v], [y], color=c, s=34, edgecolor="white", linewidth=0.55, zorder=4)
                # Always place text OUTSIDE the dot (away from stem) to prevent overlap
                if v >= ref:
                    ax.text(
                        v + 0.055 * span, y, f"{v:.3f}", va="center", ha="left",
                        fontsize=5.8, fontweight=("bold" if idx == 0 else "normal"),
                        color=(COL_FULL if idx == 0 else "#1E293B"),
                    )
                else:
                    ax.text(
                        v - 0.055 * span, y, f"{v:.3f}", va="center", ha="right",
                        fontsize=5.8, color="#1E293B",
                    )

            ax.set_xlim(xl)
            ax.set_xticks(xt)
            ax.set_ylim(-0.55, 3.55)
            ax.set_yticks(y_pos)
            if is_left and show_ylabels:
                ax.set_yticklabels(variants, fontsize=6.0, linespacing=1.08)
            else:
                ax.set_yticklabels([])
            ax.set_title(tit, fontsize=6.7, fontweight="bold", pad=5, color="#0F172A")

        add_panel_label(ax_l, panel_let, x=(-0.82 if show_ylabels else -0.18), y=1.16)
        return ax_l, ax_r

    plot_lollipop_pair(
        gs_a, pooled_mae, cluster_mae, 0.317, 0.626,
        xlim_l=(0.310, 0.360), xlim_r=(0.618, 0.678),
        xticks_l=[0.315, 0.335, 0.355], xticks_r=[0.625, 0.645, 0.665],
        title_l="Pooled MAE (Å)", title_r="Cluster MAE (Å)",
        panel_let="a", show_ylabels=True,
    )

    plot_lollipop_pair(
        gs_b, pooled_ap, cluster_ap, 0.159, 0.366,
        xlim_l=(0.136, 0.172), xlim_r=(0.324, 0.395),
        xticks_l=[0.144, 0.156, 0.168], xticks_r=[0.335, 0.365, 0.395],
        title_l="Pooled AUPRC", title_r="Cluster AUPRC",
        panel_let="b", show_ylabels=False,
    )

    # Panel c: Paired cluster-level Shell-MAE differences (Full - Variant)
    ax_c = fig.add_subplot(row1[2])
    style_axis(ax_c, "x")
    add_panel_label(ax_c, "c", x=-0.34, y=1.16)

    ax_c.axvspan(-0.074, 0.0, color="#FFF1F2", alpha=0.55, zorder=0)
    ax_c.axvline(0.0, color="#334155", linestyle="--", linewidth=0.85, zorder=1)

    c_labels = ["vs. Global loss", "vs. Pure hurdle", "vs. Direct disp."]
    c_y = np.array([2, 1, 0])

    # 1. Global loss: -0.026, 95% CI [-0.049, -0.003], P = 1.6e-5
    ax_c.errorbar(
        -0.026, 2, xerr=[[0.049 - 0.026], [0.026 - 0.003]],
        fmt="o", color=COL_FULL, ecolor=COL_FULL, elinewidth=1.4, capsize=2.6, capthick=1.1,
        markersize=5.0, markeredgecolor="white", markeredgewidth=0.5, zorder=4
    )
    ax_c.text(-0.032, 2.22, r"$-$0.026 Å  ($P = 1.6\times 10^{-5}$)", ha="center", va="bottom",
              fontsize=5.8, fontweight="bold", color=COL_FULL)

    # 2. Pure hurdle: -0.029, 95% CI [-0.065, -0.002], P = 0.238
    ax_c.errorbar(
        -0.029, 1, xerr=[[0.065 - 0.029], [0.029 - 0.002]],
        fmt="o", color=COL_HURD, ecolor=COL_HURD, elinewidth=1.4, capsize=2.6, capthick=1.1,
        markersize=5.0, markeredgecolor="white", markeredgewidth=0.5, zorder=4
    )
    ax_c.text(-0.033, 1.22, r"$-$0.029 Å  ($P = 0.238$)", ha="center", va="bottom",
              fontsize=5.7, color="#92400E")

    # 3. Direct displacement: -0.013, 95% CI spans zero (reported qualitatively in text)
    ax_c.scatter([-0.013], [0], facecolors="white", edgecolors=COL_DIR, linewidths=1.3, s=30, zorder=4)
    ax_c.text(-0.036, 0.22, r"$-$0.013 Å  (95% CI spans 0)", ha="center", va="bottom",
              fontsize=5.6, color="#5B21B6", style="italic")

    ax_c.set_xlim(-0.074, 0.014)
    ax_c.set_xticks([-0.06, -0.04, -0.02, 0.00])
    ax_c.set_ylim(-0.58, 2.76)
    ax_c.set_yticks(c_y)
    ax_c.set_yticklabels(c_labels, fontsize=5.9, linespacing=1.08)
    ax_c.set_xlabel(r"$\Delta$ cluster shell-MAE: Full $-$ variant (Å)", fontsize=6.2, labelpad=2.5)
    ax_c.set_title("Paired cluster effect (n = 221)", fontsize=6.7, fontweight="bold", pad=5)
    ax_c.text(-0.071, -0.46, "← Favours Full MuSRNet", fontsize=5.5, color=COL_FULL, fontweight="bold", ha="left")

    # -------------------------------------------------------------------------
    # ROW 2: d (Pareto frontier), e (c_m val pooled), f (c_m cluster-avg)
    # -------------------------------------------------------------------------
    row2 = GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer[1],
        width_ratios=[1.52, 1.00, 1.00], wspace=0.38
    )

    # Panel d: Cluster Shell-MAE vs Cluster AUPRC Pareto plane
    ax_d = fig.add_subplot(row2[0])
    style_axis(ax_d, "both")
    add_panel_label(ax_d, "d", x=-0.20, y=1.14)

    # Subtle dashed Pareto front connecting Full & Pure hurdle
    ax_d.plot([0.626, 0.654], [0.366, 0.374], linestyle="--", color="#94A3B8", linewidth=0.95, zorder=2)

    # Vector arrow: Global loss -> Full shell-balanced
    ax_d.annotate(
        "", xy=(0.6275, 0.3652), xytext=(0.6508, 0.3500),
        arrowprops=dict(arrowstyle="-|>", color=COL_FULL, lw=1.3, mutation_scale=8.5, shrinkA=2, shrinkB=2),
        zorder=3
    )

    # Plot markers first
    markers = [
        (0.626, 0.366, COL_FULL, "o", 56),  # Full MuSRNet
        (0.654, 0.374, COL_HURD, "o", 40),  # Pure hurdle
        (0.638, 0.355, COL_DIR,  "o", 38),  # Direct disp.
        (0.652, 0.349, COL_GLOB, "o", 38),  # Global loss
        (0.632, 0.333, COL_GNN,  "s", 32),  # Geometry GNN
        (0.747, 0.339, COL_CRD,  "s", 32),  # Coord. residual
        (0.660, 0.283, COL_ESM,  "D", 28),  # ESM-only MLP
    ]
    for x, y, c, mk, sz in markers:
        ax_d.scatter([x], [y], color=c, marker=mk, s=sz, edgecolor="white", linewidth=0.6, zorder=5)

    # Carefully spaced, zero-collision annotations with thin leader lines where dense
    ax_d.annotate(
        "Full MuSRNet", xy=(0.626, 0.366), xytext=(0.611, 0.376),
        fontsize=5.8, fontweight="bold", color=COL_FULL, ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=COL_FULL, lw=0.55, shrinkA=1, shrinkB=4)
    )
    ax_d.text(0.660, 0.376, "Pure hurdle", fontsize=5.8, color="#92400E", ha="left", va="center")
    ax_d.annotate(
        "Direct disp.", xy=(0.638, 0.355), xytext=(0.680, 0.365),
        fontsize=5.7, color="#5B21B6", ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55, shrinkA=1, shrinkB=3)
    )
    ax_d.annotate(
        "Global loss", xy=(0.652, 0.349), xytext=(0.680, 0.349),
        fontsize=5.7, color="#475569", ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55, shrinkA=1, shrinkB=3)
    )
    # Shell-balance vector callout in wide-open middle-right space
    ax_d.annotate(
        "Shell balance\n(−0.026 Å, +0.017 AP)",
        xy=(0.640, 0.3575), xytext=(0.682, 0.317),
        fontsize=5.5, fontweight="bold", color=COL_FULL, ha="left", va="center", linespacing=1.08,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF1F2", edgecolor="#FECDD3", lw=0.5),
        arrowprops=dict(arrowstyle="->", color=COL_FULL, lw=0.65, connectionstyle="arc3,rad=-0.12", shrinkB=3)
    )
    ax_d.text(0.637, 0.330, "Geometry GNN", fontsize=5.7, color="#0F766E", ha="left", va="center")
    ax_d.text(0.752, 0.348, "Coord. residual", fontsize=5.7, color="#1D4ED8", ha="right", va="center")
    ax_d.text(0.665, 0.283, "ESM-only MLP", fontsize=5.7, color="#475569", ha="left", va="center")

    # # Better corner indicator in clean top-left
    # ax_d.annotate(
    #     "Better", xy=(0.612, 0.391), xytext=(0.632, 0.388),
    #     fontsize=5.6, fontweight="bold", color="#0F766E", ha="center", va="center",
    #     arrowprops=dict(arrowstyle="-|>", color="#0F766E", lw=0.9, mutation_scale=7)
    # )

    ax_d.set_xlim(0.608, 0.760)
    ax_d.set_ylim(0.272, 0.398)
    ax_d.set_xticks([0.62, 0.65, 0.68, 0.71, 0.74])
    ax_d.set_yticks([0.28, 0.31, 0.34, 0.37])
    ax_d.set_xlabel("Cluster-average shell-MAE (Å)", fontsize=6.2, labelpad=2.5)
    ax_d.set_ylabel("Cluster-average AUPRC", fontsize=6.2, labelpad=2.5)
    ax_d.set_title("Accuracy–localization Pareto trade-off", fontsize=6.7, fontweight="bold", pad=5)

    h_ab = plt.Line2D([], [], marker="o", color="w", markerfacecolor="#334155", markersize=4.6, label="Ablations")
    h_bl = plt.Line2D([], [], marker="s", color="w", markerfacecolor="#334155", markersize=4.2, label="Baselines")
    ax_d.legend(handles=[h_ab, h_bl], loc="lower right", frameon=True, facecolor="white",
                edgecolor="#E2E8F0", borderpad=0.35, handletextpad=0.3)

    # Helper for Panels e and f: Graph-level mutation context c_m ablation
    def plot_context_ablation(slot, mae_vals, ap_vals, mae_ylim, ap_ylim, panel_let, title_str,
                              mae_delta_txt, ap_delta_txt, highlight_sig=True):
        # Generous wspace=0.52 so right y-ticks never touch left bars; put metric names as clean sub-titles!
        sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=slot, wspace=0.60)
        ax1 = fig.add_subplot(sub[0])
        ax2 = fig.add_subplot(sub[1])

        x_bar = np.array([0, 1])
        bar_cols = [COL_FULL, COL_NOCM]
        bar_lbls = [r"$+\,c_m$", r"$-\,c_m$"]

        for ax, vals, yl, sub_tit, delta_txt in [
            (ax1, mae_vals, mae_ylim, "Shell-MAE (Å) ↓", mae_delta_txt),
            (ax2, ap_vals,  ap_ylim,  "AUPRC ↑",          ap_delta_txt),
        ]:
            style_axis(ax, "y")
            bars = ax.bar(x_bar, vals, width=0.56, color=bar_cols, edgecolor="none", zorder=3)
            span = yl[1] - yl[0]
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2, v + span * 0.025,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=5.7,
                    fontweight=("bold" if b is bars[0] else "normal"), color="#0F172A"
                )

            y_top = max(vals) + span * 0.14
            ax.plot([0, 0, 1, 1],
                    [y_top - span * 0.025, y_top, y_top, y_top - span * 0.025],
                    color="#475569", linewidth=0.65)
            d_col = COL_FULL if highlight_sig else "#64748B"
            ax.text(0.5, y_top + span * 0.02, delta_txt, ha="center", va="bottom",
                    fontsize=5.6, fontweight=("bold" if highlight_sig else "normal"), color=d_col)

            ax.set_ylim(yl)
            ax.set_xticks(x_bar)
            ax.set_xticklabels(bar_lbls, fontsize=6.3)
            ax.set_title(sub_tit, fontsize=6.0, fontweight="normal", color="#334155", pad=3)

        pos1 = ax1.get_position()
        pos2 = ax2.get_position()
        cx = (pos1.x0 + pos2.x1) / 2.0
        fig.text(cx, pos1.y1 + 0.036, title_str, ha="center", va="bottom",
                 fontsize=6.7, fontweight="bold", color="#0F172A")
        add_panel_label(ax1, panel_let, x=-0.46, y=1.22)
        return ax1, ax2

    plot_context_ablation(
        row2[1],
        mae_vals=[0.273, 0.365], ap_vals=[0.189, 0.134],
        mae_ylim=(0.0, 0.47), ap_ylim=(0.0, 0.25),
        panel_let="e", title_str=r"Context $c_m$ ablation (val pooled)",
        mae_delta_txt=r"$+$0.092 Å", ap_delta_txt=r"$-$0.055",
        highlight_sig=True,
    )

    plot_context_ablation(
        row2[2],
        mae_vals=[0.637, 0.633], ap_vals=[0.360, 0.346],
        mae_ylim=(0.0, 0.82), ap_ylim=(0.0, 0.47),
        panel_let="f", title_str=r"Context $c_m$ ablation (cluster-avg)",
        mae_delta_txt="CI spans 0", ap_delta_txt="CI spans 0",
        highlight_sig=False,
    )

    p_plus  = mpatches.Patch(color=COL_FULL, label=r"w/ graph context $c_m$")
    p_minus = mpatches.Patch(color=COL_NOCM, label=r"w/o graph context $c_m$")
    fig.legend(
        handles=[p_plus, p_minus],
        loc="lower right", bbox_to_anchor=(0.985, 0.008),
        ncol=2, frameon=False, fontsize=6.0, handlelength=1.1, columnspacing=1.2
    )

    fig.savefig(out_dir / f"{out_prefix}.pdf", format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {str(out_dir)}/{out_prefix}.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', type=Path, default='figures')
    parser.add_argument('--out_prefix', type=str, default="figure_response_ablation_v2")
    args = parser.parse_args()
    build_figure4(args.out_dir, args.out_prefix)
