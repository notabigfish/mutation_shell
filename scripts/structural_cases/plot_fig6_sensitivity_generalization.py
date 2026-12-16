#!/usr/bin/env python3
"""
Enhanced Figure 6: Sensitivity to alignment exclusion, release-time cluster holdout,
and decision-threshold variation for MuSRNet (Nature Communications double-column
standard: 180 x 134 mm, 300 DPI).

All values (735,370 alignment pairs, 159 temporal test clusters / 340,420 pairs,
and validation/test threshold sweeps) are extracted directly from sn-article.tex
(Sections 2.7, 2.9, 2.10) and sensitivity_and_generalization.pdf.

Outputs:
  - figure_sensitivity_generalization_enhanced.pdf  (vector PDF, editable TrueType text)
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec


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
        "legend.fontsize": 5.7,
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


def add_panel_label(ax, label, x=-0.22, y=1.15):
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=9.2, fontweight="bold",
        va="top", ha="left", color="#0F172A",
    )


def style_axis(ax, grid_axis="y"):
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1E293B")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.45, linestyle="-", zorder=0)
        ax.set_axisbelow(True)


def build_figure6(out_pdf="figures/figure_sensitivity_generalization_v2.pdf"):
    configure_nature_style()

    COL_MUSR = "#B80F3A"   # Deep crimson (MuSRNet / default 4 A)
    COL_GNN  = "#0D9488"   # Teal (Geometry GNN)
    COL_BASE = "#94A3B8"   # Slate gray (All residues / empirical priors)
    COL_WARN = "#D97706"   # Amber (8 A exclusion / validation curve)
    COL_TEST = "#1D4ED8"   # Royal blue (Test curve)

    # Canvas: 180 mm x 134 mm
    fig = plt.figure(figsize=(180 / 25.4, 134 / 25.4), facecolor="white")
    outer = GridSpec(
        2, 1, figure=fig,
        height_ratios=[0.95, 1.12],
        hspace=0.46,
        left=0.085, right=0.985, top=0.925, bottom=0.085,
    )

    # =========================================================================
    # ROW 1: Alignment sensitivity across 735,370 pairs (Panels a, b, c, d)
    # =========================================================================
    row1 = GridSpecFromSubplotSpec(
        1, 4, subplot_spec=outer[0],
        width_ratios=[0.88, 0.92, 1.12, 1.12], wspace=0.46
    )

    # Panel a: Mean absolute label difference vs all-residue alignment
    ax_a = fig.add_subplot(row1[0])
    style_axis(ax_a, "y")
    add_panel_label(ax_a, "a", x=-0.42, y=1.18)

    xa = np.array([0, 1])
    ya = [0.009, 0.021]  # 0.00905 and 0.02095 A
    bars_a = ax_a.bar(xa, ya, width=0.52, color=[COL_MUSR, COL_WARN], zorder=3)
    for b, v in zip(bars_a, ya):
        ax_a.text(b.get_x() + b.get_width() / 2, v + 0.0007, f"{v:.3f} Å",
                  ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#0F172A")
    ax_a.text(0, 0.0042, "r = 0.9998", ha="center", va="center", fontsize=5.1, color="white", fontweight="bold")
    ax_a.set_ylim(0, 0.0255)
    ax_a.set_yticks([0.000, 0.010, 0.020])
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(["Excl.\n4 Å", "Excl.\n8 Å"], fontsize=5.8)
    ax_a.set_ylabel("Mean label diff. (Å)", fontsize=6.0, labelpad=1.5)
    ax_a.set_title("Label deviation", fontsize=6.6, fontweight="bold", pad=6)

    # Panel b: Perturbed-label Jaccard & response-class disagreement
    ax_b = fig.add_subplot(row1[1])
    style_axis(ax_b, "y")
    add_panel_label(ax_b, "b", x=-0.42, y=1.18)

    yb = [0.977, 0.951]  # 0.97687 and 0.95143
    bars_b = ax_b.bar(xa, yb, width=0.52, color=[COL_MUSR, COL_WARN], zorder=3)
    for b, v, dis in zip(bars_b, yb, ["0.20%", "0.44%"]):
        ax_b.text(b.get_x() + b.get_width() / 2, v + 0.0022, f"{v:.3f}",
                  ha="center", va="bottom", fontsize=5.7, fontweight="bold", color="#0F172A")
        ax_b.text(b.get_x() + b.get_width() / 2, v - 0.012, f"class Δ\n{dis}",
                  ha="center", va="top", fontsize=5.1, color="white", fontweight="bold", linespacing=1.05)
    ax_b.set_ylim(0.935, 1.005)
    ax_b.set_yticks([0.94, 0.97, 1.00])
    ax_b.set_xticks(xa)
    ax_b.set_xticklabels(["Excl.\n4 Å", "Excl.\n8 Å"], fontsize=5.8)
    ax_b.set_ylabel("Perturbed Jaccard", fontsize=6.0, labelpad=1.5)
    ax_b.set_title("Label agreement", fontsize=6.6, fontweight="bold", pad=6)

    # Panel c: Cluster Shell-MAE across 3 alignment protocols
    ax_c = fig.add_subplot(row1[2])
    style_axis(ax_c, "y")
    add_panel_label(ax_c, "c", x=-0.34, y=1.18)

    xc = np.array([0, 1, 2])
    yc = [0.602, 0.606, 0.633]
    bars_c = ax_c.bar(xc, yc, width=0.54, color=[COL_BASE, COL_MUSR, COL_WARN], zorder=3)
    for b, v in zip(bars_c, yc):
        ax_c.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}",
                  ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#0F172A")
    # Significance brackets from Section 2.7
    ax_c.plot([0, 0, 1, 1], [0.652, 0.662, 0.662, 0.652], color="#475569", lw=0.6)
    ax_c.text(0.5, 0.666, "P = 0.498 (n.s.)", ha="center", va="bottom", fontsize=5.1, color="#475569")
    ax_c.plot([0, 0, 2, 2], [0.706, 0.716, 0.716, 0.706], color=COL_WARN, lw=0.65)
    ax_c.text(1.0, 0.720, r"$P = 6.1\times 10^{-5}$", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#B45309")

    ax_c.set_ylim(0.50, 0.765)
    ax_c.set_yticks([0.50, 0.60, 0.70])
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["All\nres.", "Excl.\n4 Å", "Excl.\n8 Å"], fontsize=5.7)
    ax_c.set_ylabel("Cluster shell-MAE (Å)", fontsize=6.0, labelpad=1.5)
    ax_c.set_title("Alignment MAE", fontsize=6.6, fontweight="bold", pad=6)

    # Panel d: Cluster AUPRC across 3 alignment protocols
    ax_d = fig.add_subplot(row1[3])
    style_axis(ax_d, "y")
    add_panel_label(ax_d, "d", x=-0.34, y=1.18)

    yd = [0.292, 0.293, 0.287]
    bars_d = ax_d.bar(xc, yd, width=0.54, color=[COL_BASE, COL_MUSR, COL_WARN], zorder=3)
    for b, v in zip(bars_d, yd):
        ax_d.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}",
                  ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#0F172A")
    ax_d.set_ylim(0.24, 0.312)
    ax_d.set_yticks([0.25, 0.28, 0.31])
    ax_d.set_xticks(xc)
    ax_d.set_xticklabels(["All\nres.", "Excl.\n4 Å", "Excl.\n8 Å"], fontsize=5.7)
    ax_d.set_ylabel("Cluster AUPRC", fontsize=6.0, labelpad=1.5)
    ax_d.set_title("Alignment AUPRC", fontsize=6.6, fontweight="bold", pad=6)

    # =========================================================================
    # ROW 2: Temporal holdout (e, f) & Decision-threshold sensitivity (g, h)
    # =========================================================================
    row2 = GridSpecFromSubplotSpec(
        1, 4, subplot_spec=outer[1],
        width_ratios=[1.12, 1.05, 1.15, 1.15], wspace=0.44
    )

    models_t = ["MuSRNet", "Geometry\nGNN", "Shell\nmean", "Mut.-type\nshell mean"]
    cols_t = [COL_MUSR, COL_GNN, "#64748B", "#94A3B8"]
    yt = np.arange(len(models_t))[::-1]

    # Panel e: Latest-release holdout Shell-MAE (horizontal ranked bars)
    ax_e = fig.add_subplot(row2[0])
    style_axis(ax_e, "x")
    add_panel_label(ax_e, "e", x=-0.46, y=1.15)

    vals_e = [0.670, 0.685, 0.853, 0.887]
    bars_e = ax_e.barh(yt, vals_e, height=0.56, color=cols_t, zorder=3)
    for b, v in zip(bars_e, vals_e):
        ax_e.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                  va="center", ha="left", fontsize=5.6,
                  fontweight=("bold" if v == 0.670 else "normal"), color="#0F172A")
    ax_e.text(0.48, 2.35, "Δ = −0.015 Å\n(P = 0.161)", fontsize=5.1, color="#0F766E", ha="left", va="center")
    ax_e.set_xlim(0.45, 0.99)
    ax_e.set_xticks([0.50, 0.70, 0.90])
    ax_e.set_yticks(yt)
    ax_e.set_yticklabels(models_t, fontsize=5.6, linespacing=1.05)
    ax_e.set_xlabel("Cluster shell-MAE (Å) ↓", fontsize=5.9, labelpad=2.0)
    ax_e.set_title("Temporal holdout MAE\n(159 test clusters)", fontsize=6.3, fontweight="bold", pad=5)

    # Panel f: Latest-release holdout AUPRC
    ax_f = fig.add_subplot(row2[1])
    style_axis(ax_f, "x")
    add_panel_label(ax_f, "f", x=-0.20, y=1.15)

    vals_f = [0.374, 0.360, 0.185, 0.180]
    ax_f.axvline(0.1126, color="#475569", linestyle=":", linewidth=0.8, zorder=2)
    bars_f = ax_f.barh(yt, vals_f, height=0.56, color=cols_t, zorder=3)
    for b, v in zip(bars_f, vals_f):
        ax_f.text(v + 0.010, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                  va="center", ha="left", fontsize=5.6,
                  fontweight=("bold" if v == 0.374 else "normal"), color="#0F172A")
    ax_f.text(0.122, 0.12, "Prev.\n11.3%", fontsize=4.9, color="#475569", ha="left", va="bottom", linespacing=1.02)
    ax_f.set_xlim(0.05, 0.46)
    ax_f.set_xticks([0.10, 0.25, 0.40])
    ax_f.set_yticks(yt)
    ax_f.set_yticklabels([])
    ax_f.set_xlabel("Cluster AUPRC ↑", fontsize=5.9, labelpad=2.0)
    ax_f.set_title("Temporal holdout AUPRC\n(340,420 pairs)", fontsize=6.3, fontweight="bold", pad=5)

    # Panels g & h: Decision-threshold sensitivity curves
    thr_val  = np.array([0.02, 0.05, 0.10, 0.20, 0.30, 0.50])
    rad_val  = np.array([13.92, 13.81, 13.81, 14.40, 15.93, 20.41])
    f1_val   = np.array([0.2094, 0.2094, 0.2094, 0.2083, 0.2059, 0.1833])

    thr_test = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70])
    rad_test = np.array([12.66, 14.77, 16.29, 18.28, 19.83, 22.08, 23.49])
    f1_test  = np.array([0.2149, 0.2148, 0.2144, 0.2110, 0.2001, 0.1749, 0.1553])

    # Panel g: Derived radius MAE vs probability threshold
    ax_g = fig.add_subplot(row2[2])
    style_axis(ax_g, "both")
    add_panel_label(ax_g, "g", x=-0.30, y=1.15)

    ax_g.axvspan(0.04, 0.11, color="#FEF3C7", alpha=0.65, zorder=0)
    ax_g.plot(thr_val, rad_val, marker="o", markersize=3.3, lw=1.25, color=COL_WARN, label="Validation", zorder=4)
    ax_g.plot(thr_test, rad_test, marker="s", markersize=3.1, lw=1.25, color=COL_TEST, label="Test", zorder=4)

    ax_g.text(0.11, 12.15, "12.66 Å", fontsize=5.2, fontweight="bold", color=COL_TEST, ha="left", va="top")
    ax_g.text(0.69, 23.85, "23.49 Å", fontsize=5.2, fontweight="bold", color=COL_TEST, ha="right", va="bottom")
    ax_g.text(0.49, 20.85, "20.41 Å", fontsize=5.1, color="#B45309", ha="right", va="bottom")

    ax_g.set_xlim(0.0, 0.74)
    ax_g.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax_g.set_ylim(11.2, 25.2)
    ax_g.set_yticks([12, 16, 20, 24])
    ax_g.set_xlabel(r"Probability threshold ($\hat{p}_i$)", fontsize=5.9, labelpad=2.0)
    ax_g.set_ylabel("Cluster radius MAE (Å) ↓", fontsize=5.9, labelpad=1.5)
    ax_g.set_title("Derived radius\n" + r"($\tau=1.0$ Å)", fontsize=6.3, fontweight="bold", pad=5)
    ax_g.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", borderpad=0.3, handletextpad=0.3, fontsize=5.3)

    # Panel h: Derived response class macro-F1 vs probability threshold
    ax_h = fig.add_subplot(row2[3])
    style_axis(ax_h, "both")
    add_panel_label(ax_h, "h", x=-0.32, y=1.15)

    ax_h.axvspan(0.04, 0.11, color="#FEF3C7", alpha=0.65, zorder=0)
    ax_h.plot(thr_val, f1_val, marker="o", markersize=3.3, lw=1.25, color=COL_WARN, label="Validation", zorder=4)
    ax_h.plot(thr_test, f1_test, marker="s", markersize=3.1, lw=1.25, color=COL_TEST, label="Test", zorder=4)

    ax_h.text(0.11, 0.2175, "0.215", fontsize=5.2, fontweight="bold", color=COL_TEST, ha="left", va="bottom")
    ax_h.text(0.69, 0.1525, "0.155", fontsize=5.2, fontweight="bold", color=COL_TEST, ha="right", va="top")
    ax_h.text(0.49, 0.180, "0.183", fontsize=5.1, color="#B45309", ha="right", va="top")

    ax_h.set_xlim(0.0, 0.74)
    ax_h.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax_h.set_ylim(0.145, 0.226)
    ax_h.set_yticks([0.15, 0.18, 0.21])
    ax_h.set_xlabel(r"Probability threshold ($\hat{p}_i$)", fontsize=5.9, labelpad=2.0)
    ax_h.set_ylabel("Cluster macro-F1 ↑", fontsize=5.9, labelpad=1.5)
    ax_h.set_title("Derived response class\n" + r"($R_c=8.0$ Å)", fontsize=6.3, fontweight="bold", pad=5)

    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    import sys
    build_figure6(out_pdf=sys.argv[1])
