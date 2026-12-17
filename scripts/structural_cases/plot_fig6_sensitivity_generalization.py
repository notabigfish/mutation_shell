#!/usr/bin/env python3
"""
V3 Figure 6: Sensitivity to alignment exclusion, release-time cluster holdout,
and decision-threshold variation for MuSRNet (Nature Communications double-column
standard: 180 x 134 mm, 300 DPI).


Fixes applied over v2:
  1. Panel a: moved "r = 0.9998" out of narrow crimson bar into clean two-line header
     above the bar (fixes horizontal text clipping).
  2. Panel b: moved "Δcls 0.20%" and "Δcls 0.44%" cleanly ABOVE both bars with expanded
     ylim (0.935, 1.012), fixing bottom-axis clipping of "class Δ 0.44%".
  3. Panel c: italicized P in "P = 0.498 (n.s.)" to match "P = 6.1 x 10^-5".
  4. Panel e: moved "Δ = -0.015 Å (P = 0.161)" to a clean right-side comparison bracket
     in open upper-right whitespace (fixes overlap with Geometry GNN bar).
  5. Panel f: raised ylim slightly to place "Prev. 11.3%" cleanly above the top bar
     beside the dotted prevalence line (fixes overlap with bottom gray bar).
  6. Panels g & h: refined endpoint label offsets ("12.66 Å", "20.41 Å", "0.155") for
     crisp clearance from spines and curves.

All values (735,370 alignment pairs, 159 temporal test clusters / 340,420 pairs,
and validation/test threshold sweeps) are extracted directly from sn-article.tex
(Sections 2.7, 2.9, 2.10) and sensitivity_and_generalization.pdf.

Outputs:
  - figure_sensitivity_generalization_v3.pdf  (vector PDF, editable TrueType text)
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
        "axes.labelsize": 6.1,
        "xtick.labelsize": 5.7,
        "ytick.labelsize": 5.8,
        "legend.fontsize": 5.6,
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


def style_axis(ax, grid_axis="y"):
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1E293B")
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E2E8F0", linewidth=0.45, linestyle="-", zorder=0)
        ax.set_axisbelow(True)


def build_figure6(out_pdf="figures/figure_sensitivity_generalization_v3.pdf"):
    configure_nature_style()

    COL_MUSR = "#B80F3A"
    COL_GNN  = "#0D9488"
    COL_BASE = "#94A3B8"
    COL_WARN = "#D97706"
    COL_TEST = "#1D4ED8"

    fig = plt.figure(figsize=(180 / 25.4, 134 / 25.4), facecolor="white")
    outer = GridSpec(
        2, 1, figure=fig,
        height_ratios=[0.95, 1.12],
        hspace=0.46,
        left=0.095, right=0.985, top=0.920, bottom=0.085,
    )

    # =========================================================================
    # ROW 1: Alignment sensitivity across 735,370 pairs (Panels a, b, c, d)
    # =========================================================================
    row1 = GridSpecFromSubplotSpec(
        1, 4, subplot_spec=outer[0],
        width_ratios=[0.90, 0.96, 1.12, 1.10], wspace=0.46
    )

    # Panel a: Mean absolute label difference (r = 0.9998 cleanly above bar!)
    ax_a = fig.add_subplot(row1[0])
    style_axis(ax_a, "y")

    xa = np.array([0, 1])
    ya = [0.009, 0.021]
    bars_a = ax_a.bar(xa, ya, width=0.50, color=[COL_MUSR, COL_WARN], zorder=3)
    ax_a.text(0, 0.009 + 0.0008, "0.009 Å\n" + r"($r = 0.9998$)",
              ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#0F172A", linespacing=1.10)
    ax_a.text(1, 0.021 + 0.0008, "0.021 Å",
              ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#0F172A")
    ax_a.set_ylim(0, 0.0265)
    ax_a.set_yticks([0.000, 0.010, 0.020])
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(["Excl.\n4 Å", "Excl.\n8 Å"], fontsize=5.7)
    ax_a.set_ylabel("Mean label diff. (Å)", fontsize=5.9, labelpad=1.5)
    ax_a.set_title("Label deviation", fontsize=6.6, fontweight="bold", pad=6)

    # Panel b: Perturbed-label Jaccard (Δclass labels cleanly ABOVE bars!)
    ax_b = fig.add_subplot(row1[1])
    style_axis(ax_b, "y")

    yb = [0.977, 0.951]
    bars_b = ax_b.bar(xa, yb, width=0.50, color=[COL_MUSR, COL_WARN], zorder=3)
    for x_i, v, dis in zip(xa, yb, ["0.20%", "0.44%"]):
        ax_b.text(x_i, v + 0.0022, f"{v:.3f}\n" + r"($\Delta$cls " + f"{dis})",
                  ha="center", va="bottom", fontsize=5.3, fontweight="bold", color="#0F172A", linespacing=1.10)
    ax_b.set_ylim(0.935, 1.012)
    ax_b.set_yticks([0.94, 0.97, 1.00])
    ax_b.set_xticks(xa)
    ax_b.set_xticklabels(["Excl.\n4 Å", "Excl.\n8 Å"], fontsize=5.7)
    ax_b.set_ylabel("Perturbed Jaccard", fontsize=5.9, labelpad=1.5)
    ax_b.set_title("Label agreement", fontsize=6.6, fontweight="bold", pad=6)

    # Panel c: Cluster Shell-MAE across 3 alignment protocols
    ax_c = fig.add_subplot(row1[2])
    style_axis(ax_c, "y")

    xc = np.array([0, 1, 2])
    yc = [0.602, 0.606, 0.633]
    bars_c = ax_c.bar(xc, yc, width=0.52, color=[COL_BASE, COL_MUSR, COL_WARN], zorder=3)
    for b, v in zip(bars_c, yc):
        ax_c.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}",
                  ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#0F172A")
    ax_c.plot([0, 0, 1, 1], [0.652, 0.662, 0.662, 0.652], color="#475569", lw=0.6)
    ax_c.text(0.5, 0.666, r"$P = 0.498$ (n.s.)", ha="center", va="bottom", fontsize=5.1, color="#475569")
    ax_c.plot([0, 0, 2, 2], [0.706, 0.716, 0.716, 0.706], color=COL_WARN, lw=0.65)
    ax_c.text(1.0, 0.720, r"$P = 6.1\times 10^{-5}$", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#B45309")

    ax_c.set_ylim(0.50, 0.768)
    ax_c.set_yticks([0.50, 0.60, 0.70])
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["All\nres.", "Excl.\n4 Å", "Excl.\n8 Å"], fontsize=5.7)
    ax_c.set_ylabel("Cluster shell-MAE (Å)", fontsize=5.9, labelpad=1.5)
    ax_c.set_title("Alignment MAE", fontsize=6.6, fontweight="bold", pad=6)

    # Panel d: Cluster AUPRC across 3 alignment protocols
    ax_d = fig.add_subplot(row1[3])
    style_axis(ax_d, "y")

    yd = [0.292, 0.293, 0.287]
    bars_d = ax_d.bar(xc, yd, width=0.52, color=[COL_BASE, COL_MUSR, COL_WARN], zorder=3)
    for b, v in zip(bars_d, yd):
        ax_d.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}",
                  ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#0F172A")
    ax_d.set_ylim(0.24, 0.312)
    ax_d.set_yticks([0.25, 0.28, 0.31])
    ax_d.set_xticks(xc)
    ax_d.set_xticklabels(["All\nres.", "Excl.\n4 Å", "Excl.\n8 Å"], fontsize=5.7)
    ax_d.set_ylabel("Cluster AUPRC", fontsize=5.9, labelpad=1.5)
    ax_d.set_title("Alignment AUPRC", fontsize=6.6, fontweight="bold", pad=6)

    # =========================================================================
    # ROW 2: Temporal holdout (e, f) & Decision-threshold sensitivity (g, h)
    # =========================================================================
    row2 = GridSpecFromSubplotSpec(
        1, 4, subplot_spec=outer[1],
        width_ratios=[1.22, 1.04, 1.12, 1.12], wspace=0.40
    )

    models_t = ["MuSRNet", "Geometry\nGNN", "Shell\nmean", "Mut.-type\nshell mean"]
    cols_t = [COL_MUSR, COL_GNN, "#64748B", "#94A3B8"]
    yt = np.arange(len(models_t))[::-1]  # 3, 2, 1, 0

    # Panel e: Latest-release holdout Shell-MAE (clean right-side bracket in empty space!)
    ax_e = fig.add_subplot(row2[0])
    style_axis(ax_e, "x")

    vals_e = [0.670, 0.685, 0.853, 0.887]
    bars_e = ax_e.barh(yt, vals_e, height=0.54, color=cols_t, zorder=3)
    for b, v in zip(bars_e, vals_e):
        ax_e.text(v + 0.014, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                  va="center", ha="left", fontsize=5.5,
                  fontweight=("bold" if v == 0.670 else "normal"), color="#0F172A")

    # Clean vertical bracket on RIGHT side of bars 3 & 2 (x = 0.83) — 100% whitespace!
    xb = 0.835
    ax_e.plot([xb - 0.018, xb, xb, xb - 0.018], [3.0, 3.0, 2.0, 2.0], color="#0F766E", lw=0.75)
    ax_e.text(xb + 0.016, 2.5, r"$\Delta = -0.015$ Å" + "\n" + r"($P = 0.161$)",
              fontsize=5.0, color="#0F766E", fontweight="bold", ha="left", va="center", linespacing=1.12)

    ax_e.set_xlim(0.45, 1.07)
    ax_e.set_ylim(-0.55, 3.80)
    ax_e.set_xticks([0.50, 0.70, 0.90])
    ax_e.set_yticks(yt)
    ax_e.set_yticklabels(models_t, fontsize=5.5, linespacing=1.05)
    ax_e.set_xlabel("Cluster shell-MAE (Å) ↓", fontsize=5.8, labelpad=2.0)
    ax_e.set_title("Temporal holdout MAE\n(159 test clusters)", fontsize=6.3, fontweight="bold", pad=5)

    # Panel f: Latest-release holdout AUPRC (Prev. 11.3% cleanly ABOVE top bar!)
    ax_f = fig.add_subplot(row2[1])
    style_axis(ax_f, "x")

    vals_f = [0.374, 0.360, 0.185, 0.180]
    ax_f.axvline(0.1126, color="#475569", linestyle=":", linewidth=0.85, zorder=2)
    bars_f = ax_f.barh(yt, vals_f, height=0.54, color=cols_t, zorder=3)
    for b, v in zip(bars_f, vals_f):
        ax_f.text(v + 0.010, b.get_y() + b.get_height() / 2, f"{v:.3f}",
                  va="center", ha="left", fontsize=5.5,
                  fontweight=("bold" if v == 0.374 else "normal"), color="#0F172A")
    # Placed cleanly in empty top strip above top bar!
    ax_f.text(0.123, 3.55, "Prev. 11.3%", fontsize=5.1, color="#475569", fontweight="bold", ha="left", va="center")

    ax_f.set_xlim(0.05, 0.465)
    ax_f.set_ylim(-0.55, 3.80)
    ax_f.set_xticks([0.10, 0.25, 0.40])
    ax_f.set_yticks(yt)
    ax_f.set_yticklabels([])
    ax_f.set_xlabel("Cluster AUPRC ↑", fontsize=5.8, labelpad=2.0)
    ax_f.set_title("Temporal holdout AUPRC\n(340,420 pairs)", fontsize=6.3, fontweight="bold", pad=5)

    # Panels g & h: Decision-threshold sensitivity curves
    thr_val  = np.array([0.02, 0.05, 0.10, 0.20, 0.30, 0.50])
    rad_val  = np.array([13.92, 13.81, 13.81, 14.40, 15.93, 20.41])
    f1_val   = np.array([0.2094, 0.2094, 0.2094, 0.2083, 0.2059, 0.1833])

    thr_test = np.array([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70])
    rad_test = np.array([12.66, 14.77, 16.29, 18.28, 19.83, 22.08, 23.49])
    f1_test  = np.array([0.2149, 0.2148, 0.2144, 0.2110, 0.2001, 0.1749, 0.1553])

    ax_g = fig.add_subplot(row2[2])
    style_axis(ax_g, "both")
    ax_g.axvspan(0.04, 0.11, color="#FEF3C7", alpha=0.65, zorder=0)
    ax_g.plot(thr_val, rad_val, marker="o", markersize=3.2, lw=1.25, color=COL_WARN, label="Validation", zorder=4)
    ax_g.plot(thr_test, rad_test, marker="s", markersize=3.0, lw=1.25, color=COL_TEST, label="Test", zorder=4)

    ax_g.text(0.14, 12.45, "12.66 Å", fontsize=5.1, fontweight="bold", color=COL_TEST, ha="left", va="center")
    ax_g.text(0.67, 23.85, "23.49 Å", fontsize=5.1, fontweight="bold", color=COL_TEST, ha="right", va="bottom")
    ax_g.text(0.46, 20.85, "20.41 Å", fontsize=5.0, color="#B45309", ha="right", va="bottom")

    ax_g.set_xlim(0.0, 0.74)
    ax_g.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax_g.set_ylim(11.2, 25.4)
    ax_g.set_yticks([12, 16, 20, 24])
    ax_g.set_xlabel(r"Probability threshold ($\hat{p}_i$)", fontsize=5.8, labelpad=2.0)
    ax_g.set_ylabel("Cluster radius MAE (Å) ↓", fontsize=5.8, labelpad=1.5)
    ax_g.set_title("Derived radius\n" + r"($\tau=1.0$ Å)", fontsize=6.3, fontweight="bold", pad=5)
    ax_g.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", borderpad=0.28, handletextpad=0.3, fontsize=5.2)

    ax_h = fig.add_subplot(row2[3])
    style_axis(ax_h, "both")
    ax_h.axvspan(0.04, 0.11, color="#FEF3C7", alpha=0.65, zorder=0)
    ax_h.plot(thr_val, f1_val, marker="o", markersize=3.2, lw=1.25, color=COL_WARN, label="Validation", zorder=4)
    ax_h.plot(thr_test, f1_test, marker="s", markersize=3.0, lw=1.25, color=COL_TEST, label="Test", zorder=4)

    ax_h.text(0.11, 0.2178, "0.215", fontsize=5.1, fontweight="bold", color=COL_TEST, ha="left", va="bottom")
    ax_h.text(0.655, 0.1535, "0.155", fontsize=5.1, fontweight="bold", color=COL_TEST, ha="right", va="center")
    ax_h.text(0.47, 0.180, "0.183", fontsize=5.0, color="#B45309", ha="right", va="top")

    ax_h.set_xlim(0.0, 0.74)
    ax_h.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax_h.set_ylim(0.145, 0.227)
    ax_h.set_yticks([0.15, 0.18, 0.21])
    ax_h.set_xlabel(r"Probability threshold ($\hat{p}_i$)", fontsize=5.8, labelpad=2.0)
    ax_h.set_ylabel("Cluster macro-F1 ↑", fontsize=5.8, labelpad=1.5)
    ax_h.set_title("Derived response class\n" + r"($R_c=8.0$ Å)", fontsize=6.3, fontweight="bold", pad=5)

    # Uniformly aligned figure-level panel labels
    for let, fx, fy in [
        ("a", 0.015, 0.962), ("b", 0.255, 0.962), ("c", 0.502, 0.962), ("d", 0.752, 0.962),
        ("e", 0.015, 0.485), ("f", 0.305, 0.485), ("g", 0.525, 0.485), ("h", 0.768, 0.485),
    ]:
        fig.text(fx, fy, let, fontsize=9.2, fontweight="bold", color="#0F172A", ha="left", va="top")

    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    import sys
    build_figure6(out_pdf=sys.argv[1])
