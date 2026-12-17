#!/usr/bin/env python3
"""
Supplementary Multi-Fold Structural Diversity Gallery for MuSRNet
(Nature Communications full-page standard: 180 x 216 mm, 300 DPI).

Reads high-resolution PyMOL renders (supp_overlay/true/musrnet/geometry.png),
metadata.json, and residues.csv directly from figure1_candidates/cases/candidate_0{1..4}.

Usage:
  python plot_supp_multifold_gallery.py --data-root /path/to/figure1_candidates

Outputs:
  - figure_supp_multifold_gallery.pdf  (vector axes/text + 300 DPI PyMOL layers)
  - figure_supp_multifold_gallery.png  (300 DPI preview PNG)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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
        "axes.labelsize": 6.1,
        "xtick.labelsize": 5.6,
        "ytick.labelsize": 5.6,
        "legend.fontsize": 5.7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.1,
        "ytick.major.size": 2.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def tight_union_crop(img_paths, pad=28):
    """Crop all 4 PyMOL views of a protein with an identical union bounding box."""
    imgs = [Image.open(p).convert("RGBA") for p in img_paths]
    w, h = imgs[0].size
    x0, y0, x1, y1 = w, h, 0, 0
    for im in imgs:
        alpha = np.array(im)[:, :, 3]
        ys, xs = np.where(alpha > 12)
        if len(xs):
            x0 = min(x0, int(xs.min()))
            y0 = min(y0, int(ys.min()))
            x1 = max(x1, int(xs.max()) + 1)
            y1 = max(y1, int(ys.max()) + 1)
    box = (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
    return [im.crop(box) for im in imgs]


def draw_contiguous_spans(ax, positions, mask, color, alpha=0.45, zorder=0):
    """Shade contiguous residue spans where boolean mask is True."""
    pos = np.asarray(positions)
    m = np.asarray(mask, dtype=bool)
    i = 0
    n = len(pos)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]:
                j += 1
            ax.axvspan(pos[i] - 0.5, pos[j] + 0.5, facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder)
            i = j + 1
        else:
            i += 1


def build_gallery(data_root, out_dir, out_prefix="figure_supp_multifold_gallery"):
    configure_nature_style()
    root = Path(data_root)
    sel_df = pd.read_csv(root / "selected_main_figure_candidates.csv").set_index("case")

    # Palette matching PyMOL DISP & MuSRNet paper
    COL_TRUE = "#0F172A"
    COL_MUSR = "#B80F3A"
    COL_GEOM = "#0D9488"
    COL_MUT  = "#D97706"
    COL_PERT = "#FDBA74"   # Warm highlight for observed perturbed residues
    COL_NEAR = "#DBEAFE"   # Subtle cool tint for S0-S2 (r <= 12 A)

    # Exact PyMOL DISP 4-stop colormap: 0 -> 0.5 -> 1.0 -> 2.5 A
    disp_cmap = LinearSegmentedColormap.from_list(
        "musrnet_disp",
        [(0.0, "#F8FAFC"), (0.2, "#FEF08A"), (0.4, "#F97316"), (1.0, "#BE123C")],
    )

    cases = [
        {
            "id": "candidate_01",
            "letter": "a",
            "protein": "HIV-1 Capsid NTD (CA)",
            "fold": r"All-$\alpha$ helical bundle + exposed loop",
            "highlight": r"Loop peak 3.87 Å ($S_2$, $r = 11.7$ Å)",
            "disp_ylim": (0, 8.2),
            "prob_ylim": (0, 1.0),
        },
        {
            "id": "candidate_02",
            "letter": "b",
            "protein": "Bovine RNase A",
            "fold": r"Compact $\alpha/\beta$ ribonuclease",
            "highlight": r"Peak 2.31 Å ($S_2$, $r = 9.4$ Å; $\Delta$AP $+0.24$)",
            "disp_ylim": (0, 2.75),
            "prob_ylim": (0, 0.48),
        },
        {
            "id": "candidate_03",
            "letter": "c",
            "protein": r"$\it{E.\ coli}$ Inorganic PPase",
            "fold": r"Globular $\alpha/\beta$ barrel",
            "highlight": r"Proximal peak 3.09 Å ($S_1$, $r = 5.2$ Å; $\Delta$AP $+0.26$)",
            "disp_ylim": (0, 3.6),
            "prob_ylim": (0, 0.34),
        },
        {
            "id": "candidate_04",
            "letter": "d",
            "protein": "Rat GluK2 LBD",
            "fold": "Bilobed clamshell domain",
            "highlight": r"Distal peak 2.36 Å vs. 2.53 Å pred ($S_4$, $r = 36.8$ Å)",
            "disp_ylim": (0, 3.0),
            "prob_ylim": (0, 0.90),
        },
    ]

    # Full-page Nature Communications Supplementary Figure: 180 x 216 mm
    fig = plt.figure(figsize=(180 / 25.4, 216 / 25.4), facecolor="white")

    outer = GridSpec(
        4, 1, figure=fig,
        hspace=0.40,
        left=0.025, right=0.985, top=0.930, bottom=0.092,
    )

    col_titles = ["WT / mutant overlay", r"Observed ($d_i$)", r"MuSRNet ($\hat{d}_i$)", "Geometry GNN"]
    col_title_axes = []

    for r_idx, cfg in enumerate(cases):
        cid = cfg["id"]
        cdir = root / "cases" / cid
        with open(cdir / "metadata.json") as f:
            meta = json.load(f)
        df = pd.read_csv(cdir / "residues.csv")
        srow = sel_df.loc[cid]

        # 5 columns: 4 PyMOL panels + 1 wide dual-track 1D profile
        row_gs = GridSpecFromSubplotSpec(
            1, 5, subplot_spec=outer[r_idx],
            width_ratios=[1.0, 1.0, 1.0, 1.0, 2.35],
            wspace=0.08,
        )

        # Load & union-crop all 4 PyMOL images
        img_files = [
            cdir / "supp_overlay.png",
            cdir / "supp_true.png",
            cdir / "supp_musrnet.png",
            cdir / "supp_geometry.png",
        ]
        cropped_imgs = tight_union_crop(img_files, pad=26)

        n_pert = int(srow["n_perturbed"])
        length = int(meta["length"])
        pct_pert = 100.0 * n_pert / length
        sub_badges = [
            (f"Max shift: {srow['max_true_displacement']:.2f} Å", "#334155", "normal"),
            (f"Perturbed: {n_pert}/{length} ({pct_pert:.1f}%)", "#334155", "normal"),
            (f"AP {srow['auprc']:.2f} | MAE {srow['shell_mae']:.2f} Å", COL_MUSR, "bold"),
            (f"AP {srow['geometry_auprc']:.2f} | MAE {srow['geometry_shell_mae']:.2f} Å", COL_GEOM, "normal"),
        ]

        struct_axes = []
        for c_idx in range(4):
            ax = fig.add_subplot(row_gs[c_idx])
            ax.imshow(cropped_imgs[c_idx], interpolation="lanczos")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            b_txt, b_col, b_wt = sub_badges[c_idx]
            ax.text(
                0.5, -0.02, b_txt, transform=ax.transAxes,
                ha="center", va="top", fontsize=5.5, color=b_col, fontweight=b_wt
            )
            struct_axes.append(ax)
            if r_idx == 0:
                col_title_axes.append(ax)

        # Column 5: Stacked dual-track 1D profile (displacement top + probability bottom)
        prof_gs = GridSpecFromSubplotSpec(
            2, 1, subplot_spec=row_gs[4],
            height_ratios=[1.15, 0.95], hspace=0.14
        )
        # Shift profile slightly right to leave room for y-axis labels
        ax_d = fig.add_subplot(prof_gs[0])
        ax_p = fig.add_subplot(prof_gs[1], sharex=ax_d)

        # Nudge profile axes slightly right for clean y-label clearance from Col 4 image
        for ax in (ax_d, ax_p):
            pos = ax.get_position()
            ax.set_position([pos.x0 + 0.038, pos.y0, pos.width - 0.038, pos.height])

        pos_x = df["position"].to_numpy()
        mut_pos = int(df.loc[df["radii"].idxmin(), "position"])
        near_mask = df["shell_id"].to_numpy() <= 2   # S0-S2 (r <= 12 A)
        pert_mask = df["true_perturbed"].to_numpy() > 0.5

        # Upper track: C-alpha displacement (A)
        draw_contiguous_spans(ax_d, pos_x, near_mask, color=COL_NEAR, alpha=0.58, zorder=0)
        ax_d.axhline(1.0, color="#64748B", linestyle=":", linewidth=0.65, zorder=1)
        ax_d.axvline(mut_pos, color=COL_MUT, linestyle=":", linewidth=0.85, zorder=1)
        ax_d.plot(pos_x, df["true"], color=COL_TRUE, linewidth=0.95, label="Observed", zorder=3)
        ax_d.plot(pos_x, df["musrnet"], color=COL_MUSR, linewidth=0.95, label="MuSRNet", zorder=4)
        ax_d.plot(pos_x, df["geometry"], color=COL_GEOM, linewidth=0.80, linestyle="--", label="Geometry GNN", zorder=3)

        ax_d.set_ylim(cfg["disp_ylim"])
        ax_d.set_xlim(1, length)
        ax_d.set_ylabel(r"$d_i$ (Å)", fontsize=5.9, labelpad=2.0)
        ax_d.tick_params(labelbottom=False)
        ax_d.spines["left"].set_color("#334155")
        ax_d.spines["bottom"].set_color("#94A3B8")
        ax_d.grid(axis="y", color="#E2E8F0", linewidth=0.4, zorder=0)

        # Lower track: Perturbed-residue probability
        draw_contiguous_spans(ax_p, pos_x, pert_mask, color=COL_PERT, alpha=0.55, zorder=0)
        ax_p.axvline(mut_pos, color=COL_MUT, linestyle=":", linewidth=0.85, zorder=1)
        ax_p.plot(pos_x, df["prob_musrnet"], color=COL_MUSR, linewidth=0.95, zorder=4)
        ax_p.plot(pos_x, df["prob_geometry"], color=COL_GEOM, linewidth=0.80, linestyle="--", zorder=3)

        ax_p.set_ylim(cfg["prob_ylim"])
        ax_p.set_ylabel(r"$\hat{p}_i$", fontsize=5.9, labelpad=2.0)
        ax_p.spines["left"].set_color("#334155")
        ax_p.spines["bottom"].set_color("#334155")
        ax_p.grid(axis="y", color="#E2E8F0", linewidth=0.4, zorder=0)
        if r_idx == 3:
            ax_p.set_xlabel("Residue position", fontsize=6.2, labelpad=2.0)
        else:
            ax_p.set_xlabel("Residue position", fontsize=5.6, labelpad=1.2, color="#475569")

        # Row header banner across full width above row
        p0 = struct_axes[0].get_position()
        p4 = ax_d.get_position()
        row_top_y = max(p0.y1, p4.y1) + 0.006
        pdb_tag = f"{meta['wt_pdb_id'].upper()}:{meta['wt_chain_id']} / {meta['mut_pdb_id'].upper()}:{meta['mut_chain_id']} · {srow['mutation']}"
        res_tag = f"{length} aa · {srow['wt_resolution']:.2f}/{srow['mut_resolution']:.2f} Å"

        fig.text(0.025, row_top_y + 0.009, cfg["letter"],
                fontsize=9.2, fontweight="bold", color="#0F172A",
                ha="left", va="bottom")
        fig.text(0.044, row_top_y + 0.009, f"{cfg['protein']} ({pdb_tag})",
                fontsize=6.6, fontweight="bold", color="#0F172A",
                ha="left", va="bottom")
        fig.text(0.985, row_top_y + 0.009, cfg["highlight"],
                fontsize=6.0, fontweight="bold", color=COL_MUSR,
                ha="right", va="bottom")
        fig.text(0.044, row_top_y - 0.0035, f"{cfg['fold']}  |  {res_tag}",
                fontsize=6.1, color="#334155", ha="left", va="bottom")

        # Subtle horizontal divider between rows
        if r_idx > 0:
            sep_y = row_top_y + 0.024
            fig.add_artist(plt.Line2D([0.025, 0.985], [sep_y, sep_y], color="#CBD5E1", linewidth=0.65))

        if r_idx == 0:
            # Top column headers (once at very top of page)
            top_hdr_y = row_top_y + 0.028
            for ax_s, tit in zip(col_title_axes, col_titles):
                ps = ax_s.get_position()
                fig.text((ps.x0 + ps.x1) / 2.0, top_hdr_y, tit,
                         ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#334155")
            fig.text((p4.x0 + p4.x1) / 2.0, top_hdr_y, "Residue displacement & perturbation probability",
                     ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#334155")

    # -------------------------------------------------------------------------
    # SHARED FOOTER: PyMOL DISP Colorbar (left) + 1D Profile Legend (right)
    # -------------------------------------------------------------------------
    cax = fig.add_axes([0.11, 0.036, 0.42, 0.014])
    norm = mpl.colors.Normalize(vmin=0.0, vmax=2.5)
    cb = mpl.colorbar.ColorbarBase(cax, cmap=disp_cmap, norm=norm, orientation="horizontal")
    cb.set_ticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    cb.set_ticklabels(["0.0", "0.5", "1.0", "1.5", "2.0", "≥2.5"])
    cb.ax.tick_params(labelsize=5.8, length=2.2, width=0.55)
    cb.outline.set_linewidth(0.55)
    cb.outline.set_edgecolor("#64748B")
    cb.set_label(r"C$\alpha$ displacement (Å) — aligned WT backbone (sphere = mutation site)", fontsize=6.1, labelpad=2.5)

    # Legend under Column 5
    leg_handles = [
        plt.Line2D([], [], color=COL_TRUE, lw=1.1, label=r"Observed ($d_i$)"),
        plt.Line2D([], [], color=COL_MUSR, lw=1.1, label=r"MuSRNet ($\hat{d}_i, \hat{p}_i$)"),
        plt.Line2D([], [], color=COL_GEOM, lw=0.95, ls="--", label="Geometry GNN"),
        plt.Line2D([], [], color=COL_MUT, lw=0.95, ls=":", label=r"Mutation site ($p$)"),
        mpatches.Patch(facecolor=COL_PERT, alpha=0.65, label=r"Obs. perturbed ($d_i > 1$ Å)"),
        mpatches.Patch(facecolor=COL_NEAR, alpha=0.75, label=r"Shells $S_0$–$S_2$ ($r \leq 12$ Å)"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="lower right", bbox_to_anchor=(0.988, 0.012),
        ncol=3, frameon=True, facecolor="#FAFBFD", edgecolor="#E2E8F0",
        fontsize=5.6, handlelength=1.4, columnspacing=0.9, borderpad=0.45, labelspacing=0.4
    )
    fig.savefig(out_dir / f"{out_prefix}.pdf", format="pdf", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {str(out_dir)}/{out_prefix}.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Supplementary Multi-Fold Structural Gallery.")
    parser.add_argument("--data-root", default="/tmp/work/candidates/figure1_candidates",
                        help="Path to figure1_candidates directory.")
    parser.add_argument("--out-prefix", default="figure_supp_multifold_gallery_v2",
                        help="Output filename prefix (without extension).")
    parser.add_argument("--out-dir", type=Path, default='figures')
    args = parser.parse_args()
    build_gallery(args.data_root, args.out_dir, args.out_prefix)
