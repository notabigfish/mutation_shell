#!/usr/bin/env python3
"""Extend the Figure 1 case pool and compose manuscript-ready case figures.

Run from the mutation_shell repository root. Existing model predictions are reused.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path('results/structural_cases/figure1_candidates')
OUT = Path('results/structural_cases/figure1_candidates_expanded')
AUDITS = ('all_screened_candidates.csv', 'ranked_candidates.csv',
          'selected_main_figure_candidates.csv', 'structure_checks.csv')
BINS = [0., 8., 16., 24., 40., np.inf]
LABELS = ['0-8', '8-16', '16-24', '24-40', '40+']
FIELDS = ('overlay', 'true', 'musrnet', 'geometry')
DTYPES = {'sample_id': str, 'cluster_id_30': str}


def repo_imports():
    root = Path.cwd()
    module_dir = root / 'scripts/structural_cases'
    if not (module_dir / 'select_main_figure_candidates.py').is_file():
        raise RuntimeError('Run from the mutation_shell repository root.')
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(module_dir))


def radius_bins(series):
    return pd.cut(series, bins=BINS, labels=LABELS, right=False)


def prepare(source, out, pdb_dir, target_total):
    repo_imports()
    import torch
    import select_main_figure_candidates as pipeline
    import export_figure_examples as exporter
    from common import MODEL_PATHS, selected_prediction_rows
    from review_cases import passes_quality

    if source.resolve() == out.resolve():
        raise ValueError('--out must differ from --source.')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} is not empty; use a fresh --out, or resume rendering.')
    if target_total < 1:
        raise ValueError('--target-total must be positive.')
    screened = pd.read_csv(source / AUDITS[0], dtype=DTYPES)
    existing = pd.read_csv(source / AUDITS[2], dtype=DTYPES)
    if not existing.sample_id.is_unique or not existing.cluster_id_30.is_unique:
        raise ValueError('Original selection must have distinct samples and clusters.')

    # Maintain the repository's exclusions for examples already in the manuscript.
    excluded_ids, used_clusters, used_pdbs = pipeline.read_exclusions(screened)
    excluded_ids.update(existing.sample_id)
    used_clusters.update(existing.cluster_id_30)
    for row in existing.itertuples(index=False):
        used_pdbs.update((str(row.wt_pdb_id).upper(), str(row.mut_pdb_id).upper()))

    ranked = screened.assign(radius_bin=radius_bins(screened.true_peak_radius_A))
    ranked = ranked.loc[~ranked.sample_id.isin(excluded_ids)
                        & ~ranked.cluster_id_30.isin(used_clusters)
                        & ranked.radius_bin.notna()].copy()
    ranked = ranked.sort_values(['radius_bin', 'auprc', 'shell_mae', 'sample_id'],
                                ascending=[True, False, True, True])
    before = ranked.cluster_id_30.nunique()
    counts = radius_bins(existing.true_peak_radius_A).value_counts().reindex(LABELS, fill_value=0).to_dict()
    scarcity = {b: ranked.loc[ranked.radius_bin == b, 'cluster_id_30'].nunique() for b in LABELS}
    pools = {b: iter(ranked.loc[ranked.radius_bin == b].iterrows()) for b in LABELS}
    exhausted, selected, checks = set(), [], []
    max_new = max(0, target_total - len(existing))

    def next_case(b):
        for _, row in pools[b]:
            sid, cluster = str(row.sample_id), str(row.cluster_id_30)
            if sid in excluded_ids or cluster in used_clusters:
                continue
            # The .pt file is authoritative for PDB/chain and mutation metadata.
            sample = torch.load(pipeline.SAMPLES / f'{sid}.pt', map_location='cpu', weights_only=False)
            pdbs = {str(sample[f'{tag}_pdb_id']).upper() for tag in ('wt', 'mut')}
            if pdbs & used_pdbs:
                continue
            ok, info = passes_quality(sid, pdb_dir, 3.0)
            checks.append({'tier': row.tier, 'radius_bin': b, 'quality_pass': bool(ok), **info})
            if not ok:
                continue
            rank = len(selected) + 1
            record = row.to_dict()
            record.update(rank=rank, case=f'extra_{rank:02d}',
                          wt_pdb_id=sample['wt_pdb_id'], wt_chain_id=sample['wt_chain_id'],
                          mut_pdb_id=sample['mut_pdb_id'], mut_chain_id=sample['mut_chain_id'],
                          mutation=f"{sample['wt_aa']}{sample['wt_pos_pdb_number']}{sample['mut_aa']}",
                          wt_resolution=info['wt_resolution'], mut_resolution=info['mut_resolution'])
            selected.append(record)
            excluded_ids.add(sid)
            used_clusters.add(cluster)
            used_pdbs.update(pdbs)
            counts[b] += 1
            return True
        exhausted.add(b)
        return False

    # Prefer under-represented distance bins; exhaust them only after quality and
    # global cluster/PDB deduplication. Remaining capacity can use other bins.
    while len(selected) < max_new and len(exhausted) < len(LABELS):
        b = min((b for b in LABELS if b not in exhausted),
                key=lambda b: (counts[b], scarcity[b], LABELS.index(b)))
        next_case(b)

    out.mkdir(parents=True, exist_ok=True)
    cols = list(ranked.columns) + [c for c in ('rank', 'case', 'wt_pdb_id', 'wt_chain_id',
            'mut_pdb_id', 'mut_chain_id', 'mutation', 'wt_resolution', 'mut_resolution') if c not in ranked.columns]
    choices = pd.DataFrame(selected, columns=cols)
    screened.to_csv(out / AUDITS[0], index=False)
    ranked.to_csv(out / AUDITS[1], index=False)
    quality = pd.DataFrame(checks) if checks else pd.DataFrame(columns=['sample_id', 'tier', 'radius_bin', 'quality_pass'])
    quality.to_csv(out / AUDITS[3], index=False)
    if len(choices):
        ids = set(choices.sample_id)
        predictions = {model: selected_prediction_rows(MODEL_PATHS[model], ids)
                       .set_index(['sample_id', 'residue_index'], verify_integrity=True)
                       for model in ('musrnet', 'geometry')}
        manifest = exporter.load_samples_manifest('data/processed/samples.pt')
        exporter.OUT = out
        for _, row in choices.iterrows():
            exporter.export_pair(row['case'], row, pdb_dir, predictions, manifest)
    choices.to_csv(out / AUDITS[2], index=False)
    print(f'Existing: {len(existing)}; available new clusters before quality checks: {before}; '
          f'exported new: {len(choices)}; total: {len(existing) + len(choices)}', flush=True)
    print('Combined peak-radius bin counts:', counts, flush=True)
    if len(choices):
        print(choices[['case', 'sample_id', 'radius_bin', 'mutation', 'auprc', 'shell_mae']].to_string(index=False))


def render(out):
    repo_imports()
    import select_main_figure_candidates as pipeline
    choices = pd.read_csv(out / AUDITS[2], dtype=DTYPES)
    if choices.empty:
        print('No additional qualified case; continue with the original exported cases.')
        return
    cases = pipeline.render(out, resume=True)
    pipeline.package(out, cases)


def compose(source, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from PIL import Image

    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7,
                         'ytick.labelsize': 7, 'legend.fontsize': 7, 'pdf.fonttype': 42})
    colors = {'true': '#18181B', 'musrnet': '#BE123C', 'geometry': '#0D9488'}
    names = {'overlay': 'WT / mutant', 'true': 'Observed', 'musrnet': 'MuSRNet', 'geometry': 'Geometry GNN'}
    cmap = LinearSegmentedColormap.from_list('displacement', [(0., '#F8FAFC'), (.2, '#FEF08A'),
                                      (.4, '#F97316'), (1., '#BE123C')])
    publication = out / 'publication'
    publication.mkdir(parents=True, exist_ok=True)
    cases, records, radial_tables = [], [], []
    for root, origin in ((source, 'original'), (out, 'extra')):
        choices = pd.read_csv(root / AUDITS[2], dtype=DTYPES)
        for row in choices.itertuples(index=False):
            folder = root / 'cases' / row.case
            meta = json.loads((folder / 'metadata.json').read_text())
            if meta['sample_id'] != row.sample_id:
                raise ValueError(f'Metadata/sample mismatch: {folder}')
            d = pd.read_csv(folder / 'residues.csv').sort_values('residue_index')
            if not np.array_equal(d.residue_index.to_numpy(), np.arange(meta['length'])):
                raise ValueError(f'Invalid residue indices: {folder}')
            required = ['true', 'musrnet', 'geometry', 'radii', 'prob_musrnet', 'prob_geometry', 'true_perturbed']
            if not np.isfinite(d[required].to_numpy(float)).all():
                raise ValueError(f'Non-finite residue data: {folder}')
            bin_id = np.floor(d.radii.to_numpy() / 2).astype(int)
            g = d.assign(bin_id=bin_id).groupby('bin_id').agg(
                n_residues=('true', 'size'), true=('true', 'mean'),
                musrnet=('musrnet', 'mean'), geometry=('geometry', 'mean'))
            g = g.reindex(np.arange(bin_id.max()+1))
            g.index.name = 'bin_id'
            g['n_residues'] = g.n_residues.fillna(0).astype(int)
            g['distance_bin_center_A'] = 2 * g.index.to_numpy() + 1
            g.insert(0, 'sample_id', row.sample_id)
            g.insert(0, 'case', row.case)
            radial_tables.append(g.reset_index())
            record = row._asdict()
            record.update(source=origin, radius_bin=str(radius_bins(pd.Series([row.true_peak_radius_A])).iloc[0]),
                          wt_aa=meta['wt_aa'], mut_aa=meta['mut_aa'],
                          mutation_index_0based=int(meta['mutation_index']),
                          mutation_position_1based=int(meta['mutation_index'])+1,
                          wt_pdb_number=meta['wt_pdb_number'], mut_pdb_number=meta['mut_pdb_number'])
            records.append(record)
            cases.append((folder, record, d, g))
    if not cases:
        raise RuntimeError('No exported cases found.')
    summary = pd.DataFrame(records)
    if not summary.sample_id.is_unique or not summary.cluster_id_30.is_unique:
        raise ValueError('Combined cases must be unique by sample and cluster.')
    summary.to_csv(publication / 'case_summary.csv', index=False)
    pd.concat(radial_tables, ignore_index=True).to_csv(publication / 'radial_profiles.csv', index=False)
    pd.crosstab(summary.radius_bin, summary.source).reindex(LABELS, fill_value=0).to_csv(publication / 'radius_bin_counts.csv')

    def tidy(ax):
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(length=2.5, width=.6)

    def radial(ax, g):
        for field in ('true', 'musrnet', 'geometry'):
            ax.plot(g.distance_bin_center_A, g[field], '--' if field == 'geometry' else '-',
                    color=colors[field], lw=1.0, marker='o', ms=2)
        ax.set(xlabel='WT distance to mutation (Å)', ylabel='Mean displacement (Å)', ylim=(0, None))
        tidy(ax)

    def save(fig, stem):
        fig.savefig(publication / f'{stem}.pdf', dpi=300, bbox_inches='tight', pad_inches=.07)
        fig.savefig(publication / f'{stem}.png', dpi=300, bbox_inches='tight', pad_inches=.07)
        plt.close(fig)

    def load_images(folder):
        # One shared crop for four views preserves their relative scale and orientation.
        ims = []
        for f in FIELDS:
            with Image.open(folder / f'supp_{f}.png') as image:
                ims.append(image.convert('RGBA'))
        if len({im.size for im in ims}) != 1:
            raise ValueError(f'Inconsistent image dimensions: {folder}')
        boxes = []
        for im in ims:
            a = np.asarray(im)
            mask = (a[..., 3] > 5) if np.any(a[..., 3] < 254) else np.any(a[..., :3] < 240, axis=2)
            y, x = np.nonzero(mask)
            if not len(x):
                raise ValueError(f'Empty render: {folder}')
            boxes.append((x.min(), y.min(), x.max()+1, y.max()+1))
        l, t = min(b[0] for b in boxes), min(b[1] for b in boxes)
        r, b = max(q[2] for q in boxes), max(q[3] for q in boxes)
        pad = int(.04 * max(r-l, b-t))
        box = (max(0, l-pad), max(0, t-pad), min(ims[0].width, r+pad), min(ims[0].height, b+pad))
        return [im.crop(box) for im in ims]

    def caption(rec):
        return (f"{rec['case']} | {rec['sample_id']} | peak radius {rec['true_peak_radius_A']:.1f} Å\n"
                f"MuSRNet / Geometry: AP {rec['auprc']:.2f} / {rec['geometry_auprc']:.2f}; "
                f"shell-MAE {rec['shell_mae']:.2f} / {rec['geometry_shell_mae']:.2f} Å")

    def colorbar(fig, ax):
        cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 2.5), cmap=cmap), cax=ax,
                          orientation='horizontal', extend='max')
        cb.set_ticks([0, .5, 1, 2, 2.5])
        cb.set_label('Structure-map Cα displacement (Å)', fontsize=8)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([0], [0], color=colors[f], ls='--' if f == 'geometry' else '-', label=names[f])
               for f in ('true', 'musrnet', 'geometry')]

    # One detailed panel for each case, using all four maps and three quantitative views.
    for folder, rec, d, g in cases:
        fig = plt.figure(figsize=(10.2, 5.4))
        gs = fig.add_gridspec(3, 12, height_ratios=[1.25, .08, 1],
                              left=.07, right=.98, top=.84, bottom=.13, hspace=.60, wspace=.9)
        for j, (field, im) in enumerate(zip(FIELDS, load_images(folder))):
            ax = fig.add_subplot(gs[0, 3*j:3*j+3]); ax.imshow(im); ax.axis('off'); ax.set_title(names[field], pad=2)
        colorbar(fig, fig.add_subplot(gs[1, 5:10]))
        bottom = gs[2, :].subgridspec(1, 3, wspace=.45)
        a = fig.add_subplot(bottom[0]); p = fig.add_subplot(bottom[1]); r = fig.add_subplot(bottom[2])
        pos = d.residue_index.to_numpy() + 1
        site = rec['mutation_position_1based']
        for f in ('true', 'musrnet', 'geometry'):
            a.plot(pos, d[f], '--' if f == 'geometry' else '-', color=colors[f], lw=1)
        a.axhline(1, color='#9CA3AF', ls=':', lw=.8); a.axvline(site, color='#D97706', ls=':', lw=.8)
        a.set(xlabel='Residue position (1-based)', ylabel='Cα displacement (Å)', ylim=(0, None))
        for f in ('musrnet', 'geometry'):
            p.plot(pos, d[f'prob_{f}'], '--' if f == 'geometry' else '-', color=colors[f], lw=1)
        p.fill_between(pos, 0, d.true_perturbed.to_numpy(float), color='#D97706', alpha=.12)
        p.axvline(site, color='#D97706', ls=':', lw=.8)
        p.set(xlabel='Residue position (1-based)', ylabel='Perturbation probability', ylim=(0, 1))
        tidy(a); tidy(p); radial(r, g)
        fig.suptitle(caption(rec), x=.07, y=.98, ha='left', fontsize=10)
        detail_handles = handles + [Line2D([0], [0], color='#D97706', ls=':', label='Mutation site'),
                                    Patch(facecolor='#D97706', alpha=.12, label='Observed perturbed (probability panel)')]
        fig.legend(handles=detail_handles, loc='lower center', bbox_to_anchor=(.5, .01), ncol=5, frameon=False)
        save(fig, f"case_{rec['case']}_detail")

    # Compact supplementary atlas, three cases per page with one shared scale.
    ordered = sorted(cases, key=lambda x: (x[1]['true_peak_radius_A'], x[1]['sample_id']))
    for start in range(0, len(ordered), 3):
        batch = ordered[start:start+3]
        fig = plt.figure(figsize=(10.2, 2.55*len(batch)+.65))
        gs = fig.add_gridspec(2*len(batch)+1, 5, height_ratios=[v for _ in batch for v in (.30, 1.35)]+[.08],
                              width_ratios=[1, 1, 1, 1, 1.4], left=.05, right=.97, top=.97, bottom=.10,
                              hspace=.43, wspace=.24)
        for i, (folder, rec, d, g) in enumerate(batch):
            head = fig.add_subplot(gs[2*i, :]); head.axis('off')
            head.text(0, .5, caption(rec).replace('\n', '  |  '), ha='left', va='center', fontsize=8)
            for j, (f, im) in enumerate(zip(FIELDS, load_images(folder))):
                ax = fig.add_subplot(gs[2*i+1, j]); ax.imshow(im); ax.axis('off')
                if i == 0: ax.set_title(names[f], pad=2)
            ax = fig.add_subplot(gs[2*i+1, 4]); radial(ax, g)
            if i == 0: ax.set_title('2 Å radial bins', pad=2)
        colorbar(fig, fig.add_subplot(gs[-1, 1:4]))
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .005), ncol=3, frameon=False)
        save(fig, f'case_atlas_{start//3+1:02d}')
    print(f'Wrote {len(cases)} detailed figures, {(len(cases)+2)//3} atlas pages and summary CSVs to {publication}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'render', 'compose'))
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--pdb-dir', type=Path, default=Path('data/pdb'))
    parser.add_argument('--target-total', type=int, default=15)
    a = parser.parse_args()
    if a.command == 'prepare':
        prepare(a.source, a.out, a.pdb_dir, a.target_total)
    elif a.command == 'render':
        render(a.out)
    else:
        compose(a.source, a.out)


if __name__ == '__main__':
    main()
