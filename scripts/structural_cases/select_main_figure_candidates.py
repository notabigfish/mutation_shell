"""Select, export, render and package the Figure 1 structural candidates."""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

OUT = Path('results/structural_cases')
DEFAULT_OUT = OUT / 'figure1_candidates'
SAMPLES = Path('data/processed/samples')
DTYPES = {'sample_id': str, 'cluster_id_30': str}
FIELDS = ('overlay', 'true', 'musrnet', 'geometry')
SIZE = (2400, 1800)
AUDIT_FILES = (
    'all_screened_candidates.csv', 'ranked_candidates.csv',
    'selected_main_figure_candidates.csv', 'structure_checks.csv',
)
CASE_FILES = (
    'metadata.json', 'residues.csv', 'wt.pdb', 'mut.pdb',
    'wt_true.pdb', 'wt_musrnet.pdb', 'wt_geometry.pdb',
)


def read_metrics(name):
    import pandas as pd
    from common import scan_model

    path = OUT / f'case_sample_metrics_{name}.csv'
    if path.is_file():
        return pd.read_csv(path, dtype=DTYPES)
    metrics = scan_model(name, progress=True)
    OUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(path, index=False)
    return metrics


def read_exclusions(musr):
    import pandas as pd
    import torch

    ids, clusters, pdbs = set(), set(), {'3CHY', '3OLW'}
    for name in ('selected_cases.csv', 'selected_peak_supplement.csv',
                 'selected_nonlocal_replacement.csv'):
        path = OUT / name
        if name == 'selected_nonlocal_replacement.csv' and not path.is_file():
            continue
        frame = pd.read_csv(path, dtype=DTYPES)
        ids.update(frame.sample_id.astype(str))
        clusters.update(frame.cluster_id_30.dropna().astype(str))
    clusters.update(musr.loc[musr.sample_id.isin(ids), 'cluster_id_30'].astype(str))
    for sid in sorted(ids):
        sample = torch.load(SAMPLES / f'{sid}.pt', map_location='cpu', weights_only=False)
        pdbs.update(str(sample[f'{tag}_pdb_id']).upper() for tag in ('wt', 'mut'))
    return ids, clusters, pdbs


def measure_peaks(rows):
    import numpy as np
    import pandas as pd

    records = []
    for sid, group in rows.groupby('sample_id', sort=False):
        group = group.sort_values('residue_index')
        idx = group.residue_index.to_numpy(int)
        d = group.true_displacement.to_numpy(float)
        pred = group.pred_displacement.to_numpy(float)
        if not np.array_equal(idx, np.arange(len(idx))) or not (
                np.isfinite(d).all() and np.isfinite(pred).all()):
            raise ValueError(f'Invalid residue indices or predictions: {sid}')
        i, j = int(d.argmax()), int(pred.argmax())
        records.append(dict(
            sample_id=str(sid), true_peak_radius_A=float(group.radii.iloc[i]),
            true_peak_pos=int(idx[i]) + 1, pred_peak_pos=int(idx[j]) + 1,
            peak_position_gap=abs(int(idx[i]) - int(idx[j])),
            true_peak_A=float(d[i]), pred_at_true_peak_A=float(pred[i]),
            pred_global_max_A=float(pred[j]),
            local_peak_relative_error=float(abs(pred[i] - d[i]) / d[i]),
            global_peak_relative_error=float(abs(pred[j] - d[i]) / d[i]),
        ))
    return pd.DataFrame(records)


def assign_tiers(frame):
    import numpy as np

    strict = (frame.auprc.ge(.65) & frame.auprc_advantage.ge(.10)
              & frame.true_peak_radius_A.le(8.) & frame.peak_position_gap.le(5)
              & frame.local_peak_relative_error.le(.85)
              & frame.global_peak_relative_error.le(.35))
    relaxed = (frame.true_peak_radius_A.le(8.) & frame.peak_position_gap.le(8)
               & frame.local_peak_relative_error.le(.85)
               & frame.global_peak_relative_error.le(.45))
    near = frame.true_peak_radius_A.le(12.)
    return np.select([strict, relaxed, near], ['A', 'B', 'C'], default='D')


def rank_candidates(musr, geom, excluded_ids, excluded_clusters):
    from common import MODEL_PATHS, selected_prediction_rows

    geom = geom[['sample_id', 'auprc', 'shell_mae']].rename(columns={
        'auprc': 'geometry_auprc', 'shell_mae': 'geometry_shell_mae'})
    cases = musr.merge(geom, on='sample_id', validate='one_to_one')
    cases['auprc_advantage'] = cases.auprc - cases.geometry_auprc
    cases['shell_mae_advantage'] = cases.geometry_shell_mae - cases.shell_mae
    base = cases.loc[
        cases.length.between(120, 300)
        & cases.max_true_displacement.between(2., 4.5)
        & cases.n_perturbed.between(5, 20)
        & cases.auprc.ge(.55) & cases.auprc_advantage.ge(.05)
        & ~cases.sample_id.isin(excluded_ids)
        & ~cases.cluster_id_30.isin(excluded_clusters)
    ].copy()
    if base.empty:
        raise RuntimeError('No test pairs pass the candidate filters.')
    rows = selected_prediction_rows(MODEL_PATHS['musrnet'], set(base.sample_id))
    screened = base.merge(measure_peaks(rows), on='sample_id', validate='one_to_one')
    if len(screened) != len(base):
        raise RuntimeError('Missing residue-level predictions for candidate samples.')
    screened['tier'] = assign_tiers(screened)
    return screened, sort_candidates(screened)


def sort_candidates(frame):
    return frame.sort_values(
        ['tier', 'local_peak_relative_error', 'auprc', 'shell_mae', 'sample_id'],
        ascending=[True, True, False, True, True],
    )


def prepare(out, pdb_dir, n):
    import pandas as pd
    import torch
    from common import MODEL_PATHS, selected_prediction_rows
    from review_cases import passes_quality
    import export_figure_examples as exporter

    out.mkdir(parents=True, exist_ok=True)
    musr, geom = read_metrics('musrnet'), read_metrics('geometry')
    excluded_ids, used_clusters, used_pdbs = read_exclusions(musr)
    screened, ranked = rank_candidates(musr, geom, excluded_ids, used_clusters)
    screened.to_csv(out / AUDIT_FILES[0], index=False)
    ranked.to_csv(out / AUDIT_FILES[1], index=False)
    print('Candidates by tier:', ranked.tier.value_counts().sort_index().to_dict(), flush=True)
    selected, checks = [], []
    for _, row in ranked.iterrows():
        sid, cluster = str(row.sample_id), str(row.cluster_id_30)
        if cluster in used_clusters:
            continue
        sample = torch.load(SAMPLES / f'{sid}.pt', map_location='cpu', weights_only=False)
        pdbs = {str(sample[f'{tag}_pdb_id']).upper() for tag in ('wt', 'mut')}
        if pdbs & used_pdbs:
            continue
        ok, info = passes_quality(sid, pdb_dir, 3.0)
        checks.append({'tier': row.tier, 'quality_pass': bool(ok), **info})
        if not ok:
            continue
        rank = len(selected) + 1
        record = row.to_dict()
        record.update({
            'rank': rank, 'case': f'candidate_{rank:02d}',
            'wt_pdb_id': sample['wt_pdb_id'], 'wt_chain_id': sample['wt_chain_id'],
            'mut_pdb_id': sample['mut_pdb_id'], 'mut_chain_id': sample['mut_chain_id'],
            'mutation': f"{sample['wt_aa']}{sample['wt_pos_pdb_number']}{sample['mut_aa']}",
            'wt_resolution': info['wt_resolution'], 'mut_resolution': info['mut_resolution'],
        })
        selected.append(record)
        used_clusters.add(cluster)
        used_pdbs.update(pdbs)
        if len(selected) == n:
            break
    pd.DataFrame(checks).to_csv(out / AUDIT_FILES[3], index=False)
    if not selected:
        raise RuntimeError('No new candidate passed structure quality checks.')
    choices = pd.DataFrame(selected)
    choices.to_csv(out / AUDIT_FILES[2], index=False)
    print(f'Selected {len(choices)}/{n} candidates', flush=True)
    print(choices[['case', 'tier', 'sample_id', 'mutation', 'auprc',
                   'geometry_auprc', 'shell_mae']].to_string(index=False), flush=True)

    ids = set(choices.sample_id)
    predictions = {
        model: selected_prediction_rows(MODEL_PATHS[model], ids)
        .set_index(['sample_id', 'residue_index'])
        for model in ('musrnet', 'geometry')
    }
    manifest = exporter.load_samples_manifest('data/processed/samples.pt')
    exporter.OUT = out
    for _, row in choices.iterrows():
        exporter.export_pair(row['case'], row, pdb_dir, predictions, manifest)


# Each invocation renders one panel. Recreate the overlay view in every process
# to keep the four panels aligned and release PyMOL memory after each ray trace.
PML = '''python
import csv
import math
import os
from pathlib import Path
from pymol import cmd
from pymol.cgo import CYLINDER, CONE

cmd.bg_color('white')
cmd.set('ray_opaque_background', 0)
cmd.set('antialias', 2)
cmd.set('orthoscopic', 1)
cmd.set('depth_cue', 0)
cmd.set('specular', 0.2)
cmd.set('cartoon_fancy_helices', 1)
cmd.set('cartoon_side_chain_helper', 1)
cmd.set('ray_trace_mode', 1)

DISP = [(0,'#F8FAFC'),(.5,'#FEF08A'),(1,'#F97316'),(2.5,'#BE123C')]
AMBER = (0.847, 0.467, 0.024)


def rgb(hexcode):
    h = hexcode.lstrip('#')
    return tuple(int(h[i:i+2], 16) / 255. for i in (0, 2, 4))


def scale(v):
    if v <= DISP[0][0]:
        return rgb(DISP[0][1])
    if v >= DISP[-1][0]:
        return rgb(DISP[-1][1])
    for (lo, c1), (hi, c2) in zip(DISP, DISP[1:]):
        if v <= hi:
            a, b = rgb(c1), rgb(c2)
            t = (v - lo) / (hi - lo)
            return tuple(x * (1 - t) + y * t for x, y in zip(a, b))


def arrow(start, end):
    vec = [end[j] - start[j] for j in range(3)]
    if math.sqrt(sum(v*v for v in vec)) < .1:
        return
    shoulder = [start[j] + .78*vec[j] for j in range(3)]
    obj = [CYLINDER, *start, *shoulder, .14, *AMBER, *AMBER,
           CONE, *shoulder, *end, .28, 0., *AMBER, *AMBER, 1., 0.]
    cmd.load_cgo(obj, 'true_peak_arrow')


root = Path.cwd()
field = os.environ['MUSRNET_FIGURE_FIELD']
with (root / 'residues.csv').open() as fh:
    rows = list(csv.DictReader(fh))
site = next(i for i, r in enumerate(rows, 1) if float(r['radii']) < 1.e-4)
peak = max(range(1, len(rows)+1), key=lambda i: float(rows[i-1]['true']))

cmd.load(str(root / 'wt.pdb'), 'wt')
cmd.load(str(root / 'mut.pdb'), 'mut')
cmd.show('cartoon', 'wt or mut')
cmd.color('gray70', 'mut')
cmd.color('slate', 'wt')
cmd.set('cartoon_transparency', .5, 'wt')
for i, row in enumerate(rows, 1):
    if float(row['true']) > 1.0:
        cmd.color('firebrick', 'mut and resi ' + str(i))
cmd.show('sticks', 'wt and resi ' + str(site))
cmd.show('sticks', 'mut and resi ' + str(site))
cmd.orient('wt or mut')
view = cmd.get_view()

if field == 'overlay':
    start = cmd.get_atom_coords('wt and resi ' + str(peak) + ' and name CA')
    end = cmd.get_atom_coords('mut and resi ' + str(peak) + ' and name CA')
    arrow(start, end)
else:
    cmd.delete('all')
    cmd.load(str(root / ('wt_' + field + '.pdb')), 'response')
    cmd.show('cartoon', 'response')
    for i, row in enumerate(rows, 1):
        name = 'v' + str(i)
        cmd.set_color(name, scale(float(row[field])))
        cmd.color(name, 'response and resi ' + str(i))
    cmd.show('spheres', 'response and resi ' + str(site) + ' and name CA')
    cmd.set('sphere_scale', .37, 'response')

cmd.set_view(view)
cmd.ray(2400, 1800)
cmd.png(str(root / ('supp_' + field + '.png')), width=2400, height=1800, dpi=300, ray=0)
python end
quit
'''


def valid_png(path):
    try:
        with Image.open(path) as image:
            if image.format != 'PNG' or image.size != SIZE or image.mode != 'RGBA':
                return False
            image.verify()
        with Image.open(path) as image:
            image.load()
            return image.getchannel('A').getbbox() is not None
    except (OSError, SyntaxError, ValueError):
        return False


def render(out, resume):
    with (out / AUDIT_FILES[2]).open(newline='') as fh:
        cases = [row['case'] for row in csv.DictReader(fh)]
    if not cases:
        raise RuntimeError('No selected candidates to render.')
    script_dir = out / 'pymol'
    script_dir.mkdir(exist_ok=True)
    for case in cases:
        folder = out / 'cases' / case
        for name in CASE_FILES:
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
        pml = script_dir / f'{case}.pml'
        pml.write_text(PML, encoding='utf-8')
        for field in FIELDS:
            png = folder / f'supp_{field}.png'
            if resume and valid_png(png):
                print(f'Skip {case}/{png.name}: valid PNG', flush=True)
                continue
            png.unlink(missing_ok=True)
            env = dict(os.environ, MUSRNET_FIGURE_FIELD=field)
            print(f'Render {case}/{png.name}', flush=True)
            result = subprocess.run(
                ['pymol', '-cq', str(pml.resolve())], cwd=folder.resolve(),
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors='replace',
            )
            if result.returncode or not valid_png(png):
                png.unlink(missing_ok=True)
                raise RuntimeError(f'PyMOL failed: {case}/{field}\n{result.stdout}')
    return cases


def package(out, cases):
    files = [out / name for name in AUDIT_FILES]
    for case in cases:
        files.append(out / 'pymol' / f'{case}.pml')
        folder = out / 'cases' / case
        files.extend(folder / name for name in CASE_FILES)
        for field in FIELDS:
            png = folder / f'supp_{field}.png'
            if not valid_png(png):
                raise RuntimeError(f'Invalid or missing PNG: {png}')
            files.append(png)
    archive = Path(f'{out.name}.zip')
    temp = archive.with_suffix('.zip.tmp')
    with ZipFile(temp, 'w', compression=ZIP_DEFLATED) as z:
        for file in files:
            z.write(file, Path(out.name) / file.relative_to(out))
    with ZipFile(temp) as z:
        bad = z.testzip()
        if bad is not None or len(z.namelist()) != len(files):
            raise RuntimeError(f'Invalid archive: {bad or temp}')
    temp.replace(archive)
    print(f'Complete: {len(cases)} candidates, {4*len(cases)} PNGs, {archive}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdb-dir', type=Path, default=Path('data/pdb'))
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--n', type=int, default=5)
    parser.add_argument('--render-only', action='store_true',
                        help='Use existing candidate exports and render only missing/invalid PNGs.')
    args = parser.parse_args()
    if args.n < 1:
        parser.error('--n must be positive')
    if not args.render_only:
        prepare(args.out, args.pdb_dir, args.n)
    cases = render(args.out, resume=args.render_only)
    package(args.out, cases)


if __name__ == '__main__':
    main()
