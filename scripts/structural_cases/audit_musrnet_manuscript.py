#!/usr/bin/env python3
"""Run from the mutation_shell repository root; read existing artifacts only."""
from pathlib import Path
import json
import sys
import pandas as pd
import torch
import yaml

ROOT = Path.cwd()
OUT = ROOT / "results/structural_cases"
CFG = ROOT / "configs/call/base_v5_seed42.yaml"


def heading(s):
    print(f"\n=== {s} ===")


def counts():
    heading("1. Dataset and exact primary split")
    cfg = yaml.safe_load(CFG.read_text())
    p = ROOT / cfg["paths"]["samples"]
    manifest = json.loads(p.read_text()) if p.suffix == ".json" else torch.load(
        p, map_location="cpu", weights_only=False)
    meta = pd.DataFrame(manifest["metadata"])
    assert not meta.sample_id.duplicated().any()
    mapping = meta.set_index("sample_id").cluster_id_30.astype(str)
    ids = set(manifest["sample_ids"])
    assert ids == set(mapping.index)
    print(f"TOTAL: {len(ids):,} pairs; {mapping.nunique():,} clusters")
    splits = json.loads((ROOT / cfg["paths"]["splits"]).read_text())
    sample_sets, cluster_sets = {}, {}
    for s in ("train", "valid", "test"):
        raw = splits[s]
        assert len(raw) == len(set(raw)), f"Duplicate IDs in {s}"
        # Match create_or_load_splits: use manifest-present IDs.
        sample_sets[s] = set(raw) & ids
        cluster_sets[s] = set(mapping.loc[list(sample_sets[s])])
        print(f"{s}: {len(sample_sets[s]):,} pairs; {len(cluster_sets[s]):,} clusters; "
              f"{len(set(raw)-ids):,} stale split IDs")
    for a,b in (("train","valid"),("train","test"),("valid","test")):
        assert not sample_sets[a] & sample_sets[b], (a,b,"sample leakage")
        assert not cluster_sets[a] & cluster_sets[b], (a,b,"cluster leakage")
    covered = set.union(*sample_sets.values())
    print(f"Primary split covered: {len(covered):,}/{len(ids):,}; "
          f"unassigned manifest IDs: {len(ids-covered):,}")
    heading("2. Model configuration")
    sys.path.insert(0,str(ROOT))
    from musrnet.constants import RBF_CENTERS, RBF_SIGMA, NUM_RBF
    print("knn_k =", cfg["data"]["knn_k"])
    print("edge_feature_version =", cfg["data"]["edge_feature_version"])
    print("edge_dim =", cfg["model"]["edge_dim"], "basic_dim =", cfg["model"]["basic_dim"])
    print("NUM_RBF =", NUM_RBF, "center range =", (float(RBF_CENTERS[0]),float(RBF_CENTERS[-1])),
          "sigma =", RBF_SIGMA)
    print("Check graph.py::knn_edges for hard cutoff; current source uses kNN without a hard cutoff.")


def cases():
    heading("3. Actual Figure 3 rendered-case IDs")
    selected = pd.read_csv(OUT/"selected_cases.csv",dtype=str).set_index("case")
    replacement = OUT/"selected_nonlocal_replacement.csv"
    if replacement.exists():
        latest = pd.read_csv(replacement,dtype=str).iloc[0].sample_id
        print("Latest nonlocal selection:", latest)
    else:
        latest = None
        print("MISSING:", replacement)
    for case in ("case1_comparison","case2_local","case3_nonlocal"):
        p = OUT/"cases"/case/"metadata.json"
        if not p.exists():
            print(case,"MISSING rendered metadata; selected:",
                  latest if case=="case3_nonlocal" and latest else selected.loc[case,"sample_id"])
            continue
        m = json.loads(p.read_text())
        expected = latest if case=="case3_nonlocal" and latest else selected.loc[case,"sample_id"]
        print(case, "sample_id =", m["sample_id"], "expected selection =",expected)
        print(" ", f"{m['wt_pdb_id'].upper()}:{m.get('wt_chain',m.get('wt_chain_id'))} / "
                   f"{m['mut_pdb_id'].upper()}:{m.get('mut_chain',m.get('mut_chain_id'))}")
        print("  WT AA / mutant AA:",m.get("wt_aa"),m.get("mut_aa"),
              "sequence position:",m.get("mutation_resi"),
              "WT deposited position:",m.get("wt_pdb_number"),
              "mutant deposited position:",m.get("mut_pdb_number"))
        if m["sample_id"] != expected:
            print("  CASE MISMATCH: compare the exact final figure and rendered source before updating caption.")


def correlations():
    heading("4. Folding comparison: Pearson and Spearman")
    p = OUT/"fold_baseline_summary.csv"
    d = pd.read_csv(p)
    d = d[d.metric.isin(["pearson","spearman"])]
    assert len(d)==10, "Expected five models × two metrics"
    print(d[["model","metric","n_clusters","cluster_mean","ci95_low","ci95_high"]].to_string(index=False))
    detail = pd.read_csv(OUT/"fold_baseline_per_sample.csv",dtype={"sample_id":str,"cluster_id_30":str})
    assert detail.model.nunique()==5
    assert not detail.duplicated(["model","sample_id"]).any()
    assert (detail.groupby("model").sample_id.nunique()==221).all()
    print("Defined per-model correlations:",detail.groupby("model")[["pearson","spearman"]].count().to_string())


if __name__ == "__main__":
    for func in (counts,cases,correlations):
        try:
            func()
        except FileNotFoundError as exc:
            print("MISSING:",exc.filename)
