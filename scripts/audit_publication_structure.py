"""What the publication groups in the corrected TG2 set actually look like, before any training.

Phase 1 found one thing that survived multiplicity adjustment: every model, Qwen included,
reproduces each source publication's own class prior rather than reading the molecule
(docs/qwen_diagnostic_2026-11-16.md, Spearman rho = -0.876 for the false-negative rate against the
paper's active fraction, p_Holm = 0.0004). The proposed remedy is publication-balanced sampling. A
remedy is only worth GPU time if the structure it manipulates is there, so this audits it first.

Four questions, all on CPU, nothing fitted:

  1. **Class balance and size.** Per publication: molecules, active fraction with a Wilson interval,
     and the share of the whole set. A prior effect can only be removed if the priors differ by more
     than their own sampling noise, and only reweighted if no single publication dominates.
  2. **Scaffold composition.** Are publications and scaffolds the same grouping? If a paper is one
     analog series, then balancing publications *is* balancing chemotypes, and a gain could not be
     attributed to the publication prior. Measured as Murcko scaffold counts, the largest series'
     share, how many scaffolds a paper shares with any other, and the mean nearest-neighbour
     Tanimoto from each paper's molecules to every other paper's.
  3. **Assay source.** Are assays nested inside publications? If they are, "publication" and
     "protocol" cannot be told apart and the intervention's mechanism stays ambiguous -- a limit to
     state in advance rather than discover later. Also reports each paper's assay types and the
     share of rows carrying the known Factor XIII-A assay description defect
     (docs/fxiiia_annotation_2026-11-12.md: metadata, not wrong-protein data).
  4. **Reach and resolution.** How many molecules carry no publication at all (the PubChem export
     records none, so they cannot be balanced), how the attributable ones land in each of the ten
     committed scaffold folds, and the effective number of publications per train fold -- which is
     what the next experiment's statistical resolution is actually limited by.

Usage: python scripts/audit_publication_structure.py [--min-molecules 5]
Outputs: results/publication_structure.csv       per publication
         results/publication_folds.csv           per (seed, fold) publication composition
         results/publication_structure_summary.csv  the four headline facts
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from export_splits import dataset  # noqa: E402
from src.data import chem, chembl  # noqa: E402

RESULTS = ROOT / "results"
RAW_CHEMBL = "data/raw/chembl/tg2_activities.csv"
SEEDS = 10
FXIIIA = "factor xiii"      # the known mis-described assay; see docs/fxiiia_annotation_2026-11-12


def wilson(k, n, z=1.96):
    """Wilson interval for a proportion. Used instead of normal-approximation because several
    publications hold under 12 molecules, where the approximation is simply wrong."""
    if n == 0:
        return np.nan, np.nan
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    halfwidth = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - halfwidth, centre + halfwidth


def effective_n(counts):
    """Kish effective sample size, sum(w)^2 / sum(w^2). Eleven publications of which one holds a
    quarter of the molecules do not give eleven publications' worth of resolution; this says how
    many they give."""
    c = np.asarray(counts, dtype=float)
    return c.sum() ** 2 / (c ** 2).sum() if c.sum() else 0.0


def assay_meta():
    """Per molecule: its first-record assay, assay type and description, from ChEMBL.

    First-record attribution, matching how the publication is attributed in export_splits.dataset,
    so the two groupings are built the same way and any overlap between them is not a method
    artefact.
    """
    usable = chembl._usable(chembl.load_raw(RAW_CHEMBL))
    by = usable.groupby("smiles")
    return pd.DataFrame({"assay": by.assay_chembl_id.first(),
                         "assay_type": by.assay_type.first(),
                         "assay_desc": by.assay_description.first().fillna(""),
                         "assays_all": by.assay_chembl_id.nunique()})


def per_publication(d, meta, min_molecules):
    """Question 1 and 2 and 3, one row per publication."""
    d = d.assign(scaffold=[chem.MurckoScaffold.MurckoScaffoldSmiles(s) for s in d.smiles])
    fp = chem.morgan(d.smiles.tolist()).astype(np.float32)
    inter = fp @ fp.T
    size = fp.sum(1)
    tan = inter / (size[:, None] + size[None, :] - inter)
    np.fill_diagonal(tan, -1.0)

    scaf_of = {p: set(g.scaffold) for p, g in d.groupby("paper")}
    rows = []
    for paper, g in d.groupby("paper"):
        idx = g.index.to_numpy()
        others = d.index.difference(idx).to_numpy()
        mine = scaf_of[paper]
        shared = {s for other, ss in scaf_of.items() if other != paper for s in ss & mine}
        m = meta.reindex(g.smiles)
        lo, hi = wilson(int(g.y.sum()), len(g))
        rows.append({
            "paper": paper, "molecules": len(g), "actives": int(g.y.sum()),
            "active_fraction": g.y.mean(), "active_lo": lo, "active_hi": hi,
            "set_share": len(g) / len(d),
            "scaffolds": g.scaffold.nunique(),
            "largest_series_share": g.scaffold.value_counts().iloc[0] / len(g),
            "scaffolds_shared_with_other_papers": len(shared),
            "shared_scaffold_molecule_share": g.scaffold.isin(shared).mean(),
            "mean_max_tanimoto_to_other_papers": float(tan[np.ix_(idx, others)].max(1).mean()),
            "assays": int(m.assay.nunique()),
            "assay_types": "/".join(sorted(m.assay_type.dropna().unique())),
            "fxiiia_described_share": m.assay_desc.str.lower().str.contains(FXIIIA).mean(),
            "included": len(g) >= min_molecules,
        })
    return pd.DataFrame(rows).sort_values("molecules", ascending=False), tan


def assay_nesting(d, meta):
    """Question 3: is any assay used by more than one publication?"""
    m = d.join(meta, on="smiles").dropna(subset=["assay"])
    per_assay = m.groupby("assay").paper.nunique()
    per_paper = m.groupby("paper").assay.nunique()
    return {"molecules_with_assay": len(m),
            "assays": int(per_assay.size),
            "assays_spanning_multiple_papers": int((per_assay > 1).sum()),
            "papers_with_multiple_assays": int((per_paper > 1).sum()),
            "nested": bool((per_assay > 1).sum() == 0)}


def fold_composition(d, min_molecules):
    """Question 4: how the attributable publications land in the ten committed scaffold folds.

    The split is recomputed with chem.scaffold_split on the same molecules, which is the call every
    Qwen run makes, rather than read from the 631-molecule committed split file.
    """
    big = d.paper.value_counts()
    keep = set(big[big >= min_molecules].index)
    rows = []
    for seed in range(SEEDS):
        parts = chem.scaffold_split(d.smiles.tolist(), seed=seed)
        for name, idx in zip(("train", "valid", "test"), parts):
            g = d.iloc[idx]
            att = g.dropna(subset=["paper"])
            counts = att[att.paper.isin(keep)].paper.value_counts()
            rows.append({"seed": seed, "fold": name, "molecules": len(g),
                         "attributable": len(att), "attributable_share": len(att) / max(len(g), 1),
                         "publications": int(counts.size),
                         "effective_publications": effective_n(counts),
                         "largest_publication_share": counts.iloc[0] / counts.sum()
                         if counts.size else np.nan,
                         "active_fraction": g.y.mean()})
    return pd.DataFrame(rows)


def main(min_molecules):
    raw = dataset("exact")
    meta = assay_meta()
    att = raw.dropna(subset=["paper"]).reset_index(drop=True)

    pub, tan = per_publication(att, meta, min_molecules)
    pub.to_csv(RESULTS / "publication_structure.csv", index=False)
    cols = ["paper", "molecules", "actives", "active_fraction", "active_lo", "active_hi",
            "scaffolds", "largest_series_share", "shared_scaffold_molecule_share",
            "mean_max_tanimoto_to_other_papers", "assays", "fxiiia_described_share", "included"]
    print("## 1-3. per publication (corrected 720-molecule set, attributable molecules only)")
    print(pub[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"), "\n")

    inc = pub[pub.included]
    print(f"publications with >= {min_molecules} molecules: {len(inc)} of {len(pub)}, "
          f"holding {inc.molecules.sum()} of {len(att)} attributable molecules")
    print(f"active fraction across those: {inc.active_fraction.min():.3f} to "
          f"{inc.active_fraction.max():.3f}")
    widest = (inc.active_hi - inc.active_lo).max()
    print(f"widest Wilson interval among them: {widest:.3f} "
          f"({inc.loc[(inc.active_hi - inc.active_lo).idxmax(), 'paper']})")
    print(f"effective number of publications (Kish): {effective_n(inc.molecules):.2f} of {len(inc)}")

    nest = assay_nesting(att, meta)
    print("\n## 3. assay nesting")
    for k, v in nest.items():
        print(f"  {k}: {v}")

    folds = fold_composition(raw, min_molecules)
    folds.to_csv(RESULTS / "publication_folds.csv", index=False)
    tr = folds[folds.fold == "train"]
    print("\n## 4. reach and per-fold resolution (ten committed scaffold seeds)")
    print(f"  molecules with no publication at all: {raw.paper.isna().sum()} of {len(raw)} "
          f"({raw.paper.isna().mean():.1%}) -- these cannot be balanced")
    print(folds.groupby("fold")[["molecules", "attributable_share", "publications",
                                 "effective_publications", "largest_publication_share"]]
          .mean().to_string(), "\n")
    print(f"  train folds: {tr.publications.min()}-{tr.publications.max()} publications, "
          f"effective {tr.effective_publications.min():.2f}-{tr.effective_publications.max():.2f}, "
          f"largest holds {tr.largest_publication_share.max():.1%} at worst")

    summary = pd.DataFrame([
        {"fact": "publications_total", "value": len(pub)},
        {"fact": f"publications_ge_{min_molecules}", "value": len(inc)},
        {"fact": "attributable_molecules", "value": len(att)},
        {"fact": "unattributable_molecules", "value": int(raw.paper.isna().sum())},
        {"fact": "effective_publications_kish", "value": round(effective_n(inc.molecules), 3)},
        {"fact": "active_fraction_min", "value": round(inc.active_fraction.min(), 4)},
        {"fact": "active_fraction_max", "value": round(inc.active_fraction.max(), 4)},
        {"fact": "widest_wilson_width", "value": round(widest, 4)},
        {"fact": "max_shared_scaffold_molecule_share",
         "value": round(inc.shared_scaffold_molecule_share.max(), 4)},
        {"fact": "mean_largest_series_share", "value": round(inc.largest_series_share.mean(), 4)},
        {"fact": "assays_spanning_multiple_papers",
         "value": nest["assays_spanning_multiple_papers"]},
        {"fact": "assays_nested_in_publications", "value": int(nest["nested"])},
        {"fact": "train_effective_publications_mean",
         "value": round(tr.effective_publications.mean(), 3)},
        {"fact": "train_largest_publication_share_mean",
         "value": round(tr.largest_publication_share.mean(), 4)},
    ])
    summary.to_csv(RESULTS / "publication_structure_summary.csv", index=False)
    return pub, folds, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-molecules", type=int, default=5,
                    help="the cutoff Phase 1 and analyse_error_sources.py already use")
    a = ap.parse_args()
    main(a.min_molecules)
