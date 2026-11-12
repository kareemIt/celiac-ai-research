"""Write every train/valid/test fold used by the state-of-the-art comparison to one CSV.

The comparison runs models in separate virtualenvs (chemprop pins lightning, unimol_tools wants
numpy<2), so they cannot import src.data.chem. They read this file instead, which makes the folds
provably identical to the ones every existing TG2 result used rather than merely re-derived.

Four protocols:
  scaffold      631 molecules, 20 seeds. The primary evaluation, identical to every existing result.
  random        631 molecules, 20 seeds. A leakage control, never reported as generalization.
  scaffold_pub  394 molecules, 20 seeds. Arm A of the splitting-strategy comparison.
  paper_lopo    394 molecules, 11 folds. Arm B: leave one source publication out.

Arms A and B cover exactly the same molecules, so the splitting strategy is the only variable
between them.

Row order: `--order canonical` (the default) sorts the molecules by canonical SMILES before
deriving anything and writes the rows in a fixed (protocol, seed, fold, smiles) order, so two
equivalent datasets export byte-identically however their sources were concatenated. This matters
because row order is an input to every model that samples rows -- see src.data.chem.canonical_order
and docs/determinism_2026-11-11.md. `--order table` is the superseded behaviour that produced the
committed results/splits_tg2.csv and splits_tg2v2.csv, and the two orders are a pure reordering of
each other: no fold's membership changes, because `chem.group_split` assigns whole groups and is
already independent of row order.

Reproduce: python scripts/export_splits.py              ->  results/splits_tg2_canonical.csv
           python scripts/export_splits.py --order table ->  results/splits_tg2.csv (as committed)
Verified by tests/test_sota_splits.py, which re-derives each fold and compares it row for row, and
by tests/test_split_row_order.py, which pins the invariance and the reordering claim.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from scripts.audit_replication_feasibility import deal_papers
from src.data import chem, chembl, tg2

OUT = {"table": "results/splits_{target}.csv",
       "canonical": "results/splits_{target}_canonical.csv"}
FOLDS = ("train", "valid", "test")
KINDS = ("scaffold", "random", "scaffold_pub", "paper_lopo", "paper_grouped")
MIN_PER_PAPER = 10  # the criterion scripts/run_second_target.py used to call a paper fold usable
GROUPED_K = 10      # folds for paper_grouped; docs/replication_feasibility.md sets the value
RAW = "data/raw/chembl/{target}_activities.csv"


def chembl_dataset(target):
    """A replication target's labelled molecules, loaded exactly as run_second_target.py does.

    TG2 draws on two sources and needs tg2.combined; CDK2 and MAO-B are ChEMBL-only, so the loader
    is the simpler one already used for them -- not a second curation path.
    """
    raw = chembl.load_raw(RAW.format(target=target))
    lab = chembl.classification(raw)
    doc = chembl._usable(raw).groupby("smiles")["document_chembl_id"].first()
    return lab.assign(paper=lab.smiles.map(doc)).dropna(subset=["paper"]).reset_index(drop=True)


def dataset(blank_qualifier="drop"):
    """The 631-molecule combined set, with the source publication where ChEMBL records one.

    `blank_qualifier` is pinned to "drop" rather than following `tg2.BLANK_DEFAULT`, deliberately.
    Every result in results/ was computed on the folds in results/splits_tg2.csv, and those folds
    are the 631 molecules the superseded policy produced. Following the corrected default here
    would silently regenerate a 720-molecule split file, leaving every committed comparison scored
    on molecules the new splits no longer contain. Exporting under the corrected policy is a
    separate and deliberate act: it needs a new split file and a full re-run of the sweep, not a
    changed default. See docs/label_policy_fix_2026-11-11.md.

    Provenance is taken from ChEMBL for every molecule ChEMBL knows, including the 173 the PubChem
    export also carries: the label still comes from tg2.combined (PubChem wins where both have a
    value), only the paper attribution is added. The PubChem export records no provenance of its
    own, so molecules ChEMBL has never seen get no paper and stay out of the publication arms.
    """
    df = tg2.combined("classification", blank_qualifier=blank_qualifier)
    raw = chembl.load_raw()
    doc = chembl._usable(raw).groupby("smiles")["document_chembl_id"].first()
    return df.assign(paper=df["smiles"].map(doc))


def publication_subset(df):
    """Molecules from publications contributing at least MIN_PER_PAPER labelled molecules.

    TG2 has only 17 attributable publications and the largest seven hold 394 of 460 molecules, so a
    random 80/10/10 group split over papers produces test folds of 1 to 45 molecules and leaves 4
    of 20 seeds with a single class. Leave-one-publication-out instead gives one fold per paper,
    tests every molecule exactly once, and needs no seed.
    """
    big = df["paper"].value_counts()
    keep = big[big >= MIN_PER_PAPER].index
    return df[df["paper"].isin(keep)].reset_index(drop=True)


def lopo(sub):
    """Leave one publication out. Valid is a scaffold slice of the remaining papers, so the held-out
    paper contributes nothing to tuning or early stopping. `seed` indexes the held-out paper."""
    papers = sorted(sub["paper"].unique())
    for i, paper in enumerate(papers):
        test = sub.index[sub["paper"] == paper].to_numpy()
        rest = sub.index[sub["paper"] != paper].to_numpy()
        inner = chem.scaffold_split(sub.loc[rest, "smiles"].tolist(), frac=(0.9, 0.1, 0.0), seed=i)
        yield i, paper, (rest[inner[0]], rest[inner[1]], test)


def grouped(sub, k, seed=0):
    """Leave K disjoint blocks of whole publications out, one block per fold.

    Valid is a scaffold slice of the remaining papers, exactly as in `lopo`, so the held-out
    publications contribute nothing to tuning or early stopping. `seed` indexes the fold, and the
    assignment draw is fixed at `seed=0` -- re-dealing is a separate sensitivity run, not a fold.
    """
    fold_of = deal_papers(sub, k, seed=seed).to_numpy()
    for f in range(k):
        test = sub.index[fold_of == f].to_numpy()
        rest = sub.index[fold_of != f].to_numpy()
        inner = chem.scaffold_split(sub.loc[rest, "smiles"].tolist(), frac=(0.9, 0.1, 0.0), seed=f)
        yield f, (rest[inner[0]], rest[inner[1]], test)


def ordered_rows(out):
    """The exported rows in a fixed (protocol, seed, fold, smiles) order.

    The protocol and fold keys are ordered categoricals rather than strings so the file keeps its
    readable grouping instead of sorting "paper_lopo" above "scaffold" and "test" above "train".
    A molecule appears once per (protocol, seed, fold), so the key is unique and nothing ties.
    """
    key = pd.DataFrame({
        "kind": pd.Categorical(out["split_kind"], categories=KINDS, ordered=True),
        "seed": out["seed"],
        "fold": pd.Categorical(out["fold"], categories=FOLDS, ordered=True),
        "smiles": out["smiles"],
    })
    return out.loc[key.sort_values(list(key.columns), kind="stable").index].reset_index(drop=True)


def splits(df, seeds, grouped_k=None, order="canonical"):
    """One row per molecule per fold per protocol.

    `grouped_k` adds the paper_grouped protocol. It is off for TG2, whose 17 publications put 394
    of 460 molecules in the largest seven, so grouped folds there would be wildly uneven and
    leave-one-publication-out is both affordable and better.

    `order` is "canonical" or "table"; see the module docstring. Canonical sorts the input as well
    as the output, because `deal_papers` (paper_grouped) breaks ties in `value_counts` by order of
    appearance, so the *membership* of a grouped fold -- not just the stored order -- would
    otherwise depend on how the table was concatenated.
    """
    if order not in OUT:
        raise ValueError(f"order must be one of {sorted(OUT)}, not {order!r}")
    if order == "canonical":
        df = chem.canonical_order(df)
    sub = publication_subset(df)
    rows = []
    for kind, frame, split in (
        ("scaffold", df, lambda s: chem.scaffold_split(df["smiles"].tolist(), seed=s)),
        ("random", df, lambda s: chem.group_split(np.arange(len(df)), seed=s)),
        ("scaffold_pub", sub, lambda s: chem.scaffold_split(sub["smiles"].tolist(), seed=s)),
    ):
        for seed in seeds:
            for fold, idx in zip(FOLDS, split(seed)):
                rows.append(frame.iloc[idx].assign(split_kind=kind, seed=seed, fold=fold))

    for i, paper, idx in lopo(sub):
        for fold, part in zip(FOLDS, idx):
            rows.append(sub.loc[part].assign(split_kind="paper_lopo", seed=i, fold=fold,
                                             held_out_paper=paper))

    if grouped_k:
        for i, idx in grouped(sub, grouped_k):
            for fold, part in zip(FOLDS, idx):
                rows.append(sub.loc[part].assign(split_kind="paper_grouped", seed=i, fold=fold))

    cols = ["split_kind", "seed", "fold", "smiles", "y", "source", "paper", "held_out_paper"]
    out = pd.concat(rows, ignore_index=True).reindex(columns=cols)
    return out if order == "table" else ordered_rows(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="tg2", choices=["tg2", "tg2v2", "cdk2", "maob"])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--order", default="canonical", choices=sorted(OUT))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # Each order writes its own path. The committed splits_tg2.csv and splits_tg2v2.csv are the
    # table-order files every result in results/ was scored on, and a canonical export must never
    # land on one of them: the rows would be the same rows, but a random forest fitted on the
    # reordered table is a different forest. See docs/determinism_2026-11-11.md.
    out_path = args.out or OUT[args.order].format(target=args.target)
    # tg2v2 is the same TG2 target under the corrected blank-qualifier policy, exported to
    # its own file so results/splits_tg2.csv -- which every committed result was scored on --
    # is never touched. See docs/label_policy_fix_2026-11-11.md.
    if args.target == "tg2":
        df = dataset()
    elif args.target == "tg2v2":
        df = dataset(blank_qualifier="exact")
    else:
        df = chembl_dataset(args.target)
    sub = publication_subset(df)
    out = splits(df, range(args.seeds), order=args.order,
                 grouped_k=None if args.target.startswith("tg2") else GROUPED_K)
    out.to_csv(out_path, index=False)

    print(f"{len(df)} molecules, {int(df.y.sum())} potent ({df.y.mean():.1%}); "
          f"{df['paper'].notna().sum()} attributable to {df['paper'].nunique()} publications")
    print(f"publication subset (>= {MIN_PER_PAPER} molecules/paper): {len(sub)} molecules, "
          f"{sub['paper'].nunique()} papers, {sub.y.mean():.1%} potent")
    print(f"{len(out)} rows in {args.order} order -> {out_path}\n")
    print(f"{'protocol':<15}{'folds':>6}{'test n':>14}{'% potent':>12}{'1-class':>9}")
    for kind, g in out.groupby("split_kind", sort=False):
        t = g[g.fold == "test"].groupby("seed")
        sizes, pos, cls = t.size(), t["y"].mean(), t["y"].nunique()
        print(f"{kind:<15}{len(sizes):>6}{f'{sizes.min()}-{sizes.max()}':>14}"
              f"{f'{pos.mean():.1%}':>12}{int((cls == 1).sum()):>9}")


if __name__ == "__main__":
    main()
