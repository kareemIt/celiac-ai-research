"""Is the stability sweep complete, internally consistent, and reproducible?

The sweep is 9.2 hours of compute whose output is now carrying a manuscript claim, so the claim
should not rest on the runner having behaved. Four questions, in increasing order of strength:

  1. complete      -- is every planned block present, with the right number of folds?
  2. matched       -- do the saved predictions reproduce the saved metrics, row for row?
  3. paired        -- does every model score the identical test molecules in a given fold?
  4. reproducible  -- does re-fitting a block today return the same numbers?

(2) is the one that matters most. The metrics and the predictions were written by the same loop but
from different objects, so recomputing AUROC from the predictions is an independent check that the
two files describe the same fits -- a mis-keyed append would show up here and nowhere else.

(4) costs one fit per sampled block, so it is `--refit N` and off by default.

Usage:
  python scripts/verify_ranking_stability.py
  python scripts/verify_ranking_stability.py --refit 4
  python scripts/verify_ranking_stability.py --fixed        # the fixed-configuration sweep
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.run_ranking_stability import (FIXED, FIXED_PREDS, OUT, PREDS, SPLITS, modal_params,
                                           perturbed)
from scripts.run_sota import fit_sklearn, load_folds

BLOCK = ["arm", "rep", "model", "split"]
FOLDS = {"scaffold": 20, "paper_lopo": 11}
TOL = 1e-9


def check(ok, label, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"   {detail}" if detail else ""))
    return bool(ok)


def single_class_folds(p):
    """Folds whose test set holds one label. AUROC is undefined there, for every model equally."""
    n = p.groupby(["split", "seed"]).y.nunique()
    return set(n[n == 1].index)


def complete(d, p, reps):
    print("\n## 1. Complete")
    blocks = d.groupby(BLOCK).size()
    want = len(d.arm.unique()) * reps * len(d.model.unique()) * len(FOLDS)
    sizes = {p: sorted(blocks.xs(p, level="split").unique()) for p in d.split.unique()}
    return all([
        check(len(blocks) == want, f"{want} blocks present", f"found {len(blocks)}"),
        check(all(sizes[p] == [FOLDS[p]] for p in sizes), "every block has its full fold set",
              ", ".join(f"{p}: {sizes[p]}" for p in sizes)),
        check(len(d) == sum(FOLDS[p] * len(blocks.xs(p, level="split")) for p in sizes),
              f"{len(d)} fits, no duplicate or missing fold rows"),
        check(not d.duplicated(BLOCK + ["seed"]).any(), "no fold appears twice in a block"),
        check(d.auroc.dropna().between(0, 1).all(), "every AUROC that exists is in [0, 1]"),
        check(missing_only_where_undefined(d, p), "AUROC is missing only on single-class folds",
              describe_missing(d, p)),
    ])


def missing_only_where_undefined(d, p):
    single = single_class_folds(p)
    got = set(map(tuple, d[d.auroc.isna()][["split", "seed"]].drop_duplicates().to_numpy()))
    n_expected = len(d[d[["split", "seed"]].apply(tuple, axis=1).isin(single)])
    return got == single and d.auroc.isna().sum() == n_expected


def describe_missing(d, p):
    single = single_class_folds(p)
    if not single:
        return "none missing"
    who = d[d.auroc.isna()].drop_duplicates(["split", "seed"])
    return (f"{d.auroc.isna().sum()} fits on {len(single)} fold(s): "
            + ", ".join(f"{r.split} fold {r.seed} ({r.held_out_paper}, n={r.n_test})"
                        for _, r in who.iterrows()))


def matched(d, p):
    """Recompute each block's AUROC from the saved predictions and compare to the saved metric."""
    print("\n## 2. Matched: the predictions reproduce the metrics")
    key = BLOCK + ["seed"]
    got = (p.groupby(key).apply(lambda g: roc_auc_score(g.y, g.p) if g.y.nunique() > 1 else np.nan,
                                include_groups=False)
           .rename("recomputed").reset_index())
    j = d[key + ["auroc", "n_test"]].merge(got, on=key, how="outer", indicator=True)
    both = j[j._merge == "both"]
    gap = (both.auroc - both.recomputed).abs()
    sizes = p.groupby(key).size().rename("rows").reset_index()
    n = d[key + ["n_test"]].merge(sizes, on=key)
    return all([
        check((j._merge == "both").all(), "every metric row has its predictions and vice versa",
              f"{(j._merge != 'both').sum()} unmatched"),
        check(len(p) == d.n_test.sum(), f"{len(p)} predictions = sum of n_test"),
        check((n.n_test == n.rows).all(), "each fold's prediction count equals its recorded n_test"),
        check(gap.max() < TOL, "recomputed AUROC equals the saved AUROC",
              f"max |diff| {gap.max():.2e} over {len(both)} folds"),
        check(p.y.isin([0, 1]).all() and p.p.between(0, 1).all(), "labels binary, probabilities in [0,1]"),
    ])


def paired(p):
    """Every model must see the same test molecules in a fold, or no paired comparison is valid."""
    print("\n## 3. Paired: identical test molecules per fold")
    per = p.groupby(["split", "seed", "arm", "rep", "model"]).smiles.apply(frozenset)
    bad = []
    for (split, seed), g in per.groupby(level=["split", "seed"]):
        if len(set(g)) > 1:
            bad.append(f"{split} fold {seed}: {len(set(g))} distinct test sets")
    labels = p.groupby(["split", "seed", "smiles"]).y.nunique()
    return all([
        check(not bad, "one test set per fold across all arms, reps and models",
              "; ".join(bad[:3]) if bad else f"{len(per.groupby(level=['split', 'seed']))} folds"),
        check((labels == 1).all(), "a molecule's label never differs between models in a fold"),
    ])


def reproducible(d, n, target, fixed, seed=0):
    """Re-fit sampled blocks and compare to what the sweep recorded."""
    print(f"\n## 4. Reproducible: re-fitting {n} sampled block(s)")
    rng = np.random.default_rng(seed)
    blocks = d[BLOCK].drop_duplicates().reset_index(drop=True)
    pick = blocks.loc[rng.choice(len(blocks), size=min(n, len(blocks)), replace=False)]
    splits_path = SPLITS.format(target=target)
    pinned, ok = {}, []
    for _, b in pick.iterrows():
        if fixed and (b.model, b.split) not in pinned:
            pinned[(b.model, b.split)] = modal_params(b.model, b.split, OUT.format(target=target))
        grid = pinned[(b.model, b.split)][0] if fixed else None
        want = d[(d[BLOCK] == b[BLOCK].values).all(axis=1)].set_index("seed").auroc
        got = {}
        for fold in load_folds(b.split, None, splits_path):
            f, est = perturbed(fold, b.arm, int(b.rep))
            pred, _ = fit_sklearn(b.model, f, est, grid)
            te = f["idx"][2]
            y = f["y"][te]
            got[fold["seed"]] = roc_auc_score(y, pred) if len(set(y)) > 1 else np.nan
        gap = max(abs(want[s] - got[s]) for s in got if not np.isnan(got[s]))
        ok.append(check(gap < TOL, f"{b.arm}/rep {b.rep}/{b.model}/{b.split} re-fits identically",
                        f"max |diff| {gap:.2e} over {len(got)} folds"))
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="tg2")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--refit", type=int, default=0, help="re-fit this many random blocks")
    ap.add_argument("--fixed", action="store_true", help="verify the fixed-configuration sweep")
    ap.add_argument("--refit-seed", type=int, default=0, help="which blocks --refit samples")
    args = ap.parse_args()

    m, q = (FIXED, FIXED_PREDS) if args.fixed else (OUT, PREDS)
    mp, pp = m.format(target=args.target), q.format(target=args.target)
    for path in (mp, pp):
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found")
    d, p = pd.read_csv(mp), pd.read_csv(pp)
    print(f"{mp}: {len(d)} fits\n{pp}: {len(p)} predictions")

    ok = [complete(d, p, args.reps), matched(d, p), paired(p)]
    if args.refit:
        ok.append(reproducible(d, args.refit, args.target, args.fixed, args.refit_seed))
    print("\n" + ("ALL CHECKS PASS" if all(ok) else "SOME CHECKS FAILED"))
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
