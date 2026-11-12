"""What actually moves a random-forest AUROC between two runs on "the same" data.

docs/tg2v2_sweep_2026-11-11.md §2 recorded the random forest's `paper_lopo` mean moving
0.612 -> 0.668 "with no change in its data" and attributed it to run-to-run nondeterminism, on the
strength of the two split files holding the same 444 molecules with the same labels and the same
folds. This script tests that attribution instead of assuming it, by perturbing one thing at a time
on a fixed fold and seeing which perturbation reproduces the 0.056.

Four arms, each a complete fit-tune-score pass of `fit_sklearn`'s grid:

  repeat    the same call again, nothing changed. Tests whether the pipeline is deterministic
            inside one process at all.
  serial    n_jobs=1 instead of the committed -1. With `n_jobs=-1` joblib accumulates per-tree
            probabilities in thread-completion order, which is the mechanism the earlier note
            blamed; a fixed reduction order removes it.
  reseed    a different `random_state` for the estimator, holding data and folds fixed. This is
            the honest "how much does this model wobble" number, and it is a lower bound on what
            any re-run can resolve.
  permute   the training rows in a different order, same molecules, same labels, same fold. A
            forest's bootstrap draw is taken over row positions, so order is an input to the
            model even though it carries no information.

The last arm is the one that matters here, because the two split files differ in exactly that way:
aligned on (seed, fold, smiles) their labels and fold assignments agree on all 4,884 `paper_lopo`
rows and only the `source` column differs, flipping chembl -> pubchem for 341 of the 444 molecules.
`tg2.combined` emits the PubChem block before the ChEMBL block, so a molecule that gains a PubChem
IC50 under the corrected policy moves position in the table, and `export_splits.py` writes rows in
table order. Same data, different order.

Usage:
  python scripts/measure_rf_repeats.py --split paper_lopo --repeats 10
  python scripts/measure_rf_repeats.py --split scaffold --seeds 20 --models rf,xgb,logreg \\
      --arms repeat,permute --repeats 5
Writes results/rf_repeats_<split>.csv, one row per fold/model/arm/repeat, after every fold so a
long run can be interrupted. No committed result file is touched.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_sota import (FEATURES, _fmt, _valid_score, expand, load_folds, paths,  # noqa: E402
                      sklearn_grids)
from src.evaluation.metrics import classification  # noqa: E402

ARMS = ("repeat", "serial", "reseed", "permute")


def one_pass(fold, seed, model="rf", arm="repeat", rep=0, X=None):
    """fit_sklearn's sklearn branch with one perturbation applied.

    Kept as a copy rather than parameterising run_sota.fit_sklearn: that function produced every
    committed number in this project and is not worth touching for a probe. `X` is passed in
    because featurising is a pure function of the SMILES and this is called hundreds of times per
    fold -- recomputing it each time costs more than every model fit put together.
    """
    from sklearn.linear_model import LogisticRegression
    cls, feat, params = sklearn_grids()[model]
    if arm == "serial":
        if "n_jobs" in params:
            params = {**params, "n_jobs": [1]}
        elif model == "xgb":
            params = {**params, "nthread": [1]}
    fit_seed = seed + 1000 * (rep + 1) if arm == "reseed" else seed

    y = fold["y"]
    if X is None:
        X = FEATURES[feat](fold["smiles"])
    tr, va, te = fold["idx"]
    if arm == "permute":
        # a different order of the same training rows; the valid and test folds are untouched so
        # the thing being scored does not change
        tr = np.random.default_rng(10_000 + rep).permutation(tr)

    best = None
    for cfg in expand(params):
        m = cls(**cfg) if cls is LogisticRegression else cls(random_state=fit_seed, **cfg)
        m.fit(X[tr], y[tr])
        score = _valid_score(y[va], m.predict_proba(X[va])[:, 1])
        if best is None or score[0] > best[0][0]:
            best = (score, cfg, m)
    (va_auc, _va_brier), cfg, m = best
    p = m.predict_proba(X[te])[:, 1]
    return {"config": _fmt(cfg), "valid_auroc": va_auc, **classification(y[te], p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="tg2v2")
    ap.add_argument("--split", default="paper_lopo")
    ap.add_argument("--seeds", type=int, default=None, help="limit seeded protocols to the first N")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--models", default="rf", help="comma-separated: rf,xgb,logreg")
    ap.add_argument("--arms", default=",".join(ARMS), help=f"comma-separated: {','.join(ARMS)}")
    ap.add_argument("--out", default=None, help="output stem; defaults to rf_repeats_<split>")
    a = ap.parse_args()
    models, arms = a.models.split(","), a.arms.split(",")
    bad = set(arms) - set(ARMS)
    if bad:
        raise SystemExit(f"unknown arm(s) {sorted(bad)}; choose from {list(ARMS)}")

    splits_path, _metrics, _preds = paths(a.target)
    folds = list(load_folds(a.split, a.seeds, str(ROOT / splits_path)))
    out = ROOT / "results" / f"{a.out or 'rf_repeats_' + a.split}.csv"
    rows = []
    for fold in folds:
        te = fold["idx"][2]
        n_pos, n_neg = int((fold["y"][te] == 1).sum()), int((fold["y"][te] == 0).sum())
        feats = {}   # one featurisation per (fold, representation), shared across arms and repeats
        for model in models:
            feat = sklearn_grids()[model][1]
            X = feats.setdefault(feat, FEATURES[feat](fold["smiles"]))
            for arm in arms:
                for r in range(a.repeats):
                    res = one_pass(fold, fold["seed"], model, arm, r, X)
                    rows.append({"target": a.target, "split": a.split, "seed": fold["seed"],
                                 "model": model, "arm": arm, "repeat": r, "n_test": len(te),
                                 "n_pos": n_pos, "n_neg": n_neg, **res})
        d = pd.DataFrame(rows)
        d.to_csv(out, index=False)   # after every fold: these runs are long enough to be killed
        g0 = d[d.seed == fold["seed"]]
        for model in models:
            for arm in arms:
                g = g0[(g0.arm == arm) & (g0.model == model)]
                print(f"  fold {fold['seed']:>3} {model:>6} {arm:<8} "
                      f"auroc {g.auroc.min():.4f}-{g.auroc.max():.4f} "
                      f"spread {g.auroc.max() - g.auroc.min():.4f} "
                      f"configs {g.config.nunique()}", flush=True)

    d = pd.DataFrame(rows)
    print("\n## mean AUROC over folds, per arm (the quantity the sweep compared)")
    for model in models:
        for arm in arms:
            g = d[(d.arm == arm) & (d.model == model)]
            per_rep = g.groupby("repeat").auroc.mean()        # NaN folds drop, as in the sweep
            print(f"  {model:>6} {arm:<8} mean {per_rep.mean():.4f}  "
                  f"range {per_rep.min():.4f}-{per_rep.max():.4f}  "
                  f"spread {per_rep.max() - per_rep.min():.4f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
