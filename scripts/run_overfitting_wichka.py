"""The §5.21 overfitting decomposition, applied to the Wichka & Lai pipeline.

Phase 5 left one of the seven questions open: is there evidence of overfitting in *their* model, and
how much of its decline is distribution shift? §5.21 answered that for our three model families and
`scripts/run_overfitting.py` is the measurement; this runs the same decomposition on their pipeline
so the two are comparable rather than argued about.

Identical design to run_overfitting.py, deliberately: for each committed fold, fit on the training
fold and score it on itself (`in_sample`), take a grouped inner 5-fold inside the training fold
using the same grouping as the outer split (`oof`), score the outer test fold at full training size
(`test`) and at the inner folds' reduced size (`test_small`, the mean of the inner models' scores on
the outer test fold, so it costs no extra fits). Then `overfit_gap = in_sample - oof`,
`shift_gap = oof - test_small`, `size_effect = test - test_small`, with `size_effect` the
learning-curve control the design named as its largest threat.

The one difference from run_overfitting.py is what a "fit" is. Their pipeline carries its own
preprocessing, so the correlation filter, the variance filter and the scaler are refit on whatever
training set is in use -- outer train for the outer model, inner train for each inner model. Leaving
them fixed across the inner folds would leak the inner test rows into the selection and make `oof`
optimistic, which is the one thing this measurement cannot afford.

Output: results/overfitting_wichka.csv. run_overfitting.py's results/overfitting_tier1.csv is not
touched, and nothing here refits any of our own committed models.

Usage: python scripts/run_overfitting_wichka.py [--limit N]
"""
import argparse
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")  # see run_wichka_phase2: threaded BLAS is ~30x slower here

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from rdkit import RDLogger  # noqa: E402
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from reproduce_wichka import their_model  # noqa: E402
from run_overfitting import K, auroc, inner_groups  # noqa: E402
from run_sota import load_folds  # noqa: E402
from run_wichka_phase2 import WORKERS, raw_features, select  # noqa: E402

SPLITS = ROOT / "results" / "splits_tg2.csv"


def fit_theirs(fp, desc, y, rows, seed):
    """Their pipeline fitted on `rows`: selection, scaling and model, all from those rows only.

    Returns a function scoring any row set, so a caller cannot accidentally score data through a
    pipeline that was fitted on different rows -- the mistake this whole measurement would be
    ruined by.
    """
    fp_sel, n_bits = select(fp[rows], fp)
    X = np.hstack([fp_sel, desc])
    sc = StandardScaler().fit(X[rows])
    np.random.seed(1000 + int(seed))  # their base estimator resamples on global NumPy state
    model = their_model().fit(sc.transform(X[rows]), y[rows])
    return (lambda idx: model.predict_proba(sc.transform(X[idx]))[:, 1]), n_bits, model


def one_fold(fold, split, fp, desc):
    y, seed = fold["y"], fold["seed"]
    tr, _va, te = fold["idx"]
    t0 = time.perf_counter()

    score_outer, n_bits, model = fit_theirs(fp, desc, y, tr, seed)
    p_test = score_outer(te)
    row = {"model": "wichka_ada_mlp", "split": split, "seed": seed, "n_bits": n_bits,
           "n_train": len(tr), "n_test": len(te),
           "estimators_fitted": len(model.estimators_),
           "in_sample": auroc(y[tr], score_outer(tr)), "test": auroc(y[te], p_test)}

    groups = inner_groups(fold, split, tr)
    n_groups = len(set(groups)) if groups is not None else len(tr)
    k = min(K, n_groups)
    if k < 2:
        row.update({"oof": np.nan, "test_small": np.nan, "inner_folds": 0,
                    "inner_groups": n_groups, "fit_seconds": round(time.perf_counter() - t0, 1)})
        return row

    splitter = (GroupKFold(n_splits=k).split(np.asarray(tr), y[tr], groups)
                if groups is not None
                else KFold(n_splits=k, shuffle=True, random_state=seed).split(np.asarray(tr)))
    oof = np.full(len(tr), np.nan)
    small, sizes = [], []
    for inner_tr, inner_te in splitter:
        rows_tr = np.asarray(tr)[inner_tr]
        score_inner, _b, _m = fit_theirs(fp, desc, y, rows_tr, seed)
        oof[inner_te] = score_inner(np.asarray(tr)[inner_te])
        small.append(auroc(y[te], score_inner(te)))
        sizes.append(len(inner_tr))
    row.update({"oof": auroc(y[tr], oof), "test_small": float(np.nanmean(small)),
                "inner_folds": k, "inner_groups": n_groups,
                "n_train_inner": int(np.mean(sizes)),
                "fit_seconds": round(time.perf_counter() - t0, 1)})
    print(f"  {split} seed {seed}: in_sample {row['in_sample']:.3f} oof {row['oof']:.3f} "
          f"test {row['test']:.3f} small {row['test_small']:.3f} ({row['fit_seconds']:.0f}s)",
          flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="folds per split, for a smoke run")
    a = ap.parse_args()
    RDLogger.DisableLog("rdApp.*")

    feats, jobs = {}, []
    for split in ("scaffold", "scaffold_pub", "paper_lopo"):
        folds = list(load_folds(split, None, str(SPLITS)))
        for fold in (folds[:a.limit] if a.limit else folds):
            key = tuple(fold["smiles"])
            if key not in feats:
                feats[key] = raw_features(fold["smiles"])
            jobs.append((fold, split, *feats[key]))
    print(f"{len(jobs)} folds, 6 fits each", flush=True)

    rows = pd.DataFrame(Parallel(n_jobs=WORKERS, backend="loky")(
        delayed(one_fold)(f, s, fp, d) for f, s, fp, d in jobs))
    rows["overfit_gap"] = rows.in_sample - rows.oof
    rows["shift_gap"] = rows.oof - rows.test_small
    rows["size_effect"] = rows.test - rows.test_small
    out = ROOT / "results" / "overfitting_wichka.csv"
    rows.to_csv(out, index=False)

    cols = ["in_sample", "oof", "test", "test_small", "overfit_gap", "shift_gap", "size_effect"]
    print()
    print(rows.groupby("split")[cols].mean().round(3).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
