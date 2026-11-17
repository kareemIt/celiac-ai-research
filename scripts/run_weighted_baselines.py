"""Publication-balanced sample weighting on the cheap baselines. CPU only, no GPU, no LLM.

The question this answers before any GPU time is requested: does publication-balanced weighting
change what a model learns at all, on models whose publication class-prior dependence is *stronger*
than Qwen's (Spearman rho = -0.959 for XGBoost, -0.916 for the random forest, against Qwen's
-0.876; docs/qwen_diagnostic_2026-11-16.md)? Random forest and XGBoost take a `sample_weight` and
cost seconds, so the same intervention and the same controls can be run here for free.

Arms, differing ONLY in the per-example weight vector passed to `fit`:

  A_unweighted   the ordinary fit; sample_weight=None
  E_balanced     src.training.pub_weights.weights -- equal class mass inside every publication
  F_permuted     arm E's exact weight multiset, reassigned at random (the negative control)

Hyperparameters are held identical across the matched arms by construction: under the default
`--tuning shared` the configuration is selected once per (model, seed) on arm A's validation AUROC
and then reused unchanged by every arm. That removes tuning as a difference between arms, which is
what makes the comparison matched -- at the cost of giving arm A its own best configuration and
handing the others a borrowed one. `--tuning per_arm` reruns the selection inside each arm so that
handicap can be measured instead of assumed; both are reported.

Selection uses validation AUROC, the rule frozen in src/evaluation/epoch_rule.py, rather than the
(AUROC, Brier) pair the committed sweep used. Weights are applied to the training fit only: the
validation fold is scored unweighted, because selection should be judged on the distribution the
test fold is actually drawn from.

`--drop-paper` removes a publication's molecules from the TRAINING fold only. Valid and test folds
are untouched, so the sensitivity analysis is scored on exactly the same molecules as the primary.

Splits are read from the frozen results/splits_tg2v2.csv -- the corrected 720-molecule set's
committed scaffold folds, the same folds every Qwen run was scored on.

Usage: python scripts/run_weighted_baselines.py [--models rf,xgb] [--seeds 10]
                                                [--tuning shared|per_arm] [--drop-paper CHEMBL...]
Outputs: results/pubbal_baselines.csv, results/pubbal_baselines_preds.csv (both merged, never
         replaced, keyed by arm/model/seed/tuning/drop)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from run_sota import expand, load_folds, morgan, sklearn_grids  # noqa: E402
from src.evaluation import epoch_rule, metrics  # noqa: E402
from src.training import pub_weights  # noqa: E402

RESULTS = ROOT / "results"
SPLITS = RESULTS / "splits_tg2v2.csv"
ARMS = ("A_unweighted", "E_balanced", "F_permuted")
KEYS = ["arm", "model", "seed", "tuning", "drop"]


def arm_weights(arm, paper, y, seed):
    """The only thing that differs between arms."""
    if arm == "A_unweighted":
        return None
    if arm == "E_balanced":
        return pub_weights.weights(paper, y)
    if arm == "F_permuted":
        return pub_weights.permuted_weights(paper, y, seed)
    raise ValueError(arm)


def fit_one(model, X, y, tr, va, te, w, cfg, seed):
    """One fit at one configuration. Returns validation AUROC and test probabilities."""
    cls, _, _ = sklearn_grids()[model]
    m = cls(random_state=seed, **cfg)
    m.fit(X[tr], y[tr], sample_weight=None if w is None else w)
    return (epoch_rule.score(y[va], m.predict_proba(X[va])[:, 1]),
            m.predict_proba(X[te])[:, 1])


def run_arm(model, fold, arm, tuning, drop, pinned):
    """One (arm, model, seed) cell. `pinned` is the shared configuration, or None to select here."""
    X = morgan(fold["smiles"])
    y = fold["y"]
    tr, va, te = fold["idx"]
    paper = np.array(fold["papers"], dtype=object)

    if drop:
        tr = tr[paper[tr] != drop]      # training rows only; valid and test stay as they are
    w = arm_weights(arm, paper[tr], y[tr], fold["seed"])

    t0 = time.perf_counter()
    grid = [pinned] if pinned is not None else expand(sklearn_grids()[model][2])
    best = None
    for cfg in grid:
        score, p_te = fit_one(model, X, y, tr, va, te, w, cfg, fold["seed"])
        if best is None or score > best[0]:
            best = (score, cfg, p_te)
    valid_auroc, cfg, p_te = best

    ess = len(tr) if w is None else pub_weights.kish(w)
    nopaper = pd.isna(paper[tr])
    row = {"arm": arm, "model": model, "seed": fold["seed"], "tuning": tuning,
           "drop": drop or "", "train_n": len(tr), "test_n": len(te),
           "valid_auroc": valid_auroc, "config": str(cfg), "configs_tried": len(grid),
           "ess": ess, "ess_share": ess / len(tr), "fit_s": round(time.perf_counter() - t0, 2),
           "no_paper_train_share": float(nopaper.mean()),
           # how much of the training mass the unattributable third carries, before and after
           "no_paper_mass_share": float(nopaper.mean() if w is None
                                        else w[nopaper].sum() / w.sum()),
           "weight_max": np.nan if w is None else float(w.max()),
           **metrics.classification(y[te], p_te)}
    preds = pd.DataFrame({"arm": arm, "model": model, "seed": fold["seed"], "tuning": tuning,
                          "drop": drop or "", "smiles": [fold["smiles"][i] for i in te],
                          "paper": paper[te], "y": y[te], "p": p_te})
    return row, preds, cfg


def write_csv(frame, stem, keys=KEYS):
    """Merge into any existing file rather than replacing it -- the ordinal runner needed exactly
    this after a near-miss that would have deleted earlier seeds."""
    path = RESULTS / f"{stem}.csv"
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False)
        fresh = set(map(tuple, frame[keys].astype(str).drop_duplicates().to_numpy()))
        old = old[[tuple(r) not in fresh for r in old[keys].astype(str).to_numpy()]]
        frame = pd.concat([old, frame], ignore_index=True)
    frame.sort_values(keys, kind="stable").to_csv(path, index=False)


def main(models, seeds, tuning, drop):
    rows, preds = [], []
    for model in models:
        for fold in load_folds("scaffold", seeds, path=str(SPLITS)):
            shared = None
            for arm in ARMS:
                pinned = shared if (tuning == "shared" and arm != "A_unweighted") else None
                row, p, cfg = run_arm(model, fold, arm, tuning, drop, pinned)
                if arm == "A_unweighted":
                    shared = cfg          # every later arm reuses arm A's selected configuration
                rows.append(row)
                preds.append(p)
            print(f"  {model} seed {fold['seed']}: " + ", ".join(
                f"{r['arm'].split('_')[0]} {r['auroc']:.3f}" for r in rows[-len(ARMS):]),
                flush=True)
    out = pd.DataFrame(rows)
    write_csv(out, "pubbal_baselines")
    write_csv(pd.concat(preds, ignore_index=True), "pubbal_baselines_preds",
              KEYS + ["smiles"])

    print(f"\n## {tuning} tuning" + (f", training without {drop}" if drop else "") + "\n")
    print(out.groupby(["model", "arm"])[["auroc", "auprc", "mcc", "brier", "ece", "ess_share",
                                         "no_paper_mass_share", "fit_s"]].mean()
          .to_string(float_format=lambda v: f"{v:.3f}"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="rf,xgb")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--tuning", default="shared", choices=("shared", "per_arm"))
    ap.add_argument("--drop-paper", default="",
                    help="exclude this publication from TRAINING folds only (sensitivity analysis)")
    a = ap.parse_args()
    main(a.models.split(","), a.seeds, a.tuning, a.drop_paper)
