"""How large must a difference be before we can order two models? Measured, per arm, per protocol.

`docs/determinism_2026-11-11.md` established that the random forest's leave-one-publication-out
mean moves 0.0744 when the training rows are reordered and 0.0970 when only the estimator's
`random_state` changes -- on identical data, labels and folds. Those numbers came from one model on
one protocol, and the temptation is to reuse 0.0744 as a significance threshold for everything. It
is not one. This runner measures the floor separately for each (model, protocol, perturbation), so
the right number is available where it is needed.

Two arms, deliberately kept apart:

  seed    the estimator's `random_state` varies; data, labels, folds and row order are fixed
  order   the training rows are permuted within each fold; the estimator's seed is fixed at 0

Logistic regression is the control in both: `fit_sklearn` constructs it without a `random_state`,
and lbfgs on a fixed design matrix does not see row order, so its spread should be 0.000 in each
arm. If it is not, the harness is measuring itself.

Every model scores the identical test molecules in each fold, so all downstream comparisons are
paired at the fold level -- see scripts/analyse_ranking_stability.py, which does the clustered
bootstrap over publications. This script only fits and records.

Runs on the CANONICAL split export, not the committed table-order one: on the table-order file the
`order` arm would be confounded with the file's own stored order, which is the artefact this whole
line of work corrects (docs/row_order_and_ranking_stability_2026-11-12.md).

Writes results/ranking_stability_{target}.csv (one row per arm/rep/model/protocol/fold) and
results/ranking_stability_preds_{target}.csv (one row per test prediction). Both are appended as
each (arm, rep, model, protocol) block finishes, and a re-run skips blocks already present, so an
interrupted sweep resumes instead of restarting.

Usage:
  python scripts/run_ranking_stability.py --reps 1 --splits scaffold      # smoke test
  python scripts/run_ranking_stability.py                                 # the recommended scope
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from scripts.run_sota import _fmt, expand, fit_sklearn, load_folds, sklearn_grids
from src.evaluation import metrics

SPLITS = "results/splits_{target}_canonical.csv"
OUT = "results/ranking_stability_{target}.csv"
PREDS = "results/ranking_stability_preds_{target}.csv"
FIXED = "results/ranking_stability_fixed_{target}.csv"
FIXED_PREDS = "results/ranking_stability_fixed_preds_{target}.csv"
MODELS = ("rf", "xgb", "logreg")
ARMS = ("seed", "order")
PROTOCOLS = ("scaffold", "paper_lopo")
KEYS = ["arm", "rep", "model", "split", "seed"]


def perturbed(fold, arm, rep):
    """(fold, estimator_seed) for one replicate of one arm.

    The `order` arm permutes the training index only. Validation and test order cannot matter:
    selection and scoring are over sets, and AUROC is invariant to the order of its inputs. Keeping
    them fixed means any movement in this arm is attributable to the training rows alone.
    """
    if arm == "seed":
        return fold, rep
    tr, va, te = fold["idx"]
    rng = np.random.default_rng(1000 + rep)
    return {**fold, "idx": (rng.permutation(tr), va, te)}, 0


def modal_params(model, protocol, path):
    """The configuration tuning chose most often for this (model, protocol), as a one-point grid.

    Matched back to the grid by `_fmt` rather than parsed out of the string, so the result is the
    exact dict that produced those fits -- no type guessing about `None` or `sqrt`.
    """
    d = pd.read_csv(path)
    d = d[(d.model == model) & (d.split == protocol)]
    if d.empty:
        raise SystemExit(f"no fits for {model}/{protocol} in {path}; run the tuned sweep first")
    want = d.config.value_counts().index[0]
    _, _, grid = sklearn_grids()[model]
    for cfg in expand(grid):
        if _fmt(cfg) == want:
            return {k: [v] for k, v in cfg.items()}, want, len(d[d.config == want]) / len(d)
    raise SystemExit(f"{want!r} is not in {model}'s current grid; the grid has changed since")


def done_blocks(path):
    """The (arm, rep, model, split) blocks already in the output, so a re-run resumes."""
    if not os.path.exists(path):
        return set()
    d = pd.read_csv(path)
    if d.empty:
        return set()
    return set(map(tuple, d[["arm", "rep", "model", "split"]].drop_duplicates().to_numpy()))


def append(path, frame):
    frame.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="tg2", choices=["tg2", "tg2v2"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--splits", default=",".join(PROTOCOLS),
                    help="comma-separated protocols, e.g. 'paper_lopo'")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", type=int, default=None,
                    help="for the seeded protocols, use fold ids < N; default all exported")
    ap.add_argument("--fixed", action="store_true",
                    help="pin each model to the configuration tuning chose most often in the tuned "
                         "sweep, so the arms measure the estimator alone. Writes its own files; "
                         "about a twelfth of the tuned cost.")
    args = ap.parse_args()

    splits_path = SPLITS.format(target=args.target)
    out_path, preds_path = OUT.format(target=args.target), PREDS.format(target=args.target)
    pinned = {}
    if args.fixed:
        tuned_path, out_path = out_path, FIXED.format(target=args.target)
        preds_path = FIXED_PREDS.format(target=args.target)
        for m in args.models.split(","):
            for p in args.splits.split(","):
                pinned[(m, p)] = modal_params(m, p, tuned_path)
                print(f"pinned {m}/{p} ({pinned[(m, p)][2]:.0%} of tuned fits): "
                      f"{pinned[(m, p)][1]}")
    if not os.path.exists(splits_path):
        raise SystemExit(f"{splits_path} not found; run scripts/export_splits.py first")
    arms = args.arms.split(",")
    protocols = args.splits.split(",")
    models = args.models.split(",")
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        raise SystemExit(f"this runner is for the CPU entrants {list(MODELS)}, not {unknown}; "
                         "the deep entrants cost about 4.1 hours per replicate (see "
                         "docs/row_order_and_ranking_stability_2026-11-12.md section 5)")

    skip = done_blocks(out_path)
    folds = {p: list(load_folds(p, args.seeds, splits_path)) for p in protocols}
    total = len(arms) * args.reps * len(models) * sum(len(v) for v in folds.values())
    print(f"{splits_path}: " + ", ".join(f"{p} {len(v)} folds" for p, v in folds.items()))
    print(f"{total} fits planned ({len(skip)} blocks already done and will be skipped)\n",
          flush=True)

    fits, t_start = 0, time.perf_counter()
    for arm in arms:
        for rep in range(args.reps):
            for model in models:
                for protocol in protocols:
                    if (arm, rep, model, protocol) in skip:
                        continue
                    rows, preds = [], []
                    for fold in folds[protocol]:
                        f, est_seed = perturbed(fold, arm, rep)
                        te = f["idx"][2]
                        y_te = f["y"][te]
                        t0 = time.perf_counter()
                        grid = pinned[(model, protocol)][0] if pinned else None
                        p, info = fit_sklearn(model, f, est_seed, grid)
                        secs = time.perf_counter() - t0
                        p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
                        rows.append({"arm": arm, "rep": rep, "model": model, "split": protocol,
                                     "seed": f["seed"], "est_seed": est_seed,
                                     **metrics.classification(y_te, p),
                                     "valid_auroc": info["valid_auroc"], "config": info["config"],
                                     "held_out_paper": f["paper"], "n_test": len(te),
                                     "n_train": len(f["idx"][0]), "seconds": round(secs, 2)})
                        preds.append(pd.DataFrame({
                            "arm": arm, "rep": rep, "model": model, "split": protocol,
                            "seed": f["seed"], "smiles": [f["smiles"][i] for i in te],
                            "y": y_te, "p": p}))
                        fits += 1
                    r = pd.DataFrame(rows)
                    append(out_path, r)
                    append(preds_path, pd.concat(preds, ignore_index=True))
                    el = time.perf_counter() - t_start
                    eta = (total - len(skip) * len(folds[protocol]) - fits) * el / max(fits, 1)
                    print(f"{arm:<6} rep {rep:>2} {model:<7} {protocol:<11} "
                          f"AUROC {r.auroc.mean():.3f} +- {r.auroc.std():.3f} over {len(r)} folds"
                          f"   [{el / 60:.0f} min elapsed, ~{eta / 60:.0f} min left]", flush=True)

    print(f"\n{fits} fits in {(time.perf_counter() - t_start) / 60:.1f} min")
    print(f"wrote {out_path} and {preds_path}")


if __name__ == "__main__":
    main()
