"""Can we order these models at all? Resolution floors, rank stability, and what n=11 folds buys.

Reads what scripts/run_ranking_stability.py fitted and answers four questions, in order:

  1. the resolution floor, per (model, protocol, arm) -- NOT one global tolerance
  2. how often the ranking of the three models changes under a perturbation of no interest
  3. paired model-vs-model differences with a bootstrap that resamples PUBLICATIONS, not molecules
  4. which differences clear both the floor and the interval, and which are simply unresolvable

On (3): a paper_lopo fold is one publication -- one congeneric series, one laboratory, one assay --
so molecules inside a fold are strongly dependent and a molecule-level bootstrap understates the
interval (docs/paper.md section 1034; docs/second_target.md measured pooled folds narrowing
intervals by 15-18%). The cluster unit is therefore the fold: the publication for paper_lopo, and
the scaffold-split seed for scaffold, which is the unit the protocol actually replicates over.

Writes results/ranking_stability_summary_{target}.csv.
Usage: python scripts/analyse_ranking_stability.py [--reps 2000]
"""
import argparse
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

IN = "results/ranking_stability_{target}.csv"
OUT = "results/ranking_stability_summary_{target}.csv"
REFERENCE = ("seed", 0)        # estimator seed 0, rows unpermuted: the configuration everything
                               # else in the project was fitted under


def per_rep_mean(d):
    """Mean AUROC over folds, per (arm, rep, model, protocol). Single-class folds give no AUROC and
    are dropped by mean(); `folds` records how many actually contributed."""
    return d.groupby(["arm", "rep", "model", "split"]).agg(
        auroc=("auroc", "mean"), folds=("auroc", "count")).reset_index()


def floors(m):
    """Spread of the protocol mean across replicates of one arm: the floor for that cell."""
    g = m.groupby(["split", "model", "arm"]).auroc
    out = pd.DataFrame({"mean": g.mean(), "sd": g.std(ddof=1), "lo": g.min(), "hi": g.max(),
                        "reps": g.size()}).reset_index()
    out["range"] = out.hi - out.lo
    return out


def rankings(m):
    """The rank vector of the models in each replicate, and how often it is not the modal one."""
    rows = []
    for (split, arm), g in m.groupby(["split", "arm"]):
        orders = (g.sort_values("auroc", ascending=False).groupby("rep").model
                  .apply(lambda s: " > ".join(s)))
        counts = orders.value_counts()
        tops = orders.str.split(" > ").str[0].value_counts()
        rows.append({"split": split, "arm": arm, "reps": len(orders),
                     "distinct_orders": len(counts), "modal_order": counts.index[0],
                     "modal_share": counts.iloc[0] / len(orders),
                     "top_model_changes": len(tops) > 1,
                     "orders": "; ".join(f"{k} x{v}" for k, v in counts.items())})
    return pd.DataFrame(rows)


def cluster_bootstrap(diff, cluster, reps, rng):
    """95% CI for a mean paired difference, resampling whole clusters with replacement."""
    units = np.asarray(sorted(set(cluster)))
    by = {u: diff[cluster == u] for u in units}
    draws = np.empty(reps)
    for i in range(reps):
        pick = rng.choice(units, size=len(units), replace=True)
        draws[i] = np.concatenate([by[u] for u in pick]).mean()
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def paired(d, boot, rng):
    """Paired per-fold differences between every model pair, under the reference configuration."""
    arm, rep = REFERENCE
    ref = d[(d.arm == arm) & (d.rep == rep)]
    rows = []
    for split, g in ref.groupby("split"):
        wide = g.pivot_table(index="seed", columns="model", values="auroc")
        unit = g.drop_duplicates("seed").set_index("seed")
        cluster = (unit.held_out_paper if split == "paper_lopo" else unit.index.to_series())
        for a, b in itertools.combinations(sorted(wide.columns), 2):
            pair = wide[[a, b]].dropna()
            if pair.empty:
                continue
            dif = (pair[a] - pair[b]).to_numpy()
            cl = cluster.loc[pair.index].to_numpy()
            lo, hi = cluster_bootstrap(dif, cl, boot, rng)
            rows.append({"split": split, "pair": f"{a} - {b}", "folds": len(dif),
                         "mean_diff": float(dif.mean()), "ci_lo": lo, "ci_hi": hi,
                         "wins": int((dif > 0).sum()),
                         "ci_width": hi - lo, "crosses_zero": lo <= 0 <= hi})
    return pd.DataFrame(rows)


def main(boot):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="tg2", choices=["tg2", "tg2v2"])
    ap.add_argument("--reps", type=int, default=boot)
    args = ap.parse_args()
    path = IN.format(target=args.target)
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found; run scripts/run_ranking_stability.py first")
    d = pd.read_csv(path)
    rng = np.random.default_rng(0)
    m = per_rep_mean(d)
    rows = []

    print("## 1. Resolution floors: one per model, protocol and arm\n")
    print("   'range' is the worst case an unlucky pair of replicates would report.\n")
    f = floors(m)
    print(f"   {'protocol':<12}{'model':<8}{'arm':<7}{'mean':>8}{'sd':>8}{'range':>8}{'reps':>6}")
    for _, r in f.sort_values(["split", "model", "arm"]).iterrows():
        print(f"   {r.split:<12}{r.model:<8}{r.arm:<7}{r['mean']:>8.3f}{r.sd:>8.4f}"
              f"{r['range']:>8.4f}{int(r.reps):>6}")
        rows.append({"section": "floor", **r.to_dict()})
    ctrl = f[(f.model == "logreg") & (f.sd > 1e-9)]
    print(f"\n   control: logistic regression sees neither arm, and its spread is "
          f"{'NOT 0 -- the harness is measuring itself' if len(ctrl) else '0.0000 in every cell'}")

    print("\n## 2. Does the ranking survive a perturbation of no interest?\n")
    rk = rankings(m)
    for _, r in rk.iterrows():
        print(f"   {r.split:<12}{r.arm:<7}{int(r.reps)} reps, {int(r.distinct_orders)} distinct "
              f"orderings, modal {r.modal_share:.0%}"
              f"{'   TOP MODEL CHANGES' if r.top_model_changes else ''}")
        print(f"      {r.orders}")
        rows.append({"section": "ranking", **r.to_dict()})

    print(f"\n## 3. Paired differences under the reference configuration "
          f"(arm {REFERENCE[0]}, rep {REFERENCE[1]})\n")
    print(f"   CI from {args.reps} bootstrap draws over whole clusters "
          "(publications for paper_lopo, seeds for scaffold).\n")
    p = paired(d, args.reps, rng)
    print(f"   {'protocol':<12}{'pair':<18}{'folds':>6}{'mean':>9}{'95% CI':>20}{'wins':>7}")
    for _, r in p.iterrows():
        print(f"   {r.split:<12}{r.pair:<18}{int(r.folds):>6}{r.mean_diff:>+9.3f}"
              f"{f'[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]':>20}{f'{int(r.wins)}/{int(r.folds)}':>7}")
        rows.append({"section": "paired", **r.to_dict()})

    print("\n## 4. What is resolvable\n")
    print("   A difference is resolvable only if it clears BOTH the clustered interval AND the")
    print("   larger of the two perturbation floors for the models involved.\n")
    for _, r in p.iterrows():
        a, b = r.pair.split(" - ")
        fl = f[(f.split == r.split) & (f.model.isin([a, b]))]["range"].max()
        verdict = ("resolvable" if not r.crosses_zero and abs(r.mean_diff) > fl
                   else "NOT resolvable")
        why = []
        if r.crosses_zero:
            why.append("interval crosses zero")
        if abs(r.mean_diff) <= fl:
            why.append(f"below the {fl:.3f} perturbation floor")
        print(f"   {r.split:<12}{r.pair:<18}{r.mean_diff:>+7.3f}   {verdict}"
              f"{'  (' + ', '.join(why) + ')' if why else ''}")
        rows.append({"section": "resolvable", "split": r.split, "pair": r.pair,
                     "mean_diff": r.mean_diff, "floor": float(fl), "resolvable": not why})

    out = OUT.format(target=args.target)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(2000)
