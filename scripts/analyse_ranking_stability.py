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
PREDS = "results/ranking_stability_preds_{target}.csv"
OUT = "results/ranking_stability_summary_{target}.csv"
FIXED_IN = "results/ranking_stability_fixed_{target}.csv"
FIXED_PREDS = "results/ranking_stability_fixed_preds_{target}.csv"
FIXED_OUT = "results/ranking_stability_summary_fixed_{target}.csv"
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


def first_place(m):
    """How often each model is the best one, per protocol and arm."""
    rows = []
    for (split, arm), g in m.groupby(["split", "arm"]):
        top = g.loc[g.groupby("rep").auroc.idxmax()].model.value_counts()
        n = g.rep.nunique()
        for model in sorted(m.model.unique()):
            rows.append({"split": split, "arm": arm, "model": model,
                         "first_share": top.get(model, 0) / n, "firsts": int(top.get(model, 0)),
                         "reps": n})
    return pd.DataFrame(rows)


def pair_spread(m):
    """The per-replicate mean difference for each pair: its spread, and whether its SIGN flips.

    A sign flip is the strongest statement available here -- it means the two models swap places
    between two runs that differ only in something of no scientific interest.
    """
    rows = []
    for (split, arm), g in m.groupby(["split", "arm"]):
        wide = g.pivot_table(index="rep", columns="model", values="auroc")
        for a, b in itertools.combinations(sorted(wide.columns), 2):
            dif = (wide[a] - wide[b]).dropna().to_numpy()
            rows.append({"split": split, "arm": arm, "pair": f"{a} - {b}", "reps": len(dif),
                         "mean_diff": dif.mean(), "sd": dif.std(ddof=1),
                         "lo": dif.min(), "hi": dif.max(), "spread": np.ptp(dif),
                         "share_positive": (dif > 0).mean(),
                         "sign_flips": 0 < (dif > 0).mean() < 1})
    return pd.DataFrame(rows)


def decompose(d):
    """Split the variance of a per-fold AUROC into the two sources that must not be conflated.

    between-fold   how much the folds disagree with each other. This is SAMPLING error: which
                   publications happen to be in the dataset. More replicates do not reduce it;
                   only more publications would.
    within-fold    how much one fold's own score moves when only the perturbation changes. This is
                   ALGORITHMIC instability, and it is the thing replication can average down.

    The mean over replicates therefore has two error bars, and only one of them shrinks.
    """
    rows = []
    for (split, model, arm), g in d.groupby(["split", "model", "arm"]):
        w = g.pivot_table(index="seed", columns="rep", values="auroc")
        within = w.var(axis=1, ddof=1).mean()            # mean over folds of the across-rep variance
        between = w.mean(axis=1).var(ddof=1)             # variance of the fold means
        n_folds, n_reps = w.shape
        rows.append({"split": split, "model": model, "arm": arm, "folds": n_folds, "reps": n_reps,
                     "sd_between_folds": np.sqrt(between), "sd_within_fold": np.sqrt(within),
                     "se_sampling": np.sqrt(between / n_folds),
                     "se_algorithmic": np.sqrt(within / n_folds / n_reps),
                     "share_algorithmic": within / (within + between)})
    return pd.DataFrame(rows)


def unit_comparison(d, p, boot, rng):
    """The same difference, with the bootstrap unit changed. Only the cluster unit is defensible.

    Resampling molecules treats every prediction as its own evidence, which a congeneric series
    from one laboratory is not. This reports both so the understatement is a measured quantity
    rather than an assertion.
    """
    arm, rep = REFERENCE
    ref = d[(d.arm == arm) & (d.rep == rep)]
    pref = p[(p.arm == arm) & (p.rep == rep)]
    rows = []
    for split, g in ref.groupby("split"):
        wide = g.pivot_table(index="seed", columns="model", values="auroc")
        unit = g.drop_duplicates("seed").set_index("seed")
        cluster = (unit.held_out_paper if split == "paper_lopo" else unit.index.to_series())
        ps = pref[pref.split == split]
        for a, b in itertools.combinations(sorted(wide.columns), 2):
            pair = wide[[a, b]].dropna()
            dif = (pair[a] - pair[b]).to_numpy()
            lo_c, hi_c = cluster_bootstrap(dif, cluster.loc[pair.index].to_numpy(), boot, rng)
            lo_m, hi_m = molecule_bootstrap(ps, a, b, pair.index, boot, rng)
            lo_p, hi_p = pooled_bootstrap(ps, a, b, boot, rng)
            rows.append({"split": split, "pair": f"{a} - {b}", "mean_diff": float(dif.mean()),
                         "cluster_lo": lo_c, "cluster_hi": hi_c, "cluster_width": hi_c - lo_c,
                         "molecule_lo": lo_m, "molecule_hi": hi_m, "molecule_width": hi_m - lo_m,
                         "pooled_lo": lo_p, "pooled_hi": hi_p, "pooled_width": hi_p - lo_p,
                         "understatement": (hi_c - lo_c) / (hi_p - lo_p)})
    return pd.DataFrame(rows)


def pooled_bootstrap(preds, a, b, reps, rng):
    """The fully naive interval: pool every fold's test molecules into one AUROC and resample
    molecules, ignoring which publication each came from.

    This is a different estimand from the mean of per-fold AUROCs -- pooling lets easy
    between-series contrasts back in -- but it is the analysis a reader would most plausibly run,
    so its width is the one worth comparing against.
    """
    from sklearn.metrics import roc_auc_score
    pa = preds[preds.model == a].set_index(["seed", "smiles"])
    pb = preds[preds.model == b].set_index(["seed", "smiles"])
    common = pa.index.intersection(pb.index)
    y = pa.loc[common].y.to_numpy()
    qa, qb = pa.loc[common].p.to_numpy(), pb.loc[common].p.to_numpy()
    draws = np.empty(reps)
    for i in range(reps):
        pick = rng.integers(0, len(y), len(y))
        ys = y[pick]
        draws[i] = (roc_auc_score(ys, qa[pick]) - roc_auc_score(ys, qb[pick])
                    if len(set(ys)) > 1 else np.nan)
    return float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))


def molecule_bootstrap(preds, a, b, folds, reps, rng):
    """Resample MOLECULES within each fold, keeping the fold structure of the average."""
    from sklearn.metrics import roc_auc_score
    cells = {}
    for seed in folds:
        g = preds[preds.seed == seed]
        pa = g[g.model == a].set_index("smiles")
        pb = g[g.model == b].set_index("smiles")
        common = pa.index.intersection(pb.index)
        cells[seed] = (pa.loc[common].y.to_numpy(), pa.loc[common].p.to_numpy(),
                       pb.loc[common].p.to_numpy())
    draws = np.empty(reps)
    for i in range(reps):
        per_fold = []
        for y, qa, qb in cells.values():
            pick = rng.integers(0, len(y), len(y))
            ys = y[pick]
            if len(set(ys)) < 2:
                continue
            per_fold.append(roc_auc_score(ys, qa[pick]) - roc_auc_score(ys, qb[pick]))
        draws[i] = np.mean(per_fold) if per_fold else np.nan
    return float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))


def other_metrics(d):
    """Is the unresolvability an artefact of AUROC? Re-rank on every metric the sweep recorded."""
    rows = []
    for metric in ("auroc", "auprc", "mcc", "brier"):
        m = d.groupby(["arm", "rep", "model", "split"]).agg(auroc=(metric, "mean")).reset_index()
        if metric == "brier":                      # lower is better: flip so "first" means best
            m["auroc"] = -m["auroc"]
        rk = rankings(m)
        for _, r in rk.iterrows():
            rows.append({"metric": metric, "split": r.split, "arm": r.arm,
                         "modal_order": r.modal_order, "modal_share": r.modal_share,
                         "top_model_changes": r.top_model_changes})
    return pd.DataFrame(rows)


def replicate_average(p, d):
    """Average each molecule's predicted probability over the 10 replicates, then re-score.

    This is the free version of "just run it more times": it removes the algorithmic instability
    without buying a single extra publication, so whatever gap remains is the design's.
    """
    from sklearn.metrics import roc_auc_score
    rows = []
    for (split, arm, model), g in p.groupby(["split", "arm", "model"]):
        mean_p = g.groupby(["seed", "smiles"]).agg(p=("p", "mean"), y=("y", "first")).reset_index()
        per_fold = [roc_auc_score(f.y, f.p) for _, f in mean_p.groupby("seed") if f.y.nunique() > 1]
        single = d[(d.split == split) & (d.arm == arm) & (d.model == model)]
        rows.append({"split": split, "arm": arm, "model": model,
                     "averaged": float(np.mean(per_fold)),
                     "single_mean": float(single.groupby("rep").auroc.mean().mean()),
                     "single_spread": float(np.ptp(single.groupby("rep").auroc.mean()))})
    return pd.DataFrame(rows)


def publications_needed(d, target=0.05):
    """How many publication folds would a difference of `target` need, at the measured spread?

    n = (1.96 * sd_between / target)^2, the textbook sample size for a paired mean. It assumes the
    per-fold differences stay as variable as they are now, which is the only thing the data can
    say -- it is a scale, not a promise.
    """
    rows = []
    ref = d[(d.arm == REFERENCE[0]) & (d.rep == REFERENCE[1]) & (d.split == "paper_lopo")]
    wide = ref.pivot_table(index="seed", columns="model", values="auroc")
    for a, b in itertools.combinations(sorted(wide.columns), 2):
        dif = (wide[a] - wide[b]).dropna()
        sd = dif.std(ddof=1)
        rows.append({"pair": f"{a} - {b}", "sd_of_paired_diff": sd, "folds_now": len(dif),
                     "folds_needed": int(np.ceil((1.96 * sd / target) ** 2))})
    return pd.DataFrame(rows)


def main(boot):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="tg2", choices=["tg2", "tg2v2"])
    ap.add_argument("--reps", type=int, default=boot)
    ap.add_argument("--fixed", action="store_true",
                    help="analyse the fixed-configuration sweep instead of the tuned one")
    args = ap.parse_args()
    src, preds_src, dst = ((FIXED_IN, FIXED_PREDS, FIXED_OUT) if args.fixed
                           else (IN, PREDS, OUT))
    path = src.format(target=args.target)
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

    print("\n## 5. How often is each model the best one?\n")
    fp = first_place(m)
    print(f"   {'protocol':<12}{'arm':<7}" + "".join(f"{x:>12}" for x in sorted(m.model.unique())))
    for (split, arm), g in fp.groupby(["split", "arm"]):
        s = g.set_index("model").first_share
        print(f"   {split:<12}{arm:<7}" + "".join(f"{s[x]:>11.0%} " for x in sorted(s.index)))
    rows += [{"section": "first_place", **r.to_dict()} for _, r in fp.iterrows()]

    print("\n## 6. The distribution of each pairwise difference across replicates\n")
    print("   Each row is 10 per-replicate mean differences. A sign flip means the two models")
    print("   swap places between runs that differ only in the perturbation.\n")
    ps = pair_spread(m)
    print(f"   {'protocol':<12}{'arm':<7}{'pair':<18}{'mean':>8}{'sd':>8}"
          f"{'range':>19}{'>0':>6}  sign")
    for _, r in ps.iterrows():
        print(f"   {r.split:<12}{r.arm:<7}{r.pair:<18}{r.mean_diff:>+8.3f}{r.sd:>8.4f}"
              f"{f'[{r.lo:+.3f}, {r.hi:+.3f}]':>19}{r.share_positive:>6.0%}"
              f"  {'FLIPS' if r.sign_flips else 'stable'}")
        rows.append({"section": "pair_spread", **r.to_dict()})
    flips = ps[ps.sign_flips]
    print(f"\n   {len(flips)} of {len(ps)} (protocol, arm, pair) cells change sign across "
          f"replicates: {', '.join(sorted(set(flips.split + '/' + flips.pair))) or 'none'}")

    print("\n## 7. Algorithmic instability is not statistical uncertainty\n")
    print("   sd_within   one fold re-scored under the perturbation  -- algorithmic, averages down")
    print("   sd_between  how much the folds disagree with each other -- sampling, does NOT\n")
    dc = decompose(d)
    print(f"   {'protocol':<12}{'model':<8}{'arm':<7}{'sd_within':>11}{'sd_between':>12}"
          f"{'se_algo':>10}{'se_sampling':>13}")
    for _, r in dc.sort_values(["split", "model", "arm"]).iterrows():
        print(f"   {r.split:<12}{r.model:<8}{r.arm:<7}{r.sd_within_fold:>11.4f}"
              f"{r.sd_between_folds:>12.4f}{r.se_algorithmic:>10.4f}{r.se_sampling:>13.4f}")
        rows.append({"section": "variance", **r.to_dict()})
    worst = dc.loc[dc.se_sampling.idxmax()]
    print(f"\n   The sampling term is the binding one: largest se_sampling is "
          f"{worst.se_sampling:.4f} ({worst.split}/{worst.model}), and no number of replicates")
    print("   reduces it. Only more publications would.")

    print("\n## 8. The bootstrap unit changes the answer\n")
    print("   Three resampling units for the same comparison:\n")
    print("   publication  whole folds, the defensible unit -- a fold IS one congeneric series")
    print("   molecule     molecules within each fold, fold structure kept in the average")
    print("   pooled       every molecule independent, folds ignored: the naive analysis\n")
    uc = unit_comparison(d, pd.read_csv(preds_src.format(target=args.target)), args.reps, rng)
    print(f"   {'protocol':<12}{'pair':<16}{'publication':>18}{'molecule':>18}{'pooled':>18}"
          f"{'ratio':>8}")
    for _, r in uc.iterrows():
        print(f"   {r.split:<12}{r.pair:<16}"
              f"{f'[{r.cluster_lo:+.3f},{r.cluster_hi:+.3f}]':>18}"
              f"{f'[{r.molecule_lo:+.3f},{r.molecule_hi:+.3f}]':>18}"
              f"{f'[{r.pooled_lo:+.3f},{r.pooled_hi:+.3f}]':>18}{r.understatement:>7.1f}x")
        rows.append({"section": "unit", **r.to_dict()})
    print(f"\n   Resampling molecules WITHIN folds barely moves the interval "
          f"({uc.cluster_width.div(uc.molecule_width).mean():.2f}x the clustered width): the")
    print("   between-publication term dominates, so what the average is taken over matters more")
    print("   than what the resampling unit is inside a fold.")
    print(f"   Pooling the folds is the mistake that costs something -- it narrows the interval by "
          f"{uc.understatement.mean():.1f}x,")
    print("   and it also changes the estimand, letting easy between-series contrasts back in.")

    print("\n## 9. What the saved fits can still settle, with no new compute\n")
    print("   9a. Is this an AUROC artefact? Re-ranking on every metric the sweep recorded:\n")
    om = other_metrics(d)
    print(f"   {'metric':<8}{'protocol':<12}{'arm':<7}{'modal order':<26}{'modal':>7}  top")
    for _, r in om.iterrows():
        print(f"   {r.metric:<8}{r.split:<12}{r.arm:<7}{r.modal_order:<26}{r.modal_share:>7.0%}"
              f"  {'CHANGES' if r.top_model_changes else 'stable'}")
        rows.append({"section": "metric", **r.to_dict()})

    print("\n   9b. Averaging each molecule's prediction over the 10 replicates -- the free")
    print("       version of 'run it more times' -- and re-scoring:\n")
    ra = replicate_average(pd.read_csv(preds_src.format(target=args.target)), d)
    print(f"   {'protocol':<12}{'arm':<7}{'model':<8}{'single':>9}{'averaged':>10}{'gain':>9}")
    for _, r in ra.sort_values(["split", "arm", "model"]).iterrows():
        print(f"   {r.split:<12}{r.arm:<7}{r.model:<8}{r.single_mean:>9.4f}{r.averaged:>10.4f}"
              f"{r.averaged - r.single_mean:>+9.4f}")
        rows.append({"section": "averaged", **r.to_dict()})

    print("\n   9c. Publications a 0.05 paired difference would need, at the measured spread:\n")
    pn = publications_needed(d)
    print(f"   {'pair':<18}{'sd of paired diff':>20}{'folds now':>11}{'folds needed':>14}")
    for _, r in pn.iterrows():
        print(f"   {r.pair:<18}{r.sd_of_paired_diff:>20.4f}{int(r.folds_now):>11}"
              f"{int(r.folds_needed):>14}")
        rows.append({"section": "power", **r.to_dict()})

    out = dst.format(target=args.target)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(2000)
