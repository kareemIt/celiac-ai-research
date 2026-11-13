"""How much of the ranking instability is tuning, and how much is the fit itself?

Two sweeps over the SAME folds, the same ten estimator seeds and the same ten row permutations:

  tuned   each fold tunes over the model's full grid and carries the winner into the test score
  fixed   each model is pinned to the configuration tuning chose most often in the tuned sweep

Everything else is held: identical canonical splits, identical fold membership, identical
perturbations, identical metrics.

**What the comparison supports, and what it does not.** This is two conditions, not a decomposition.
`fixed` measures the variation of ONE configuration under the perturbations. `tuned` measures the
variation of a procedure that selects among twelve, and the configurations it selects differ from
fold to fold, so its spread mixes selection with whatever fitting variance those other
configurations have. The honest statement is therefore the difference between two procedures --
"retuning every fold adds this much spread" -- and NOT "tuning causes this fraction of the
variance". The pinned configuration is also chosen using the tuned sweep's own results, so it is the
modal winner rather than a neutral draw, which is a second reason not to read a causal share off
these numbers.

Clustering is preserved throughout: paired differences are resampled over whole publications for
`paper_lopo` and over whole scaffold seeds for `scaffold`, never over molecules.

Usage: python scripts/compare_tuning_variation.py [--reps 2000]
"""
import argparse
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from scripts.analyse_ranking_stability import (FIXED_IN, IN, REFERENCE, cluster_bootstrap,
                                               decompose, first_place, floors, pair_spread,
                                               per_rep_mean, rankings)

OUT = "results/tuning_variation_{target}.csv"
ARMS = ("seed", "order")


def aligned(tuned, fixed):
    """Keep only the (arm, rep, model, split, seed) cells present in both sweeps."""
    key = ["arm", "rep", "model", "split", "seed"]
    common = tuned[key].merge(fixed[key], on=key)
    return (tuned.merge(common, on=key), fixed.merge(common, on=key))


def side_by_side(t, f, fn, on, value):
    """Run the same summary function on both sweeps and join it for printing."""
    a, b = fn(t), fn(f)
    return a.merge(b, on=on, suffixes=("_tuned", "_fixed"))[on + [f"{value}_tuned",
                                                                  f"{value}_fixed"]]


def paired_both(t, f, boot, rng):
    """Clustered paired differences under the reference configuration, for both sweeps."""
    rows = []
    for label, d in (("tuned", t), ("fixed", f)):
        ref = d[(d.arm == REFERENCE[0]) & (d.rep == REFERENCE[1])]
        for split, g in ref.groupby("split"):
            wide = g.pivot_table(index="seed", columns="model", values="auroc")
            unit = g.drop_duplicates("seed").set_index("seed")
            cluster = (unit.held_out_paper if split == "paper_lopo" else unit.index.to_series())
            for a, b in itertools.combinations(sorted(wide.columns), 2):
                pair = wide[[a, b]].dropna()
                if pair.empty:
                    continue
                dif = (pair[a] - pair[b]).to_numpy()
                lo, hi = cluster_bootstrap(dif, cluster.loc[pair.index].to_numpy(), boot, rng)
                rows.append({"sweep": label, "split": split, "pair": f"{a} - {b}",
                             "folds": len(dif), "mean_diff": float(dif.mean()),
                             "ci_lo": lo, "ci_hi": hi, "crosses_zero": lo <= 0 <= hi})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="tg2", choices=["tg2", "tg2v2"])
    ap.add_argument("--reps", type=int, default=2000)
    args = ap.parse_args()
    paths = [p.format(target=args.target) for p in (IN, FIXED_IN)]
    for p in paths:
        if not os.path.exists(p):
            raise SystemExit(f"{p} not found")
    tuned, fixed = (pd.read_csv(p) for p in paths)
    tuned, fixed = aligned(tuned, fixed)
    rng = np.random.default_rng(0)
    rows = []
    print(f"tuned {len(tuned)} fits, fixed {len(fixed)} fits, on the same folds and perturbations")
    print(f"pinned configurations: "
          + "; ".join(f"{m}/{s}: {g.config.iloc[0]}"
                      for (s, m), g in fixed.groupby(["split", "model"])) + "\n")

    mt, mf = per_rep_mean(tuned), per_rep_mean(fixed)

    print("## 1. Resolution floors, retuned against pinned\n")
    print("   'range' is the worst case an unlucky pair of replicates would report.\n")
    ft, ff = floors(mt), floors(mf)
    j = ft.merge(ff, on=["split", "model", "arm"], suffixes=("_t", "_f"))
    print(f"   {'protocol':<12}{'model':<8}{'arm':<7}{'range tuned':>13}{'range fixed':>13}"
          f"{'change':>10}")
    for _, r in j.sort_values(["split", "model", "arm"]).iterrows():
        d = r.range_f - r.range_t
        print(f"   {r.split:<12}{r.model:<8}{r.arm:<7}{r.range_t:>13.4f}{r.range_f:>13.4f}"
              f"{d:>+10.4f}")
        rows.append({"section": "floor", "split": r.split, "model": r.model, "arm": r.arm,
                     "range_tuned": r.range_t, "range_fixed": r.range_f,
                     "sd_tuned": r.sd_t, "sd_fixed": r.sd_f})

    print("\n## 2. Ranking stability, retuned against pinned\n")
    rt, rf_ = rankings(mt), rankings(mf)
    j2 = rt.merge(rf_, on=["split", "arm"], suffixes=("_t", "_f"))
    print(f"   {'protocol':<12}{'arm':<7}{'orders t':>9}{'orders f':>9}{'modal t':>9}"
          f"{'modal f':>9}  top changes")
    for _, r in j2.iterrows():
        print(f"   {r.split:<12}{r.arm:<7}{int(r.distinct_orders_t):>9}"
              f"{int(r.distinct_orders_f):>9}{r.modal_share_t:>9.0%}{r.modal_share_f:>9.0%}"
              f"  tuned {'yes' if r.top_model_changes_t else 'no':<4} "
              f"fixed {'yes' if r.top_model_changes_f else 'no'}")
        rows.append({"section": "ranking", "split": r.split, "arm": r.arm,
                     "orders_tuned": r.distinct_orders_t, "orders_fixed": r.distinct_orders_f,
                     "modal_tuned": r.modal_share_t, "modal_fixed": r.modal_share_f,
                     "top_changes_tuned": r.top_model_changes_t,
                     "top_changes_fixed": r.top_model_changes_f,
                     "modal_order_tuned": r.modal_order_t, "modal_order_fixed": r.modal_order_f})
    for _, r in j2.iterrows():
        if r.modal_order_t != r.modal_order_f:
            print(f"   note: {r.split}/{r.arm} modal order differs -- "
                  f"tuned '{r.modal_order_t}', fixed '{r.modal_order_f}'")

    print("\n## 3. Sign reversals, retuned against pinned\n")
    st, sf = pair_spread(mt), pair_spread(mf)
    j3 = st.merge(sf, on=["split", "arm", "pair"], suffixes=("_t", "_f"))
    print(f"   {'protocol':<12}{'arm':<7}{'pair':<16}{'tuned':>18}{'fixed':>18}  reversal")
    for _, r in j3.iterrows():
        flag = ("both" if r.sign_flips_t and r.sign_flips_f else
                "tuned only" if r.sign_flips_t else "fixed only" if r.sign_flips_f else "neither")
        print(f"   {r.split:<12}{r.arm:<7}{r.pair:<16}"
              f"{f'[{r.lo_t:+.3f},{r.hi_t:+.3f}]':>18}{f'[{r.lo_f:+.3f},{r.hi_f:+.3f}]':>18}"
              f"  {flag}")
        rows.append({"section": "sign", "split": r.split, "arm": r.arm, "pair": r.pair,
                     "flips_tuned": r.sign_flips_t, "flips_fixed": r.sign_flips_f,
                     "spread_tuned": r.spread_t, "spread_fixed": r.spread_f})
    print(f"\n   reversals: tuned {int(j3.sign_flips_t.sum())} of {len(j3)} cells, "
          f"fixed {int(j3.sign_flips_f.sum())} of {len(j3)}")

    print("\n## 4. Variance, by protocol -- two conditions, not a causal decomposition\n")
    dt, df_ = decompose(tuned), decompose(fixed)
    j4 = dt.merge(df_, on=["split", "model", "arm"], suffixes=("_t", "_f"))
    print(f"   {'protocol':<12}{'model':<8}{'arm':<7}{'sd_within t':>13}{'sd_within f':>13}"
          f"{'retune adds':>13}")
    for _, r in j4.sort_values(["split", "model", "arm"]).iterrows():
        print(f"   {r.split:<12}{r.model:<8}{r.arm:<7}{r.sd_within_fold_t:>13.4f}"
              f"{r.sd_within_fold_f:>13.4f}{r.sd_within_fold_t - r.sd_within_fold_f:>+13.4f}")
        rows.append({"section": "variance", "split": r.split, "model": r.model, "arm": r.arm,
                     "sd_within_tuned": r.sd_within_fold_t, "sd_within_fixed": r.sd_within_fold_f,
                     "sd_between_tuned": r.sd_between_folds_t,
                     "sd_between_fixed": r.sd_between_folds_f,
                     "se_sampling_tuned": r.se_sampling_t, "se_sampling_fixed": r.se_sampling_f})
    print("\n   sd_between (the sampling term) is unchanged by pinning, as it must be -- it is a")
    print("   property of which publications exist, not of how the model was configured:")
    for split, g in j4.groupby("split"):
        print(f"      {split:<12}tuned {g.sd_between_folds_t.mean():.4f}   "
              f"fixed {g.sd_between_folds_f.mean():.4f}")

    print("\n## 5. Paired differences with publication-clustered intervals, both sweeps\n")
    pb = paired_both(tuned, fixed, args.reps, rng)
    print(f"   {'sweep':<7}{'protocol':<12}{'pair':<16}{'folds':>6}{'mean':>9}{'95% CI':>20}")
    for _, r in pb.sort_values(["split", "pair", "sweep"]).iterrows():
        print(f"   {r.sweep:<7}{r.split:<12}{r.pair:<16}{int(r.folds):>6}{r.mean_diff:>+9.3f}"
              f"{f'[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]':>20}")
        rows.append({"section": "paired", **r.to_dict()})
    sig = pb[~pb.crosses_zero]
    print(f"\n   intervals excluding zero: {len(sig)} of {len(pb)}"
          + (f" ({', '.join(sig.sweep + '/' + sig.split + '/' + sig.pair)})" if len(sig) else ""))

    print("\n## 6. First place, retuned against pinned\n")
    pt, pf = first_place(mt), first_place(mf)
    j6 = pt.merge(pf, on=["split", "arm", "model"], suffixes=("_t", "_f"))
    print(f"   {'protocol':<12}{'arm':<7}{'model':<8}{'first tuned':>13}{'first fixed':>13}")
    for _, r in j6.sort_values(["split", "arm", "model"]).iterrows():
        print(f"   {r.split:<12}{r.arm:<7}{r.model:<8}{r.first_share_t:>13.0%}"
              f"{r.first_share_f:>13.0%}")
        rows.append({"section": "first_place", "split": r.split, "arm": r.arm, "model": r.model,
                     "first_tuned": r.first_share_t, "first_fixed": r.first_share_f})

    out = OUT.format(target=args.target)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
