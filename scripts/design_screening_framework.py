"""Stage D3 workstream F: a screening design whose applicability domain is measured, not assumed.

Stage D2 section 4 found that "inside the applicability domain" is a property of the *descriptor*:
92 of 319 new structures sit outside a 0.4 nearest-neighbour Tanimoto cut under Morgan r2, 7 under
atom pair and 1 under MACCS, whose median neighbour is at 0.917. It also found something sharper --
outside the Morgan r2 gate the model's *error rate* was **lower** (0.087 against 0.222) while its
AUROC collapsed from 0.84 to 0.29. A gate justified by accuracy therefore passes exactly the
molecules the model cannot rank, which is the opposite of what a screening gate is for.

So this script does not test a 0.4 threshold. For each descriptor it measures, over
publication-held-out folds, how **ranking** performance varies with each held-out molecule's
similarity to its own training fold, and reports the curve with sample sizes and
publication-clustered intervals at every bin. A threshold is proposed only where that curve
supports one, and is always stated as descriptor-plus-threshold.

It then defines the candidate ranking itself. The ranking is deliberately not a single score: each
axis is kept as its own column with its own provenance, because the one thing a candidate table
must never do is let a predicted number be read as a measured one. `evidence` is one of
`measured`, `predicted` or `unknown` for every value, and `unknown` is never silently filled.

Writes results/discovery_d3_domain_curve.csv, results/discovery_d3_domain_thresholds.csv,
results/discovery_d3_uncertainty.csv and results/discovery_d3_ranking_spec.csv.

Usage: python scripts/design_screening_framework.py [--bins 5]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rdkit import DataStructs  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

from src.data import chem, protocols  # noqa: E402
from src.evaluation import metrics  # noqa: E402
from scripts.run_discovery_models import load  # noqa: E402

TOP_FRAC = 0.2  # "top-ranked" within a similarity stratum, for the precision curve


def nn_similarity(train_smiles, test_smiles, descriptor):
    """Each test molecule's highest Tanimoto to the training set, under one descriptor."""
    tr = [b for b in chem.bitvects(train_smiles, descriptor) if b is not None]
    out = []
    for b in chem.bitvects(test_smiles, descriptor):
        if b is None or not tr:
            out.append(np.nan)
        else:
            out.append(max(DataStructs.BulkTanimotoSimilarity(b, tr)))
    return np.asarray(out, dtype=float)


def domain_curve(d, descriptor, seed, bins):
    """Per fold and per similarity stratum: does the model still *rank*?

    The stratum metric is AUROC within the stratum plus precision among its top `TOP_FRAC`. Both
    are ranking measures. Accuracy and error rate are recorded alongside precisely so the report
    can show them disagreeing, which is the Stage D2 finding this curve is built to carry forward.
    """
    X, y = chem.features(d.smiles.tolist(), descriptor), d.y.to_numpy().astype(int)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for fold, tr, te in protocols.folds(d, "pub_fold"):
        if len(te) < 10 or len(tr) < 20 or len(np.unique(y[tr])) < 2:
            continue
        m = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        sim = nn_similarity(d.loc[tr, "smiles"].tolist(), d.loc[te, "smiles"].tolist(), descriptor)
        yt = y[te]
        for i in range(bins):
            lo, hi = edges[i], edges[i + 1]
            sel = (sim >= lo) & (sim < hi if i < bins - 1 else sim <= hi)
            n = int(sel.sum())
            if n == 0:
                continue
            ys, ps = yt[sel], p[sel]
            k = max(1, int(np.floor(n * TOP_FRAC)))
            order = np.argsort(-ps, kind="stable")
            rows.append({
                "descriptor": descriptor, "fold": fold, "bin_lo": lo, "bin_hi": hi, "n": n,
                "auroc": (metrics.classification(ys, ps)["auroc"]
                          if len(np.unique(ys)) == 2 else np.nan),
                "precision_top20pct": float(ys[order][:k].mean()),
                "base_rate": float(ys.mean()),
                "error_rate": float(np.mean((ps >= 0.5) != ys)),
            })
    return pd.DataFrame(rows)


def threshold_proposal(curve, descriptor):
    """Where, if anywhere, does the curve justify a cut for this descriptor?

    Four verdicts, not two, because the binary version was wrong in a way that mattered. A cut with
    nothing below it admits every molecule, and the first version of this rule called that
    "supported" -- atom_pair at 0.2 and MACCS at 0.4 both passed while excluding 0 of 688
    molecules. A gate that excludes nothing is not a gate, so it is now `vacuous`.

      vacuous       nothing falls below the cut, so it gates nothing
      supported     above the cut the model ranks (lower bound > 0.5) and below it does not
                    (upper bound <= 0.5): the cut separates ranking from non-ranking
      above-only    above the cut the model ranks, but the below-cut interval still straddles 0.5,
                    so the cut is useful without being clean
      unsupported   above the cut the model does not demonstrably rank at all
    """
    sub = curve[curve.descriptor == descriptor]
    rows = []
    for t in sorted(sub.bin_lo.unique()):
        above = sub[sub.bin_lo >= t]
        below = sub[sub.bin_lo < t]
        a = metrics.cluster_ci(above.auroc.to_numpy(), above.fold.to_numpy())
        b = (metrics.cluster_ci(below.auroc.to_numpy(), below.fold.to_numpy())
             if len(below) else (np.nan,) * 5)
        n_below = int(below.n.sum())
        ranks_above = bool(not np.isnan(a[1]) and a[1] > 0.5)
        if n_below == 0:
            verdict = "vacuous"
        elif not ranks_above:
            verdict = "unsupported"
        elif not np.isnan(b[2]) and b[2] <= 0.5:
            verdict = "supported"
        else:
            verdict = "above-only"
        rows.append({"descriptor": descriptor, "threshold": t,
                     "n_above": int(above.n.sum()), "n_below": n_below,
                     "auroc_above": a[0], "above_lo": a[1], "above_hi": a[2],
                     "auroc_below": b[0], "below_lo": b[1], "below_hi": b[2],
                     "verdict": verdict, "supported": verdict == "supported"})
    return pd.DataFrame(rows)


def uncertainty_check(d, descriptor, seed):
    """Does a random forest's own disagreement predict its error on held-out publications?

    The estimate is the spread of per-tree votes. It is only useful if it correlates with the error
    actually made, so that is measured rather than assumed, and the correlation is reported with a
    publication-clustered interval. An uncertainty that does not track error must not be used to
    rank candidates, however conventional it is.
    """
    X, y = chem.features(d.smiles.tolist(), descriptor), d.y.to_numpy().astype(int)
    rows = []
    for fold, tr, te in protocols.folds(d, "pub_fold"):
        if len(te) < 10 or len(tr) < 20 or len(np.unique(y[tr])) < 2:
            continue
        m = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed).fit(X[tr], y[tr])
        votes = np.stack([t.predict_proba(X[te])[:, 1] for t in m.estimators_])
        spread = votes.std(axis=0)
        p = m.predict_proba(X[te])[:, 1]
        err = np.abs(p - y[te])
        from scipy.stats import spearmanr
        rho = spearmanr(spread, err)[0] if np.ptp(spread) > 0 and np.ptp(err) > 0 else np.nan
        rows.append({"descriptor": descriptor, "fold": fold, "n": len(te),
                     "spearman_spread_vs_error": rho,
                     "mean_spread": float(spread.mean()), "mean_abs_error": float(err.mean())})
    return pd.DataFrame(rows)


RANKING_SPEC = [
    ("predicted_tg2_potent_prob", "predicted", "classifier probability of IC50 < 1 uM",
     "higher is better; meaningless outside the descriptor's measured domain"),
    ("predicted_log10_ic50_nM", "predicted", "regression estimate of potency",
     "use for ordering only if the regression cleared its prespecified Spearman gate"),
    ("predicted_selectivity_log_ratio", "predicted", "log10(off-target IC50 / TG2 IC50)",
     "only for pairings that cleared the assay-matched pair gate; otherwise 'unknown'"),
    ("prediction_uncertainty", "predicted", "random-forest vote spread",
     "usable as a rank axis only if it tracked error on held-out publications"),
    ("domain_flag", "predicted", "inside/outside, per descriptor and measured threshold",
     "always written as descriptor+threshold, never as a bare number"),
    ("scaffold_cluster", "measured", "Murcko scaffold group of the candidate",
     "the diversity axis: cap candidates per cluster rather than ranking by similarity"),
    ("measured_tg2_potency", "measured", "an experimental value, with its assay family",
     "never imputed; absent means 'unknown', not 'inactive'"),
    ("measured_off_target_potency", "measured", "experimental off-target value, same assay family",
     "a cross-assay ratio is not a selectivity ratio"),
    ("pharmacological_evidence", "measured", "cellular or in vivo evidence from the literature",
     "cited per compound; absence is 'unknown'"),
    ("intestinal_exposure", "unknown", "gut-restricted exposure",
     "37 molecules across 9 papers (docs/adme_analysis.md): not modellable, carried as 'unknown'"),
    ("chemical_feasibility", "unknown", "synthesis or commercial availability",
     "needs a catalogue lookup not performed in this stage"),
]


def main(bins, seed, descriptors, reuse=False):
    os.makedirs("results", exist_ok=True)
    CURVE, UNC = "results/discovery_d3_domain_curve.csv", "results/discovery_d3_uncertainty.csv"
    if reuse and os.path.exists(CURVE) and os.path.exists(UNC):
        # The per-fold curve is the expensive part and is already on disk; only the threshold rule
        # is being recomputed. Refitting to change a reporting rule reproduces the same numbers.
        print(f"## reusing {CURVE} and {UNC} (no refitting)")
        curve, u = pd.read_csv(CURVE), pd.read_csv(UNC)
        prop = pd.concat([threshold_proposal(curve, d_) for d_ in curve.descriptor.unique()],
                         ignore_index=True)
        return _report(curve, prop, u, pd.DataFrame(
            RANKING_SPEC, columns=["axis", "evidence", "definition", "caveat"]))

    d = load("IC50", "classification")
    print(f"## applicability domain, measured on ranking: {len(d)} IC50 structures, "
          f"{d.pub_fold.nunique()} publication folds")

    curves, props, unc = [], [], []
    for desc in descriptors:
        c = domain_curve(d, desc, seed, bins)
        curves.append(c)
        props.append(threshold_proposal(c, desc))
        unc.append(uncertainty_check(d, desc, seed))
        print(f"\n### {desc}")
        if not len(c):
            print("  no fold produced a usable stratum")
            continue
        agg = []
        for (lo, hi), g in c.groupby(["bin_lo", "bin_hi"]):
            a = metrics.cluster_ci(g.auroc.to_numpy(), g.fold.to_numpy())
            pr = metrics.cluster_ci(g.precision_top20pct.to_numpy(), g.fold.to_numpy())
            er = metrics.cluster_ci(g.error_rate.to_numpy(), g.fold.to_numpy())
            br = metrics.cluster_ci(g.base_rate.to_numpy(), g.fold.to_numpy())
            agg.append({"similarity": f"{lo:.1f}-{hi:.1f}", "molecules": int(g.n.sum()),
                        "folds": len(g), "auroc": a[0], "auroc_lo": a[1], "auroc_hi": a[2],
                        "prec_top20": pr[0], "base_rate": br[0], "error_rate": er[0]})
        print(pd.DataFrame(agg).round(3).to_string(index=False))

    curve = pd.concat(curves, ignore_index=True)
    curve.to_csv(CURVE, index=False)
    prop = pd.concat(props, ignore_index=True)
    u = pd.concat(unc, ignore_index=True)
    u.to_csv(UNC, index=False)
    spec = pd.DataFrame(RANKING_SPEC, columns=["axis", "evidence", "definition", "caveat"])
    return _report(curve, prop, u, spec)


def _report(curve, prop, u, spec):
    prop.to_csv("results/discovery_d3_domain_thresholds.csv", index=False)
    print("\n## threshold proposals (supported = ranks above the cut, does not rank below it)")
    print(prop.round(3).to_string(index=False))
    print("\n  verdicts:", dict(prop.verdict.value_counts()))
    for label, note in (("supported", "cleanly separates ranking from non-ranking"),
                        ("above-only", "useful but not clean: below the cut the interval "
                                       "still straddles 0.5")):
        got = prop[prop.verdict == label]
        if not len(got):
            continue
        print(f"\n  {label} gates -- {note}:")
        for _, r in got.iterrows():
            print(f"    {r.descriptor} at {r.threshold:.1f}: "
                  f"above {r.auroc_above:.3f} [{r.above_lo:.3f}, {r.above_hi:.3f}] "
                  f"on {int(r.n_above)} molecules; "
                  f"below {r.auroc_below:.3f} [{r.below_lo:.3f}, {r.below_hi:.3f}] "
                  f"on {int(r.n_below)}")
    if not (prop.verdict.isin(["supported", "above-only"])).any():
        print("\n  NO descriptor+threshold gate is supported by the measured ranking curve.")
        print("  A screen must therefore state its domain some other way, or not claim one.")
    m04 = prop[(prop.descriptor == "morgan_r2_2048") & (prop.threshold == 0.4)]
    if len(m04):
        r = m04.iloc[0]
        print(f"\n  the project's own gate, Morgan r2 at 0.4: {r.verdict.upper()} "
              f"(above {r.auroc_above:.3f} [{r.above_lo:.3f}, {r.above_hi:.3f}], "
              f"below {r.auroc_below:.3f} [{r.below_lo:.3f}, {r.below_hi:.3f}])")

    print("\n## does forest disagreement predict error? (publication-clustered)")
    for desc, g in u.groupby("descriptor"):
        r = metrics.cluster_ci(g.spearman_spread_vs_error.to_numpy(), g.fold.to_numpy())
        verdict = "usable as a rank axis" if r[1] > 0 else "NOT usable: does not track error"
        print(f"  {desc:16s} rho {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}] over {r[3]} folds"
              f"  -> {verdict}")

    spec.to_csv("results/discovery_d3_ranking_spec.csv", index=False)
    print(f"\n## candidate ranking specification: {len(spec)} axes, "
          f"{dict(spec.evidence.value_counts())}")
    print("   measured, predicted and unknown are separate columns and are never merged into one")
    print("   score; 'unknown' is never filled in with a default.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--descriptors", nargs="*", default=list(chem.DESCRIPTORS))
    ap.add_argument("--reuse", action="store_true",
                    help="recompute the threshold verdicts from the saved curve, without refitting")
    a = ap.parse_args()
    sys.exit(main(a.bins, a.seed, a.descriptors, a.reuse))
