"""Can the proposed primary endpoint be measured at all, and what can it resolve? CPU, no training.

The publication-balance experiment needs an endpoint that goes down when the model leans on a source
paper's class prior and goes down when the model simply gets worse -- not one a degenerate model can
win. The candidate is **within-publication AUROC**: rank molecules only against other molecules from
the same publication, then pool. Between-publication prior cannot contribute to it by construction,
because every comparison holds the publication fixed.

This script establishes four things from predictions that already exist, before any GPU time:

  1. **The endpoint is not gameable.** Two reference predictors are scored beside the real models: a
     constant predictor (no skill, no prior use) and a *prior oracle* that predicts each molecule's
     own publication's active fraction (maximal prior use, zero molecule-level skill). If the
     endpoint is sound, the prior oracle scores ~0.5 within publications while scoring well above
     chance globally. That contrast is the whole argument for the endpoint, and it is checked rather
     than asserted.
  2. **It is measurable on these folds.** Test folds hold ~64 molecules across ~8 publications, so
     the binding question is how many publications clear a minimum of actives and inactives.
  3. **Its resolution.** Paired per-seed sd gives the minimum detectable effect at n = 10 and n = 20
     under the project's usual formula, so the next experiment's power is stated before it is run.
  4. **Publication-aware uncertainty.** A cluster bootstrap resampling whole publications, beside
     the seed-level one, because molecules within a publication are not independent.

Reference baselines (random forest, XGBoost) are scored throughout, as reference and not as the
research focus.

Usage: python scripts/power_publication_endpoint.py [--min-class 3] [--power 0.8]
Outputs: results/pub_endpoint_feasibility.csv   per (model, seed)
         results/pub_endpoint_power.csv         per model: mean, sd, MDE, bootstrap intervals
         results/pub_endpoint_coverage.csv      per (seed, publication) what qualified and why
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse_qwen_errors import load_predictions  # noqa: E402
from export_splits import dataset  # noqa: E402
from src.evaluation import epoch_rule  # noqa: E402

RESULTS = ROOT / "results"
REFERENCE = ("rf", "xgb")
QWEN = "qwen_qlora"


def within_publication_auroc(g, min_class):
    """Pairs-weighted mean AUROC inside publications. nan when no publication qualifies.

    Pairs-weighted, not publication-weighted: a publication contributing 3x4 = 12 comparable pairs
    should not count as much as one contributing 200. The unweighted mean is reported beside it so
    the choice is visible rather than buried.
    """
    num, den, per = 0.0, 0, []
    for paper, p in g.groupby("paper"):
        pos, neg = int(p.y.sum()), int((p.y == 0).sum())
        if pos < min_class or neg < min_class:
            continue
        a = epoch_rule.score(p.y.to_numpy(), p.p.to_numpy())
        per.append({"paper": paper, "auroc": a, "pairs": pos * neg, "n": len(p)})
        num, den = num + a * pos * neg, den + pos * neg
    if not per:
        return np.nan, np.nan, 0, 0, []
    frame = pd.DataFrame(per)
    return num / den, frame.auroc.mean(), len(frame), den, per


def prior_oracle(preds, prior):
    """A predictor that uses only the publication's class prior, and nothing about the molecule.

    The prior is taken from the whole attributable set rather than per fold: this is deliberately the
    strongest version of the mechanism, so if the endpoint resists even this it resists the real
    thing. It is a diagnostic predictor, never a baseline anyone would deploy.
    """
    base = preds[preds.model == QWEN].copy()
    base["model"] = "prior_oracle"
    base["p"] = base.paper.map(prior)
    const = base.copy()
    const["model"], const["p"] = "constant", 0.5
    return pd.concat([base.dropna(subset=["p"]), const], ignore_index=True)


def mde(sd, n, power, alpha=0.05):
    """The project's usual minimum detectable effect for a paired n-seed comparison."""
    return sd / np.sqrt(n) * (stats.t.ppf(1 - alpha / 2, n - 1) + stats.t.ppf(power, n - 1))


def cluster_bootstrap(rows, rng, draws=2000):
    """95% interval for the pairs-weighted endpoint, resampling whole publications with replacement.

    Molecules from one paper share a laboratory, a protocol and usually a scaffold series, so a
    molecule-level bootstrap would understate the uncertainty. Publications are the cluster.
    """
    if not rows:
        return np.nan, np.nan
    f = pd.DataFrame(rows)
    idx = rng.integers(0, len(f), size=(draws, len(f)))
    a, w = f.auroc.to_numpy(), f.pairs.to_numpy()
    boot = (a[idx] * w[idx]).sum(1) / w[idx].sum(1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def paired_resolution(per_seed, power):
    """Item 7: paired per-seed resolution, which is what the comparison actually runs on.

    No arm of the proposed experiment exists yet, so the paired sd is estimated from the pairs that
    do: Qwen against each reference baseline on identical folds. Two arms of the same model will be
    more correlated than two different models, so these are an upper bound on the paired sd and
    therefore a conservative MDE -- except that the ordinal pilot's own A-vs-B paired sd for global
    AUROC (0.070) was no smaller than Qwen-vs-RF (0.046), so "conservative" is not guaranteed.
    """
    rows = []
    for col in ("within_pub_auroc", "global_auroc"):
        w = per_seed.pivot(index="seed", columns="model", values=col)
        for other in REFERENCE + ("logreg",):
            if other not in w:
                continue
            d = (w[QWEN] - w[other]).dropna()
            rows.append({"endpoint": col, "against": other, "seeds": len(d), "mean": d.mean(),
                         "paired_sd": d.std(), "mde_n10": mde(d.std(), 10, power),
                         "mde_n20": mde(d.std(), 20, power)})
    return pd.DataFrame(rows)


def publication_paired(preds, baseline, arm, min_class):
    """The prespecified PRIMARY analysis, rehearsed on an existing model pair.

    Per (seed, publication) within-publication AUROC for both arms, averaged over seeds within each
    publication, then the paired difference per publication and a bootstrap over publications. The
    pairing is tight: both arms score exactly the same molecules in the same folds, so the
    fold-composition variance that dominates the per-seed analysis cancels. That is why this, and
    not the per-seed test, is the primary -- the per-seed Wilcoxon stays as the confirmatory check.

    Twelve publications is a small number of clusters and a percentile bootstrap over twelve is
    optimistic about its own coverage. The interval below should be read as indicative, which is
    precisely why the design also requires directional agreement across seeds.
    """
    per = []
    for (model, seed), g in preds.groupby(["model", "seed"]):
        if model not in (baseline, arm):
            continue
        for paper, p in g.dropna(subset=["paper"]).groupby("paper"):
            pos, neg = int(p.y.sum()), int((p.y == 0).sum())
            if pos < min_class or neg < min_class:
                continue
            per.append({"model": model, "seed": seed, "paper": paper, "pairs": pos * neg,
                        "auroc": epoch_rule.score(p.y.to_numpy(), p.p.to_numpy())})
    f = pd.DataFrame(per)
    if f.empty:
        return np.nan, (np.nan, np.nan), pd.DataFrame()
    byp = (f.groupby(["model", "paper"])
           .apply(lambda g: pd.Series({"auroc": (g.auroc * g.pairs).sum() / g.pairs.sum(),
                                       "pairs": g.pairs.sum(), "seeds": g.seed.nunique()}),
                  include_groups=False)
           .reset_index().pivot(index="paper", columns="model", values=["auroc", "pairs"]))
    d = (byp[("auroc", arm)] - byp[("auroc", baseline)]).dropna()
    w = byp[("pairs", arm)].reindex(d.index).to_numpy(dtype=float)
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(d), size=(5000, len(d)))
    dv = d.to_numpy()
    boot = (dv[idx] * w[idx]).sum(1) / w[idx].sum(1)
    point = float((dv * w).sum() / w.sum())
    return point, (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))), d


def prior_endpoint(preds, min_molecules=3):
    """The secondary endpoint: per seed, Spearman of a publication's active fraction against the
    model's false-negative rate on it. This is the Phase 1 statistic, made per-seed so the two arms
    can be compared pairwise with an uncertainty rather than as two single correlations.

    It is secondary and not primary for one reason: a model that predicts 0.5 everywhere has a
    false-negative rate of 1.0 in every publication, hence rho = 0 and a perfect score on this
    endpoint with no skill at all. It must therefore be read beside the primary, never instead of it.
    """
    rows = []
    for (model, seed), g in preds.groupby(["model", "seed"]):
        g = g.dropna(subset=["paper"])
        g = g.assign(wrong=((g.p >= 0.5).astype(int) != g.y))
        tab = pd.DataFrame({"active_fraction": g.groupby("paper").y.mean(),
                            "molecules": g.groupby("paper").size(),
                            "fn_rate": g[g.y == 1].groupby("paper").wrong.mean()})
        tab = tab[tab.molecules >= min_molecules].dropna(subset=["fn_rate"])
        ok = len(tab) >= 5 and tab.active_fraction.nunique() > 1 and tab.fn_rate.nunique() > 1
        rows.append({"model": model, "seed": seed, "publications": len(tab),
                     "rho_fn": stats.spearmanr(tab.active_fraction, tab.fn_rate).statistic
                     if ok else np.nan})
    return pd.DataFrame(rows)


def main(min_class, power):
    preds = load_predictions()
    paper_of = dataset("exact").set_index("smiles").paper.dropna()
    preds = preds.assign(paper=preds.smiles.map(paper_of))
    att = dataset("exact").dropna(subset=["paper"])
    preds = pd.concat([preds, prior_oracle(preds, att.groupby("paper").y.mean())],
                      ignore_index=True)

    rng = np.random.default_rng(0)
    rows, coverage, clusters = [], [], {}
    for (model, seed), g in preds.groupby(["model", "seed"]):
        g = g.dropna(subset=["paper"])
        wmean, umean, pubs, pairs, per = within_publication_auroc(g, min_class)
        rows.append({"model": model, "seed": seed, "n": len(g),
                     "global_auroc": epoch_rule.score(g.y.to_numpy(), g.p.to_numpy()),
                     "within_pub_auroc": wmean, "within_pub_auroc_unweighted": umean,
                     "qualifying_publications": pubs, "comparable_pairs": pairs})
        clusters.setdefault(model, []).extend(per)
        if model == QWEN:                       # fold composition does not depend on the model
            for paper, p in g.groupby("paper"):
                pos, neg = int(p.y.sum()), int((p.y == 0).sum())
                coverage.append({"seed": seed, "paper": paper, "molecules": len(p),
                                 "actives": pos, "inactives": neg,
                                 "qualifies": pos >= min_class and neg >= min_class})
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(RESULTS / "pub_endpoint_feasibility.csv", index=False)
    pd.DataFrame(coverage).to_csv(RESULTS / "pub_endpoint_coverage.csv", index=False)

    print(f"## 1. is the endpoint gameable? (min {min_class} actives and {min_class} inactives "
          f"per publication)")
    show = per_seed[per_seed.model.isin(["constant", "prior_oracle", QWEN, *REFERENCE])]
    print(show.groupby("model")[["global_auroc", "within_pub_auroc", "qualifying_publications",
                                 "comparable_pairs"]].mean()
          .to_string(float_format=lambda v: f"{v:.3f}"), "\n")
    po = per_seed[per_seed.model == "prior_oracle"]
    print(f"  prior oracle: global AUROC {po.global_auroc.mean():.3f}, "
          f"within-publication {po.within_pub_auroc.mean():.3f} "
          f"(chance is 0.500 -- the endpoint is blind to the mechanism it must not reward)")

    cov = pd.DataFrame(coverage)
    print("\n## 2. measurability on the ten committed scaffold test folds")
    q = cov.groupby("seed").qualifies.sum()
    print(f"  qualifying publications per seed: {q.min()}-{q.max()}, mean {q.mean():.1f} "
          f"of {cov.groupby('seed').size().mean():.1f} present")
    print(f"  seeds with fewer than 2 qualifying publications: {(q < 2).sum()} of {len(q)}")
    print(f"  comparable pairs per seed (Qwen): "
          f"{per_seed[per_seed.model == QWEN].comparable_pairs.min()}-"
          f"{per_seed[per_seed.model == QWEN].comparable_pairs.max()}")

    print("\n## 3-4. resolution, and publication-clustered uncertainty")
    out = []
    for model, g in per_seed.groupby("model"):
        v = g.within_pub_auroc.dropna()
        lo, hi = cluster_bootstrap(clusters.get(model, []), rng)
        out.append({"model": model, "seeds": len(v), "mean": v.mean(), "sd": v.std(),
                    "mde_n10": mde(v.std(), 10, power), "mde_n20": mde(v.std(), 20, power),
                    "cluster_lo": lo, "cluster_hi": hi,
                    "global_auroc": g.global_auroc.mean()})
    power_tab = pd.DataFrame(out).sort_values("mean", ascending=False)
    power_tab.to_csv(RESULTS / "pub_endpoint_power.csv", index=False)
    print(power_tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    qw = per_seed[per_seed.model == QWEN].within_pub_auroc
    print(f"\n  Qwen within-publication AUROC {qw.mean():.3f} +- {qw.std():.3f} over "
          f"{qw.notna().sum()} seeds")
    print(f"  single-arm MDE at n=10: {mde(qw.std(), 10, power):.3f}; "
          f"at n=20: {mde(qw.std(), 20, power):.3f}")

    pr = paired_resolution(per_seed, power)
    pr.to_csv(RESULTS / "pub_endpoint_paired.csv", index=False)
    print("\n## 3b. paired resolution (what the two-arm comparison will actually run on)")
    print(pr.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n## 3c. the prespecified primary analysis, rehearsed on existing model pairs")
    for other in REFERENCE:
        point, (lo, hi), d = publication_paired(preds, other, QWEN, min_class)
        print(f"  qwen - {other}: {point:+.3f}, publication-clustered 95% CI "
              f"[{lo:+.3f}, {hi:+.3f}] (width {hi - lo:.3f}) over {len(d)} publications")
    print("  the CI width is the resolution the real comparison should expect, and it is the "
          "reason the design does not rely on the per-seed test alone.")

    sec = prior_endpoint(preds)
    sec.to_csv(RESULTS / "pub_endpoint_secondary.csv", index=False)
    s = sec[sec.model == QWEN]
    print("\n## secondary endpoint: per-seed class-prior correlation")
    print(f"  measurable on {s.rho_fn.notna().sum()} of {len(s)} seeds "
          f"({s.publications.min()}-{s.publications.max()} publications per seed)")
    print(f"  Qwen rho {s.rho_fn.mean():.3f} +- {s.rho_fn.std():.3f}, "
          f"MDE n=10 {mde(s.rho_fn.std(), 10, power):.3f}, n=20 {mde(s.rho_fn.std(), 20, power):.3f}")
    print("  reminder: a model predicting 0.5 everywhere scores rho = 0 here with zero skill, "
          "which is why this endpoint is secondary and gated on the primary.")
    return per_seed, power_tab


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-class", type=int, default=1,
                    help="minimum actives AND inactives for a publication to contribute. 1 is the "
                         "prespecified value and the only workable one: at 2 the endpoint is "
                         "unmeasurable on 6 of 10 seeds and at 3 on 8 of 10, because a scaffold "
                         "test fold holds ~64 molecules spread over ~9 publications")
    ap.add_argument("--power", type=float, default=0.8)
    a = ap.parse_args()
    main(a.min_class, a.power)
