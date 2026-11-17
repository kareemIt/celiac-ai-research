"""Does publication-balanced weighting change what the cheap baselines learn? CPU, reads only.

Analyses scripts/run_weighted_baselines.py. Every endpoint the Qwen design prespecifies is computed
here first, on models that cost seconds, so the design is tested on cheap models before it is run on
an expensive one.

Two rules about uncertainty, both from docs/row_order_and_ranking_stability_2026-11-12.md section 8,
where pooling folds and bootstrapping over molecules manufactured four significant findings out of
six:

  * **Molecules are never resampled.** Every interval resamples whole publications. Molecules from
    one paper share a laboratory, a protocol and usually a scaffold series.
  * **Seeds are never treated as independent observations of a population.** They share molecules.
    They are used only for paired within-seed differences and for averaging inside a publication.

The primary analysis is therefore the publication-clustered paired difference; the per-seed Wilcoxon
is confirmatory, and is reported with its own direction count so a 6-4 split cannot read as a
result.

Usage: python scripts/analyse_weighted_baselines.py [--tuning shared] [--drop ""]
Outputs: results/pubbal_summary.csv, pubbal_paired.csv, pubbal_prior.csv, pubbal_within.csv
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

from power_publication_endpoint import publication_paired, within_publication_auroc  # noqa: E402

RESULTS = ROOT / "results"
ARMS = ("A_unweighted", "E_balanced", "F_permuted")
MIN_CLASS = 1           # prespecified in docs/proposal_publication_balance_2026-11-17.md section 4
THRESHOLD = 0.5


def load(tuning, drop):
    m = pd.read_csv(RESULTS / "pubbal_baselines.csv", keep_default_na=False)
    p = pd.read_csv(RESULTS / "pubbal_baselines_preds.csv", keep_default_na=False)
    for f in (m, p):
        f["drop"] = f["drop"].replace("", np.nan).fillna("")
    sel = lambda f: f[(f.tuning == tuning) & (f["drop"] == drop)]          # noqa: E731
    p = sel(p)
    p["paper"] = p.paper.replace("", np.nan)
    return sel(m), p


def within_per_seed(preds, min_class=MIN_CLASS):
    """Within-publication AUROC per (model, arm, seed). The primary endpoint of the Qwen design."""
    rows = []
    for (model, arm, seed), g in preds.groupby(["model", "arm", "seed"]):
        w, u, pubs, pairs, _ = within_publication_auroc(g.dropna(subset=["paper"]), min_class)
        rows.append({"model": model, "arm": arm, "seed": seed, "within_pub_auroc": w,
                     "within_pub_auroc_unweighted": u, "publications": pubs, "pairs": pairs})
    return pd.DataFrame(rows)


def class_rates(preds):
    """False-negative and false-positive rate at 0.5, per (model, arm, seed)."""
    rows = []
    for (model, arm, seed), g in preds.groupby(["model", "arm", "seed"]):
        pos, neg = g[g.y == 1], g[g.y == 0]
        rows.append({"model": model, "arm": arm, "seed": seed,
                     "fn_rate": (pos.p < THRESHOLD).mean() if len(pos) else np.nan,
                     "fp_rate": (neg.p >= THRESHOLD).mean() if len(neg) else np.nan,
                     "mean_p": g.p.mean()})
    return pd.DataFrame(rows)


def prior_dependence(preds, min_molecules=5, draws=5000):
    """The Phase 1 statistic, pooled over seeds within each publication, with a cluster bootstrap.

    Phase 1 reported one correlation per model with no uncertainty on it at all. Here each
    publication's error rates are averaged over the seeds in which its molecules were tested, and
    the interval resamples publications. The same resampled publication set is used for every arm
    inside one draw, so the arms' rho values stay paired and their difference gets an interval too.
    """
    out, byarm = [], {}
    for (model, arm), g in preds.groupby(["model", "arm"]):
        g = g.dropna(subset=["paper"]).assign(
            wrong=lambda f: (f.p >= THRESHOLD).astype(int) != f.y)
        per = []
        for paper, p in g.groupby("paper"):
            if p.smiles.nunique() < min_molecules:
                continue
            pos, neg = p[p.y == 1], p[p.y == 0]
            per.append({"paper": paper, "active_fraction": p.y.mean(),
                        "fn_rate": pos.wrong.mean() if len(pos) else np.nan,
                        "fp_rate": neg.wrong.mean() if len(neg) else np.nan,
                        "error_rate": p.wrong.mean(), "molecules": p.smiles.nunique()})
        byarm[(model, arm)] = pd.DataFrame(per).set_index("paper")
    for (model, arm), f in byarm.items():
        row = {"model": model, "arm": arm, "publications": len(f)}
        for kind in ("fn_rate", "fp_rate"):
            s = f.dropna(subset=[kind])
            r = stats.spearmanr(s.active_fraction, s[kind]) if len(s) >= 5 else None
            row[f"rho_{kind}"] = r.statistic if r else np.nan
            row[f"p_{kind}"] = r.pvalue if r else np.nan
            row[f"n_{kind}"] = len(s)
        # worst-fifth error share: how concentrated the errors are by publication
        e = f.sort_values("error_rate", ascending=False)
        k = max(1, len(e) // 5)
        row["worst_fifth_error_share"] = (e.error_rate.head(k) * e.molecules.head(k)).sum() / \
            (e.error_rate * e.molecules).sum() if (e.error_rate * e.molecules).sum() else np.nan
        out.append(row)
    summary = pd.DataFrame(out)

    # paired cluster bootstrap on the arm-to-arm rho difference, publications resampled together
    rng = np.random.default_rng(0)
    pairs = []
    for model in sorted({m for m, _ in byarm}):
        base = byarm[(model, "A_unweighted")]
        for arm in ARMS[1:]:
            f = byarm[(model, arm)]
            common = base.index.intersection(f.index)
            diffs = []
            for _ in range(draws):
                pick = rng.choice(common, size=len(common), replace=True)
                a, b = base.loc[pick].dropna(subset=["fn_rate"]), f.loc[pick].dropna(
                    subset=["fn_rate"])
                if len(a) < 5 or a.active_fraction.nunique() < 2 or a.fn_rate.nunique() < 2 \
                        or b.fn_rate.nunique() < 2:
                    continue
                diffs.append(stats.spearmanr(b.active_fraction, b.fn_rate).statistic
                             - stats.spearmanr(a.active_fraction, a.fn_rate).statistic)
            d = np.array(diffs)
            pairs.append({"model": model, "arm": arm, "draws_used": len(d),
                          "d_rho_fn": float(np.mean(d)) if len(d) else np.nan,
                          "lo": float(np.percentile(d, 2.5)) if len(d) else np.nan,
                          "hi": float(np.percentile(d, 97.5)) if len(d) else np.nan})
    return summary, pd.DataFrame(pairs)


def paired(metricframe, within, rates):
    """Paired per-seed differences against arm A, the confirmatory analysis."""
    f = (metricframe[["model", "arm", "seed", "auroc", "auprc", "mcc", "brier", "ece"]]
         .merge(within[["model", "arm", "seed", "within_pub_auroc"]], on=["model", "arm", "seed"])
         .merge(rates, on=["model", "arm", "seed"]))
    rows = []
    for model, g in f.groupby("model"):
        base = g[g.arm == "A_unweighted"].set_index("seed")
        for arm in ARMS[1:]:
            o = g[g.arm == arm].set_index("seed")
            for metric in ("auroc", "auprc", "within_pub_auroc", "brier", "ece", "fn_rate",
                           "fp_rate"):
                d = (o[metric] - base[metric]).dropna()
                rows.append({"model": model, "arm": arm, "metric": metric, "seeds": len(d),
                             "mean_delta": d.mean(), "sd": d.std(),
                             "better_seeds": int((d > 0).sum()),
                             "p_wilcoxon": stats.wilcoxon(d).pvalue
                             if len(d) >= 6 and d.abs().sum() > 0 else np.nan})
    return pd.DataFrame(rows)


def main(tuning, drop):
    met, preds = load(tuning, drop)
    if met.empty:
        raise SystemExit(f"no rows for tuning={tuning!r} drop={drop!r}")
    within = within_per_seed(preds)
    rates = class_rates(preds)
    tag = f"{tuning}" + (f"_no_{drop}" if drop else "")

    summary = (met.groupby(["model", "arm"])[["auroc", "auprc", "mcc", "brier", "ece", "ess",
                                              "ess_share", "no_paper_mass_share", "train_n"]]
               .mean()
               .join(within.groupby(["model", "arm"])[["within_pub_auroc", "publications",
                                                       "pairs"]].mean())
               .join(rates.groupby(["model", "arm"])[["fn_rate", "fp_rate", "mean_p"]].mean())
               .reset_index().assign(tuning=tuning, drop=drop))
    print(f"## arms, {tuning} tuning" + (f", training without {drop}" if drop else ""))
    print(summary[["model", "arm", "auroc", "auprc", "within_pub_auroc", "fn_rate", "fp_rate",
                   "brier", "ece", "ess_share", "no_paper_mass_share"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"), "\n")

    pair = paired(met, within, rates).assign(tuning=tuning, drop=drop)
    print("## paired per seed against arm A (confirmatory; seeds share molecules)")
    print(pair[pair.metric.isin(["auroc", "within_pub_auroc", "fn_rate", "fp_rate"])]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"), "\n")

    print("## PRIMARY: within-publication AUROC, paired by publication, clustered on publications")
    clustered = []
    for model in sorted(preds.model.unique()):
        p = preds[preds.model == model].rename(columns={"arm": "_arm"})
        p = p.assign(model=p._arm)                 # publication_paired keys on `model`
        for arm in ARMS[1:]:
            point, (lo, hi), d = publication_paired(p, "A_unweighted", arm, MIN_CLASS)
            clustered.append({"model": model, "arm": arm, "delta": point, "lo": lo, "hi": hi,
                              "publications": len(d), "tuning": tuning, "drop": drop})
            star = "" if (np.isnan(lo) or lo <= 0 <= hi) else "  <-- excludes 0"
            print(f"  {model:4s} {arm:12s} {point:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
                  f"({len(d)} publications){star}")

    prior, prior_pairs = prior_dependence(preds)
    prior, prior_pairs = (prior.assign(tuning=tuning, drop=drop),
                          prior_pairs.assign(tuning=tuning, drop=drop))
    print("\n## publication class-prior dependence (pooled over seeds, Phase 1 statistic)")
    print(prior[["model", "arm", "publications", "rho_fn_rate", "p_fn_rate", "rho_fp_rate",
                 "p_fp_rate", "worst_fifth_error_share"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n  arm-to-arm change in the FN-rate correlation, publications resampled in common:")
    print(prior_pairs.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    for frame, name in ((summary, "summary"), (pair, "paired"), (prior, "prior"),
                        (prior_pairs, "prior_delta"), (pd.DataFrame(clustered), "within")):
        path = RESULTS / f"pubbal_{name}.csv"
        if path.exists():
            old = pd.read_csv(path, keep_default_na=False)
            if {"tuning", "drop"} <= set(old.columns):
                old["drop"] = old["drop"].astype(str).replace("nan", "")
                old = old[~((old.tuning == tuning) & (old["drop"] == drop))]
                frame = pd.concat([old, frame], ignore_index=True)
            # an older file without the keys predates this variant's namespace; it is replaced
        frame.to_csv(path, index=False)
    print(f"\nwritten: results/pubbal_{{summary,paired,prior,within}}.csv  [{tag}]")
    return summary, pair, prior


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tuning", default="shared", choices=("shared", "per_arm"))
    ap.add_argument("--drop", default="", help="the publication excluded from training, if any")
    a = ap.parse_args()
    main(a.tuning, a.drop)
