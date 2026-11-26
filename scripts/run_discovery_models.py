"""Stage D3 workstream B: CPU models on the master IC50 set, under the prespecified protocols.

Everything here is fixed by `docs/discovery_d3_prespec_2026-11-25.md`; this script is that document
executed. CPU only, fixed hyperparameters, nothing tuned on a test fold.

Two questions, kept apart because they have different answers:

**1. Does expanding the dataset help?** (`--experiment expansion`) The arms differ *only* in the
training pool. The evaluation molecules are chosen first and are the same molecules in both arms:
for each fold, the held-out set E is that fold's test structures restricted to those present in the
committed labelled set, so E exists in both universes. Then

    original arm  trains on committed-labelled structures outside E and not sharing E's constitutions
    expanded arm  trains on master IC50 structures outside E and not sharing E's constitutions

and the arms are compared by the **paired per-fold difference** with a publication-clustered
interval. A difference is a difference only if that interval excludes zero *and* exceeds 0.01 AUROC,
because RF AUROCs here move by ~1e-3 on tie flips alone (`docs/determinism_2026-11-11.md`).

Prespec section 1.1 says what to expect: the true IC50 expansion is 10 structures out of a
730-structure union, so this is a null by construction, and a null here bounds the effect rather
than showing that expansion does not help.

**2. Which model finds inhibitors?** (`--experiment models`) The primary metric is *not* AUROC. The
objective is compounds near the top of the ranking, so a model is recommended only if its
publication-held-out P@10 interval lies entirely above the fold's class prior -- the rate a random
pick achieves. AUROC, AUPRC, MCC, ECE and Brier are reported and do not decide.

Writes results/discovery_d3_<experiment>_folds.csv (every fold, every model) and
results/discovery_d3_<experiment>_summary.csv (clustered intervals).

Usage: python scripts/run_discovery_models.py [--experiment expansion|models|regression|all]
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sklearn.dummy import DummyClassifier, DummyRegressor  # noqa: E402
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from xgboost import XGBClassifier, XGBRegressor  # noqa: E402

from src.data import chem, identity, protocols, tg2  # noqa: E402
from src.evaluation import calibration, metrics  # noqa: E402

LABELS = "data/discovery/processed/tg2_master_labels.csv"
YEARS = "data/discovery/processed/reference_years.csv"
XGB = dict(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
           colsample_bytree=0.5, tree_method="hist", n_jobs=-1)
PROTOCOLS = (("pub_fold", "publication-held-out"), ("scaffold_fold", "scaffold-held-out"),
             ("temporal_fold", "temporal"))
MIN_AUROC_DIFF = 0.01  # below this, two arms are indistinguishable whatever the sign
MIN_FOLDS_FOR_VERDICT = 3  # a clustered interval over 1-2 clusters is a point, not an interval


def classifiers():
    return {
        "prior": lambda s: DummyClassifier(strategy="prior"),
        "logreg": lambda s: LogisticRegression(C=1.0, max_iter=5000),
        "rf": lambda s: RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=s),
        "xgb": lambda s: XGBClassifier(**XGB, random_state=s),
    }


def regressors():
    return {
        "mean": lambda s: DummyRegressor(),
        "ridge": lambda s: Ridge(alpha=1.0, random_state=s),
        "rf": lambda s: RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=s),
        "xgb": lambda s: XGBRegressor(**XGB, random_state=s),
    }


def load(endpoint="IC50", task="classification"):
    """The master label table for one endpoint, as a model-ready frame.

    Row order is pinned on canonical SMILES (`chem.canonical_order`) before anything is fitted,
    because order alone moved a leave-one-publication-out mean from 0.612 to 0.668 in this project
    (`docs/determinism_2026-11-11.md`). The sort happens here, once, so no caller can forget it.
    """
    d = pd.read_csv(LABELS, low_memory=False)
    d = d[(d.endpoint == endpoint)].copy()
    d = d[d.eligible_classification] if task == "classification" else d[d.eligible_regression]
    d["primary_reference"] = d.references.fillna("").str.split("|").str[0].replace("", np.nan)
    d["smiles"] = d.smiles.map(chem.canonical)
    d = d.dropna(subset=["smiles"])
    d = chem.canonical_order(d, by="smiles")

    years = (pd.read_csv(YEARS) if os.path.exists(YEARS)
             else pd.DataFrame(columns=["reference", "year"]))
    d = protocols.assign(d, years=dict(zip(years.reference, years.year)))
    d["target_y"] = d.y if task == "classification" else d.log10_value_nM
    return d.dropna(subset=["target_y"]).reset_index(drop=True)


def committed_keys():
    """The structure ids of the committed labelled set -- the 'original' arm's universe."""
    c = tg2.combined("classification", blank_qualifier=tg2.policy_for("tg2v2"))
    return {identity.identify(s)["inchikey"] for s in c.smiles}


def score(y, p, task):
    if task == "classification":
        return {**metrics.classification(y, p), **metrics.ranking(y, p),
                **{k: v for k, v in metrics.per_class(y, p, 0.5).items()
                   if k in ("sensitivity", "specificity", "ppv")}}
    r = metrics.regression(y, p)
    return {**r, "mae": float(np.mean(np.abs(np.asarray(y) - np.asarray(p)))),
            "within_1_log": float(np.mean(np.abs(np.asarray(y) - np.asarray(p)) <= 1.0)),
            "n": len(y)}


def run_matched(d, descriptor, seed, task="classification"):
    """Both arms, every protocol, on identical evaluation molecules per fold."""
    comm = committed_keys()
    X = chem.features(d.smiles.tolist(), descriptor)
    y = d.target_y.to_numpy()
    make = classifiers() if task == "classification" else regressors()
    rows = []
    for col, pname in PROTOCOLS:
        for fold, tr_all, te_all in protocols.folds(d, col):
            # The evaluation molecules are fixed before either arm is fitted, and are the ones that
            # exist in both universes. Anything else would compare two different test sets.
            te = te_all[d.loc[te_all, "structure_id"].isin(comm)]
            if len(te) < 5 or (task == "classification" and len(np.unique(y[te])) < 2):
                continue
            held = set(d.loc[te, "constitution_id"])
            base = tr_all[~d.loc[tr_all, "constitution_id"].isin(held)]
            arms = {
                "original": base[d.loc[base, "structure_id"].isin(comm)],
                "expanded": base,
            }
            for arm, tr in arms.items():
                if len(tr) < 20 or (task == "classification" and len(np.unique(y[tr])) < 2):
                    continue
                for name, mk in make.items():
                    m = mk(seed).fit(X[tr], y[tr])
                    p = (m.predict_proba(X[te])[:, 1] if task == "classification"
                         else m.predict(X[te]))
                    rows.append({"protocol": pname, "fold": fold, "arm": arm, "model": name,
                                 "descriptor": descriptor, "seed": seed, "n_train": len(tr),
                                 "n_test": len(te), **score(y[te], p, task)})
    return pd.DataFrame(rows)


def run_models(d, descriptor, seed, task="classification"):
    """One arm (the full master set), every protocol -- the 'which model' question."""
    X = chem.features(d.smiles.tolist(), descriptor)
    y = d.target_y.to_numpy()
    make = classifiers() if task == "classification" else regressors()
    rows = []
    for col, pname in PROTOCOLS:
        for fold, tr, te in protocols.folds(d, col):
            if len(te) < 5 or len(tr) < 20:
                continue
            if task == "classification" and (len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2):
                continue
            for name, mk in make.items():
                m = mk(seed).fit(X[tr], y[tr])
                p = (m.predict_proba(X[te])[:, 1] if task == "classification" else m.predict(X[te]))
                rows.append({"protocol": pname, "fold": fold, "model": name,
                             "descriptor": descriptor, "seed": seed, "n_train": len(tr),
                             "n_test": len(te), **score(y[te], p, task)})
    return pd.DataFrame(rows)


def summarise(folds, keys, cols):
    """Publication-clustered intervals, one row per (keys) x metric. The cluster is the fold, which
    under publication-held-out *is* the publication; under the other protocols it is the nearest
    available clustering and is labelled as such in the report."""
    out = []
    for k, g in folds.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        for c in cols:
            if c not in g:
                continue
            point, lo, hi, n, nc = metrics.cluster_ci(g[c].to_numpy(), g.fold.to_numpy())
            out.append({**dict(zip(keys, k)), "metric": c, "mean": point, "lo": lo, "hi": hi,
                        "n_folds": n, "n_clusters": nc})
    return pd.DataFrame(out)


def report_expansion(folds):
    """The paired arm difference per fold, which is what the decision rule is written against."""
    rows = []
    idx = ["protocol", "model", "descriptor", "fold"]
    w = folds.pivot_table(index=idx, columns="arm", values=["auroc", "p_at_10", "ef_5", "auprc"])
    w = w.dropna(axis=0, how="all")
    for metric in ("auroc", "auprc", "p_at_10", "ef_5"):
        if (metric, "original") not in w or (metric, "expanded") not in w:
            continue
        sub = w[metric].dropna(subset=["original", "expanded"])
        if not len(sub):
            continue
        for (proto, model, desc), g in sub.groupby(level=[0, 1, 2]):
            clusters = g.index.get_level_values("fold").to_numpy()
            point, lo, hi, n, nc = metrics.paired_cluster_ci(
                g.expanded.to_numpy(), g.original.to_numpy(), clusters)
            # A clustered interval over fewer than MIN_FOLDS clusters is not an interval: with one
            # fold it collapses onto the point estimate and so "excludes zero" for any non-zero
            # difference whatsoever. The temporal protocol yields exactly one fold here, and
            # reading a verdict off it would be reading noise.
            if n < MIN_FOLDS_FOR_VERDICT:
                verdict = f"too few folds ({n})"
            elif not np.isnan(lo) and lo > 0 and (metric != "auroc" or point > MIN_AUROC_DIFF):
                verdict = "expanded better"
            elif not np.isnan(hi) and hi < 0 and (metric != "auroc" or -point > MIN_AUROC_DIFF):
                verdict = "original better"
            else:
                verdict = "indistinguishable"
            rows.append({"protocol": proto, "model": model, "descriptor": desc, "metric": metric,
                         "paired_diff": point, "lo": lo, "hi": hi, "n_folds": n,
                         "original": float(g.original.mean()), "expanded": float(g.expanded.mean()),
                         "verdict": verdict})
    return pd.DataFrame(rows)


def report_models(folds, summary):
    """Does the model's P@10 interval clear the class prior? That is the prespecified gate."""
    rows = []
    for (proto, model, desc), g in folds.groupby(["protocol", "model", "descriptor"], sort=False):
        p10, lo, hi, n, _ = metrics.cluster_ci(g.p_at_10.to_numpy(), g.fold.to_numpy())
        prior, plo, phi, _, _ = metrics.cluster_ci(g.base_rate.to_numpy(), g.fold.to_numpy())
        auroc = metrics.cluster_ci(g.auroc.to_numpy(), g.fold.to_numpy())
        rows.append({"protocol": proto, "model": model, "descriptor": desc,
                     "p_at_10": p10, "p10_lo": lo, "p10_hi": hi, "class_prior": prior,
                     "auroc": auroc[0], "auroc_lo": auroc[1], "auroc_hi": auroc[2],
                     "ef_5": metrics.cluster_ci(g.ef_5.to_numpy(), g.fold.to_numpy())[0],
                     "n_folds": n,
                     # Same guard as the arm comparison: one fold gives a point, not an interval,
                     # so it cannot clear a gate defined on a lower bound.
                     "recommended": bool(n >= MIN_FOLDS_FOR_VERDICT and not np.isnan(lo)
                                         and not np.isnan(prior) and lo > prior)})
    return pd.DataFrame(rows)


def calibrate(d, descriptor, seed):
    """Calibration under publication-held-out, fitted on a validation fold, never on test.

    The validation fold is another publication, so the calibrator never sees a molecule from the
    test publication. Every calibrator here is monotone, so a materially changed AUROC would be a
    bug rather than a result, and the check is printed.
    """
    X, y = chem.features(d.smiles.tolist(), descriptor), d.target_y.to_numpy()
    rows = []
    folds = list(protocols.folds(d, "pub_fold"))
    for i, (fold, tr, te) in enumerate(folds):
        vname, vtr, vte = folds[(i + 1) % len(folds)]
        if vname == fold:
            continue
        va = vte[~d.loc[vte, "constitution_id"].isin(set(d.loc[te, "constitution_id"]))]
        fit = tr[~d.loc[tr, "constitution_id"].isin(set(d.loc[va, "constitution_id"]))]
        # The validation fold needs both classes too: Platt scaling fits a logistic regression on
        # it, and a publication-held-out fold really can be all-potent (paper section 5.20 is
        # about exactly that). Without this guard the stage dies on the first single-class
        # publication instead of skipping it.
        if (len(va) < 10 or len(fit) < 20 or len(np.unique(y[fit])) < 2
                or len(np.unique(y[te])) < 2 or len(np.unique(y[va])) < 2):
            continue
        m = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed).fit(X[fit], y[fit])
        pv, pt = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
        for kind in calibration.KINDS:
            f = calibration.fit(kind, calibration.logit(pv), y[va])
            q = f(calibration.logit(pt))
            rows.append({"fold": fold, "calibrator": kind, "n_valid": len(va), "n_test": len(te),
                         **metrics.classification(y[te], q)})
    return pd.DataFrame(rows)


def main(experiment, descriptor, seed, reuse=False):
    os.makedirs("results", exist_ok=True)
    CLS_COLS = ["auroc", "auprc", "mcc", "ece", "brier", "p_at_5", "p_at_10", "p_at_20",
                "ef_1", "ef_5", "ef_10", "base_rate", "sensitivity", "specificity", "ppv"]
    REG_COLS = ["rmse", "mae", "spearman", "pearson", "r2", "within_1_log"]

    if experiment in ("expansion", "all"):
        d = load("IC50", "classification")
        print(f"## expansion experiment: {len(d)} labelled IC50 structures, "
              f"{int(d.y.sum())} potent, {d.constitution_id.nunique()} constitutions")
        t0 = time.perf_counter()
        cache = "results/discovery_d3_expansion_folds.csv"
        if reuse and os.path.exists(cache):
            # The per-fold scores are the expensive part and are already on disk; only the verdict
            # rules are being recomputed. Refitting to change a reporting rule would be 15 minutes
            # spent reproducing numbers byte for byte.
            print(f"  reusing per-fold scores from {cache} (no refitting)")
            folds = pd.read_csv(cache)
        else:
            folds = pd.concat([run_matched(d, desc, seed) for desc in
                               ("morgan_r2_2048", "atom_pair_2048")], ignore_index=True)
            folds.to_csv(cache, index=False)
        rep = report_expansion(folds)
        rep.to_csv("results/discovery_d3_expansion_summary.csv", index=False)
        print(f"  fitted in {time.perf_counter() - t0:.0f}s over {folds.fold.nunique()} folds")
        print("\n### paired arm difference (expanded - original), identical evaluation molecules")
        show = rep[rep.metric.isin(["auroc", "p_at_10"])]
        print(show.round(3).to_string(index=False))
        print("\n  verdicts:", rep.verdict.value_counts().to_dict())
        n_only = len(set(d.structure_id) - committed_keys())
        print(f"  IC50 structures the discovery pull adds beyond the committed set: {n_only}")

    if experiment in ("models", "all"):
        d = load("IC50", "classification")
        folds = pd.concat([run_models(d, desc, seed) for desc in
                           ("morgan_r2_2048", "atom_pair_2048")], ignore_index=True)
        folds.to_csv("results/discovery_d3_models_folds.csv", index=False)
        summary = summarise(folds, ["protocol", "model", "descriptor"], CLS_COLS)
        summary.to_csv("results/discovery_d3_models_summary.csv", index=False)
        gate = report_models(folds, summary)
        gate.to_csv("results/discovery_d3_models_gate.csv", index=False)
        print("\n### which model ranks inhibitors? primary gate: P@10 lower bound > class prior")
        print(gate.round(3).to_string(index=False))

        cal = calibrate(d, descriptor, seed)
        if len(cal):
            cal.to_csv("results/discovery_d3_calibration.csv", index=False)
            agg = cal.groupby("calibrator")[["auroc", "ece", "brier", "logloss"]].mean()
            print("\n### calibration, publication-held-out, fitted on a held-out publication")
            print(agg.round(4).to_string())
            spread = agg.auroc.max() - agg.auroc.min()
            print(f"  AUROC spread across calibrators: {spread:.4f} "
                  f"({'OK, monotone' if spread < 0.02 else 'TOO LARGE -- investigate'})")

    if experiment in ("regression", "all"):
        d = load("IC50", "regression")
        print(f"\n## regression: {len(d)} structures with an exact IC50, "
              f"log10 nM range {d.target_y.min():.2f}-{d.target_y.max():.2f}")
        folds = pd.concat([run_models(d, desc, seed, "regression") for desc in
                           ("morgan_r2_2048", "atom_pair_2048")], ignore_index=True)
        folds.to_csv("results/discovery_d3_regression_folds.csv", index=False)
        summary = summarise(folds, ["protocol", "model", "descriptor"], REG_COLS)
        summary.to_csv("results/discovery_d3_regression_summary.csv", index=False)
        key = summary[summary.metric.isin(["spearman", "rmse", "within_1_log"])]
        print(key.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default="all",
                    choices=["expansion", "models", "regression", "all"])
    ap.add_argument("--descriptor", default="morgan_r2_2048", choices=list(chem.DESCRIPTORS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse", action="store_true",
                    help="recompute verdicts from the saved per-fold scores")
    a = ap.parse_args()
    sys.exit(main(a.experiment, a.descriptor, a.seed, a.reuse))
