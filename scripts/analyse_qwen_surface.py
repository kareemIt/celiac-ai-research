"""Is the fine-tuned LLM reading chemistry, or reading the SMILES string?

Runs on committed predictions. No model is retrained, no GPU is used, nothing in `results/` is
overwritten: every output is a new `results/qwen_surface_*.csv`.

The question "is it learning superficial textual patterns" is only answerable against a reference,
because SMILES surface features are not independent of chemistry -- a longer string really is a
bigger molecule, and bigger molecules in this dataset really are more often potent. So every
quantity below is reported three ways:

  * how well surface features explain **the true label** (the ceiling: signal genuinely carried by
    string shape),
  * how well they explain **the fingerprint baselines' predictions** (the control: a model that
    cannot see the string at all, only a hashed substructure bag),
  * how well they explain **Qwen's predictions**.

Qwen reading the string superficially would show up as surface features explaining its output
*better than they explain the label and better than they explain the baselines*. Anything else is
chemistry that happens to correlate with string length.

Usage: python scripts/analyse_qwen_surface.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
from scipy import stats

RESULTS = "results"
SEEDS = range(10)          # the seeds Qwen covers
SPLIT = "scaffold"
BASELINES = ["rf", "xgb", "logreg"]
QWEN = "qwen_qlora"
OUT_FEATURES = f"{RESULTS}/qwen_surface_features.csv"
OUT_EXPLAIN = f"{RESULTS}/qwen_surface_explained.csv"
OUT_CORR = f"{RESULTS}/qwen_surface_correlations.csv"

# Purely lexical: computable from the string with no chemistry whatever.
SURFACE = ["n_chars", "n_digits", "n_branches", "n_rings_syntax", "n_upper", "n_lower",
           "n_bonds_syntax", "n_brackets"]
# Real descriptors, for contrast. If these explain a model's output and the lexical ones do not,
# the model is reading the molecule.
CHEM = ["mol_wt", "heavy_atoms", "n_rings", "tpsa", "logp", "rot_bonds", "fsp3", "n_hbd", "n_hba"]


def surface_features(smi):
    return {"n_chars": len(smi),
            "n_digits": sum(c.isdigit() for c in smi),
            "n_branches": smi.count("("),
            "n_rings_syntax": sum(c.isdigit() for c in smi) // 2,
            "n_upper": sum(c.isupper() for c in smi),
            "n_lower": sum(c.islower() for c in smi),
            "n_bonds_syntax": sum(smi.count(c) for c in "=#"),
            "n_brackets": smi.count("[")}


def chem_features(smi):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return {k: np.nan for k in CHEM}
    return {"mol_wt": Descriptors.MolWt(m),
            "heavy_atoms": m.GetNumHeavyAtoms(),
            "n_rings": rdMolDescriptors.CalcNumRings(m),
            "tpsa": rdMolDescriptors.CalcTPSA(m),
            "logp": Crippen.MolLogP(m),
            "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(m),
            "fsp3": rdMolDescriptors.CalcFractionCSP3(m),
            "n_hbd": rdMolDescriptors.CalcNumHBD(m),
            "n_hba": rdMolDescriptors.CalcNumHBA(m)}


def load():
    """Qwen and the baselines on their shared test folds, as one tidy frame of log-odds."""
    q = pd.read_csv(f"{RESULTS}/jev_qlora_preds_tg2v2.csv")
    q = q[(q.fold == "test") & q.seed.isin(SEEDS)]
    q = pd.DataFrame({"model": QWEN, "seed": q.seed, "smiles": q.smiles, "y": q.y,
                      "score": q.logodds.to_numpy()})
    s = pd.read_csv(f"{RESULTS}/sota_preds_tg2v2.csv")
    s = s[(s.split == SPLIT) & s.seed.isin(SEEDS) & s.model.isin(BASELINES)]
    # log-odds, so every model is on the scale the regression below assumes; the clip keeps a
    # hard 0/1 from becoming an infinity that would dominate the fit.
    p = np.clip(s.p.to_numpy(), 1e-4, 1 - 1e-4)
    s = pd.DataFrame({"model": s.model, "seed": s.seed, "smiles": s.smiles, "y": s.y,
                      "score": np.log(p / (1 - p))})
    both = pd.concat([q, s], ignore_index=True)
    folds = {seed: set(q[q.seed == seed].smiles) for seed in SEEDS}
    for (model, seed), g in both.groupby(["model", "seed"]):
        assert set(g.smiles) == folds[seed], f"{model} seed {seed} is not on Qwen's test fold"
    return both


def cv_r2(X, y, groups):
    """Out-of-fold R^2 of a ridge fit, grouped by seed so a molecule never trains on its own fold.

    Ridge rather than anything cleverer: the question is how much of the target these few features
    carry at all, and a flexible model would answer a different question.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y, groups = np.asarray(X, float), np.asarray(y, float), np.asarray(groups)
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    X, y, groups = X[ok], y[ok], groups[ok]
    pred = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1 - ss_res / ss_tot


def main():
    d = load()
    smis = sorted(set(d.smiles))
    feats = pd.DataFrame([{"smiles": s, **surface_features(s), **chem_features(s)} for s in smis])
    feats.to_csv(OUT_FEATURES, index=False)
    print(f"wrote {OUT_FEATURES} ({len(feats)} molecules)")

    d = d.merge(feats, on="smiles", how="left")

    # --- how much of each target do the two feature sets explain? -------------------------------
    rows = []
    targets = [("label (ceiling)", d.drop_duplicates(["seed", "smiles"]), "y")]
    for model, g in d.groupby("model"):
        targets.append((model, g, "score"))
    for name, g, col in targets:
        for fset, cols in (("surface", SURFACE), ("chemistry", CHEM)):
            rows.append({"target": name, "features": fset, "n": len(g),
                         "cv_r2": round(cv_r2(g[cols], g[col], g.seed), 4)})
    ex = pd.DataFrame(rows).pivot(index="target", columns="features", values="cv_r2")
    ex["n"] = pd.DataFrame(rows).groupby("target").n.first()
    ex.to_csv(OUT_EXPLAIN)
    print(f"\nwrote {OUT_EXPLAIN}")
    print("\n## Out-of-fold R^2: how much of each target the feature set explains")
    print(ex.to_string())

    # --- does error rise with molecular size/complexity, per model? -----------------------------
    rows = []
    d["err"] = (d.y != (d.score > 0).astype(int)).astype(int)
    for model, g in d.groupby("model"):
        for f in ["n_chars", "heavy_atoms", "n_rings", "rot_bonds"]:
            per_seed = []
            for seed, gs in g.groupby("seed"):
                v = gs[[f, "err"]].dropna()
                if v.err.nunique() > 1:
                    per_seed.append(stats.pointbiserialr(v.err, v[f])[0])
            rows.append({"model": model, "feature": f, "seeds": len(per_seed),
                         "mean_r": round(float(np.mean(per_seed)), 4),
                         "p_wilcoxon": round(float(stats.wilcoxon(per_seed).pvalue), 4)
                         if len(per_seed) > 5 else np.nan})
    corr = pd.DataFrame(rows)
    corr.to_csv(OUT_CORR, index=False)
    print(f"\nwrote {OUT_CORR}")
    print("\n## Correlation of per-molecule error with size/complexity (paired over seeds)")
    print(corr.pivot(index="feature", columns="model", values="mean_r").to_string())


if __name__ == "__main__":
    main()
