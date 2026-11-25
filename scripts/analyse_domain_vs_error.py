"""Does descriptor-specific similarity predict held-out error, or only describe the descriptor?

Stage D2 (2026-11-25). `scripts/analyse_discovery_domain.py` showed that whether a molecule is
"inside the applicability domain" at a 0.4 cut depends on the fingerprint: 92 of the 319 new
structures are outside under Morgan r2 and 7 under atom pair. That is a fact about descriptors and
it does **not** license the conclusion that applicability domains are meaningless. The question it
leaves is the one that matters: for each descriptor, does nearest-neighbour similarity to the
training set actually track the error a model makes on held-out molecules?

So this measures it, on the committed 720-molecule set where the labels are known:

  * twenty scaffold splits, the project's own `chem.scaffold_split`, same seeds as everywhere else;
  * the project's own baseline, a 500-tree random forest on Morgan r=2 2048-bit fingerprints, the
    configuration `scripts/run_baselines.py` uses;
  * for every held-out molecule, its nearest-neighbour Tanimoto **to that fold's training set**
    under each of four descriptors, and the model's own error on it.

Then, per descriptor: the Spearman correlation between similarity and absolute error, accuracy and
AUROC by similarity decile, and what a 0.4 cut buys -- the error rate inside against outside, and
how many molecules each descriptor places on each side. A descriptor whose similarity does not
separate errors is not a usable domain definition however reasonable its numbers look.

CPU only, a few minutes, fits nothing that is kept. Writes results/domain_vs_error.csv (per
molecule) and results/domain_vs_error_summary.csv.

Usage: python scripts/analyse_domain_vs_error.py [--seeds 20] [--threshold 0.4]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
RDLogger.DisableLog("rdApp.*")

from src.data import chem, tg2  # noqa: E402


def descriptors():
    m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    ap = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
    return {"morgan_r2_2048": m2.GetFingerprint, "morgan_r3_2048": m3.GetFingerprint,
            "atom_pair_2048": ap.GetFingerprint, "maccs_166": MACCSkeys.GenMACCSKeys}


def main(seeds, threshold):
    table = tg2.combined("classification", blank_qualifier=tg2.policy_for("tg2v2"))
    smiles = table.smiles.tolist()
    y = table.y.to_numpy()
    X = chem.morgan(smiles)
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    fps = {name: [fn(m) for m in mols] for name, fn in descriptors().items()}
    print(f"{len(smiles)} molecules, {y.sum()} potent, {len(fps)} descriptors, {seeds} seeds")

    rows = []
    for seed in range(seeds):
        tr, va, te = chem.scaffold_split(smiles, seed=seed)
        model = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed)
        model.fit(X[tr], y[tr])
        p = model.predict_proba(X[te])[:, 1]
        for j, i in enumerate(te):
            rec = {"seed": seed, "index": i, "y": int(y[i]), "p": float(p[j]),
                   "abs_error": float(abs(p[j] - y[i])),
                   "wrong": int((p[j] >= 0.5) != bool(y[i]))}
            for name, fp in fps.items():
                rec[f"nn_{name}"] = max(DataStructs.BulkTanimotoSimilarity(
                    fp[i], [fp[k] for k in tr]))
            rows.append(rec)
        print(f"  seed {seed}: {len(te)} held-out molecules", flush=True)

    d = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    d.to_csv("results/domain_vs_error.csv", index=False)

    out = []
    for name in fps:
        col = f"nn_{name}"
        rho = d[col].corr(d.abs_error, method="spearman")
        inside, outside = d[d[col] >= threshold], d[d[col] < threshold]
        row = {"descriptor": name,
               "spearman_similarity_vs_abs_error": round(float(rho), 3),
               "median_nn": round(float(d[col].median()), 3),
               "n_inside": len(inside), "n_outside": len(outside),
               "error_rate_inside": round(float(inside.wrong.mean()), 3) if len(inside) else None,
               "error_rate_outside": round(float(outside.wrong.mean()), 3)
               if len(outside) else None,
               "auroc_inside": round(float(roc_auc_score(inside.y, inside.p)), 3)
               if len(inside) and inside.y.nunique() == 2 else None,
               "auroc_outside": round(float(roc_auc_score(outside.y, outside.p)), 3)
               if len(outside) and outside.y.nunique() == 2 else None}
        row["error_lift"] = (round(row["error_rate_outside"] - row["error_rate_inside"], 3)
                             if row["error_rate_inside"] is not None
                             and row["error_rate_outside"] is not None else None)
        out.append(row)
    s = pd.DataFrame(out).sort_values("spearman_similarity_vs_abs_error")
    print("\n--- does similarity track error? (negative Spearman = more similar, less error)")
    print(s.to_string(index=False))

    print("\n--- error rate by similarity decile, per descriptor")
    for name in fps:
        col = f"nn_{name}"
        q = pd.qcut(d[col], 10, duplicates="drop")
        g = d.groupby(q, observed=True)
        tab = pd.DataFrame({"n": g.size(), "error_rate": g.wrong.mean().round(3),
                            "mean_abs_error": g.abs_error.mean().round(3)})
        print(f"\n{name}:")
        print(tab.to_string())

    s.to_csv("results/domain_vs_error_summary.csv", index=False)
    print("\nwrote results/domain_vs_error.csv and results/domain_vs_error_summary.csv")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--threshold", type=float, default=0.4)
    a = ap.parse_args()
    sys.exit(main(a.seeds, a.threshold))
