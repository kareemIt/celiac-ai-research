"""Phase 3: their negative examples, and whether their model's errors depend on how a negative
was established.

Design note first, because it inverts the obvious reading. Their negative class has two halves and
the better-evidenced one is NOT the half their labels call inactive:

  Activity == "Unspecified" (75)  every one carries a value, 11-300 uM, median 62; 56 IC50 and
                                  19 Ki; 46 exact and 29 censored ">" bounds. None of these 75
                                  CIDs appears as Active anywhere in their export.
  Activity == "Inactive"    (45)  19 carry NO value at all, 8 have no measurement type, 17 are Ki;
                                  values where present run 10-2700 uM.

So the compounds their label field leaves blank are the ones with measurements, and the compounds
it calls inactive include nineteen with nothing behind them. The brief's instruction not to treat
unspecified compounds as inactive still stands as policy, but on this dataset the risk it guards
against is concentrated in the other class.

This script therefore tags every negative by the evidence actually behind it and asks two questions:

  provenance  does the reproduced model misclassify negatives at different rates depending on how
              the negative was established? Trained on their labels, exactly as Phase 1 and 2 do,
              and scored on partitions of the test fold -- so this measures their model, not ours.
  strict      what happens under a label policy that keeps only IC50-backed negatives, dropping
              the no-value and Ki-only ones? Trained and tested under that policy. This is OUR
              correction and is written to its own file so it is never mistaken for their result.

Outputs: results/wichka_phase3_provenance.csv, results/wichka_phase3_strict.csv,
         results/wichka_phase3_negatives.csv (the per-molecule tagging).
Nothing committed is modified.

Usage: python scripts/run_wichka_phase3.py [--limit N]
"""
import argparse
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")  # see run_wichka_phase2: threaded BLAS is 30x slower here

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from rdkit import RDLogger  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from reproduce_wichka import RAW, their_labels  # noqa: E402
from run_wichka_phase2 import WORKERS, one_fold, raw_features, score  # noqa: E402
from src.data.chem import canonical, scaffold_split  # noqa: E402

SEEDS = 20
ACTIVE_UM = 0.6  # their threshold, kept: this phase does not move the active definition


def provenance(row):
    """How this negative was established, from the record rather than from the label field."""
    if pd.isna(row.Value):
        return "no value at all"
    if row.Type == "Ki":
        return "Ki against an IC50 threshold"
    if pd.isna(row.Type):
        return "no measurement type"
    if row.Acqual == ">":
        return "censored lower bound"
    return "exact IC50"


def tagged():
    RDLogger.DisableLog("rdApp.*")
    raw = pd.read_csv(RAW)
    t, _ = their_labels(raw)
    t["parent"] = t.Smiles.map(canonical)
    t["provenance"] = np.where(t.y == 1, "active", t.apply(provenance, axis=1))
    # One row per structure, their rule: a parent flagged active anywhere is active. For negatives
    # that merge, keep the weakest evidence, so a parent is only called well-evidenced if all of
    # its rows are -- the conservative direction for a claim about evidence quality.
    order = ["no value at all", "no measurement type", "Ki against an IC50 threshold",
             "censored lower bound", "exact IC50"]
    rank = {p: i for i, p in enumerate(order)}
    rows = []
    for parent, g in t.groupby("parent"):
        y = int(g.y.max())
        prov = "active" if y else min(g.provenance, key=lambda p: rank.get(p, 99))
        rows.append({"parent": parent, "y": y, "provenance": prov,
                     "cid": ";".join(str(c) for c in sorted(g.CID.unique()))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    seeds = range(SEEDS if a.limit is None else a.limit)

    mol = tagged()
    mol.to_csv(ROOT / "results" / "wichka_phase3_negatives.csv", index=False)
    print(mol.provenance.value_counts().to_string())
    smiles, y = mol.parent.tolist(), mol.y.to_numpy()
    prov = mol.provenance.to_numpy()
    fp, desc = raw_features(smiles)

    # --- their labels, scored by how each negative was established --------------------------
    print(f"\nprovenance arm: {len(list(seeds))} folds", flush=True)
    out = Parallel(n_jobs=WORKERS, backend="loky")(
        delayed(score_fold)(smiles, y, prov, fp, desc, s) for s in seeds)
    preds = pd.DataFrame([r for rows in out for r in rows])
    preds.to_csv(ROOT / "results" / "wichka_phase3_preds.csv", index=False)
    pro = pool(preds)
    pro.to_csv(ROOT / "results" / "wichka_phase3_provenance.csv", index=False)
    print(pro[["negatives", "n_neg", "n_pos", "auroc", "specificity", "specificity_lo",
               "specificity_hi", "fpr"]].round(3).to_string(index=False))

    # --- our stricter policy: IC50-backed negatives only -------------------------------------
    keep = (mol.y == 1) | mol.provenance.isin(["exact IC50", "censored lower bound"])
    sm2 = mol.parent[keep].tolist()
    y2 = mol.y[keep].to_numpy()
    print(f"\nstrict arm: {len(sm2)} molecules, {int(y2.sum())} active, "
          f"{len(y2) - int(y2.sum())} IC50-backed negative", flush=True)
    fp2, desc2 = raw_features(sm2)
    strict = pd.DataFrame(Parallel(n_jobs=WORKERS, backend="loky")(
        delayed(strict_fold)(sm2, y2, fp2, desc2, s) for s in seeds))
    strict.to_csv(ROOT / "results" / "wichka_phase3_strict.csv", index=False)
    print(strict[["auroc", "pr_auc", "balanced_accuracy", "sensitivity", "specificity"]]
          .mean().round(3).to_string())


def score_fold(smiles, y, prov, fp, desc, seed):
    """Their pipeline on one fold, returning one row per held-out molecule.

    Per-molecule rather than per-fold metrics, because a provenance class contributes only one to
    seven negatives per fold and a specificity computed on two molecules means nothing. Pooling
    the predictions across folds gives each class a usable sample; the fold each prediction came
    from is kept so intervals can still be taken over folds rather than over molecules.
    """
    from sklearn.preprocessing import StandardScaler

    from reproduce_wichka import their_model
    from run_wichka_phase2 import select

    tr, _va, te = scaffold_split(smiles, seed=seed)
    fp_sel, _n_bits = select(fp[tr], fp)
    X = np.hstack([fp_sel, desc])
    sc = StandardScaler().fit(X[tr])
    np.random.seed(1000 + seed)
    model = their_model().fit(sc.transform(X[tr]), y[tr])
    p = model.predict_proba(sc.transform(X[te]))[:, 1]
    return [{"seed": seed, "parent": smiles[i], "y": int(y[i]), "p": float(pi),
             "provenance": prov[i]} for i, pi in zip(te, p)]


def pool(preds):
    """Pooled metrics per negative provenance, with intervals resampled over folds.

    AUROC for a class is actives-versus-those-negatives on the pooled held-out predictions, so it
    answers "how separable is this kind of negative from the actives", which is the Phase 3
    question. Specificity and FPR are at the 0.5 threshold their own predict() uses.
    """
    rng = np.random.default_rng(0)
    folds = sorted(preds.seed.unique())
    act = preds[preds.y == 1]
    rows = []
    for kind in ["all"] + sorted(set(preds.loc[preds.y == 0, "provenance"])):
        neg = preds[preds.y == 0] if kind == "all" else \
            preds[(preds.y == 0) & (preds.provenance == kind)]
        sub = pd.concat([act, neg])
        r = {"negatives": kind, "n_neg": len(neg), "n_pos": len(act),
             **score(sub.y.to_numpy(), sub.p.to_numpy())}
        # resample whole folds, so the interval reflects fold-to-fold variation and not the
        # illusion of independence between molecules sharing a scaffold
        boot = []
        for _ in range(2000):
            pick = rng.choice(folds, len(folds), replace=True)
            s = pd.concat([sub[sub.seed == f] for f in pick])
            if s.y.nunique() == 2:
                boot.append(score(s.y.to_numpy(), s.p.to_numpy())["specificity"])
        if boot:
            r["specificity_lo"], r["specificity_hi"] = np.percentile(boot, [2.5, 97.5])
        rows.append(r)
    return pd.DataFrame(rows)


def strict_fold(smiles, y, fp, desc, seed):
    tr, _va, te = scaffold_split(smiles, seed=seed)
    r = one_fold(smiles, y, tr, te, fp, desc, "contained", seed)
    return {"labels": "ours (IC50-backed negatives only)", "split": "scaffold", "seed": seed, **r}


if __name__ == "__main__":
    main()
