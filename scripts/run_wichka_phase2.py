"""Phase 2: their AdaBoost + MLP pipeline under our grouped protocols, beside our random forest.

Design and pre-registered expectations: docs/proposal_wichka_phase2_2026-11-11.md.
Phase 1 reproduction: docs/wichka_reproduction_2026-11-11.md.

Three arms, kept in separate output files so their label policy is never pooled with ours:

  B   their 327 parent structures, THEIR labels, scaffold and scaffold_pub splits generated here.
      Run twice: `contained` refits their correlation and variance filters inside each training
      fold, `global` fits them once on all molecules as they published it. The pair bounds what
      their non-fold-contained selection was worth.
  C   our 631-molecule TG2 set, OUR labels, the committed scaffold / scaffold_pub / paper_lopo
      folds, read from results/splits_tg2.csv so the folds are literally the same index arrays our
      sweep used. Our random forest is NOT refitted: its per-molecule predictions are read from
      results/sota_preds.csv and scored on the same test molecules.

Nothing existing is modified. Outputs:
  results/wichka_phase2_armB.csv, results/wichka_phase2_armC.csv, results/wichka_phase2_rf.csv

Usage: python scripts/run_wichka_phase2.py [--arm B|C|all] [--limit N]
"""
import argparse
import os
import sys
import time
from pathlib import Path

# Pin BLAS to one thread per process, BEFORE numpy is imported, and get the parallelism from
# running folds side by side instead. Their base estimator is a 50-unit MLP on ~670 features and
# a few hundred rows, which is far too small for threaded BLAS to pay for itself: measured on one
# fold, 20 boosting rounds took 5.4s pinned to one thread and over 120s with threads unpinned
# while another job was running. Two unpinned jobs on 16 cores spawn 32 threads and thrash.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from reproduce_wichka import RAW, their_labels, their_model  # noqa: E402
from run_sota import load_folds  # noqa: E402
from src.data import tg2  # noqa: E402
from src.data.chem import canonical, scaffold_split  # noqa: E402
from src.evaluation.metrics import classification, per_class  # noqa: E402

PREDS = ROOT / "results" / "sota_preds.csv"
SEEDS_B = 20  # matches the 20 folds our committed TG2 scaffold arms use
# Folds run side by side, one BLAS thread each. Left below nproc so a concurrent job
# and the parent process still have room.
WORKERS = int(os.environ.get("PHASE2_WORKERS", "6"))


def raw_features(smiles):
    """Their featurisation before any selection: all 512 fingerprint bits plus 210 descriptors.

    Selection is applied later, inside or outside the fold depending on the arm, which is why this
    returns the unreduced block. The 210 descriptors are named explicitly rather than taken from
    Descriptors._descList, which has since grown to 217 -- see Phase 1.
    """
    names = [c for c in pd.read_csv(ROOT / "data" / "raw" / "tg2"
                                    / "clf_celiac_desc_fing_data.csv", nrows=0).columns[:-1]
             if not c.isdigit()]
    fn = dict(Descriptors._descList)
    fps, descs = [], []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        fps.append(np.array(AllChem.RDKFingerprint(mol, maxPath=5, fpSize=512)))
        descs.append([fn[n](mol) for n in names])
    return np.array(fps, dtype=float), np.array(descs, dtype=float)


def select(fp_train, fp_all):
    """Their two filters, fitted on `fp_train` and applied to `fp_all`.

    Their notebook drops columns correlated at |r| >= 0.9 and then columns with variance <= 0.1.
    Constant columns make the correlation matrix produce NaN, which `>= 0.9` treats as False, so
    they survive the first filter and the variance filter removes them -- their behaviour, kept.
    """
    d = pd.DataFrame(fp_train)
    upper = d.corr().abs().where(np.triu(np.ones((d.shape[1],) * 2), k=1).astype(bool))
    keep = [c for c in d.columns if not (upper[c] >= 0.9).any()]
    d = d[keep]
    v = VarianceThreshold(0.1).fit(d)
    kept = [keep[i] for i in v.get_support(indices=True)]
    if len(kept) < 10:
        raise SystemExit(f"fold-contained selection left only {len(kept)} bits; see the design's "
                         f"failure criterion")
    return fp_all[:, kept], len(kept)


def score(y, p, **extra):
    m, pc = classification(y, p), per_class(y, p, 0.5)
    return {"auroc": m["auroc"], "pr_auc": m["auprc"], "balanced_accuracy": pc["balanced_accuracy"],
            "sensitivity": pc["sensitivity"], "specificity": pc["specificity"], "fpr": pc["fpr"],
            "fnr": pc["fnr"], "accuracy": pc["accuracy"], "mcc": pc["mcc"], "tp": pc["tp"],
            "fn": pc["fn"], "fp": pc["fp"], "tn": pc["tn"], **extra}


def one_fold(smiles, y, tr, te, fp, desc, selection, tag):
    """Their pipeline on one fold: select bits, scale, fit, predict. All fitted on train only."""
    fp_sel, n_bits = (select(fp[tr], fp) if selection == "contained" else select(fp, fp))
    X = np.hstack([fp_sel, desc])
    sc = StandardScaler().fit(X[tr])
    np.random.seed(1000 + int(tag))  # their base estimator resamples on global NumPy state
    t = time.perf_counter()
    model = their_model().fit(sc.transform(X[tr]), y[tr])
    p = model.predict_proba(sc.transform(X[te]))[:, 1]
    # estimators_fitted, because AdaBoost stops early once a round reaches zero error: the count
    # varies by fold and is both the main cost driver and a sign of how separable the fold was.
    return score(y[te], p, n_bits=n_bits, n_train=len(tr), n_test=len(te),
                 estimators_fitted=len(model.estimators_),
                 fit_seconds=round(time.perf_counter() - t, 1))


# --- arm B: their molecules, their labels, our protocols --------------------------------------

def arm_b(limit):
    RDLogger.DisableLog("rdApp.*")
    raw = pd.read_csv(RAW)
    raw["parent"] = raw.Smiles.map(canonical)
    theirs, _ = their_labels(raw)
    theirs["parent"] = theirs.Smiles.map(canonical)
    # One row per structure. Their rule is to take the row PubChem flagged, so a parent that
    # appears as both an active and a negative row is an active: max of its labels.
    per = theirs.groupby("parent").y.max().reset_index()
    smiles, y = per.parent.tolist(), per.y.to_numpy()
    print(f"arm B: {len(smiles)} parent structures, {int(y.sum())} active", flush=True)
    fp, desc = raw_features(smiles)

    # Scaffold only. `scaffold_pub` groups on scaffold and publication jointly, and their export
    # carries no publication field, so the design's arm-B scaffold_pub cannot be built: it would
    # be a second scaffold split wearing the publication arm's name. Corrected in the design doc
    # rather than run.
    jobs = [(seed, selection) for seed in range(SEEDS_B if limit is None else limit)
            for selection in ("contained", "global")]

    def run(seed, selection):
        tr, _va, te = scaffold_split(smiles, seed=seed)
        r = one_fold(smiles, y, tr, te, fp, desc, selection, seed)
        print(f"  B scaffold seed {seed} {selection}: auroc {r['auroc']:.3f} "
              f"pr {r['pr_auc']:.3f} bits {r['n_bits']} rounds {r['estimators_fitted']} "
              f"({r['fit_seconds']}s)", flush=True)
        return {"arm": "B", "labels": "theirs", "split": "scaffold", "seed": seed,
                "selection": selection, **r}

    out = Parallel(n_jobs=WORKERS, backend="loky")(delayed(run)(s, sel) for s, sel in jobs)
    rows = pd.DataFrame(out)
    rows.to_csv(ROOT / "results" / "wichka_phase2_armB.csv", index=False)
    return rows


# --- arm C: our molecules, our labels, the committed folds -------------------------------------

def arm_c(limit):
    RDLogger.DisableLog("rdApp.*")
    ours = tg2.combined("classification", blank_qualifier="drop")
    feats = {}
    rows, rf_rows = [], []
    preds = pd.read_csv(PREDS)
    rf = preds[preds.model == "rf"]

    # Every fold holds the same 631 molecules in a different order, so featurise once per fold's
    # ordering and cache by that ordering rather than recomputing 631 descriptor vectors per fold.
    def run(split, fold, fp, desc):
        smiles, y = fold["smiles"], fold["y"]
        tr, _va, te = fold["idx"]
        r = one_fold(smiles, y, tr, te, fp, desc, "contained", fold["seed"])
        print(f"  C {split} seed {fold['seed']}: auroc {r['auroc']:.3f} pr {r['pr_auc']:.3f} "
              f"bits {r['n_bits']} rounds {r['estimators_fitted']} ({r['fit_seconds']}s)",
              flush=True)
        return {"arm": "C", "labels": "ours", "model": "wichka_ada_mlp", "split": split,
                "seed": fold["seed"], "selection": "contained", **r}

    jobs = []
    for split in ("scaffold", "scaffold_pub", "paper_lopo"):
        folds = list(load_folds(split, None, str(ROOT / "results" / "splits_tg2.csv")))
        for fold in (folds[:limit] if limit else folds):
            key = tuple(fold["smiles"])
            if key not in feats:
                feats[key] = raw_features(fold["smiles"])
            jobs.append((split, fold, *feats[key]))

            # Our random forest on the SAME test molecules, from its committed predictions.
            te = fold["idx"][2]
            want = [fold["smiles"][i] for i in te]
            g = rf[(rf.split == split) & (rf.seed == fold["seed"])].set_index("smiles").reindex(want)
            if g.p.notna().all():
                rf_rows.append({"arm": "C", "labels": "ours", "model": "rf", "split": split,
                                "seed": fold["seed"], **score(g.y.to_numpy().astype(int),
                                                              g.p.to_numpy()),
                                "n_test": len(want)})
            else:
                print(f"    rf predictions missing for {int(g.p.isna().sum())} of {len(want)} "
                      f"test molecules on {split} seed {fold['seed']}", flush=True)
    print(f"arm C: {len(jobs)} folds, {len(rf_rows)} with committed rf predictions", flush=True)
    rows = pd.DataFrame(Parallel(n_jobs=WORKERS, backend="loky")(
        delayed(run)(s, f, fp, d) for s, f, fp, d in jobs))
    rows.to_csv(ROOT / "results" / "wichka_phase2_armC.csv", index=False)
    rf_out = pd.DataFrame(rf_rows)
    rf_out.to_csv(ROOT / "results" / "wichka_phase2_rf.csv", index=False)
    return rows, rf_out


def summarise(name, d, by):
    if d.empty:
        return
    cols = ["auroc", "pr_auc", "balanced_accuracy", "sensitivity", "specificity"]
    print(f"\n{name}:")
    print(d.groupby(by)[cols].mean().round(3).to_string())


METRICS = ["auroc", "pr_auc", "balanced_accuracy", "sensitivity", "specificity", "fpr", "fnr"]


def paired():
    """Arm C fold by fold: their pipeline against our random forest on the same test molecules.

    Paired over folds, because the folds are the comparison -- an unpaired difference of means
    would throw away the fact that both models saw identical molecules. Folds where AUROC is
    undefined (a single-class test fold) are dropped from every metric rather than from some.
    """
    theirs = pd.read_csv(ROOT / "results" / "wichka_phase2_armC.csv")
    rf = pd.read_csv(ROOT / "results" / "wichka_phase2_rf.csv")
    key = ["split", "seed"]
    j = theirs.merge(rf, on=key, suffixes=("_theirs", "_rf"))
    j = j[j.auroc_theirs.notna() & j.auroc_rf.notna()]
    rng = np.random.default_rng(0)

    rows = []
    for split, g in j.groupby("split"):
        row = {"split": split, "folds": len(g)}
        for m in METRICS:
            d = (g[f"{m}_theirs"] - g[f"{m}_rf"]).to_numpy(float)
            d = d[np.isfinite(d)]
            row[f"{m}_theirs"] = g[f"{m}_theirs"].mean()
            row[f"{m}_rf"] = g[f"{m}_rf"].mean()
            row[f"{m}_delta"] = d.mean()
            b = rng.choice(d, (4000, len(d)), replace=True).mean(1)
            row[f"{m}_delta_lo"], row[f"{m}_delta_hi"] = np.percentile(b, [2.5, 97.5])
        for c in ("tp", "fn", "fp", "tn"):
            row[f"{c}_theirs"] = int(g[f"{c}_theirs"].sum())
            row[f"{c}_rf"] = int(g[f"{c}_rf"].sum())
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "wichka_phase2_paired.csv", index=False)
    show = ["split", "folds", "auroc_theirs", "auroc_rf", "auroc_delta", "auroc_delta_lo",
            "auroc_delta_hi", "pr_auc_theirs", "pr_auc_rf", "pr_auc_delta"]
    print(out[show].round(3).to_string(index=False))
    print("\nconfusion matrices summed over folds (theirs | rf):")
    for _, r in out.iterrows():
        print(f"  {r.split:14s} tp {r.tp_theirs:4d}|{r.tp_rf:<4d} fn {r.fn_theirs:4d}|{r.fn_rf:<4d}"
              f" fp {r.fp_theirs:4d}|{r.fp_rf:<4d} tn {r.tn_theirs:4d}|{r.tn_rf:<4d}")
    print("\nwrote results/wichka_phase2_paired.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="all", choices=["B", "C", "all", "summarise"])
    ap.add_argument("--limit", type=int, default=None, help="folds per split, for a smoke run")
    a = ap.parse_args()
    if a.arm == "summarise":
        return paired()
    if a.arm in ("B", "all"):
        summarise("arm B (their labels, our splits)", arm_b(a.limit), ["split", "selection"])
    if a.arm in ("C", "all"):
        c, r = arm_c(a.limit)
        summarise("arm C (our labels, committed folds) -- their pipeline", c, ["split"])
        summarise("arm C -- our random forest, same folds", r, ["split"])
        paired()


if __name__ == "__main__":
    main()
