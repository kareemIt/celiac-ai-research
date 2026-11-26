"""Can the frozen models rank the patent's inhibitors by potency? A quantitative held-out test.

The patent set is **all active**: every one of the 30 Table 23 compounds has a TG2 IC50 below the
1 uM cut (8-751 nM). So binary AUROC is undefined -- there is one class -- and a binary enrichment
factor cannot show enrichment over random selection, because random selection is already 100%
correct. Neither is computed here, and neither should be quoted from this dataset.

What the set *does* have is **1.97 log units of dynamic range** across 30 compounds from one
publication, in one assay, on one chemotype. That makes it a rank-ordering test, which is the
question a screening campaign actually asks: given compounds we have never seen, can the model put
the strong ones near the top?

**What is frozen, and when.** The models are fitted on the master IC50 set with every patent-family
constitution removed, with fixed hyperparameters and a fixed seed, *before* any patent value is
read. Nothing about the patent informs training, calibration or model choice; the leakage check is
an assertion, and it is cross-checked at the level of the constitution, not the structure.

**Absolute errors are reported but must be read with care.** The patent measures TG2 by
biotin-cadaverine incorporation into dimethylcasein over 90 minutes; the training set is
overwhelmingly `fluor_transamidation`. For an irreversible inhibitor the apparent IC50 falls as the
assay lengthens, so a systematic offset between the two families is expected and is not model
error. A rank correlation is invariant to any monotone recalibration of that offset; an RMSE is
not. The offset is therefore reported separately, and the conclusions rest on the ranks.

Baselines, because a correlation without one means nothing: a **nearest-neighbour** predictor
(copy the potency of the most similar training molecule) and the **random-ranking** distribution
over 10,000 permutations.

Writes results/patent_ranking_predictions.csv, results/patent_ranking_metrics.csv and
results/patent_ranking_pairs.csv.

Usage: python scripts/evaluate_patent_ranking.py
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rdkit import DataStructs  # noqa: E402
from scipy.stats import kendalltau, spearmanr  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

from src.data import chem, identity  # noqa: E402

LABELS = "data/discovery/processed/tg2_master_labels.csv"
RECOVERED = "results/patent_ocsr_recovered.csv"
OPSIN = "data/discovery/processed/opsin_resolved.csv"
TABLES = "data/discovery/raw/patents/WO2025008627A1_tables.csv"
DESCRIPTOR = "atom_pair_2048"          # the only descriptor whose domain gate Stage D3 supported
XGB = dict(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
           colsample_bytree=0.5, tree_method="hist", n_jobs=-1)
SEED = 0


def patent_set():
    """The patent compounds with a structure and a measured TG2 IC50, from both routes.

    Ex-1 was resolved from the patent's own systematic name and has no admitted drawing, so it is
    taken from the OPSIN table; everything else comes from the recovery. A compound admitted via a
    human reading of the drawing carries that in `structure_source`.
    """
    rows = []
    d = pd.read_csv(RECOVERED)
    for _, r in d[d.admitted].iterrows():
        smi = r.admitted_smiles if isinstance(r.get("admitted_smiles"), str) else r.recognised_smiles
        rows.append({"label": r.label, "smiles": smi,
                     "structure_source": r.get("structure_source", "decimer"),
                     "corroborated": r.get("opsin_check") == "match"})
    have = {r["label"] for r in rows}
    if os.path.exists(OPSIN):
        o = pd.read_csv(OPSIN)
        for _, r in o[o.validated.astype(str).eq("True")].iterrows():
            if str(r.label) not in have:
                rows.append({"label": str(r.label), "smiles": r.opsin_smiles,
                             "structure_source": "opsin name", "corroborated": True})
    p = pd.DataFrame(rows)
    t = pd.read_csv(TABLES)
    ic = t[(t.endpoint == "IC50") & (t.target == "TG2")][["compound", "value_nM"]]
    p = p.merge(ic.rename(columns={"compound": "label"}), on="label", how="inner")
    p["y_true"] = np.log10(p.value_nM)
    p["smiles"] = p.smiles.map(chem.canonical)
    p = p.dropna(subset=["smiles"])
    p["constitution_id"] = [identity.identify(s)["constitution"] for s in p.smiles]
    return chem.canonical_order(p, by="smiles").reset_index(drop=True)


def training_set(patent):
    """The master IC50 regression set with every patent constitution removed.

    Removal is by constitution rather than by structure, so a stereoisomer or a stereo-free record
    of a patent compound cannot slip in. With these compounds the expected overlap is zero -- they
    are new disclosures -- and the assertion says so out loud rather than assuming it.
    """
    d = pd.read_csv(LABELS, low_memory=False)
    d = d[(d.endpoint == "IC50") & d.eligible_regression & d.log10_value_nM.notna()].copy()
    d["smiles"] = d.smiles.map(chem.canonical)
    d = d.dropna(subset=["smiles"])
    before = len(d)
    bad = set(patent.constitution_id)
    d = d[~d.constitution_id.isin(bad)]
    dropped = before - len(d)
    return chem.canonical_order(d, by="smiles").reset_index(drop=True), dropped


def nn_baseline(train_smiles, train_y, test_smiles, descriptor):
    """Copy the measured potency of the most similar training molecule, and report that similarity.

    This is the baseline a model has to beat to have earned anything: it uses no learning at all,
    only the similarity principle, and on congeneric series it is often very hard to beat.
    """
    tr = chem.bitvects(train_smiles, descriptor)
    keep = [i for i, b in enumerate(tr) if b is not None]
    tr_fp = [tr[i] for i in keep]
    y = np.asarray(train_y)[keep]
    preds, sims = [], []
    for b in chem.bitvects(test_smiles, descriptor):
        if b is None or not tr_fp:
            preds.append(np.nan); sims.append(np.nan); continue
        s = np.asarray(DataStructs.BulkTanimotoSimilarity(b, tr_fp))
        j = int(np.argmax(s))
        preds.append(float(y[j])); sims.append(float(s[j]))
    return np.asarray(preds), np.asarray(sims)


def random_ranking_null(y_true, n_perm, seed=SEED):
    """The distribution of Spearman under random ranking, and the one-sided p-value threshold."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    draws = np.array([spearmanr(y, rng.permutation(y))[0] for _ in range(n_perm)])
    return draws


def top_k_recovery(y_true, pred, ks=(3, 5, 10)):
    """Of the k most potent compounds actually measured, how many appear in the model's top k?

    Potency is lower IC50, so both orderings are ascending. This is the quantity a chemist cares
    about -- 'if I buy the ten the model likes, how many of the real top ten do I get' -- and it is
    defined on an all-active set, which precision at k against a class prior is not.
    """
    y_true, pred = np.asarray(y_true), np.asarray(pred)
    out = {}
    for k in ks:
        if len(y_true) < k:
            out[f"top{k}_recovery"] = np.nan
            continue
        best = set(np.argsort(y_true, kind="stable")[:k])
        got = set(np.argsort(pred, kind="stable")[:k])
        out[f"top{k}_recovery"] = len(best & got) / k
    return out


def pairwise_accuracy(y_true, pred, smiles, descriptor, sim_cut):
    """Does the model order two *close analogues* correctly?

    Ranking a potent compound above an inert one from a different series is easy and is not what a
    lead-optimisation model is for. Restricting to pairs above a Tanimoto cut asks the harder
    question, which is whether the model tracks the structure-activity relationship inside a
    series. Pairs whose measured potencies differ by less than 0.3 log are skipped: they are within
    assay noise and ordering them is not a real test.
    """
    fps = chem.bitvects(smiles, descriptor)
    n = len(y_true)
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            if fps[i] is None or fps[j] is None:
                continue
            s = DataStructs.TanimotoSimilarity(fps[i], fps[j])
            if s < sim_cut:
                continue
            d_true = y_true[i] - y_true[j]
            if abs(d_true) < 0.3:
                continue
            d_pred = pred[i] - pred[j]
            # A tie is not a wrong answer, and counting it as one slanders a predictor that
            # simply has no opinion. The nearest-neighbour baseline ties on every pair whose two
            # members share a nearest training neighbour, which here is most of them; scoring
            # those as errors put it at 0.012 and made a no-information baseline look
            # catastrophically anti-correlated. Ties are reported separately.
            tied = d_pred == 0
            rows.append({"i": i, "j": j, "similarity": s, "d_true": d_true, "d_pred": d_pred,
                         "tied": bool(tied),
                         "correct": (None if tied
                                     else bool(np.sign(d_true) == np.sign(d_pred)))})
    return pd.DataFrame(rows)


def main(n_perm, sim_cut, tol_cliff):
    os.makedirs("results", exist_ok=True)
    patent = patent_set()
    train, dropped = training_set(patent)
    assert dropped == 0, (
        f"{dropped} training rows share a constitution with the patent set -- these compounds are "
        f"supposed to be new disclosures, so this needs explaining before any number is read")
    print(f"## frozen before any patent value was read")
    print(f"  training molecules (master IC50, exact)   {len(train)}")
    print(f"  patent constitutions removed from training {dropped} (expected 0: new disclosures)")
    print(f"  patent compounds with a structure and IC50 {len(patent)}")
    print(f"  measured range {10 ** patent.y_true.min():.0f}-{10 ** patent.y_true.max():.0f} nM "
          f"= {patent.y_true.max() - patent.y_true.min():.2f} log units")
    print(f"  all active at the 1 uM cut: "
          f"{bool((patent.value_nM < 1000).all())} -- so no binary AUROC and no binary EF here")

    Xtr = chem.features(train.smiles.tolist(), DESCRIPTOR)
    ytr = train.log10_value_nM.to_numpy()
    Xte = chem.features(patent.smiles.tolist(), DESCRIPTOR)
    yte = patent.y_true.to_numpy()

    rf = RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
    xgb = XGBRegressor(**XGB, random_state=SEED).fit(Xtr, ytr)
    preds = {"rf": rf.predict(Xte), "xgb": xgb.predict(Xte)}
    preds["nn_baseline"], nn_sim = nn_baseline(train.smiles.tolist(), ytr,
                                               patent.smiles.tolist(), DESCRIPTOR)

    # Per-compound domain and uncertainty, the two axes Stage D3 identified.
    votes = np.stack([t.predict(Xte) for t in rf.estimators_])
    patent["forest_spread"] = votes.std(axis=0)
    patent["nn_similarity"] = nn_sim
    for name, p in preds.items():
        patent[f"pred_{name}"] = p

    null = random_ranking_null(yte, n_perm)
    print(f"\n## random-ranking null over {n_perm} permutations: "
          f"Spearman 95% range [{np.percentile(null, 2.5):+.3f}, {np.percentile(null, 97.5):+.3f}]")

    rows = []
    for name, p in preds.items():
        ok = ~np.isnan(p)
        rho, rho_p = spearmanr(yte[ok], p[ok])
        tau, tau_p = kendalltau(yte[ok], p[ok])
        resid = p[ok] - yte[ok]
        rows.append({
            "model": name, "n": int(ok.sum()),
            "spearman": rho, "spearman_p": rho_p, "kendall_tau": tau, "kendall_p": tau_p,
            "beats_random_95pct": bool(rho > np.percentile(null, 97.5)),
            **top_k_recovery(yte[ok], p[ok]),
            "median_offset_log": float(np.median(resid)),
            "rmse_raw": float(np.sqrt(np.mean(resid ** 2))),
            "rmse_after_median_shift": float(np.sqrt(np.mean((resid - np.median(resid)) ** 2))),
        })
    metrics = pd.DataFrame(rows)
    metrics.to_csv("results/patent_ranking_metrics.csv", index=False)
    print("\n## rank-ordering the patent compounds (no binary metric is computable here)")
    show = ["model", "n", "spearman", "kendall_tau", "beats_random_95pct",
            "top3_recovery", "top5_recovery", "top10_recovery"]
    print(metrics[show].round(3).to_string(index=False))
    print("\n## absolute error, which crosses an assay-family boundary and is reported with care")
    print(metrics[["model", "median_offset_log", "rmse_raw",
                   "rmse_after_median_shift"]].round(3).to_string(index=False))

    print(f"\n## pairwise ordering of close analogues (Tanimoto >= {sim_cut}, "
          f"measured gap >= 0.3 log)")
    allpairs = []
    for name, p in preds.items():
        if np.isnan(p).any():
            continue
        pr = pairwise_accuracy(yte, p, patent.smiles.tolist(), DESCRIPTOR, sim_cut)
        if not len(pr):
            print(f"  {name}: no qualifying pairs")
            continue
        pr["model"] = name
        allpairs.append(pr)
        decided = pr[~pr.tied]
        n_tied = int(pr.tied.sum())
        if not len(decided):
            print(f"  {name:12s} no opinion on any of the {len(pr)} pairs (all tied)")
            continue
        acc = decided.correct.mean()
        # Binomial two-sided interval against the 0.5 coin, via the normal approximation.
        se = np.sqrt(0.25 / len(decided))
        print(f"  {name:12s} {int(decided.correct.sum()):3d}/{len(decided):3d} decided pairs "
              f"correct = {acc:.3f}  (a coin would give 0.500 +/- {1.96 * se:.3f})"
              f"{f'; {n_tied} tied, no opinion' if n_tied else ''}")
    if allpairs:
        pd.concat(allpairs, ignore_index=True).to_csv("results/patent_ranking_pairs.csv",
                                                      index=False)

    print(f"\n## the activity cliff: Ex-3 against Ex-4")
    cliff = patent[patent.label.isin(["Ex-3", "Ex-4"])]
    if len(cliff) == 2:
        a = cliff[cliff.label == "Ex-3"].iloc[0]
        b = cliff[cliff.label == "Ex-4"].iloc[0]
        fa, fb = chem.bitvects([a.smiles, b.smiles], DESCRIPTOR)
        sim = DataStructs.TanimotoSimilarity(fa, fb) if fa and fb else np.nan
        print(f"  Tanimoto {sim:.3f}; measured {a.value_nM:.0f} nM vs {b.value_nM:.0f} nM "
              f"= {a.y_true - b.y_true:.2f} log, same formula, regioisomers")
        true_gap = a.y_true - b.y_true
        for name in preds:
            da = float(a[f"pred_{name}"]) - float(b[f"pred_{name}"])
            got = "direction right" if da > 0 else ("direction wrong" if da < 0 else "tied")
            # Direction alone flatters a model that calls the pair nearly identical. The fraction
            # of the real gap it reproduces is the honest number: a cliff the model flattens to
            # 2% of its true size has not been predicted, whichever way the sign points.
            frac = da / true_gap if true_gap else np.nan
            print(f"    {name:12s} predicts {da:+.3f} log against a measured {true_gap:+.2f} "
                  f"= {frac:5.1%} of the cliff  -> {got}")
    else:
        print("  one of the pair is missing from the recovered set")

    print(f"\n## where the patent sits relative to the training set")
    print(f"  atom-pair nearest-neighbour similarity: median {patent.nn_similarity.median():.3f}, "
          f"range {patent.nn_similarity.min():.3f}-{patent.nn_similarity.max():.3f}")
    inside = int((patent.nn_similarity >= 0.6).sum())
    print(f"  inside the atom-pair >= 0.6 gate: {inside} of {len(patent)}")
    print(f"  forest vote spread: median {patent.forest_spread.median():.3f}")
    for col, lab in (("nn_similarity", "similarity"), ("forest_spread", "uncertainty")):
        err = np.abs(patent.pred_rf - patent.y_true)
        r, pv = spearmanr(patent[col], err)
        print(f"  Spearman({lab}, |RF error|) = {r:+.3f} (p={pv:.3f})")
    patent.to_csv("results/patent_ranking_predictions.csv", index=False)
    print("\nwrote results/patent_ranking_{predictions,metrics,pairs}.csv")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--sim-cut", type=float, default=0.6,
                    help="Tanimoto floor for a pair to count as close analogues")
    ap.add_argument("--tol-cliff", type=float, default=0.3)
    a = ap.parse_args()
    sys.exit(main(a.n_perm, a.sim_cut, a.tol_cliff))
