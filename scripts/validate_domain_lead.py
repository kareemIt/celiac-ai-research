"""Do atom-pair similarity and forest disagreement *jointly* mark the predictions worth trusting?

Stage D3 left one lead. Similarity to the training set tracked ranking under atom pairs, and the
forest's own vote spread tracked its error (rho +0.431 [+0.173, +0.702]). Neither was decisive
alone. This asks whether the two together carve out a stratum where the model is reliable, and at
what cost in coverage.

**This is exploratory, and the reason has to be stated before any number.** The 0.6 atom-pair
threshold was *chosen* using these same publication-held-out results in Stage D3 section 7. Testing
it again here cannot confirm it -- the data that selected a threshold cannot also validate it. What
this script produces is a description of the stratum, useful for designing a screen and worthless
as evidence that the stratum generalises. The threshold is therefore held fixed at 0.6 and not
re-tuned, so the description is at least not optimised twice.

The one genuinely independent test available is the patent set
(`scripts/evaluate_patent_ranking.py`), which the models never saw and whose threshold was never
fitted. It is reported alongside, and it disagrees.

The per-molecule predictions are regenerated under the frozen Stage D3 configuration -- same model,
same descriptor, same seed, same publication folds -- because D3 saved per-fold metrics rather than
per-molecule scores, and a joint two-axis analysis needs the molecules. Nothing is re-tuned.

Writes results/domain_lead_molecules.csv and results/domain_lead_strata.csv.

Usage: python scripts/validate_domain_lead.py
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

DESCRIPTOR = "atom_pair_2048"
SIM_CUT = 0.6          # fixed, not re-tuned: Stage D3 section 7.1 selected it on this same data
SEED = 0
TOP_FRAC = 0.2


def per_molecule(d, seed=SEED):
    """Publication-held-out predictions, with each molecule's similarity and the forest's spread."""
    X, y = chem.features(d.smiles.tolist(), DESCRIPTOR), d.y.to_numpy().astype(int)
    rows = []
    for fold, tr, te in protocols.folds(d, "pub_fold"):
        if len(te) < 5 or len(tr) < 20 or len(np.unique(y[tr])) < 2:
            continue
        m = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed).fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        votes = np.stack([t.predict_proba(X[te])[:, 1] for t in m.estimators_])
        spread = votes.std(axis=0)
        tr_fp = [b for b in chem.bitvects(d.loc[tr, "smiles"].tolist(), DESCRIPTOR) if b is not None]
        sims = []
        for b in chem.bitvects(d.loc[te, "smiles"].tolist(), DESCRIPTOR):
            sims.append(max(DataStructs.BulkTanimotoSimilarity(b, tr_fp))
                        if b is not None and tr_fp else np.nan)
        rows.append(pd.DataFrame({
            "fold": fold, "structure_id": d.loc[te, "structure_id"].to_numpy(),
            "y": y[te], "pred": p, "similarity": sims, "spread": spread,
            "abs_error": np.abs(p - y[te]), "n_train": len(tr)}))
    return pd.concat(rows, ignore_index=True)


def stratum_metrics(g, label):
    """Ranking and precision inside one stratum, pooled per fold then clustered by publication."""
    per_fold = []
    for fold, f in g.groupby("fold"):
        if len(f) < 5:
            continue
        yy, pp = f.y.to_numpy(), f.pred.to_numpy()
        base = yy.mean()
        k = max(1, int(np.floor(len(f) * TOP_FRAC)))
        top = yy[np.argsort(-pp, kind="stable")][:k]
        per_fold.append({
            "fold": fold, "n": len(f),
            "auroc": (metrics.classification(yy, pp)["auroc"]
                      if len(np.unique(yy)) == 2 else np.nan),
            "precision_top": float(top.mean()),
            "base_rate": float(base),
            "enrichment": float(top.mean() / base) if base > 0 else np.nan,
            "mean_abs_error": float(f.abs_error.mean()),
        })
    if not per_fold:
        return None
    pf = pd.DataFrame(per_fold)
    out = {"stratum": label, "molecules": int(g.shape[0]), "folds": len(pf)}
    for col in ("auroc", "precision_top", "enrichment", "base_rate", "mean_abs_error"):
        point, lo, hi, n, _ = metrics.cluster_ci(pf[col].to_numpy(), pf.fold.to_numpy())
        out[col] = point
        out[f"{col}_lo"], out[f"{col}_hi"] = lo, hi
    return out


def main(seed):
    os.makedirs("results", exist_ok=True)
    d = load("IC50", "classification")
    mol = per_molecule(d, seed)
    mol.to_csv("results/domain_lead_molecules.csv", index=False)
    total = len(mol)
    spread_cut = float(mol.spread.median())
    print(f"## {total} held-out molecule predictions over {mol.fold.nunique()} publication folds")
    print(f"   atom-pair gate fixed at {SIM_CUT} (selected on this same data in Stage D3 -- "
          f"exploratory, not a confirmation)")
    print(f"   forest-spread split at its median, {spread_cut:.3f}")

    mol["in_domain"] = mol.similarity >= SIM_CUT
    mol["confident"] = mol.spread <= spread_cut
    strata = [
        ("everything", mol),
        (f"similarity >= {SIM_CUT}", mol[mol.in_domain]),
        (f"similarity < {SIM_CUT}", mol[~mol.in_domain]),
        ("spread <= median", mol[mol.confident]),
        ("spread > median", mol[~mol.confident]),
        (f"BOTH: sim >= {SIM_CUT} and spread <= median", mol[mol.in_domain & mol.confident]),
        ("neither", mol[~mol.in_domain & ~mol.confident]),
    ]
    rows = [r for r in (stratum_metrics(g, lab) for lab, g in strata) if r]
    t = pd.DataFrame(rows)
    t["coverage"] = t.molecules / total
    t.to_csv("results/domain_lead_strata.csv", index=False)

    print("\n## ranking inside each stratum, publication-clustered")
    show = t[["stratum", "molecules", "coverage", "folds", "auroc", "auroc_lo", "auroc_hi",
              "precision_top", "base_rate", "enrichment", "enrichment_lo", "enrichment_hi"]]
    print(show.round(3).to_string(index=False))

    both = t[t.stratum.str.startswith("BOTH")]
    allr = t[t.stratum == "everything"]
    if len(both) and len(allr):
        b, a = both.iloc[0], allr.iloc[0]
        print(f"\n## what the joint gate buys, and what it costs")
        print(f"  coverage          {b.coverage:.1%} of held-out molecules "
              f"({int(b.molecules)} of {total})")
        print(f"  AUROC             {b.auroc:.3f} [{b.auroc_lo:.3f}, {b.auroc_hi:.3f}]  "
              f"against {a.auroc:.3f} [{a.auroc_lo:.3f}, {a.auroc_hi:.3f}] over everything")
        print(f"  enrichment        {b.enrichment:.3f} [{b.enrichment_lo:.3f}, "
              f"{b.enrichment_hi:.3f}]  against {a.enrichment:.3f} overall")
        print(f"  mean abs error    {b.mean_abs_error:.3f} against {a.mean_abs_error:.3f}")
        gain = (not np.isnan(b.auroc_lo)) and b.auroc_lo > a.auroc
        print(f"  does the gate's AUROC lower bound clear the ungated mean? {gain}")

    print("\n## how the two axes relate (they may be measuring the same thing)")
    from scipy.stats import spearmanr
    r, p = spearmanr(mol.similarity, mol.spread)
    print(f"  Spearman(similarity, spread) = {r:+.3f} (p={p:.2g}) over {len(mol)} molecules")
    print(f"  of molecules inside the similarity gate, {mol[mol.in_domain].confident.mean():.1%} "
          f"are also low-spread; outside it, {mol[~mol.in_domain].confident.mean():.1%} are")
    for name, col in (("similarity", "similarity"), ("spread", "spread")):
        per_fold = [spearmanr(f[col], f.abs_error)[0] for _, f in mol.groupby("fold")
                    if len(f) >= 8 and f[col].nunique() > 1]
        pt, lo, hi, n, _ = metrics.cluster_ci(np.array(per_fold),
                                              np.arange(len(per_fold)).astype(str))
        print(f"  Spearman({name}, |error|) per fold: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] "
              f"over {n} folds")

    print("\n## the independent check, which the threshold was not fitted on")
    pr = "results/patent_ranking_predictions.csv"
    if os.path.exists(pr):
        p30 = pd.read_csv(pr)
        inside = int((p30.nn_similarity >= SIM_CUT).sum())
        print(f"  patent compounds inside the same gate: {inside} of {len(p30)} "
              f"(median similarity {p30.nn_similarity.median():.3f})")
        print(f"  and on that set the models did not rank better than random "
              f"(see results/patent_ranking_metrics.csv)")
        print(f"  so the gate is described here, not validated: the one set it was never fitted "
              f"on does not support it")
    else:
        print("  patent evaluation has not been run")
    print("\nwrote results/domain_lead_molecules.csv and results/domain_lead_strata.csv")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    sys.exit(main(a.seed))
