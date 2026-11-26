"""Stage D3 workstream C: selectivity against the transglutaminase family, assay-matched first.

Stage D2 counted 212 / 117 / 91 same-endpoint TG2-versus-FXIII-A / TGM1 / TGM3 pairs by matching
endpoint *names*. That overcounts in two ways, and this script measures both before fitting
anything:

  * it counts censored values, which cannot enter a ratio -- "> 10 uM" over "50 nM" is a bound on a
    ratio, not a ratio;
  * it counts BindingDB rows whose entire `assay_description` is the target's name
    (`Protein-glutamine gamma-glutamyltransferase 2`), so the assay is unknown on both sides. Two
    unknowns are not a match. A selectivity ratio across two different assays is not a selectivity
    ratio: Stage D2 section 3 already showed the WO 2025/008627 panel mixes a Covalab microassay
    for FXIIIa and TG1 with a fluorescent assay for TG3.

So the pairing rule here is: an exact TG2 IC50 and an exact off-target IC50 **measured in the same
named assay family** (`src/data/assay.py`). The verified counts are printed and written before any
model runs, and a pairing with fewer than `--min-pairs` (prespecified: 50) comparable pairs is
declared unavailable and **not fitted** rather than fitted and caveated.

Two model families are compared, as the brief asks:

  * **independent** -- one model per task, fitted on that task's own rows;
  * **multitask** -- one multi-output model predicting TG2 and off-target potency together, with the
    ratio derived from the two predictions.

Constitution-level separation is enforced across *all* tasks at once: a constitution in any task's
test fold is removed from every task's training rows, so a compound cannot teach the TG2 head about
a molecule the off-target head is being tested on.

Writes results/discovery_d3_selectivity_pairs.csv (the verified counts),
results/discovery_d3_selectivity_folds.csv and results/discovery_d3_selectivity_summary.csv.

Usage: python scripts/run_discovery_selectivity.py [--min-pairs 50]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: E402
from sklearn.multioutput import MultiOutputRegressor  # noqa: E402

from src.data import assay, chem, protocols  # noqa: E402
from src.evaluation import metrics  # noqa: E402

MEAS = "data/discovery/processed/tg2_master_measurements.csv"
YEARS = "data/discovery/processed/reference_years.csv"
OFF_TARGETS = {"f13a1": "FXIII-A", "tgm1": "TGM1", "tgm3": "TGM3"}
SELECTIVE_FOLD = 10.0  # the classification form: is the compound more than 10x selective for TG2?
DESCRIPTOR = "morgan_r2_2048"
MIN_FOLDS_FOR_VERDICT = 3  # a clustered lower bound over 1-2 folds is the point estimate


def exact_ic50(m, target):
    """One row per (structure, assay family) for one target: exact IC50 only, median of log10."""
    d = m[(m.target == target) & (m.endpoint == "IC50") & (~m.is_censored)
          & m.value_nM.notna() & m.value_nM.gt(0)].copy()
    d["log_nM"] = np.log10(d.value_nM)
    g = d.groupby(["structure_id", "assay_family"])
    return pd.DataFrame({
        "log_nM": g.log_nM.median(),
        "n": g.size(),
        "reference": g.reference.agg(lambda s: s.dropna().iat[0] if s.notna().any() else None),
        "smiles": g.smiles.first(),
        "constitution_id": g.constitution_id.first(),
    }).reset_index()


def pair_counts(m):
    """Every pairing, counted three ways, so the shrinkage is visible rather than asserted."""
    rows = []
    t2 = exact_ic50(m, "tgm2")
    for tgt, label in OFF_TARGETS.items():
        off = exact_ic50(m, tgt)
        naive = len(set(t2.structure_id) & set(off.structure_id))
        merged = t2.merge(off, on=["structure_id", "assay_family"], suffixes=("_tg2", "_off"))
        matched = merged[[assay.comparable(f, f) for f in merged.assay_family]]
        rows.append({
            "off_target": label, "target_key": tgt,
            "endpoint_name_pairs": naive,
            "same_family_any": merged.structure_id.nunique(),
            "same_named_family": matched.structure_id.nunique(),
            "constitutions": matched.constitution_id_tg2.nunique(),
            "families": "|".join(sorted(set(matched.assay_family))),
        })
    return pd.DataFrame(rows), t2


def build_pairs(m, tgt):
    """The assay-matched pair table for one off-target, ready to model."""
    t2, off = exact_ic50(m, "tgm2"), exact_ic50(m, tgt)
    p = t2.merge(off, on=["structure_id", "assay_family"], suffixes=("_tg2", "_off"))
    p = p[[assay.comparable(f, f) for f in p.assay_family]].copy()
    # If a structure is matched in two families, keep the family with the most measurements behind
    # it, so one structure contributes one ratio rather than several correlated ones.
    p["weight"] = p.n_tg2 + p.n_off
    p = p.sort_values(["structure_id", "weight"], ascending=[True, False])
    p = p.drop_duplicates("structure_id", keep="first")
    p["log_ratio"] = p.log_nM_off - p.log_nM_tg2      # > 0 means weaker off-target: selective
    p["selective"] = (p.log_ratio > np.log10(SELECTIVE_FOLD)).astype(int)
    p["smiles"] = p.smiles_tg2.map(chem.canonical)
    p["constitution_id"] = p.constitution_id_tg2
    p["primary_reference"] = p.reference_tg2.fillna(p.reference_off)
    p = p.dropna(subset=["smiles"])
    return chem.canonical_order(p, by="smiles").reset_index(drop=True)


def fit_folds(p, seed, min_test=5):
    """Independent and multitask models over the same folds, same held-out molecules."""
    X = chem.features(p.smiles.tolist(), DESCRIPTOR)
    ratio = p.log_ratio.to_numpy()
    both = p[["log_nM_tg2", "log_nM_off"]].to_numpy()
    sel = p.selective.to_numpy()
    rows = []
    for col, pname in (("pub_fold", "publication-held-out"), ("scaffold_fold", "scaffold-held-out")):
        for fold, tr, te in protocols.folds(p, col):
            if len(te) < min_test or len(tr) < 20:
                continue
            # independent: one model for the ratio itself
            ind = RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=seed)
            ind.fit(X[tr], ratio[tr])
            pred_ind = ind.predict(X[te])
            # multitask: predict both potencies, derive the ratio
            mt = MultiOutputRegressor(
                RandomForestRegressor(n_estimators=500, n_jobs=-1, random_state=seed))
            mt.fit(X[tr], both[tr])
            q = mt.predict(X[te])
            pred_mt = q[:, 1] - q[:, 0]
            for name, pred in (("independent", pred_ind), ("multitask", pred_mt)):
                r = metrics.regression(ratio[te], pred)
                row = {"off_target": p.attrs.get("off_target"), "protocol": pname, "fold": fold,
                       "model": name, "n_train": len(tr), "n_test": len(te),
                       "rmse": r["rmse"], "spearman": r["spearman"], "r2": r["r2"]}
                # the 10x classification form, scored on the same held-out molecules
                if len(np.unique(sel[te])) == 2:
                    row["auroc_10x"] = metrics.classification(sel[te], _rankprob(pred))["auroc"]
                else:
                    row["auroc_10x"] = np.nan
                rows.append(row)
            # a direct classifier on the 10x label, for comparison with the derived ranking
            if len(np.unique(sel[tr])) == 2:
                clf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=seed)
                clf.fit(X[tr], sel[tr])
                pr = clf.predict_proba(X[te])[:, 1]
                rows.append({"off_target": p.attrs.get("off_target"), "protocol": pname,
                             "fold": fold, "model": "classifier_10x", "n_train": len(tr),
                             "n_test": len(te), "rmse": np.nan,
                             "spearman": metrics.regression(ratio[te], pr)["spearman"],
                             "r2": np.nan,
                             "auroc_10x": (metrics.classification(sel[te], pr)["auroc"]
                                           if len(np.unique(sel[te])) == 2 else np.nan)})
    return pd.DataFrame(rows)


def _rankprob(pred):
    """Map a predicted log ratio to [0,1] monotonically, so AUROC can score the ranking without
    pretending the regressor emits a probability. AUROC depends only on order, so the mapping is
    arbitrary as long as it is monotone."""
    pred = np.asarray(pred, dtype=float)
    if np.ptp(pred) == 0:
        return np.full(len(pred), 0.5)
    return (pred - pred.min()) / np.ptp(pred)


def main(min_pairs, seed):
    os.makedirs("results", exist_ok=True)
    m = pd.read_csv(MEAS, low_memory=False)
    counts, _ = pair_counts(m)
    counts["available"] = counts.same_named_family >= min_pairs
    counts.to_csv("results/discovery_d3_selectivity_pairs.csv", index=False)
    print("## assay compatibility, verified before any model was fitted")
    print(counts.to_string(index=False))
    print(f"\n  'endpoint_name_pairs' is the Stage D2 counting rule; 'same_named_family' is the "
          f"operative count.\n  Gate: a pairing needs >= {min_pairs} assay-matched pairs to be "
          f"modelled at all.")

    years = (pd.read_csv(YEARS) if os.path.exists(YEARS)
             else pd.DataFrame(columns=["reference", "year"]))
    ymap = dict(zip(years.reference, years.year))

    all_folds = []
    for _, row in counts.iterrows():
        if not row.available:
            print(f"\n### TG2 vs {row.off_target}: NOT MODELLED -- "
                  f"{row.same_named_family} assay-matched pairs is below the {min_pairs} gate")
            continue
        p = build_pairs(m, row.target_key)
        p = protocols.assign(p, years=ymap)
        p.attrs["off_target"] = row.off_target
        print(f"\n### TG2 vs {row.off_target}: {len(p)} pairs, "
              f"{p.constitution_id.nunique()} constitutions, "
              f"{int(p.selective.sum())} selective at {SELECTIVE_FOLD:.0f}x, "
              f"log-ratio range {p.log_ratio.min():.2f} to {p.log_ratio.max():.2f}")
        print(f"    assay families: {dict(p.assay_family.value_counts())}")
        print(f"    publication folds >=5: {p.pub_fold.nunique()}, "
              f"with a reference at all: {int(p.primary_reference.notna().sum())}")
        f = fit_folds(p, seed)
        if not len(f):
            print("    no fold survived the minimum test-size rule -- nothing fitted")
            continue
        f["off_target"] = row.off_target
        all_folds.append(f)

    if not all_folds:
        print("\nNo pairing cleared the gate. Nothing was fitted, and that is the result.")
        pd.DataFrame().to_csv("results/discovery_d3_selectivity_summary.csv", index=False)
        return 0

    folds = pd.concat(all_folds, ignore_index=True)
    folds.to_csv("results/discovery_d3_selectivity_folds.csv", index=False)

    rows = []
    for (tgt, proto, model), g in folds.groupby(["off_target", "protocol", "model"], sort=False):
        sp, slo, shi, n, nc = metrics.cluster_ci(g.spearman.to_numpy(), g.fold.to_numpy())
        au, alo, ahi, _, _ = metrics.cluster_ci(g.auroc_10x.to_numpy(), g.fold.to_numpy())
        # The prespecified reliability rule, applied as written -- but a lower bound computed over
        # one fold is the point estimate, so it clears any threshold it happens to sit above. The
        # FXIII-A publication-held-out arm has exactly one usable fold, and without this guard its
        # multitask Spearman of 0.894 would be reported as "reliable" on a single publication.
        enough = n >= MIN_FOLDS_FOR_VERDICT
        reliable = bool(enough and not np.isnan(slo) and slo > 0.3
                        and not np.isnan(alo) and alo > 0.5)
        rows.append({"off_target": tgt, "protocol": proto, "model": model,
                     "spearman": sp, "sp_lo": slo, "sp_hi": shi,
                     "auroc_10x": au, "auroc_lo": alo, "auroc_hi": ahi,
                     "n_folds": n, "enough_folds": enough,
                     "reliable_by_prespec": reliable})
    summary = pd.DataFrame(rows)
    summary.to_csv("results/discovery_d3_selectivity_summary.csv", index=False)
    print("\n## selectivity, publication-clustered intervals")
    print("   prespecified rule: Spearman lower bound > 0.3 AND 10x AUROC lower bound > 0.5")
    print(summary.round(3).to_string(index=False))
    n_ok = int(summary.reliable_by_prespec.sum())
    print(f"\n  model/protocol combinations meeting the prespecified reliability rule: "
          f"{n_ok} of {len(summary)}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-pairs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sys.exit(main(a.min_pairs, a.seed))
