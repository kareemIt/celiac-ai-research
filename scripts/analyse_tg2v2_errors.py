"""Where the corrected sweep's false positives and false negatives fall, by provenance group.

The label correction admits 89 PubChem-only molecules whose IC50 record carries a blank activity
qualifier, and flips 8 molecules from inactive to active. Those 97 molecules are the ones the
correction is responsible for, so the question this script answers is whether the models get them
wrong more often than the 623 molecules that were already there under the old policy.

Only the `scaffold` protocol is analysed. The publication arms keep only molecules with a ChEMBL
document, none of the 97 has one, and their folds are byte-identical under either policy
(scripts/compare_label_policy_sweep.py), so they contain no corrected molecule to analyse.

Groups:
  new        in the 720-molecule set and not in the 631-molecule set
  flipped    in both, label changed by the correction (all 0 -> 1 here)
  carried    in both with an unchanged label -- the comparison baseline

A molecule appears in exactly one test fold per seed, so an error rate per group is a mean over
(molecule, seed) pairs. The interval is a bootstrap over the 20 seeds, not over molecules, because
molecules within a seed share a model. Decision threshold 0.5, which is what a "would you test this
compound" decision uses; the ranking metrics in scripts/analyse_tg2v2.py are threshold-free.

Output: results/tg2v2_errors.csv (per model and group) and results/tg2v2_error_molecules.csv
(the corrected molecules every entrant got wrong, which is the chemistry worth looking at).
Usage: python scripts/analyse_tg2v2_errors.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from export_splits import dataset  # noqa: E402

PREDS = ROOT / "results" / "sota_preds_tg2v2.csv"
THRESHOLD = 0.5
BOOT, SEED = 4000, 0


def groups():
    """Each molecule of the corrected set tagged new, flipped or carried."""
    old, new = dataset("drop"), dataset("exact")
    before = old.set_index("smiles").y
    tag = {}
    for s, y in zip(new.smiles, new.y):
        if s not in before.index:
            tag[s] = "new"
        else:
            tag[s] = "flipped" if before[s] != y else "carried"
    return pd.Series(tag, name="group")


def boot_ci(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    b = rng.choice(x, (BOOT, len(x)), replace=True).mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def main():
    if not PREDS.exists():
        raise SystemExit(f"{PREDS} does not exist yet; run the tg2v2 sweep first")
    g = groups()
    pr = pd.read_csv(PREDS)
    pr = pr[pr.split == "scaffold"].copy()
    pr["group"] = pr.smiles.map(g)
    missing = int(pr.group.isna().sum())
    if missing:
        raise SystemExit(f"{missing} predicted molecules are not in the corrected dataset")

    pr["yhat"] = (pr.p >= THRESHOLD).astype(int)
    pr["wrong"] = pr.yhat != pr.y
    pr["fp"] = (pr.yhat == 1) & (pr.y == 0)
    pr["fn"] = (pr.yhat == 0) & (pr.y == 1)
    rng = np.random.default_rng(SEED)

    print("molecules by group (whole dataset):")
    print(g.value_counts().to_string())
    print("\nactive fraction and test appearances per group, scaffold protocol:")
    print(pr.groupby("group").agg(molecules=("smiles", "nunique"), test_rows=("smiles", "size"),
                                  active_frac=("y", "mean")).round(3).to_string())

    rows = []
    for (model, group), d in pr.groupby(["model", "group"]):
        per_seed = d.groupby("seed").wrong.mean()
        lo, hi = boot_ci(per_seed, rng)
        rows.append({"model": model, "group": group, "molecules": d.smiles.nunique(),
                     "rows": len(d), "error_rate": d.wrong.mean(), "lo": lo, "hi": hi,
                     "fp": int(d.fp.sum()), "fn": int(d.fn.sum()),
                     "fn_rate": d.fn.sum() / max(1, int((d.y == 1).sum())),
                     "fp_rate": d.fp.sum() / max(1, int((d.y == 0).sum()))})
    out = pd.DataFrame(rows)
    # Per-seed difference against the carried molecules, paired on the seed: same model, same fit.
    carried = pr[pr.group == "carried"].groupby(["model", "seed"]).wrong.mean()
    for grp in ("new", "flipped"):
        sub = pr[pr.group == grp].groupby(["model", "seed"]).wrong.mean()
        for model in out.model.unique():
            both = pd.concat([sub.get(model), carried.get(model)], axis=1, join="inner")
            if both.empty:
                continue
            diff = (both.iloc[:, 0] - both.iloc[:, 1]).to_numpy()
            lo, hi = boot_ci(diff, rng)
            i = out.index[(out.model == model) & (out.group == grp)]
            out.loc[i, ["vs_carried", "vs_carried_lo", "vs_carried_hi"]] = diff.mean(), lo, hi
    out = out.sort_values(["group", "error_rate"])
    out.to_csv(ROOT / "results" / "tg2v2_errors.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    for grp, d in out.groupby("group"):
        print(f"\n--- {grp}: error rate at p >= {THRESHOLD}, interval bootstrapped over seeds ---")
        cols = ["model", "molecules", "rows", "error_rate", "lo", "hi", "fp", "fn", "fp_rate",
                "fn_rate"] + (["vs_carried", "vs_carried_lo", "vs_carried_hi"]
                              if grp != "carried" else [])
        print(d[cols].round(3).to_string(index=False))

    # Molecules in the corrected groups that every entrant gets wrong on every fold they appear in.
    corr = pr[pr.group != "carried"]
    per_mol = corr.groupby(["smiles", "group", "y"]).wrong.agg(["mean", "size"]).reset_index()
    always = per_mol[per_mol["mean"] == 1.0].sort_values(["group", "y"])
    always.to_csv(ROOT / "results" / "tg2v2_error_molecules.csv", index=False)
    print(f"\ncorrected molecules every entrant gets wrong on every appearance: {len(always)} of "
          f"{per_mol.smiles.nunique()}")
    print(always.groupby(["group", "y"]).size().rename("molecules").to_string())
    print("\nwrote results/tg2v2_errors.csv and results/tg2v2_error_molecules.csv")


if __name__ == "__main__":
    main()
