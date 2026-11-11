"""The TG2 sweep under the old label policy against the corrected one.

v1 is `results/sota_tg2.csv`, the committed sweep on the 631-molecule set. v2 is
`results/sota_tg2v2.csv`, the same protocols and the same entrants on the 720-molecule set the
corrected blank-qualifier policy gives (docs/label_policy_fix_2026-11-11.md).

**These are not paired comparisons and the script does not pretend otherwise.** The two sweeps score
different molecule sets: v2 adds 89 molecules and flips 8 labels, and its folds are a fresh
scaffold and publication partition of a larger set, so fold 3 of v1 and fold 3 of v2 hold different
molecules. What can be read off is whether a conclusion survives the dataset correction -- the
ranking of entrants, and whether the random forest still wins -- not a per-fold difference. The
interval printed for each arm is a bootstrap over that arm's folds within each sweep, so the two
intervals overlapping is the relevant test rather than a difference-of-means interval.

Two of the three protocols are not label-policy comparisons at all: `unchanged_protocols` detects
that the correction leaves the publication arms byte-identical, and the comparison then says so
instead of attributing their differences to the policy.

Output: results/label_policy_sweep_comparison.csv
Usage: python scripts/compare_label_policy_sweep.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V1, V2 = ROOT / "results" / "sota_tg2.csv", ROOT / "results" / "sota_tg2v2.csv"
S1, S2 = ROOT / "results" / "splits_tg2.csv", ROOT / "results" / "splits_tg2v2.csv"
BOOT, SEED = 4000, 0


def unchanged_protocols():
    """Protocols whose folds the label correction did not touch at all.

    The corrected policy admits 89 PubChem-only molecules and flips 8 labels, but none of those
    molecules carries a ChEMBL document, so the publication arms -- which keep only molecules from
    papers contributing >= MIN_PER_PAPER -- are built from exactly the same 444 molecules, with the
    same labels and the same fold assignment, under either policy. For those protocols v2 is a
    re-run of v1 on identical input, so a v1-v2 difference measures run-to-run nondeterminism and
    says nothing about the label policy. Reporting it as a policy effect would be wrong, so the
    protocols are detected here rather than assumed.
    """
    a, b = (pd.read_csv(p, low_memory=False) for p in (S1, S2))
    same = set()
    for kind, ga in a.groupby("split_kind"):
        gb = b[b.split_kind == kind]
        key = ["seed", "smiles"]
        if (ga.set_index(key)[["fold", "y"]].sort_index()
                .equals(gb.set_index(key)[["fold", "y"]].sort_index())):
            same.add(kind)
    return same


def ci(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    b = rng.choice(x, (BOOT, len(x)), replace=True).mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def main():
    if not V2.exists():
        raise SystemExit("results/sota_tg2v2.csv does not exist yet; run the tg2v2 sweep first")
    v1, v2 = pd.read_csv(V1), pd.read_csv(V2)
    rng = np.random.default_rng(SEED)
    unchanged = unchanged_protocols()

    rows = []
    for (split, model), g2 in v2.groupby(["split", "model"]):
        g1 = v1[(v1.split == split) & (v1.model == model)]
        r = {"split": split, "model": model, "folds_v1": len(g1), "folds_v2": len(g2),
             "splits_identical": split in unchanged}
        for name, g in (("v1", g1), ("v2", g2)):
            for metric in ("auroc", "auprc"):
                r[f"{metric}_{name}"] = g[metric].mean() if len(g) else np.nan
            lo, hi = ci(g.auroc, rng) if len(g) else (np.nan, np.nan)
            r[f"auroc_{name}_lo"], r[f"auroc_{name}_hi"] = lo, hi
        r["auroc_change"] = r["auroc_v2"] - r["auroc_v1"]
        # Overlapping intervals means the correction did not move this cell detectably.
        r["intervals_overlap"] = bool(
            np.isfinite([r["auroc_v1_lo"], r["auroc_v2_hi"], r["auroc_v2_lo"],
                         r["auroc_v1_hi"]]).all()
            and r["auroc_v1_lo"] <= r["auroc_v2_hi"] and r["auroc_v2_lo"] <= r["auroc_v1_hi"])
        rows.append(r)
    out = pd.DataFrame(rows).sort_values(["split", "auroc_v2"], ascending=[True, False])
    out.to_csv(ROOT / "results" / "label_policy_sweep_comparison.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    for split, g in out.groupby("split"):
        print(f"\n--- {split} ---")
        print(g[["model", "folds_v2", "auroc_v1", "auroc_v2", "auroc_change",
                 "auprc_v1", "auprc_v2", "intervals_overlap"]].round(3).to_string(index=False))
        if split in unchanged:
            worst = g.auroc_change.abs().max()
            print(f"  NOT a label-policy comparison: the correction leaves {split} byte-identical "
                  f"(same molecules, labels and folds), so v2 is a re-run of v1 and the changes "
                  f"above are run-to-run nondeterminism, up to {worst:.3f} AUROC here.")
            continue
        moved = g[~g.intervals_overlap]
        print(f"  cells whose intervals do NOT overlap: {len(moved)} of {len(g)}"
              + (f" ({', '.join(moved.model)})" if len(moved) else ""))
        if len(g):
            print(f"  best entrant: v1 {g.loc[g.auroc_v1.idxmax(), 'model']}, "
                  f"v2 {g.loc[g.auroc_v2.idxmax(), 'model']}")
    print("\nwrote results/label_policy_sweep_comparison.csv")


if __name__ == "__main__":
    main()
