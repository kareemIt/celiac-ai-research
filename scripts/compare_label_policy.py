"""Their label policy against ours, on the molecules both cover.

Deliberately separate from `scripts/reproduce_wichka.py`: that script reproduces what the published
authors did, this one asks whose labels are better supported by the underlying records. Mixing the
two would make it impossible to say which findings are theirs and which are our proposed changes.

The two policies, from their notebook and from `src/data/tg2.py`:

                        theirs                              ours
  active                IC50 < 0.6 uM                       median exact IC50 <= 1 uM
  negative              Activity == "Inactive" (no value    a censored ">X" bound with X at or
                        filter), or "Unspecified" with      above the threshold, which proves
                        10 < value < 301                    "not potent" without giving a pIC50
  measurement types     IC50, Ki and untyped rows all       IC50 only
                        admitted on their Value alone
  qualifier             ignored: ">" bounds enter as if     only "=" rows are treated as exact
                        exact
  replicates            the row PubChem flagged, which is   median across exact rows
                        the most potent one
  duplicate structures  kept, because dedup is by CID       merged, salts stripped to parent

Output: results/label_policy_summary.csv and results/label_policy_disagreements.csv.
Neither file is read by any existing script, and nothing committed is modified.

Usage: python scripts/compare_label_policy.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from reproduce_wichka import RAW, their_labels  # noqa: E402
from src.data import tg2  # noqa: E402
from src.data.chem import canonical  # noqa: E402

THEIR_ACTIVE_UM, OUR_ACTIVE_UM = 0.6, 1.0


def load():
    RDLogger.DisableLog("rdApp.*")
    raw = pd.read_csv(RAW)
    raw["parent"] = raw.Smiles.map(canonical)
    theirs, counts = their_labels(raw)
    theirs["parent"] = theirs.Smiles.map(canonical)
    ours = tg2.combined("classification", blank_qualifier="drop")
    return raw, theirs, counts, ours


def reason(rows, their_y, our_y):
    """Why one record produced two different labels. Checked in order of how much it explains."""
    ic50 = rows[rows.Type == "IC50"]
    exact = ic50[(ic50.Acqual == "=") & ic50.Value.gt(0)]
    blank = ic50[ic50.Acqual.isna() & ic50.Value.gt(0)]
    if their_y == 1 and our_y == 0:
        if blank.empty is False and exact.empty:
            return "their potency value has a blank qualifier, which we discard as not exact"
        if len(exact) > 1 and (6 - np.log10(exact.Value)).median() < 6:
            return "we take the median of replicate values that span orders of magnitude"
        return "unexplained active-to-inactive flip"
    if their_y == 0 and our_y == 1:
        return "they admitted a non-IC50 or censored value as a negative"
    if np.isnan(our_y):
        if ic50.empty:
            return "no IC50 row at all: they labelled it from a Ki or an outcome field"
        if exact.empty and blank.empty:
            return "only censored IC50 bounds below our threshold, which prove nothing"
        if exact.empty:
            return "only blank-qualifier IC50 values, which we discard"
        return "excluded by us for another reason"
    return "agree"


def main():
    raw, theirs, counts, ours = load()
    our_y = ours.set_index("smiles").y
    ic50 = raw[raw.Type == "IC50"]

    # --- how the records themselves are distributed ------------------------------------------
    blank_only = [p for p, g in ic50.groupby("parent")
                  if g[(g.Acqual == "=") & g.Value.gt(0)].empty
                  and not g[g.Acqual.isna() & g.Value.gt(0)].empty]
    in_ours = [p for p in blank_only if p in our_y.index]
    med = {p: ic50[(ic50.parent == p) & ic50.Acqual.isna()].Value.median() for p in in_ours}
    mislabelled = [p for p in in_ours if our_y[p] == 0 and med[p] <= OUR_ACTIVE_UM]

    summary = [
        ("their molecules", len(theirs)),
        ("their molecules as distinct parent structures", theirs.parent.nunique()),
        ("our TG2 classification molecules", len(ours)),
        ("their parents also in our set", theirs.parent[theirs.parent.isin(our_y.index)].nunique()),
        ("IC50 rows in their export", len(ic50)),
        ("IC50 rows qualified '='", int((ic50.Acqual == "=").sum())),
        ("IC50 rows with a value and a blank qualifier", int((ic50.Acqual.isna()
                                                              & ic50.Value.gt(0)).sum())),
        ("IC50 rows qualified '>'", int((ic50.Acqual == ">").sum())),
        ("molecules whose only exact-looking IC50 values are blank-qualifier", len(blank_only)),
        ("of those, still in our set via the censored-negative branch", len(in_ours)),
        ("of those, we call inactive although that median IC50 <= 1 uM", len(mislabelled)),
        ("their negatives selected on a Ki value", int(((theirs.y == 0)
                                                        & (theirs.Type == "Ki")).sum())),
        ("their negatives with no value at all", int(((theirs.y == 0)
                                                      & theirs.Value.isna()).sum())),
        ("their negatives that are censored '>' bounds", int(((theirs.y == 0)
                                                              & (theirs.Acqual == ">")).sum())),
        ("their actives that are IC50 rows", int(((theirs.y == 1)
                                                  & (theirs.Type == "IC50")).sum())),
    ]
    summary += [(f"their class: {k}", v) for k, v in counts.items()]
    pd.DataFrame(summary, columns=["quantity", "value"]).to_csv(
        ROOT / "results" / "label_policy_summary.csv", index=False)

    # --- molecule-level agreement --------------------------------------------------------------
    rows = []
    for parent, g in theirs.groupby("parent"):
        ty = int(g.y.max())
        oy = float(our_y[parent]) if parent in our_y.index else np.nan
        if ty == oy:
            continue
        rec = raw[raw.parent == parent]
        rows.append({"parent": parent, "their_label": ty,
                     "our_label": "excluded" if np.isnan(oy) else int(oy),
                     "cid": ";".join(str(c) for c in sorted(g.CID.unique())),
                     "ic50_rows": int((rec.Type == "IC50").sum()),
                     "ki_rows": int((rec.Type == "Ki").sum()),
                     "exact_ic50": int(((rec.Type == "IC50") & (rec.Acqual == "=")).sum()),
                     "blank_ic50": int(((rec.Type == "IC50") & rec.Acqual.isna()).sum()),
                     "censored_ic50": int(((rec.Type == "IC50") & (rec.Acqual == ">")).sum()),
                     "min_ic50_um": float(rec[rec.Type == "IC50"].Value.min()),
                     "max_ic50_um": float(rec[rec.Type == "IC50"].Value.max()),
                     "reason": reason(rec, ty, oy)})
    dis = pd.DataFrame(rows)
    dis.to_csv(ROOT / "results" / "label_policy_disagreements.csv", index=False)

    agree = theirs.parent.nunique() - len(dis)
    print(pd.DataFrame(summary, columns=["quantity", "value"]).to_string(index=False))
    print(f"\nparents where the two policies agree: {agree} of {theirs.parent.nunique()}")
    print("\ndisagreements by reason:")
    print(dis.groupby(["their_label", "our_label", "reason"]).size().to_string())
    print("\nwrote results/label_policy_summary.csv and results/label_policy_disagreements.csv")


if __name__ == "__main__":
    main()
