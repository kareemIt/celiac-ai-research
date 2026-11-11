"""What changes when a blank IC50 qualifier is read as exact rather than discarded.

The fix is in src/data/tg2.py; this quantifies it so the change is never implicit. Every committed
result in results/ was produced with the old "drop" policy, so the point of this audit is to say
exactly how far the corrected dataset has moved from the one those results describe.

Output: results/label_policy_fix.csv (per molecule) and a printed summary.
Usage: python scripts/audit_label_policy_fix.py
"""
import sys
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import tg2  # noqa: E402

SPLITS = ROOT / "results" / "splits_tg2.csv"


def main():
    RDLogger.DisableLog("rdApp.*")
    old = tg2.combined("classification", blank_qualifier="drop").set_index("smiles")
    new = tg2.combined("classification", blank_qualifier="exact").set_index("smiles")
    spread = tg2.replicate_spread(tg2.load_raw()).set_index("smiles")

    idx = old.index.union(new.index)
    d = pd.DataFrame({"old_y": old.y.reindex(idx), "new_y": new.y.reindex(idx),
                      "source": new.source.reindex(idx).fillna(old.source.reindex(idx)),
                      "n_meas": spread.n_meas.reindex(idx),
                      "spread_log": spread.spread_log.reindex(idx)})
    d["change"] = "unchanged"
    d.loc[d.old_y.isna(), "change"] = "added by the fix"
    d.loc[d.new_y.isna(), "change"] = "removed by the fix"
    both = d.old_y.notna() & d.new_y.notna()
    d.loc[both & (d.old_y != d.new_y), "change"] = (
        "label flipped " + d.old_y[both & (d.old_y != d.new_y)].astype(int).astype(str)
        + "->" + d.new_y[both & (d.old_y != d.new_y)].astype(int).astype(str))
    d.reset_index(names="smiles").to_csv(ROOT / "results" / "label_policy_fix.csv", index=False)

    print(f"old policy  {len(old):4d} molecules  {int(old.y.sum()):3d} active")
    print(f"new policy  {len(new):4d} molecules  {int(new.y.sum()):3d} active")
    print()
    print(d.change.value_counts().to_string())

    # The committed splits were exported from the old dataset. Anything that mixes the corrected
    # loader with that file would be comparing different molecule sets.
    if SPLITS.exists():
        in_splits = set(pd.read_csv(SPLITS, low_memory=False).smiles)
        print(f"\ncommitted splits_tg2.csv holds {len(in_splits)} molecules; "
              f"old policy matches: {in_splits == set(old.index)}; "
              f"new policy matches: {in_splits == set(new.index)}")
        print(f"molecules the fix adds that are absent from the committed splits: "
              f"{len(set(new.index) - in_splits)}")

    heavy = d[d.spread_log >= 1.5]
    print(f"\nmolecules whose usable IC50 values span >= 1.5 log: {len(heavy)}"
          f"  (max spread {d.spread_log.max():.2f} log)")
    print("those are reported, not filtered: see tg2.replicate_spread")


if __name__ == "__main__":
    main()
