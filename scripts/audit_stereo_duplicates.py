"""Does the committed 720-molecule TG2 set hold the same compound twice, and does the split leak?

Found 2026-11-25 while auditing the discovery sources. `tg2.combined()` de-duplicates on the exact
canonical SMILES string, so a compound that appears stereo-free in the PubChem export and
stereo-specified in ChEMBL enters the set twice. This script measures the consequence:

  1. how many constitutions are repeated, and how many disagree on the class label;
  2. how often the two copies of one compound land on opposite sides of a scaffold split --
     an identical compound in train and test, which is the leakage the paper's section 5.1 is
     about, here inside the corrected dataset rather than in a random split.

CPU only, no model is fitted, nothing in results/ is overwritten unless --out is passed.

Usage: python scripts/audit_stereo_duplicates.py [--seeds 20] [--out results/stereo_dupes.csv]
"""
import argparse
import os
import sys

import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
RDLogger.DisableLog("rdApp.*")

from src.data import chem, tg2  # noqa: E402


def flat(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def main(seeds, out):
    df = tg2.combined("classification", blank_qualifier=tg2.policy_for("tg2v2"))
    df["flat"] = [flat(s) for s in df.smiles]
    assert df.flat.notna().all()
    smiles = df.smiles.tolist()

    size = df.groupby("flat").size()
    groups = size[size > 1]
    lab = df.groupby("flat").y.nunique()
    print(f"{len(df)} rows, {df.flat.nunique()} distinct constitutions")
    print(f"{len(groups)} constitutions appear more than once, covering {int(groups.sum())} rows "
          f"({len(df) - df.flat.nunique()} rows above one per constitution)")
    print(f"{int((lab > 1).sum())} of them carry both class labels at once")
    stereo = df.groupby("flat").smiles.apply(
        lambda s: s.map(lambda x: any(t in x for t in ("@", "/", "\\"))).nunique())
    src = df.groupby("flat").source.nunique()
    print(f"of the {len(groups)} repeated constitutions, "
          f"{int((stereo.loc[groups.index] > 1).sum())} mix a stereo-free with a stereo-specified "
          f"spelling and {int((src.loc[groups.index] > 1).sum())} span both sources")

    # --- the leakage: are the copies ever on opposite sides of a fold boundary? -----------------
    idx = {s: i for i, s in enumerate(smiles)}
    pairs = [[idx[s] for s in g.smiles] for _, g in df.groupby("flat") if len(g) > 1]
    rows = []
    for seed in range(seeds):
        tr, va, te = chem.scaffold_split(smiles, seed=seed)
        where = {}
        for name, part in (("train", tr), ("valid", va), ("test", te)):
            for i in part:
                where[i] = name
        straddle = sum(1 for p in pairs
                       if {where[i] for i in p} & {"test"} and {where[i] for i in p} - {"test"})
        in_test = sum(1 for p in pairs if any(where[i] == "test" for i in p))
        n_test = len(te)
        rows.append({"seed": seed, "test_molecules": n_test,
                     "dup_groups_touching_test": in_test,
                     "dup_groups_straddling_test": straddle,
                     "leaked_test_molecules": straddle,
                     "leaked_share_of_test": straddle / n_test if n_test else 0.0})
    t = pd.DataFrame(rows)
    print(f"\nacross {seeds} scaffold-split seeds: a repeated compound has one copy in the test "
          f"fold and another outside it on average {t.dup_groups_straddling_test.mean():.1f} times "
          f"per seed (min {t.dup_groups_straddling_test.min()}, "
          f"max {t.dup_groups_straddling_test.max()}), i.e. "
          f"{100 * t.leaked_share_of_test.mean():.1f}% of the mean test fold")
    print(t.to_string(index=False))
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        t.to_csv(out, index=False)
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default="results/stereo_dupes.csv")
    a = ap.parse_args()
    sys.exit(main(a.seeds, a.out))
