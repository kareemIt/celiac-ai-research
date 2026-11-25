"""Reconcile every molecule count in the discovery work against the committed set, one definition.

Stage D2 (2026-11-25). The Stage D2 numbers were produced by three scripts over two weeks and they
do not all count the same thing: version 1 matched molecules on stereo-free canonical SMILES, the
paper's section 3.4 counted constitutions, and version 2 counts structures by full InChIKey. This
recomputes all of them in one place, under `src/data/identity.py`, and prints the arithmetic so
every figure in the report can be traced to a definition:

  committed structures + new structures = discovery structures

It also reports the two counts that differ by definition, because they are the ones that look like
inconsistencies and are not: `flat` (stereo-free canonical SMILES) and `constitution` (the
InChIKey connectivity block) are different identity rules and give different totals for the same
molecules.

Writes results/discovery_reconciliation.csv.

Usage: python scripts/reconcile_discovery_counts.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import identity, tg2  # noqa: E402

V2 = "data/discovery/processed/tg2_discovery_v2_structures.csv"
V2M = "data/discovery/processed/tg2_discovery_v2_measurements.csv"


def main():
    committed = tg2.combined("classification", blank_qualifier=tg2.policy_for("tg2v2"))
    recs = [identity.identify(s) for s in committed.smiles]
    c = pd.DataFrame(recs)
    c_struct = set(c.inchikey.dropna())
    c_const = set(c.constitution.dropna())
    c_flat = set(c.flat.dropna())

    s = pd.read_csv(V2, low_memory=False)
    s = s[s.target == "tgm2"]
    m = pd.read_csv(V2M, low_memory=False)
    m = m[m.target == "tgm2"]

    d_struct = set(s.structure_id.dropna())
    d_const = set(s.constitution_id.dropna())
    d_flat = set(s.flat_smiles.dropna())

    rows = [
        {"quantity": "committed rows (tg2v2 classification table)", "count": len(committed),
         "definition": "one row per source record, de-duplicated on the exact SMILES string"},
        {"quantity": "committed structures", "count": len(c_struct),
         "definition": "distinct full InChIKey"},
        {"quantity": "committed constitutions", "count": len(c_const),
         "definition": "distinct InChIKey connectivity block"},
        {"quantity": "committed flat SMILES", "count": len(c_flat),
         "definition": "distinct stereo-free canonical SMILES of the largest fragment"},
        {"quantity": "discovery structures (human TG2)", "count": len(d_struct),
         "definition": "distinct full InChIKey across ChEMBL, BindingDB and PubChem"},
        {"quantity": "discovery constitutions (human TG2)", "count": len(d_const),
         "definition": "distinct InChIKey connectivity block"},
        {"quantity": "discovery flat SMILES (human TG2)", "count": len(d_flat),
         "definition": "distinct stereo-free canonical SMILES"},
        {"quantity": "shared structures", "count": len(d_struct & c_struct),
         "definition": "discovery structures that are also committed structures"},
        {"quantity": "new structures", "count": len(d_struct - c_struct),
         "definition": "discovery structures absent from the committed set, by InChIKey"},
        {"quantity": "new structures, flat-matched", "count": len(d_flat - c_flat),
         "definition": "the version-1 rule: stereo-free match, so a stereo-resolved copy of a "
                       "held molecule is not new"},
        {"quantity": "committed structures absent from the discovery pull", "count":
            len(c_struct - d_struct),
         "definition": "held molecules the three databases no longer return, mostly the "
                       "PubChem-export half of the committed set"},
        {"quantity": "discovery measurements (human TG2)", "count": len(m),
         "definition": "one row per measurement before any de-duplication"},
    ]
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))

    print("\n--- the arithmetic, by structure (full InChIKey)")
    print(f"  shared {len(d_struct & c_struct)} + new {len(d_struct - c_struct)} "
          f"= discovery {len(d_struct)}  "
          f"[{'ok' if len(d_struct & c_struct) + len(d_struct - c_struct) == len(d_struct) else 'MISMATCH'}]")
    print(f"  committed {len(c_struct)} = shared {len(d_struct & c_struct)} + "
          f"not re-found {len(c_struct - d_struct)}  "
          f"[{'ok' if len(d_struct & c_struct) + len(c_struct - d_struct) == len(c_struct) else 'MISMATCH'}]")
    union = len(c_struct | d_struct)
    print(f"  union of both = {union} structures with any human TG2 measurement")

    print("\n--- why the three identity rules give three totals")
    print(f"  the committed set is {len(committed)} rows but {len(c_struct)} structures and "
          f"{len(c_const)} constitutions: a compound present in both sources enters once "
          f"stereo-free and once stereo-specified (paper section 3.4)")
    print(f"  'new' is {len(d_struct - c_struct)} by structure and {len(d_flat - c_flat)} by flat "
          f"SMILES; the difference is stereo-resolved copies of molecules already held, which the "
          f"flat rule absorbs and the structure rule counts")

    os.makedirs("results", exist_ok=True)
    t.to_csv("results/discovery_reconciliation.csv", index=False)
    print("\nwrote results/discovery_reconciliation.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
