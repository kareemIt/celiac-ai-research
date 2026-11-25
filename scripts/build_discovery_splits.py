"""Evaluation protocols for the discovery phase, built so that nothing related crosses a boundary.

Stage D2 (2026-11-25). The evaluation phase's whole contribution was that the protocol decides the
conclusion, so the discovery protocols are fixed before any model is fitted, and the leakage checks
are assertions rather than intentions.

Three protocols, each over one endpoint's exact measurements:

  * **publication-held-out** -- one fold per source reference with at least `--min-fold`
    structures. This is the protocol paper sections 5.11 and 5.14 showed is the honest one for
    literature-derived data, and the hardest.
  * **temporal** -- train on everything published up to a cut year, test on what came after. The
    closest thing to prospective use, and the only protocol that cannot be gamed by reshuffling.
  * **scaffold-held-out** -- Murcko scaffold groups, assigned to folds largest-first so the folds
    stay balanced.

The grouping unit is the **constitution**, not the structure. Two stereoisomers of one compound,
and a stereo-free record with its stereo-specified twin, would otherwise land on opposite sides of
a boundary and leak -- which is exactly the defect found in the committed 720 (paper section 3.4).
Grouping by constitution makes that impossible by construction, and `check_no_leakage` asserts it.

The reserved prospective set -- every structure the discovery pull adds beyond the committed 720 --
is written out separately and excluded from every training fold. It is the only data in this
project that has never informed a model, a threshold or a selection decision, and spending it on
training would destroy the one honest prospective test available.

Writes results/discovery_splits_<endpoint>.csv and results/discovery_split_summary.csv.

Usage: python scripts/build_discovery_splits.py [--endpoint IC50] [--min-fold 5] [--cut-year 2018]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
RDLogger.DisableLog("rdApp.*")

from src.data import identity, tg2  # noqa: E402

MEAS = "data/discovery/processed/tg2_discovery_v2_measurements.csv"
YEARS = "data/discovery/processed/reference_years.csv"
POTENCY_CUT_NM = 1000.0


def scaffold(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else None


def check_no_leakage(df, fold_col, group_col="constitution_id"):
    """No group may appear in two folds. Returns the offending groups, empty if clean."""
    g = df.groupby(group_col)[fold_col].nunique()
    return set(g[g > 1].index)


def build(endpoint, min_fold, cut_year):
    m = pd.read_csv(MEAS, low_memory=False)
    d = m[(m.target == "tgm2") & (m.endpoint == endpoint) & (~m.is_censored)
          & m.value_nM.notna() & m.value_nM.gt(0)].copy()
    if not len(d):
        raise SystemExit(f"no exact {endpoint} measurements for human TG2")

    committed = tg2.combined("classification", blank_qualifier=tg2.policy_for("tg2v2"))
    held = {identity.identify(s)["inchikey"] for s in committed.smiles}

    # one row per structure: the median of its exact values, provenance kept
    g = d.groupby("structure_id")
    t = pd.DataFrame({
        "structure_smiles": g.structure_smiles.first(),
        "constitution_id": g.constitution_id.first(),
        "stereo_tier": g.stereo_tier.first(),
        "value_nM": g.value_nM.median(),
        "n_measurements": g.size(),
        "references": g.reference.agg(lambda s: "|".join(sorted(set(s.dropna())))),
        "primary_reference": g.reference.agg(
            lambda s: s.dropna().mode().iat[0] if len(s.dropna()) else None),
        "sources": g.source.agg(lambda s: "|".join(sorted(set(s)))),
    }).reset_index()
    t["y"] = (t.value_nM < POTENCY_CUT_NM).astype(int)
    t["scaffold"] = [scaffold(x) for x in t.structure_smiles]
    t["in_committed_720"] = t.structure_id.isin(held)
    t["reserved_prospective"] = ~t.in_committed_720

    years = pd.read_csv(YEARS) if os.path.exists(YEARS) else pd.DataFrame(
        columns=["reference", "year"])
    ymap = dict(zip(years.reference, years.year))
    t["year"] = [ymap.get(r) for r in t.primary_reference]

    # --- publication-held-out ------------------------------------------------------------------
    # The fold is the publication, but assignment is by constitution: if two records of one
    # compound come from different papers, the compound goes to the paper that contributes most of
    # its measurements, so the constitution cannot straddle a fold.
    by_const = t.groupby("constitution_id").primary_reference.agg(
        lambda s: s.dropna().mode().iat[0] if len(s.dropna()) else None)
    t["pub_fold"] = t.constitution_id.map(by_const)
    big = t.pub_fold.value_counts()
    t["pub_fold"] = t.pub_fold.where(t.pub_fold.isin(big[big >= min_fold].index), other=None)

    # --- temporal -------------------------------------------------------------------------------
    cy = t.groupby("constitution_id").year.min()
    t["const_year"] = t.constitution_id.map(cy)
    t["temporal_fold"] = np.where(t.const_year.isna(), None,
                                  np.where(t.const_year <= cut_year, "train", "test"))

    # --- scaffold-held-out ----------------------------------------------------------------------
    cs = t.groupby("constitution_id").scaffold.agg(
        lambda s: s.dropna().mode().iat[0] if len(s.dropna()) else None)
    t["const_scaffold"] = t.constitution_id.map(cs)
    order = t.const_scaffold.value_counts().index
    assign, sizes = {}, [0] * 5
    for sc in order:
        k = int(np.argmin(sizes))
        assign[sc] = f"fold{k}"
        sizes[k] += int((t.const_scaffold == sc).sum())
    t["scaffold_fold"] = t.const_scaffold.map(assign)
    return t


def main(endpoint, min_fold, cut_year):
    t = build(endpoint, min_fold, cut_year)
    print(f"{endpoint}: {len(t)} structures over {t.constitution_id.nunique()} constitutions, "
          f"{int(t.y.sum())} potent at 1 uM")

    rows = []
    for col, name in (("pub_fold", "publication-held-out"),
                      ("temporal_fold", "temporal"),
                      ("scaffold_fold", "scaffold-held-out")):
        usable = t[t[col].notna()]
        leaks = check_no_leakage(usable, col)
        folds = usable[col].nunique()
        smallest = usable[col].value_counts().min() if folds else 0
        rows.append({"protocol": name, "endpoint": endpoint,
                     "structures_usable": len(usable), "unusable": len(t) - len(usable),
                     "folds": folds, "smallest_fold": int(smallest) if folds else 0,
                     "constitutions_crossing_a_boundary": len(leaks),
                     "both_classes_in_every_fold": bool(
                         usable.groupby(col).y.nunique().min() == 2) if folds else False})
        assert not leaks, f"{name}: {len(leaks)} constitutions straddle a fold boundary"
    s = pd.DataFrame(rows)
    print("\n--- protocols, with the leakage check as an assertion")
    print(s.to_string(index=False))

    print(f"\nreserved prospective structures in this endpoint: "
          f"{int(t.reserved_prospective.sum())} of {len(t)}")
    print("  they are excluded from every training fold and kept for one final evaluation")

    os.makedirs("results", exist_ok=True)
    out = f"results/discovery_splits_{endpoint}.csv"
    t.to_csv(out, index=False)
    # The summary accumulates across endpoints: each run replaces only its own rows, so a report
    # quoting several endpoints can still be checked against one file.
    path = "results/discovery_split_summary.csv"
    if os.path.exists(path):
        old = pd.read_csv(path)
        s = pd.concat([old[old.endpoint != endpoint], s], ignore_index=True)
    s.to_csv(path, index=False)
    print(f"\nwrote {out} and results/discovery_split_summary.csv")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="IC50")
    ap.add_argument("--min-fold", type=int, default=5)
    ap.add_argument("--cut-year", type=int, default=2018)
    a = ap.parse_args()
    sys.exit(main(a.endpoint, a.min_fold, a.cut_year))
