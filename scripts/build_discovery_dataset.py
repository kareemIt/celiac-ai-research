"""Build the versioned discovery dataset from the three raw pulls. Never touches data/raw.

Discovery phase (2026-11-25). The evaluation phase's 720-molecule set stays exactly as it is --
every result in docs/paper.md is keyed to it. This writes a *separate*, separately versioned table
so the two can never be confused:

  data/discovery/processed/tg2_discovery_v1_measurements.csv
      one row per measurement: source, target, molecule, measure type, value, units, relation,
      document/PMID, and whether the molecule is already in the committed 720
  data/discovery/processed/tg2_discovery_v1_molecules.csv
      one row per molecule per target: canonical SMILES (stereochemistry kept), the stereo-free
      canonical SMILES used for identity matching, which sources saw it, how many measurements,
      and the same committed-set flag

Deliberately NOT done here, because each needs a decision the discovery roadmap has not made yet:
no potency threshold, no class label, no unit conversion between measure types, no median across
replicates, no cross-target merging, and no split. A Ki is not an IC50 and a kinact/Ki is neither
(docs/data.md); they are carried side by side with their types intact.

Identity rule, as in scripts/audit_discovery_sources.py: largest fragment, RDKit canonical SMILES;
molecules are matched to the committed set on the stereo-free form, because the committed set has
no stereochemistry and a stereo-resolved copy of a held molecule is an enrichment of it, not a new
molecule.

Usage: python scripts/build_discovery_dataset.py [--version v1] [--out-dir DIR]
"""
import argparse
import glob
import os
import sys

import pandas as pd
from rdkit import RDLogger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
RDLogger.DisableLog("rdApp.*")

from audit_discovery_sources import DISC, strip_stereo  # noqa: E402
from src.data import chem, tg2  # noqa: E402

# BindingDB replies can carry rows for other proteins that share a complex with the query; a row is
# kept only if its protein name matches the enzyme that was asked for.
BDB_PROTEIN = {"tgm1": "gamma-glutamyltransferase K", "tgm2": "gamma-glutamyltransferase 2",
               "tgm3": "gamma-glutamyltransferase E", "tgm6": "gamma-glutamyltransferase 6",
               "tgm7": "gamma-glutamyltransferase Z", "f13a1": "factor XIII A chain"}
COLS = ["source", "target", "smiles", "flat_smiles", "measure_type", "relation", "value", "units",
        "reference", "source_id", "assay_description"]


def rows_chembl():
    out = []
    for path in sorted(glob.glob(f"{DISC}/chembl/*_activities.csv")):
        target = os.path.basename(path).replace("_activities.csv", "")
        d = pd.read_csv(path, low_memory=False).dropna(subset=["canonical_smiles"])
        d["smiles"] = d.canonical_smiles.map(chem.canonical)
        d = d.dropna(subset=["smiles"])
        out.append(pd.DataFrame({
            "source": "chembl", "target": target, "smiles": d.smiles,
            "flat_smiles": [strip_stereo(s) for s in d.smiles],
            "measure_type": d.standard_type, "relation": d.standard_relation,
            "value": d.standard_value, "units": d.standard_units,
            "reference": d.document_chembl_id, "source_id": d.molecule_chembl_id,
            "assay_description": d.assay_description}))
    return out


def rows_bindingdb():
    out = []
    for path in sorted(glob.glob(f"{DISC}/bindingdb/*_affinities.csv")):
        target = os.path.basename(path).replace("_affinities.csv", "")
        d = pd.read_csv(path, low_memory=False)
        if not len(d):
            continue
        want = BDB_PROTEIN[target]
        d = d[d["query"].str.contains(want, case=False, na=False)].copy()
        d["smiles"] = d.smile.map(chem.canonical)
        d = d.dropna(subset=["smiles"])
        out.append(pd.DataFrame({
            "source": "bindingdb", "target": target, "smiles": d.smiles,
            "flat_smiles": [strip_stereo(s) for s in d.smiles],
            "measure_type": d.affinity_type, "relation": "=", "value": d.affinity, "units": "nM",
            "reference": "PMID:" + d.pmid.astype("string").fillna(""),
            "source_id": "BDBM" + d.monomerid.astype("string"),
            "assay_description": d["query"]}))
    return out


def rows_pubchem():
    """PubChem's per-assay tables have assay-specific columns, so one row per (AID, CID) is kept
    with the activity outcome, plus the first potency-like numeric column the table happens to
    carry. The outcome string is the depositor's, not ours, and is not a potency label."""
    out = []
    for path in sorted(glob.glob(f"{DISC}/pubchem/*_compounds.csv")):
        target = os.path.basename(path).replace("_compounds.csv", "")
        c = pd.read_csv(path, low_memory=False)
        a = pd.read_csv(f"{DISC}/pubchem/{target}_activities.csv", low_memory=False)
        col = next((x for x in ("IsomericSMILES", "SMILES", "CanonicalSMILES")
                    if x in c.columns), None)
        c["smiles"] = c[col].map(chem.canonical)
        c = c.dropna(subset=["smiles"]).set_index("CID")
        # A column called "IC50 Qualifier" holds '=' or '>', not a number, so qualifier columns are
        # excluded and the rest are tried in order of how many numbers they actually carry.
        qcols = [x for x in a.columns
                 if any(k in x.upper() for k in ("IC50", "KI", "KD", "EC50", "POTENCY"))
                 and "QUALIF" not in x.upper()]
        a = a[a.PUBCHEM_CID.isin(c.index)].copy()
        qcols.sort(key=lambda x: -pd.to_numeric(a[x], errors="coerce").notna().sum())
        val = pd.to_numeric(a[qcols[0]], errors="coerce") if qcols else pd.Series(
            pd.NA, index=a.index)
        for x in qcols[1:]:
            val = val.fillna(pd.to_numeric(a[x], errors="coerce"))
        out.append(pd.DataFrame({
            "source": "pubchem", "target": target,
            "smiles": c.loc[a.PUBCHEM_CID, "smiles"].to_numpy(),
            "flat_smiles": [strip_stereo(s) for s in c.loc[a.PUBCHEM_CID, "smiles"]],
            "measure_type": (qcols[0] if qcols else "outcome_only"),
            "relation": "=", "value": val.to_numpy(),
            "units": "as deposited",
            "reference": "AID:" + a.AID.astype(str),
            "source_id": "CID:" + a.PUBCHEM_CID.astype("Int64").astype(str),
            "assay_description": a.get("PUBCHEM_ACTIVITY_OUTCOME", pd.Series(
                pd.NA, index=a.index)).to_numpy()}))
    return out


def main(version, out_dir):
    committed = tg2.combined("classification", blank_qualifier=tg2.policy_for("tg2v2"))
    held = {strip_stereo(s) for s in committed.smiles}
    held.discard(None)

    m = pd.concat(rows_chembl() + rows_bindingdb() + rows_pubchem(), ignore_index=True)[COLS]
    m = m.dropna(subset=["flat_smiles"])
    m["in_committed_720"] = m.flat_smiles.isin(held)
    m = chem.canonical_order(m.sort_values(["target", "source", "flat_smiles"]), by="flat_smiles")

    os.makedirs(out_dir, exist_ok=True)
    mp = f"{out_dir}/tg2_discovery_{version}_measurements.csv"
    m.to_csv(mp, index=False)

    g = m.groupby(["target", "flat_smiles"])
    mol = pd.DataFrame({
        "smiles": g.smiles.agg(lambda s: max(s, key=len)),   # keep the most specific spelling
        "n_measurements": g.size(),
        "sources": g.source.agg(lambda s: "|".join(sorted(set(s)))),
        "measure_types": g.measure_type.agg(lambda s: "|".join(sorted(set(map(str, s))))),
        "in_committed_720": g.in_committed_720.max(),
    }).reset_index()
    pp = f"{out_dir}/tg2_discovery_{version}_molecules.csv"
    mol.to_csv(pp, index=False)

    print(f"wrote {mp}: {len(m)} measurements")
    print(f"wrote {pp}: {len(mol)} (target, molecule) rows\n")
    t = mol.groupby("target").agg(molecules=("flat_smiles", "nunique"),
                                  new=("in_committed_720", lambda s: int((~s).sum())))
    print(t.to_string())
    h = mol[mol.target == "tgm2"]
    print(f"\nhuman TG2: {len(h)} molecules, {int((~h.in_committed_720).sum())} of them outside "
          f"the committed 720")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--out-dir", default="data/discovery/processed")
    a = ap.parse_args()
    sys.exit(main(a.version, a.out_dir))
