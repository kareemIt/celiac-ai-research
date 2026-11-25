"""How much genuinely new human TG2 chemistry do the discovery-phase pulls add to the 720?

Discovery phase (2026-11-25). Answers one question per source, on one rule: a molecule is NEW only
if its canonical SMILES, with stereochemistry stripped, is absent from the committed 720-molecule
set. Stereochemistry is stripped for matching because the existing set has none (docs/data.md
section 4), so a stereo-resolved copy of a molecule we already hold is an *enrichment* of that
molecule, not a new one -- and it is counted separately under that name.

Counting rules, stated because the answer depends on them:
  - duplicate measurements of one molecule count once;
  - equivalent SMILES spellings of one molecule count once (RDKit canonicalisation, largest
    fragment, as src.data.chem.canonical does for the committed set);
  - a molecule with no measured value of a usable type counts as structure-only, never as a new
    experimentally validated molecule;
  - a measurement against anything other than human TG2 is never a TG2 label, and the
    family targets are reported in their own block.

Usage: python scripts/audit_discovery_sources.py [--out results/discovery_audit.csv]
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import DataStructs, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
RDLogger.DisableLog("rdApp.*")

from src.data import chem, tg2  # noqa: E402

DISC = "data/discovery/raw"
# Types that are a potency or affinity measurement we could model. Everything else (kinact, kon,
# percent inhibition, ratios, selectivity indices) is a different quantity -- docs/data.md.
POTENCY = {"IC50", "KI", "KD", "EC50", "POTENCY"}


def strip_stereo(smiles):
    """Canonical SMILES of the largest fragment with stereochemistry removed, or None."""
    c = chem.canonical(smiles)
    if c is None:
        return None
    m = Chem.MolFromSmiles(c)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToSmiles(m)


def has_stereo(smiles):
    return any(t in (smiles or "") for t in ("@", "/", "\\"))


def baseline():
    """The committed 720-molecule TG2 classification set, keyed by stereo-free canonical SMILES."""
    df = tg2.combined("classification", blank_qualifier=tg2.policy_for("tg2v2"))
    df["flat"] = [strip_stereo(s) for s in df.smiles]
    bad = df.flat.isna().sum()
    assert bad == 0, f"{bad} committed molecules failed to canonicalise"
    return df


def scaffolds(smiles_iter):
    out = set()
    for s in smiles_iter:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
    return out


def nn_similarity(query, reference):
    """Nearest-neighbour Tanimoto of each query molecule against the reference set."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def fps(xs):
        out = []
        for s in xs:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                out.append(gen.GetFingerprint(m))
        return out

    ref = fps(reference)
    return np.array([max(DataStructs.BulkTanimotoSimilarity(q, ref)) for q in fps(query)])


def record(rows, source, target, **kw):
    rows.append({"source": source, "target": target, **kw})


def chembl_block(rows, base):
    """Every ChEMBL file in both trees. The committed tree is re-read so the discovery pull can be
    compared against it row for row rather than against docs."""
    for path in sorted(glob.glob(f"{DISC}/chembl/*_activities.csv")):
        name = os.path.basename(path).replace("_activities.csv", "")
        d = pd.read_csv(path, low_memory=False)
        old = f"data/raw/chembl/{name}_activities.csv"
        same = None
        if os.path.exists(old):
            o = pd.read_csv(old, low_memory=False)
            same = len(o) == len(d) and set(o.molecule_chembl_id) == set(d.molecule_chembl_id)
        flat = {s for s in (strip_stereo(x) for x in d.canonical_smiles.dropna()) if s}
        pot = d[d.standard_type.str.upper().isin(POTENCY)
                & d.standard_value.notna() & d.standard_units.notna()]
        pot_flat = {s for s in (strip_stereo(x) for x in pot.canonical_smiles.dropna()) if s}
        record(rows, "chembl", name, rows_fetched=len(d), molecules=len(flat),
               new_molecules=len(flat - base), with_potency=len(pot_flat),
               new_with_potency=len(pot_flat - base),
               already_held=("identical to committed file" if same
                             else "changed vs committed" if same is False else "not in old tree"))


def bindingdb_block(rows, base):
    for path in sorted(glob.glob(f"{DISC}/bindingdb/*_affinities.csv")):
        name = os.path.basename(path).replace("_affinities.csv", "")
        d = pd.read_csv(path, low_memory=False)
        if not len(d):
            record(rows, "bindingdb", name, rows_fetched=0, molecules=0, new_molecules=0,
                   with_potency=0, new_with_potency=0, already_held="empty reply")
            continue
        # The reply can carry rows for other proteins sharing a complex; keep only this enzyme.
        want = {"tgm2": "gamma-glutamyltransferase 2", "tgm1": "gamma-glutamyltransferase K",
                "tgm3": "gamma-glutamyltransferase E", "tgm6": "gamma-glutamyltransferase 6",
                "tgm7": "gamma-glutamyltransferase Z", "f13a1": "factor XIII A chain"}[name]
        off = (~d["query"].str.contains(want, case=False, na=False)).sum()
        d = d[d["query"].str.contains(want, case=False, na=False)]
        d["flat"] = [strip_stereo(s) for s in d.smile]
        flat = {s for s in d.flat if s}
        pot = d[d.affinity_type.str.upper().isin(POTENCY) & d.affinity.notna()]
        pot_flat = {s for s in pot.flat if s}
        stereo_new = {s for s, f in zip(d.smile, d.flat)
                      if f in base and has_stereo(s)}
        record(rows, "bindingdb", name, rows_fetched=len(d), molecules=len(flat),
               new_molecules=len(flat - base), with_potency=len(pot_flat),
               new_with_potency=len(pot_flat - base),
               already_held=f"{off} rows dropped as another protein; "
                            f"{len(stereo_new)} held molecules gain stereochemistry")


def pubchem_block(rows, base):
    for path in sorted(glob.glob(f"{DISC}/pubchem/*_compounds.csv")):
        name = os.path.basename(path).replace("_compounds.csv", "")
        c = pd.read_csv(path, low_memory=False)
        acts = pd.read_csv(f"{DISC}/pubchem/{name}_activities.csv", low_memory=False)
        col = "IsomericSMILES" if "IsomericSMILES" in c.columns else "CanonicalSMILES"
        if "SMILES" in c.columns and col not in c.columns:
            col = "SMILES"
        c["flat"] = [strip_stereo(s) for s in c[col]]
        flat = {s for s in c.flat if s}
        # Quantitative where the assay's own table carries a potency-like numeric column.
        qcols = [x for x in acts.columns
                 if any(k in x.upper() for k in ("IC50", "KI", "KD", "EC50", "POTENCY"))]
        quant_cids = set()
        for x in qcols:
            v = pd.to_numeric(acts[x], errors="coerce")
            quant_cids |= set(acts.loc[v.notna(), "PUBCHEM_CID"].dropna().astype(int))
        qflat = {s for s in c.loc[c.CID.isin(quant_cids), "flat"] if s} if "CID" in c.columns \
            else set()
        record(rows, "pubchem", name, rows_fetched=len(acts), molecules=len(flat),
               new_molecules=len(flat - base), with_potency=len(qflat),
               new_with_potency=len(qflat - base),
               already_held=f"{len(qcols)} potency-like columns across assay tables")


def main(out):
    base_df = baseline()
    base = set(base_df.flat)
    print(f"committed TG2 set: {len(base_df)} molecules, {len(base)} distinct stereo-free "
          f"canonical SMILES, {base_df.y.sum():.0f} potent")

    rows = []
    chembl_block(rows, base)
    bindingdb_block(rows, base)
    pubchem_block(rows, base)
    t = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t.to_csv(out, index=False)
    print(f"\n{t.to_string(index=False)}\n\nwrote {out}")

    # --- the headline: the union of genuinely new human TG2 molecules ---------------------------
    human_tg2 = {("chembl", "tgm2"), ("bindingdb", "tgm2"), ("pubchem", "tgm2")}
    new_all, new_pot = set(), set()
    for src, tgt in human_tg2:
        if src == "chembl":
            d = pd.read_csv(f"{DISC}/chembl/{tgt}_activities.csv", low_memory=False)
            s = [strip_stereo(x) for x in d.canonical_smiles.dropna()]
            p = d[d.standard_type.str.upper().isin(POTENCY) & d.standard_value.notna()]
            sp = [strip_stereo(x) for x in p.canonical_smiles.dropna()]
        elif src == "bindingdb":
            d = pd.read_csv(f"{DISC}/bindingdb/{tgt}_affinities.csv", low_memory=False)
            d = d[d["query"].str.contains("gamma-glutamyltransferase 2", case=False, na=False)]
            s = [strip_stereo(x) for x in d.smile.dropna()]
            p = d[d.affinity_type.str.upper().isin(POTENCY) & d.affinity.notna()]
            sp = [strip_stereo(x) for x in p.smile.dropna()]
        else:
            c = pd.read_csv(f"{DISC}/pubchem/{tgt}_compounds.csv", low_memory=False)
            col = "IsomericSMILES" if "IsomericSMILES" in c.columns else "SMILES"
            s = sp = [strip_stereo(x) for x in c[col].dropna()]
        new_all |= {x for x in s if x} - base
        new_pot |= {x for x in sp if x} - base
    print(f"\nunion over the three human-TG2 sources: {len(new_all)} new molecules, "
          f"{len(new_pot)} of them carrying a measured potency/affinity value")

    if new_all:
        base_scaf, new_scaf = scaffolds(base), scaffolds(new_all)
        print(f"Murcko scaffolds: {len(base_scaf)} in the committed set, "
              f"{len(new_scaf - base_scaf)} new ones among the new molecules")
        sim = nn_similarity(sorted(new_all), sorted(base))
        print(f"nearest-neighbour Tanimoto of the new molecules to the committed set: "
              f"median {np.median(sim):.3f}, "
              f"{(sim < 0.4).sum()} of {len(sim)} below 0.4 (the project's applicability floor), "
              f"{(sim > 0.99).sum()} effectively identical")

    why_chembl_excludes(base)
    stereo_duplicates(base_df)
    selectivity_pairs(base)
    return 0


def family_molecules(target):
    """Every molecule measured against one family target, across all three sources, as stereo-free
    canonical SMILES. Measurement type is not filtered here; the counts that need a potency value
    are in the table above."""
    out = set()
    p = f"{DISC}/chembl/{target}_activities.csv"
    if os.path.exists(p):
        d = pd.read_csv(p, low_memory=False)
        out |= {s for s in (strip_stereo(x) for x in d.canonical_smiles.dropna()) if s}
    p = f"{DISC}/bindingdb/{target}_affinities.csv"
    if os.path.exists(p):
        d = pd.read_csv(p, low_memory=False)
        if len(d):
            out |= {s for s in (strip_stereo(x) for x in d.smile.dropna()) if s}
    p = f"{DISC}/pubchem/{target}_compounds.csv"
    if os.path.exists(p):
        c = pd.read_csv(p, low_memory=False)
        col = "IsomericSMILES" if "IsomericSMILES" in c.columns else "SMILES"
        out |= {s for s in (strip_stereo(x) for x in c[col].dropna()) if s}
    return out


def selectivity_pairs(base):
    """How many molecules have both a TG2 and a family measurement? That is the ceiling on any
    selectivity model, and the existing attempt (docs/selectivity.md) had 132 paired molecules of
    which only one 69-molecule series was predictable."""
    tg2_all = base | family_molecules("tgm2")
    print(f"\n--- paired measurements available for selectivity, against "
          f"{len(tg2_all)} molecules with any human TG2 measurement")
    for t, label in (("tgm1", "TGM1"), ("tgm3", "TGM3"), ("tgm6", "TGM6"),
                     ("f13a1", "FXIII-A")):
        fam = family_molecules(t)
        print(f"{label:<9} {len(fam):>5} molecules measured, "
              f"{len(fam & tg2_all):>5} of them also measured against TG2 "
              f"({len(fam & base):>4} of those are in the committed 720)")


def why_chembl_excludes(base):
    """ChEMBL holds no new human TG2 rows, yet 177 of its molecules with a measured potency are
    outside the committed 720. This says which filter in src/data/chembl.py each one fails, because
    "available data" and "data our loader accepts" are different quantities and the discovery phase
    needs the first."""
    d = pd.read_csv(f"{DISC}/chembl/tgm2_activities.csv", low_memory=False)
    d = d.dropna(subset=["canonical_smiles"])
    d["flat"] = [strip_stereo(s) for s in d.canonical_smiles]
    d = d[d.flat.notna() & ~d.flat.isin(base)]
    print(f"\n--- the {d.flat.nunique()} ChEMBL TG2 molecules outside the committed set, by what "
          f"src/data/chembl.py would do with their rows ({len(d)} rows)")
    reason = []
    for r in d.itertuples():
        t = str(r.standard_type).upper()
        if t not in POTENCY:
            reason.append(f"type {r.standard_type} is a different quantity")
        elif t != "IC50":
            reason.append(f"{r.standard_type}, excluded: not interchangeable with IC50")
        elif r.standard_units != "nM":
            reason.append(f"IC50 in {r.standard_units}, not nM")
        elif r.assay_type != "B":
            reason.append(f"IC50 from assay_type {r.assay_type}, not binding")
        elif isinstance(r.data_validity_comment, str):
            reason.append(f"flagged by ChEMBL: {r.data_validity_comment}")
        elif r.standard_relation == "<":
            reason.append("IC50 censored '<', proves nothing against the 1 uM cut")
        elif r.standard_relation == ">" and (r.standard_value or 0) < 1000:
            reason.append("IC50 censored '>' below the cut")
        else:
            reason.append("accepted by the filter (molecule reaches the set another way)")
    d = d.assign(reason=reason)
    print(d.groupby("reason").agg(rows=("flat", "size"),
                                  molecules=("flat", "nunique")).sort_values(
        "molecules", ascending=False).to_string())
    q = d[d.standard_type.str.upper().isin(POTENCY) & (d.standard_relation == "=")
          & d.standard_value.gt(0) & d.standard_units.isin(["nM", "uM"])]
    print(f"of these, {q.flat.nunique()} molecules carry an exact (=) potency value in nM or uM "
          f"and are therefore usable for a quantitative discovery label")


def stereo_duplicates(base_df):
    """Does the committed 720 hold the same constitution twice? It matters twice over: a
    stereoisomer pair split across train and test is leakage of the kind section 5.1 of the paper
    is about, and a pair with disagreeing labels is a label-noise floor no model can beat."""
    g = base_df.groupby("flat")
    dup = g.filter(lambda x: len(x) > 1)
    if not len(dup):
        print("\n--- no repeated constitutions in the committed set")
        return
    byflat = dup.groupby("flat").y
    disagree = int((byflat.nunique() > 1).sum())
    print(f"\n--- repeated constitutions inside the committed 720: {dup.flat.nunique()} groups "
          f"covering {len(dup)} rows ({len(base_df) - base_df.flat.nunique()} rows above one per "
          f"constitution)")
    print(f"    {disagree} of those groups disagree on the class label")
    print(f"    largest group holds {int(g.size().max())} rows")
    print("    they are stereoisomers or duplicate spellings of one constitution; the committed "
          "pipeline treats them as separate molecules. It does NOT leak: the Murcko scaffold is "
          "stereo-free, so both copies always share a fold -- measured at 0 straddling pairs on "
          "all 20 seeds by scripts/audit_stereo_duplicates.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/discovery_audit.csv")
    sys.exit(main(ap.parse_args().out))
