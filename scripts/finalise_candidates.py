"""The six-compound shortlist, with every identity and every measurement it actually has.

`scripts/build_series_shortlist.py` produced the shortlist from `tg2_master_labels.csv`, which is
the **TG2-only** label table. That is why `docs/series_sar_shortlist_2026-11-26.md` §6.3 states
that none of the six candidates has a measured selectivity ratio. **It is wrong.** The master
*measurement* table holds eleven targets, and all six compounds were measured against FXIII-A,
TGM1 and TGM3 in the same publication, in the same assay technology, on the same plate-reader
readout as their TG2 value. Three were also measured in a cell. This script reads the measurement
table rather than the label table, so the shortlist carries the evidence that exists rather than
the evidence one endpoint file happens to hold.

What it emits, with measured and computed kept apart by column name:

  * `results/candidate_dossier.csv` -- one row per compound. `measured_*` columns are experiments
    somebody ran, `computed_*` columns are RDKit descriptors, and a property with neither prefix
    is an identifier. Anything unknown is empty, never zero.
  * `results/candidate_measurements.csv` -- every measurement of these six constitutions across
    every target in the project, long form, each row carrying its assay name, its accession and
    its source record id so it can be looked up.

Two things it deliberately does not do. It does not read the reserved prospective Ki set -- it
only asserts that none of the six is in it, from the committed metadata file, which carries no
values. And it computes no prediction: every potency here is a measurement.

Usage: python scripts/finalise_candidates.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors  # noqa: E402
from rdkit.Chem.inchi import MolToInchiKey  # noqa: E402

RDLogger.DisableLog("rdApp.*")

CANDIDATES = "results/series_candidates.csv"
MEAS = "data/discovery/processed/tg2_master_measurements.csv"
ASSAYS = "data/discovery/processed/pubchem_measurements_assays.csv"
RESERVED = "results/discovery_reserved_prospective.csv"
PATENT = "results/patent_ocsr_recovered.csv"

#: The six, named by structure rather than taken as the six most potent rows -- because they are
#: not the six most potent rows. Two different compounds measure 26 nM (a decahydroquinoline on a
#: benzene ring, and a Boc on a pyrimidine), so `nsmallest(6)` returns the benzene one and silently
#: drops the Boc/pyrimidine that docs/series_sar_shortlist_2026-11-26.md section 5 actually lists
#: and that the shortlist decision names. Selecting by structure removes the tie-break entirely.
SHORTLIST = [
    "C=CC(=O)Nc1ccc(S(=O)(=O)N2CCN(C(=O)C34CC5CC(CC(C5)C3)C4)CC2)cc1",
    "C=CC(=O)Nc1ncc(S(=O)(=O)N2CCN(C(=O)C34CC5CC(CC(C5)C3)C4)CC2)cn1",
    "C=CC(=O)Nc1ccc(S(=O)(=O)N2CCN(C(=O)C34CC5CC(CC(C5)C3)C4)CC2)cn1",
    "C=CC(=O)Nc1ccc(S(=O)(=O)N2CCN(C(=O)N3CCC4CCCCC4C3)CC2)cc1",
    "C=CC(=O)Nc1ccc(S(=O)(=O)N2CCN(c3ncccc3C)CC2)cc1",
    "C=CC(=O)Nc1ncc(S(=O)(=O)N2CCN(C(=O)OC(C)(C)C)CC2)cn1",
]

#: The assay technology every number in the shortlist's selectivity panel shares. Potencies from
#: different technologies are not comparable -- docs/covalent.md measured a 0.50 log
#: inter-laboratory offset -- so a selectivity fold is only computed within one family.
MATCHED_FAMILY = "fluor_transamidation"

#: The role each compound plays in the shortlist, keyed by measured TG2 IC50 in nM. Stated here
#: rather than inferred, because "structural comparator" is a decision about the therapeutic
#: objective and not something the data says.
ROLES = [
    "structural comparator (most potent measured; benzene ring)",
    "primary candidate (pyrimidine ring; best potency/polarity trade)",
    "ring-series member (pyridine ring)",
    "R-group comparator (octahydroisoquinoline-2-carbonyl)",
    "low-MW comparator (3-methylpyridin-2-yl, non-acyl R)",
    "primary candidate (Boc/pyrimidine; most polar under 30 nM)",
]

#: Off-targets the validation plan has to cover, in the order it covers them.
OFF_TARGETS = ["f13a1", "tgm1", "tgm3", "tgm6"]


def plog_median(values):
    """Median in log space, the project's replicate convention (experimental_plan.md section 0).

    Median of raw IC50 would be an arithmetic average of log-normal data; that convention issue
    was found and fixed once already and is not re-introduced here.
    """
    v = np.asarray([x for x in values if x and x > 0], dtype=float)
    if not len(v):
        return np.nan
    # Rounded on the way out: 10**median re-introduces float noise, and a potency written as
    # 179.99999999999997 nM would be transcribed into a report as 180 anyway.
    return round(float(10 ** np.median(np.log10(v))), 2)


def identity(smi):
    """Canonical isomeric SMILES, InChIKey and formula for one structure."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError(f"RDKit cannot parse {smi!r}")
    return {
        "canonical_isomeric_smiles": Chem.MolToSmiles(m, isomericSmiles=True),
        "inchikey": MolToInchiKey(m),
        "molecular_formula": rdMolDescriptors.CalcMolFormula(m),
        "computed_exact_mass": round(Descriptors.ExactMolWt(m), 4),
        "computed_mw": round(Descriptors.MolWt(m), 1),
        "computed_clogp": round(Crippen.MolLogP(m), 2),
        "computed_tpsa": round(rdMolDescriptors.CalcTPSA(m), 1),
        "computed_hbd": rdMolDescriptors.CalcNumHBD(m),
        "computed_hba": rdMolDescriptors.CalcNumHBA(m),
        "computed_rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(m),
        # Flagged, not asserted. RDKit over-calls cage systems: the four atoms it flags on the
        # adamantoyl compounds are the cage bridgeheads, which do not give separable isomers. The
        # two it flags on the octahydroisoquinoline are a real cis/trans ring fusion that a
        # supplier would have to resolve. The distinction is chemistry and is made in the report,
        # not here.
        "computed_potential_stereo_atoms": sum(
            1 for e in Chem.FindPotentialStereo(m) if e.type.name == "Atom_Tetrahedral"),
        "n_stereo_descriptors_in_deposited_structure": sum(
            1 for a in m.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED),
    }


def assay_names():
    """AID -> (gene, assay name, accession), for the assays our PubChem rows came from."""
    a = pd.read_csv(ASSAYS)
    return {f"AID:{int(r.AID)}": (r.gene, r.assay_name, r.target_accessions)
            for _, r in a.iterrows()}


def measurements(smiles):
    """Every measurement of these structures, on every target, with its assay identified."""
    m = pd.read_csv(MEAS, low_memory=False)
    sub = m[m.smiles.isin(smiles)].copy()
    names = assay_names()
    sub["assay_name"] = [names.get(s, (None, None, None))[1] for s in sub.source_id.fillna("")]
    sub["assay_accession"] = [names.get(s, (None, None, None))[2] for s in sub.source_id.fillna("")]
    # The PubChem rows name their assay through the AID; ChEMBL and BindingDB rows carry the text
    # directly, so one column should hold whichever exists rather than preferring either source.
    sub["assay_name"] = sub.assay_name.fillna(sub.assay_description)
    return sub


def panel(rows, smi):
    """The measured potency panel for one compound: TG2, cell-based TG2, and each off-target."""
    r = rows[(rows.smiles == smi) & (rows.endpoint == "IC50")]
    out = {}

    tg2 = r[(r.target == "tgm2") & (r.assay_family == MATCHED_FAMILY) & (~r.is_cell_free.isna())]
    recomb = tg2[tg2.is_cell_free.astype(str).str.lower() == "true"]
    cell = r[(r.target == "tgm2")
             & (r.assay_family == "cell_based")
             & (r.relation == "=")]
    exact_tg2 = recomb[recomb.relation == "="]
    out["measured_tg2_IC50_nM"] = plog_median(exact_tg2.value_nM)
    out["measured_tg2_cell_IC50_nM"] = plog_median(cell.value_nM)
    out["measured_tg2_assay"] = MATCHED_FAMILY
    # Three source records, one experiment. ChEMBL, BindingDB and PubChem each re-deposit the same
    # published value, so counting rows would report three replicates where there is one
    # measurement. The honest fields are how many rows exist, how many *distinct* values they
    # carry, and which primary publications they trace to.
    out["measured_tg2_n_source_records"] = len(exact_tg2)
    out["measured_tg2_distinct_values"] = int(exact_tg2.value_nM.round(3).nunique())
    out["measured_tg2_pmids"] = "|".join(sorted(
        {s for s in r.reference.dropna().astype(str) if s.startswith("PMID")}))

    for t in OFF_TARGETS:
        o = r[(r.target == t) & (r.assay_family == MATCHED_FAMILY)]
        exact, censored = o[o.relation == "="], o[o.relation == ">"]
        if len(exact):
            out[f"measured_{t}_IC50_nM"] = plog_median(exact.value_nM)
            out[f"measured_{t}_relation"] = "="
        elif len(censored):
            # A ">" is a floor on the off-target IC50 and therefore a floor on selectivity. It is
            # kept as a floor; collapsing it to its numeric part would invent a measurement.
            out[f"measured_{t}_IC50_nM"] = float(censored.value_nM.max())
            out[f"measured_{t}_relation"] = ">"
        else:
            out[f"measured_{t}_IC50_nM"], out[f"measured_{t}_relation"] = np.nan, ""
    return out


def folds(row):
    """Assay-matched selectivity folds, carrying the censoring through."""
    tg2 = row["measured_tg2_IC50_nM"]
    out = {}
    for t in OFF_TARGETS:
        off, rel = row[f"measured_{t}_IC50_nM"], row[f"measured_{t}_relation"]
        if not np.isfinite(tg2) or not np.isfinite(off) or not rel:
            out[f"measured_selectivity_vs_{t}_fold"] = np.nan
            out[f"measured_selectivity_vs_{t}"] = ""
            continue
        f = off / tg2
        out[f"measured_selectivity_vs_{t}_fold"] = round(f, 1)
        out[f"measured_selectivity_vs_{t}"] = f"{'>' if rel == '>' else ''}{f:.0f}x"
    return out


def ids(rows, smi):
    """The public record ids for one compound, so a reader can look it up."""
    r = rows[rows.smiles == smi]
    out = {}
    for prefix, col in (("CID", "pubchem_cid"), ("CHEMBL", "chembl_id"), ("BDBM", "bindingdb_id")):
        got = sorted({s for s in r.source_id.dropna().unique() if s.startswith(prefix)})
        out[col] = "|".join(got)
    out["references"] = "|".join(sorted(r.reference.dropna().astype(str).unique()))
    tiers = sorted(r.stereo_tier.dropna().unique())
    out["stereo_tier"] = "|".join(tiers)
    out["targets_measured"] = "|".join(sorted(r.target.dropna().unique()))
    out["n_measurements_all_targets"] = len(r)
    return out


def main():
    table = pd.read_csv(CANDIDATES).set_index("smiles")
    missing = [s for s in SHORTLIST if s not in table.index]
    assert not missing, f"shortlist compound absent from {CANDIDATES}: {missing}"
    cand = table.loc[SHORTLIST].reset_index()
    rows = measurements(cand.smiles.tolist())

    reserved = pd.read_csv(RESERVED)
    leaked = set(cand.smiles) & (set(reserved.structure_smiles) | set(reserved.flat_smiles))
    assert not leaked, f"a shortlist compound is in the reserved prospective set: {leaked}"

    patent = set()
    if os.path.exists(PATENT):
        p = pd.read_csv(PATENT)
        col = "smiles" if "smiles" in p.columns else p.columns[-1]
        patent = set(p[col].dropna())

    out = []
    for rank, (_, c) in enumerate(cand.iterrows(), start=1):
        rec = {"rank": rank, "role": ROLES[rank - 1]}
        rec.update(identity(c.smiles))
        rec["input_smiles"] = c.smiles
        rec["rgroup"] = c.rgroup
        rec["topology"] = c.topology
        rec.update(panel(rows, c.smiles))
        rec.update(folds(rec))
        rec.update(ids(rows, c.smiles))
        rec["in_reserved_prospective_set"] = c.smiles in (
            set(reserved.structure_smiles) | set(reserved.flat_smiles))
        rec["in_patent_set"] = c.smiles in patent
        rec["measured_solubility"] = ""        # no solubility measurement exists for any molecule
        rec["measured_permeability"] = ""      # in this project; adme_analysis.md section 3.1
        rec["measured_stability"] = ""
        rec["measured_cytotoxicity"] = ""
        out.append(rec)

    d = pd.DataFrame(out)
    # The shortlist's own consistency: the potency the dossier recomputes from the measurement
    # table must equal the one the series builder read from the label table.
    for _, r in d.iterrows():
        want = float(cand[cand.smiles == r.input_smiles].measured_IC50_nM.iloc[0])
        assert abs(r["measured_tg2_IC50_nM"] - want) < 0.51, (
            f"dossier recomputes {r['measured_tg2_IC50_nM']} where the series table says {want}")
    d.to_csv("results/candidate_dossier.csv", index=False)

    keep = ["smiles", "target", "endpoint", "relation", "value_nM", "is_censored", "assay_family",
            "assay_name", "assay_accession", "is_cell_free", "origin", "source", "reference",
            "source_id", "unit", "value_raw"]
    rows[keep].sort_values(["smiles", "target", "value_nM"]).to_csv(
        "results/candidate_measurements.csv", index=False)

    print(f"## {len(d)} compounds, identities\n")
    print(d[["rank", "measured_tg2_IC50_nM", "inchikey", "molecular_formula",
             "pubchem_cid"]].to_string(index=False))
    print(f"\n## assay-matched selectivity ({MATCHED_FAMILY}, one publication)\n")
    cols = ["rank", "measured_tg2_IC50_nM", "measured_tg2_cell_IC50_nM"]
    cols += [f"measured_selectivity_vs_{t}" for t in OFF_TARGETS]
    print(d[cols].to_string(index=False))
    print(f"\n## off-target potencies, nM\n")
    print(d[["rank"] + [f"measured_{t}_IC50_nM" for t in OFF_TARGETS]].to_string(index=False))
    print(f"\nwrote results/candidate_dossier.csv ({len(d)} rows), "
          f"results/candidate_measurements.csv ({len(rows)} measurements)")
    print(f"reserved prospective set: {len(leaked)} of {len(d)} shortlist compounds in it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
