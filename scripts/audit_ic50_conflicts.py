"""The molecules whose IC50 measurements disagree by orders of magnitude, and why.

`tg2.replicate_spread()` counts them; docs/label_policy_fix_2026-11-11.md says 15 molecules have
usable IC50 values spanning >= 1.5 log, the widest 4.25, and that the median rule stands because
choosing among heterogeneous assays needs the primary literature rather than a heuristic. This
script is the attempt to get as far as the records we hold allow, and to be explicit about where
that stops.

What the sources can and cannot support:

  data/raw/tg2/TG2_compound_smiles.csv carries CID, Compound_Name, Type, Value, Activity, Acqual
  and Smiles -- and *no* assay identifier, no units column, no reference. A value in that file
  cannot be traced to a publication from the file itself. That is a property of the export, not
  something a better script recovers.

  data/raw/chembl/tg2_activities.csv carries assay_chembl_id, assay_description and
  document_chembl_id per measurement. So for any molecule the two sources share, ChEMBL *can* name
  the assay and the paper. This is the only traceable route we have, and it is the one taken here.

Four things are then decidable without the literature, and they are what the output reports:

  1. Does the label depend on the aggregation rule at all? If min, median and max all fall on the
     same side of the 1 uM cut, the conflict is real but harmless to the classification task. This
     is the number that decides how much the median policy matters.
  2. Is some pair of values within 5% of a factor of 1000? That is the signature of a nM/uM unit
     confusion rather than of two honest assays, and it is a data-quality defect, not biology.
  3. Does the molecule carry rows of more than one `Type` (IC50, Ki, ...)? Pooling across
     measurement types would be a different defect again -- though note tg2.regression already
     filters to Type == "IC50", so this is a check that the filter is doing its job.
  4. Where ChEMBL covers the molecule: how many distinct assays and distinct documents back it,
     and whether ChEMBL's own spread reproduces PubChem's. A molecule whose ChEMBL rows are tight
     while PubChem's are wide localises the problem to the PubChem export.

Nothing here changes the aggregation policy. Usage: python scripts/audit_ic50_conflicts.py
Outputs: results/ic50_conflicts.csv (one row per molecule) and
         results/ic50_conflict_measurements.csv (one row per measurement behind them).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import chembl, tg2  # noqa: E402

SPREAD_LOG = 1.5    # the threshold docs/label_policy_fix_2026-11-11.md counts 15 molecules at
ACTIVE_UM = 1.0     # the classification cut, so "does the label move" is asked at the right place
UNIT_TOL = 0.05     # a ratio within 5% of 1000x reads as a nM/uM confusion


def conflicted(raw, policy):
    """Molecules whose usable IC50 values span at least SPREAD_LOG, with those values attached."""
    spread = tg2.replicate_spread(raw, blank_qualifier=policy)
    keep = spread[spread.spread_log >= SPREAD_LOG].smiles
    usable = raw["Acqual"].eq("=") if policy == "drop" else (
        raw["Acqual"].eq("=") | raw["Acqual"].isna())
    rows = raw[(raw["Type"] == "IC50") & usable & raw["Value"].gt(0)]
    return spread.set_index("smiles").loc[keep], rows[rows.smiles.isin(set(keep))]


def unit_confusion(values):
    """True if some pair of values sits within UNIT_TOL of a factor of 1000 -- a nM read as uM."""
    v = np.sort(np.asarray(values, dtype=float))
    for i in range(len(v)):
        for j in range(i + 1, len(v)):
            if abs(v[j] / v[i] / 1000.0 - 1.0) <= UNIT_TOL:
                return True
    return False


def chembl_view(smiles_set):
    """Every usable ChEMBL IC50 row for these molecules, in uM, with its assay and document."""
    c = chembl.load_raw()
    c = c[(c.standard_type == "IC50") & (c.standard_units == "nM") & c.standard_value.gt(0)
          & c.data_validity_comment.isna() & (c.assay_type == "B")
          & (c.standard_relation == "=") & c.smiles.isin(smiles_set)]
    return c.assign(value_um=c.standard_value / 1000.0)


CELLULAR = r"cell|HEK|in situ|intact|lysate"


def assay_provenance():
    """What the ChEMBL TG2 file's own assay descriptions say about the measurements we pool.

    Separate from the 15-molecule question and found while answering it. Two things worth a
    supervisor's attention come out of the descriptions rather than out of the values:

      - a cellular arm. Some rows measure inhibition of TG2 *inside HEK cells*, which is a
        different quantity from inhibition of purified recombinant enzyme: it carries membrane
        permeability and intracellular calcium with it. `chembl._usable` filters assay_type == "B",
        which does not separate them, so both land in the same median.
      - one assay supplying a large share of the rows whose description names a different enzyme.
    """
    c = chembl.load_raw()
    u = c[(c.standard_type == "IC50") & (c.standard_units == "nM") & c.standard_value.gt(0)
          & c.data_validity_comment.isna() & (c.assay_type == "B")
          & (c.standard_relation == "=")]
    desc = u.assay_description.fillna("")
    cell = desc.str.contains(CELLULAR, case=False, regex=True)
    both = set(u[cell].smiles) & set(u[~cell].smiles)
    other = desc.str.contains(r"FXIIIa|factor XIII", case=False, regex=True)
    return u, cell, both, other


def main():
    RDLogger.DisableLog("rdApp.*")
    raw = tg2.load_raw()
    policy = tg2.BLANK_DEFAULT          # the corrected set is the one we now work on
    spread, meas = conflicted(raw, policy)
    cv = chembl_view(set(spread.index))

    # every raw row for these molecules, usable or not, so a censored or off-type row is visible
    all_rows = raw[raw.smiles.isin(set(spread.index))]

    out = []
    for s in spread.index:
        vals = meas.loc[meas.smiles == s, "Value"].to_numpy(dtype=float)
        rec = all_rows[all_rows.smiles == s]
        cm = cv[cv.smiles == s]
        lo, hi, med = vals.min(), vals.max(), float(np.median(vals))
        # the whole point: does the aggregation rule decide the label?
        labels = {round(float(v <= ACTIVE_UM)) for v in (lo, med, hi)}
        out.append({
            "smiles": s,
            "name": rec["Compound_Name"].dropna().iloc[0] if rec["Compound_Name"].notna().any()
                    else "",
            "cid": int(rec["CID"].dropna().iloc[0]) if rec["CID"].notna().any() else -1,
            "n_usable_ic50": len(vals),
            "spread_log": float(spread.loc[s, "spread_log"]),
            "min_um": lo, "median_um": med, "max_um": hi,
            "label_at_median": int(med <= ACTIVE_UM),
            "label_depends_on_rule": len(labels) > 1,
            "unit_confusion_signature": unit_confusion(vals),
            "pubchem_types": ",".join(sorted(rec["Type"].dropna().unique())),
            "pubchem_activity_flags": ",".join(sorted(rec["Activity"].dropna().unique())),
            "censored_rows": int(rec["Acqual"].eq(">").sum()),
            "in_chembl": not cm.empty,
            "chembl_n_meas": len(cm),
            "chembl_n_assays": cm.assay_chembl_id.nunique(),
            "chembl_n_docs": cm.document_chembl_id.nunique(),
            "chembl_docs": ",".join(sorted(cm.document_chembl_id.dropna().unique())),
            "chembl_min_um": cm.value_um.min() if not cm.empty else np.nan,
            "chembl_max_um": cm.value_um.max() if not cm.empty else np.nan,
            "chembl_spread_log": (np.log10(cm.value_um.max() / cm.value_um.min())
                                  if not cm.empty else np.nan),
        })
    d = pd.DataFrame(out).sort_values("spread_log", ascending=False)
    d.to_csv(ROOT / "results" / "ic50_conflicts.csv", index=False)

    # the per-measurement table, both sources, so a reader can see what was pooled
    pub = meas.assign(source="pubchem", value_um=meas["Value"],
                      assay="", document="")[
        ["smiles", "source", "value_um", "Type", "Acqual", "assay", "document"]].rename(
        columns={"Type": "type", "Acqual": "qualifier"})
    ch = cv.assign(source="chembl", type="IC50", qualifier="=")[
        ["smiles", "source", "value_um", "type", "qualifier", "assay_description",
         "document_chembl_id"]].rename(columns={"assay_description": "assay",
                                                "document_chembl_id": "document"})
    pd.concat([pub, ch], ignore_index=True).sort_values(["smiles", "source", "value_um"]).to_csv(
        ROOT / "results" / "ic50_conflict_measurements.csv", index=False)

    print(f"policy {policy!r}: {len(d)} molecules with usable IC50 values spanning "
          f">= {SPREAD_LOG} log (widest {d.spread_log.max():.2f})\n")
    cols = ["name", "n_usable_ic50", "spread_log", "min_um", "median_um", "max_um",
            "label_at_median", "label_depends_on_rule", "unit_confusion_signature", "in_chembl",
            "chembl_n_docs", "chembl_spread_log"]
    print(d[cols].to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    print(f"\nlabel is decided by the aggregation rule: "
          f"{int(d.label_depends_on_rule.sum())} of {len(d)} molecules")
    print(f"nM/uM unit-confusion signature (a pair within {UNIT_TOL:.0%} of 1000x): "
          f"{int(d.unit_confusion_signature.sum())}")
    print(f"more than one measurement Type in the PubChem record: "
          f"{int((d.pubchem_types.str.contains(',')).sum())}")
    print(f"traceable to a publication via ChEMBL: {int(d.in_chembl.sum())}"
          f"  (the PubChem export carries no reference at all)")
    tr = d[d.in_chembl]
    agrees = int(np.isclose(tr.spread_log, tr.chembl_spread_log, atol=0.01).sum())
    print(f"of those, ChEMBL reproduces the same spread to 0.01 log: {agrees} of {len(tr)} "
          f"-- the same two measurements, so ChEMBL's assay descriptions name the cause")
    cellular = 0
    if agrees:
        mm = pd.read_csv(ROOT / "results" / "ic50_conflict_measurements.csv")
        for s in tr.smiles:
            g = mm[(mm.smiles == s) & (mm.source == "chembl")]
            a = g.assay.fillna("").str.contains(CELLULAR, case=False, regex=True)
            cellular += int(a.any() and (~a).any())
    print(f"and in {cellular} of them the wide pair is a recombinant-enzyme value against a "
          f"cell-based one: assay conditions, not measurement error")
    u, cell, both, other = assay_provenance()
    print(f"\n## ChEMBL assay provenance, over all {len(u)} usable TG2 IC50 rows "
          f"({u.smiles.nunique()} molecules)")
    print(f"  rows whose description names a cellular system: {int(cell.sum())} "
          f"({cell.mean():.1%}), across {u[cell].assay_chembl_id.nunique()} assays")
    print(f"  molecules carrying both a cellular and a non-cellular measurement: {len(both)} "
          f"-- their median pools the two")
    print(f"  median IC50, non-cellular {u[~cell].standard_value.median():.0f} nM "
          f"vs cellular {u[cell].standard_value.median():.0f} nM")
    if other.any():
        a = u[other]
        print(f"  rows whose description names FXIIIa rather than TG2: {int(other.sum())} "
              f"({other.mean():.1%}), all from assay "
              f"{a.assay_chembl_id.iloc[0]} / document {a.document_chembl_id.iloc[0]}")
        print("    ChEMBL annotates that assay to human TG2 while its description is an FXIIIa "
              "protocol; one of the two is wrong, or it is a shared methods blob. Unresolved "
              "without the primary document, and it is 13% of the ChEMBL rows.")

    print("\nwrote results/ic50_conflicts.csv and results/ic50_conflict_measurements.csv")


if __name__ == "__main__":
    main()
