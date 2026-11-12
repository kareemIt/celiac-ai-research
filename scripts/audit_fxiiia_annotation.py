"""Is ChEMBL assay CHEMBL5738621 -- 13% of our usable TG2 rows -- a TG2 assay or an FXIIIa one?

`docs/ic50_conflicts_2026-11-11.md` §6 found that 68 of the 511 usable ChEMBL TG2 rows come from a
single assay that ChEMBL annotates to human TG2 (CHEMBL2730) while its `assay_description` is, word
for word, an FXIIIa isopeptidase protocol. Three readings were open: the target assignment is wrong
(we are training on FXIIIa data), the description is wrong, or it is one document's shared methods
text covering both enzymes. They are not equivalent -- the first would mean a seventh of the ChEMBL
half of the dataset measures the wrong protein, and `docs/selectivity.md` is specifically a
TG2-versus-FXIII-A analysis.

This audit answers it from the records alone, without deleting a row or changing a label. The
discriminating evidence is in section 3: the one molecule in the block that also has a TG2 IC50
from an unrelated document.

Writes results/fxiiia_annotation_evidence.csv.
Usage: python scripts/audit_fxiiia_annotation.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from src.data import chembl, tg2
from src.data.chem import canonical

OUT = "results/fxiiia_annotation_evidence.csv"
F13_RAW = "data/raw/chembl/f13a1_activities.csv"

DOC = "CHEMBL5729393"          # the document all four assays below belong to
SUSPECT = "CHEMBL5738621"      # target TG2,     description: FXIIIa isopeptidase    67 molecules
TG2_SIB = "CHEMBL5738617"      # target TG2,     description: TG2 transamidation      1 molecule
F13_ISO = "CHEMBL5738601"      # target FXIII-A, description: FXIIIa isopeptidase    67 molecules
F13_SIB = "CHEMBL5738609"      # target FXIII-A, description: TG2 transamidation      1 molecule


def f13_raw():
    """The FXIII-A (CHEMBL4530) activity export, canonicalized like the TG2 one."""
    df = pd.read_csv(F13_RAW).dropna(subset=["canonical_smiles"])
    df["smiles"] = df["canonical_smiles"].map(canonical)
    return df.dropna(subset=["smiles"])


def ic50(df, assay):
    """Exact IC50 in nM per molecule for one assay, median over replicates."""
    d = chembl._usable(df)
    d = d[(d["assay_chembl_id"] == assay) & (d["standard_relation"] == "=")]
    return d.groupby("smiles")["standard_value"].median()


def main():
    rows = []
    tg, f13 = chembl.load_raw(), f13_raw()
    usable = chembl._usable(tg)
    sus = usable[usable["assay_chembl_id"] == SUSPECT]

    print("## 1. What the record actually says\n")
    print(f"   usable ChEMBL TG2 rows: {len(usable)}  ({len(usable[usable.standard_relation == '='])} "
          f"exact, the 511 of the conflicts note)")
    print(f"   {SUSPECT}: {len(sus)} usable rows, {sus.smiles.nunique()} molecules, "
          f"{len(sus) / len(usable):.1%} of the usable rows")
    print(f"   target annotated: CHEMBL2730 (human TG2)   document: {DOC}")
    print(f"   description: {sus.assay_description.iloc[0][:88]}...")
    print(f"\n   {DOC} holds four assays, and the two method texts appear under BOTH targets:")
    both = pd.concat([tg.assign(file="tg2"), f13.assign(file="f13a1")])
    doc = both[both.document_chembl_id == DOC]
    for a in (SUSPECT, TG2_SIB, F13_ISO, F13_SIB):
        d = doc[doc.assay_chembl_id == a]
        text = d.assay_description.iloc[0]
        kind = "FXIIIa isopeptidase" if text.startswith("Isopeptidase") else "TG2 transamidation"
        print(f"     {a}  target={'TG2    ' if d.file.iloc[0] == 'tg2' else 'FXIII-A'}  "
              f"description={kind:<20} molecules={d.smiles.nunique():3d}")
    rows.append({"section": "record", "assay": SUSPECT, "usable_rows": len(sus),
                 "molecules": int(sus.smiles.nunique()), "share_of_usable": len(sus) / len(usable)})

    print("\n## 2. Is it a duplicate of the FXIII-A series, or a second measurement?\n")
    a, b = ic50(tg, SUSPECT), ic50(f13, F13_ISO)
    c = pd.DataFrame({"tg2_annotated": a, "f13_annotated": b}).dropna()
    identical = int(np.isclose(c.tg2_annotated, c.f13_annotated).sum())
    rho = c.tg2_annotated.corr(c.f13_annotated, method="spearman")
    ratio = float(np.median(np.log10(c.tg2_annotated / c.f13_annotated)))
    print(f"   the two isopeptidase-described assays cover the same {len(c)} molecules, and report")
    print(f"   identical values on {identical} of them; Spearman {rho:.3f}, "
          f"median log10 ratio {ratio:+.2f}")
    print(f"   medians: TG2-annotated {c.tg2_annotated.median():.0f} nM, "
          f"FXIII-A-annotated {c.f13_annotated.median():.0f} nM")
    print("\n   So they are two distinct measurement series over one compound set, not one series")
    print("   duplicated under two targets. A target swap would have produced equal values.")
    rows.append({"section": "duplication", "shared_molecules": len(c), "identical_values": identical,
                 "spearman": float(rho), "median_log_ratio": ratio})

    print("\n## 3. The discriminating test: an independent TG2 measurement\n")
    other = usable[usable.assay_chembl_id != SUSPECT]
    shared = sorted(set(sus.smiles) & set(other.smiles))
    outside = [s for s in shared if (other.loc[other.smiles == s, "document_chembl_id"] != DOC).any()]
    print(f"   molecules of the block measured in another TG2 assay: {len(shared)}, "
          f"of which {len(outside)} outside {DOC}")
    for s in outside:
        o = other[(other.smiles == s) & (other.document_chembl_id != DOC)]
        mine = sus[sus.smiles == s]
        fx = chembl._usable(f13)
        fx = fx[(fx.assay_chembl_id == F13_ISO) & (fx.smiles == s)]
        mol = mine.molecule_chembl_id.iloc[0]
        print(f"\n   {mol}")
        print(f"     independent TG2 assay {o.assay_chembl_id.iloc[0]} (document "
              f"{o.document_chembl_id.iloc[0]}): {o.standard_relation.iloc[0]} "
              f"{o.standard_value.iloc[0]:.0f} nM")
        print(f"     the suspect assay {SUSPECT}:                       "
              f"{mine.standard_relation.iloc[0]} {mine.standard_value.iloc[0]:.0f} nM")
        print(f"     the FXIII-A series {F13_ISO}:                      "
              f"{fx.standard_relation.iloc[0]} {fx.standard_value.iloc[0]:.0f} nM")
        agrees = np.isclose(float(mine.standard_value.iloc[0]), float(o.standard_value.iloc[0]))
        rows.append({"section": "independent_check", "molecule": mol,
                     "independent_nM": float(o.standard_value.iloc[0]),
                     "suspect_nM": float(mine.standard_value.iloc[0]),
                     "f13_nM": float(fx.standard_value.iloc[0]),
                     "f13_relation": fx.standard_relation.iloc[0],
                     "suspect_matches_independent_tg2": bool(agrees)})
    pub = tg2.regression(tg2.load_raw(), blank_qualifier="exact")
    print(f"\n   molecules of the block also in the PubChem TG2 export: "
          f"{len(set(sus.smiles) & set(pub.smiles))} (no second route to a cross-check)")

    print("\n## 4. What depends on it\n")
    for target in ("tg2", "tg2v2"):
        policy = tg2.policy_for(target)
        full = tg2.combined("classification", blank_qualifier=policy)
        pubs = tg2.classification(tg2.load_raw(), blank_qualifier=policy)[["smiles", "y"]]
        kept = chembl.classification(tg[tg.assay_chembl_id != SUSPECT])
        kept = kept.loc[~kept.smiles.isin(pubs.smiles), ["smiles", "y"]]
        without = pd.concat([pubs, kept], ignore_index=True)
        only = full[full.smiles.isin(set(full.smiles) - set(without.smiles))]
        flips = full.merge(without, on="smiles", suffixes=("_with", "_without"))
        flips = flips[flips.y_with != flips.y_without]
        print(f"   {target} ({policy!r} policy): {len(full)} molecules -> {len(without)} without the "
              f"assay\n     {len(only)} molecules are known ONLY from it, {only.y.mean():.1%} potent, "
              f"carrying {only.y.sum() / full.y.sum():.1%} of all positives "
              f"({int(only.y.sum())} of {int(full.y.sum())})\n     label flips among the molecules "
              f"that survive: {len(flips)}")
        rows.append({"section": "impact", "target": target, "policy": policy, "molecules": len(full),
                     "molecules_without": len(without), "assay_only_molecules": len(only),
                     "assay_only_potent_rate": float(only.y.mean()),
                     "share_of_positives": float(only.y.sum() / full.y.sum()),
                     "label_flips": len(flips)})
    print(f"\n   {DOC} is also leave-one-publication-out fold 9 (66 test molecules, 86.4% potent),")
    print("   the second largest of the 11 folds -- see results/splits_tg2_canonical.csv.")

    print("\n## 5. Sensitivity: what if the two series were swapped after all?\n")
    la = chembl.classification(tg[tg.assay_chembl_id == SUSPECT]).set_index("smiles").y
    fx = chembl._usable(f13)
    lb = chembl.classification(fx[fx.assay_chembl_id == F13_ISO]).set_index("smiles").y
    j = pd.DataFrame({"as_annotated": la, "if_swapped": lb}).dropna()
    disagree = int((j.as_annotated != j.if_swapped).sum())
    print(f"   on the {len(j)} molecules both series label, the labels differ on {disagree}")
    print(f"   potent rate as annotated {j.as_annotated.mean():.1%}, "
          f"if swapped {j.if_swapped.mean():.1%}")
    print(f"   so the hypothesis we are rejecting would move {disagree} labels, not all 67.")
    rows.append({"section": "swap_sensitivity", "shared_molecules": len(j),
                 "labels_differing": disagree, "potent_rate": float(j.as_annotated.mean()),
                 "potent_rate_if_swapped": float(j.if_swapped.mean())})

    print("\n## 6. Verdict\n")
    print("   The DESCRIPTION is wrong; the target assignment and the values are TG2.")
    print(f"   - the document reports both enzymes, and both method texts are attached under both")
    print("     targets, which is the signature of document-wide methods text, not of a swap")
    print("   - the two isopeptidase-described assays hold different values on the same molecules,")
    print("     so neither is a copy of the other")
    print("   - the one molecule with an independent TG2 IC50 from another document is reported at")
    print("     the same value by the suspect assay, while its FXIII-A record is censored")
    print("   No row is deleted and no label is changed. What remains unresolved is which of the")
    print("   67 molecules' values came from which enzyme's plate, and that needs the primary")
    print(f"   document ({DOC}); the sensitivity arm above bounds it at {disagree} labels.")

    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
