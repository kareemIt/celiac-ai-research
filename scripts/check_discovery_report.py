"""Does every count in the discovery feasibility report still match the data it came from?

Same contract as scripts/check_paper.py, pointed at docs/discovery_feasibility_2026-11-25.md, and
reusing that script's `locate` so one matching rule applies everywhere. The report's argument is
almost entirely counts, and a count is exactly what survives a copy-paste while the table under it
changes.

Only the recomputable numbers are checked. Figures taken from publications, patents, clinical
trials, PDB entries or vendor pages are cited in the report and are not in any file here, so they
cannot be guarded this way; they are marked [E], [I] or [U] in the report instead.

Usage: python scripts/check_discovery_report.py
"""
import io
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from check_paper import locate  # noqa: E402

REPORT = "docs/discovery_feasibility_2026-11-25.md"
MEAS = "data/discovery/processed/tg2_discovery_v1_measurements.csv"
MOLS = "data/discovery/processed/tg2_discovery_v1_molecules.csv"
POTENCY = ("IC50", "KI", "KD", "EC50")


def claims():
    out = []
    m = pd.read_csv(MEAS, low_memory=False)
    mol = pd.read_csv(MOLS, low_memory=False)
    t = m[m.target == "tgm2"]
    new = t[~t.in_committed_720]

    out.append(("human TG2 molecules, union", t.flat_smiles.nunique(), 0))
    out.append(("new human TG2 molecules", new.flat_smiles.nunique(), 0))

    exact = new[(new.relation == "=") & new.value.notna()]
    pot = exact[exact.measure_type.astype(str).str.upper().isin(POTENCY)]
    out.append(("new molecules with an exact potency value", pot.flat_smiles.nunique(), 0))
    nmum = pot[pot.measure_type.astype(str).str.upper().isin(("IC50", "KI"))
               & pot.units.astype(str).isin(("nM", "uM"))]
    out.append(("new molecules with exact IC50 or Ki in nM/uM", nmum.flat_smiles.nunique(), 0))
    ki = exact[exact.measure_type.astype(str).str.upper() == "KI"]
    out.append(("new molecules with an exact Ki", ki.flat_smiles.nunique(), 0))

    reg = t[(t.relation == "=") & t.value.notna() & t.units.astype(str).isin(("nM", "uM"))]
    ic = reg[reg.measure_type.astype(str).str.upper() == "IC50"]
    both = reg[reg.measure_type.astype(str).str.upper().isin(("IC50", "KI"))]
    out.append(("exact IC50 in nM/uM, all molecules", ic.flat_smiles.nunique(), 0))
    out.append(("exact IC50 or Ki in nM/uM, all molecules", both.flat_smiles.nunique(), 0))
    out.append(("references behind the new quantitative molecules",
                both[~both.in_committed_720].reference.nunique(), 0))

    # per-source new-molecule counts quoted in the section 1 table
    for src, label in (("bindingdb", "BindingDB"), ("pubchem", "PubChem")):
        s = new[new.source == src]
        out.append((f"{label} new TG2 molecules", s.flat_smiles.nunique(), 0))

    # the family table
    for target in ("tgm1", "tgm3", "tgm6", "f13a1"):
        g = mol[mol.target == target]
        out.append((f"{target} molecules", g.flat_smiles.nunique(), 0))
        out.append((f"{target} new vs the 720", int((~g.in_committed_720).sum()), 0))

    # the audit table and the stereo-duplicate counts
    a = pd.read_csv("results/discovery_audit.csv")
    row = a[(a.source == "chembl") & (a.target == "tgm2")].iloc[0]
    out.append(("ChEMBL TG2 activities", int(row.rows_fetched), 0))
    out.append(("ChEMBL TG2 molecules outside the committed set", int(row.new_molecules), 0))
    bd = a[(a.source == "bindingdb") & (a.target == "tgm2")].iloc[0]
    out.append(("BindingDB TG2 measurements", int(bd.rows_fetched), 0))
    out.append(("BindingDB TG2 molecules", int(bd.molecules), 0))

    d = pd.read_csv("results/stereo_dupes.csv")
    out.append(("straddling pairs", int(d.dup_groups_straddling_test.max()), 0))
    out.append(("seeds checked", int(d.seed.nunique()), 0))
    return out


def main():
    text = io.open(REPORT, encoding="utf-8").read()
    bad = []
    print(f"{'claim':<52}{'computed':>10}  hits  verdict")
    for c in claims():
        needle, hits, _ = locate(c, text)
        soft = hits > 2 or len(needle) <= 3
        print(f"{c[0]:<52}{needle:>10}  {hits:>4}  "
              f"{'MISSING' if not hits else ('weak' if soft else 'ok')}")
        if not hits:
            bad.append((c[0], needle))
    if bad:
        print("\nFAIL: these computed values do not appear in the report:")
        for label, s in bad:
            print(f"  {label} = {s}")
        return 1
    print(f"\nOK: all {len(claims())} recomputed values appear in {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
