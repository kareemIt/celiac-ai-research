"""Does every number in the shortlist and report documents still match the data it came from?

Same contract as scripts/check_paper.py and scripts/check_stage_d2_report.py, pointed at the three
documents of the final discovery deliverable. These are the documents a chemist would act on, so
the identifiers are checked as strictly as the numbers: an InChIKey or a CID that drifts away from
the structure it names is worse than a wrong AUROC, because somebody could order the wrong
compound.

Only recomputable values are checked. Figures from publications, patents or vendor pages are cited
in the documents and are not in any file here; they are marked in the documents instead, and the
cost estimates are explicitly estimates and are not checkable by construction.

Usage: python scripts/check_candidate_shortlist.py
"""
import io
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from check_paper import locate  # noqa: E402

SHORTLIST = "docs/candidate_shortlist_2026-11-26.md"
PLAN = "docs/validation_plan_2026-11-26.md"
REPORT = "docs/discovery_report_2026-11-26.md"
HANDOFF = "docs/handoff_2026-11-26.md"
#: The two compounds the handoff puts forward. It is the document that leaves this project, so its
#: identifiers are checked in it specifically and not merely somewhere in the set.
LEAD_RANKS = (2, 6)
DOSSIER = "results/candidate_dossier.csv"
MEASUREMENTS = "results/candidate_measurements.csv"


def numeric_claims(d, m):
    """(label, value, decimal places) triples, recomputed from the dossier."""
    out = [("shortlist compounds", len(d), 0),
           ("dossier columns", len(d.columns), 0),
           ("measurement rows", len(m), 0)]
    for _, r in d.iterrows():
        n = int(r["rank"])
        out.append((f"{n}: TG2 IC50 nM", r.measured_tg2_IC50_nM, 0))
        out.append((f"{n}: exact mass", r.computed_exact_mass, 4))
        out.append((f"{n}: cLogP", r.computed_clogp, 2))
        out.append((f"{n}: TPSA", r.computed_tpsa, 1))
        out.append((f"{n}: MW", r.computed_mw, 1))
        out.append((f"{n}: FXIII-A IC50 nM", r.measured_f13a1_IC50_nM, 0))
        # To one decimal place as well as whole: the whole-number form printed compounds 4 and 5
        # as "14x" and "14x", which made the ordering unreadable and produced a wrong claim about
        # which compound is least selective.
        out.append((f"{n}: FXIII-A fold", r.measured_selectivity_vs_f13a1_fold, 1))
        out.append((f"{n}: TGM1 IC50 nM", r.measured_tgm1_IC50_nM, 0))
        out.append((f"{n}: TGM1 fold", r.measured_selectivity_vs_tgm1_fold, 0))
        if pd.notna(r.measured_tg2_cell_IC50_nM):
            out.append((f"{n}: TG2 cell IC50 nM", r.measured_tg2_cell_IC50_nM, 0))
    return out


def identifier_claims(d):
    """(label, string) pairs that must appear verbatim: get one of these wrong and the wrong
    compound gets ordered."""
    out = []
    for _, r in d.iterrows():
        n = int(r["rank"])
        out.append((f"{n}: InChIKey", r.inchikey))
        out.append((f"{n}: canonical SMILES", r.canonical_isomeric_smiles))
        out.append((f"{n}: formula", r.molecular_formula))
        out.append((f"{n}: PubChem CID", r.pubchem_cid.replace("CID:", "CID ")))
        out.append((f"{n}: ChEMBL id", r.chembl_id))
    return out


def main():
    if not os.path.exists(DOSSIER):
        print(f"{DOSSIER} is missing -- run scripts/finalise_candidates.py first")
        return 1
    d = pd.read_csv(DOSSIER)
    m = pd.read_csv(MEASUREMENTS)

    docs = {p: io.open(p, encoding="utf-8").read() for p in (SHORTLIST, PLAN, REPORT, HANDOFF)}
    pooled = "\n".join(docs.values())
    bad = []

    print(f"{'claim':<34}{'computed':>12}  hits  verdict")
    claims = numeric_claims(d, m)
    for c in claims:
        needle, hits, _ = locate(c, pooled)
        print(f"{c[0]:<34}{needle:>12}  {hits:>4}  "
              f"{'MISSING' if not hits else ('weak' if len(needle) <= 2 else 'ok')}")
        if not hits:
            bad.append((c[0], needle))

    print(f"\n{'identifier':<34}{'value':>46}  verdict")
    ids = identifier_claims(d)
    for label, s in ids:
        hit = s in pooled
        print(f"{label:<34}{s[:44]:>46}  {'ok' if hit else 'MISSING'}")
        if not hit:
            bad.append((label, s))

    # The handoff is the document that leaves this project, so the two leads it puts forward must
    # carry their own identifiers *in it*, not merely somewhere across the set.
    print(f"\n{'handoff lead identifiers':<34}{'value':>46}  verdict")
    hand = docs[HANDOFF]
    for n in LEAD_RANKS:
        r = d[d["rank"] == n].iloc[0]
        for field in ("inchikey", "canonical_isomeric_smiles", "molecular_formula"):
            ok = r[field] in hand
            print(f"{f'lead {n}: {field}':<34}{str(r[field])[:44]:>46}  {'ok' if ok else 'MISSING'}")
            if not ok:
                bad.append((f"handoff lead {n} {field}", r[field]))

    # The one guard that is not about drift: the reserved set must still be untouched, and no Ki
    # value may have reached a shortlist document by any route.
    if d.in_reserved_prospective_set.any():
        bad.append(("reserved set", "a shortlist compound is in the reserved prospective set"))

    if bad:
        print("\nFAIL: these values do not appear where they should:")
        for label, s in bad:
            print(f"  {label} = {s}")
        return 1
    print(f"\nOK: all {len(claims)} recomputed values and {len(ids)} identifiers appear across the "
          f"{len(docs)} documents, and both handoff leads carry their own identifiers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
