"""Are the patent's potent compounds new, and is their potency comparable to ZED1227's?

Stage D2 (2026-11-25). WO 2025/008627 A1 reports three compounds below ZED1227's published 53 nM
(Ex-18 at 8, Ex-17 at 9, Ex-4 at 12 nM) and a four-enzyme panel in which Ex-4 is roughly
4,000-fold selective over FXIIIa. Two questions follow, and this script answers the one that can
be answered mechanically.

**Is it new?** Each structure resolved from the patent is looked up by InChIKey in ChEMBL and
PubChem, and checked against the committed 720-molecule set and the discovery dataset. A compound
already in our data is not a new candidate; a compound in ChEMBL with activity data is not a new
disclosure.

**Is the potency comparable?** Not mechanically answerable, and the answer is no. The conditions
are printed here side by side, from the patent's own methodology section and from
`docs/zed1227_analysis.md`, because for an irreversible covalent inhibitor an apparent IC50 is a
function of pre-incubation and assay time and is not a constant of the compound. The numbers are
reported as what each source measured, never as a ranking of therapeutic effect.

Usage: python scripts/analyse_patent_candidates.py
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import identity, tg2  # noqa: E402

RESOLVED = "data/discovery/processed/opsin_resolved.csv"
TABLES = "data/discovery/raw/patents/WO2025008627A1_tables.csv"
V2 = "data/discovery/processed/tg2_discovery_v2_structures.csv"

# Both assays, quoted from their own methods sections. Kept as data so the report and the script
# cannot drift apart.
CONDITIONS = {
    "WO 2025/008627 A1 (Table 23)": {
        "readout": "biotin-cadaverine incorporation into N,N'-dimethylcasein, ELISA/ABTS at 405 nm",
        "enzyme": "recombinant human TG2, 400 ng/mL",
        "buffer": "50 mM Tris-HCl pH 7.4, 10 mM CaCl2, 1 mM DTT",
        "substrate": "0.1 mM biotin-cadaverine, dimethylcasein immobilised on the plate",
        "time": "90 min at 37 C",
        "pre_incubation": "none described",
    },
    "ZED1227 53 nM (Buchold 2022, via docs/zed1227_analysis.md)": {
        "readout": "fluorescent transamidation, dansylcadaverine (DCC)",
        "enzyme": "human TG2",
        "buffer": "pH 8.0",
        "substrate": "3.8 uM N,N-dimethylcasein",
        "time": "read 30 min at 37 C",
        "pre_incubation": "none described",
    },
}


def get(url):
    for i in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(1.5 * (i + 1))
    return None


def in_chembl(key):
    d = get("https://www.ebi.ac.uk/chembl/api/data/molecule.json"
            f"?molecule_structures__standard_inchi_key={urllib.parse.quote(key)}&limit=1")
    if not d or not d["page_meta"]["total_count"]:
        return None
    m = d["molecules"][0]
    return m["molecule_chembl_id"]


def in_pubchem(key):
    d = get("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/"
            f"{urllib.parse.quote(key)}/cids/JSON")
    cids = (d or {}).get("IdentifierList", {}).get("CID", [])
    return cids[0] if cids else None


def main():
    r = pd.read_csv(RESOLVED)
    r = r[r.validated.astype(str).str.lower() == "true"]
    tabs = pd.read_csv(TABLES)
    tg2_ic50 = tabs[(tabs.target == "TG2")].set_index("compound")

    committed = tg2.combined("classification", blank_qualifier=tg2.policy_for("tg2v2"))
    held = {identity.identify(x)["inchikey"] for x in committed.smiles}
    v2 = pd.read_csv(V2, low_memory=False)
    v2_keys = set(v2[v2.target == "tgm2"].structure_id.dropna())

    print("=== the resolved patent compounds, and whether they are new\n")
    rows = []
    for x in r.itertuples():
        key = x.structure_id
        ic50 = tg2_ic50.value_nM.get(x.label)
        chembl = in_chembl(key)
        time.sleep(0.2)
        cid = in_pubchem(key)
        time.sleep(0.2)
        rec = {"label": x.label, "tg2_ic50_nM": ic50, "inchikey": key,
               "in_committed_720": key in held, "in_discovery_v2": key in v2_keys,
               "chembl_id": chembl, "pubchem_cid": cid,
               "smiles": x.structure_smiles}
        rows.append(rec)
        print(f"{x.label:<7} IC50 {str(ic50):>6} nM   committed720={rec['in_committed_720']}  "
              f"discovery_v2={rec['in_discovery_v2']}  ChEMBL={chembl}  PubChem CID={cid}")
    t = pd.DataFrame(rows)
    t.to_csv("results/patent_candidate_check.csv", index=False)

    print("\n=== the three compounds reported below ZED1227's 53 nM")
    best = tg2_ic50[pd.to_numeric(tg2_ic50.value_nM, errors="coerce") < 53].sort_values("value_nM")
    for x in best.itertuples():
        res = t[t.label == x.Index]
        state = ("structure resolved and validated" if len(res)
                 else "structure NOT resolved: drawing only, see patent_compounds.csv")
        print(f"  {x.Index:<7} {x.value_nM:>5} nM   {state}")

    print("\n=== are the two IC50 numbers comparable? The conditions, side by side\n")
    c = pd.DataFrame(CONDITIONS).T
    print(c.to_string())
    print("""
They are not comparable. Three differences each move an apparent IC50 on their own, and all three
differ here: the readout and substrate system (plate-bound dimethylcasein with biotin-cadaverine
against a dansylcadaverine fluorescence assay), the pH (7.4 against 8.0), and above all the assay
time (90 min against 30 min). Every compound in this patent carries an acrylamide warhead and is
therefore an irreversible inhibitor, for which apparent IC50 falls as incubation lengthens -- it is
not a constant of the compound. A three-fold longer assay can account for a large part of a
three- to six-fold difference in reported IC50 without any difference in the chemistry.

What can be said: these compounds are potent against TG2 in the assay the patent used, and the
Table 28 panel shows selectivity over FXIIIa, TG1 and TG3 of the order of 1,000x for Ex-4 within
that panel. Even the panel is not single-assay -- the patent runs FXIIIa and TG1 on a commercial
Covalab microassay and TG3 on a fluorescent assay, and says it repeated some TG2 measurements on
the Covalab assay "for comparable purposes", so the ratios mix readouts. None of this is evidence
about therapeutic effectiveness, which depends on gut-restricted exposure, selectivity in cells,
and safety -- the axis docs/adme_analysis.md identified as the one that actually distinguishes
ZED1227.""")
    print("\nwrote results/patent_candidate_check.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
