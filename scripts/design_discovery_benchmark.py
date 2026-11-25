"""Can the discovery data support a candidate-discovery benchmark, and how big are its folds?

Stage D2 (2026-11-25). The evaluation phase's finding was that the protocol decides the
conclusion, so the protocol for the discovery phase is specified before any model is fitted. This
script does not fit anything: it measures whether each proposed evaluation axis is *constructible*
from the data, and how many molecules and folds it would have.

The axes, and what each one needs:

  * **publication-held-out** -- a reference per measurement, and enough references that holding one
    out leaves a usable training set. Counted per endpoint.
  * **temporally held-out** -- a year per reference. Years are fetched for ChEMBL documents and for
    BindingDB PMIDs; a reference with no year cannot enter a temporal split, and is counted as
    such rather than imputed.
  * **unseen scaffolds** -- Murcko scaffolds, and how many molecules sit in scaffolds that appear
    only once (a scaffold-held-out fold cannot be built from singletons alone).
  * **early enrichment** -- a potency threshold and both classes present, so that enrichment at
    1% and 5% of a ranked list is defined.
  * **potency ranking** -- enough exact values on a continuous scale within one endpoint.
  * **selectivity** -- molecules with both a TG2 and a family measurement of the same endpoint.
  * **prediction uncertainty** -- group structure for publication-wise conformal calibration, which
    paper section 5.13 found is the only recipe that held its coverage under shift.

It also marks the **reserved prospective set**: the structures the discovery pull adds beyond the
committed 720. Those are the only molecules this project has never fitted, selected or thresholded
on, so they are the one honest prospective test, and they are written out so that the training code
can be made to refuse them.

Writes results/discovery_benchmark.csv, results/discovery_reserved_prospective.csv and
data/discovery/processed/reference_years.csv.

Usage: python scripts/design_discovery_benchmark.py [--endpoint IC50] [--no-fetch]
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
RDLogger.DisableLog("rdApp.*")

MEAS = "data/discovery/processed/tg2_discovery_v2_measurements.csv"
YEARS = "data/discovery/processed/reference_years.csv"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data/document"
POTENCY_CUT_NM = 1000.0          # the project's own 1 uM cut, carried over unchanged


def get(url, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read())
        except Exception:
            if i == tries - 1:
                return None
            time.sleep(2 * (i + 1))
    return None


def fetch_years(refs):
    """Publication year per reference identifier, for the two sources that can supply one."""
    rows = []
    chembl = sorted({r for r in refs if str(r).startswith("CHEMBL")})
    pmids = sorted({str(r).split(":", 1)[1] for r in refs if str(r).startswith("PMID:")
                    and str(r).split(":", 1)[1].strip()})
    print(f"fetching years for {len(chembl)} ChEMBL documents and {len(pmids)} PMIDs", flush=True)
    for doc in chembl:
        d = get(f"{CHEMBL}/{doc}.json")
        rows.append({"reference": doc, "year": (d or {}).get("year"),
                     "journal": (d or {}).get("journal"), "source": "chembl"})
        time.sleep(0.12)
    for i in range(0, len(pmids), 50):
        chunk = pmids[i:i + 50]
        q = " OR ".join(f"EXT_ID:{p}" for p in chunk)
        d = get(f"{EPMC}?query={urllib.parse.quote(q)}&format=json&pageSize=100")
        got = {r.get("pmid"): r for r in (d or {}).get("resultList", {}).get("result", [])}
        for p in chunk:
            r = got.get(p)
            rows.append({"reference": f"PMID:{p}",
                         "year": (r or {}).get("pubYear"),
                         "journal": ((r or {}).get("journalTitle") or None),
                         "source": "europepmc"})
        time.sleep(0.25)
    return pd.DataFrame(rows)


def scaffold(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else None


def main(endpoint, fetch):
    m = pd.read_csv(MEAS, low_memory=False)
    tg2 = m[m.target == "tgm2"]

    if fetch and not os.path.exists(YEARS):
        y = fetch_years(set(tg2.reference.dropna()))
        y.to_csv(YEARS, index=False)
        print(f"wrote {YEARS}")
    years = pd.read_csv(YEARS) if os.path.exists(YEARS) else pd.DataFrame(
        columns=["reference", "year"])
    ymap = dict(zip(years.reference, years.year))

    rows = []
    for ep, d in tg2.groupby("endpoint"):
        exact = d[(~d.is_censored) & d.value_nM.notna()]
        if exact.structure_id.nunique() < 10:
            continue
        per = exact.groupby("structure_id")
        med = per.value_nM.median()
        refs = exact.reference.dropna()
        ry = pd.Series([ymap.get(r) for r in refs]).dropna()
        scafs = {s: scaffold(x) for s, x in zip(exact.structure_id, exact.structure_smiles)}
        sc = pd.Series([scafs[s] for s in med.index])
        counts = sc.value_counts()
        rows.append({
            "endpoint": ep,
            "structures_exact": int(med.size),
            "references": int(refs.nunique()),
            "references_with_5plus_structures": int(
                (exact.groupby("reference").structure_id.nunique() >= 5).sum()),
            "references_with_a_year": int(ry.nunique()),
            "year_min": int(ry.min()) if len(ry) else None,
            "year_max": int(ry.max()) if len(ry) else None,
            "structures_after_2020": int(sum(
                1 for r, s in zip(exact.reference, exact.structure_id)
                if str(ymap.get(r, "")).isdigit() and int(ymap[r]) >= 2020)),
            "scaffolds": int(sc.nunique()),
            "singleton_scaffolds": int((counts == 1).sum()),
            "largest_scaffold": int(counts.max()) if len(counts) else 0,
            "potent_at_1uM": int((med < POTENCY_CUT_NM).sum()),
            "not_potent_at_1uM": int((med >= POTENCY_CUT_NM).sum()),
            "log10_range": round(float(
                (med.max() / med.min()).__float__()) and __import__("math").log10(
                med.max() / med.min()), 2) if med.min() > 0 else None,
        })
    t = pd.DataFrame(rows).sort_values("structures_exact", ascending=False)
    print("\n--- what each endpoint could support, human TG2")
    print(t.to_string(index=False))

    # --- selectivity pairs, same endpoint on both targets --------------------------------------
    sel = []
    for fam in ("tgm1", "tgm3", "tgm6", "f13a1"):
        f = m[m.target == fam]
        for ep in ("IC50", "Ki", "Kinact", "Ratio"):
            a = set(tg2[tg2.endpoint == ep].structure_id.dropna())
            b = set(f[f.endpoint == ep].structure_id.dropna())
            if a & b:
                sel.append({"family_target": fam, "endpoint": ep, "paired_structures": len(a & b)})
    s = pd.DataFrame(sel)
    print("\n--- selectivity pairs measured on the SAME endpoint")
    print(s.to_string(index=False) if len(s) else "  none")

    # --- the reserved prospective set ----------------------------------------------------------
    st = pd.read_csv("data/discovery/processed/tg2_discovery_v2_structures.csv", low_memory=False)
    st = st[(st.target == "tgm2") & (~st.in_committed_720)]
    st["scaffold"] = [scaffold(x) for x in st.structure_smiles]
    ref_scaf = set()
    com = pd.read_csv("data/discovery/processed/tg2_discovery_v2_structures.csv", low_memory=False)
    for x in com[(com.target == "tgm2") & com.in_committed_720].structure_smiles:
        ref_scaf.add(scaffold(x))
    st["scaffold_is_new"] = ~st.scaffold.isin(ref_scaf)
    st.to_csv("results/discovery_reserved_prospective.csv", index=False)
    print(f"\n--- reserved prospective set: {len(st)} structures never used by any model here")
    print(f"    {int(st.scaffold_is_new.sum())} of them in scaffolds the committed set never saw")
    print(f"    endpoints: "
          f"{dict(st.endpoints.value_counts().head(6))}")

    os.makedirs("results", exist_ok=True)
    t.to_csv("results/discovery_benchmark.csv", index=False)
    if len(s):
        s.to_csv("results/discovery_benchmark_selectivity.csv", index=False)
    print("\nwrote results/discovery_benchmark.csv, "
          "results/discovery_benchmark_selectivity.csv and "
          "results/discovery_reserved_prospective.csv")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="IC50")
    ap.add_argument("--no-fetch", action="store_true")
    a = ap.parse_args()
    sys.exit(main(a.endpoint, not a.no_fetch))
