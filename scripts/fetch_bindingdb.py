"""Fetch BindingDB affinities for the transglutaminase family by UniProt accession.

Discovery phase (2026-11-25). BindingDB curates binding constants from papers and patents, and two
things make it worth a separate pull rather than treating it as a ChEMBL mirror: it indexes patent
data that ChEMBL does not, and **its SMILES carry stereochemistry**, which neither of this
project's existing sources does (docs/data.md section 4). Overlap with ChEMBL is expected to be
large; measuring it is the point.

Endpoint, as documented at bindingdb.org/rwd/bind/BindingDBRESTfulAPI.jsp:
  https://bindingdb.org/rest/getLigandsByUniprots?uniprot={ACC}&cutoff={nM}&response=application/json
`cutoff` is an affinity cutoff in nM and is required; it is set deliberately loose (10 mM) so that
weak and inactive-range measurements are not silently dropped before we can count them. The reply
carries one record per measurement: ligand SMILES, affinity type (Ki/IC50/Kd/EC50), value, PMID
and DOI. There is no target or assay-condition field, so a BindingDB row is weaker provenance than
a ChEMBL row and is kept in its own file rather than merged.

Usage: python scripts/fetch_bindingdb.py [--out-dir DIR] [--cutoff NM]
"""
import argparse
import json
import os
import time
import urllib.request

import pandas as pd

# name -> (UniProt accession, what it is)
TARGETS = {
    "tgm2": ("P21980", "human TG2, the celiac target"),
    "tgm1": ("P22735", "human TGase K"),
    "tgm3": ("Q08188", "human TGase E"),
    "tgm4": ("P49221", "human TGase P (prostate) -- no ChEMBL target exists"),
    "tgm5": ("O43548", "human TGase X -- no ChEMBL target exists"),
    "tgm6": ("O95932", "human TGase 6"),
    "tgm7": ("Q96PF1", "human TGase Z -- no ChEMBL target exists"),
    "f13a1": ("P00488", "human Factor XIII-A, the bleeding-risk antitarget"),
}
URL = ("https://bindingdb.org/rest/getLigandsByUniprots"
       "?uniprot={acc}&cutoff={cutoff}&response=application/json")
FIELDS = ["query", "monomerid", "smile", "affinity_type", "affinity", "pmid", "doi"]


def fetch(acc, cutoff):
    with urllib.request.urlopen(URL.format(acc=acc, cutoff=cutoff), timeout=180) as r:
        body = r.read().decode("utf-8", "replace")
    if not body.strip():        # the API returns an empty string when nothing matches
        return pd.DataFrame(columns=FIELDS)
    d = json.loads(body)
    # The response key is misspelled upstream ("getLindsByUniprotsResponse"); accept either.
    top = next(iter(d.values())) if len(d) == 1 else d
    recs = top.get("affinities", []) if isinstance(top, dict) else []
    if isinstance(recs, dict):  # a single record comes back unwrapped
        recs = [recs]
    return pd.DataFrame([{k: r.get(k) for k in FIELDS} for r in recs])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/discovery/raw/bindingdb")
    ap.add_argument("--cutoff", type=int, default=10_000_000,
                    help="affinity cutoff in nM; the default 10 mM keeps weak measurements")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for name, (acc, what) in TARGETS.items():
        print(f"\n=== {name} (UniProt {acc}) -- {what}", flush=True)
        df = fetch(acc, a.cutoff)
        df.insert(0, "target_name", name)
        df.insert(1, "uniprot", acc)
        path = f"{a.out_dir}/{name}_affinities.csv"
        df.to_csv(path, index=False)
        print(f"wrote {path}: {len(df)} measurements, "
              f"{df.smile.nunique() if len(df) else 0} distinct SMILES, "
              f"{df.pmid.nunique() if len(df) else 0} PMIDs")
        if len(df):
            print(df.affinity_type.value_counts().to_string())
            print("proteins in reply:", ", ".join(sorted(df['query'].dropna().unique())[:6]))
        time.sleep(1.0)
