"""Fetch human transglutaminase activities from the ChEMBL REST API, one target at a time.

Writes the raw records unchanged to data/raw/chembl/<target>_activities.csv; all filtering and unit
handling happens later in src/data/chembl.py, so the provenance stays auditable. Each target is kept
in its own file and never merged here: a measurement against TGM1, TGM3 or FXIII-A is evidence about
that enzyme, not a TG2 label.

Target IDs were resolved from UniProt accessions through the ChEMBL target endpoint, not guessed;
the four human ones are SINGLE PROTEIN, Homo sapiens.

The targets below the original four were added on 2026-11-25 for the discovery phase, from an
exhaustive sweep of every ChEMBL target whose name matches "glutamyltransferase" in any organism
(`--target discovery` fetches exactly those). That sweep is also what establishes the negative
result the discovery audit rests on: in ChEMBL 37 human TG2 holds 1,587 activities, the same count
this script fetched on 2026-10-27, so ChEMBL has **no new human TG2 measurements** to offer.
TGM4 (P49221), TGM5 (O43548), TGM7 (Q96PF1) and EPB42 (P16452) have no ChEMBL target at all.

Usage: python scripts/fetch_chembl_tg2.py [--target <name>|all|discovery] [--out-dir DIR]
"""
import argparse
import json
import os
import time
import urllib.request

import pandas as pd

# name -> (ChEMBL target, UniProt accession, what it is)
TARGETS = {
    "tgm2": ("CHEMBL2730", "P21980", "TG2, the celiac autoantigen -- the target of interest"),
    "tgm1": ("CHEMBL2810", "P22735", "TGase K, epidermal cornification"),
    "tgm3": ("CHEMBL3363", "Q08188", "TGase E, epidermal/hair follicle"),
    "f13a1": ("CHEMBL4530", "P00488", "Factor XIII-A, fibrin crosslinking -- the bleeding-risk antitarget"),
    # Not a human target. Guinea-pig liver TG2 is the classical assay enzyme of the older
    # literature, so it reaches chemistry the human set never saw -- as a separate ortholog label,
    # never as a human TG2 measurement.
    "tgm2_gp": ("CHEMBL3988613", None, "guinea-pig TG2 ortholog, ~80% identical to human"),
    # --- added 2026-11-25, discovery phase. None of these is a human TG2 measurement. ---
    "tgm6": ("CHEMBL2079852", "O95932", "TGase 6, human, neuronal -- gluten ataxia autoantigen"),
    "f13b": ("CHEMBL3351193", "P05160", "Factor XIII-B chain, human, the carrier subunit"),
    "tgm2_gp2": ("CHEMBL3308976", None, "second guinea-pig TG2 target (Cavia porcellus)"),
    "tgm2_mouse": ("CHEMBL2079853", None, "mouse TG2 ortholog"),
    "f13a1_bovine": ("CHEMBL5291510", None, "bovine Factor XIII-A"),
    "f13_mouse_complex": ("CHEMBL6066544", None, "mouse Factor XIII A/B complex"),
}
# The original four plus the guinea-pig ortholog; `--target all` stays this set so a re-run
# reproduces data/raw/chembl byte for byte.
ORIGINAL = ["f13a1", "tgm1", "tgm2", "tgm2_gp", "tgm3"]
DISCOVERY = ["tgm6", "f13b", "tgm2_gp2", "tgm2_mouse", "f13a1_bovine", "f13_mouse_complex"]
TARGET = TARGETS["tgm2"][0]  # kept so the original TG2 invocation reproduces byte for byte
BASE = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
OUT = "data/raw/chembl/{name}_activities.csv"
FIELDS = ["molecule_chembl_id", "canonical_smiles", "standard_type", "standard_relation",
          "standard_value", "standard_units", "pchembl_value", "assay_chembl_id",
          "assay_type", "assay_description", "document_chembl_id", "target_organism",
          "data_validity_comment", "activity_comment", "potential_duplicate"]


def fetch_all(target=TARGET, page=1000):
    rows, offset = [], 0
    while True:
        url = f"{BASE}?target_chembl_id={target}&limit={page}&offset={offset}"
        with urllib.request.urlopen(url, timeout=120) as r:
            page_data = json.load(r)
        acts = page_data["activities"]
        rows += [{k: a.get(k) for k in FIELDS} for a in acts]
        total = page_data["page_meta"]["total_count"]
        print(f"  {len(rows)}/{total}", flush=True)
        offset += page
        if offset >= total or not acts:
            return pd.DataFrame(rows)
        time.sleep(0.3)  # be polite to the EBI API


def summarize(df, path):
    print(f"\nwrote {path}: {len(df)} activity records, "
          f"{df.molecule_chembl_id.nunique()} molecules")
    for col in ("standard_type", "standard_units", "assay_type", "target_organism"):
        print(f"\n{col}:\n", df[col].value_counts(dropna=False).head(10).to_string())
    print("\ndata_validity_comment:\n",
          df.data_validity_comment.value_counts(dropna=False).head(8).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="tgm2", choices=sorted(TARGETS) + ["all", "discovery"])
    ap.add_argument("--out-dir", default="data/raw/chembl",
                    help="where the raw CSVs go; the discovery phase keeps its own tree so the "
                         "committed data/raw/chembl is never overwritten")
    a = ap.parse_args()
    names = {"all": ORIGINAL, "discovery": DISCOVERY}.get(a.target, [a.target])
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, os.path.basename(OUT))
    for name in names:
        tid, acc, what = TARGETS[name]
        print(f"\n=== {name} ({tid}, UniProt {acc or 'n/a'}) -- {what}", flush=True)
        df = fetch_all(tid)
        df.insert(0, "target_name", name)
        df.insert(1, "target_chembl_id", tid)
        df.to_csv(out.format(name=name), index=False)
        summarize(df, out.format(name=name))
