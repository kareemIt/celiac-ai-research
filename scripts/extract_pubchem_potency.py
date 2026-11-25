"""Typed potency measurements out of PubChem BioAssay, using each assay's own documentation.

Stage D2 (2026-11-25). This replaces the first-numeric-potency-like-column heuristic that
`scripts/build_discovery_dataset.py` used, which was wrong twice over: it picked "IC50 Qualifier"
(a column of '=' and '>' strings) ahead of "IC50" on several assays, and it attached no unit and no
qualifier to the number it did find.

What it does instead, per assay (AID):

  1. downloads the assay description (`/assay/aid/{aid}/description/JSON`) and caches it, which
     gives the declared result columns -- name, data type, unit code, and PubChem's
     "activity concentration" flag -- plus the assay's target accessions;
  2. reads the measurement rows from that assay's own data table;
  3. emits one row per (AID, CID, endpoint) with the endpoint name, qualifier, value and **unit as
     the assay documents it**.

Two extraction paths, in order of authority:

  * **Standard columns.** Assays mirrored from ChEMBL carry `Standard Type`, `Standard Relation`,
    `Standard Value` and `Standard Units` per row. That is a typed measurement with its own unit
    string, so it is used verbatim and nothing is inferred.
  * **Named endpoint columns.** Otherwise each documented column whose name matches a known
    endpoint is emitted, paired with its `<name> Qualifier` column when the assay declares one, and
    with the unit taken from the column's declared unit code. A column whose unit code is not in
    the verified map below gets unit `undocumented` and is excluded from every quantitative count
    rather than being assumed to be molar.

Target verification: every row carries the assay's declared target accessions and a flag for
whether the accession asked for is among them, so a row filed under a gene but measured on another
protein can be dropped downstream instead of silently becoming a label.

No value is converted, no unit is assumed, no missing number is filled.

Usage: python scripts/extract_pubchem_potency.py [--gene tgm2|all] [--raw-dir D] [--out F]
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PAUSE = 0.25

# PubChem's PC-ResultType unit enum, restricted to the codes verified against data in this project:
# AID 1506616 column "PubChem Standard Value" declares unit 5 and holds 1, 0.42, 9.9 beside a
# "Standard Value" of 1000, 420, 9900 with "Standard Units" of nM -- so 5 is micromolar. The molar
# neighbours are included on the same enum ordering; everything else is deliberately absent.
UNIT_CODES = {4: "mM", 5: "uM", 6: "nM", 7: "pM"}

# Endpoint names we recognise. The value is the canonical endpoint label; the key is matched
# case-insensitively against the whole column name, not as a substring, so "IC50 Qualifier" can
# never be mistaken for "IC50".
ENDPOINTS = {
    "ic50": "IC50", "ki": "Ki", "kd": "Kd", "ec50": "EC50", "ki app": "Ki",
    "kinact": "Kinact", "k inact": "Kinact", "kinact/ki": "Kinact/KI",
    "kinact/kl": "Kinact/KI", "ki (covalent)": "KI", "activity": "Activity",
    "inhibition": "Inhibition", "ratio": "Ratio", "potency": "Potency",
}
GENE_ACCESSION = {"tgm2": "P21980", "tgm1": "P22735", "tgm3": "Q08188",
                  "tgm6": "O95932", "f13a1": "P00488"}


def get(url, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if i == tries - 1:
                return None
            time.sleep(2 * (i + 1))
        except Exception:
            if i == tries - 1:
                return None
            time.sleep(2 * (i + 1))
    return None


def description(aid, cache_dir):
    path = f"{cache_dir}/{aid}.json"
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    d = get(f"{BASE}/assay/aid/{aid}/description/JSON")
    time.sleep(PAUSE)
    if d is None:
        return None
    os.makedirs(cache_dir, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(d, fh)
    return d


def assay_meta(d):
    """(name, target accessions, {column name -> declared unit or None}) from one description."""
    descr = d["PC_AssayContainer"][0]["assay"]["descr"]
    cols = {}
    for r in descr.get("results", []):
        cols[r.get("name")] = UNIT_CODES.get(r.get("unit"))
    acc = []
    for t in descr.get("target") or []:
        a = (t.get("mol_id") or {}).get("protein_accession")
        if a:
            acc.append(a)
    return descr.get("name", ""), acc, cols, descr.get("activity_outcome_method")


def endpoint_of(col):
    return ENDPOINTS.get(str(col).strip().lower())


def rows_for_assay(aid, data, meta):
    """Measurement rows for one assay's data table."""
    name, acc, cols, method = meta
    out = []
    base = {"AID": aid, "assay_name": name,
            "target_accessions": "|".join(acc),
            "activity_outcome_method": method}

    if {"Standard Type", "Standard Value"} <= set(data.columns):
        d = data[data["Standard Value"].notna() | data["Standard Type"].notna()]
        # to_dict("records"), not itertuples: itertuples renames any column whose name is not a
        # valid identifier, and every column here has a space in it.
        for rec in d.to_dict("records"):
            ep = endpoint_of(rec.get("Standard Type"))
            out.append({**base, "CID": rec.get("PUBCHEM_CID"),
                        "smiles_deposited": rec.get("PUBCHEM_EXT_DATASOURCE_SMILES"),
                        "endpoint_raw": rec.get("Standard Type"), "endpoint": ep,
                        "relation": rec.get("Standard Relation"),
                        "value": rec.get("Standard Value"),
                        "unit": rec.get("Standard Units"),
                        "outcome": rec.get("PUBCHEM_ACTIVITY_OUTCOME"),
                        "column": "Standard Value", "path": "standard_columns",
                        "row_accessions": rec.get("Target Accession(s)")})
        return out

    for col, unit in cols.items():
        ep = endpoint_of(col)
        if ep is None or col not in data.columns:
            continue
        qual = next((f"{col} {q}" for q in ("Qualifier", "qualifier")
                     if f"{col} {q}" in data.columns), None)
        v = pd.to_numeric(data[col], errors="coerce")
        d = data[v.notna()]
        for rec, val in zip(d.to_dict("records"), v[v.notna()]):
            out.append({**base, "CID": rec.get("PUBCHEM_CID"),
                        "smiles_deposited": rec.get("PUBCHEM_EXT_DATASOURCE_SMILES"),
                        "endpoint_raw": col, "endpoint": ep,
                        "relation": rec.get(qual) if qual else None,
                        "value": val, "unit": unit or "undocumented",
                        "outcome": rec.get("PUBCHEM_ACTIVITY_OUTCOME"),
                        "column": col, "path": "named_columns",
                        "row_accessions": rec.get("Target Accession(s)")})
    return out


def main(genes, raw_dir, out):
    allrows, assays = [], []
    for gene in genes:
        path = f"{raw_dir}/{gene}_activities.csv"
        if not os.path.exists(path):
            print(f"  (no {path}; gene skipped)")
            continue
        data = pd.read_csv(path, low_memory=False)
        want = GENE_ACCESSION.get(gene)
        print(f"\n=== {gene}: {data.AID.nunique()} assays, {len(data)} rows", flush=True)
        for aid, g in data.groupby("AID"):
            d = description(int(aid), f"{raw_dir}/descriptions")
            if d is None:
                assays.append({"gene": gene, "AID": aid, "status": "no description"})
                continue
            meta = assay_meta(d)
            rs = rows_for_assay(int(aid), g, meta)
            for r in rs:
                r["gene"] = gene
                r["target_matches_gene"] = want in (r["target_accessions"] or "")
            allrows += rs
            assays.append({"gene": gene, "AID": aid, "assay_name": meta[0][:120],
                           "target_accessions": "|".join(meta[1]),
                           "target_matches_gene": want in meta[1],
                           "endpoint_columns": "|".join(
                               sorted({c for c in meta[2] if endpoint_of(c)})),
                           "rows_extracted": len(rs),
                           "path": rs[0]["path"] if rs else "none",
                           "status": "ok"})

    m = pd.DataFrame(allrows)
    a = pd.DataFrame(assays)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    m.to_csv(out, index=False)
    a.to_csv(out.replace(".csv", "_assays.csv"), index=False)
    print(f"\nwrote {out}: {len(m)} typed measurements")
    print(f"wrote {out.replace('.csv', '_assays.csv')}: {len(a)} assays")
    if not len(m):
        return 0
    print("\nby extraction path:", dict(m.path.value_counts()))
    print("\nendpoints recovered (rows / distinct CIDs):")
    g = m.groupby(m.endpoint.fillna("unrecognised"))
    print(pd.DataFrame({"rows": g.size(), "cids": g.CID.nunique()}).sort_values(
        "rows", ascending=False).to_string())
    print("\nunits as documented:", dict(m.unit.fillna("none").value_counts().head(8)))
    bad = m[~m.target_matches_gene]
    print(f"\n{len(bad)} rows whose assay does not declare the gene's accession "
          f"({bad.AID.nunique()} assays) -- kept, flagged, excluded downstream")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gene", default="all", choices=sorted(GENE_ACCESSION) + ["all"])
    ap.add_argument("--raw-dir", default="data/discovery/raw/pubchem")
    ap.add_argument("--out", default="data/discovery/processed/pubchem_measurements.csv")
    a = ap.parse_args()
    sys.exit(main(sorted(GENE_ACCESSION) if a.gene == "all" else [a.gene], a.raw_dir, a.out))
