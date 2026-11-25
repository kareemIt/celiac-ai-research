"""Fetch every PubChem BioAssay record for a transglutaminase-family gene, raw.

Discovery phase (2026-11-25). The 2024 PubChem export this project already holds came out of the
Wichka & Lai repository, not out of PubChem itself, so it is a snapshot of one paper's selection.
This goes to the source: all assays PubChem indexes against the gene, their summaries, their full
per-compound data tables, and the structures of every compound that appears in any of them.

Writes, under --out-dir (default data/discovery/raw/pubchem):
  <gene>_assays.csv      one row per AID: name, type, counts, source, target
  <gene>_activities.csv  one row per (AID, CID) from each assay's own data table
  <gene>_compounds.csv   one row per distinct CID: isomeric and canonical SMILES
Nothing is filtered, deduplicated or relabelled here; that happens downstream, so the provenance
stays auditable. PubChem's own "active/inactive" outcome is kept as the assay reported it and is
NOT a potency label: most of these assays are single literature measurements whose outcome column
reflects the depositor's threshold, not ours.

Usage: python scripts/fetch_pubchem_tg2.py [--gene tgm2|tgm1|tgm3|tgm6|f13a1|all] [--out-dir DIR]
"""
import argparse
import io
import json
import os
import time
import urllib.error
import urllib.request

import pandas as pd

# gene symbol -> NCBI GeneID. Resolved from the gene records, not guessed.
GENES = {"tgm2": 7052, "tgm1": 7051, "tgm3": 7053, "tgm6": 343641, "f13a1": 2162}
BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
# PubChem asks for no more than 5 requests/second; one every 0.25 s is well inside that.
PAUSE = 0.25


def get(url, as_json=True, tries=3):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                raw = r.read()
            return json.loads(raw) if as_json else raw.decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    return None


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def assay_summaries(aids):
    rows = []
    for c in chunks(aids, 50):
        d = get(f"{BASE}/assay/aid/{','.join(map(str, c))}/summary/JSON")
        rows += (d or {}).get("AssaySummaries", {}).get("AssaySummary", [])
        time.sleep(PAUSE)
    keep = ["AID", "Name", "SourceName", "ActivityOutcomeMethod", "CIDCountAll", "CIDCountActive",
            "CIDCountInactive", "CIDCountInconclusive", "CIDCountUnspecified", "Comment"]
    out = pd.DataFrame([{k: (r.get(k) if not isinstance(r.get(k), list)
                             else " | ".join(map(str, r.get(k))))
                         for k in keep} for r in rows])
    return out.sort_values("CIDCountAll", ascending=False) if len(out) else out


def assay_tables(aids):
    """Each assay's own data table. Columns differ per assay, so they are unioned, not aligned."""
    frames = []
    for aid in aids:
        txt = get(f"{BASE}/assay/aid/{aid}/CSV", as_json=False)
        time.sleep(PAUSE)
        if not txt:
            continue
        try:
            d = pd.read_csv(io.StringIO(txt), low_memory=False)
        except Exception as e:                      # a malformed table must not lose the rest
            print(f"  AID {aid}: unparseable table ({e})")
            continue
        if "PUBCHEM_CID" not in d.columns:
            continue
        d = d[d.PUBCHEM_CID.notna()].copy()
        d.insert(0, "AID", aid)
        frames.append(d)
        print(f"  AID {aid}: {len(d)} rows, {d.PUBCHEM_CID.nunique()} CIDs", flush=True)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def compounds(cids):
    props = "IsomericSMILES,CanonicalSMILES,MolecularFormula,MolecularWeight,InChIKey,Title"
    frames = []
    for c in chunks(sorted(cids), 100):
        txt = get(f"{BASE}/compound/cid/{','.join(map(str, c))}/property/{props}/CSV",
                  as_json=False)
        time.sleep(PAUSE)
        if txt:
            frames.append(pd.read_csv(io.StringIO(txt)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main(gene, out_dir):
    gid = GENES[gene]
    print(f"\n=== {gene.upper()} (NCBI GeneID {gid})", flush=True)
    d = get(f"{BASE}/assay/target/geneid/{gid}/aids/JSON")
    aids = (d or {}).get("IdentifierList", {}).get("AID", [])
    print(f"{len(aids)} assays indexed against this gene", flush=True)
    os.makedirs(out_dir, exist_ok=True)

    s = assay_summaries(aids)
    s.to_csv(f"{out_dir}/{gene}_assays.csv", index=False)
    print(f"wrote {out_dir}/{gene}_assays.csv: {len(s)} assays")

    # Assays with no compounds at all are siRNA / RNAi screens that PubChem indexes against the
    # gene because the gene was knocked down, not because a molecule was tested. Their data tables
    # are large and hold nothing a chemistry dataset can use, so they are not downloaded; they stay
    # in <gene>_assays.csv so the count is still auditable.
    with_cids = [int(r.AID) for r in s.itertuples() if (r.CIDCountAll or 0) > 0] if len(s) else []
    print(f"{len(with_cids)} of {len(aids)} assays have at least one tested compound", flush=True)
    acts = assay_tables(with_cids)
    acts.to_csv(f"{out_dir}/{gene}_activities.csv", index=False)
    n_cid = acts.PUBCHEM_CID.nunique() if len(acts) else 0
    print(f"wrote {out_dir}/{gene}_activities.csv: {len(acts)} rows, {n_cid} distinct CIDs")

    if n_cid:
        c = compounds({int(x) for x in acts.PUBCHEM_CID.dropna()})
        c.to_csv(f"{out_dir}/{gene}_compounds.csv", index=False)
        print(f"wrote {out_dir}/{gene}_compounds.csv: {len(c)} compounds")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gene", default="tgm2", choices=sorted(GENES) + ["all"])
    ap.add_argument("--out-dir", default="data/discovery/raw/pubchem")
    a = ap.parse_args()
    for g in (sorted(GENES) if a.gene == "all" else [a.gene]):
        main(g, a.out_dir)
