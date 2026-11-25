"""Resolve a patent's example compounds to structures, using evidence rather than inference.

Stage D2 (2026-11-25). A patent's potency tables and its structures live in different places and
neither is plain text. WO 2025/008627 A1 is the worked case: its TG2 IC50 table (Table 23, 30
compounds) and its four-enzyme selectivity table (Table 28, 7 compounds) are **page images**, which
is why they were transcribed by hand into `WO2025008627A1_tables.csv` with the image named in every
row. The structures are Markush drawings -- but PubChem deposits patent chemistry, so the example
compounds exist there as CIDs linked to the patent number.

What this does:

  1. pulls every CID PubChem links to the patent, with formula, SMILES and monoisotopic mass;
  2. pulls the example names the patent states in its synthesis text ("... to afford <name>
     (Ex-N; 82 mg, 82 %)") together with the `[M+H]+` the same paragraph reports;
  3. matches an example to a CID only when the deposited structure's **[M+H]+ agrees with the
     patent's reported value within 0.3 Da and the match is unique** among the patent's own
     deposited compounds, and records the evidence for every match;
  4. joins the transcribed potency table on the example label.

An example whose structure cannot be matched this way is written out with `structure_resolved =
False` and its name kept verbatim. Nothing is drawn from a picture, and no formula, structure or
value is inferred -- an unresolved compound stays unresolved, with its measured IC50 intact, and
the Stage D2 report counts it as such.

Usage: python scripts/extract_patent_compounds.py [--patent WO2025008627A1] [--out F]
"""
import argparse
import csv
import html
import io
import json
import os
import re
import sys
import time
import urllib.request

import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
RDLogger.DisableLog("rdApp.*")

from src.data import identity  # noqa: E402

B = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
DOCS = "data/discovery/raw/patents/documents"
PROTON = 1.00728
TOL = 0.15
# The example chemotype of WO 2025/008627 A1: an acrylamide warhead on a sulfonylated scaffold.
# Stated per patent rather than inferred, and used only to exclude reagents from the mass match.
CHEMOTYPE = {"WO2025008627A1": ["C=CC(=O)N", "S(=O)(=O)"]}


def get(url, parse=True, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                raw = r.read()
            return json.loads(raw) if parse else raw.decode("utf-8", "replace")
        except Exception:
            if i == tries - 1:
                return None
            time.sleep(2 * (i + 1))
    return None


def patent_compounds(number):
    """Every compound PubChem links to this patent. The kind code (A1, B2 ...) is dropped: the
    xref index keys on the publication number without it."""
    stem = re.sub(r"[A-Z]\d?$", "", number)
    d = get(f"{B}/compound/xref/PatentID/{stem}/cids/JSON")
    if not d:
        return pd.DataFrame()
    cids = d["IdentifierList"]["CID"]
    rows = []
    for i in range(0, len(cids), 100):
        chunk = ",".join(str(c) for c in cids[i:i + 100])
        txt = get(f"{B}/compound/cid/{chunk}/property/"
                  "MolecularFormula,MolecularWeight,MonoisotopicMass,SMILES,IUPACName/CSV",
                  parse=False)
        if txt:
            rows += list(csv.DictReader(io.StringIO(txt)))
        time.sleep(0.25)
    t = pd.DataFrame(rows)
    for c in ("MolecularWeight", "MonoisotopicMass"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["mh_plus"] = t.MonoisotopicMass + PROTON
    return t


def patent_text(number):
    path = f"{DOCS}/{number}.html"
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found; run scripts/fetch_patents_tg2.py first")
    raw = io.open(path, encoding="utf-8", errors="replace").read()
    t = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", html.unescape(t))


def examples_from_text(t):
    """(label, name, reported [M+H]+) for every example the synthesis text names.

    The patent writes "...to afford <name> (Ex-N; 82 mg, 82 %) as a white solid. LC-MS (Method E).
    Rt 4.27 min, (ESI + ) m/z 444.2 [M+H] + ." -- so the mass is taken from the same sentence run,
    within 400 characters, and left empty when it is not there.
    """
    out = {}
    for m in re.finditer(r"afford\s+(.{20,320}?)\s*\((Ex-\d{1,3}[a-z]?)\s*;", t):
        name = re.sub(r"\s+", "", m.group(1))        # patents hyphenate across line breaks
        label = m.group(2)
        tail = t[m.end():m.end() + 400]
        mh = re.search(r"m/z\s*([\d.]+)\s*\[M\s*\+\s*H\]", tail)
        out.setdefault(label, {"label": label, "name_verbatim": m.group(1).strip(),
                               "name_compact": name,
                               "reported_mh_plus": float(mh.group(1)) if mh else None})
    return list(out.values())


def chemotype_filter(cands, patterns):
    """Keep only deposited compounds that carry every required substructure.

    Without this the mass match picks up the patent's reagents: a 425.2 [M+H]+ matched a
    tri-isopropyl-biphenyl phosphine ligand, which is a Buchwald ligand used in the synthesis and
    not an example compound at all.
    """
    if not patterns:
        return cands
    smarts = [Chem.MolFromSmarts(p) for p in patterns]
    keep = []
    for s in cands.SMILES.fillna(""):
        m = Chem.MolFromSmiles(s) if s else None
        keep.append(bool(m) and all(m.HasSubstructMatch(q) for q in smarts))
    return cands[pd.Series(keep, index=cands.index)]


def match(example, cands):
    """A CID for this example, or None, with the evidence recorded.

    The patent reports LC-MS m/z to one decimal, which is a nominal mass, so the tolerance is kept
    tight and a match is accepted only when it is unique among the patent's own deposited compounds
    **of the example chemotype**. Loose matching produced two wrong assignments on this patent and
    is not worth the extra rows.
    """
    if example["reported_mh_plus"] is None or not len(cands):
        return None, "no reported m/z for this example"
    d = (cands.mh_plus - example["reported_mh_plus"]).abs()
    hits = cands[d <= TOL]
    if len(hits) == 1:
        r = hits.iloc[0]
        return r, (f"unique chemotype-matching PubChem patent compound within {TOL} Da of the "
                   f"reported [M+H]+ {example['reported_mh_plus']}: CID {r.CID} at "
                   f"{r.mh_plus:.3f}")
    if len(hits) == 0:
        return None, (f"no chemotype-matching PubChem patent compound within {TOL} Da of "
                      f"[M+H]+ {example['reported_mh_plus']}")
    return None, (f"{len(hits)} chemotype-matching candidates within {TOL} Da of "
                  f"[M+H]+ {example['reported_mh_plus']}; ambiguous, left unresolved")


def main(number, out):
    cands = patent_compounds(number)
    print(f"{number}: PubChem links {len(cands)} compounds to this patent")
    cands = chemotype_filter(cands, CHEMOTYPE.get(number, []))
    print(f"{len(cands)} of them carry the example chemotype "
          f"{CHEMOTYPE.get(number, ['(no filter)'])}")
    t = patent_text(number)
    ex = examples_from_text(t)
    print(f"{len(ex)} example compounds are named in the synthesis text")

    tables = pd.read_csv(f"data/discovery/raw/patents/{number}_tables.csv")
    pot = tables[tables.target == "TG2"].set_index("compound")
    print(f"{len(tables)} transcribed measurements over {tables.compound.nunique()} labels "
          f"({len(pot)} of them TG2 IC50)")

    # Example labels whose m/z was transcribed from an analytical-data table image. Those tables
    # give a structure drawing, the label and the LC-MS mass; only the mass is transcribed, because
    # it is text in the image, and the drawing is not.
    apath = f"data/discovery/raw/patents/{number}_analytical.csv"
    if os.path.exists(apath):
        a = pd.read_csv(apath)
        known = {e["label"] for e in ex}
        for r in a.itertuples():
            if r.compound in known:
                continue
            ex.append({"label": r.compound, "name_verbatim": None, "name_compact": None,
                       "reported_mh_plus": float(r.mh_plus)})
        print(f"{len(a)} further labels carry an m/z transcribed from an analytical-data table")

    rows = []
    for e in ex:
        hit, why = match(e, cands)
        rec = {"patent": number, "label": e["label"], "name_verbatim": e["name_verbatim"],
               "reported_mh_plus": e["reported_mh_plus"],
               "structure_resolved": hit is not None,
               "cid": None if hit is None else int(hit.CID),
               "smiles": None if hit is None else hit.SMILES,
               "formula": None if hit is None else hit.MolecularFormula,
               "pubchem_mh_plus": None if hit is None else round(float(hit.mh_plus), 4),
               "evidence": why}
        if hit is not None:
            idf = identity.identify(hit.SMILES)
            rec.update({"structure_id": idf["inchikey"], "constitution_id": idf["constitution"],
                        "stereo_tier": idf["tier"], "flat_smiles": idf["flat"]})
        if e["label"] in pot.index:
            r = pot.loc[e["label"]]
            rec["tg2_ic50_nM"] = r.value_nM
            rec["tg2_ic50_relation"] = r.relation
        rows.append(rec)

    # Labels that have a measurement but no named structure in the text: the ones whose identity
    # lives only in a table image. They are counted, not invented.
    named = {r["label"] for r in rows}
    for label in sorted(set(tables.compound) - named):
        sub = tables[tables.compound == label]
        tg2 = sub[sub.target == "TG2"]
        rows.append({"patent": number, "label": label, "name_verbatim": None,
                     "structure_resolved": False,
                     "evidence": "structure appears only in a table image; not transcribed",
                     "tg2_ic50_nM": float(tg2.value_nM.iloc[0]) if len(tg2) else None,
                     "tg2_ic50_relation": tg2.relation.iloc[0] if len(tg2) else None})

    # A structure cannot be two different example compounds. Where one CID was matched by more
    # than one label the match is wrong for at least one of them, so all of them are withdrawn.
    d = pd.DataFrame(rows)
    if "cid" in d.columns:
        dup = d[d.cid.notna()].cid.value_counts()
        clash = set(dup[dup > 1].index)
        for i, r in d.iterrows():
            if r.get("cid") in clash:
                d.loc[i, "structure_resolved"] = False
                d.loc[i, "evidence"] = (f"CID {int(r['cid'])} matched {int(dup[r['cid']])} "
                                        "different example labels; withdrawn as ambiguous")
                d.loc[i, ["cid", "smiles", "formula", "structure_id", "constitution_id",
                          "flat_smiles"]] = None
    d = d.sort_values("label", key=lambda s: s.str.extract(r"(\d+)")[0].astype(float))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    d.to_csv(out, index=False)
    res = int(d.structure_resolved.sum())
    with_ic50 = int(d.tg2_ic50_nM.notna().sum()) if "tg2_ic50_nM" in d else 0
    print(f"\nwrote {out}: {len(d)} example compounds")
    print(f"  {res} with a structure resolved from PubChem's patent deposit")
    print(f"  {with_ic50} with a transcribed TG2 IC50")
    print(f"  {int((~d.structure_resolved).sum())} unresolved -- structure not machine-readable")
    if res:
        print("\nresolved:")
        for r in d[d.structure_resolved].itertuples():
            print(f"  {r.label:<6} CID {r.cid:<10} {r.formula:<18} "
                  f"IC50 {getattr(r, 'tg2_ic50_nM', None)} nM")
            print(f"         {r.smiles}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--patent", default="WO2025008627A1")
    ap.add_argument("--out", default="data/discovery/processed/patent_compounds.csv")
    a = ap.parse_args()
    sys.exit(main(a.patent, a.out))
