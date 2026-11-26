"""Turn systematic chemical names into structures with OPSIN, and refuse the ones that fail a check.

Stage D2 (2026-11-25). The patent and literature compounds are named in text but drawn as images,
and the Stage D2 progress note recorded this as the blocker: OPSIN needs a Java runtime that is not
installed here, and PubChem's name lookup does not know unpublished compounds.

The way round is OPSIN's own web service, which EBI hosts: `https://www.ebi.ac.uk/opsin/ws/{name}`
returns SMILES, InChI and an InChIKey for a parsed name, or a failure status. OPSIN is a
deterministic grammar, not a model -- it either parses a name or does not -- so a SUCCESS result is
a derivation from the name, not a guess about it.

Every resolved structure is then **validated against what the source itself reports**, and a
structure that fails validation is written out as unresolved rather than used:

  * `formula` -- the molecular formula RDKit computes from the parsed structure must equal the
    formula the source states, where it states one;
  * `mass` -- the monoisotopic [M+H]+ must match the source's reported LC-MS m/z within --tol
    (default 0.3 Da, since patents report m/z to one decimal);
  * `inchikey` -- where the source was independently matched to a database structure, the two
    InChIKeys must agree.

A row passes only if every check it has evidence for passes and at least one check ran. A name that
OPSIN cannot parse, or that parses into something the source's own numbers contradict, stays
unresolved with the reason recorded.

Input is a CSV with at least `label` and `name` columns, plus optional `formula`, `mh_plus` and
`inchikey` columns to validate against.

Usage: python scripts/resolve_names_opsin.py --in F --out F [--tol 0.3]
       python scripts/resolve_names_opsin.py --patent WO2025008627A1    # names from the patent
"""
import argparse
import html
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
RDLogger.DisableLog("rdApp.*")

from src.data import identity  # noqa: E402

OPSIN = "https://www.ebi.ac.uk/opsin/ws/{name}.json"
PROTON = 1.00728
DOCS = "data/discovery/raw/patents/documents"

# How a patent states a compound's name. Each pattern captures (name, label) or (label, name);
# `swap` says which. Broader than the single "afford X (Ex-N;" form the first pass used.
NAME_PATTERNS = [
    (r"afford\s+(.{20,320}?)\s*\((Ex-\d{1,3}[a-z]?)\s*[;,]", False),
    (r"gave\s+(.{20,320}?)\s*\((Ex-\d{1,3}[a-z]?)\s*[;,]", False),
    (r"yielded\s+(.{20,320}?)\s*\((Ex-\d{1,3}[a-z]?)\s*[;,]", False),
    (r"(Ex-\d{1,3}[a-z]?)\s*[:\-]\s*([A-Z][^.]{25,320}?amide)\b", True),
]


def get(url, tries=3):
    """(payload, failure) -- exactly one of them is None.

    EBI answers a name OPSIN cannot parse with **HTTP 404**, not with a JSON body saying so. Folding
    that into one "unreachable" result made a parse verdict look like a transient network problem,
    so 54 names in the Stage D3 literature pass were reported as retryable when the service had in
    fact already given its answer -- and retrying them produced the same 54 failures and no new
    information. A 404 is now final and is never retried; everything else is.
    """
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.loads(r.read()), None
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None, "OPSIN could not parse the name (HTTP 404)"
            if i == tries - 1:
                return None, f"web service error HTTP {e.code}"
        except Exception:
            if i == tries - 1:
                return None, "web service unreachable"
        time.sleep(1.5 * (i + 1))
    return None, "web service unreachable"


def opsin(name):
    """(smiles, inchikey, status) for one systematic name."""
    clean = re.sub(r"\s+", "", name)
    d, failure = get(OPSIN.format(name=urllib.parse.quote(clean, safe="")))
    if not d:
        return None, None, failure
    if d.get("status") != "SUCCESS" or not d.get("smiles"):
        return None, None, f"OPSIN could not parse the name ({d.get('status')})"
    return d["smiles"], d.get("stdinchikey"), "parsed"


def validate(smiles, row, tol):
    """(ok, checks run, why) for one parsed structure against what the source reports."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, [], "OPSIN returned SMILES RDKit cannot read"
    checks, fails = [], []
    formula = CalcMolFormula(mol).replace("+", "").replace("-", "")
    if isinstance(row.get("formula"), str) and row["formula"].strip():
        checks.append("formula")
        if formula.replace(" ", "") != row["formula"].replace(" ", ""):
            fails.append(f"formula {formula} != reported {row['formula']}")
    mh = ExactMolWt(mol) + PROTON
    if pd.notna(row.get("mh_plus")):
        checks.append("mass")
        if abs(mh - float(row["mh_plus"])) > tol:
            fails.append(f"[M+H]+ {mh:.3f} != reported {float(row['mh_plus']):.3f} "
                         f"(tolerance {tol})")
    if isinstance(row.get("inchikey"), str) and row["inchikey"].strip():
        checks.append("inchikey")
        key = Chem.MolToInchiKey(mol)
        if key.split("-")[0] != row["inchikey"].split("-")[0]:
            fails.append(f"InChIKey skeleton {key} != reported {row['inchikey']}")
    if not checks:
        return False, checks, "no reported formula, mass or key to validate against"
    if fails:
        return False, checks, "; ".join(fails)
    return True, checks, f"validated on {', '.join(checks)}"


def names_from_patent(number):
    """Every (label, name) the patent's own text states, by any of the known phrasings."""
    path = f"{DOCS}/{number}.html"
    raw = io.open(path, encoding="utf-8", errors="replace").read()
    t = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    t = re.sub(r"\s+", " ", html.unescape(t))
    out = {}
    for pat, swap in NAME_PATTERNS:
        for m in re.finditer(pat, t):
            label, name = (m.group(1), m.group(2)) if swap else (m.group(2), m.group(1))
            name = name.strip()
            if label in out or len(name) < 20:
                continue
            tail = t[m.end():m.end() + 400]
            mh = re.search(r"m/z\s*([\d.]+)\s*\[M\s*\+\s*H\]", tail)
            out[label] = {"label": label, "name": name,
                          "mh_plus": float(mh.group(1)) if mh else None}
    # masses transcribed from the analytical-data table images, where the text gives none
    apath = f"data/discovery/raw/patents/{number}_analytical.csv"
    if os.path.exists(apath):
        a = pd.read_csv(apath)
        mh = dict(zip(a.compound, a.mh_plus))
        for label, rec in out.items():
            if rec["mh_plus"] is None and label in mh:
                rec["mh_plus"] = float(mh[label])
    return pd.DataFrame(out.values())


#: Statuses worth asking again: the service refused or did not answer, which says nothing about the
#: name. A parse failure or a failed validation is a verdict and is never retried -- retrying those
#: until one passes would be exactly the fishing this pipeline exists to avoid.
TRANSIENT = ("web service unreachable",)


def main(inp, out, tol, patent, resume=False, pause=0.3):
    if patent:
        d = names_from_patent(patent)
        d["source"] = patent
        print(f"{patent}: {len(d)} example compounds are named in the text")
    else:
        d = pd.read_csv(inp)

    # Only the *verdict* is carried forward on a resume, never the whole previous row. Reusing the
    # row wholesale silently restored the old input columns too, so a corrected input file appeared
    # to have had no effect: the rebuilt potency-label columns were overwritten by the stale ones.
    VERDICT_FIELDS = ("opsin_status", "opsin_smiles", "opsin_inchikey", "name_spelling_used",
                      "validated", "checks", "validation", "structure_smiles", "structure_id",
                      "constitution_id", "stereo_tier", "flat_smiles")
    done = {}
    if resume and os.path.exists(out):
        prev = pd.read_csv(out)
        for r in prev.to_dict("records"):
            if r.get("opsin_status") not in TRANSIENT:
                done[str(r.get("name"))] = {k: r[k] for k in VERDICT_FIELDS if k in r}
        print(f"resuming: {len(done)} names already have a verdict, "
              f"{len(prev) - len(done)} to ask again")
    rows = []
    for r in d.to_dict("records"):
        if str(r.get("name")) in done:
            rows.append({**r, **done[str(r["name"])]})
            continue
        smiles, key, status = opsin(r["name"])
        time.sleep(pause)
        used = "as printed"
        # A caller may supply `name_alt`, a second spelling of the same name, and it is tried only
        # when the printed one does not parse. Which spelling produced the structure is recorded,
        # because "resolved from a rewritten name" is weaker provenance than "resolved from the
        # name the paper printed" and the report has to be able to tell them apart.
        if not smiles and isinstance(r.get("name_alt"), str) and r["name_alt"].strip():
            alt_smiles, alt_key, alt_status = opsin(r["name_alt"])
            time.sleep(pause)
            if alt_smiles:
                smiles, key, status, used = alt_smiles, alt_key, alt_status, "normalised spelling"
        rec = {**r, "opsin_status": status, "opsin_smiles": smiles, "opsin_inchikey": key,
               "name_spelling_used": used if smiles else None}
        if smiles:
            ok, checks, why = validate(smiles, r, tol)
            rec.update({"validated": ok, "checks": "|".join(checks), "validation": why})
            if ok:
                idf = identity.identify(smiles)
                rec.update({"structure_smiles": idf["canonical"], "structure_id": idf["inchikey"],
                            "constitution_id": idf["constitution"], "stereo_tier": idf["tier"],
                            "flat_smiles": idf["flat"]})
        else:
            rec.update({"validated": False, "checks": "", "validation": status})
        rows.append(rec)
        print(f"  {rec.get('label', '?'):<8} {status:<42} "
              f"{'VALIDATED' if rec['validated'] else 'unresolved'}: {rec['validation'][:70]}")

    t = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t.to_csv(out, index=False)
    print(f"\nwrote {out}: {len(t)} names, {int(t.validated.sum())} validated structures, "
          f"{int((~t.validated).sum())} left unresolved")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--out", default="data/discovery/processed/opsin_resolved.csv")
    ap.add_argument("--tol", type=float, default=0.3)
    ap.add_argument("--patent")
    ap.add_argument("--resume", action="store_true",
                    help="keep every verdict already in --out and re-ask only the names the web "
                         "service failed to answer")
    ap.add_argument("--pause", type=float, default=0.3,
                    help="seconds between requests; raise it if the service starts refusing")
    a = ap.parse_args()
    if not a.inp and not a.patent:
        a.patent = "WO2025008627A1"
    sys.exit(main(a.inp, a.out, a.tol, a.patent, a.resume, a.pause))
