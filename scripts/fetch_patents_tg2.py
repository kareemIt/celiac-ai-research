"""Search the patent literature for TG2 inhibitors, and read the ones that report measurements.

Stage D2 (2026-11-25). Patents are the one source that routinely holds experimentally tested
compounds that never reach ChEMBL or BindingDB, and WO 2025/008627 A1 was named for verification.

Access, tested 2026-11-25 from this machine:

  * **Google Patents** -- usable. `patents.google.com/xhr/query` answers searches as JSON and
    `patents.google.com/patent/{number}/en` serves the full document as HTML, including the
    description, the examples and any assay tables. Both are used here.
  * **WIPO PATENTSCOPE** and **Espacenet** -- not usable without credentials. Espacenet's search
    endpoint returns HTTP 403 to this client, and the EPO OPS API needs an OAuth key. Recorded as
    inaccessible rather than worked around; Google Patents indexes WO publications, so WO numbers
    are still reachable, just not through WIPO's own search.
  * **USPTO** -- the PatentsView API did not answer. US grants and applications are reachable
    through Google Patents by number, which is what this script uses.

What it writes, under --out-dir (default data/discovery/raw/patents):
  search_results.csv   one row per hit per query: publication number, title, assignee, dates
  documents/*.html     the full document for every patent that is fetched
  document_scan.csv    one row per fetched patent: counts of "Example"-numbered compounds, how many
                       potency numbers of each endpoint its text contains, whether it mentions TG2
                       and the transglutaminase isoforms, and its first 40 extracted measurements

The scan **locates** measurements; it does not pair them with structures. A patent's structures are
images and Markush formulae, and the compound-to-value mapping is in tables whose layout differs per
document, so turning a scanned patent into dataset rows is manual work the Stage D2 report costs
rather than something this script pretends to do. Every number it reports is a literal match in the
document text, with its surrounding words kept so a human can check it.

Usage: python scripts/fetch_patents_tg2.py [--out-dir DIR] [--pages N] [--fetch-top N]
                                           [--also WO2025008627A1,...]
"""
import argparse
import html
import json
import os
import re
import time
import urllib.parse
import urllib.request

import pandas as pd

XHR = "https://patents.google.com/xhr/query?url="
DOC = "https://patents.google.com/patent/{num}/en"
UA = "research-client/1.0"

QUERIES = [
    '"transglutaminase 2" inhibitor',
    '"tissue transglutaminase" inhibitor IC50',
    'TG2 inhibitor celiac',
    '"transglutaminase 2" inhibitor covalent',
    '"transglutaminase" inhibitor sulfonamide',
]
# Endpoint patterns. Each matches a number with a unit, so a bare "IC50" mention is not counted.
NUM = r"(?:<|>|≤|≥|~|=)?\s*\d[\d.,]*\s*(?:±\s*\d[\d.,]*\s*)?"
PATTERNS = {
    "IC50": rf"IC\s?50[^.;\n]{{0,40}}?({NUM})\s*(nM|µM|uM|μM|mM|nmol/L|µmol/L)",
    "Ki": rf"\bK\s?[iI]\b[^.;\n]{{0,40}}?({NUM})\s*(nM|µM|uM|μM|mM)",
    "Kd": rf"\bK\s?[dD]\b[^.;\n]{{0,40}}?({NUM})\s*(nM|µM|uM|μM|mM)",
    "kinact": rf"k\s?inact[^.;\n]{{0,40}}?({NUM})\s*(/?\s*min|s-1|min-1)",
    "kinact_KI": rf"k\s?inact\s*/\s*K\s?I[^.;\n]{{0,60}}?({NUM})",
}
ISOFORMS = {"TG2": r"\b(?:TG2|TGase\s?2|transglutaminase\s?2|tissue transglutaminase)\b",
            "TG1": r"\b(?:TG1|TGase\s?1|transglutaminase\s?1)\b",
            "TG3": r"\b(?:TG3|TGase\s?3|transglutaminase\s?3)\b",
            "TG6": r"\b(?:TG6|TGase\s?6|transglutaminase\s?6)\b",
            "FXIIIa": r"(?:factor\s?XIII|FXIII)"}


def get(url, tries=3):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                return None
            time.sleep(2 * (i + 1))
    return None


def search(query, pages):
    out = []
    for page in range(pages):
        q = urllib.parse.quote(f"q={query}&num=100&page={page}", safe="")
        raw = get(XHR + q)
        if not raw:
            break
        try:
            d = json.loads(raw)["results"]
        except Exception:
            break
        clusters = d.get("cluster") or []
        res = clusters[0].get("result", []) if clusters else []
        for r in res:
            p = r.get("patent", {})
            out.append({"query": query, "publication_number": p.get("publication_number"),
                        "title": html.unescape(re.sub("<[^>]+>", "", p.get("title") or "")).strip(),
                        "assignee": p.get("assignee"), "priority_date": p.get("priority_date"),
                        "filing_date": p.get("filing_date"),
                        "publication_date": p.get("publication_date"),
                        "total_hits": d.get("total_num_results")})
        if not res:
            break
        time.sleep(0.4)
    return out


def text_of(raw):
    s = raw.decode("utf-8", "replace")
    s = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s))


def scan(num, raw):
    t = text_of(raw)
    rec = {"publication_number": num, "chars": len(t),
           "examples": len(set(re.findall(r"\bExample\s+(\d{1,4})\b", t))),
           "compound_labels": len(set(re.findall(r"\bCompound\s+(\d{1,4}[A-Za-z]?)\b", t)))}
    for name, pat in ISOFORMS.items():
        rec[f"mentions_{name}"] = len(re.findall(pat, t, re.I))
    found = []
    for ep, pat in PATTERNS.items():
        hits = list(re.finditer(pat, t, re.I))
        rec[f"n_{ep}"] = len(hits)
        for h in hits[:40]:
            found.append(f"{ep}: " + re.sub(r"\s+", " ", t[max(0, h.start() - 40):h.end() + 15]))
    rec["measurement_snippets"] = " || ".join(found[:40])
    # the family id Google prints in the page's own metadata
    fam = re.search(r"family[\"'\s:=]+([A-Za-z0-9]{6,})", t)
    rec["family_hint"] = fam.group(1) if fam else ""
    return rec


def main(out_dir, pages, fetch_top, also):
    os.makedirs(f"{out_dir}/documents", exist_ok=True)
    rows = []
    for q in QUERIES:
        hits = search(q, pages)
        print(f"{q:<48} {len(hits):>4} hits (index reports "
              f"{hits[0]['total_hits'] if hits else '?'})", flush=True)
        rows += hits
    t = pd.DataFrame(rows).dropna(subset=["publication_number"])
    t = t.sort_values("publication_date", ascending=False)
    t.to_csv(f"{out_dir}/search_results.csv", index=False)
    uniq = t.drop_duplicates("publication_number")
    print(f"\n{len(uniq)} distinct publications across {len(QUERIES)} queries; "
          f"wrote {out_dir}/search_results.csv")

    # Which to read: the named ones first, then the most recent English-language publications whose
    # title or snippet is about transglutaminase at all.
    want = [x.strip() for x in also.split(",") if x.strip()]
    rel = uniq[uniq.title.str.contains("transglutaminase|TG2|TGase", case=False, na=False)]
    want += [n for n in rel.publication_number if n not in want][:fetch_top]
    print(f"reading {len(want)} documents\n", flush=True)

    scans = []
    for num in want:
        path = f"{out_dir}/documents/{num}.html"
        if os.path.exists(path) and os.path.getsize(path) > 10000:
            raw = open(path, "rb").read()
        else:
            raw = get(DOC.format(num=num))
            if not raw:
                scans.append({"publication_number": num, "chars": 0})
                print(f"  {num}: unavailable")
                continue
            with open(path, "wb") as fh:
                fh.write(raw)
            time.sleep(0.6)
        rec = scan(num, raw)
        meta = uniq[uniq.publication_number == num]
        rec["title"] = meta.title.iloc[0] if len(meta) else ""
        rec["assignee"] = meta.assignee.iloc[0] if len(meta) else ""
        rec["publication_date"] = meta.publication_date.iloc[0] if len(meta) else ""
        scans.append(rec)
        print(f"  {num}: {rec['examples']} examples, TG2 mentions {rec['mentions_TG2']}, "
              f"IC50 {rec['n_IC50']}, Ki {rec['n_Ki']}, kinact {rec['n_kinact']}", flush=True)

    s = pd.DataFrame(scans)
    s.to_csv(f"{out_dir}/document_scan.csv", index=False)
    print(f"\nwrote {out_dir}/document_scan.csv: {len(s)} documents")
    if "n_IC50" in s.columns:
        with_data = s[(s[["n_IC50", "n_Ki", "n_kinact"]].sum(axis=1) > 0)
                      & (s.mentions_TG2 > 0)]
        print(f"{len(with_data)} of them mention TG2 and contain at least one potency value with "
              f"a unit")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/discovery/raw/patents")
    ap.add_argument("--pages", type=int, default=2)
    ap.add_argument("--fetch-top", type=int, default=40)
    ap.add_argument("--also", default="WO2025008627A1,US11548892B1,WO2024008627A1")
    a = ap.parse_args()
    raise SystemExit(main(a.out_dir, a.pages, a.fetch_top, a.also))
