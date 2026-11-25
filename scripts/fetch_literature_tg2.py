"""Harvest the TG2 inhibitor literature from Europe PMC, with full text where it is open.

Stage D2 (2026-11-25). ChEMBL's human TG2 set rests on 33 documents and is current only to about
early 2025 (docs/discovery_feasibility_2026-11-25.md section 3). This finds the papers, records
which of them ChEMBL has already curated, and downloads the machine-readable full text for the open
ones so that their tables can be parsed rather than read by eye.

Europe PMC is used instead of PubMed because it serves JATS XML (`/{PMCID}/fullTextXML`) for open
-access articles: tables arrive as structured rows, so a potency value is extracted from the
document rather than transcribed from a rendering of it. Closed articles are recorded with their
DOI and marked inaccessible -- the Stage D2 report counts them rather than pretending they were
read.

Writes, under --out-dir (default data/discovery/raw/literature):
  search_results.csv   one row per article: ids, title, journal, year, DOI, OA flag, which query
                       found it, and whether its DOI appears in ChEMBL
  fulltext/PMC*.xml    JATS full text for every open-access hit that downloaded
  fulltext_index.csv   one row per download attempt: PMCID, bytes, table count, status

Nothing is interpreted here. No structure, value or unit is inferred; extraction is
scripts/extract_literature_potency.py.

Usage: python scripts/fetch_literature_tg2.py [--out-dir DIR] [--max-per-query N] [--no-chembl]
"""
import argparse
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import pandas as pd

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data/document.json"

# Each query is a separate question about the literature, kept separate so the report can say which
# one found what. The field-restricted ones carry the medicinal chemistry; the loose ones catch
# reviews and clinical papers that cite measurements made elsewhere.
QUERIES = {
    "title_inhibitor": 'TITLE:"transglutaminase" AND TITLE:inhibit*',
    "abstract_potency": ('(TITLE:"transglutaminase" OR ABSTRACT:"transglutaminase") '
                         'AND (ABSTRACT:IC50 OR ABSTRACT:"kinact" OR ABSTRACT:"inactivation") '
                         'AND inhibitor'),
    "tg2_celiac": '("transglutaminase 2" OR "tissue transglutaminase") AND (celiac OR coeliac)',
    "zed1227": 'ZED1227 OR vilagletistat OR "TAK-227" OR "ZED-1227"',
    "warheads": ('("transglutaminase 2" OR "tissue transglutaminase" OR hTG2) '
                 'AND (acrylamide OR dihydroisoxazole OR "alkyne" OR chloroacetamide '
                 'OR "Michael acceptor" OR covalent)'),
    "selectivity": ('("transglutaminase 2" OR "tissue transglutaminase") '
                    'AND (selectivity OR "factor XIII" OR TG1 OR TG3 OR isozyme)'),
}


def get(url, as_json=True, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                raw = r.read()
            return json.loads(raw) if as_json else raw
        except Exception:
            if i == tries - 1:
                return None
            time.sleep(2 * (i + 1))
    return None


def search(query, max_rows):
    """Every hit for one query, paged through Europe PMC's cursorMark."""
    out, cursor = [], "*"
    while len(out) < max_rows:
        url = (f"{EPMC}/search?query={urllib.parse.quote(query)}&resultType=core&format=json"
               f"&pageSize=100&cursorMark={urllib.parse.quote(cursor)}")
        d = get(url)
        if not d:
            break
        res = d.get("resultList", {}).get("result", [])
        out += res
        nxt = d.get("nextCursorMark")
        if not res or not nxt or nxt == cursor:
            break
        cursor = nxt
        time.sleep(0.2)
    return out[:max_rows]


def in_chembl(doi):
    """Does ChEMBL hold a document with this DOI? Answers "is this already curated"."""
    if not doi:
        return None
    d = get(f"{CHEMBL}?doi__iexact={urllib.parse.quote(doi)}&limit=1")
    if d is None:
        return None
    if not d["page_meta"]["total_count"]:
        return ""
    return d["documents"][0]["document_chembl_id"]


def row(r, query):
    ft = (r.get("fullTextIdList") or {}).get("fullTextId") or []
    return {
        "pmid": r.get("pmid"), "pmcid": r.get("pmcid"), "doi": (r.get("doi") or "").lower(),
        "title": (r.get("title") or "").strip(), "journal": (r.get("journalInfo") or {}).get(
            "journal", {}).get("title"),
        "year": (r.get("journalInfo") or {}).get("yearOfPublication"),
        "pub_type": "|".join((r.get("pubTypeList") or {}).get("pubType") or []),
        "is_open_access": r.get("isOpenAccess"), "has_fulltext": "Y" if ft else "N",
        "cited_by": r.get("citedByCount"), "found_by": query,
    }


# Titles that promise a potency table. A medicinal-chemistry paper says so in its title, and the
# first harvest showed why this matters: 517 documents downloaded in publication-date order yielded
# six tables with an endpoint column, because the TG2 literature is mostly biology and the SAR
# papers are a thin minority scattered through it.
PRIORITY = re.compile(
    r"inhibitor|inhibition|synthesis|structure[- ]activity|SAR\b|analog|derivativ|"
    r"warhead|covalent|design|discovery|potent|selectiv|scaffold|series", re.I)


def main(out_dir, max_per_query, check_chembl, fulltext_only, limit, title_regex):
    os.makedirs(f"{out_dir}/fulltext", exist_ok=True)
    sp = f"{out_dir}/search_results.csv"
    if fulltext_only and os.path.exists(sp):
        t = pd.read_csv(sp)
        print(f"reusing {sp}: {len(t)} articles")
        if title_regex:
            t = t[t.title.fillna("").str.contains(title_regex, case=False, regex=True)]
            print(f"{len(t)} match --title-regex {title_regex!r}")
        return fulltext(t, out_dir, limit)

    rows = []
    for name, q in QUERIES.items():
        hits = search(q, max_per_query)
        print(f"{name:<18} {len(hits):>4} records", flush=True)
        rows += [row(r, name) for r in hits]

    t = pd.DataFrame(rows)
    # One row per article; `found_by` keeps every query that found it.
    t["key"] = t.pmcid.fillna("") + "|" + t.pmid.fillna("") + "|" + t.doi.fillna("")
    agg = {c: "first" for c in t.columns if c not in ("key", "found_by")}
    agg["found_by"] = lambda s: "|".join(sorted(set(s)))
    t = t.groupby("key", as_index=False).agg(agg).drop(columns=["key"])
    print(f"\n{len(t)} distinct articles across {len(QUERIES)} queries")

    if check_chembl:
        seen = {}
        ids = []
        for doi in t.doi:
            if doi not in seen:
                seen[doi] = in_chembl(doi)
                time.sleep(0.12)
            ids.append(seen[doi])
        t["chembl_document"] = ids
        known = t.chembl_document.fillna("").ne("").sum()
        print(f"{known} of them have a ChEMBL document; {len(t) - known} do not "
              f"(uncurated, or curated without a DOI match)")

    t = t.sort_values(["year", "journal"], ascending=[False, True])
    t.to_csv(f"{out_dir}/search_results.csv", index=False)
    print(f"wrote {out_dir}/search_results.csv")
    return fulltext(t, out_dir, limit)


def fulltext(t, out_dir, limit):
    """Download JATS full text, the papers most likely to carry a potency table first."""
    oa = t[(t.has_fulltext == "Y") & t.pmcid.notna()].copy()
    oa["priority"] = oa.title.fillna("").str.contains(PRIORITY)
    oa = oa.sort_values(["priority", "year"], ascending=[False, False])
    if limit:
        oa = oa.head(limit)
    print(f"\ndownloading JATS full text for {len(oa)} open-access articles "
          f"({int(oa.priority.sum())} of them titled like medicinal chemistry, fetched first)",
          flush=True)
    index = []
    for pmcid in oa.pmcid:
        path = f"{out_dir}/fulltext/{pmcid}.xml"
        if os.path.exists(path) and os.path.getsize(path) > 2000:
            raw = open(path, "rb").read()
            status = "cached"
        else:
            raw = get(f"{EPMC}/{pmcid}/fullTextXML", as_json=False)
            status = "ok" if raw and len(raw) > 2000 else "unavailable"
            if status == "ok":
                with open(path, "wb") as fh:
                    fh.write(raw)
            time.sleep(0.3)
        n_tab = 0
        if raw and status != "unavailable":
            try:
                n_tab = len(ET.fromstring(raw).iter("table") and
                            list(ET.fromstring(raw).iter("table")))
            except ET.ParseError:
                status = "unparseable"
        index.append({"pmcid": pmcid, "bytes": len(raw or b""), "tables": n_tab,
                      "status": status})
    idx = pd.DataFrame(index)
    idx.to_csv(f"{out_dir}/fulltext_index.csv", index=False)
    ok = idx[idx.status.isin(["ok", "cached"])]
    print(f"wrote {out_dir}/fulltext_index.csv: {len(ok)} full texts, "
          f"{int(ok.tables.sum())} tables, {len(idx) - len(ok)} unavailable")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/discovery/raw/literature")
    ap.add_argument("--max-per-query", type=int, default=500)
    ap.add_argument("--no-chembl", action="store_true",
                    help="skip the ChEMBL DOI cross-reference (one request per distinct DOI)")
    ap.add_argument("--fulltext-only", action="store_true",
                    help="reuse an existing search_results.csv and only fetch full text")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after this many full texts (0 = all)")
    ap.add_argument("--title-regex", default="",
                    help="restrict the full-text fetch to titles matching this pattern")
    a = ap.parse_args()
    raise SystemExit(main(a.out_dir, a.max_per_query, not a.no_chembl, a.fulltext_only,
                          a.limit, a.title_regex))
