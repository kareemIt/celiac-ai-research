"""Pull potency tables out of the open-access TG2 literature, as tables rather than as prose.

Stage D2 (2026-11-25). `scripts/fetch_literature_tg2.py` downloads JATS XML from Europe PMC; this
reads the tables in it. A medicinal-chemistry paper puts its SAR in a table whose header names the
endpoint and whose first column labels the compound, so the extraction is: find the tables whose
header mentions a potency endpoint, and emit one row per (compound label, endpoint) cell.

What it gets and what it does not:

  * **Values, yes.** Header-declared endpoints with their units, cell by cell, with the paper's own
    compound label kept verbatim.
  * **Structures, no.** A paper's structures are images and its names are in the experimental
    section in formats no parser here can resolve -- there is no OPSIN on this machine (it needs
    Java, which is not installed) and PubChem's name lookup does not know unpublished compounds.
    Compound labels are therefore carried as labels, and the Stage D2 report counts how many
    measurements sit behind a label with no machine-readable structure.

Nothing is inferred: a cell that does not parse as a number is kept as text and flagged, a header
without a unit yields `unit = undeclared`, and no value is converted.

Writes results/literature_potency.csv and results/literature_tables.csv.

Usage: python scripts/extract_literature_potency.py [--lit-dir D] [--out F]
"""
import argparse
import glob
import os
import re
import sys
import xml.etree.ElementTree as ET

import pandas as pd

# Endpoint patterns matched against a table header cell. Ordered: the first match wins, so
# kinact/KI is tested before kinact and KI.
HEADERS = [
    ("Kinact_KI", r"k\s*inact\s*/\s*K\s*[IiLl1]|k\s*obs\s*/\s*\[?\s*I|second[- ]order"),
    ("Kinact", r"\bk\s*inact\b|\bk\s*2\b"),
    ("KI", r"\bK\s*[IL]\b(?!\s*/)"),
    ("IC50", r"\bIC\s*50\b|\bpIC\s*50\b"),
    ("Ki", r"\bK\s*i\b"),
    ("Kd", r"\bK\s*d\b"),
    ("EC50", r"\bEC\s*50\b"),
    ("Inhibition", r"%\s*inhibition|inhibition\s*\(%\)"),
]
UNIT = r"(nM|µM|uM|μM|mM|pM|M\s*-1\s*min\s*-1|M−1\s*min−1|min\s*-1|min−1|s\s*-1|%|" \
       r"10\s*3\s*/?\s*M\s*/?\s*min|mM\s*-1\s*min\s*-1)"
TG2_WORDS = r"TG\s?2|TGase\s?2|transglutaminase\s?2|tissue transglutaminase|hTG2"


def text(node):
    return re.sub(r"\s+", " ", "".join(node.itertext())).strip()


def tables(root):
    for tw in root.iter("table-wrap"):
        label = next((text(x) for x in tw.iter("label")), "")
        caption = next((text(x) for x in tw.iter("caption")), "")
        for t in tw.iter("table"):
            rows = []
            for tr in t.iter("tr"):
                cells = [text(c) for c in tr if c.tag in ("td", "th")]
                if cells:
                    rows.append(cells)
            if rows:
                yield label, caption, rows


def header_row(rows, look=3):
    """Which row is the header? The one carrying the most endpoint columns, among the first few.

    JATS tables from several publishers open with an empty spanning row before the real header --
    four of the five tables in the keto-alkyne paper do -- so taking row 0 silently loses the
    endpoint columns and the table yields nothing.
    """
    best, best_n = 0, -1
    for i, r in enumerate(rows[:look]):
        n = sum(1 for c in r if classify(c)[0])
        if n > best_n:
            best, best_n = i, n
    return best


def classify(header_cell):
    for name, pat in HEADERS:
        if re.search(pat, header_cell, re.I):
            m = re.search(UNIT, header_cell)
            return name, (m.group(1) if m else "undeclared")
    return None, None


def numeric(cell):
    """The number a cell states, and the relation if it carries one. None if it states none."""
    c = cell.replace(",", "").replace("−", "-").strip()
    rel = "="
    m = re.match(r"^\s*([<>≤≥~])\s*", c)
    if m:
        rel = {"≤": "<=", "≥": ">="}.get(m.group(1), m.group(1))
        c = c[m.end():]
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)(?:\s*[±±]\s*\d+(?:\.\d+)?)?", c)
    return (rel, float(m.group(1))) if m else (None, None)


def main(lit_dir, out):
    files = sorted(glob.glob(f"{lit_dir}/fulltext/*.xml"))
    print(f"{len(files)} full-text documents")
    meta = {}
    sp = f"{lit_dir}/search_results.csv"
    if os.path.exists(sp):
        s = pd.read_csv(sp)
        meta = {r.pmcid: r for r in s.itertuples() if isinstance(r.pmcid, str)}

    rows, tabrows = [], []
    for path in files:
        pmcid = os.path.basename(path)[:-4]
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        body = " ".join(text(x) for x in root.iter("abstract"))
        title = next((text(x) for x in root.iter("article-title")), "")
        about_tg2 = bool(re.search(TG2_WORDS, title + " " + body, re.I))
        for label, caption, trows in tables(root):
            h = header_row(trows)
            header = trows[h]
            eps = [(i, *classify(x)) for i, x in enumerate(header)]
            eps = [(i, name, unit) for i, name, unit in eps if name]
            tabrows.append({"pmcid": pmcid, "table": label, "caption": caption[:200],
                            "rows": len(trows) - h - 1, "columns": len(header),
                            "header_row": h,
                            "endpoint_columns": "|".join(sorted({n for _, n, _ in eps})),
                            "about_tg2": about_tg2})
            if not eps:
                continue
            for tr in trows[h + 1:]:
                if not tr or len(tr) < 2:
                    continue
                compound = tr[0]
                for i, name, unit in eps:
                    if i >= len(tr):
                        continue
                    rel, val = numeric(tr[i])
                    rows.append({
                        "pmcid": pmcid, "doi": getattr(meta.get(pmcid), "doi", None),
                        "year": getattr(meta.get(pmcid), "year", None),
                        "journal": getattr(meta.get(pmcid), "journal", None),
                        "in_chembl": getattr(meta.get(pmcid), "chembl_document", None),
                        "about_tg2": about_tg2, "table": label, "caption": caption[:160],
                        "compound_label": compound[:60], "endpoint": name, "unit": unit,
                        "relation": rel, "value": val, "cell": tr[i][:40],
                        "header": header[i][:80]})

    m = pd.DataFrame(rows)
    t = pd.DataFrame(tabrows)
    os.makedirs("results", exist_ok=True)
    m.to_csv(out, index=False)
    t.to_csv("results/literature_tables.csv", index=False)
    print(f"wrote {out}: {len(m)} table cells carrying an endpoint")
    print(f"wrote results/literature_tables.csv: {len(t)} tables, "
          f"{int((t.endpoint_columns != '').sum())} with an endpoint column")
    if not len(m):
        return 0
    num = m[m.value.notna()]
    tg2 = num[num.about_tg2]
    print(f"\n{len(num)} cells parse as a number; {len(tg2)} of those are in TG2 papers")
    print("\nby endpoint, TG2 papers only (cells / papers / compound labels):")
    g = tg2.groupby("endpoint")
    print(pd.DataFrame({"cells": g.size(), "papers": g.pmcid.nunique(),
                        "labels": g.compound_label.nunique()}).sort_values(
        "cells", ascending=False).to_string())
    uncurated = tg2[tg2.in_chembl.isna() | tg2.in_chembl.eq("")]
    print(f"\n{uncurated.pmcid.nunique()} TG2 papers with extracted values have no ChEMBL "
          f"document, carrying {len(uncurated)} values over "
          f"{uncurated.compound_label.nunique()} compound labels")
    print("\ntop uncurated papers by extracted values:")
    print(uncurated.groupby(["pmcid", "year"]).size().sort_values(
        ascending=False).head(12).to_string())
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lit-dir", default="data/discovery/raw/literature")
    ap.add_argument("--out", default="results/literature_potency.csv")
    a = ap.parse_args()
    sys.exit(main(a.lit_dir, a.out))
