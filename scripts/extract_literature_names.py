"""Stage D3 workstream E: recover structures for the two uncurated SAR papers' compound labels.

Stage D2 ended with 56 compound labels carrying covalent kinetics and no machine-readable
structure, in the one chemotype the committed set is thinnest on:

    10.1039/d5md00815h  PMC12631574  RSC Med Chem 2026, hydrophobic irreversible TG2 inhibitors
    10.1039/d5md00777a  PMC12560834  RSC Med Chem 2025, the keto-alkyne warhead series

Both papers' JATS full text is already cached under `data/discovery/raw/literature/fulltext/`, and
both state each compound's systematic name immediately before its synthesis paragraph, in the form

    <IUPAC name> (<label>)  ... HRMS (ESI-QTOF) m/z (M + Na)+ calcd for C19H27N3O5Na: 400.1848 ...

so the name, the label and the paper's own formula are all extractable offline. This script does the
extraction only. Resolution and validation are `scripts/resolve_names_opsin.py`, which already
checks a parsed structure against the source's reported formula, [M+H]+ and InChIKey and writes a
failing row out as unresolved -- there is no reason to reimplement that here.

**The adduct is normalised to a neutral formula, and that is deliberate.** The brief is explicit
that molecular mass agreement alone does not establish structural identity, and a formula match is
the stronger check: it constrains every element count, not one sum. `(M + Na)+ calcd for
C19H27N3O5Na` is the sodiated ion, so the neutral formula is C19H27N3O5; `(M + H)+ calcd for
C19H28N3O5` is the protonated ion, so one hydrogen comes off. An adduct this script cannot normalise
with certainty yields **no** formula rather than a guessed one, and the row then carries only its
mass -- which the report must describe as the weaker evidence it is.

Stereochemistry is reported, never inferred: `name_states_stereo` records whether the paper's own
name carries a stereo-descriptor at all. A structure resolved from a name without one is
constitutionally identified and stereochemically unspecified, and must not be written down as a
single stereoisomer.

Writes data/discovery/processed/literature_names.csv, ready for the resolver.

Usage: python scripts/extract_literature_names.py
       python scripts/resolve_names_opsin.py --in data/discovery/processed/literature_names.csv \
              --out data/discovery/processed/literature_resolved.csv
"""
import os
import re
import sys
import xml.etree.ElementTree as ET

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

FULLTEXT = "data/discovery/raw/literature/fulltext"
POTENCY = "results/literature_potency.csv"
OUT = "data/discovery/processed/literature_names.csv"

PAPERS = {"PMC12631574": "10.1039/d5md00815h", "PMC12560834": "10.1039/d5md00777a"}

# A compound heading: the systematic name, then its label in parentheses. The name must look like a
# systematic name -- it has to contain a locant or a recognised suffix -- or every "(2)" in the
# discussion would capture the sentence before it.
HEADING = re.compile(
    r"(?P<name>[A-Za-z0-9\[\]\(\)\{\}'`,\.′’‘‐-―+\- ]{18,400}?)"
    r"\s*\((?P<label>[0-9]{1,2}[A-Za-z]{0,3})\)\s")
NAME_LOOKS_SYSTEMATIC = re.compile(
    r"\d-|yl\b|yl\)|oxo|amino|carboxam|carbamate|benzyl|phenyl|methyl|ethyl|piperaz|piperid|"
    r"pyrrolidin|triazol|isoxazol|oxazol|prop-|but-|hex-|pent-|acetam|sulfon|nitrile|anilino|"
    r"adamant|morpholin|azid|fluoro|chloro|bromo|iodo|hydroxy|methoxy", re.I)

# HRMS lines, in the two orders these journals use. The adduct may come before the formula
# (`m/z (M + Na)+ calcd for C19H27N3O5Na: 400.1848`) or after it
# (`calc'd for C14H11F5O2 [M.]+ : 306.0679`), and element counts are spaced by the typesetter.
# These are compiled WITHOUT re.IGNORECASE on purpose. With it, the lowercase `m` of the `m / z`
# that precedes the adduct matches the adduct's `M`, so `m / z (M + Na) + calcd for ...Na` parses as
# adduct `M` -- and every sodiated formula is then handed on un-normalised, with the Na still in it.
# Case matters here, so the few genuinely variable words are spelled out as classes instead.
_ADDUCT = r"[\[(]\s*M\s*(?:[+\-−·˙∙]\s*(?:NH\s*4|H|Na|K)?)?\s*[\])]"
_FORMULA = r"(?:[A-Z][a-z]?\s*[0-9]*\s*){1,25}?"
_CALCD = r"[Cc]alc(?:ulate)?'?d?\.?\s*(?:for)?"
HRMS_PATTERNS = (
    re.compile(rf"HRMS[^.]{{0,100}}?(?P<adduct>{_ADDUCT})\s*\+?\s*[^:]{{0,60}}?"
               rf"{_CALCD}\s+(?P<formula>{_FORMULA})\s*:\s*(?P<mass>\d{{2,4}}\.\d{{3,5}})"),
    re.compile(rf"HRMS[^.]{{0,100}}?{_CALCD}\s+(?P<formula>{_FORMULA})\s*"
               rf"(?P<adduct>{_ADDUCT})\s*[·˙]?\s*\+?\s*:\s*"
               rf"(?P<mass>\d{{2,4}}\.\d{{3,5}})"),
)

# A candidate "name" containing any of these is a sentence of synthesis prose that the heading
# regex over-captured, not a compound name. A systematic name never contains them.
PROSE = re.compile(r"\bmmol\b|\beq\.|\busing\b|\bwas\b|\bwere\b|\bobtained\b|\bprocedure\b"
                   r"|\badded\b|\bgive\b|\bafford|\bsolution\b|\bstirred\b|\byield", re.I)


def find_hrms(body):
    """The first HRMS match under either ordering. Returns the match or None."""
    for pat in HRMS_PATTERNS:
        m = pat.search(body)
        if m:
            return m
    return None
STEREO = re.compile(r"\((?:[0-9]*[RSEZ](?:\*)?[,)])|\(±\)|\brac\b|\(R\)|\(S\)|\(E\)|\(Z\)")

# Normalising an adduct to the neutral molecule: which atom to remove from the printed formula, and
# how many. `m` is the radical cation [M]+, whose formula is already the neutral one. An ammonium
# adduct would need N and 4 H removed, which is not a single-atom edit, so it is left unnormalised
# rather than approximated -- the row then carries no formula and says so.
ADDUCT_STRIP = {"m+h": ("H", 1), "m+na": ("Na", 1), "m+k": ("K", 1),
                "m": (None, 0), "m-h": ("H", -1)}


def text_of(pmcid):
    t = ET.parse(f"{FULLTEXT}/{pmcid}.xml")
    return re.sub(r"\s+", " ", " ".join(t.getroot().itertext()))


def parse_formula(raw):
    """`C 19 H 27 N 3 O 5 Na` -> {"C": 19, "H": 27, ...}. Counts default to 1, as in chemistry."""
    out = {}
    for el, n in re.findall(r"([A-Z][a-z]?)\s*(\d*)", raw.replace(" ", "")):
        if el:
            out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def render_formula(counts):
    """Hill order: carbon, hydrogen, then the rest alphabetically -- the order RDKit's
    CalcMolFormula emits, so the resolver's string comparison lines up."""
    parts = []
    for el in ["C", "H"] + sorted(k for k in counts if k not in ("C", "H")):
        n = counts.get(el, 0)
        if n:
            parts.append(el + (str(n) if n > 1 else ""))
    return "".join(parts)


def neutral_formula(adduct, raw):
    """The neutral molecule's formula, or None when the adduct cannot be normalised with certainty.

    Returning None is the point: a guessed formula would pass the resolver's strongest check for
    the wrong reason, which is worse than having no formula at all.
    """
    key = adduct.lower().replace("−", "-")
    key = re.sub(r"[^a-z0-9+\-]", "", key)
    if key not in ADDUCT_STRIP:
        return None, key
    el, n = ADDUCT_STRIP[key]
    counts = parse_formula(raw)
    if el is None:
        return render_formula(counts), key
    if counts.get(el, 0) < n:
        return None, key          # the paper's formula does not contain the adduct atom
    counts[el] -= n
    return render_formula(counts), key


def clean_name(raw):
    """Strip what the heading regex over-captured from the left of a compound name.

    The regex is greedy leftwards, so a name is routinely preceded by the tail of the previous
    paragraph: the found mass of the compound before it (`344.1933. N-2-[4-...`) or a bare
    superscript reference number that the JATS flattening left inline (`47 1-Azidohexane`). Both
    read as part of the name and both make OPSIN fail on a name that is otherwise perfectly good.
    """
    name = raw.strip(" ,.;:")
    # last sentence boundary, which a systematic name never contains
    name = re.split(r"(?<=[a-z])\.\s+(?=[A-Z0-9(])", name)[-1].strip()
    # then any leading run of standalone numbers: masses, yields, reference markers
    while True:
        cut = re.sub(r"^\(?\d+(?:\.\d+)?\)?\s*[.,;:]?\s+", "", name, count=1)
        if cut == name:
            return name.strip(" ,.;:")
        name = cut


# PMC12631574 names its whole acrylamide series in a style OPSIN rejects (HTTP 404):
#   "N-2-[4-[(3-Chloroadamantanecarbonyl)-1-piperazinyl]-2-oxoethyl]propenamide"
# where IUPAC would write
#   "N-[2-[4-(3-Chloroadamantanecarbonyl)piperazin-1-yl]-2-oxoethyl]prop-2-enamide".
# The three edits below are purely structural -- bracketing, the piperazinyl locant, and the
# acrylamide's double-bond position. **No substituent text is touched**, so the regiochemistry
# (which distinguishes 7a's 2-biphenyl from 7b's 3-biphenyl) still comes from the paper's own name
# and not from this script. That matters, because those two differ only in regiochemistry and share
# a molecular formula: a formula check cannot tell them apart, so the formula check alone does not
# license rewriting the substituent, and it is not rewritten.
NORMALISE = (
    (re.compile(r"^N\s*-\s*2-\[(.+)\]\s*propenamide$", re.I), r"N-[2-[\1]-2-oxoethyl]prop-2-enamide"),
    (re.compile(r"-1-piperazinyl\]"), r"piperazin-1-yl]"),
)


def normalise_name(name):
    """A second candidate spelling for a name OPSIN rejects, or None if no rule applies.

    Returned as an *alternative*, never a replacement: the resolver tries the paper's own name
    first and only falls back to this, and the row records which spelling succeeded.
    """
    m = re.match(r"^N\s*-\s*2-\[(?P<core>.+)-2-oxoethyl\]\s*propenamide$", name, re.I)
    if not m:
        return None
    core = m.group("core")
    # "4-[(X)-1-piperazinyl]" -> "4-(X)piperazin-1-yl"
    core = re.sub(r"4-\[\((?P<sub>.+)\)-1-piperazinyl\]$", r"4-(\g<sub>)piperazin-1-yl", core)
    if "piperazin-1-yl" not in core:
        return None
    return f"N-[2-[{core}]-2-oxoethyl]prop-2-enamide"


def blocks(txt):
    """Every (name, label) heading with the HRMS that follows it before the next heading."""
    heads = [m for m in HEADING.finditer(txt) if NAME_LOOKS_SYSTEMATIC.search(m.group("name"))]
    out = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(txt)
        body = txt[m.end():end]
        hr = find_hrms(body)
        name = clean_name(m.group("name"))
        if not name or PROSE.search(name):
            continue
        rec = {"label": m.group("label"), "name": name, "name_chars": len(name),
               "name_alt": normalise_name(name),
               "name_states_stereo": bool(STEREO.search(name)),
               "hrms_found": hr is not None}
        if hr:
            formula, key = neutral_formula(hr.group("adduct"), hr.group("formula"))
            rec.update({"reported_adduct": key, "reported_ion_formula":
                        render_formula(parse_formula(hr.group("formula"))),
                        "formula": formula, "reported_ion_mass": float(hr.group("mass"))})
            # The resolver's mass check computes ExactMolWt + a proton, so only an [M+H]+ mass is
            # comparable to it. Any other adduct's mass is kept for the record, not for validation.
            if key == "m+h":
                rec["mh_plus"] = float(hr.group("mass"))
        out.append(rec)
    return out


def main():
    pot = pd.read_csv(POTENCY) if os.path.exists(POTENCY) else pd.DataFrame()
    rows = []
    for pmcid, doi in PAPERS.items():
        path = f"{FULLTEXT}/{pmcid}.xml"
        if not os.path.exists(path):
            print(f"  {pmcid}: full text not cached -- skipped")
            continue
        got = blocks(text_of(pmcid))
        # One label can head several paragraphs (an intermediate reused later); keep the block that
        # actually carries an HRMS, and the longest name among those, which is the full compound.
        best = {}
        for r in got:
            k = r["label"]
            prev = best.get(k)
            if prev is None or (r["hrms_found"], r["name_chars"]) > (prev["hrms_found"], prev["name_chars"]):
                best[k] = r
        # The potency labels of THIS paper. Matching against every paper's labels at once would
        # mark a synthesis intermediate numbered "13" here as having a potency value because a
        # different paper happens to have a compound 13 -- six rows were wrong that way.
        want = (set(pot.loc[pot.pmcid == pmcid, "compound_label"].astype(str))
                if len(pot) else set())
        have = set(best)
        print(f"  {pmcid} ({doi}): {len(got)} headings, {len(best)} distinct labels, "
              f"{sum(r['hrms_found'] for r in best.values())} with an HRMS formula")

        # A potency-table label can carry a footnote letter the typesetter appended to the cell
        # ("8B" + footnote "a" -> "8Ba"), which is not part of the compound's label. The footnote
        # reading is recorded in `label_matched_via` rather than silently applied, so a wrong
        # de-footnoting cannot pass as an exact match.
        direct, viafoot, missing = set(), {}, set()
        for w in want:
            if w in have:
                direct.add(w)
            elif re.fullmatch(r".+[a-z]", w) and w[:-1] in have:
                viafoot[w] = w[:-1]
            else:
                missing.add(w)
        for label, r in best.items():
            r["label_matched_via"] = "exact" if label in want else None
            r["potency_label"] = label if label in want else None
        for w, base in viafoot.items():
            best[base]["label_matched_via"] = f"footnote-stripped from {w}"
            best[base]["potency_label"] = w
        if want:
            print(f"    potency-table labels: {len(want)}; matched exactly: {len(direct)}; "
                  f"matched after stripping a footnote letter: {len(viafoot)}; "
                  f"unmatched: {sorted(missing)}")

        # Appended only now: `rows.append({**r})` copies, so any field written to `best` after this
        # point never reaches the output. That is how the twelve footnote-stripped matches were
        # silently lost from an earlier run.
        for r in best.values():
            rows.append({"pmcid": pmcid, "doi": doi, **r})

    d = pd.DataFrame(rows)
    if not len(d):
        print("nothing extracted")
        return 1
    d["has_potency_value"] = d.potency_label.notna()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    d.to_csv(OUT, index=False)
    print(f"\n## extracted {len(d)} named compounds, "
          f"{int(d.has_potency_value.sum())} of them with a measured potency value")
    print(f"  with a normalised neutral formula (the strong check): "
          f"{int(d.formula.notna().sum()) if 'formula' in d else 0}")
    print(f"  with an [M+H]+ mass the resolver can check: "
          f"{int(d.mh_plus.notna().sum()) if 'mh_plus' in d else 0}")
    print(f"  whose own name states stereochemistry: {int(d.name_states_stereo.sum())}")
    print(f"\nwrote {OUT}")
    print("  next: python scripts/resolve_names_opsin.py --in", OUT,
          "--out data/discovery/processed/literature_resolved.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
