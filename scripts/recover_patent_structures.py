"""Recover the WO 2025/008627 A1 example structures from their drawings, and refuse the uncertain.

Stage D3 left 28 patent compounds with a measured TG2 IC50 and no machine-readable structure: their
identity exists only as a drawing inside a table image. Four more (Ex-1, Ex-12, Ex-17, Ex-31) had
been resolved from the patent's own systematic names with OPSIN and validated against its reported
[M+H]+.

This script segments the patent's table pages, recognises each drawing with DECIMER, and admits a
structure only when evidence **other than molecular mass** supports it.

**Why mass alone is not enough, and what is used instead.** A mass is one number and many wrong
structures share it. Ex-3 and Ex-4 are regioisomers that differ only in where a methyl sits; both
are C18H23N5O5S and both are reported at ~422.2. A pipeline that accepted on mass would accept
either structure for either compound. So every admitted structure must pass, in addition to mass:

  * **the series scaffold test** -- the patent's examples are all an acrylamide warhead joined
    through a glycinamide or 4-aminopiperidine linker to a sulfonylated heteroaromatic. A
    recognised structure lacking the acrylamide is an intermediate or a mis-read, and several
    segments on these pages genuinely are intermediates;
  * **an independent identification** -- either an exact InChIKey match to a structure OPSIN
    derived from the patent's own name for that compound, or a human reading of the drawing
    recorded in the page map (`visually_confirmed`). Nothing is admitted on the model's say-so
    plus a mass.

**The positive control is the point of the design.** Ex-12 and Ex-17 have both a drawing and an
OPSIN structure from their name, so recognition can be scored against a reference it never saw.
That measured accuracy is what licenses the rest, and it is reported rather than assumed.

Stereochemistry is recorded, never invented: `src/data/identity.py` assigns a specification tier,
and a structure whose drawing states no configuration stays unspecified.

Runs under an **isolated** interpreter, never the pinned research venv, which has no pip and whose
contents every published result depends on. Build one with:

    uv venv --python 3.11 ~/ocsr-env/.venv
    uv pip install --python ~/ocsr-env/.venv/bin/python decimer decimer-segmentation rdkit \
        "numpy<2" "pandas<2.3"
    ~/ocsr-env/.venv/bin/python scripts/recover_patent_structures.py

`numpy<2` is required: TensorFlow 2.14 fails to import against numpy 2.x with a bfloat16 ABI error.

Writes results/patent_ocsr_recovered.csv and results/patent_ocsr_summary.csv.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.Descriptors import ExactMolWt  # noqa: E402
from rdkit.Chem.inchi import MolToInchiKey  # noqa: E402
from rdkit.Chem.rdMolDescriptors import CalcMolFormula  # noqa: E402

RDLogger.DisableLog("rdApp.*")

PAGES = "data/discovery/raw/patents/tables/pages"
PAGE_MAP = "data/discovery/raw/patents/WO2025008627A1_page_map.csv"
OPSIN = "data/discovery/processed/opsin_resolved.csv"
TABLES = "data/discovery/raw/patents/WO2025008627A1_tables.csv"
MASTER = "data/discovery/processed/tg2_master_labels.csv"
OUT = "results/patent_ocsr_recovered.csv"
PROTON = 1.00728

#: Every example in this patent is an acrylamide. Without the warhead the segment is an
#: intermediate or a mis-read -- both occur on these pages and both must be refused.
ACRYLAMIDE = Chem.MolFromSmarts("C=CC(=O)N")
#: ...joined through a linker nitrogen to a sulfonyl group.
SULFONYL = Chem.MolFromSmarts("S(=O)(=O)")


def segment_and_recognise(page_path, workdir):
    """[(index, smiles)] for one page, in top-to-bottom order.

    `expand=False` is deliberate. The expansion step completes structures clipped by table borders,
    but in this version it crashes on these pages: `_detect_hough_lines` unpacks `line[0]` as four
    values while this OpenCV returns HoughLinesP as (N, 4), so `line[0]` is a scalar. Without
    expansion the segmenter returns exactly one region per table row on every page here, and the
    drawings sit well inside their cells, so nothing is clipped. If a future page does clip a
    structure, the scaffold test is what catches it.
    """
    import cv2
    from decimer_segmentation import segment_chemical_structures
    from DECIMER import predict_SMILES

    image = cv2.imread(page_path)
    if image is None:
        return []
    segments = segment_chemical_structures(image, expand=False)
    os.makedirs(workdir, exist_ok=True)
    out = []
    for i, seg in enumerate(segments):
        f = os.path.join(workdir, f"seg{i:02d}.png")
        cv2.imwrite(f, seg)
        out.append((i, predict_SMILES(f)))
    return out


def has_series_scaffold(mol):
    """Is this the patent's own chemotype? Acrylamide plus a sulfonyl group."""
    return bool(mol.HasSubstructMatch(ACRYLAMIDE) and mol.HasSubstructMatch(SULFONYL))


def opsin_reference():
    """{label: inchikey} for the compounds already resolved from the patent's systematic names."""
    if not os.path.exists(OPSIN):
        return {}
    d = pd.read_csv(OPSIN)
    d = d[d.validated.astype(str).eq("True") & d.structure_id.notna()]
    return dict(zip(d.label.astype(str), d.structure_id.astype(str)))


def assess(smiles, row, reference, tol):
    """Every check that ran, and whether the structure is admitted.

    `admitted` requires the scaffold, a parse, and an identification that is not the mass:
    either the OPSIN InChIKey or a recorded human reading of the drawing. Mass is necessary and
    never sufficient -- `mass_ok` alone leaves the row `needs_manual_review`.

    A row may carry `manual_smiles`, a structure read from the drawing by a person. It is used
    **only after** the model's own output has been assessed and failed, it is marked as such in
    `structure_source`, and it still has to pass every check the model's output would have had to
    pass. Ex-32 is why this exists: its drawing labels the two terminal deuteriums `D`, DECIMER
    read one as iodine, and the resulting structure missed the reported mass by 125 Da. The
    recovery is a human reading, so the record says so rather than crediting the model.
    """
    rec = {"recognised_smiles": smiles, "parses": False, "mass_ok": None,
           "scaffold_ok": False, "opsin_check": "no reference", "admitted": False,
           "needs_manual_review": True, "reason": "", "structure_source": "decimer"}
    verdict = _assess_one(smiles, row, reference, tol, rec)
    manual = row.get("manual_smiles")
    if not verdict["admitted"] and isinstance(manual, str) and manual.strip():
        alt = {"recognised_smiles": smiles, "parses": False, "mass_ok": None,
               "scaffold_ok": False, "opsin_check": "no reference", "admitted": False,
               "needs_manual_review": True, "reason": "",
               "structure_source": "human reading (DECIMER output failed validation)",
               "decimer_failure": verdict["reason"]}
        alt = _assess_one(manual.strip(), row, reference, tol, alt)
        alt["recognised_smiles"] = smiles      # keep what the model actually said
        alt["admitted_smiles"] = manual.strip()
        if alt["admitted"]:
            return alt
    verdict["admitted_smiles"] = smiles if verdict["admitted"] else None
    return verdict


def _assess_one(smiles, row, reference, tol, rec):
    """The checks themselves, against one candidate structure."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        rec["reason"] = "candidate structure does not parse as a molecule"
        return rec
    rec.update({"parses": True, "formula": CalcMolFormula(mol),
                "computed_mh_plus": round(ExactMolWt(mol) + PROTON, 4),
                "inchikey": MolToInchiKey(mol)})
    rec["scaffold_ok"] = has_series_scaffold(mol)

    reported = row.get("reported_mh_plus")
    if pd.notna(reported):
        rec["mass_ok"] = bool(abs(rec["computed_mh_plus"] - float(reported)) <= tol)

    ref = reference.get(str(row["label"]))
    if ref:
        rec["opsin_check"] = "match" if ref == rec["inchikey"] else f"MISMATCH (reference {ref})"

    visual = str(row.get("visually_confirmed", "")).strip().lower() == "yes"
    independent = rec["opsin_check"] == "match" or visual
    rec["independent_evidence"] = ("opsin inchikey" if rec["opsin_check"] == "match"
                                   else "human reading of the drawing" if visual else "none")

    if not rec["scaffold_ok"]:
        rec["reason"] = "no acrylamide/sulfonyl scaffold: an intermediate or a mis-read"
    elif rec["opsin_check"].startswith("MISMATCH"):
        rec["reason"] = "contradicts the structure OPSIN derived from the patent's own name"
    elif rec["mass_ok"] is False:
        rec["reason"] = "computed [M+H]+ disagrees with the patent's reported value"
    elif not independent:
        rec["reason"] = "mass agrees but nothing independent of mass supports it"
    elif rec["mass_ok"] is None and rec["opsin_check"] != "match":
        rec["reason"] = "no reported mass on this page and no OPSIN reference"
    else:
        rec.update({"admitted": True, "needs_manual_review": False, "reason": "admitted"})
    return rec


def main(tol, workroot):
    if not os.path.exists(PAGE_MAP):
        raise SystemExit(f"{PAGE_MAP} is missing: it records which drawing is which compound")
    page_map = pd.read_csv(PAGE_MAP)
    reference = opsin_reference()
    print(f"page map: {len(page_map)} drawings over {page_map.page.nunique()} pages; "
          f"{len(reference)} OPSIN reference structures available")

    rows = []
    for page, group in page_map.groupby("page", sort=True):
        path = f"{PAGES}/{page}.png"
        if not os.path.exists(path):
            print(f"  {page}: image missing -- skipped")
            continue
        got = dict(segment_and_recognise(path, os.path.join(workroot, page)))
        expected = len(group)
        if len(got) != expected:
            # Printed, not raised: a page whose segment count drifts means the map no longer
            # describes the image, and every row on it would be attributed to the wrong compound.
            print(f"  {page}: SEGMENT COUNT {len(got)} != {expected} mapped drawings -- "
                  f"attribution on this page is not trustworthy and its rows are flagged")
        for _, row in group.iterrows():
            smiles = got.get(int(row.segment_index))
            rec = assess(smiles, row, reference, tol)
            if len(got) != expected:
                rec.update({"admitted": False, "needs_manual_review": True,
                            "reason": "segment count does not match the page map"})
            rows.append({**row.to_dict(), **rec})
        print(f"  {page}: {len(got)} segments, {expected} mapped")

    d = pd.DataFrame(rows)
    examples = d[d.kind == "example"].copy()

    # Attach the measured potency, so a recovered structure never travels without its measurement.
    if os.path.exists(TABLES):
        t = pd.read_csv(TABLES)
        ic50 = t[(t.endpoint == "IC50") & (t.target == "TG2")]
        examples = examples.merge(
            ic50[["compound", "value_nM"]].rename(
                columns={"compound": "label", "value_nM": "tg2_ic50_nM"}),
            on="label", how="left")

    # Deduplicate against the master discovery dataset, by constitution.
    if os.path.exists(MASTER):
        master = pd.read_csv(MASTER, low_memory=False)
        known = set(master.constitution_id.dropna().astype(str))
        examples["constitution_id"] = examples.inchikey.astype(str).str.split("-").str[0]
        examples["already_in_master"] = examples.constitution_id.isin(known)
    os.makedirs("results", exist_ok=True)
    examples.to_csv(OUT, index=False)

    adm = examples[examples.admitted]
    controls = examples[examples.opsin_check == "match"]
    mism = examples[examples.opsin_check.astype(str).str.startswith("MISMATCH")]
    print(f"\n## positive control: drawings whose compound also has an OPSIN structure")
    print(f"  checked {len(controls) + len(mism)}, exact InChIKey matches {len(controls)}, "
          f"mismatches {len(mism)}")
    print(f"\n## outcome over {len(examples)} mapped example drawings")
    print(f"  admitted                       {len(adm)}")
    print(f"  flagged for manual review      {int(examples.needs_manual_review.sum())}")
    if len(examples):
        print(f"  mass agreed where reported     "
              f"{int(examples.mass_ok.eq(True).sum())} of {int(examples.mass_ok.notna().sum())}")
        print(f"  carried the series scaffold    {int(examples.scaffold_ok.sum())}")
    if "already_in_master" in examples:
        print(f"  admitted and new to the master dataset "
              f"{int((adm.already_in_master == False).sum())}")
    if len(adm) and "tg2_ic50_nM" in adm:
        print(f"  admitted with a measured TG2 IC50      {int(adm.tg2_ic50_nM.notna().sum())}")
    for _, r in examples[examples.needs_manual_review].iterrows():
        print(f"    REVIEW {r.label:8s} {r.reason}")

    summary = pd.DataFrame([
        {"quantity": "mapped example drawings", "count": len(examples)},
        {"quantity": "admitted", "count": int(len(adm))},
        {"quantity": "flagged for manual review", "count": int(examples.needs_manual_review.sum())},
        {"quantity": "positive controls matched", "count": int(len(controls))},
        {"quantity": "positive controls mismatched", "count": int(len(mism))},
        {"quantity": "admitted and new to the master dataset",
         "count": int((adm.already_in_master == False).sum()) if "already_in_master" in adm else 0},
        {"quantity": "admitted with a measured TG2 IC50",
         "count": int(adm.tg2_ic50_nM.notna().sum()) if "tg2_ic50_nM" in adm else 0},
    ])
    summary.to_csv("results/patent_ocsr_summary.csv", index=False)
    print(f"\nwrote {OUT} and results/patent_ocsr_summary.csv")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=0.3,
                    help="[M+H]+ tolerance in Da; the patent reports one decimal place")
    ap.add_argument("--workdir", default=os.path.expanduser("~/ocsr-env/segments"),
                    help="where segmented drawings are written; outside the repository")
    a = ap.parse_args()
    sys.exit(main(a.tol, a.workdir))
