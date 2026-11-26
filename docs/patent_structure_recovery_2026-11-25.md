# Recovering the WO 2025/008627 A1 structures from their drawings

Date: 2026-11-25, **completed 2026-11-26**. Status: **all 30 Table 23 compounds now have a
structure; nothing remains unresolved.** This document records the first pass, which recovered
25 of 28 and left Ex-28, Ex-29 and Ex-32 outstanding. Those three were finished the next day by
fetching the remaining page images: see `docs/discovery_decision_2026-11-26.md` section 1 for
the reconciled counts, the third positive control (Ex-31) and the one recognition failure
(Ex-32, whose deuterium labels were read as iodine and which the mass check rejected). No structure was guessed. The pinned research
environment was not modified.

This closes the blocker Stage D2 and Stage D3 both named first: the patent's example compounds have
a measured TG2 IC50 and an identity that exists only as a drawing inside a table image.

Reproduce (the recovery step needs an isolated interpreter; everything else does not):

```bash
uv venv --python 3.11 ~/ocsr-env/.venv
uv pip install --python ~/ocsr-env/.venv/bin/python decimer decimer-segmentation rdkit \
    "numpy<2" "pandas<2.3"
~/ocsr-env/.venv/bin/python scripts/recover_patent_structures.py
pytest tests/test_patent_ocsr.py
```

---

## 1. What was recovered

| | count |
|---|---|
| compounds with a measured IC50 and no machine-readable structure, before this work | 28 |
| **recovered from their drawings and admitted** | **25** |
| still unresolved | **3** — Ex-28, Ex-29, Ex-32 |
| additionally recovered: an example with a structure but no IC50 | 1 (Ex-19) |
| admitted structures in total | 26 |
| admitted and new to the master discovery dataset | **26** |
| admitted and carrying a measured TG2 IC50 | 25 |

The three that remain are not failures of recognition. Their drawings sit on patent pages that were
never fetched; the pages that were fetched cover Ex-2 to Ex-27 and no further. They keep their
measurements and stay unresolved records, exactly as before.

| label | reported [M+H]⁺ | computed [M+H]⁺ | formula | TG2 IC50 (nM) | admitted on |
|---|---|---|---|---|---|
| Ex-2 | 408.2 | 408.134 | C17H21N5O5S | 54 | drawing |
| Ex-3 | 422.2 | 422.149 | C18H23N5O5S | 139 | drawing |
| Ex-4 | 422.3 | 422.149 | C18H23N5O5S | **12** | drawing |
| Ex-5 | 426.2 | 426.124 | C17H20FN5O5S | 56 | drawing |
| Ex-6 | 458.2 | 458.130 | C18H21F2N5O5S | 26 | drawing |
| Ex-7 | 446.2 | 446.110 | C17H18F3N5O4S | 139 | drawing |
| Ex-8 | 427.2 | 427.119 | C16H19FN6O5S | 103 | drawing |
| Ex-9 | 423.2 | 423.145 | C17H22N6O5S | 379 | drawing |
| Ex-10 | 425.2 | 425.095 | C17H20N4O5S2 | 72 | drawing |
| Ex-11 | 391.2 | 391.144 | C18H22N4O4S | 571 | drawing |
| Ex-12 | — | 426.090 | C16H19N5O5S2 | 503 | **OPSIN InChIKey** |
| Ex-13 | 394.1 | 394.089 | C17H19N3O4S2 | 302 | drawing |
| Ex-14 | 424.2 | 424.100 | C18H21N3O5S2 | **18** | drawing |
| Ex-15 | 421.2 | 421.154 | C19H24N4O5S | 581 | drawing |
| Ex-16 | 406.3 | 406.154 | C18H23N5O4S | 340 | drawing |
| Ex-17 | — | 458.130 | C18H21F2N5O5S | **9** | **OPSIN InChIKey** |
| Ex-18 | 422.2 | 422.149 | C18H23N5O5S | **8** | drawing |
| Ex-19 | 422.2 | 422.149 | C18H23N5O5S | — | drawing |
| Ex-20 | 409.3 | 409.129 | C16H20N6O5S | 165 | drawing |
| Ex-21 | 423.2 | 423.145 | C17H22N6O5S | **24** | drawing |
| Ex-22 | 441.2 | 441.135 | C17H21FN6O5S | **24** | drawing |
| Ex-23 | 334.3 | 334.122 | C16H19N3O3S | 751 | drawing |
| Ex-24 | 407.2 | 407.138 | C18H22N4O5S | 55 | drawing |
| Ex-25 | 441.2 | 441.099 | C18H21ClN4O5S | 223 | drawing |
| Ex-26 | 351.0 | 351.083 | C16H18N2O3S2 | 186 | drawing |
| Ex-27 | 381.1 | 381.094 | C17H20N2O4S2 | 66 | drawing |

---

## 2. How a structure was admitted, and why mass was never enough

The brief was explicit that molecular mass agreement alone does not establish structural identity,
and this patent shows exactly why. **Ex-3 and Ex-4 are regioisomers** — the same methylated
azaindole with the methyl in different positions — sharing the formula C18H23N5O5S and reported at
422.2 and 422.3. **Ex-18 and Ex-19 likewise share C18H23N5O5S at 422.2**, differing only in whether
the extra methyl sits on the acrylamide nitrogen or as an alanine side chain. Four compounds, two
formulas, four different molecules and four different potencies (139, 12, 8 and none). A pipeline
that accepted on mass would have been free to swap any of them.

So every admitted structure had to pass **three** things:

1. **the series scaffold test** — an acrylamide warhead and a sulfonyl group, which every example
   in this patent carries. Several segments on these pages are genuinely starting materials: the
   free-piperazine intermediate C14 shares a page with Ex-12, and page `imgf000126_0001` is the
   generic Markush claim drawing, whose R-group placeholders do not parse as molecules at all.
   Both were refused by this test rather than by a human noticing.
2. **mass**, where the page prints one — necessary, never sufficient. It agreed for **24 of 24**.
3. **an identification independent of mass** — either an exact InChIKey match to a structure OPSIN
   derived from the patent's *own systematic name* for that compound, or a recorded human reading
   of the drawing itself.

`assess()` enforces the ordering, and `tests/test_patent_ocsr.py::test_mass_alone_does_not_admit`
pins it: a structure with a correct mass, a correct scaffold and nothing else is returned as
`needs_manual_review`, not as a result.

### 2.1 The positive control, which is what licenses the rest

Two compounds have **both** a drawing and a systematic name: Ex-12 and Ex-17. Their names were
resolved with OPSIN in Stage D2 and validated against the patent's own reported [M+H]⁺. Recognition
never saw those structures.

**Both were reproduced exactly — 2 of 2 exact InChIKey matches, including the full stereo layer.**

| compound | OPSIN InChIKey, from the patent's name | DECIMER InChIKey, from the drawing |
|---|---|---|
| Ex-12 | HWGZZSCPOCILAA-UHFFFAOYSA-N | HWGZZSCPOCILAA-UHFFFAOYSA-N |
| Ex-17 | DCXIDGWQYNCRSZ-UHFFFAOYSA-N | DCXIDGWQYNCRSZ-UHFFFAOYSA-N |

This is the measurement that makes the other 24 admissible: on this patent's own drawing style, in
the two cases where an independent reference exists, recognition was exactly right. It is two
cases, which is a small control — stated plainly rather than described as validation of the model
in general. `test_the_positive_controls_reproduced_their_reference` fails if a later run stops
reproducing them.

### 2.2 Stereochemistry: recorded, not invented

**25 of the 26 admitted structures are achiral and 1 is fully specified.** The one is Ex-19, whose
drawing carries a bold wedge on the alanine methyl; recognition reproduced it. No drawing in this
set depicts a configuration that was left unspecified, and nothing was promoted to a single
stereoisomer on the model's initiative. `test_no_stereochemistry_was_invented` fails if a later run
reports more stereocentres than the drawings carry.

### 2.3 The mapping from drawing to compound to measurement

A recovered structure is worthless unless it is attached to the right measurement, and the
segmenter returns anonymous image regions. The mapping is therefore transcribed by hand into
`data/discovery/raw/patents/WO2025008627A1_page_map.csv` — one row per drawing, giving its page,
its position on that page, its example label, its intermediate, its reported m/z and its
provenance.

The script **asserts the mapping still describes the image**: if a page's segment count stops
matching the number of mapped drawings, every compound on that page would shift by a row, so all of
its rows are flagged and none is admitted. On this run all 12 pages matched exactly — 3, 6, 2, 1,
1, 1, 1, 1, 2, 8, 1, 1.

---

## 3. The environment, kept separate

The pinned research venv has no `pip` and every published result depends on it, so nothing was
installed into it. The recovery runs under its own interpreter built with `uv`, outside the
repository.

Two things are worth recording for whoever runs this next.

**MolScribe cannot be installed on Python 3.11.** It pins `timm==0.4.12` and `torch>=1.11,<2.0`,
but that timm requires a torchvision that requires torch ≥ 2.0, so resolution is unsatisfiable. It
would need Python ≤ 3.9 and an old torch. DECIMER installs cleanly and also ships the segmentation
model, which is needed here because the drawings are embedded in table grids.

**`numpy<2` is required.** TensorFlow 2.14 fails to import against numpy 2.x with
`TypeError: Unable to convert function return value to a Python type` from the bfloat16 dtype
registration. Installing `pandas` afterwards silently pulls numpy 2 back in and re-breaks it, so
numpy must be pinned after every install.

**A bug in decimer-segmentation forced `expand=False`.** With `expand=True` the library raises
`TypeError: cannot unpack non-iterable numpy.int32 object` in `_detect_hough_lines`, which unpacks
`line[0]` as four values while this OpenCV returns `HoughLinesP` results shaped `(N, 4)`, making
`line[0]` a scalar. The expansion step exists to complete structures clipped by table borders, so
disabling it is a real limitation — but on these pages the drawings sit well inside their cells,
the segmenter returned exactly one region per table row on every page, and a clipped structure
would in any case fail the scaffold test. This is recorded as a limit, not as a non-issue.

Two scratch environments created while assessing feasibility were removed, and `git status` is
clean apart from the intended files.

---

## 4. What this changes

**The chemotype coverage.** All 26 structures are new constitutions to the master discovery
dataset. They are acrylamide warheads on sulfonylated azaindole, pyrrolopyrimidine, benzothiophene,
indole and indazole cores — and 25 of them carry a measured TG2 IC50 spanning **8 to 751 nM**. The
most potent are Ex-18 at 8 nM, Ex-17 at 9 nM and Ex-4 at 12 nM.

**What it does not change, and the caution from Stage D2 stands.** These IC50 values come from the
patent's biotin-cadaverine ELISA read over 90 minutes at pH 7.4. ZED1227's published 53 nM comes
from a dansylcadaverine transamidation assay at pH 8.0 read over 30 minutes. For an irreversible
inhibitor the apparent IC50 falls as the assay lengthens, so **these numbers are not comparable to
ZED1227's and must not be read as evidence of superior potency.** Under the Stage D3 assay-family
rule they are `biotin_cadaverine`, a different family from the `fluor_transamidation` majority of
the training set, and cross-family comparison is refused by construction.

They are therefore admitted to the dataset as what they are: 25 measured structures in a named
assay family, from a single publication, which is one more publication-held-out fold rather than 25
independent new facts.

**Why that one fold is nevertheless worth having.** Stage D3's blocker is not that the models cannot
discriminate — random forest on atom pairs reaches publication-held-out AUROC 0.709
[0.616, 0.812] — but that enrichment at the top of the list varies wildly by publication and we
cannot predict where it will hold. Per fold, with the same model:

| publication fold | n | class prior | mean atom-pair similarity to training | EF5 | AUROC |
|---|---|---|---|---|---|
| AID:242038 | 36 | 0.250 | 0.733 | **4.00** | 0.809 |
| AID:712442 | 83 | 0.410 | 0.577 | **2.44** | 0.952 |
| PMID:26456735 | 23 | 0.478 | 0.422 | 2.09 | 0.583 |
| AID:683883 | 115 | 0.557 | 0.460 | 1.44 | 0.702 |
| AID:594815 | 95 | 0.189 | 0.496 | **0.00** | 0.560 |
| CHEMBL3886499 | 40 | 0.550 | 0.355 | 0.91 | 0.496 |

Across the 9 folds where EF5 is defined, **Spearman(mean atom-pair similarity, EF5) = +0.667,
p = 0.050** — the publications the model enriches are the ones sitting closest to the training set
in atom-pair space, which is the same descriptor whose domain gate was the only one Stage D3 could
support. With nine folds this is suggestive and no more: p sits exactly at 0.05 and the AUROC and
lift correlations (+0.436 and +0.474) do not reach it. A new publication fold in a new chemotype is
exactly what would test it.

---

## 5. What is left

1. **Ex-28, Ex-29 and Ex-32** — three compounds whose drawings are on patent pages not fetched. The
   page images are identified by name in the patent HTML and could be retrieved in a few minutes;
   this was stopped at the agreed time budget rather than at a technical limit.
2. **`expand=True` is unusable** until the upstream Hough-line bug is fixed or patched locally.
3. **The control is two compounds.** It was exactly right on both, which is the best evidence
   available here, but it is not a general accuracy estimate for DECIMER on patent drawings.
