# Is an eighth of our ChEMBL TG2 data actually Factor XIII-A data?

**Answer: no. The `assay_description` is wrong; the target assignment and the values are TG2.**
Nothing was deleted and no label was changed. The residual uncertainty is bounded at 11 labels.

Reproduce: `python scripts/audit_fxiiia_annotation.py` → `results/fxiiia_annotation_evidence.csv`.
Pinned by `tests/test_fxiiia_annotation.py` (9 cases).

## 1. The finding that prompted this

[`ic50_conflicts_2026-11-11.md`](ic50_conflicts_2026-11-11.md) §6 recorded, as an unresolved
limitation, that **68 of the 511 exact usable ChEMBL TG2 rows (13.3%) come from a single assay,
`CHEMBL5738621`, which ChEMBL annotates to human TG2 (`CHEMBL2730`) while its own
`assay_description` is an FXIIIa isopeptidase protocol** — recombinant cFXIII-A2, Zedira substrate
A101, thrombin activation, the lot. Three readings were open and they are not equivalent:

| reading | consequence if true |
| --- | --- |
| the target assignment is wrong | a seventh of the ChEMBL half of the dataset measures the wrong protein |
| the description is wrong | a metadata defect; the data stand |
| shared methods text covering both enzymes | a metadata defect; the data stand, but which value came from which plate is unknown |

It deserved attention out of proportion to its size because
[`selectivity.md`](selectivity.md) is specifically a TG2-versus-FXIII-A analysis, and because
`CHEMBL5729393` — the document the assay belongs to — is also **leave-one-publication-out fold 9**,
66 test molecules at 86.4% potent, the second largest of the eleven folds.

## 2. What the records say

Document `CHEMBL5729393` holds **four** assays, and the two method texts appear under **both**
targets:

| assay | target | description | molecules |
| --- | --- | --- | --- |
| `CHEMBL5738621` | TG2 (`CHEMBL2730`) | FXIIIa isopeptidase | 67 |
| `CHEMBL5738617` | TG2 (`CHEMBL2730`) | TG2 transamidation | 1 |
| `CHEMBL5738601` | FXIII-A (`CHEMBL4530`) | FXIIIa isopeptidase | 67 |
| `CHEMBL5738609` | FXIII-A (`CHEMBL4530`) | TG2 transamidation | 1 |

This mirrored arrangement is the signature of **document-wide methods text applied to every assay
record**, not of a swapped target: a swap would move one description, not produce both texts under
both targets.

## 3. The three pieces of evidence

**(a) The two isopeptidase-described assays are not the same measurements.** They cover the same
compound set, and on the 57 molecules with an exact IC50 in both they agree on **none**:
Spearman 0.489, median log₁₀ ratio **+0.36**, medians 218 nM (TG2-annotated) against 70 nM
(FXIII-A-annotated). A duplicated series would have agreed exactly. So the document reports two
distinct measurement series over one compound set, which is what a selectivity paper does.

**(b) The potency direction fits.** The compounds are more potent against FXIII-A than against TG2,
which is what an FXIIIa programme reporting TG2 as its off-target looks like. Under the swap
hypothesis the same compounds would be TG2-selective, and the document's own transamidation assay —
the one explicitly described as a TG2 selectivity measurement — would be redundant.

**(c) The discriminating test, and the thinnest part of the argument.** Exactly one molecule of the
block has a TG2 IC50 from an **unrelated document**:

| | value |
| --- | --- |
| `CHEMBL4081588`, independent TG2 assay `CHEMBL4024878` (document `CHEMBL4024703`) | = 45 nM |
| the same molecule in the suspect assay `CHEMBL5738621` | **= 45 nM** |
| the same molecule in the FXIII-A series `CHEMBL5738601` | > 10 nM (censored) |

The suspect assay reports the independently published **TG2** value exactly, while this compound's
FXIII-A record is censored. If the block held FXIIIa measurements, that agreement is a coincidence.

**Caveat, stated plainly:** this is one molecule, and an exact match across two documents could in
principle be ChEMBL propagating one underlying measurement rather than two independent
determinations. There is no second route to a cross-check — **zero** of the block's 67 molecules
appear in the PubChem (Wichka) export.

## 4. What depends on the answer

| | tg2 (`"drop"`, 631) | tg2v2 (`"exact"`, 720) |
| --- | --- | --- |
| molecules known **only** from this assay | 65 | 65 |
| their potent rate | 86.2% | 86.2% |
| share of all positives they carry | **18.5%** (56 of 302) | **15.1%** (56 of 372) |
| label flips among molecules that survive its removal | **0** | **0** |

Two things follow. First, deleting the rows was never a neutral act: it would remove a sixth of the
positive class and the second-largest publication fold. Second, because no surviving molecule's
label is decided by *pooling* this assay with another, excluding it removes molecules rather than
relabelling them — which makes a leave-it-out sensitivity arm clean to interpret.

## 5. Sensitivity: the hypothesis we reject is not free

If the two series were swapped after all, the labels would move on **11 of the 63** molecules both
series label (potent rate 87.3% → 76.2%). So the cost of being wrong here is 11 labels in 720, not
67 molecules of wrong-protein data.

## 6. Verdict and what stays open

**The data stand.** No row is deleted, no label is changed, and the ChEMBL loader is not touched.
The defect is in `assay_description`, which the loader reads only to separate binding from
functional assays — a filter this block passes correctly (`assay_type == "B"`).

What remains unresolved, and is now stated as such rather than as a possible contamination:

- **Which of the 67 molecules' values came from which enzyme's plate** is not recoverable from the
  metadata, only from the primary document (`CHEMBL5729393`). The sensitivity arm bounds the
  exposure at 11 labels.
- **The evidence is one molecule wide.** A second independent TG2 measurement on any molecule of
  this block would settle it; none exists in either source we hold.
- **A defensible sensitivity arm is available and cheap**: re-score the reported protocols on the
  655/566-molecule set that excludes the assay. It costs minutes of CPU (see
  [`row_order_and_ranking_stability_2026-11-12.md`](row_order_and_ranking_stability_2026-11-12.md)
  §4) and it is the honest way to report a 13% block whose provenance rests on one cross-check. It
  is **not** run here, because it is a dataset variant and §6 of
  [`tg2v2_sweep_2026-11-11.md`](tg2v2_sweep_2026-11-11.md) is the standing argument against
  creating one casually.

## 7. Related, still deferred

[`ic50_conflicts_2026-11-11.md`](ic50_conflicts_2026-11-11.md) §5 lists a second evidence-driven
change this audit does not touch: **separating the cellular (HEK) arm in the ChEMBL loader**, a
22-molecule change that `assay_description` already supports. Both are candidates for one
deliberate TG2v3, not for two separate ones.

**Manuscript status:** `docs/paper.md` never carried this limitation, so nothing in it is wrong
today. The resolved finding belongs in its limitations section as part of the Priority 5 pass,
together with the row-order fix. `docs/professor_summary.md` §6 carried it as unresolved and has
been corrected.
