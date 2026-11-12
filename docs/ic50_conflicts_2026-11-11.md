# The conflicting IC50 measurements, as far as the records we hold go

**Date:** 2026-11-11
**Audit:** `scripts/audit_ic50_conflicts.py`
**Tables:** `results/ic50_conflicts.csv` (per molecule), `results/ic50_conflict_measurements.csv`
(per measurement, both sources)
**Policy change:** none. The median rule stands, for a better-evidenced reason than before.

`docs/label_policy_fix_2026-11-11.md` left this open: 15 molecules have usable IC50 values spanning
≥ 1.5 log, the widest 4.25, and taking a median across them "treats them as replicates of one
quantity when they are often different assays". This is the attempt to find out which, and to say
plainly where the records stop.

## 1. What can be traced, and what cannot

The two sources are not equally traceable, and the asymmetry decides what this audit could do.

| | provenance it carries |
|---|---|
| `data/raw/tg2/TG2_compound_smiles.csv` (PubChem) | CID, Compound_Name, Type, Value, Activity, Acqual, Smiles — **no assay id, no units column, no reference** |
| `data/raw/chembl/tg2_activities.csv` | `assay_chembl_id`, `assay_description`, `document_chembl_id` per measurement |

So a conflicting PubChem value **cannot be traced to a publication from the data we hold**, by any
script. That is a property of the export, not a gap in effort. Resolving the PubChem-only cases
needs a CID-by-CID lookup against PubChem's own bioassay records, which is a network task and was
not done here.

**5 of the 15 molecules are also in ChEMBL, and for those the answer is complete.**

## 2. The five traceable molecules all have the same cause, and it is not error

For all 5, ChEMBL reproduces the PubChem spread to within 0.01 log — the same two measurements —
and names what they are:

| molecule (abbreviated) | spread | the two values | the two assays |
|---|---|---|---|
| 4-(adamantane-1-carbonyl)piperazinyl-sulfonylphenyl acrylamide | 1.89 log | 0.01 / 0.77 µM | recombinant / **HEK cells** |
| (3,5-difluorophenyl)methyl piperazine-carboxylate | 1.63 log | 0.07 / 3.0 µM | recombinant / **HEK cells** |
| 4-(3-methylpyridin-2-yl)piperazinyl acrylamide | 1.60 log | 0.025 / 0.99 µM | recombinant / **HEK cells** |
| 4-(cyclopentanecarbonyl)piperazinyl acrylamide | 1.57 log | 0.032 / 1.2 µM | recombinant / **HEK cells** |
| (2,3-difluorophenyl)methyl piperazine-carboxylate | 1.54 log | 0.046 / 1.6 µM | recombinant / **HEK cells** |

Every one is *"Inhibition of human recombinant TG2 by fluorescent transamidation assay"* against
*"Inhibition of human TG2 in HEK cells by fluorescent transamidation assay"*, and in four of the
five both come from the same document, `CHEMBL2086255`. Same laboratory, same chemistry, same
readout — two different systems.

**These are different quantities, not disagreeing estimates of one.** The cell number carries
membrane permeability, intracellular calcium and competing intracellular substrate with it; the
recombinant number does not. The 30–100× gap is in the expected direction and of the expected size.
Nothing here is a data-quality defect, and no choice between the two values is available: both are
correct measurements of different things.

This matters beyond these five, because the same pooling is happening quietly in the loader. Across
all 511 usable ChEMBL TG2 IC50 rows, 22 (4.3%) describe a cellular system, and **all 22 molecules
also carry a non-cellular measurement**, so their median pools the two. `chembl._usable` filters
`assay_type == "B"`, which separates binding from functional and ADMET assays but does **not**
separate recombinant enzyme from intracellular enzyme — both are B. The filter is doing its
documented job; its job simply does not cover this.

## 3. What the other ten are, by the only tests available without the literature

| test | result |
|---|---|
| nM/µM unit-confusion signature (a pair within 5% of 1000×) | **1 of 15** |
| more than one measurement `Type` in the record | **1 of 15** (`tg2.regression` filters to IC50, so it does not reach the median) |
| traceable to a publication | 5 of 15, all resolved above |

So one molecule carries the signature of a unit error and the rest are simply unexplained. The four
widest are the unexplained ones, and they are the ones that would most repay a literature check:

| molecule | n | spread | values |
|---|---|---|---|
| bromoacetamide **6e** (adamantane-piperazine) | 3 | **4.25 log** | 0.0039, 1.0, 70 µM |
| a ZED1227-like peptidomimetic | 24 | **4.22 log** | 0.004 … 66.5 µM, and the unit signature |
| naphthylmethyl bromoacetamide **6d** | 3 | 3.64 log | 0.015, 5.0, 65 µM |
| acrylamide **3e** (adamantane-piperazine) | 5 | 2.47 log | 0.125, 2.2, 37 µM |

A 4-log spread over 3 measurements of one covalent inhibitor is not an assay-conditions story of the
kind §2 tells; it is more consistent with a transcription or unit error, or with values from assays
that differ in pre-incubation time — which, for an irreversible inhibitor, changes the apparent IC50
by construction. **We cannot tell which, and this document does not pretend to.**

## 4. The consequence we did not expect: the rule decides 12 of the 15 labels

The number that matters for the modelling is not the spread, it is whether the aggregation rule
changes the class. Taking min, median and max in turn and asking which side of the 1 µM cut each
falls on:

**The label depends on the aggregation rule for 12 of the 15 molecules.**

That is worse than the previous note implied. For 12 molecules, "median" is not a neutral summary
of agreeing replicates — it is a choice that assigns the class, and a different defensible rule
(most-potent, as Wichka & Lai use; or recombinant-only) would assign the other one. Three of the
nine label disagreements with their published policy come from exactly here, which is now explained
rather than merely noted.

## 5. Why the median rule still stands, and what would change it

**It stands.** Not because it is right, but because every alternative is also a choice and none of
them is better evidenced for the ten molecules we cannot trace. Switching to most-potent would make
the 5 traceable molecules report recombinant potency, which is arguably the quantity a TG2
inhibition model should predict — but it would also take the most potent of three values for
compound 6e, where one of those values is probably wrong, and it would silently relabel 12
molecules on no evidence at all.

Two changes *would* be evidence-driven, and both are deferred:

1. **Separate the cellular arm in the ChEMBL loader.** `assay_description` already distinguishes
   it. This is a 22-molecule change to a 720-molecule set, it is defensible on the records alone,
   and it is the only one of the two that needs no new data. It is not done here because it changes
   the dataset again, and §6 of `docs/tg2v2_sweep_2026-11-11.md` is the standing argument for not
   doing that casually: it would make a TG2v3.
2. **A CID-level PubChem lookup for the ten untraceable molecules.** Needs network access and is
   the only route to the four widest spreads.

## 6. Unresolved, and carried into the limitations

- **Ten of the fifteen conflicts have no attributable cause.** Not "assay conditions" — unknown.
- **The four widest spreads (2.5–4.25 log) are among them**, and at least one looks like an error
  rather than a condition difference.
- **12 of 15 labels are decided by the aggregation rule**, so these molecules are label noise of a
  kind that no model can be scored against fairly. They are 2.1% of the 720.
- **The loader pools recombinant and intracellular TG2 inhibition** for 22 molecules.
- **13.3% of the usable ChEMBL TG2 rows (68 of 511) come from a single assay,
  `CHEMBL5738621` / document `CHEMBL5729393`, that ChEMBL annotates to human TG2 while its
  description is an FXIIIa isopeptidase protocol.** Either the target assignment or the description
  is wrong, or it is one document's shared methods text covering both enzymes. Found while
  answering the question above, unresolved without the primary document, and it deserves attention
  out of proportion to the 15 molecules: it is a seventh of the ChEMBL half of the dataset, and
  `docs/selectivity.md` is specifically a TG2-versus-FXIII-A analysis.
