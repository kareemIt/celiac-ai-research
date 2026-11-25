# Stage D2, in progress: data collected, identity resolved, report not written

Date: 2026-11-25. Status: **partial. The collection and analysis below are complete and committed;
the Stage D2 report, the literature extraction and the benchmark construction are not.** This file
is the handover, written because the session ended mid-stage. Nothing was trained, nothing was
screened, no GPU time was spent, and nothing was pushed.

## What is finished

### 1. PubChem extraction rebuilt on each assay's own documentation (`scripts/extract_pubchem_potency.py`)

The first-numeric-column heuristic is gone. Each assay's description endpoint supplies its declared
result columns, units and target accessions; measurements are then read from the assay's own
`Standard Type` / `Standard Relation` / `Standard Value` / `Standard Units` columns, which are
typed per row. Result: **2,481 typed measurements across five genes** where the heuristic had found
19 numeric potencies for TG2 — IC50 1,605 rows over 528 CIDs, Ki 246, Kinact 138, Ratio 386, with
units as documented. 849 rows belong to assays that do not declare the gene's accession; they are
flagged and excluded downstream rather than silently labelled.

### 2. Hierarchical molecular identity (`src/data/identity.py`, `scripts/build_discovery_v2.py`)

Three levels, nothing merged between them: **constitution** (InChIKey connectivity block),
**structure** (full InChIKey), and a **specification tier** — `achiral`, `fully_specified`,
`partially_specified`, `unspecified`. An unspecified record is never treated as a particular
stereoisomer, and two specified stereoisomers are never pooled; the relationship inside a
constitution group is labelled instead (`identical`, `stereo_refinement`,
`genuine_stereoisomers`, `mixed`).

Human TG2, version 2 of the curated dataset: **3,556 measurements, 843 structures, 803
constitutions, 319 of them outside the committed 720.** Tiers: 430 fully specified, 283 achiral, 72
unspecified, 58 partially specified. 33 constitution groups hold genuinely distinct stereoisomers
and 5 are stereo refinements of an unspecified parent. **743 structures appear in more than one
source** and **33 carry measurements that conflict** — more than a log of spread, or straddling the
1 µM cut, so the same structure would be labelled both potent and not.

### 3. Endpoints kept apart (`results/discovery_endpoints.csv`)

Human TG2, structures per endpoint, exact against censored, with the count that is new:

| endpoint | structures | exact | censored | scaffolds | new vs the 720 | references | units |
|---|---|---|---|---|---|---|---|
| IC50 | 553 | 522 | 57 | 246 | 30 | 59 | nM |
| Ki | 248 | 233 | 0 | 111 | **203** | 47 | nM |
| Ratio | 288 | 238 | 1 | 117 | 215 | 24 | /M/s, 10³/M/min |
| Kinact | 148 | 134 | 0 | 61 | **142** | 15 | /min |
| Kd | 3 | 3 | 1 | 3 | 3 | 3 | nM |

The committed set is IC50-only, which is why IC50 adds just 30 molecules while Ki adds 203 and
Kinact 142. No endpoint was converted into another; the only normalisation is µM → nM **within**
one endpoint. Per-endpoint modelling tables are in `data/discovery/processed/endpoints/`.

### 4. The applicability domain is a property of the descriptor (`scripts/analyse_discovery_domain.py`)

Nearest-neighbour Tanimoto of the 319 new structures against the committed set, under four
descriptors, with the project's own 0.4 gate:

| descriptor | median NN | at or above 0.4 | disagrees with Morgan r2 |
|---|---|---|---|
| Morgan r2, 2048 (the project's gate) | 0.570 | 227 of 319 | — |
| Morgan r3, 2048 | 0.471 | 208 | 19 |
| atom pair, 2048 | 0.641 | **312** | **87** |
| MACCS 166 | 0.836 | **318** | **91** |

**The same molecules are 92 "outside the domain" under Morgan r2 and 7 under atom pair.** A
similarity threshold is therefore not a guarantee of prediction reliability; it is a statement
about one fingerprint. Any screening gate has to be stated as descriptor-plus-threshold, and
should be backed by a measured error rate rather than by the threshold alone.

The 92 Morgan-r2-outside structures are nonetheless **usable**: 83 carry at least one exact
measurement, 78 are backed by two or more references, 0 have an internal conflict, they span 52
Murcko scaffolds of which **51 are absent from the committed set**, and **73 of them carry a
dihydroisoxazole warhead** — the ERW1041E/Klöck chemotype that `docs/screening_prep.md` identified
as the one class this project holds almost nothing of. They are mostly Ratio (47) and Ki (26)
measurements, which is why the IC50-only loader never saw them.

### 5. Patents (`scripts/fetch_patents_tg2.py`, `scripts/extract_patent_compounds.py`)

Access, tested: **Google Patents works** (search JSON plus full documents); **Espacenet returns
HTTP 403** to this client and the EPO OPS API needs an OAuth key; **WIPO PATENTSCOPE** was not
reachable without a session; the **PatentsView API did not answer**. WO publications were therefore
reached through Google Patents, which indexes them.

863 distinct publications across five queries, 43 documents read, **29 of them mention TG2 and
contain at least one potency value with a unit**.

**WO 2025/008627 A1 verified and transcribed.** Its potency tables are page images, so they were
read and transcribed into `data/discovery/raw/patents/WO2025008627A1_tables.csv` with the source
image named in every row: **Table 23, 30 TG2 IC50 values spanning 8–751 nM**, and **Table 28, a
four-enzyme panel (TG2, FXIIIa, TG1, TG3) for 7 compounds**. Ex-18 at 8 nM, Ex-17 at 9 nM and Ex-4
at 12 nM are more potent than ZED1227's 53 nM, and Ex-4 is ~4,000× selective over FXIIIa and TG1.
Structures: PubChem deposits only 4 compounds of the example chemotype for this patent, and
**2 resolve uniquely** (Ex-1, Ex-31) under the rule used — a chemotype-filtered, unique match within
0.15 Da of the patent's own reported [M+H]⁺, with any CID claimed by two labels withdrawn. A looser
rule produced two demonstrably wrong assignments (one matched a Buchwald phosphine ligand) and was
tightened. **28 compounds therefore have a measured IC50 and no machine-readable structure.**

### 6. Literature harvest (`scripts/fetch_literature_tg2.py`, `scripts/extract_literature_potency.py`)

Six Europe PMC queries over the TG2 inhibitor literature; the harvest was **still running when the
session ended**, so `data/discovery/raw/literature/` holds the search results but not yet the
full-text XML. The extractor is written and untested: it reads JATS tables, classifies header
columns into endpoints with their declared units, and emits one row per (compound label, endpoint)
cell. It deliberately does not resolve structures — see the gap below.

**The structure-resolution gap, measured.** Neither route works on this machine: OPSIN needs Java,
which is not installed, and PubChem's name lookup does not know unpublished compounds (the WO
patent's own Ex-1 name returns no CID). So literature and patent compounds can contribute
**values attached to labels**, not structures, until OPSIN is installed or the structures are drawn
by hand. Nothing was guessed.

Confirmed uncurated and worth hand-extraction: Mader, Maunick, Borean & Keillor, *RSC Med Chem*
2025;16(12):6228–6261, doi 10.1039/d5md00777a — the keto-alkyne warhead series, kinact/K_I from
about 3 to 805 ×10³ M⁻¹ min⁻¹. A ChEMBL DOI lookup returns **0 documents** for it. The ChEMBL TG2
set spans 33 documents, 2005–2025, with one 2024 document and one 2025, so curation is current to
about early 2025 and anything later is uncurated.

## What is left

1. **Finish the literature harvest and run the extractor** (`scripts/extract_literature_potency.py`),
   then count what it recovers and how much of it is uncurated.
2. **Run `scripts/design_discovery_benchmark.py`** — written, not yet run. It fetches a year per
   reference and reports what each evaluation axis could support (publication-held-out,
   temporal, unseen-scaffold, early enrichment, potency ranking, selectivity, uncertainty) and
   writes the reserved prospective set: the 319 structures no model here has ever seen, which are
   the one honest prospective test and must be kept out of training and model selection.
3. **Write the Stage D2 report** with the counts above plus the literature numbers, and a
   recommendation on whether there is enough data to begin training.
4. **Add tests** for `src/data/identity.py` and the v2 builder, and a report guard in the style of
   `scripts/check_discovery_report.py`.

## Standing constraints, unchanged

No GPU training, no large-scale screening, nothing pushed. The evaluation phase's data, results,
checkpoints and manuscript are untouched; all new data is under `data/discovery/`, versioned
separately, and `data/raw/` was not written to.
