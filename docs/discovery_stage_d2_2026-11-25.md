# Stage D2: the TG2 experimental dataset, audited, curated and counted

Date: 2026-11-25. Status: **complete for the data that is reachable from this machine; two sources
are recorded as inaccessible rather than worked around.** Nothing was trained, nothing was
screened, no GPU time was spent, and nothing was pushed.

This supersedes `discovery_stage_d2_progress_2026-11-25.md`, which was the mid-stage handover, and
extends `discovery_feasibility_2026-11-25.md`, whose counts it restates under a single identity
definition.

Reproduce:

```bash
python scripts/extract_pubchem_potency.py --gene all      # typed, per-assay PubChem extraction
python scripts/build_discovery_v2.py                      # identity-resolved curated dataset
python scripts/reconcile_discovery_counts.py              # every count, one definition
python scripts/analyse_discovery_domain.py                # descriptor-dependent domain
python scripts/analyse_domain_vs_error.py                 # domain against measured error
python scripts/build_discovery_splits.py                  # leakage-checked evaluation protocols
python scripts/design_discovery_benchmark.py              # what each axis could support
python scripts/fetch_patents_tg2.py                       # patent search and documents
python scripts/extract_patent_compounds.py                # patent example compounds
python scripts/resolve_names_opsin.py                     # names to structures, validated
python scripts/analyse_patent_candidates.py               # novelty and assay comparability
python scripts/fetch_literature_tg2.py --fulltext-only    # Europe PMC full text
python scripts/extract_literature_potency.py              # potency tables from JATS
pytest tests/test_identity.py tests/test_discovery_v2.py tests/test_discovery_dataset.py
```

---

## 1. Verified counts

### 1.1 Molecules, under one identity definition

Everything is counted with `src/data/identity.py`: a **structure** is a full InChIKey, a
**constitution** is its connectivity block, and a **flat SMILES** is the stereo-free canonical
SMILES of the largest fragment. The three rules give three totals for the same molecules, which is
why the earlier documents disagreed; `scripts/reconcile_discovery_counts.py` prints all of them.

| quantity | count |
|---|---|
| committed `tg2v2` rows | 720 |
| committed structures (full InChIKey) | 720 |
| committed constitutions | **510** |
| committed flat SMILES | 512 |
| discovery structures, human TG2 | **843** |
| discovery constitutions, human TG2 | 803 |
| shared with the committed set, by structure | 506 |
| **new structures** | **337** |
| new under the flat-SMILES rule (the version-1 number) | 298 |
| committed structures the three databases do not return | **214** |
| union of both, any human TG2 measurement | **1,057 structures** |
| discovery measurements, human TG2 | 3,556 |

Two of these need stating plainly. **214 committed structures are not re-found** by ChEMBL,
BindingDB or PubChem: they are mostly the PubChem-export half of the committed set, which came from
the Wichka & Lai repository rather than from PubChem's own TG2 assays, so they cannot be
re-derived from the live databases. And the difference between **337** new structures and **298**
new flat SMILES is 39 stereo-resolved copies of molecules we already hold — new structures, not new
chemistry, and the report keeps them apart.

### 1.2 Stereochemistry, resolved rather than assumed

Human TG2 structures by what each record actually states:

| tier | structures |
|---|---|
| fully specified | 430 |
| achiral | 283 |
| unspecified | 72 |
| partially specified | 58 |

Within a constitution, the relationship is **labelled, never collapsed**: 33 constitution groups
hold two or more genuinely distinct stereoisomers, and 5 hold an unspecified record beside a
specified one (`stereo_refinement`). No unspecified record is treated as any particular
stereoisomer anywhere in the pipeline, and `tests/test_identity.py` asserts it.

### 1.3 Duplicates and contradictions

**743 of the 843 structures appear in more than one source**, which is why de-duplication by
InChIKey rather than by SMILES string matters. **33 structures carry measurements that contradict
each other** — more than a log of spread within one endpoint, or values straddling the 1 µM
potency cut, so the same structure would be labelled both potent and not. They are flagged, not
dropped.

### 1.4 Endpoints, kept apart

Human TG2, one row per (endpoint, structure). No endpoint is converted into another; the only
normalisation is µM → nM **within** an endpoint.

| endpoint | structures | exact | censored | scaffolds | new vs the 720 | references | units |
|---|---|---|---|---|---|---|---|
| IC50 | 553 | 522 | 57 | 246 | 30 | 59 | nM |
| Ratio (kinact/KI and similar) | 288 | 238 | 1 | 117 | 215 | 24 | /M/s, 10³/M/min |
| Ki | 248 | 233 | 0 | 111 | **203** | 47 | nM |
| Kinact | 148 | 134 | 0 | 61 | **142** | 15 | /min |
| Inhibition (%) | 25 | 6 | 2 | 16 | 15 | 11 | % |
| K (unspecified) | 20 | 20 | 0 | 11 | 18 | 3 | /min, 10³/M/min |
| Activity | 16 | 1 | 0 | 12 | 9 | 12 | % |
| Kd | 3 | 3 | 1 | 3 | 3 | 3 | nM |

**This is the single most important table in the stage.** The committed set is IC50-only, so IC50
gains 30 molecules while Ki gains 203, Kinact 142 and Ratio 215. The new data is overwhelmingly
*covalent-kinetics* data on chemistry the IC50-only loader never admitted.

### 1.5 Family targets and selectivity

| target | structures | new vs the 720 | paired with a TG2 measurement | paired on the **same** endpoint |
|---|---|---|---|---|
| FXIII-A | 268 | 56 | 242 | 212 (IC50), 11 (Ratio) |
| TGM1 | 182 | 62 | 181 | 117 (IC50), 51 (Ratio) |
| TGM3 | 112 | 18 | 120 | 91 (IC50), 11 (Ratio) |
| TGM6 | 23 | 8 | 45 | 12 (IC50), 3 (Ratio) |
| FXIII-B, bovine FXIII-A, mouse/guinea-pig TG2 | 169 | 161 | — | — |

The right-hand column is the one a selectivity model can use: **212 molecules with an IC50 against
both TG2 and FXIII-A**, 117 against TGM1, 91 against TGM3. Pairs measured on *different* endpoints
are not selectivity data and are not counted as such.

### 1.6 Covalent against non-covalent coverage

Of the 319 structures the discovery pull adds (under the version-2 flag), **73 carry a
dihydroisoxazole warhead** and 2 a vinyl sulfone; the patent series adds acrylamides and the 2025
literature adds keto-alkynes. The committed set is 169 acrylamides, 45 dihydroisoxazoles, 2
chloroacetamides and 3 other (`docs/screening_prep.md`), so the discovery data roughly doubles the
dihydroisoxazole coverage — the class the evaluation phase identified as the one we were thinnest
on — while the keto-alkyne and sulfonamide classes remain almost empty.

---

## 2. Sources: what each one gave, and what refused

| source | reachable | what it added |
|---|---|---|
| ChEMBL 37 | yes | **no new human TG2 records** — 1,587 activities, identical to the 2026-10-27 pull. What it adds is measurement types our loader excluded: 171 molecules with a Ki, 130 with a Kinact |
| BindingDB | yes | 187 new structures, 829 TG2 measurements, 31 PMIDs, and stereochemistry on 369 SMILES |
| PubChem BioAssay | yes | typed extraction now yields **2,481 measurements across five genes** (IC50 1,605 rows / 528 CIDs) against 19 numeric potencies under the old heuristic |
| Google Patents | yes | 863 publications found, 43 read, **29 mention TG2 and carry a potency value with a unit** |
| Europe PMC | partly | 1,757 articles indexed, 24 with a ChEMBL document. Full text is served but **throttled to ~26 s per document after roughly 500 retrievals**, so the bulk harvest was stopped at 520 documents and a targeted shortlist fetched instead |
| WIPO PATENTSCOPE | **no** | no session-free search endpoint reachable from here |
| Espacenet / EPO OPS | **no** | search returns HTTP 403; the OPS API needs an OAuth key |
| USPTO PatentsView | **no** | the API did not answer |

US and EP documents were still reached **by number** through Google Patents, so the inaccessible
registries cost search coverage rather than document access.

---

## 3. WO 2025/008627 A1, verified in full

The patent named for verification is real, is about TG2, and contains experimentally tested
compounds. Its potency tables are **page images**, so they were transcribed with the source image
recorded in every row (`data/discovery/raw/patents/WO2025008627A1_tables.csv`).

- **Table 23**: 30 compounds, TG2 IC50 **8–751 nM**.
- **Table 28**: 7 compounds against TG2, FXIIIa, TG1 and TG3.
- **51 transcribed measurements** in total.

**Assay conditions, and why the comparison to ZED1227 is not like-for-like.** The patent measures
TG2 by biotin-cadaverine incorporation into plate-bound N,N′-dimethylcasein (400 ng/mL rhTG2,
0.1 mM BTC, 1 mM DTT, 10 mM CaCl₂, 50 mM Tris pH 7.4, **90 min at 37 °C**, ELISA/ABTS readout).
ZED1227's published 53 nM comes from a fluorescent dansylcadaverine transamidation assay at
**pH 8.0 read over 30 min** (`docs/zed1227_analysis.md`). Every compound in the patent carries an
acrylamide warhead and is therefore irreversible, and for an irreversible inhibitor the apparent
IC50 falls as the assay lengthens — it is not a constant of the compound. A three-fold longer
assay can account for much of a three- to six-fold difference in reported IC50 with no difference
in the chemistry. **Ex-18 at 8 nM, Ex-17 at 9 nM and Ex-4 at 12 nM are potent in the assay the
patent used. That is not evidence of superior therapeutic effectiveness**, which turns on
gut-restricted exposure, cellular selectivity and safety — the axis `docs/adme_analysis.md`
identified as the one that actually distinguishes ZED1227. The Table 28 panel is itself
multi-assay: FXIIIa and TG1 were run on a commercial Covalab microassay and TG3 on a fluorescent
assay, so the selectivity ratios mix readouts.

**Structures.** Four example compounds are named in the patent's own synthesis text. All four were
resolved with OPSIN (via EBI's web service, since no Java runtime is installed here) and **all four
passed validation against the patent's own reported [M+H]⁺** — Ex-1, Ex-12, Ex-17 and Ex-31. Two of
them are independently corroborated by PubChem's patent deposit for the same publication. The
remaining **26 compounds have a measured IC50 and no machine-readable structure**: their identity
appears only as a drawing inside a table image. They are preserved as unresolved records with their
measurements intact.

**Are they new?** All four resolved structures are absent from the committed 720, absent from the
discovery dataset, and **absent from ChEMBL**; PubChem holds them only as deposits from this patent.
They are new disclosures, not re-publications of known chemistry.

**The structure-recognition options, evaluated.** Resolving the 26 drawings needs optical chemical
structure recognition. MolScribe and DECIMER are the candidates, and neither can be installed here
without disturbing the environment every published result depends on: the project venv has **no
`pip` module at all**, `timm`, `opencv` and `tensorflow` are absent, and bootstrapping pip into a
pinned 6.5 GB environment to add a torch-based model is not a change to make silently. Disk is not
the constraint (911 GB free). The honest options are a separate environment for OCSR, or drawing the
26 structures by hand; either way every recovered structure should be validated against the
transcribed m/z exactly as the OPSIN ones were. **No structure was guessed.**

---

## 4. The applicability domain: real at the ranking level, not at the threshold

Stage D2 first found that "inside the domain" depends on the descriptor. Of the 319 new structures,
**92 are outside a 0.4 nearest-neighbour Tanimoto cut under Morgan r2** — the project's own gate,
which places 227 inside — but only **7 under atom pair** and **1 under MACCS**, which place **312**
and **318** inside respectively; 87 molecules change side between Morgan r2 and atom pair and 91
between Morgan r2 and MACCS. That is a fact about fingerprints.

It does **not** make applicability domains meaningless, and `scripts/analyse_domain_vs_error.py`
measures what they are worth. Twenty scaffold splits of the committed 720, the project's own
500-tree random forest, each held-out molecule's nearest-neighbour similarity to its own training
fold, against the error actually made:

| descriptor | Spearman (similarity vs abs. error) | AUROC inside 0.4 | AUROC outside 0.4 | error rate inside | error rate outside |
|---|---|---|---|---|---|
| atom pair 2048 | −0.232 | 0.847 | **0.213** | 0.215 | 0.222 |
| Morgan r2 2048 | −0.205 | 0.843 | **0.290** | 0.222 | 0.087 |
| Morgan r3 2048 | −0.203 | 0.845 | 0.560 | 0.222 | 0.159 |
| MACCS 166 | −0.081 | 0.846 | — (nothing outside) | 0.215 | — |

Three conclusions, and they are not the obvious ones.

1. **Similarity does track error**, consistently and in the right direction, for every descriptor
   except MACCS, which is too permissive to separate anything. The domain is a real phenomenon.
2. **The effect is on ranking, not on accuracy.** Outside the gate, AUROC collapses from ~0.84 to
   0.21–0.56 — at or below chance — while the *error rate* barely moves and under Morgan r2 is
   actually **lower** outside (0.087 against 0.222). That is the behaviour paper section 5.20
   predicts: outside the domain the model stops discriminating and falls back on the local class
   prior, which happens to be right when the stratum is mostly inactive. A screening gate that
   measures accuracy will therefore pass molecules the model cannot rank at all.
3. **0.4 is a Morgan number, not a chemical constant.** It is meaningless on MACCS, where the
   median neighbour sits at 0.917. Any gate must be stated as descriptor-plus-threshold, and
   justified by a measured error or AUROC curve, not by the threshold alone.

---

## 5. Evaluation protocols, built leakage-safe

`scripts/build_discovery_splits.py` constructs three protocols per endpoint and **asserts** that no
constitution crosses a fold boundary — so stereoisomers and duplicate records of one compound can
never be split across training and test, which is the defect found in the committed 720 (paper
§3.4).

| protocol | IC50: usable / folds / smallest | Ki: usable / folds / smallest | constitutions crossing a boundary |
|---|---|---|---|
| publication-held-out | 456 / 18 / 6 | 214 / 12 / 5 | **0** |
| temporal (cut 2018) | 205 / 2 / 84 | 21 / 2 / 5 | **0** |
| scaffold-held-out | 478 / 5 / 95 | 233 / 5 / 46 | **0** |

Publication-held-out does **not** have both classes in every fold, which is not a defect of the
split: it is the class-prior-per-publication structure paper §5.20 documented, and it is the reason
AUROC must be computed per fold and pooled with publication-clustered intervals rather than over
pooled predictions.

The temporal axis is thin: Europe PMC and ChEMBL give a year for only a minority of references
(12 of 56 for IC50, 9 of 45 for Ki), so a temporal split uses 205 of 478 IC50 structures. It is
still worth keeping as the one protocol that cannot be gamed by reshuffling.

**The reserved prospective set.** 337 structures (319 under the version-2 flag) have never informed
any model, threshold or selection decision in this project. They are excluded from every training
fold and written to `results/discovery_reserved_prospective.csv`. There is a tension to state
plainly: for IC50 only 10 of 478 structures are reserved, but for Ki **188 of 233 are** — the new
data *is* the Ki data. Reserving all of it leaves almost nothing to train a Ki model on, so the
decision to make before Stage D3 is whether Ki is a *training* endpoint or an *evaluation* endpoint.
It cannot be both.

---

## 6. Literature

Six Europe PMC queries returned **1,757 distinct articles**, of which only **24 carry a ChEMBL
document** — ChEMBL's TG2 coverage rests on 33 documents spanning 2005–2025, with one from 2024 and
one from 2025, so curation is current to about early 2025 and anything later is uncurated.

Full text was retrieved for **520 open-access articles** before Europe PMC throttled retrieval to
roughly 26 seconds per document — measured directly: a single cold fetch of PMC12560834 took 25.8
seconds against a few hundred milliseconds earlier in the session. The remaining 760 are recorded
as retrievable-but-not-retrieved rather than inaccessible. A targeted shortlist of the 56 most
medicinal-chemistry-like titles was then queued at the throttled rate and was still draining when
this report was written; `data/discovery/raw/literature/fulltext_index.csv` is the record of what
has actually arrived, and re-running the extractor refreshes the counts below.

`scripts/extract_literature_potency.py` parses JATS tables, classifies header columns into
endpoints with their declared units, and emits one row per (compound label, endpoint) cell. It
found **1,292 tables, 29 with an endpoint column**, and recovered **415 endpoint cells, 281 of them
numeric, 207 in TG2 papers over 71 compound labels** — all 207 from papers with **no ChEMBL
document**. Results are in `results/literature_potency.csv` and `results/literature_tables.csv`.

One correction was needed to get there, and it is worth recording because it looked like a corpus
problem and was a parser problem. The first run recovered six endpoint columns from 1,266 tables,
which read as "the TG2 literature is all biology". It is mostly biology — but four of the five
tables in the keto-alkyne paper open with an empty spanning row before the real header, so taking
row 0 as the header silently discarded every endpoint column in them. The extractor now picks the
header row by how many endpoint columns it carries, and the recovery went from 6 tables to 29.

**What was actually recovered**, by paper:

| paper | year | values | what it is |
|---|---|---|---|
| PMC12631574, *RSC Med Chem*, doi 10.1039/d5md00815h | **2026** | 93 | SAR of hydrophobic irreversible TG2 inhibitors — kinact, K_I, kinact/K_I |
| PMC12560834, *RSC Med Chem*, doi 10.1039/d5md00777a | 2025 | 75 | the keto-alkyne warhead series, kinact/K_I about 3 to 910 ×10³ M⁻¹ min⁻¹ |
| PMC13485644, *J Biol Chem* | 2026 | 28 | a cryo-EM study: the Kd values are fibronectin binding, **not** inhibitor potency |
| PMC11098434, *PLoS One* | 2024 | 11 | zampilimab, a monoclonal antibody — not a small molecule |

Only the first two are small-molecule inhibitor data, and together they are **56 compound labels
with covalent kinetics** in exactly the chemotype the committed set is thinnest on. The other two
are counted here and must not enter a potency dataset; a Kd for a protein-protein interaction and
an antibody IC50 are different quantities, and the endpoint separation in section 1.4 exists to
keep them out.

**The structure gap applies here too, and harder.** Those 56 labels are labels: a paper's compounds
are drawn, and its names live in an experimental section whose format differs by journal. OPSIN now
works through EBI's web service, so a name that can be *extracted* can be *resolved* and validated;
what is missing is reliable extraction of names and their pairing to table labels. That is the
single highest-value next step in the literature thread, and it is worth doing for these two papers
specifically rather than in general.

---

## 7. Is there enough data to begin model development?

**Yes for two tasks, no for three, and the honest answer differs by endpoint.**

| task | verdict | the numbers behind it |
|---|---|---|
| TG2 potency classification (1 µM cut) | **ready** | 478 exact IC50 structures, 260 potent, 18 publication folds, 5 scaffold folds, 0 leakage |
| TG2 vs FXIII-A selectivity | **ready to attempt, expect it to fail outside single series** | 212 same-endpoint pairs, against 132 in the evaluation phase; the prior from `docs/selectivity.md` is a within-series-only result |
| TG2 vs TGM1 / TGM3 selectivity | **newly possible** | 117 and 91 same-endpoint pairs; never attempted before |
| quantitative potency regression | **marginal** | 478 structures spanning 5.7 log units, but 57 censored and 33 conflicting; usable, small |
| covalent kinetics (kinact, kinact/KI) | **not yet** | 134 and 238 exact structures, but 15 and 24 references and a 0.50-log inter-laboratory offset (`docs/covalent.md`) |
| ADME and gut restriction | **no** | still 37 molecules across 9 papers |
| anything on keto-alkyne or sulfonamide chemotypes | **no** | essentially zero structures with values in our data |

**Recommended Stage D3, in order.**

1. **Fit the cheap baselines on the enlarged IC50 set under the three protocols already built**, and
   report publication-held-out AUROC with publication-clustered intervals. CPU, under an hour. The
   decision rule: if publication-held-out performance does not beat the evaluation phase's floor,
   the enlargement bought coverage rather than skill and the screening stages are not justified as
   specified.
2. **Build the multi-task selectivity model** on the 212/117/91 same-endpoint pairs, prespecifying
   publication-held-out confirmation before looking at a number.
3. **Decide the Ki question** — training endpoint or evaluation endpoint — in writing, before
   fitting anything that touches it.
4. **Gate any screen on a descriptor-specific, error-calibrated domain**, not on a 0.4 Morgan
   threshold: section 4 shows the gate must be justified by the AUROC-outside curve, and that
   accuracy-based gates pass molecules the model cannot rank.
5. **Only then** consider a constrained screen, as `discovery_feasibility_2026-11-25.md` §9 sets out.

**Remaining blockers, in order of how much they cost.**

1. **26 patent compounds and the whole literature series have potency without structures.** This is
   the binding constraint on new chemistry, and it needs either an OCSR environment separate from
   the pinned venv, or manual drawing.
2. **Europe PMC throttling** caps bulk full-text harvesting at a few hundred documents per session.
3. **Years are missing for most references**, which thins the temporal protocol to 205 of 478
   IC50 structures.
4. **214 committed structures cannot be re-derived** from the live databases, so the committed set
   and the discovery set can be unioned but not rebuilt from one source.
5. **PATENTSCOPE, Espacenet and PatentsView are unreachable** from here, which costs patent *search*
   coverage; documents remain reachable by number through Google Patents.

---

## 8. What this stage preserved

The evaluation phase is untouched: `docs/paper.md` at revision 6, the 720-molecule `tg2v2` set,
every file in `results/` that predates this stage, every checkpoint, every test. `data/raw/` was
not written to. All discovery data is under `data/discovery/`, with the version-1 tables kept
beside the version-2 ones rather than replaced. 42 new tests cover identity, stereochemistry,
duplicates, conflicts, endpoint separation, the PubChem extraction path, patent transcription,
structure-to-measurement matching, target assignment and provenance. No GPU time was spent in this
stage, and nothing was pushed.
