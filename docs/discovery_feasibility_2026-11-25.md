# Discovery-phase feasibility: how much TG2 data exists, and what can be built on it

Date: 2026-11-25. Status: **audit complete, data collected, nothing trained, nothing screened.**
This report asks for a decision on a roadmap; it does not act on one.

Reproduce:

```bash
python scripts/fetch_chembl_tg2.py --target discovery --out-dir data/discovery/raw/chembl
python scripts/fetch_chembl_tg2.py --target tgm2      --out-dir data/discovery/raw/chembl
python scripts/fetch_pubchem_tg2.py --gene all
python scripts/fetch_bindingdb.py
python scripts/build_discovery_dataset.py       # data/discovery/processed/tg2_discovery_v1_*.csv
python scripts/audit_discovery_sources.py       # results/discovery_audit.csv
python scripts/audit_stereo_duplicates.py       # results/stereo_dupes.csv
```

Everything in this report is CPU work and public-database access. No GPU time was spent, no model
was trained, no compound was scored, no library was downloaded, and nothing was pushed. The
evaluation phase's datasets, checkpoints and results are untouched: the new data lives under
`data/discovery/` and is versioned `v1` separately from the 720-molecule evaluation set.

---

## 1. The answer in one page

**New experimentally measured human TG2 molecules available beyond the existing set: 304, of which
190 carry an exact quantitative value of a modellable type.** That is a 59% increase in molecules
and a 37% increase in quantitatively labelled molecules, and it comes almost entirely from
BindingDB and from measurement types our evaluation pipeline deliberately excludes — not from new
literature.

| | molecules |
|---|---|
| committed evaluation set (`tg2v2`) | 720 rows / **512 distinct constitutions** (§2) |
| any human TG2 measurement, union of all three databases | **816** |
| **new**, i.e. not in the committed set | **304** |
| of those, with an exact IC50, Ki, Kd or EC50 value | **190** |
| of those, with an exact IC50 or Ki in nM or µM | **185** |
| new Murcko scaffolds the 304 bring | **140** (the committed set has 241) |
| new molecules below 0.4 Tanimoto to anything we hold | **85 of 304** |

**Which sources offer genuinely new information.**

| source | new human TG2 molecules | what it actually adds |
|---|---|---|
| ChEMBL | 0 new *records* | 1,587 activities, **identical to the 2026-10-27 pull** — ChEMBL 37 has no new human TG2 data. But 281 of its molecules sit outside our set because our loader keeps only IC50/nM/binding: 171 have a Ki, 130 a kinact, 201 a ratio (§3) |
| BindingDB | 187 | the single largest genuinely new pool: 829 TG2 measurements over 674 molecules, 31 PMIDs, and **369 of its SMILES carry stereochemistry**, which neither existing source does |
| PubChem BioAssay | 258 structures, 19 with a numeric potency | 77 compound-bearing assays, mostly mirrors of the same literature; its value is breadth of structure, not labels |
| literature not yet curated | ~21–32 (one series, §5) | the 2025 keto-alkyne warhead series is **absent from ChEMBL** and would have to be extracted by hand |
| patents | unquantified | WO 2025/008627 A1 (aryl sulfonamides/sulfuric diamides) reports nM IC50s and is not in any database we pulled |

**What can and cannot be built.**

- **Quantitative potency prediction: feasible, as a 507-molecule IC50 regression** (685 if Ki is
  pooled, which it should not be without a substrate-Km correction). That is larger than anything
  the evaluation phase regressed on, and it is still a few hundred molecules.
- **Selectivity prediction: materially better than before, still not good.** Paired molecules rise
  from 132 to **242** for FXIII-A, and TGM1 (181) and TGM3 (120) become usable for the first time.
  The evaluation phase's finding stands as the prior: selectivity was predictable inside one
  69-molecule series and nowhere else (`docs/selectivity.md`).
- **Virtual screening: the binding constraint is not the library and not the model. It is the
  applicability domain.** The evaluation phase measured that every model ranks at chance below 0.4
  Tanimoto on TG2 (paper §5.6), and that **0.8% of approved drugs** reach that floor
  (`docs/candidates.md`). Screening 10⁵ or 10⁶ unconstrained molecules would produce a ranking the
  project's own measurements say is uninformative for almost all of them.
- **Docking: the mechanism argues against the standard pipeline.** 18 human TG2 structures exist,
  but the enzyme has a large closed↔open conformational change, the catalytic site is only
  accessible in the open state, and the potent chemistry is **covalent at Cys277**. Non-covalent
  docking scores are the wrong objective function for this target (§7).

**Recommendation: a narrow, analogue-focused campaign rather than a large virtual screen.** The
roadmap in §9 proposes building the discovery dataset to ~816 molecules, re-fitting the cheap
baselines on it, and screening a **scaffold-constrained** library of TG2-like chemistry plus the
repurposing set, with every prediction gated by the applicability domain and a conformal interval
and with selectivity and gut-restriction treated as hard filters rather than as objectives. Staged
compute totals roughly **4–12 CPU-hours and under 1 GPU-hour** for the first stage. The 10⁵→10⁶
screen as specified is not recommended; §9.4 says what would have to be true first.

---

## 2. The existing dataset, restated accurately

The evaluation set is **720 rows but 512 distinct constitutions**. `tg2.combined()` de-duplicates
on the exact canonical SMILES string, and the two sources specify stereochemistry differently, so a
compound in both enters twice. Measured (`scripts/audit_stereo_duplicates.py`):

- 200 constitutions are repeated, covering 408 rows;
- **192** of those are one stereo-unspecified plus one stereo-specified copy of the same compound;
- 8 hold two or more genuinely distinct stereoisomers;
- **7 carry both class labels at once** — an irreducible label-noise floor on those molecules;
- **0 of them leak.** The Murcko scaffold RDKit computes is stereochemistry-free, so both copies
  always share a fold: 0 straddling pairs on all 20 scaffold-split seeds. No published AUROC is
  affected, and nothing in `docs/paper.md` is withdrawn (§3.4 there records this).

Every identity question in this report is therefore decided on the **stereo-free** canonical SMILES
of the largest fragment. A stereo-resolved copy of a molecule we already hold is counted as an
enrichment of that molecule, never as a new one — and 218 held TG2 molecules do gain
stereochemistry from BindingDB, which is a real improvement to the dataset even though it adds no
rows.

---

## 3. ChEMBL: no new records, but 281 molecules our filter excludes

The discovery pull re-fetched human TG2 (CHEMBL2730) and got **1,587 activities over 786
molecules — identical to the committed file**. ChEMBL 37 (released 2026-05-01) is the same release
the October pull saw. An exhaustive sweep of every ChEMBL target whose name matches
"glutamyltransferase", in any organism, found no second human TG2 target, so nothing was being
missed by target choice.

What is available and unused is a *measurement-type* question, not a coverage question. Of the 281
ChEMBL TG2 molecules outside the committed set:

| why `src/data/chembl.py` excludes it | rows | molecules |
|---|---|---|
| type Ratio (a selectivity or efficiency ratio) | 233 | 201 |
| Ki — excluded as not interchangeable with IC50 | 192 | 171 |
| type Kinact | 146 | 130 |
| type K | 18 | 17 |
| IC50 with no units recorded | 18 | 16 |
| type Inhibition (percentage) | 29 | 15 |
| type Activity | 40 | 7 |
| Kd | 3 | 3 |
| flagged by ChEMBL as outside typical range | 3 | 3 |
| IC50 censored `<`, proves nothing against the 1 µM cut | 1 | 1 |
| passes the filter yet the molecule is absent (see below) | 9 | 9 |

**164 of these 281 molecules carry an exact (=) potency value in nM or µM**, so they are usable for
a discovery label under a policy that admits Ki alongside IC50. The exclusions were right for the
evaluation paper — a Ki and an IC50 are not interchangeable without the substrate Km, which ChEMBL
does not record — and they are the wrong default for a discovery dataset, which can carry both
types side by side and let the model see which it is reading.

**A small loader gap found in passing.** Nine molecules have rows that pass `_usable()` yet reach
neither branch of `classification()`: their relation is `<=` (eight rows at 25 nM) or `<` (one at
250 nM), and the code reads only `=` (regression) and `>` (censored negatives). Eight of the nine
are potent-looking `<= 25 nM` measurements being dropped silently. This changes no published result
— they are absent from the 720 and so from every fold — but the discovery loader should treat
`<= X` with X below the cut as a *positive* censored observation, exactly mirroring the existing
`> X` rule. Recorded here, not fixed in the evaluation pipeline.

**The curation frontier.** The 1,587 activities come from 33 documents spanning 2005–2025, with
just one 2024 document (7-aminoquinoline TGase2 inhibitors, *J Med Chem*) and one 2025 (piperazine
diamino variants, *Bioorg Med Chem Lett*). ChEMBL is current to roughly early 2025 on this target;
anything newer is uncurated (§5).

---

## 4. The family targets, and what transfer learning could use

Collected for TGM1, TGM3, TGM6, FXIII-A and FXIII-B, plus three non-human orthologs. Measurements
are kept strictly apart from human TG2 activity: every row in
`tg2_discovery_v1_measurements.csv` carries its own `target`.

| target | molecules (union) | new vs the 720 | also measured against human TG2 |
|---|---|---|---|
| TGM1 (TGase K) | 190 | 65 | **181** |
| TGM3 (TGase E) | 121 | 19 | **120** |
| TGM6 | 45 | 9 | **45** |
| FXIII-A | 283 | 64 | **242** |
| FXIII-B | 5 | 5 | — |
| guinea-pig TG2 (two ChEMBL targets) | 141 + 55 | 140 | — |
| mouse TG2 | 14 | 8 | — |
| TGM4, TGM5, TGM7 | 0, 0, 1 | — | no ChEMBL target exists; BindingDB has one TGM7 row |

Two readings follow.

**Selectivity prediction is now worth attempting, on a bigger base than before.** The evaluation
phase had 132 TG2/FXIII-A paired molecules and found selectivity predictable in one 69-molecule
series only (`docs/selectivity.md`). The paired count is now 242 for FXIII-A, and TGM1 at 181 and
TGM3 at 120 are new axes entirely — and they are the axes that matter for a celiac drug, since
ZED1227's own selectivity is reported against TG1 and TG3 (469× and >900×). The prior from the
evaluation phase still applies: expect between-publication offset to dominate, and prespecify the
publication-held-out protocol before looking at any number.

**Transfer learning is a weaker prospect than the counts suggest, for a specific reason.** The
family molecules are overwhelmingly the *same molecules* as the TG2 set — 181 of 190 TGM1
molecules, 120 of 121 TGM3, 242 of 283 FXIII-A were tested against TG2 too, because selectivity
panels are run on the same compounds. So family data adds **labels on known chemistry**, not new
chemistry. That is exactly the right shape for multi-task selectivity modelling and exactly the
wrong shape for enlarging the chemical space a TG2 model can generalise over. The guinea-pig
ortholog sets (196 molecules, 140 new) are the one family pool that brings genuinely different
chemistry, at the cost of being a different enzyme (~80% identity).

---

## 5. Established and investigational TG2 inhibitors, and what a new candidate would need

The project already holds a verified analysis of the clinical compound
([`zed1227_analysis.md`](zed1227_analysis.md), [`adme_analysis.md`](adme_analysis.md)); this section
adds the 2025–2026 state of the field and the properties a new candidate would have to beat. Items
marked **[E]** are published measurements, **[I]** our inference, **[U]** unknown or unverified.

**ZED1227 / TAK-227 (vilagletistat).** Peptidomimetic, α,β-unsaturated methyl ester warhead,
irreversible at Cys277; TG2 IC50 **53 nM**, TG1 24,863 nM (469×), TG3 >50,000 nM (>900×) **[E]**.
Phase 2a met its primary endpoint (attenuated gluten-induced mucosal damage and inflammation); a
phase 2b (CEC-4, 397 patients, 10/25/50 mg regimens, 12 weeks) has been conducted and **its
efficacy readout is not publicly reported as of this date [E, by absence]**; a phase 2 study in
non-responsive celiac disease (NCT07298343, Dr. Falk Pharma with Takeda) has an estimated
completion of 2027-08 **[E]**. A 2026 *BMC Medicine* multiomic analysis of the 2a trial reports that
gluten-induced changes in lipid metabolism, blood protein and epigenetic profiles were largely
suppressed under drug **[E]**. The compound accumulates in villous enterocytes **[E]**, which is the
gut-restriction property the evaluation phase identified as the thing our own more potent compounds
lack (`docs/adme_analysis.md`).

**Other clinical and preclinical entries.** TEV-53408 appears in 2026 pipeline listings as a celiac
candidate **[U — market-research source, mechanism not verified as TG2]**; HB-2121 is listed as an
oral TG2-targeted **diagnostic** in phase 1, not a therapy **[U]**. Earlier tool compounds include
ERW1041E and the dihydroisoxazole series, GSK's covalent acrylamides, and PX-12 as an oxidative
inhibitor **[E, in our dataset]**.

**Genuinely new chemistry in the literature, not in ChEMBL.** Mader, Maunick, Borean & Keillor,
*RSC Med Chem* 2025;16(12):6228–6261, doi 10.1039/d5md00777a, PMID 41163720: an **internal
keto-alkyne-phenyl warhead** scaffold for irreversible hTG2 inhibition. Potency is reported as
kinact/K_I in ×10³ M⁻¹ min⁻¹ — verified entries span roughly **3 to 805**, with 8G at 805 ± 128
(k_inact 0.77 min⁻¹, K_I 0.96 µM) against the reference EB-2-16 at 662 ± 164; a further table
reports values to 910 that we have not verified against the page text **[E/U as marked]**. Isozyme
selectivity (TG1, TG3, TG6, FXIII-A) was run at a single inhibitor concentration and, on the
summary reading, for **one compound only**. A ChEMBL DOI lookup returns **0 documents** for this
paper, so its ~21–32 assayed compounds are uncurated. Also outside our databases: WO 2025/008627 A1
(substituted aryl sulfonamides and sulfuric diamides, nM IC50s reported for representative
examples) **[E, patent]**; an EX-1 series compound at TG2 IC50 0.077 µM cited in a 2025 review
**[U — review table, primary source unread]**; and G11, a non-covalent virtual-screening hit at
IC50 7.64 ± 2.87 µM **[E, weak]**.

**What a new candidate would need to be worth investigating.** From the above plus the project's
own measurements:

1. **Potency: TG2 IC50 ≲ 50 nM, or kinact/Ki ≳ 500 × 10³ M⁻¹ min⁻¹.** Our dataset already contains
   compounds that beat ZED1227 on potency, so potency alone is not a contribution.
2. **Selectivity ≥ 100× against TG1 and TG3, measured not predicted**, with FXIII-A counter-screened
   because of the bleeding risk. Our own most selective compounds clear this; the evaluation phase
   could not predict selectivity outside one series.
3. **Gut restriction: high local intestinal exposure with low systemic absorption.** This is the
   axis on which our compounds lose to ZED1227 — our two most selective compounds are highly
   permeable, which is the wrong direction (`docs/adme_analysis.md`). **This is the property a new
   candidate would actually have to win on**, and the evaluation phase found only 37 molecules
   across 9 papers with ADME data, far too thin to model.
4. **A warhead with a credible covalent-selectivity story**, since reactive electrophiles are the
   failure mode of this chemotype: intrinsic glutathione reactivity should be measured, as the 2025
   keto-alkyne paper does.
5. **Not a peptidomimetic**, if the aim is to differentiate: three of the four potent classes in our
   data are peptide-like, and the sulfonamide and keto-alkyne series are the non-peptidic openings.

---

## 6. Is there enough data for the two prediction tasks?

**Quantitative potency: yes, barely, and only as a modest regression.**

| label definition | molecules |
|---|---|
| exact IC50 in nM/µM (the strictest) | **507** |
| exact IC50 or Ki in nM/µM | **685** (185 of them new) |
| references behind the new quantitative molecules | 29 |

507 molecules is more than the evaluation phase's regression work used and is still small enough
that every lesson from `docs/paper.md` applies unchanged: publication-held-out evaluation, not
scaffold splits alone; publication-clustered intervals; no single-draw comparisons; and an explicit
applicability domain. Pooling Ki with IC50 to reach 685 requires a decision this report does not
make — the substrate Km is unrecorded, so the pooling is a modelling assumption, and the honest
form is a multi-task model with the measurement type as an input rather than a merged column.

**Selectivity: enough to try, not enough to trust.** 242 TG2/FXIII-A pairs, 181 TG2/TGM1, 120
TG2/TGM3. The evaluation phase's negative result was driven by between-publication offset, and
these pairs come from the same selectivity panels, so the offset structure is unchanged. Prespecify
a publication-held-out protocol and expect it to fail outside single series; a within-series result
would still be useful, because selectivity inside the series a candidate belongs to is the
practical question.

**What there is still not enough data for:** ADME and gut restriction (37 molecules, 9 papers),
covalent efficiency across laboratories (174 molecules, 6 publications, 0.50-log inter-laboratory
offset — `docs/covalent.md`), and anything about the keto-alkyne or sulfonamide chemotypes, where
we hold essentially nothing.

---

## 7. Methods and libraries, assessed against this project's own measurements

**Models.** The evaluation phase's result is the starting point and it is unusually clear: cheap
fingerprint baselines (XGBoost 0.833, random forest 0.822, logistic regression 0.816 AUROC) are
indistinguishable from one another and beat every learned representation tried, including nine
specialist molecular models and a fine-tuned 9B language model (paper §§5.10, 5.22). For discovery
this is good news: the recommended model is a fingerprint ensemble with conformal intervals, it
costs minutes to fit, and the project has already measured how far it can be trusted. Nothing here
justifies a GPU model. A Chemprop or CheMeleon arm is worth one run on the enlarged set *as a
check*, not as the plan.

**Applicability domain and uncertainty — the part that decides everything.** Below 0.4 Tanimoto to
the training set, every model this project tested ranks TG2 molecules at chance (paper §5.6), and
publication-wise conformal calibration is the only recipe that held its coverage under shift
(§5.13). Any screening pipeline must therefore report, per molecule, its nearest-neighbour
similarity, a conformal prediction set, and a refusal when the molecule is outside the domain. The
evaluation phase built four of the five gates already (`docs/screening_cascade.md`); the gate that
does not exist is measured selectivity on untested molecules, and it cannot exist.

**Docking: available, and a poor fit for this target.** 18 human TG2 PDB entries exist (including
2Q3Z at 2.0 Å in the open conformation, 3S3J/3S3P/3S3S inhibitor complexes at 2.25–2.5 Å, and
9BC2/9BC3/9BC4 at 1.84–2.75 Å across open, intermediate and alternate states). Three properties
make conventional docking the wrong first tool: the closed (GDP-bound) and open states differ by a
large domain rearrangement, so receptor choice determines the result; the potent chemistry is
**covalent at Cys277**, which non-covalent scoring functions do not model; and GTP/GDP binding
allosterically closes the enzyme, so a score computed on one state may be irrelevant in cells. If
docking is used at all it should be as a **pose-plausibility filter on an already-shortlisted set**,
with a covalent-docking protocol anchored at Cys277, never as the ranking step over 10⁵ molecules.

**Libraries, with sizes as published (verified 2026-11-25 where cited).** Enamine REAL Database
~16.1 billion Ro5/Veber-compliant make-on-demand molecules; Enamine REAL Space ~116.3 billion, with
a ~69-billion ready-to-dock subset described in a 2026 *Nature Biotechnology* paper. ZINC-22 exists
as the standard public tranche-based library but **its current size was not verified here**. For
repurposing: ChEMBL `max_phase=4` gives the 2,415-molecule approved-drug set this project already
built and screened, and the Broad Drug Repurposing Hub is the larger alternative **[U — size not
verified]**. The relevant fact is not the size: it is that 0.8% of approved drugs reached the
applicability floor, so a bigger library mostly buys more molecules the model cannot speak to.

**Compute available.** One RTX 5070 Ti (16 GB, via WSL2), Ryzen 7 7800X3D (8C/16T), 24 GB of RAM to
WSL. That is ample for fingerprint models over 10⁶ molecules (minutes to hours of CPU) and
completely inadequate for docking 10⁶ molecules (Vina-class docking at ~10–60 s/ligand/core is
roughly 7–43 core-days per 10⁵ ligands, i.e. **1–3 wall-clock days per 10⁵ at 16 threads**, before
any covalent protocol).

---

## 8. Scientific limitations, stated before the roadmap

1. **The applicability domain, not data volume, is the binding constraint.** 304 new molecules do
   not move the 0.4-Tanimoto floor; they move it only where they are chemically close to the
   screening library, which is why §9 constrains the library instead of enlarging it.
2. **The new data is mostly Ki and kinact, not IC50.** 178 of the 190 new quantitatively labelled
   molecules carry a Ki. Pooling types is a modelling assumption with no substrate-Km correction
   available.
3. **BindingDB rows are weaker provenance than ChEMBL rows.** The REST reply carries no assay
   description and no assay conditions, and three rows in the TG2 reply belonged to other proteins
   entirely (dropped by name matching). Assay conditions matter enormously for a covalent inhibitor.
4. **The family data describes the same molecules, not new ones** (§4), so it cannot widen the
   chemical space a TG2 model generalises over.
5. **Between-publication offset is unresolved and will not be fixed by more data of this kind.**
   Errors concentrate by source publication, models reproduce the local class prior, and no assay in
   ChEMBL spans two publications, so publication identity and assay protocol are not separately
   identifiable (paper §§5.14, 5.20).
6. **The 7 contradictory labels and 192 duplicate constitutions put a floor on achievable accuracy**
   that no model can cross (§2).
7. **Stereochemistry is now partly available and partly not.** 369 BindingDB SMILES carry it and the
   existing set does not; a model trained on the mixture sees a feature that is present for some
   molecules and absent for others, which is a confound, not an improvement, unless handled
   explicitly.
8. **Computational prediction, biochemical inhibition and a celiac treatment remain three different
   things.** Nothing in this report is a candidate, a hit, or a therapeutic claim.

---

## 9. Proposed roadmap, staged, for approval

Nothing below is started. Each stage has a prespecified decision rule, and each gate must be fixed
in writing before the stage runs — the evaluation phase's entire contribution is that the protocol
decides the conclusion more often than the model does.

### Stage D1 — build and characterise the discovery dataset (CPU, ~2–4 h, no GPU)

Merge the 816 human TG2 molecules into a labelled discovery set with the measurement type carried
as data, not merged away; add the `<= X` censored-positive rule (§3); resolve the stereochemistry
confound by deciding one policy and recording it; recompute scaffold and publication groupings;
re-fit the three cheap baselines and report publication-held-out performance with
publication-clustered intervals. **Decision rule:** if publication-held-out AUROC on the enlarged
set does not exceed the evaluation phase's floor, the enlargement has bought coverage, not skill,
and stages D3+ are not justified as specified.

### Stage D2 — hand-extract the uncurated literature and patents (manual, no compute)

The 2025 keto-alkyne series (~21–32 compounds, kinact/K_I), WO 2025/008627 A1, and the 2025 review's
tables. **This is the only route to genuinely new chemistry**, it is hours of careful reading per
paper, and it was the evaluation phase's single highest-value cheap step before
(`docs/screening_prep.md` recovered 45 molecules this way). Target: +50–100 molecules in chemotypes
we hold nothing for.

### Stage D3 — selectivity and multi-task models (CPU, ~2–4 h)

Fit TG2 and the three family targets jointly on the 181/120/242 paired molecules; prespecify
publication-held-out confirmation; report selectivity prediction as a within-series result unless it
survives that protocol.

### Stage D4 — a constrained screen, approximately 10⁵ molecules (CPU, ~4–8 h)

**Not an unconstrained library.** Build the screening set as: the 2,415 approved drugs (repurposing,
real molecules with human safety data) **plus** a scaffold-constrained Enamine REAL subset drawn by
similarity to the TG2 actives we hold, so that the molecules screened are inside the measured
applicability domain rather than outside it. Score with the fingerprint ensemble, a conformal
prediction set, the 0.4-Tanimoto gate, predicted selectivity from D3, and ADME/gut-restriction
filters biased toward *low* systemic permeability. **Decision rule:** the output is a ranked list
with a stated refusal rate, and a shortlist is produced only if ≥ 20 molecules pass every gate —
the previous attempt produced 0 Tier-1 compounds, and that is an acceptable outcome to report again.

### Stage D5 — covalent docking as a filter only (GPU/CPU, hours, on ≤ 10³ molecules)

Cys277-anchored covalent docking against 2Q3Z and one high-resolution open-state structure, applied
to the D4 shortlist to check pose plausibility. Not a ranking step.

### What is not recommended

**The 10⁵ → 10⁶ unconstrained screen as specified in the brief.** At 10⁶ molecules, the project's
own measurement says the model is at chance for the overwhelming majority of them, docking is
computationally out of reach on this hardware, and the output would be a ranking whose top entries
are selected for similarity to the training set rather than for predicted activity. It becomes
worth doing if, and only if, stage D2 widens the chemotype coverage enough to move the
applicability domain, or the domain gate is replaced by a measured one rather than an assumed one.

---

## 10. What this phase preserved

The evaluation phase is closed and untouched: `docs/paper.md` at revision 6, the 720-molecule
`tg2v2` set, every file in `results/`, every checkpoint, every test. `data/raw/` was not written to;
the discovery pulls live in `data/discovery/raw/` and the versioned dataset in
`data/discovery/processed/tg2_discovery_v1_*.csv`. `scripts/fetch_chembl_tg2.py` gained a
`--out-dir` flag and six non-human/other-family targets, and `--target all` still reproduces the
committed `data/raw/chembl` byte for byte. No GPU time was spent in this phase. Nothing was pushed.
