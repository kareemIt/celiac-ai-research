# The six-compound shortlist: identities, evidence, and what it would cost to test

Date: 2026-11-26. Status: **final for the computational phase.** CPU only, no training, no
screening, no docking. The reserved prospective Ki set was not read. Nothing ordered, no laboratory
contacted, nothing pushed.

Reproduce:

```bash
python scripts/finalise_candidates.py
python scripts/check_candidate_shortlist.py
pytest tests/test_candidate_dossier.py
```

Tables: `results/candidate_dossier.csv` (one row per compound, 52 columns),
`results/candidate_measurements.csv` (87 measurements).

---

## 0. Three sentences before anything else

**None of these six compounds was discovered by this project.** All six are published compounds
from Prime et al. 2012, recovered from public databases by our data pipeline and re-read; the
contribution here is the reading, the audit and the cross-target reconciliation, not the molecules.
**They are not a celiac treatment and no evidence here suggests they are**: there is no measured
solubility, no measured permeability, no measured gut stability and no in vivo data for any of
them, and the one axis that distinguishes the clinical compound ZED1227 — gut-restricted exposure —
is entirely unmeasured for all six.

**Evidence labelling**, as in [`adme_analysis.md`](adme_analysis.md): **[E]** published measurement
with a citation, **[I]** our inference, **[U]** unknown or not publicly available.

---

## 1. A correction that changes the shortlist's standing

[`series_sar_shortlist_2026-11-26.md`](series_sar_shortlist_2026-11-26.md) §6.3 states:

> No selectivity data for these compounds. … None of the six candidates has a measured selectivity
> ratio here.

**That is wrong, and this document withdraws it.** All six have measured IC50 values against
**FXIII-A and TGM1**, five against **TGM3**, one against **TGM6** and one against **mouse TG2** —
every one of them in the *same* assay technology (`fluor_transamidation`), from the *same*
publication, on the same readout as the TG2 value. **Two** also have a **cell-based** TG2 IC50.

*(Corrected 2026-11-26, same day: this sentence first read "three". Three compounds carry a
cell-based value in `results/series_candidates.csv`, but one of them is the decahydroquinoline/
benzene compound that the 26 nM tie-break wrongly substituted for the Boc/pyrimidine — see item 2
of the correction in [`series_sar_shortlist_2026-11-26.md`](series_sar_shortlist_2026-11-26.md). In the
corrected shortlist only compounds 1 and 5 have one. `results/candidate_measurements.csv` holds
three cell-based rows per compound, which are the same ChEMBL/PubChem re-deposits counted in
§2.4.)*

The cause was mechanical and is the same one that produced the withdrawn claim in
[`adme_analysis.md`](adme_analysis.md) §0. `scripts/build_series_shortlist.py` reads
`tg2_master_labels.csv`, which is the **TG2-only** label table. The master *measurement* table
holds eleven targets. The data was there; we had not queried for it. **That is the fourth time in
this project a negative result has turned out to be a property of our own retrieval rather than of
the literature**, and it is recorded as such rather than quietly fixed.

Two consequences, and they point in opposite directions:

1. **The shortlist is better evidenced than it was.** A potency list became a potency-and-
   selectivity list without a single new experiment.
2. **The ordering changes, and not in the direction §5 of that document guessed.** The 10 nM
   benzene compound is only **18-fold** selective over FXIII-A. The 14 nM pyrimidine is
   **179-fold**. The judgement that the pyrimidine was the better starting point was made on
   polarity alone and happens to be right for a reason the author did not have.
3. **It does not make the shortlist competitive with the clinical compound on selectivity.** It is
   the opposite: ZED1227's published FXIII-A figure is **> 900-fold** and the best of these six is
   179-fold. §2.6 states that comparison properly.

---

## 2. The six compounds

Potencies are **[E]**, measured. Physicochemical values are **[I]**, computed with RDKit — no
compound in this project has a measured logP, solubility or permeability. `n` is the rank in
`results/candidate_dossier.csv`.

### 2.1 Identity

| n | role | InChIKey | formula | exact mass | PubChem | ChEMBL | BindingDB | code |
|---|---|---|---|---|---|---|---|---|
| 1 | structural comparator | `NWFPBQYIKXKLNF-UHFFFAOYSA-N` | C24H31N3O4S | 457.2035 | CID 51039927 | CHEMBL2086528 | BDBM50420459 | PD139706 |
| 2 | **primary candidate** | `JGXDCZVBFXJPNG-UHFFFAOYSA-N` | C22H29N5O4S | 459.1940 | CID 56954414 | CHEMBL2086544 | BDBM50420454 | PD139594 |
| 3 | ring-series member | `NSTSELSWKLRPSS-UHFFFAOYSA-N` | C23H30N4O4S | 458.1988 | CID 56954306 | CHEMBL2086541 | BDBM50420451 | PD139597 |
| 4 | R-group comparator | `UHLAXZLHHGCTPG-UHFFFAOYSA-N` | C23H32N4O4S | 460.2144 | CID 56954218 | CHEMBL2086523 | BDBM50420515 | PD139603 |
| 5 | low-MW comparator | `LXGRQANYXIETIX-UHFFFAOYSA-N` | C19H22N4O3S | 386.1413 | CID 56953736 | CHEMBL2086530 | BDBM50420471 | PD139619 |
| 6 | **primary candidate** | `YQDLWSGPLFKABR-UHFFFAOYSA-N` | C16H23N5O5S | 397.1420 | CID 56954307 | CHEMBL2086542 | BDBM50420452 | PD139596 |

The `PD…` codes are depositor-supplied synonyms read from PubChem **[E, PubChem]**; we have not
established which organisation's internal numbering they are, so they are given as identifiers and
nothing is inferred from them.

### 2.2 Canonical isomeric SMILES

RDKit canonical output, isomeric form. Each round-trips to the InChIKey in the table above, and
`tests/test_candidate_dossier.py::test_every_inchikey_round_trips_from_its_own_smiles` pins it —
because the identity a reader pastes into a vendor search has to be the molecule we measured.

```
1  C=CC(=O)Nc1ccc(S(=O)(=O)N2CCN(C(=O)C34CC5CC(CC(C5)C3)C4)CC2)cc1
2  C=CC(=O)Nc1ncc(S(=O)(=O)N2CCN(C(=O)C34CC5CC(CC(C5)C3)C4)CC2)cn1
3  C=CC(=O)Nc1ccc(S(=O)(=O)N2CCN(C(=O)C34CC5CC(CC(C5)C3)C4)CC2)cn1
4  C=CC(=O)Nc1ccc(S(=O)(=O)N2CCN(C(=O)N3CCC4CCCCC4C3)CC2)cc1
5  C=CC(=O)Nc1ccc(S(=O)(=O)N2CCN(c3ncccc3C)CC2)cc1
6  C=CC(=O)Nc1ncc(S(=O)(=O)N2CCN(C(=O)OC(C)(C)C)CC2)cn1
```

**IUPAC names [E, PubChem]**, as the PubChem records compute them:

| n | name |
|---|---|
| 1 | N-[4-[4-(adamantane-1-carbonyl)piperazin-1-yl]sulfonylphenyl]prop-2-enamide |
| 2 | N-[5-[4-(adamantane-1-carbonyl)piperazin-1-yl]sulfonylpyrimidin-2-yl]prop-2-enamide |
| 3 | N-[5-[4-(adamantane-1-carbonyl)piperazin-1-yl]sulfonyl-2-pyridinyl]prop-2-enamide |
| 4 | N-[4-[4-(3,4,4a,5,6,7,8,8a-octahydro-1H-isoquinoline-2-carbonyl)piperazin-1-yl]sulfonylphenyl]prop-2-enamide |
| 5 | N-[4-[4-(3-methyl-2-pyridinyl)piperazin-1-yl]sulfonylphenyl]prop-2-enamide |
| 6 | tert-butyl 4-[2-(prop-2-enoylamino)pyrimidin-5-yl]sulfonylpiperazine-1-carboxylate |

### 2.3 Stereochemistry: one compound is ambiguous and it matters for ordering

**No deposited structure carries a single stereo descriptor** (`n_stereo_descriptors_in_deposited_
structure = 0` for all six). RDKit flags potential tetrahedral centres on four of them, and the
two cases are not the same thing:

| n | atoms flagged | our reading **[I]** |
|---|---|---|
| 1, 2, 3 | 4 | the adamantane cage bridgeheads. A 1-substituted adamantane has no separable isomers; this is a known cheminformatics false positive and **no stereochemical decision is needed**. |
| 4 | 2 | the **octahydroisoquinoline ring fusion**. This is a genuine *cis*/*trans* ambiguity that the deposited structure does not resolve, so "compound 4" names at least two diastereomers. **Anyone sourcing it must resolve this against the primary publication first.** |
| 5, 6 | 0 | achiral. |

Compound 4 is a comparator, not a candidate, so this does not block the plan in
[`validation_plan_2026-11-26.md`](validation_plan_2026-11-26.md) — but an unresolved ring fusion is
exactly the kind of thing a shortlist hands to a chemist without noticing, and it is flagged here
rather than discovered at the point of purchase.

### 2.4 Measured potency and selectivity **[E]**

Every number in this table is an experiment somebody ran. All of them come from one publication and
one assay technology, which is the only reason the folds are meaningful — [`covalent.md`](covalent.md)
measured a **0.50 log inter-laboratory offset**, larger than most of the differences here, so no
cross-publication ratio is computed anywhere.

| n | TG2 IC50 | TG2 in cells | FXIII-A | TGM1 | TGM3 | TGM6 |
|---|---|---|---|---|---|---|
| 1 | **10 nM** | 770 nM | 180 nM (**18.0×**) | 3,400 nM (340×) | > 80,000 nM (> 8,000×) | 840 nM (84×) |
| 2 | **14 nM** | [U] | 2,500 nM (**178.6×**) | 3,000 nM (214×) | > 80,000 nM (> 5,714×) | [U] |
| 3 | 15 nM | [U] | 2,200 nM (**146.7×**) | 5,600 nM (373×) | > 80,000 nM (> 5,333×) | [U] |
| 4 | 20 nM | [U] | 280 nM (**14.0×**) | 7,200 nM (360×) | > 80,000 nM (> 4,000×) | [U] |
| 5 | 25 nM | 990 nM | 340 nM (**13.6×**) | 1,700 nM (68×) | 72,000 nM (2,880×) | [U] |
| 6 | **26 nM** | [U] | 3,300 nM (**126.9×**) | 1,800 nM (69×) | [U] | [U] |

**The FXIII-A folds are given to one decimal place deliberately.** An earlier version rounded them
to whole numbers, which printed compounds 4 and 5 as "14×" and "14×" and made the ordering
unreadable. The actual ascending order is **5 (13.6×) < 4 (14.0×) < 1 (18.0×) ≪ 6 (126.9×) <
3 (146.7×) < 2 (178.6×)**, and the set splits cleanly into a low group (compounds 1, 4, 5: 13–18×)
and a high group (compounds 2, 3, 6: 127–179×). **Compound 1 is not the least selective of the six
— compounds 5 and 4 are below it.** What is true of compound 1 is narrower and is the point worth
making: *it is the most potent compound in the set and sits in the low-selectivity group*, so
potency and FXIII-A selectivity are not aligned here.

A `>` carries through into the fold as a floor, never as a number
(`test_a_censored_off_target_value_stays_a_floor`). Compound 1 additionally has a **mouse** TG2
IC50 of 16 nM **[E]**.

**Why compound 6 has no TGM3 value.** It is assay coverage in the source, not a censored or failed
measurement: PubChem AID 683886 (thrombin-activated human TG3) yielded 69 rows across the
publication's compound set and compound 6 is not among them. Nothing should be inferred from the
absence — it is recorded as `[U]`, not as a high value. The same is true of the five missing TGM6
values, where AID 683893 yielded **one** row in total.

**The cell/enzyme drop-off, where it can be computed.** Compound 1 is 770 nM in HEK cells against
10 nM on the enzyme (**77×**) and compound 5 is 990 nM against 25 nM (**40×**). Those are the only
two compounds for which both numbers exist. A drop-off of that size between a purified enzyme and a
cell is unremarkable in itself — permeability, serum binding and intracellular calcium all
contribute — but it is the only cellular evidence in the shortlist and **it is not available for
either of the two primary candidates.**

**Replicates, stated precisely.** Each TG2 potency appears as **three source records and one
distinct value**: ChEMBL, BindingDB and PubChem each re-deposit the same published measurement. So
every potency above is **one experiment**, not three. An earlier version of the dossier had a
column called `n_replicates` reading 3, which was wrong, and
`test_no_potency_is_reported_as_three_replicates_of_one_experiment` now prevents it.

### 2.5 Computed descriptors **[I]** — not measurements

| n | cLogP | MW | TPSA | HBD | HBA | rot. bonds |
|---|---|---|---|---|---|---|
| 1 | 2.86 | 457.6 | 86.8 | 1 | 4 | 5 |
| 2 | **1.65** | 459.6 | **112.6** | 1 | 6 | 5 |
| 3 | 2.26 | 458.6 | 99.7 | 1 | 5 | 5 |
| 4 | 2.75 | 460.6 | 90.0 | 1 | 4 | 4 |
| 5 | 2.03 | 386.5 | 82.6 | 1 | 5 | 5 |
| 6 | **0.84** | 397.5 | **121.8** | 1 | 7 | 4 |

For scale, ZED1227's **measured** logD is 2.0 and its computed TPSA is 153.4
([`adme_analysis.md`](adme_analysis.md) §1.3, §2.3). Compounds 2 and 6 are the only two in the
series that move toward it on both axes. **This is a descriptor comparison, not an exposure
result**, and §2.3 of that document is explicit that a TPSA/permeability relationship across these
publications would be a between-paper comparison in a descriptor's clothing.

### 2.6 Against ZED1227: better on potency, worse on selectivity, and the comparison is cross-assay

This project has repeatedly said that its compounds "beat ZED1227 on both potency and selectivity."
**For these six that is half wrong, and the half that is right is weaker than it sounds.**

ZED1227's published figures, all from Büchold et al. 2022 **[E]**, against the six:

| | ZED1227 **[E]** | the six **[E]** | comparison |
|---|---|---|---|
| TG2 IC50 | 53 nM | 10 – 26 nM | the six are **2–5× more potent** |
| FXIII-A | > 50,000 nM (**> 900×**) | 180 – 3,300 nM (**13.6 – 178.6×**) | ZED1227 is **at least 5× more selective** than the best of the six |
| TGM1 | 24,863 nM (469×) | 1,700 – 7,200 nM (68 – 373×) | ZED1227 is more selective than **all six** |
| TGM3 | > 50,000 nM (> 900×) | 72,000 nM / censored > 80,000 nM | not separable |
| TGM6 | 6,441 nM (122×) | 840 nM (84×), one compound | ZED1227 is more selective |

**So on every selectivity axis where the two can be placed side by side, ZED1227 is better.** The
earlier claim is not fabricated — [`zed1227_analysis.md`](zed1227_analysis.md) §3.2 is correct that
*our dataset* contains compounds exceeding ZED1227 on both axes (one at 14 nM / 35,000 nM, 2,500×).
**Those are different molecules**, from the lysine-based Huntington's series, and they are **not**
among these six. Quoting that result in support of this shortlist would be the single most
misleading thing this document could do.

**And the potency comparison is cross-assay, so even the favourable half is soft.** Three reasons,
all already on record:

1. **Different assays.** ZED1227's 53 nM comes from a pH 8.0 dansylcadaverine/N,N-dimethylcasein
   transamidation assay (0.81 µg/mL hTG2, 47.5 mM Tris, 9.5 mM CaCl₂, 9.5 mM glutathione, 30 min at
   37 °C). The six come from Prime et al.'s fluorescent transamidation assay. [`covalent.md`](covalent.md)
   measured a **0.50 log inter-laboratory offset** on this very endpoint — larger than the 2–5×
   difference being claimed, which means **the potency ordering is inside the noise of the
   comparison.**
2. **Both are apparent IC50 values for irreversible inhibitors.** Büchold et al. say so explicitly
   for ZED1227. For a covalent inhibitor the apparent IC50 depends on pre-incubation time, and no
   pre-incubation step is described for ZED1227 at all. There is no time-independent constant on
   either side to compare.
3. **k_inact/K_I — the quantity that would make the comparison meaningful — is [U] for ZED1227**
   (the authors assume it is "at least in the same range" as a reference compound) **and [U] for all
   six.**

**The honest one-line version:** these six are in the same potency bracket as the clinical compound
and clearly behind it on off-target selectivity, and the only comparison that would settle either
point has not been run on either side. What distinguishes ZED1227 remains what
[`adme_analysis.md`](adme_analysis.md) concluded: **gut-restricted exposure**, which is unmeasured
for all six.

### 2.7 What is unknown for all six **[U]**

Solubility at any pH. Permeability in any system. Stability in simulated gastric or intestinal
fluid, or at pH 7.4. Glutathione or thiol reactivity. Cytotoxicity. Protein binding, microsomal
stability, CYP inhibition. Any in vivo measurement. Covalent kinetics (k_inact/K_I) — for these six
specifically; the project holds kinetic data on other compounds and that data is
[reserved](discovery_ki_decision_2026-11-25.md). **The dossier stores these as empty, never zero**
(`test_unmeasured_properties_are_empty_and_never_zero`), because a missing solubility that reads as
0 is worse than no column.

---

## 3. Assay conditions, as the sources state them

All potencies trace to **Prime ME, Andersen OA, Barker JJ, Brooks MA, Cheng RK, Toogood-Johnson I,
Courtney SM, Brookfield FA, Yarnold CJ, Marston RW, Johnson PD, Johnsen SF, Palfrey JJ, Vaidya D,
Erfan S, Ichihara O, Felicetti B, Palan S, Pedret-Dunn A, Schaertl S, Sternberger I, Ebneth A,
Scheel A, Winkler D, Toledo-Sherman L, Beconi M, Macdonald D, Muñoz-Sanjuan I, Dominguez C,
Wityak J.** "Discovery and structure-activity relationship of potent and selective covalent
inhibitors of transglutaminase 2 for Huntington's disease." *J Med Chem* 2012; **55**(3):1021–1046.
[10.1021/jm201310y](https://doi.org/10.1021/jm201310y), PMID 22224594. First author's affiliation:
Evotec (UK) Ltd., Abingdon. **[E]**

Our records reach it through five identifiers for the same work — ChEMBL document CHEMBL2086255,
PMID 22224594, and PubChem assays AID 683883/683885/683886/683887 — which is why the dossier counts
source records separately from measurements.

| AID | what it measures | accession | our target key |
|---|---|---|---|
| 683883 | Inhibition of human recombinant **TG2** by fluorescent transamidation assay | P21980 | `tgm2` |
| 683885 | Inhibition of human recombinant **TG1** by fluorescent transamidation assay | P22735 | `tgm1` |
| 683886 | Inhibition of **thrombin-activated human TG3** by fluorescent transamidation assay | Q08188 | `tgm3` |
| 683887 | Inhibition of **thrombin-activated human F13a** by fluorescent transamidation assay | P00488 | `f13a1` |
| 683893 | Inhibition of human recombinant **TG6** by fluorescent transamidation assay | O95932 | `tgm6` |
| 683895 | Inhibition of human **TG2 in HEK cells** by fluorescent transamidation assay | P21980 | `tgm2`, cell-based |
| 683896 | Ratio of the HEK-cell IC50 to the recombinant IC50 | P21980 | — |

**Two conditions worth naming.** FXIII-A and TG3 are **thrombin-activated** before assay, which
[`experimental_plan.md`](experimental_plan.md) §4 already flags as an extra step and a common source
of inter-laboratory variation — so the FXIII-A folds above rest on an activation step whose
efficiency we cannot check. And the quantitative substrate concentrations, buffer, pre-incubation
time and enzyme lot are **not in our records**: the assay *names* are, the protocol is in the paper
and we have not extracted it. Any replication must read the primary paper for them, not this table.

**One provenance defect, found and reported rather than cleaned.** Compound 1 carries a second TG2
record, **AID 1922388, "Inhibition of TG2 (unknown origin)"**, also 10 nM, from a different
document (CHEMBL5223149, PMID 36490325). Its assay name does not state the species. It agrees with
the primary value, so it corroborates rather than conflicts — but it is counted as a separate
record and not merged into the human TG2 figure.

---

## 4. Practical feasibility

### 4.1 Commercial availability: **not established, and probably unfavourable [U]**

We checked PubChem's vendor data for all six CIDs through its API. The result is thin and is
reported as thin:

| n | CID | Chemical Vendors section | our reading |
|---|---|---|---|
| 1 | 51039927 | **present**, but returned only as a boolean flag with no retrievable list or count | at least one vendor plausibly exists; **unverified**, and no vendor named |
| 2–6 | 56954414, 56954306, 56954218, 56953736, 56954307 | **absent** (HTTP 404 on the heading) | most likely no catalogued supplier; **we did not write "0"**, because an absent section and a zero count are not the same observation |

**No vendor was contacted and no catalogue was priced.** The honest summary: **compound 1 may be
purchasable, compounds 2–6 most likely require custom synthesis, and none of this is a quotation.**

**[I] Synthesis looks tractable, which matters more than the catalogue.** All six are the same two-
step assembly from commercial pieces — sulfonyl chloride plus piperazine, then acylation of the
distal nitrogen (compound 6 needs no acylation step at all: Boc-piperazine is a bulk reagent) —
with the acrylamide installed on the aniline or aminopyrimidine. This is the series' own logic, and
[`experimental_plan.md`](experimental_plan.md) §6 already set "synthesizable in ≤ 3 steps from
catalogue material" as an eligibility rule. That rule appears to be satisfied. **We are not
chemists and this is a desk judgement, not a route.**

### 4.2 Publication and patent status

**Publication: all six are published, in the 2012 paper above. [E]** There is nothing novel to
disclose and no priority to protect, which removes one class of problem and creates another: these
compounds are 14 years old and were optimised for a *different* disease with the *opposite*
exposure requirement.

**Patents: one probable same-programme application, claims unverified. [U]** PubChem's patent
section was not retrievable for any of the six (HTTP 400 on the heading for all six, including on
retry), so we have **no per-compound patent count**. A literature search turned up
**WO 2011/060321, "Transglutaminase TG2 inhibitors, pharmaceutical compositions, and methods of use
thereof"**, with inventors (Dominguez, Wityak, Prime, Courtney, Yarnold, Brookfield, Marston,
Macdonald) overlapping the paper's authors heavily, first publication date 2010-11-12.

**We did not read its claims.** So: a published PCT application from the same programme probably
exists and probably covers this chemotype, we have not confirmed that it does, we found no granted
patent, and one narrow search is not evidence that none exists. **Anyone acting on this shortlist
needs a real freedom-to-operate opinion, and this document is not one.** Note also that a 2010
priority date would put the basic family at or past its 20-year term in 2030, which is a fact about
calendars and not legal advice.

This is a different patent from the **WO 2025/008627** compounds recovered in
[`patent_structure_recovery_2026-11-25.md`](patent_structure_recovery_2026-11-25.md). Those are
topology A and **none of the six is among them** (`in_patent_set = False` for all six), so the
held-out patent set stays held out.

### 4.3 Costs: estimates only, no quotation obtained

**Not one figure below is a quotation.** No vendor, CRO or laboratory was contacted — the task
explicitly forbade it, and [`experimental_plan.md`](experimental_plan.md) §6b declined to give cost
figures at all on the grounds that "a number invented here would later be quoted as if it had been
researched." That concern is right, so every number here is marked, bracketed wide, and labelled
with what it is an estimate *of*.

**[I, estimate — not a quotation]** Order-of-magnitude ranges for planning conversations only:

| item | basis of the estimate | range |
|---|---|---|
| compound 1, if catalogued | typical screening-compound pricing, 5–10 mg | $150 – $600 |
| compounds 2–6, custom synthesis | 5 contract compounds, 2–3 steps, 10–25 mg, ≥ 95% purity with LC-MS and NMR | $800 – $2,500 **each** |
| **compound acquisition, total** | | **$4,000 – $13,000** |
| ZED1227 as reference compound | catalogued by research-chemical suppliers | $200 – $900 |
| tier 1 — TG2 IC50, 7 compounds, dose–response in duplicate | academic collaboration with enzymes in hand: reagents and bench time only | $1,500 – $5,000 |
| tier 2 — FXIII-A/TGM1/TGM3 counter-screen, 7 compounds | three activated enzymes are the cost driver, not the compounds | $4,000 – $12,000 |
| tier 3 — solubility (3 pH), SGF/SIF and pH 7.4 stability | standard CRO ADME panel, 7 compounds | $3,000 – $9,000 |
| tier 4 — bidirectional Caco-2, 7 compounds | the single most expensive assay in the plan | $6,000 – $18,000 |
| tier 5 — cytotoxicity (2 lines) and GSH reactivity | plate-based, cheap | $1,500 – $4,000 |
| **experimental total, all five tiers** | | **$16,000 – $48,000** |

**Spread of a factor of three is the honest width.** It turns on one question nobody has asked yet:
whether this runs in an academic group that already has the enzymes — the route
[`experimental_plan.md`](experimental_plan.md) §6b recommends — or at a CRO. The low end assumes the
former for tiers 1–2 and the latter for 3–4. **Anyone using these numbers for a budget must replace
them with quotations.**

---

## 5. If the budget is limited: what to buy first

The order is set by what would change a decision, not by cost. §4 of
[`validation_plan_2026-11-26.md`](validation_plan_2026-11-26.md) carries the full staging and the
stop rules; the one-line version:

1. **Solubility of compounds 2 and 6 at pH 1.2, 6.5 and 7.4.** It is the cheapest assay in the
   plan, the project has **zero** solubility measurements on **any** molecule
   ([`adme_analysis.md`](adme_analysis.md) §3.1), and ZED1227's own profile is a 489-fold
   solubility swing between gastric and plasma pH. If compound 6 at cLogP 0.84 is not soluble, the
   polarity argument that put it on the list dies for about a tenth of the plan's cost.
2. **TG2 IC50 confirmation on compounds 1, 2 and 6, with ZED1227 on the same plate.** Everything
   downstream assumes a 14-year-old single measurement replicates.
3. **FXIII-A counter-screen on the same three.** This is now a *replication*, not a discovery — the
   18.0× / 178.6× / 126.9× spread in §2.4 is the prediction being tested.
4. **Stability in SGF, SIF and pH 7.4.** Compound 6's carbamate and every compound's acrylamide are
   both reasons this could fail, and it is cheap.
5. **Caco-2.** Last, despite being the question the project most wants answered, because it is the
   most expensive and is uninterpretable if 1–4 have not held.

Everything on compounds 3, 4 and 5 is deferrable. Compound 4 should not be ordered at all until its
ring-fusion stereochemistry (§2.3) is resolved.

---

## 6. What this shortlist is, in one paragraph

Six published compounds from one 2012 Huntington's-disease paper, re-identified and re-read from
public data, each with a measured human TG2 IC50 between 10 and 26 nM and — contrary to what this
project believed yesterday — a measured, assay-matched selectivity panel against FXIII-A, TGM1 and
TGM3 from the same paper. Two of them, the 14 nM pyrimidine and the 26 nM Boc-pyrimidine, combine
that potency with computed polarity moving toward the clinical compound's, and the pyrimidine's
178.6-fold FXIII-A selectivity is the strongest in the set — **though still well short of
ZED1227's published > 900×, and on a cross-assay comparison at that** (§2.6). **No model ranked
them**: Stage D4
established that nothing we have ranks a novel inhibitor, and these six were chosen by reading
measured SAR. **No exposure property of any of them has ever been measured**, which is the axis a
celiac drug is decided on. They are a defensible list of compounds to put on a bench, and nothing
more than that.
