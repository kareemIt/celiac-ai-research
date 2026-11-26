# The discovery phase, start to finish: what was built, what failed, and what is on the list

Date: 2026-11-26. Status: **final computational deliverable of the discovery phase.** CPU only. No
GPU training, no screening, no docking, no compounds ordered, no laboratory contacted. The reserved
prospective Ki set was not consumed. Nothing pushed.

This is the report for the whole discovery phase (stages D1–D4 plus path C), written to be read on
its own. The stage documents it summarises remain the primary record and are linked at each turn.

---

## 0. The claims this report does and does not make

**Three things stay distinct throughout**, as every document in this project has insisted:
computational prediction is a number from a model; biochemical inhibition is a measured IC50
against purified enzyme; a celiac treatment requires cellular activity, oral exposure, gut
delivery, chronic safety and a clinical endpoint. **Nothing in this project approaches the third.**

**What this report claims.** A dataset was expanded and reconciled under one identity rule. 25 of
28 unresolved patent structures were recovered from drawings, and all 30 of that patent's
IC50-bearing compounds now have a structure. General-purpose models were tested on the one dataset
they had never seen and **failed**. An applicability-domain gate that was supposed to rescue them
made things **worse**. One measured series was read directly, its SAR extracted, and six published
compounds identified with potency, selectivity and physicochemical properties attached. A
laboratory plan exists for testing them.

**What this report does not claim, and what no reading of it supports.**

- **We did not discover a novel TG2 inhibitor.** All six shortlisted compounds were published in
  2012. Every attempt to rank a genuinely novel inhibitor failed (§4).
- **We did not demonstrate gut restriction** for any compound. No solubility, permeability or
  stability measurement exists for any of the six. The project holds **zero** solubility
  measurements on **zero** molecules.
- **We did not develop a treatment for celiac disease**, or anything on the path to one that has
  been tested in a cell, a tissue or an organism.
- No model in this project ranked the shortlist. The shortlist came from reading measured data.

---

## 1. Dataset expansion (stages D1 and D2)

### 1.1 What was found, and the retrieval lesson underneath it

The evaluation phase closed on a 720-molecule human TG2 set. Stage D1
([`discovery_feasibility_2026-11-25.md`](discovery_feasibility_2026-11-25.md)) asked what new
experimental data exists and found **304 new human TG2 molecules, 190 of them quantitatively
labelled** — almost all from BindingDB and from measurement types the evaluation pipeline had
excluded. **ChEMBL had no new human TG2 records at all.** The expansion was not in a new database;
it was in measurement types and sources our own loader had never admitted.

Stage D2 ([`discovery_stage_d2_2026-11-25.md`](discovery_stage_d2_2026-11-25.md)) reconciled it:
**843 structures, 803 constitutions, 337 new**, with every count recomputed under one identity rule
by `scripts/reconcile_discovery_counts.py` because the stage had produced three different "new
molecule" totals under three different rules. Stage D3 built the master table on the union:
**1,057 structures**, 722 with an IC50 label, 233 with a Ki.

**This pattern recurred four times and is the most transferable finding in the project.** Each time,
a negative result turned out to be a property of our own retrieval rather than of the literature:

1. **ADME data "did not exist."** Our files were pulled *by target*, so they held enzyme inhibition
   only; ChEMBL files ADME *by molecule*. Asking molecule-by-molecule returned **380 measured ADME
   values on 113 molecules** ([`adme_analysis.md`](adme_analysis.md) §0, which withdraws the earlier
   claim).
2. **New TG2 data "did not exist."** It did, in measurement types the loader excluded (Stage D1).
3. **Kinetic data looked abundant** until reservation removed 94% of it (§5 below).
4. **The shortlist "had no selectivity data."** It had a full assay-matched panel, in a table we had
   not queried ([`candidate_shortlist_2026-11-26.md`](candidate_shortlist_2026-11-26.md) §1, which
   withdraws that claim). **This one was found on the last day of the phase**, which is the
   uncomfortable part: there is no reason to think the fourth was the last.

### 1.2 Data defects found and fixed, not cleaned away

Each of these would have silently corrupted a result, and each now has a test:

- **`K_unspecified` is not one endpoint.** Its rows carry both `/min` and `10³/M/min` — a
  first-order and a second-order constant filed under one name. Split by unit, never modelled as
  given.
- **k_inact/K_I is reported in `/M/s` and `10³/M/min`**, which differ by a factor of **60**. Pooling
  them would have been a 1.8 log error.
- **13% of our TG2 rows sit in a ChEMBL assay described as Factor XIII-A.** Audited and found to be
  a **metadata** defect, not wrong-protein data; no row or label was changed
  ([`fxiiia_annotation_2026-11-12.md`](fxiiia_annotation_2026-11-12.md)).
- **Replicates must be aggregated in log space** (median pIC50), not as a median of raw IC50. The
  two disagree for 19 of 147 molecules by up to 0.65 log, and 7 change sign
  ([`experimental_plan.md`](experimental_plan.md) §0).
- **512 of 843 structures share a constitution with another**, so stereochemistry is an identity
  question and not a detail; folds group on the constitution
  ([`audit_stereo_duplicates.py`](../scripts/audit_stereo_duplicates.py)).

---

## 2. Molecular structure recovery from patent drawings

[`patent_structure_recovery_2026-11-25.md`](patent_structure_recovery_2026-11-25.md) and
[`discovery_decision_2026-11-26.md`](discovery_decision_2026-11-26.md) §1.

**All 30 Table 23 compounds of WO 2025/008627 with a measured TG2 IC50 now have a structure**;
31 structures were admitted in total. 25 of the 28 previously unresolved ones were recovered from
their drawings by optical chemical structure recognition, run in its own isolated interpreter.

| | count |
|---|---|
| independently corroborated — drawing **and** the patent's own systematic name agree | **3** (Ex-12, Ex-17, Ex-31) |
| recovered by recognition alone | 27 |
| recovered by human reading after recognition failed validation | 1 (Ex-32) |
| resolved from a name only | 1 (Ex-1) |
| stereochemistry | 30 achiral, 1 fully specified — **nothing invented** |

**The guards earned their place.** Ex-32's drawing labels two terminal deuteriums `D`; the
recogniser read one as iodine and returned a structure whose [M+H]⁺ was 535.0 against a reported
410.2 — a 125 Da miss. The mass check rejected it, the structure was then read by hand, and it is
recorded as `structure_source = "human reading (DECIMER output failed validation)"` rather than
credited to the model.

**The patent is preserved as a held-out dataset** and is not merged into training
(`results/patent_ocsr_recovered.csv`). None of the six shortlisted compounds is in it.

---

## 3. General-purpose model failures

This is the centre of the discovery phase's negative result, and it was measured three ways.

### 3.1 Under an honest protocol, no model can pick a candidate

Stage D3 ([`discovery_stage_d3_2026-11-25.md`](discovery_stage_d3_2026-11-25.md)), criteria fixed in
writing before any model was fitted ([`discovery_d3_prespec_2026-11-25.md`](discovery_d3_prespec_2026-11-25.md)):

> Under publication-held-out evaluation, **no model's top-10 precision is distinguishable from
> picking at random.**

The best model, random forest on atom-pair fingerprints, reaches **AUROC 0.709 [0.616, 0.812]**
publication-held-out. The *same models, same molecules, same features* reach **AUROC 0.89 and
P@10 1.00** under a scaffold split. That gap — 0.89 against 0.62–0.71 — is not a measurement of the
models. It is a measurement of how much a scaffold split flatters, because a scaffold split leaves
analogues of the test compounds in training and a publication split does not. **This is the
evaluation phase's central finding reproduced inside the discovery phase, on new data.**

### 3.2 On the one dataset the models had never seen, they failed

The recovered patent is the only genuinely independent test this project has ever had: a new
disclosure, a different assay family, zero overlap with training (asserted, not assumed), with
models fitted at fixed hyperparameters and seed **before any patent value was read**
([`discovery_decision_2026-11-26.md`](discovery_decision_2026-11-26.md) §2).

| model | Spearman | top-3 recovery | close-analogue pairs ordered correctly |
|---|---|---|---|
| random forest | 0.070 | **0.000** | 70/167 = **0.419** (below a coin) |
| XGBoost | 0.126 | **0.000** | 79/167 = 0.473 (indistinguishable from a coin) |
| nearest-neighbour | 0.309 | 0.667 | 2/4 — **163 pairs tied, no opinion at all** |

The random-ranking null over 10,000 permutations is Spearman ∈ [−0.359, +0.358]. **Every model sits
inside it.** Neither learned model placed any of the three most potent compounds in its own top
three.

**The clearest single statement of the problem is an activity cliff.** Ex-3 and Ex-4 are
regioisomers — same formula C18H23N5O5S, Tanimoto 0.776 — measured at 139 nM and 12 nM, a 1.06 log
cliff. The random forest predicted a difference of **+0.025 log: 2.3% of the real cliff**, direction
right and magnitude absent. XGBoost got the direction wrong. The nearest-neighbour baseline tied
them. **The models cannot see the structural difference that costs an order of magnitude in
potency, which is exactly the difference lead optimisation exists to find.**

Two methodological corrections were made here rather than glossed: an earlier version scored
nearest-neighbour's 163 ties as wrong answers and reported 0.012 accuracy, which slandered a
predictor that simply had no opinion; and binary AUROC and enrichment were **not** computed on the
patent set at all, because all 30 compounds are below the 1 µM cut, so the set is single-class and
random selection is already perfect. Both are pinned by tests.

### 3.3 Everything else we could test also failed

[`discovery_decision_2026-11-26.md`](discovery_decision_2026-11-26.md) §5, each strategy judged
against our own data:

| strategy | the deciding statistic | supported? |
|---|---|---|
| ligand-based similarity | held-out Spearman **−0.172 [−0.362, +0.018]** | **no** |
| matched molecular pairs | 6,281 same-assay pairs, but only **6** transformations seen 3+ times | **no** |
| **experimental SAR series** | 267 structures (40.7%) in 18 readable series | **yes** |
| pharmacophore | 4 scaffolds with 5+ potent members | marginal |
| covalent docking | no protein structure in the repository | not from data |
| transfer learning | the fine-tuned LLM arm already found no advantage | **no** |

**Ligand-based similarity is the trap worth remembering.** In-sample, similarity to a potent anchor
correlates with potency at Spearman **−0.670** (p = 9×10⁻⁸⁷) — overwhelming. Held out across
publications it is **−0.172 with an interval spanning zero**. The in-sample figure is inflated about
fourfold by analogue series: potent compounds arrive in clusters, so a potent molecule sits near
other potent molecules by construction. **That measures how our dataset was built, not whether
similarity finds anything new**, and a test now guards against the −0.670 appearing in a results
table.

---

## 4. Applicability-domain limitations

The obvious rescue for §3 is to restrict predictions to chemistry the model understands. **It was
tested and it does not work.**

Over 702 held-out molecule predictions across 17 publication folds
([`discovery_decision_2026-11-26.md`](discovery_decision_2026-11-26.md) §3):

| stratum | coverage | AUROC | base rate | enrichment |
|---|---|---|---|---|
| everything | 100% | 0.709 | 0.472 | 1.403 |
| similarity ≥ 0.6 | 22.9% | 0.792 | 0.707 | 1.837 |
| low prediction spread | 50.0% | 0.667 | 0.497 | 1.221 |
| **both gates together** | **14.7%** | **0.613** | **0.842** | **1.113** |

**The joint gate is worse than either axis alone and worse than no gate at all** — AUROC 0.613
against 0.709, enrichment 1.113 against 1.403, for 14.7% of the coverage.

**The mechanism is the thing to carry forward.** The forest is confident exactly where the chemical
neighbourhood is homogeneous, and there the base rate is **0.842** — almost everything is already
potent, so there is nothing left to rank. **Low uncertainty selects regions where being right is
easy and being informative is impossible.** That is why `spread ≤ median` ranks *worse* (0.667) than
`spread > median` (0.717) even though spread genuinely tracks error (ρ = +0.431 [+0.160, +0.678]).

Two further limits, stated because they bound what the gate could ever have been worth. The 0.6
threshold was **selected on these same results** in Stage D3 §7.1, so this analysis is exploratory
by construction — data that chose a threshold cannot validate it; the threshold was at least held
fixed rather than re-tuned. And the independent check disagrees with the gate anyway: **11 of the 30
patent compounds fall inside similarity ≥ 0.6** and nothing ranked better than random on them.

Separately, the evaluation phase established that **below ~0.4 Tanimoto every model ranks at chance
on TG2** — and that this floor is dataset-specific, since it does not appear on CDK2 or MAO-B.

---

## 5. The reserved Ki set, and the option it closed

[`discovery_ki_decision_2026-11-25.md`](discovery_ki_decision_2026-11-25.md). Option A — keep the
reserved prospective set protected — was approved, and **it has been honoured in every stage since,
including this one.** The audit is worth recording because the two requests turned out to conflict:

- The reserved set is 188 structures over **178 constitutions**, and **142 of those 178 also carry a
  kinact or a rate ratio**. Protecting the set therefore excludes them from any kinetic model.
- After unit normalisation, assay separation and that exclusion, **no kinetic endpoint clears three
  publication folds of five or more structures** — at most 34 structures from 3 references.
  Reservation removed **248 of 265 usable kinact rows: 94%**.
- **An IC50 model is safe**: zero reserved Ki constitutions appear among the IC50 structures. That
  is not luck — the Ki data comes from the covalent-kinetics literature, which reports compounds the
  IC50 literature does not cover.

So the choice was genuinely exclusive: **either the reserved prospective set stays protected, or
there is a covalent-kinetic modelling programme.** Option A was chosen, kinetic modelling is closed,
and the Ki data remains frozen and unread. Characterised without being consumed: Ki has 233
structures spanning **4.26 log units**, a better-shaped regression target than IC50 — if it is ever
released, regression on the frozen protocol is the right form.

---

## 6. Within-series SAR: the one regime that worked

[`series_sar_shortlist_2026-11-26.md`](series_sar_shortlist_2026-11-26.md).

**The series had to be defined correctly first, and initially it was not.** The sulfonylpiperazine
acrylamides are two topologies that share a chemotype and nothing else that matters: **topology A**,
acrylamide on a glycinamide, which is the patent's topology and of which we hold **one** measured
example; and **topology B**, acrylamide on an aniline, of which we hold **57**. A model trained on
the whole chemotype predicts the patent at Spearman **−0.108**, *worse* than the whole-dataset
model. **The patent was never a hard case within a series we know; it is a topology we have one
example of.** ZED1227 is a third chemotype again.

So the work was confined to topology B: **56 compounds, one assay family, 1.00–4.88 log₁₀ nM,
17 distinct scaffolds, 35 distinct R groups.**

**Inside it, interpolation works**: leave-one-compound-out **Spearman +0.723 (p = 3×10⁻¹⁰), RMSE
0.591 log, 89.3% of predictions within 1 log.** That is the one regime this project has evidence
for — and it must be read with Stage D3's discount applied, because **55 of the 56 members come from
a single reference** and there is no second publication to hold out.

**What the SAR says.** The R group on the distal piperazine nitrogen is the whole story, and the
trend is bulk rather than greasiness: fused bicyclics and adamantane beat monocyclics, and the best
is the most rigid and most three-dimensional. The aromatic ring is worth about 1.5× in potency, and
that is the useful part — with the same adamantoyl group, benzene gives 10 nM at cLogP 2.86 while
pyrimidine gives 14 nM at cLogP **1.65** and 26 Å² more polar surface.

**Potency here is not *strongly* bought with lipophilicity** — which is a weaker statement than the
one this project made first, and the weaker statement is the correct one. It was checked because the
opposite would have meant optimising potency works against gut restriction. Within the 56 members:

| property | Spearman vs log IC50 | p | 95% CI (10,000 bootstrap resamples) |
|---|---|---|---|
| cLogP | **+0.174** | 0.199 | **[−0.075, +0.391]** |
| molecular weight | −0.093 | 0.494 | [−0.348, +0.164] |
| TPSA | +0.083 | 0.542 | [−0.202, +0.372] |

**A non-significant correlation does not establish independence, and an earlier draft of this
report said it did.** With n = 56 the cLogP interval runs to **+0.391**, so the data is consistent
with anything from a weak negative relationship to a **moderate positive** one — and at the upper
bound cLogP would still account for at most ~13% of the rank variance. What is genuinely excluded is
a *strong* lipophilicity dependence; what is not excluded is a moderate one. Two further caveats:
the point estimate's sign is the *favourable* direction (positive ρ against log IC50 means higher
cLogP goes with **weaker** potency), and all of this is within one publication, so it is a statement
about 56 analogues from one laboratory and not about the chemotype.

The claim that does **not** depend on a correlation is the one worth carrying forward, because it is
a direct observation: with the same adamantoyl R group, the pyrimidine ring gives **14 nM at cLogP
1.65** while benzene gives 10 nM at 2.86, and the Boc/pyrimidine gives 26 nM at **0.84**. **Potent
compounds in this series demonstrably exist at low cLogP.** That is the favourable fact for a
gut-restricted drug, and it survives regardless of what the correlation is.

**The series is saturated at the top — within the space that was enumerated, which is narrow.** The
claim has a precise scope and it is smaller than "this series is exhausted":

- It covers **exactly 34** untested (scaffold, R) combinations: those in which **both** halves are
  separately measured in topology B. None is predicted to beat the 10 nM already in hand.
- It therefore says nothing about **new** scaffolds or **new** R groups, about any part of topology
  A, about ZED1227's chemotype, or about any modification outside the two positions this
  decomposition varies (the warhead, the sulfonamide linker, the piperazine itself).
- And "none is predicted to beat it" is a **model** statement, from a model validated only by
  leave-one-compound-out inside a single publication — the most optimistic estimate available.

So the defensible version is: **the recombination space of already-measured parts is exhausted at
the top.** The best R group has already been measured on all three productive rings, and every
remaining gap pairs a weaker R with a ring change worth about 1.5×. Enumerating more of *that* space
would be activity rather than discovery — which is why the deliverable is the measured SAR and six
measured compounds rather than a list of proposals. It is not a claim that the chemotype cannot be
improved.

**Two construction bugs were caught before anything was proposed**, both by the same round-trip
check — rebuild every measured member from its own parts, refuse to propose if any fails:

1. A SMILES template attached substituents **ortho** rather than para. It rebuilt **0 of 57**
   members. An ortho isomer has the same formula and the same mass as the para compound, so **no
   formula or mass check anywhere in this project would have caught it.**
2. The scaffold position was defined as the six bare ring atoms, which silently dropped ring
   substituents: benzene, 2-fluorobenzene and 3-chlorobenzene all became `c1ccccc1`. That collapsed
   17 real scaffolds to 3 and made the Boc group appear to have 14 measurements spanning 2.4 log at
   one position — three different rings filed under one name, presented as a structure–activity
   relationship.

After both fixes, **56 of 56 members rebuild exactly**, and `tests/test_series_shortlist.py` pins
it.

---

## 7. The final six-compound shortlist

Full identities, SMILES, InChIKeys, references, assay conditions and feasibility are in
[`candidate_shortlist_2026-11-26.md`](candidate_shortlist_2026-11-26.md). The summary:

| n | TG2 IC50 **[E]** | FXIII-A fold **[E]** | cLogP **[I]** | TPSA **[I]** | role |
|---|---|---|---|---|---|
| 1 | 10 nM | 18× | 2.86 | 86.8 | structural comparator (benzene) |
| 2 | **14 nM** | **179×** | **1.65** | **112.6** | **primary candidate** (pyrimidine) |
| 3 | 15 nM | 147× | 2.26 | 99.7 | ring-series member (pyridine) |
| 4 | 20 nM | 14× | 2.75 | 90.0 | R-group comparator |
| 5 | 25 nM | 14× | 2.03 | 82.6 | low-MW comparator |
| 6 | **26 nM** | **127×** | **0.84** | **121.8** | **primary candidate** (Boc/pyrimidine) |

**Every one of these compounds was published in 2012.** They are
[Prime et al., *J Med Chem* **55**(3):1021–1046](https://doi.org/10.1021/jm201310y), a Huntington's
disease programme from Evotec (UK) Ltd. **They are previously published inhibitors, not newly
discovered compounds**, and §8 draws that line explicitly.

### 7.1 The evidence behind each

Potencies and selectivity folds are **measured** — one experiment each, re-deposited three times in
ChEMBL, BindingDB and PubChem, which is why a column counting rows once read "3 replicates" and now
does not. All of it comes from one publication and one assay technology
(`fluor_transamidation`), which is the only reason the folds mean anything:
[`covalent.md`](covalent.md) measured a **0.50 log inter-laboratory offset**, larger than most
differences here, so **no cross-publication ratio is computed anywhere in this project**.

Beyond potency and selectivity: **two of the six** — compounds 1 and 5 — have a **cell-based** TG2
IC50, at 770 nM and 990 nM, a **77×** and **40×** drop-off from the enzyme assay respectively.
Neither of the two primary candidates has one. Compound 1 also has a mouse TG2 IC50 of 16 nM.
**Five of six have a TGM3 value**, four of them censored at `> 80,000 nM`; compound 6's is absent
because it was not in that assay's rows, not because it was measured and found high.

All physicochemical values are **computed**, not measured. **No exposure property of any of the six
has ever been measured.**

### 7.2 The ordering, and the judgement in it

**Compound 2, the 14 nM pyrimidine, is the best-supported starting point**: near-best potency,
the best FXIII-A selectivity in the set at 179×, and the second-lowest cLogP. **Compound 6, the
26 nM Boc/pyrimidine, is the better starting point if exposure dominates** — cLogP 0.84, TPSA 122,
and 127× over FXIII-A — with the caveat that its *tert*-butyl carbamate is an obvious acid-labile
group and gastric stability is untested.

**Compound 1, the 10 nM benzene compound, is a comparator and not a candidate.** It is the most
potent thing measured and sits in the **low**-selectivity group at 18.0× over FXIII-A. It is
**not** the least selective of the six — compounds 5 (13.6×) and 4 (14.0×) are below it — and an
earlier draft of this report said it was. The correct statement is that the set splits into a low
group (compounds 1, 4, 5 at 13.6–18.0×) and a high group (compounds 2, 3, 6 at 126.9–178.6×), and
**the most potent compound is in the low group**: potency and FXIII-A selectivity are not aligned
in this series. An earlier document recommended the pyrimidine over compound 1 on polarity grounds
alone; the selectivity data recovered on 2026-11-26 supports that recommendation for a reason its
author did not have.

**None of this makes the shortlist competitive with the clinical compound on selectivity.**
ZED1227's published FXIII-A figure is **> 900×** against a best-of-six of 178.6×, and it is more
selective than all six against TGM1 as well. The claim appearing elsewhere in this project that
"our compounds beat ZED1227 on both potency and selectivity" is true of *other* molecules in our
dataset — the lysine-based Huntington's series, one at 2,500× — and **is not true of these six**.
Even the potency comparison (10–26 nM against 53 nM) is cross-assay and sits inside the 0.50 log
inter-laboratory offset [`covalent.md`](covalent.md) measured, so it should not be leaned on.
[`candidate_shortlist_2026-11-26.md`](candidate_shortlist_2026-11-26.md) §2.6 sets the full
comparison out.

**That ordering is a judgement about the therapeutic objective, not a model output**, and it is
stated so it can be argued with.

---

## 8. Previously published compounds against anything we found

Stated as plainly as it can be, because this is the distinction most easily lost in a summary.

| | |
|---|---|
| **Previously published inhibitors** | **All six shortlisted compounds** (Prime et al. 2012). **ZED1227** — the clinical compound, which was already in our training data. The **31 WO 2025/008627 patent structures**, which are published disclosures whose *structures* we recovered from drawings; recovering a structure from a drawing is a data-extraction result, not a discovery. |
| **Newly discovered compounds** | **None.** |
| **What is genuinely new here** | The reconciled dataset and its identity rule. The patent structure recovery and its validation guards. The measured, assay-matched cross-target panel assembled for these six. The within-series SAR, including the direct observation that potent compounds in topology B exist at low cLogP (§6 — *not* a claim that potency is independent of lipophilicity, which the data cannot support). And four documented negative results: publication-held-out models cannot pick a candidate, they fail on a truly held-out patent, the applicability-domain gate makes things worse, and similarity-based selection is an artefact of how the dataset was built. |

**The 34 untested (scaffold, R) combinations in `results/series_shortlist.csv` are proposals, not
discoveries, and none is predicted to beat a compound already in hand.** They are published as a
record of the gaps.

---

## 9. Remaining scientific uncertainties

1. **The exposure axis is unmeasured and is the one that decides the therapy.** No solubility
   measurement exists on any molecule in this project; permeability rests on 37 molecules across 9
   publications, where a descriptor difference and a publication difference cannot be told apart.
   cLogP and TPSA are used as **proxies** for gut restriction and are not a substitute for a
   permeability experiment.
2. **One publication, one assay.** 55 of 56 series members come from one reference, so the +0.723
   interpolation figure has no across-publication check, and the whole shortlist inherits one
   laboratory's calibration. The six potencies are each a single 14-year-old experiment.
3. **The selectivity panel rests on an activation step we cannot check.** FXIII-A and TGM3 are
   thrombin-activated before assay — a known source of inter-laboratory variation.
4. **A low Papp would not establish gut restriction**, and a high one would not establish
   absorption: one of our own compounds has high passive permeability *and* an MDR1 efflux ratio of
   118.
5. **Covalent liability is unquantified for these six.** They are acrylamide Michael acceptors, a
   chemotype with genuine promiscuity concerns for chronic dosing, and no k_inact/K_I or glutathione
   half-life is available for any of them.
6. **Compound 4's stereochemistry is unresolved** — the octahydroisoquinoline ring fusion is a real
   *cis*/*trans* ambiguity the deposited structure does not settle.
7. **Freedom to operate is unknown.** A same-programme PCT application (WO 2011/060321) probably
   exists and probably covers this chemotype; we did not read its claims, and one narrow search is
   not a freedom-to-operate opinion.
8. **The chemotype was optimised for the wrong disease.** This is a Huntington's series whose
   exposure goal was the opposite of a celiac drug's.
9. **Our retrieval has been the limiting factor four times** (§1.1), most recently on the final day
   of the phase. There is no reason to assume the fourth instance was the last.

---

## 10. The laboratory validation roadmap

[`validation_plan_2026-11-26.md`](validation_plan_2026-11-26.md) is the full plan. In outline: six
tiers over seven test articles (the six compounds plus **ZED1227 as a reference compound on every
plate**, which is feasible because its measured solubility, stability, Caco-2, GSH and cytotoxicity
values are published in one paper and so anchor five of the six tiers).

Tier 1 replicates the TG2 potency in the same assay family. Tier 2 replicates the FXIII-A, TGM1 and
TGM3 panel in parallel with it, sharing a baseline. Tier 3 measures aqueous solubility at pH 1.2,
6.5 and 7.4 — the project's first solubility measurements of any kind. Tier 4 is **bidirectional**
Caco-2, non-negotiably bidirectional. Tier 5 is stability in simulated gastric and intestinal fluid
and at pH 7.4, under Büchold et al.'s exact conditions. Tier 6 is cytotoxicity on two lines plus
glutathione half-life and a cysteine-enzyme counter-screen.

**If the budget is limited**, the order is solubility and TG2 potency on compounds 1, 2 and 6
first (the cheapest tiers, and the two facts everything else depends on), then FXIII-A and
stability on the same three, then Caco-2 on whatever survives, then everything else. Caco-2 is
deliberately last despite being the question the project most wants answered: it is the most
expensive assay and it is uninterpretable on a compound whose potency has not replicated or which
does not dissolve.

**Estimated cost, with no quotation obtained from anyone: $4,000–$13,000 to acquire the compounds
and $16,000–$48,000 to run all six tiers.** Compound 1 may be purchasable; compounds 2–6 most
likely need custom synthesis, which looks tractable at two steps from catalogue material but is a
desk judgement and not a route. Every figure is an estimate and marked as one.

**This plan is separate from the preregistered 16-compound study** in
[`experimental_plan.md`](experimental_plan.md), which remains frozen, never run, and with its
criteria unchanged. That study puts a **model** on trial; this one puts **compounds** on trial. A
measurement from this plan can never score that study's predictions, and all six compounds here are
ineligible for it anyway, since its rule 2 requires compounds not previously measured.

---

## 11. What the discovery phase is, in one paragraph

It expanded a 720-molecule dataset to 1,057 reconciled structures, recovered 25 patent structures
from drawings with three independently corroborated and one caught wrong by a mass check, and then
established — on prespecified criteria, on a genuinely held-out patent, and against its own best
attempt at a rescue — that **no general-purpose model it could build can rank a novel TG2
inhibitor**. What it could do was read one measured series correctly, after fixing two construction
bugs that would have proposed the wrong molecules, and hand over six **previously published**
compounds with measured potency, measured assay-matched selectivity against three off-targets,
computed physicochemical properties, complete public identifiers, a staged laboratory plan, a
costed feasibility assessment and a list of what remains unknown. **No novel inhibitor was
discovered, no gut restriction was demonstrated, and no treatment for celiac disease was
developed.** The next useful information has to come from a bench.
