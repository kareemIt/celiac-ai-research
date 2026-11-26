# Which route to a candidate: the decision, and the evidence that settles it

Date: 2026-11-26. Status: **complete.** CPU only, no GPU training, no screening, no docking, the
reserved Ki set untouched, nothing pushed.

**Recommendation: path C — a hybrid pipeline built on experimentally measured structure–activity
relationships, with computation confined to within-series work.** Not path A: the one genuinely
independent test of ranking failed. Not path B: protecting the reserved Ki set, which was approved,
removes 94% of the covalent-kinetic data, so there is no kinetic model to build.

Reproduce:

```bash
python scripts/recover_patent_structures.py        # needs the isolated OCSR interpreter
python scripts/evaluate_patent_ranking.py
python scripts/validate_domain_lead.py
python scripts/assess_kinetic_endpoints.py
python scripts/compare_discovery_strategies.py
pytest tests/test_discovery_d4.py tests/test_patent_ocsr.py
```

---

## 1. Patent recovery, finished and reconciled

**All 30 Table 23 compounds now have a structure.** Nothing is left unresolved.

| | count |
|---|---|
| Table 23 compounds with a measured TG2 IC50 | 30 |
| **of those, now having a structure** | **30** |
| independently corroborated — drawing *and* the patent's own name agree | **3** (Ex-12, Ex-17, Ex-31) |
| newly recovered by recognition alone | **27** |
| newly recovered by human reading after recognition failed | **1** (Ex-32) |
| resolved from a name only, no drawing on a mapped page | 1 (Ex-1) |
| structures recovered that carry no IC50 | 2 (Ex-19, Ex-30) |
| admitted structures in total | 31 |

The positive control strengthened from 2/2 to **3/3 exact InChIKey matches**: Ex-12, Ex-17 and now
Ex-31, each reproduced exactly from its drawing against a structure OPSIN derived independently
from the patent's own systematic name.

**Recognition failed once, and the guards caught it.** Ex-32's drawing labels its two terminal
deuteriums `D`; DECIMER read one as iodine and returned a structure whose [M+H]⁺ is 535.0 against a
reported 410.2 — a 125 Da miss. The mass check rejected it. The structure was then read by hand
from the drawing, and it is recorded as `structure_source = "human reading (DECIMER output failed
validation)"` rather than credited to the model. It still had to pass every check: scaffold, mass
(410.146 against 410.2), and corroboration by the patent's own text, which states Ex-32 was made
from D-13 by the same route as Ex-31 and differs from it only by a methyl.

Stereochemistry held: **30 achiral, 1 fully specified** (Ex-19's alanine wedge, which the drawing
does depict). Nothing was invented.

**The patent is preserved as a separate held-out dataset** in
`results/patent_ocsr_recovered.csv` and `results/patent_ranking_predictions.csv`. It is not merged
into the master training set.

---

## 2. Quantitative ranking on the patent: the models fail

You were right that the experiment I proposed was invalid. **All 30 compounds have IC50 below the
1 µM cut** (8–751 nM), so the set is single class: binary AUROC is undefined and a binary
enrichment factor cannot beat random selection, because random selection is already perfect.
Neither was computed. `test_no_binary_metric_was_computed_on_the_all_active_patent_set` enforces it.

What the set does have is **1.97 log units of range**, which makes it a rank-ordering test. The
models were fitted on the 656-structure master IC50 set with every patent constitution excluded —
the exclusion is asserted and the overlap was zero, as it should be for new disclosures — with
fixed hyperparameters and seed, before any patent value was read.

| model | Spearman | Kendall τ | beats random? | top-3 recovery | top-5 | top-10 |
|---|---|---|---|---|---|---|
| random forest | 0.070 | 0.039 | **no** | **0.000** | 0.200 | 0.300 |
| XGBoost | 0.126 | 0.090 | **no** | **0.000** | 0.200 | 0.300 |
| nearest-neighbour baseline | 0.309 | 0.247 | **no** | 0.667 | 0.400 | 0.500 |

The random-ranking null over 10,000 permutations is Spearman ∈ [−0.359, +0.358]. **Every model sits
inside it.** Neither learned model placed a single one of the three most potent compounds in its own
top three; the no-learning nearest-neighbour baseline got two of three.

**Pairwise ordering of close analogues** (Tanimoto ≥ 0.6, measured gap ≥ 0.3 log, 167 pairs):

| model | decided pairs correct | |
|---|---|---|
| random forest | 70/167 = **0.419** | below a coin (0.500 ± 0.076) |
| XGBoost | 79/167 = **0.473** | indistinguishable from a coin |
| nearest-neighbour | 2/4 = 0.500 | **163 pairs tied — no opinion at all** |

That nearest-neighbour line is worth pausing on. On a congeneric series almost every compound has
the same nearest training neighbour, so the baseline predicts one value for nearly all of them. Its
apparently respectable Spearman of 0.309 comes from very coarse discrimination, not from insight.
An earlier version of this analysis scored those ties as wrong answers and reported 0.012 accuracy,
which slandered a predictor that simply had no opinion; ties are now reported separately, and
`test_a_tie_is_not_counted_as_a_wrong_answer` pins it.

**The activity cliff, Ex-3 against Ex-4.** Regioisomers, same formula C18H23N5O5S, Tanimoto 0.776,
measured 139 nM against 12 nM — a 1.06 log cliff.

| model | predicted difference | fraction of the real cliff |
|---|---|---|
| random forest | +0.025 log | **2.3%** — direction right, magnitude absent |
| XGBoost | −0.268 log | −25.2% — direction wrong |
| nearest-neighbour | 0.000 log | 0% — tied |

Calling the forest "correct" here would be generous to the point of dishonesty: it predicted the
two compounds as essentially identical and happened to err by a hair in the right direction. This
is the single clearest statement of the problem — **the models cannot see the structural difference
that costs an order of magnitude in potency**, which is exactly the difference lead optimisation
exists to find.

**Absolute errors**, reported with the caution you asked for: the patent uses biotin-cadaverine
ELISA over 90 minutes while the training set is overwhelmingly fluorescent transamidation. The
median offsets are +0.578 (RF) and +0.190 (XGB) log, and removing the median offset drops RF's RMSE
from 0.864 to 0.576. A systematic assay-family offset is expected and is not model error; the ranks
are what matter, and the ranks failed.

---

## 3. The applicability-domain lead does not survive

**This section is exploratory and cannot be otherwise.** The 0.6 atom-pair threshold was selected
using these same publication-held-out results in Stage D3 §7.1. Data that chose a threshold cannot
validate it. The threshold was held fixed, not re-tuned, so at least it is not optimised twice.

Over 702 held-out molecule predictions across 17 publication folds:

| stratum | molecules | coverage | AUROC | 95% interval | base rate | enrichment |
|---|---|---|---|---|---|---|
| everything | 702 | 100% | 0.709 | [0.616, 0.812] | 0.472 | 1.403 |
| similarity ≥ 0.6 | 161 | 22.9% | **0.792** | [0.674, 0.917] | 0.707 | 1.837 |
| similarity < 0.6 | 541 | 77.1% | 0.725 | [0.608, 0.849] | 0.382 | 1.728 |
| spread ≤ median | 351 | 50.0% | 0.667 | [0.497, 0.828] | 0.497 | 1.221 |
| spread > median | 351 | 50.0% | 0.717 | [0.610, 0.828] | 0.478 | 1.801 |
| **BOTH: sim ≥ 0.6 and spread ≤ median** | 103 | **14.7%** | **0.613** | [0.409, 0.829] | **0.842** | 1.113 |

**The joint gate is worse than either axis alone, and worse than no gate at all.** AUROC 0.613
against 0.709 ungated, enrichment 1.113 against 1.403, for 14.7% coverage.

The mechanism is the same trap Stage D3 found in another guise. The forest is confident exactly
where the chemical neighbourhood is homogeneous — and there the base rate is **0.842**, so almost
everything is already potent and there is nothing left to rank. Low uncertainty selects regions
where being right is easy and being informative is impossible. This is why `spread ≤ median` ranks
*worse* (0.667) than `spread > median` (0.717) despite spread genuinely tracking error
(ρ = +0.431 [+0.160, +0.678] per fold).

The two axes are nearly independent (Spearman +0.071), so they are measuring different things —
combining them still does not help.

And the independent check disagrees with the gate: **11 of the 30 patent compounds fall inside
similarity ≥ 0.6** (median 0.580), and on that set nothing ranked better than random. The gate is
described here, not validated.

---

## 4. The Ki and kinetic endpoints: option A forecloses option B

Option A is approved and honoured — **the reserved Ki set was not consumed, and nothing was trained
on Ki.** But investigating the kinetic endpoints turned up a conflict between the two requests that
has to be stated.

**142 of the 178 reserved Ki constitutions also carry a kinact or a rate ratio.** Protecting the
reserved set therefore means excluding those constitutions from any kinetic model. After unit
normalisation, assay separation and that exclusion:

| endpoint | assay family | structures left | references | log range | usable folds | viable? |
|---|---|---|---|---|---|---|
| kinact (min⁻¹) | colorimetric AL5 | **6** | 9 | 0.76 | 2 | no |
| kinact/KI (10³ M⁻¹min⁻¹) | colorimetric AL5 | **7** | 9 | 2.79 | 2 | no |
| kinact/KI | fluorescent transamidation | **34** | 3 | 2.11 | 2 | no |

**No kinetic endpoint clears three publication folds of five or more structures.** Reservation
alone removed 248 of 265 usable kinact rows — **94%**. The covalent-kinetics literature *is* the
reserved Ki data; they are the same compounds measured different ways.

So the choice is stark and it is yours: **either the reserved prospective set stays protected, or
there is a covalent-kinetic modelling programme. Not both.** You approved A, so this report treats
kinetic modelling as closed.

Two data-handling findings worth keeping regardless:

- **`K_unspecified` is not one endpoint.** Its rows carry both `/min` and `10³/M/min` — a
  first-order and a second-order constant filed under one name. It is split by unit, never modelled
  as given.
- **kinact/KI is reported in `/M/s` and `10³/M/min`**, which differ by a factor of 60. Pooling them
  would be a 1.8 log error. Conversion is explicit and
  `test_second_order_rate_units_are_converted_not_pooled` pins it.

**On option C**, characterised without being consumed: Ki has 233 structures with exact values
spanning **4.26 log units** (2.18–6.43) and a reference on every one — a genuinely better-shaped
regression target than IC50 in dynamic range, and far better than its degenerate 11-of-233 binary
split. If the reserved set is ever released, regression on the frozen protocol is the right form.
It remains frozen and unread.

---

## 5. What else could work, measured against our own data

| strategy | what our data offers | the deciding statistic | supported? |
|---|---|---|---|
| ligand-based similarity | 121 potent anchors over 66 scaffolds | held-out Spearman **−0.172 [−0.362, +0.018]** | **no** |
| matched molecular pairs | 6,281 same-assay pairs | only **6** transformations seen 3+ times | **no** |
| **experimental SAR series** | **267 structures (40.7%) in 18 readable series** | largest 48 members, 3.48 log spread | **yes** |
| pharmacophore | 23 potent compounds in shared-scaffold families | 4 scaffolds with 5+ potent members | marginal |
| structure-based covalent docking | no protein structure in repo | needs TG2 open form + covalent docking | not from data |
| transfer learning | 656 labelled structures | the Qwen attempt already found no advantage | **no** |

Two of these need comment.

**Ligand-based similarity looked like the answer and is not.** In-sample, the correlation between
similarity to a potent anchor and potency is Spearman **−0.670** (p = 9×10⁻⁸⁷) — overwhelming. Held
out across publications it is **−0.172, with an interval spanning zero**. The in-sample figure is
inflated roughly fourfold by analogue series: potent compounds arrive in clusters, so a potent
molecule sits near other potent molecules by construction. That measures how our dataset is built,
not whether similarity finds anything new. Quoting −0.670 would be the most misleading number in
this report, and a test now guards against the table carrying it.

**Matched molecular pairs fail on repetition, not on count.** 6,281 same-assay pairs sounds ample
until you see that they comprise 5,080 distinct transformations, of which only **6** occur three or
more times. There is no transformation rule to learn — nearly every pair is a singleton. The 805
activity cliffs the analysis did find are diagnostically useful (they explain why the models fail)
but they are not a prediction method.

---

## 6. The decision

**Path C: a hybrid pipeline anchored on measured structure–activity relationships.**

The case against the alternatives is empirical, not cautious:

- **Path A, begin a constrained screen, is not supported.** Screening ranks compounds. On the one
  dataset the models never saw and whose threshold was never fitted, they ranked no better than
  random, ordered close analogues at or below a coin flip, and reproduced 2.3% of a real activity
  cliff. A domain gate was supposed to rescue this by restricting the screen to reliable chemistry;
  the joint gate turned out worse than no gate, and 19 of the 30 patent compounds fall outside it
  anyway. Screening now would produce a shortlist with no evidence behind its ordering.
- **Path B, build quantitative or kinetic models first, is foreclosed by a decision already made.**
  Protecting the reserved Ki set — which you approved — leaves at most 34 structures from 3
  references in any single kinetic endpoint and assay family. No publication-held-out experiment
  exists there. Quantitative IC50 regression is already known to be no better than predicting the
  training mean.
- **Path C is what the data actually supports.** 18 congeneric series, 267 structures, 40.7% of the
  measured set, the largest with 48 members spanning 3.48 log units. These are *measured* facts
  about which substituent change helps, not predictions. Add the 31 newly recovered patent
  structures — a fresh, internally consistent series with 8–751 nM potencies and its own assay —
  and there is real medicinal chemistry to read.

**What path C means concretely, and what it does not.** It means computation is used *within* a
series, where the models are not being asked to generalise across chemotypes — that is the regime
where the Tanimoto ≥ 0.6 stratum reaches AUROC 0.792 and where the nearest-neighbour baseline
recovers two of the top three. It does not mean a virtual screen of a vendor library, which is
precisely the across-chemotype extrapolation every test in this report says we cannot do.

**The honest limit on all of it.** Even a perfect potency model would not identify a celiac drug
candidate. `docs/adme_analysis.md` established that what distinguishes ZED1227 is gut-restricted
exposure, and that axis rests on 37 molecules across 9 papers. It is not modellable now and no
amount of CPU work on this dataset will change that. Potency ranking is a necessary step, not a
sufficient one, and this report should not be read as saying that solving the ranking problem would
produce a candidate.

**What I recommend next, bounded and not a data-collection cycle:** take the two or three largest
measured series, read their SAR directly, and use the within-series models only to propose
substituent changes inside those series — a handful of specific compounds, each with its measured
neighbours attached, that a chemist can judge on sight. That is a shortlist whose provenance is
experimental and whose computational component is doing the one job it has been shown to do.

---

## 7. What this stage preserved

Nothing earlier was changed. The reserved Ki set was not consumed and nothing was trained on Ki.
The patent is held out and not merged into training. The pinned research environment was not
modified; the OCSR work ran in its own interpreter and its scratch segments were removed.

New: `scripts/evaluate_patent_ranking.py`, `scripts/validate_domain_lead.py`,
`scripts/assess_kinetic_endpoints.py`, `scripts/compare_discovery_strategies.py`, and 15 tests in
`tests/test_discovery_d4.py`, each pinned to a mistake made and corrected here — ties scored as
errors, a cliff called predicted on its sign alone, binary metrics on a single-class set, the
in-sample similarity figure, a leaked patent constitution, and the 60-fold rate-unit confusion.
