# Stage D3: models on the master dataset, and whether any of them could pick a candidate

Date: 2026-11-25. Status: **complete for CPU work.** No GPU training, no screening, no docking,
nothing pushed. The reserved prospective Ki set was not consumed; the decision it needs is
`docs/discovery_ki_decision_2026-11-25.md`, presented separately as asked.

The comparison criteria were fixed in writing before any model was fitted
(`docs/discovery_d3_prespec_2026-11-25.md`) and are applied below as written, including where they
return a negative.

**The headline is a negative, and it is the useful kind.** Under publication-held-out evaluation —
the protocol this project established as the honest one — **no model's top-10 precision is
distinguishable from picking at random.** The same models look excellent under scaffold splits
(AUROC 0.89, P@10 1.00), which is the measurement of how much scaffold splits flatter, not of how
good the models are. The answer to "are we ready for a constrained virtual screen" is therefore
**no**, and §7 says what would change that.

Reproduce:

```bash
python scripts/build_discovery_master.py          # the reconciled master dataset, 1,057 structures
python scripts/run_discovery_models.py            # expansion, model choice, regression, calibration
python scripts/run_discovery_selectivity.py       # assay-matched selectivity
python scripts/audit_ki_protocol.py --freeze      # the Ki evidence; trains nothing
python scripts/design_screening_framework.py      # measured applicability domain, ranking spec
python scripts/extract_literature_names.py        # names for the two uncurated SAR papers
python scripts/resolve_names_opsin.py --in data/discovery/processed/literature_names.csv \
       --out data/discovery/processed/literature_resolved.csv
pytest tests/test_discovery_d3.py
python scripts/check_stage_d3_report.py           # every recomputable number in this file
```

---

## 1. The master dataset (workstream A)

### 1.1 The union, with the 214 preserved

`scripts/build_discovery_master.py` builds one measurement table and one (structure, endpoint) label
table over the union, and **asserts** the two counts Stage D2 reported rather than trusting them.

| quantity | count |
|---|---|
| committed labelled set (the 720) | 720 |
| committed measurement pool | 730 |
| discovery structures, human TG2 | 843 |
| shared | 516 |
| **committed-only — the 214** | **214** |
| discovery-only | 327 |
| **union** | **1,057** |

The committed *measurement* pool is 730, not 720: ten structures have an IC50 row that the
committed label policy does not turn into a label. Both numbers are printed, because calling the
measurement pool "the 720" is how a count drifts.

### 1.2 Labels per endpoint, kept apart

| endpoint | structures | labelled | potent at 1 µM | with a reference | assay-matched | regression-usable |
|---|---|---|---|---|---|---|
| IC50 | 767 | **722** | 362 | 520 | 296 | 656 |
| Ki | 248 | 233 | **11** | 233 | 191 | 233 |
| Kd | 3 | 3 | 0 | 3 | 0 | 2 |
| Kinact | 148 | 0 | — | — | — | — |
| Ratio | 288 | 0 | — | — | — | — |
| K_unspecified, Inhibition, Activity, kon, k_off | 195 | 0 | — | — | — | — |

The kinetic endpoints carry **no** potency label, by design: a kinact in `/min` and a rate ratio in
`/M/s` are not concentrations and have no 1 µM cut. Giving them one would be converting an endpoint
into another. `tests/test_discovery_d3.py::test_kinetic_endpoints_carry_no_potency_label` pins it.

**Ki is 11 potent of 233.** That single number decides the Ki question, and §5 returns to it.

### 1.3 The 33 conflicts: mostly not conflicts (and this changed the policy)

Inspected individually, the large-spread structures are **one paper reporting two different
assays**, not two labs disagreeing:

- `CDKQBMPFADMQPE` — 46 nM on recombinant TG2 by fluorescent transamidation, **1600 nM on TG2 in
  HEK cells**, both from CHEMBL2086255.
- `CUVYSEVOHBYZIN` — 70 nM in HREC cells, 450 nM by [1,4-¹⁴C]putrescine, 1120 nM by BAPA
  incorporation into a fibrinogen array, all from CHEMBL6078638.

Those are three quantities, not three attempts at one. Averaging them invents a number no
experiment produced; flagging them as contradictory reports a contradiction that does not exist. So
`src/data/assay.py` assigns every measurement an **assay family** from its readout and substrate,
and the conflict policy separates families before it aggregates.

| what happened to the IC50 labels | count |
|---|---|
| structures with more than one assay family | 294 |
| of those, one family is cell-based | 21 |
| labelled from a censored bound only (still labelled) | 66 |
| excluded: no usable value | 18 |
| excluded: cell-based measurements only | 10 |
| **excluded: irreducible conflict after assay separation** | **17** |

So of the 33 structures Stage D2 flagged, assay separation dissolves roughly half, and **17 remain
genuinely irreducible** — more than a log of spread, still straddling the 1 µM cut, inside one
cell-free assay family. They are kept in the master table with
`label_note = "irreducible_conflict"` and carry no class label. They are not dropped and not
resolved toward either class.

### 1.4 The 214, audited: a compound identity and nothing else

| audit question | answer |
|---|---|
| all from one half of the committed set? | yes — **all 214 are from the PubChem export** (Wichka & Lai) |
| carry an IC50 label? | 202 of 214 |
| **is a publication reference recoverable?** | **0 of 214** |
| **is a named assay recoverable?** | **0 of 214** |
| eligible for publication-held-out evaluation | **0** |
| eligible for any assay-matched work | **0** |

The PubChem export records `CID`, `Compound_Name`, `Type=IC50`, `Value`, `Activity` and `Acqual` —
a compound identity and a number, with no assay identifier, no assay conditions and no document.
That is not a gap this stage can close from the live databases, which is why the 214 exist as a
category at all.

The consequence is encoded as data, not as a filter buried in each script: they are **admitted** to
scaffold-split classification training, and **barred** from publication-held-out evaluation,
temporal evaluation and all selectivity work. Giving a provenance-free row a publication fold would
put it in whichever fold the code defaulted to, inside the one protocol whose entire point is
provenance. `test_provenance_free_rows_cannot_enter_a_publication_split` pins it.

---

## 2. Does expanding the dataset improve prediction? (workstream B, first question)

**It cannot be measured, because the IC50 expansion is 18 structures.**

This was established before training (prespec §1.1) and is not a model result. The committed
labelled set is 720 IC50-derived structures; the master IC50 label set is 722; the structures the
discovery pull adds beyond the committed set number **18**. A comparison of "original versus
expanded" on IC50 is a comparison of 704 training molecules against 722.

The prespecification put this figure at 10 rather than 18, and the difference is definitional, not a
result: 10 is the count of *exact* discovery IC50 structures absent from the committed set, measured
on the Stage D2 measurement file, while 18 counts every structure the master label table labels at
the 1 µM cut — which includes structures labelled from a censored bound. The prespec is left as it
was written, because a pre-registration edited after the fact is not one. Either figure is about
1–2% of the training set, and the conclusion does not turn on which is used.

The experiment was run anyway, because the brief asks for it and because a measured null bounds the
effect. **The evaluation molecules were fixed first and are the same molecules in both arms**: for
each fold, the held-out set is that fold's test structures restricted to those present in the
committed set, so they exist in both universes, and only the training pool differs. The arms are
compared by the **paired per-fold difference** with a publication-clustered interval.

Publication-held-out, paired difference (expanded − original), 12 folds:

| model | descriptor | original | expanded | paired diff | 95% clustered interval | verdict |
|---|---|---|---|---|---|---|
| rf | atom pair | 0.705 | 0.700 | −0.005 | [−0.050, +0.030] | indistinguishable |
| rf | Morgan r2 | 0.619 | 0.622 | +0.003 | [−0.015, +0.022] | indistinguishable |
| xgb | atom pair | 0.635 | 0.628 | −0.007 | [−0.032, +0.020] | indistinguishable |
| xgb | Morgan r2 | 0.607 | 0.624 | +0.017 | [−0.042, +0.100] | indistinguishable |
| logreg | Morgan r2 | 0.659 | 0.624 | −0.035 | [−0.102, +0.000] | indistinguishable |
| logreg | atom pair | 0.562 | 0.559 | −0.003 | [−0.006, +0.001] | indistinguishable |

**Every one of the 32 publication-held-out comparisons is indistinguishable.** Across all protocols
and metrics, 63 comparisons are indistinguishable, 32 come from a protocol with too few folds to
support a verdict, and one — scaffold-split RF AUPRC, −0.006 — favours the original arm by an amount
no one should act on.

**What this does and does not mean.** It means the IC50 expansion is too small to measure. It does
**not** mean dataset expansion does not help, and the prespec forbids reporting it that way. The
expansion is real and it landed elsewhere: 188 new Ki structures and the covalent-kinetics
endpoints, none of which can be pooled with IC50 under any unit conversion.

**A defect found and fixed while reading this result.** The first run reported "expanded better" and
"original better" verdicts on the temporal protocol. The temporal protocol yields exactly **one**
fold, and a clustered interval over one cluster collapses onto the point estimate — so it "excludes
zero" for any non-zero difference whatsoever. Verdicts now require at least three folds, and the
temporal rows read `too few folds (1)`. `test_a_one_fold_protocol_cannot_produce_a_verdict` pins it.

---

## 3. Which models are most useful for finding inhibitors? (workstream B, second question)

The primary metric is **not** AUROC. The objective is compounds near the top of the ranking, so the
prespecified gate is: **P@10's clustered lower bound must exceed the fold's class prior** — the rate
a random pick achieves.

### 3.1 Publication-held-out: nothing clears the gate

11 folds, class prior 0.502.

| model | descriptor | P@10 | 95% interval | class prior | AUROC | 95% interval | EF5 | recommended |
|---|---|---|---|---|---|---|---|---|
| rf | atom pair | 0.655 | [0.491, 0.827] | 0.502 | **0.709** | [0.616, 0.812] | 1.63 | **no** |
| logreg | Morgan r2 | 0.645 | [0.445, 0.827] | 0.502 | 0.622 | [0.545, 0.698] | 1.19 | no |
| rf | Morgan r2 | 0.609 | [0.445, 0.782] | 0.502 | 0.621 | [0.513, 0.729] | 1.23 | no |
| xgb | Morgan r2 | 0.591 | [0.418, 0.764] | 0.502 | 0.621 | [0.520, 0.741] | 1.11 | no |
| logreg | atom pair | 0.582 | [0.418, 0.727] | 0.502 | 0.565 | [0.490, 0.657] | 1.70 | no |
| xgb | atom pair | 0.564 | [0.418, 0.718] | 0.502 | 0.638 | [0.546, 0.741] | 1.18 | no |
| prior (dummy) | either | 0.427 | [0.227, 0.636] | 0.502 | 0.500 | — | 0.35 | no |

The best model is **random forest on atom-pair fingerprints**: AUROC 0.709 [0.616, 0.812], which is
real discrimination, and P@10 0.655 — but with a lower bound of **0.491**, just under the 0.502
prior. Six of ten top-ranked molecules are potent; so are five of ten picked blind.

### 3.2 Scaffold-held-out: everything clears it, which is the problem

| model | descriptor | P@10 | 95% interval | AUROC | 95% interval | recommended |
|---|---|---|---|---|---|---|
| rf | Morgan r2 | **1.000** | [1.000, 1.000] | 0.890 | [0.861, 0.927] | yes |
| rf | atom pair | **1.000** | [1.000, 1.000] | 0.870 | [0.845, 0.902] | yes |
| xgb | Morgan r2 | 0.960 | [0.880, 1.000] | 0.890 | [0.858, 0.924] | yes |
| logreg | Morgan r2 | 0.960 | [0.880, 1.000] | 0.886 | [0.861, 0.926] | yes |

**The gap between §3.1 and §3.2 is the result, not the numbers in either.** The same models, the
same molecules, the same features: AUROC 0.89 against 0.62–0.71, and P@10 1.00 against 0.66. A
scaffold split leaves analogues of the test compounds in training; a publication split does not.
The project reached this conclusion in the evaluation phase (`docs/paper.md` §5.11, §5.14) and
Stage D3 reproduces it on the master dataset with a ranking metric instead of AUROC.

### 3.3 Temporal: below chance

Train on everything published up to 2018, test on what came after — one fold, 205 of 722 structures,
class prior 0.736.

| model | descriptor | AUROC | P@10 |
|---|---|---|---|
| logreg | Morgan r2 | **0.192** | 0.100 |
| rf | Morgan r2 | **0.239** | 0.100 |
| xgb | Morgan r2 | 0.366 | 0.800 |
| rf | atom pair | 0.751 | 1.000 |
| prior (dummy) | either | 0.500 | 0.900 |

Three of eight model/descriptor combinations rank **worse than random** on compounds published
after the cut. This is one fold and cannot carry a verdict, and it is reported for exactly that
reason: it is the one protocol that cannot be gamed by reshuffling, and the direction it points is
the wrong one. Note also that the dummy's P@10 of 0.900 beats most real models, because the
post-2018 fold is 73.6% potent — a reminder that P@10 must always be read against its own prior.

### 3.4 Quantitative potency

656 structures with an exact IC50, log₁₀(nM) spanning 0.32–6.00. The prespecified gate was a
publication-held-out Spearman with a clustered lower bound above 0.3.

| protocol | model | descriptor | Spearman | 95% interval | RMSE | within 1 log |
|---|---|---|---|---|---|---|
| publication-held-out | xgb | Morgan r2 | 0.146 | [−0.061, 0.338] | 1.142 | 0.595 |
| publication-held-out | rf | atom pair | 0.142 | [−0.055, 0.334] | 1.025 | 0.677 |
| publication-held-out | rf | Morgan r2 | 0.042 | [−0.168, 0.239] | 1.066 | 0.671 |
| publication-held-out | ridge | Morgan r2 | −0.065 | [−0.263, 0.123] | 1.436 | 0.533 |
| publication-held-out | **mean (dummy)** | — | — | — | **1.119** | 0.592 |
| scaffold-held-out | rf | Morgan r2 | 0.645 | [0.579, 0.701] | 0.731 | 0.857 |
| temporal | rf | Morgan r2 | **−0.360** | — | 1.803 | 0.294 |

**Regression fails its gate, and fails it badly.** Every publication-held-out Spearman interval
includes zero. The best RMSE, 1.025 log units, is barely better than predicting the training mean
for every molecule (1.119) — and two models are *worse* than the mean. Under the temporal split
Spearman is −0.36 to −0.43: the ordering is reversed. Quantitative potency prediction is not usable
for ranking candidates, and the scaffold-split Spearman of 0.645 is the same flattery as §3.2.

### 3.5 Calibration: no calibrator is adopted, and the reason is instructive

Fitted on a held-out publication, applied to a different held-out publication, never on test.

| calibrator | AUROC | ECE | Brier | log loss |
|---|---|---|---|---|
| none | 0.610 | 0.250 | 0.243 | 0.685 |
| temperature | 0.610 | 0.260 | 0.265 | 0.751 |
| platt | **0.483** | 0.457 | 0.409 | 1.137 |
| isotonic | **0.494** | 0.376 | 0.360 | 1.489 |

Every calibrator here is a monotone map of the score, so AUROC should not move. It moved by 0.127,
the script's own guard flagged it, and the cause was found rather than waved at:

- **Platt scaling inverted the ranking in 2 of 8 folds.** It fits a logistic regression on the
  validation fold's scores; where that publication's score-to-label relationship runs backwards the
  fitted coefficient is negative (−0.125 and −0.458 were observed), and a negative slope is a
  monotone *decreasing* map. The ranking is reversed, not recalibrated.
- **Isotonic collapsed the test scores to a single value in 4 of 8 folds.** With
  `out_of_bounds="clip"` and a small validation fold, every test score outside the validation range
  clips to one constant, so the whole fold ties and AUROC goes to 0.5.

**Conclusion: no calibrator is adopted.** Temperature scaling preserves AUROC exactly, as a single
positive divisor must, but does not improve ECE (0.250 → 0.260). The honest figure is the
uncalibrated one: **ECE ≈ 0.25**, which is poor. On publication-held-out folds of this size,
post-hoc calibration is not merely unhelpful — the two-parameter and non-parametric forms are
actively unsafe, and anything that consumes these probabilities as probabilities should not.

---

## 4. Selectivity (workstream C)

### 4.1 Verification first: the pair counts shrink by half

Checked before any model was fitted, as the brief requires.

| off-target | Stage D2's endpoint-name count | exact-value pairs | **same named assay family** | constitutions | modelled? |
|---|---|---|---|---|---|
| FXIII-A | 212 | 150 | **74** | 72 | yes |
| TGM1 | 117 | 84 | **71** | 69 | yes |
| TGM3 | 91 | 18 | **12** | 12 | **no** |

Two causes, both real. Stage D2's counts included **censored values** — a ">10 µM" over a "50 nM" is
a bound on a ratio, not a ratio — and **BindingDB rows whose entire assay description is the
target's name** (`Protein-glutamine gamma-glutamyltransferase 2`), so the assay is unknown on both
sides. Two unknowns are not a match, and `assay.comparable` refuses them;
`test_two_unknown_assays_are_not_a_match` pins that.

**TGM3 is retired at 12 pairs**, below the prespecified 50-pair gate, and was not fitted. The
usable pairs are almost entirely one assay family: fluorescent transamidation (69 of 74 for
FXIII-A, 71 of 71 for TGM1), which is at least internally consistent.

### 4.2 There is no publication-held-out selectivity result

This is the finding, and it is a structural one rather than a bad number.

| off-target | publication folds with ≥5 pairs |
|---|---|
| FXIII-A | **2** (1 usable fold) |
| TGM1 | **1** (0 usable folds) |

The 74 and 71 assay-matched pairs come from very few papers, so the publication protocol has
essentially no folds. For FXIII-A the single usable fold produced a multitask Spearman of 0.894 and
a 10× AUROC of 1.000 — with an "interval" of [0.894, 0.894], because one cluster gives a point, not
an interval. **The same one-fold defect found in §2 applies here**, the guard was added here too,
and those rows are now marked `enough_folds = False` and are not called reliable.

### 4.3 Scaffold-held-out, which is all there is

5 folds each. Independent = a model of the log ratio; multitask = a multi-output model of both
potencies with the ratio derived; classifier_10x = a direct classifier of the 10× label.

| off-target | model | Spearman | 95% interval | 10× AUROC | 95% interval | meets prespec rule |
|---|---|---|---|---|---|---|
| TGM1 | independent | 0.640 | [0.501, 0.770] | 0.913 | [0.861, 0.979] | yes |
| FXIII-A | independent | 0.619 | [0.553, 0.705] | 0.855 | [0.750, 0.960] | yes |
| TGM1 | multitask | 0.578 | [0.437, 0.733] | 0.781 | [0.640, 0.890] | yes |
| TGM1 | classifier_10x | 0.550 | [0.429, 0.672] | 0.867 | [0.819, 0.913] | yes |
| FXIII-A | multitask | 0.426 | [0.129, 0.723] | 0.892 | [0.784, 1.000] | no |
| FXIII-A | classifier_10x | 0.408 | [0.140, 0.677] | 0.851 | [0.747, 0.913] | no |

**Independent beats multitask on both pairings.** Multitask was expected to help by sharing a
representation across targets; it did not, and on FXIII-A it is clearly worse (0.426 against 0.619,
with an interval four times as wide). With 72 and 69 constitutions there is not enough data for a
shared representation to pay for its extra parameters.

**Is selectivity prediction sufficiently reliable? No — not demonstrably.** Four of nine
combinations meet the prespecified rule, and *all four* do so under the scaffold protocol, which
§3.2 measured as inflating IC50 AUROC by about 0.27 and P@10 by about 0.34. There is no
publication-held-out evidence either way, because the data does not contain enough publications to
produce any. The prior in `docs/selectivity.md` — that selectivity prediction is a within-series
effect — is neither confirmed nor refuted; it is untested, and these numbers are consistent with it.

---

## 5. The Ki decision (workstream D)

Presented separately, in full, as `docs/discovery_ki_decision_2026-11-25.md`. In brief:

- **188 of 233 exact Ki structures are reserved** (178 constitutions). The reserved set *is* the Ki
  data.
- **The reserved set is clean against IC50: 0 shared constitutions.** Every IC50 experiment in this
  report leaves it untouched.
- **It is not clean against the kinetic endpoints: 142 of 178 reserved constitutions also carry a
  Kinact or a rate ratio.** Any future covalent-kinetics model must pass them through
  `protocols.reserve` first, or the reserved set is contaminated invisibly.
- **The obstacle is the label, not the reservation.** The whole Ki set is **11 potent of 233** at the
  1 µM cut — a 4.7% positive rate. Unreserving everything would buy a 233-structure dataset with
  eleven positives, which no protocol here could evaluate.
- A publication-grouped Ki protocol over all 233 structures has been **written and frozen**
  (`results/discovery_d3_ki_protocol.csv`, 12 folds, 0 constitutions crossing a boundary) and
  **no model in this stage reads it**. If Ki is to be used, it should be as regression, not
  classification at 1 µM.
- Executing that protocol would be a retrospective held-out evaluation. It would not be prospective,
  and this report does not describe it as one.

**Nothing proceeds on Ki until that decision is made.**

---

## 6. Structure recovery (workstream E)

### 6.1 The literature labels: 41 recovered and validated

Both papers' JATS full text was already cached, so this ran offline. `extract_literature_names.py`
pairs each compound's systematic name to its label and its HRMS formula; the existing
`resolve_names_opsin.py` resolves and validates, and writes a failing row out as unresolved.

| paper | potency labels | matched to a name | compounds carrying a value | **validated** |
|---|---|---|---|---|
| PMC12560834, doi 10.1039/d5md00777a (keto-alkynes) | 35 | 35 | 32 | **26** |
| PMC12631574, doi 10.1039/d5md00815h (hydrophobic irreversibles) | 33 | 32 | 32 | **15** |
| total | 68 | **67** | **64** | **41** |

Stage D2 described these as 56 labels; the extractor finds 68 across the two papers, of which 67 are
matched to a name. The 67 labels land on 64 distinct compounds, because 12 potency-table labels
carry a typesetter's footnote letter (`8Ba` for compound `8B`) and three of those footnoted rows
share a compound with their un-footnoted twin. Each such row records
`label_matched_via = "footnote-stripped from …"` rather than being treated as an exact match. The
one unmatched label, `EB-2-16`, is a lab code with no systematic name in the paper.

Across both papers, **87 structures validated in total** (including synthetic intermediates), of
which **86 are constitutions new to this project** — in the keto-alkyne and hydrophobic-acrylamide
chemotypes Stage D2 identified as the ones the committed set is thinnest on.

**How they were validated, and what that does and does not establish.** The brief is explicit that
mass agreement alone does not establish identity, so the primary check is the **molecular formula**,
which constrains every element count rather than one sum. 130 of 187 names carry a formula
normalisable to the neutral molecule; only 6 carry an `[M+H]⁺` mass the validator can check at all,
because these journals report `(M+Na)⁺` and `[M]⁺`. An adduct that could not be normalised with
certainty yields **no** formula rather than a guessed one.

Three honest limits:

1. **A formula cannot separate regioisomers.** Labels 7a and 7b differ only in 2-biphenyl against
   3-biphenyl and share the formula C22H23N3O3. The regiochemistry therefore rests on the paper's
   own name text, not on the validation.
2. **15 of the 87 were resolved from a normalised spelling.** PMC12631574 names its whole series in
   a style OPSIN rejects (`N-2-[4-[(X)-1-piperazinyl]-2-oxoethyl]propenamide`). The rewrite is
   purely structural — bracketing, the piperazinyl locant, the double-bond position — and **never
   touches the substituent text**, which is what keeps limit 1 from becoming a licence to guess.
   Those rows carry `name_spelling_used = "normalised spelling"`, and
   `test_name_normalisation_keeps_the_substituent_verbatim` pins the constraint.
3. **No stereochemistry was recovered, and none was invented.** Not one of the 187 names carries a
   stereo-descriptor, so the validated structures are 70 achiral and 17 stereochemically
   unspecified. None is written down as a single stereoisomer.

**Three bugs found here, two of them by the report checker rather than by inspection.**

1. **EBI answers a name OPSIN cannot parse with HTTP 404**, and the resolver reported every
   exception as "web service unreachable" — a final verdict dressed as a transient failure. 54
   names were reported as retryable; retrying them at a slower rate returned the same 54 failures
   and no new information. A 404 is now a parse verdict and is never retried, which is what made
   the real problem (the naming style) visible.
   `test_opsin_404_is_a_verdict_not_a_transient_failure` pins it.
2. **The twelve footnote-stripped matches never reached the output.** The extractor appended a copy
   of each record *before* writing the footnote fields to it, so the mutation went nowhere. The
   append now happens last.
3. **Potency labels were matched across papers, not within.** A synthesis intermediate numbered
   `13` in one paper was marked as carrying a potency value because the *other* paper has a
   compound 13. Six rows were wrong that way. Matching is now per paper.

Bugs 2 and 3 cancelled partially, which is why they were invisible in the totals and only showed up
when `check_stage_d3_report.py` recomputed a number the report did not contain. Before the fix the
per-paper split read 20 and 17; it is in fact 26 and 15.

### 6.2 The 26 patent compounds: environment proven, recognition not run

**Feasible, and not executed in this stage.** An isolated environment *is* buildable without
touching the pinned venv: `uv` creates one outside it, and **DECIMER installs cleanly on Python
3.11** with its segmentation package. MolScribe does **not**: it pins `timm==0.4.12` and
`torch>=1.11,<2.0`, and that timm requires a torchvision requiring torch ≥ 2.0, so the resolution
is unsatisfiable — it would need Python ≤ 3.9 and an old torch.

The remaining work is real and was not done: the 26 compounds are drawn inside **4 page-grid table
images**, so each individual depiction has to be segmented out before it can be recognised, then
every recovered structure validated against its transcribed `[M+H]⁺` exactly as the OPSIN ones
were. That is a task with its own environment, its own model-weight downloads and its own validation
loop, and it blocks nothing else here. **No structure was guessed, and the 26 remain unresolved
records with their measurements intact.**

The pinned research environment was not modified. Two scratch environments were created during this
assessment and both have been removed.

---

## 7. The applicability domain, measured on ranking (workstream F)

### 7.1 The project's own 0.4 Morgan gate is not supported

For each descriptor, each held-out molecule's nearest-neighbour Tanimoto to its own training fold,
against the **ranking** performance actually realised, over 17 publication folds.

**Morgan r2 2048:**

| similarity | molecules | folds | AUROC | 95% interval | precision in top 20% | base rate | error rate |
|---|---|---|---|---|---|---|---|
| 0.0–0.2 | 23 | 4 | 0.528 | [0.167, 0.889] | 0.125 | 0.153 | 0.153 |
| 0.2–0.4 | 330 | 11 | 0.496 | [0.332, 0.662] | 0.292 | 0.322 | 0.267 |
| 0.4–0.6 | 216 | 11 | 0.683 | [0.569, 0.822] | 0.521 | 0.453 | 0.290 |
| 0.6–0.8 | 90 | 8 | 0.528 | [0.194, 0.805] | 0.729 | 0.694 | 0.455 |
| 0.8–1.0 | 29 | 7 | 0.562 | [0.250, 0.875] | 0.857 | 0.790 | 0.410 |

**Atom pair 2048:**

| similarity | molecules | folds | AUROC | 95% interval | precision in top 20% | base rate | error rate |
|---|---|---|---|---|---|---|---|
| 0.2–0.4 | 101 | 8 | 0.504 | [0.226, 0.783] | 0.262 | 0.333 | 0.325 |
| 0.4–0.6 | 433 | 13 | 0.668 | [0.509, 0.797] | 0.477 | 0.351 | 0.332 |
| 0.6–0.8 | 131 | 9 | **0.787** | [0.651, 0.928] | 0.694 | 0.505 | 0.254 |
| 0.8–1.0 | 23 | 5 | 0.661 | [0.600, 0.722] | 1.000 | 0.833 | 0.244 |

Three things follow.

1. **Morgan r2 does not rank monotonically with similarity.** The 0.4–0.6 band ranks (0.683, lower
   bound 0.569) but the 0.6–0.8 and 0.8–1.0 bands do not (intervals [0.194, 0.805] and
   [0.250, 0.875]). Applied as a cut, **Morgan r2 at 0.4 is UNSUPPORTED**: above it AUROC is 0.605
   with a lower bound of **0.479**, below 0.5. The project's own gate does not separate molecules
   the model can rank from molecules it cannot.
2. **Atom pair does show a real trend**, and gives the best-supported gate: **atom pair at 0.6**,
   above which AUROC is 0.756 [0.645, 0.898] on 154 molecules and below which it is 0.600
   [0.465, 0.764] on 534. That is classed `above-only`, not `supported`: above the cut the model
   demonstrably ranks, but the below-cut interval still straddles 0.5, so the cut is useful without
   being clean.
3. **No gate on any descriptor is cleanly supported.** Of 17 candidate descriptor+threshold pairs: 7
   unsupported, 6 above-only, 4 vacuous, **0 supported**. MACCS is perverse — below its 0.6 cut
   AUROC is 0.811 against 0.661 above it — which is what a descriptor whose median neighbour sits at
   0.917 does.

**A defect in this analysis, found and fixed.** The first version called atom pair at 0.2 and MACCS
at 0.4 "supported". Both sit below every molecule's similarity, so both admit all 688 and exclude
nothing: a gate that excludes nothing is not a gate. Those are now `vacuous`.
`test_a_gate_that_excludes_nothing_is_vacuous_not_supported` pins it.

Note also that the error rate again disagrees with the ranking, exactly as Stage D2 §4 found: under
Morgan r2 the error rate is **lowest** in the lowest-similarity band (0.153 at 0.0–0.2 against 0.410
at 0.8–1.0), while AUROC is at chance there. A gate justified by accuracy passes the molecules the
model cannot rank. This is the single most important reason the screen is not authorised yet.

### 7.2 One axis that does work: the model's own uncertainty

| descriptor | Spearman(vote spread, absolute error) | 95% clustered interval | usable? |
|---|---|---|---|
| atom pair 2048 | +0.431 | [+0.173, +0.702] | yes |
| Morgan r2 2048 | +0.380 | [+0.107, +0.662] | yes |
| MACCS 166 | +0.351 | [+0.061, +0.636] | yes |
| Morgan r3 2048 | +0.355 | [+0.065, +0.654] | yes |

A random forest's disagreement among its trees **does** predict the error it makes, on held-out
publications, for every descriptor, with every lower bound above zero. This is the one positive
result in the screening framework, and it means uncertainty is admissible as a ranking axis where
similarity-based domain membership is not.

### 7.3 The candidate ranking specification

`results/discovery_d3_ranking_spec.csv` defines 11 axes — **5 predicted, 4 measured, 2 unknown** —
each with its own column, its own provenance and its own caveat. They are deliberately **not**
combined into one score: a composite would let a predicted number be read as a measured one, which
is the one thing a candidate table must never do. `unknown` is never filled with a default.

Two axes are `unknown` and will stay that way for now: **intestinal exposure** (37 molecules across
9 papers, `docs/adme_analysis.md` — not modellable) and **chemical feasibility** (needs a catalogue
lookup this stage did not perform). Since `docs/adme_analysis.md` and `docs/zed1227_analysis.md`
established that gut-restricted exposure is the axis that actually distinguishes ZED1227, the
framework's weakest axis is the one that matters most clinically — and no amount of CPU modelling
on this data will fix it.

**On ZED1227 as a reference:** usable only where assay conditions permit. Its published 53 nM comes
from a dansylcadaverine transamidation assay at pH 8.0 read over 30 minutes; the WO 2025/008627
compounds were measured by biotin-cadaverine ELISA over 90 minutes. For an irreversible inhibitor
the apparent IC50 falls as the assay lengthens, so a cross-assay potency comparison is not
like-for-like — which is exactly why `assay_family` exists and why cross-family ratios are refused.

---

## 8. The seven questions, answered

**1. Does expanding the dataset improve predictive performance?**
Unmeasurable on IC50, where the expansion is 18 structures of 722; all 32 publication-held-out
comparisons are indistinguishable. The expansion is real but landed on Ki (188 new structures) and
the covalent-kinetics endpoints, which cannot be pooled with IC50. This is a null by construction,
not evidence that expansion does not help.

**2. Which models are most useful for identifying potential inhibitors?**
**Random forest on atom-pair fingerprints**, on discrimination: publication-held-out AUROC 0.709
[0.616, 0.812], the only model clearly above chance. But it does **not** clear the prespecified
top-of-list gate — P@10 0.655 with a lower bound of 0.491 against a 0.502 prior — so no model is
recommended for screening. XGBoost adds nothing over random forest anywhere; logistic regression is
competitive on P@10 and weaker on AUROC. Regression is unusable (§3.4) and no calibrator is safe
(§3.5).

**3. Is selectivity prediction sufficiently reliable?**
No, not demonstrably. The usable pair counts are 74 (FXIII-A) and 71 (TGM1) after assay matching,
not 212 and 117; TGM3 at 12 pairs is retired. Those pairs come from so few publications that there
is **no publication-held-out estimate at all**. The scaffold-split numbers are good (Spearman up to
0.640, 10× AUROC up to 0.913) and come from the protocol measured to inflate IC50 AUROC by ~0.27.
Independent models beat multitask on both pairings.

**4. Which chemical families can the models reliably evaluate?**
Stated as descriptor-plus-threshold, the only defensible answer is **atom pair ≥ 0.6**: 154 of 688
held-out molecules, AUROC 0.756 [0.645, 0.898]. In chemotype terms that is the acrylamide and
dihydroisoxazole series the committed set is built from. The project's **Morgan r2 ≥ 0.4 gate is
unsupported** and should not be used. The keto-alkyne and sulfonamide chemotypes remain essentially
unrepresented — the 86 new constitutions from §6.1 are the first real coverage of them, and they
carry kinetic endpoints, not IC50.

**5. Are we ready for an initial constrained virtual screen?**
**No.** The gate was prespecified and is not met: no model's P@10 lower bound clears its class
prior under publication-held-out evaluation. Screening now would rank compounds with a model that
is not distinguishable from random at the top of the list, inside a domain whose threshold is not
supported by its own ranking curve.

**6. What limitations would prevent us from identifying credible candidates?**
In order of how much they cost:

1. **Publication-held-out ranking is at chance at the top of the list.** This is the binding
   constraint. Everything else is downstream of it.
2. **The scaffold-split protocol flatters by ~0.27 AUROC and ~0.34 P@10**, so any result quoted
   under it — including the selectivity results — is not evidence a screen will work.
3. **Intestinal exposure is unmodellable** (37 molecules, 9 papers) and is the axis that actually
   distinguishes ZED1227. CPU modelling on this data cannot address it.
4. **Quantitative potency is no better than the training mean** under publication-held-out
   evaluation, so candidates cannot be ordered by predicted potency.
5. **Probabilities are not trustworthy** (ECE ≈ 0.25 uncalibrated, and Platt and isotonic are
   actively unsafe on folds this size), so no threshold on predicted probability means what it says.
6. **214 structures have no assay and no reference**, so a fifth of the committed set cannot enter
   the honest protocol at all.
7. **26 patent compounds and 23 of the 64 literature compounds still have potency without
   structures**, which is the constraint on new chemistry.
8. **No gate on any descriptor is cleanly supported**, so "inside the domain" cannot yet be stated
   as a clean yes or no.

**7. What would change the answer to question 5?**
Not more of this data, and not a bigger model on it. Three things, in order:

1. **More publications, not more molecules.** 722 IC50 structures from 56 references give 11–18
   usable folds, and the per-fold intervals are what sink every gate. The 86 new constitutions
   recovered in §6.1 come with kinetic endpoints and new papers, which is the right shape.
2. **Finish the structure recovery**, so the keto-alkyne and sulfonamide chemotypes enter the
   training set rather than being the chemotypes the domain excludes.
3. **Prospective measurement.** The reserved set is one unspent test, and §5 explains why it cannot
   answer the Ki question. The honest route to a screen is a small, measured, prospective round —
   which no retrospectively constructed held-out set substitutes for, and this report makes no such
   claim.

---

## 9. What this stage preserved

The evaluation phase is untouched: `docs/paper.md` at revision 6, the 720-molecule `tg2v2` set,
every file in `results/` that predates this stage, every checkpoint, every test. `data/raw/` was not
written to. The reserved prospective set was not consumed. The pinned research environment was not
modified, and the two scratch environments built while assessing OCSR feasibility were removed.

New code: `src/data/assay.py` (assay families), `src/data/protocols.py` (shared, leakage-asserting
protocols), additions to `src/data/chem.py` (the four descriptors) and `src/evaluation/metrics.py`
(ranking metrics, publication-clustered and paired intervals). New scripts for the master dataset,
the model experiments, selectivity, the Ki audit, the screening framework and literature name
extraction. 33 new tests in `tests/test_discovery_d3.py`, each pinned to a defect this stage
actually had — the sentinel in the assay-family column, the `m / z` adduct match, the HTTP 404
mislabelling, the single-class validation fold, the one-fold "interval", the vacuous gate, and
MACCS's 167th bit. `scripts/check_stage_d3_report.py` recomputes **152 values** in this report from
the result files and fails if any is absent.

**Eight defects were found by this stage's own guards rather than by inspection**, and all eight are
fixed:

| defect | what found it | section |
|---|---|---|
| a one-fold "interval" licensing a verdict | reading a verdict that could not be true | §2 |
| a single-class validation fold crashing calibration | the run died | §3.5 |
| Platt inverting and isotonic collapsing the ranking | the script's own `TOO LARGE` assertion | §3.5 |
| a one-fold selectivity verdict | the same defect, found by analogy | §4.2 |
| a sentinel string marking 19 rows assay-matched | two printed counts disagreeing | §1.4 |
| HTTP 404 reported as a transient failure | a retry that recovered nothing | §6.1 |
| footnote matches lost, and labels matched across papers | `check_stage_d3_report.py` | §6.1 |
| a "supported" gate that excluded nothing | `n_below = 0` in its own output | §7.1 |

Two of those — the Platt inversion and the vacuous gate — were found because a script asserted
something about its own output rather than only printing it. That is the pattern worth keeping.

No GPU time was spent. Nothing was screened. Nothing was pushed.
