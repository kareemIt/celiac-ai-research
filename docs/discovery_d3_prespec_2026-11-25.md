# Stage D3 prespecification: what will be compared, and what would count as an improvement

Date: 2026-11-25. Status: **fixed before any Stage D3 model was fitted.** Written against the
Stage D2 audit (`discovery_stage_d2_2026-11-25.md`) and the counts in
`results/discovery_reconciliation.csv`, with no model output in hand.

The evaluation phase's finding was that the protocol decides the conclusion (`docs/paper.md` §5.11,
§5.14). So the decision rules below are committed in writing first, and the Stage D3 report is
required to quote this file's criteria verbatim rather than restate them after the fact.

---

## 1. Four facts established before training, which constrain what can be claimed

These come from the Stage D2 data and are not model results. They are stated here because three of
them foreclose comparisons the Stage D3 brief asks for, and it is dishonest to run those
comparisons as specified and report the outcome as if it were informative.

**1.1 The IC50 dataset is not meaningfully expanded.** The committed set is 720 IC50-derived
structures. The discovery pull yields 478 exact human-TG2 IC50 structures, of which **468 are
already in the committed 720**. The true IC50 expansion is **10 structures — 1.4% of a 730-structure
union.** A comparison of "original versus expanded" on IC50 is therefore a comparison of 720 against
730. No experiment on 10 molecules can detect a performance change, and a null result must not be
reported as evidence that expansion does not help in general. It will be run (§3.1) because the
brief asks for it and because a measured null bounds the effect, but it is a null by construction.

**1.2 The expansion is Ki and covalent kinetics, and almost all of it is reserved.** Of 233 exact Ki
structures, **188 are reserved prospective** — the reserved set *is* the Ki data. The kinetic
endpoints (Kinact, Ratio, K_unspecified) carry no nM-convertible value at all: they are rate and
rate-ratio quantities in `/min`, `/M/s` and `10³/M/min`. They cannot be pooled with IC50 under any
unit conversion, and no such conversion will be attempted.

**1.3 "Same endpoint" is not the same assay, and the selectivity counts shrink when checked.** Stage
D2 counted 212 / 117 / 91 same-endpoint TG2-versus-FXIII-A / TGM1 / TGM3 pairs. Those counts include
censored values and BindingDB rows whose `assay_description` is only the target's name
(`Protein-glutamine gamma-glutamyltransferase 2`), which carries no assay information. Restricted to
**exact values measured in the same assay family on both targets**, the pairs are approximately
**69 / 71 / 12**. The exact figures are recomputed in §3.3 and reported as the operative counts.
TGM3 at ~12 pairs is below any threshold at which a model could be evaluated, and will be reported
as unavailable rather than fitted.

**1.4 Most of the 33 flagged "conflicts" are not contradictions.** Inspected individually, the
large-spread cases are **one paper reporting two different assays** — recombinant-enzyme IC50
against the same compound's IC50 *in cells*. `CDKQBMPFADMQPE` is 46 nM on recombinant TG2 by
fluorescent transamidation and 1600 nM on TG2 in HEK cells, both from CHEMBL2086255;
`CUVYSEVOHBYZIN` carries 70 nM in HREC cells, 450 nM by [1,4-¹⁴C]putrescine and 1120 nM by BAPA
incorporation, all from CHEMBL6078638. These are three quantities, not three attempts at one. The
inclusion policy in §2.3 follows from this.

---

## 2. The dataset decisions, fixed here

### 2.1 Endpoint separation

One label set per endpoint. No endpoint is converted into another, and the kinetic endpoints are
never pooled with the concentration endpoints. Normalisation is µM → nM **within** an endpoint only.

### 2.2 Assay family

Every measurement is assigned an **assay family** from its `assay_description` by a fixed rule
(`src/data/assay.py`), one of: `fluor_transamidation`, `biotin_cadaverine`, `gdh_coupled`,
`radiometric`, `colorimetric`, `cell_based`, `other`, `unspecified`. `unspecified` means the source
recorded no assay, which is the case for every BindingDB row. A pair of measurements is
**assay-comparable** only when both carry the *same non-`unspecified`* family.

### 2.3 Conflict policy for the 33 flagged structures

Applied in this order, per structure, within one endpoint:

1. **Separate by assay family first.** A cell-based value and a cell-free value are different
   quantities; they are kept as separate rows and never averaged. Cell-based measurements are
   **excluded from the TG2 potency label** and retained as a separate annotation.
2. **Within one assay family**, replicate values are aggregated by the **median of log₁₀**, which is
   the aggregation the committed set already uses.
3. **A structure whose values still span more than 1 log and still straddle the 1 µM cut after
   steps 1–2 is excluded from the classification label** and retained in the master table with
   `label_excluded_reason = "irreducible_conflict"`. It is not dropped from the dataset and not
   silently resolved toward either class.
4. A `unspecified`-family value is used only when no same-structure value from a named family
   exists for that endpoint.

The count admitted and excluded under this policy is reported, not assumed.

### 2.4 The 214 original-only structures

They are **all** from the PubChem half of the committed set (Wichka & Lai repository), which records
`CID`, `Compound_Name`, `Type=IC50`, `Value`, `Activity` and `Acqual` — but **no assay identifier,
no assay conditions and no publication reference**. The audit in §3.0 establishes, per structure,
whether a reference and an assay can be recovered. Pending that audit, they are admitted as follows:

- **Admitted** to scaffold-split classification training, because they carry a compound identity and
  an IC50 label of the same kind as the rest of the set.
- **Excluded** from publication-held-out evaluation, because with no reference they cannot be
  assigned a publication fold and would silently join whichever fold the code defaults to.
- **Excluded** from temporal evaluation, because they carry no year.
- **Excluded** from any assay-matched analysis, including all selectivity work.

This is stated now so that the asymmetry between protocols cannot later be read as a result.

### 2.5 Grouping unit

The **constitution** (InChIKey connectivity block), everywhere, as in Stage D2. No constitution may
appear in two folds of any protocol, and the check is an assertion, not an intention. For
cross-endpoint work the constraint is **cross-endpoint**: a constitution reserved under one endpoint
may not appear in a training fold of another.

### 2.6 Row order

Every model-input table is sorted by canonical SMILES via `chem.canonical_order` before fitting.
Stage "determinism" (`docs/determinism_2026-11-11.md`) showed row order alone moved a
leave-one-publication-out mean from 0.612 to 0.668, so order is pinned as a property of the
molecules.

---

## 3. The experiments, and the decision rule for each

### 3.0 Provenance audits (no model)

Reported as counts, with no pass/fail gate:

- the 214 original-only structures: reference recoverable / assay recoverable / neither;
- the 33 flagged conflicts: resolved by assay separation / resolved by aggregation / irreducible;
- reserved-set integrity: constitutions shared between the reserved set and any training pool,
  **across endpoints as well as within**.

### 3.1 Original versus expanded IC50, on identical evaluation molecules

**Design.** The evaluation molecules are fixed first and are the *same molecules* for both arms.
For each fold of each protocol, the held-out molecules E are those in the intersection of the
committed 720 and the discovery IC50 set (so E exists in both arms). Two models are then fitted:

- **original arm**: trained on committed-720 structures not in E and not sharing a constitution with E;
- **expanded arm**: trained on the master IC50 set not in E and not sharing a constitution with E.

Only the training pool differs. Reporting on a test set that changes between arms is forbidden.

**Decision rule.** The expansion is credited with an improvement only if the expanded arm's
publication-held-out AUROC exceeds the original arm's by **more than the 95% publication-clustered
bootstrap interval of the paired per-fold difference excludes zero** — i.e. the paired difference
interval must exclude 0. Given §1.1, the expected outcome is an interval straddling zero, and that
will be reported as "the IC50 expansion is too small to measure", **not** as "expansion does not
help".

**A tie is a tie.** RF AUROCs in this project are not bit-reproducible; tie flips move them by
~1e-3 (`docs/determinism_2026-11-11.md`). Differences below 0.01 AUROC will be reported as
indistinguishable regardless of sign.

### 3.2 Which model is most useful for finding inhibitors

**Models** (CPU, fixed hyperparameters, no tuning on test): `prior`/`mean` dummies, logistic
regression, random forest (500 trees), XGBoost (the project's existing `XGB` settings), and for
regression additionally ridge. Features: Morgan r2 2048 as the project's default, with atom-pair
2048 as the second descriptor because §4 of the Stage D2 report showed the applicability domain is
descriptor-dependent.

**Primary metric.** Not AUROC. The stated objective is compounds near the top of the ranking, so the
primary metric is **precision in the top 10 ranked molecules per fold (P@10)** with
publication-clustered intervals, and **enrichment factor at 5% (EF5)** as the early-enrichment
measure. AUROC, AUPRC, MCC, ECE and Brier are reported as secondary and are *not* used to pick a
model.

**Decision rule.** A model is recommended for screening only if, under **publication-held-out**
evaluation, its P@10 interval lies entirely **above the fold's class prior** — the rate a random
pick achieves. A model that beats the prior on scaffold splits but not on publication-held-out is
reported as not recommended, because publication-held-out is the protocol this project established
as the honest one.

### 3.3 Selectivity

**Verification first.** The assay-comparable pair counts of §2.2 are recomputed and reported before
any model is fitted. A target pairing with **fewer than 50 assay-comparable pairs** is declared
unavailable and not modelled. On the §1.3 estimates this retires TGM3 and keeps FXIII-A and TGM1,
both as marginal.

**Task.** Predict the log₁₀ selectivity ratio (off-target IC50 / TG2 IC50) and, as a classification
form, whether the ratio exceeds 10×.

**Comparison.** An independent single-task model per pairing against a multitask model sharing a
representation across TG2 potency and the off-target potencies. Constitution-level separation is
enforced across *all* tasks simultaneously, so a constitution in the multitask training set cannot
be in any task's test fold.

**Decision rule.** Selectivity prediction is declared "sufficiently reliable" only if the
publication-held-out Spearman correlation between predicted and measured log ratio has a
clustered 95% interval with a lower bound **above 0.3**, and the 10× classification AUROC interval
excludes 0.5. Anything less is reported as a within-series effect only, consistent with the prior in
`docs/selectivity.md`.

### 3.4 Applicability domain

No universal 0.4 Tanimoto gate. For each of Morgan r2, Morgan r3, atom pair and MACCS, the
nearest-neighbour similarity of each held-out molecule to its own training fold is recorded against
the realised **ranking** performance, and the domain is reported as a **curve of P@10 and AUROC
against similarity decile**, with the sample size and clustered interval at each decile. A threshold
is proposed only where the curve supports one, and is always stated as descriptor-plus-threshold.

Per Stage D2 §4, a gate justified by error *rate* is explicitly rejected: outside the Morgan r2 gate
the error rate was *lower* (0.087 against 0.222) while AUROC collapsed to 0.29. The gate must be
justified by ranking performance.

### 3.5 Quantitative potency

Regression on log₁₀(IC50 in nM) over exact values only. Censored values are excluded from the
regression target and reported separately; no censored value is imputed at its bound. Reported:
RMSE, MAE, Spearman, and the fraction of predictions within 1 log. Decision rule: regression is
usable for ranking if publication-held-out Spearman's clustered lower bound exceeds 0.3.

### 3.6 Calibration

Fitted on a validation fold only, never on test, with the existing `src/evaluation/calibration.py`
(`none` / `temperature` / `platt` / `isotonic`). Reported as ECE and Brier before and after. A
calibrator is adopted only if it improves validation NLL; since every calibrator here is monotone,
no ranking metric may change materially, and a changed AUROC is treated as a bug.

---

## 4. Uncertainty

**Publication-clustered bootstrap**, 1000 resamples, resampling **whole publications with
replacement** and recomputing the metric. The unit of resampling is the publication because
`docs/paper.md` §5.20 established that the class prior varies by publication, so molecule-level
bootstrap understates the interval. Intervals are percentile 2.5 / 97.5.

Where a metric is undefined in a fold (one class present, which publication-held-out folds do have),
that fold contributes nothing to the metric and the number of contributing folds is reported
alongside it. Metrics are computed **per fold and then pooled**, never over pooled predictions.

---

## 5. What Stage D3 may not claim

1. That a retrospectively constructed held-out set is a prospective experiment.
2. That a difference smaller than its clustered interval, or smaller than 0.01 AUROC, is a
   difference.
3. That a performance change is caused by dataset expansion if the evaluation molecules differ
   between arms.
4. That matching endpoint names make two measurements comparable.
5. That a molecule is inside the applicability domain on the strength of a threshold that has not
   been justified by a measured ranking curve on that descriptor.
6. That predicted potency, measured potency and unknown potency are the same kind of fact. Every
   candidate table must carry the provenance of every value.
7. That potency in one assay is therapeutic promise. `docs/adme_analysis.md` and
   `docs/zed1227_analysis.md` established that gut-restricted exposure and selectivity are the axes
   that distinguish ZED1227, and an irreversible inhibitor's apparent IC50 falls with assay
   duration, so cross-assay potency comparisons are not like-for-like.

---

## 6. Compute budget

CPU only. No GPU training, no large-scale screening, no docking. The pinned research environment is
not modified; any optical structure recognition runs in a separate environment or not at all.
