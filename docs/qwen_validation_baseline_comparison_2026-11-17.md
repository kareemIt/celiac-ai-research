# Does Qwen add anything over rf/xgb/logreg when every decision is made on validation data? — 2026-11-17

**No model was trained or fine-tuned, no GPU was used, no new predictions were generated, and no
file under `results/` was modified.** Everything comes from
`results/sota_valid_preds_tg2v2.csv`, `results/sota_preds_tg2v2.csv`,
`results/jev_qlora_preds_tg2v2.csv`, `results/jev_qlora_epochs_tg2v2.csv` and
`results/splits_tg2v2.csv`, all already committed, via
`scripts/analyse_valid_baseline_comparison.py` (outputs: `results/qvb_*.csv`, fourteen new files,
nothing overwritten). Tests: `tests/test_valid_baseline_comparison.py`, 15 tests.

> **Reproducibility of the Qwen arm — added 2026-11-18.** The Qwen predictions this document reads
> come from a run made **without `--deterministic`**, so they are not bit-reproducible: a
> deterministic re-run of seed 0 matches the base model exactly and then diverges, selecting a
> different epoch and moving test AUROC by 0.028
> ([`qwen_20_seed_feasibility_2026-11-17.md`](qwen_20_seed_feasibility_2026-11-17.md) §1). The
> baseline arms are unaffected and are reproducible. Every number here correctly describes the
> artifacts it was computed from, and they are preserved.
>
> **One conclusion needs restating because of this, and it is in §2.3 and §6.** Qwen's mean AUROC
> deficit against XGBoost is **0.0246**, and the Qwen arm's own documented run-to-run spread is
> **0.028** — so on AUROC those two models are **not separable against the training
> nondeterminism**, independently of seed count. §2.3 and §6 question 1 already decline to claim
> that comparison, citing the seed count and Holm p = 0.32; that conclusion stands, but its stated
> reason was incomplete. The Brier comparison is better placed (gap 0.0353, 10/10 seeds, Holm
> p = 0.006) and is robust to *seed sampling*; its robustness to a re-draw of the training noise is
> untested. See §7 item 9.

## Verdict first

**No. On the ten seeds where a paired comparison is possible, Qwen adds no measurable value over
the traditional baselines, and no cascade built on validation-frozen thresholds beats the baseline
it is paired with.** Three findings, in descending order of how firmly they are established:

1. **Qwen loses outright on accuracy, and validation says so too.** Test AUROC: XGBoost 0.882,
   logistic regression 0.870, Qwen (rule in force) 0.857, random forest 0.854, Qwen (committed arm)
   0.844. The validation fold ranks the baselines above Qwen as well (xgb 0.845, rf 0.844 vs Qwen
   0.834 / 0.821), so this is not an artifact of which fold was scored. On Brier score XGBoost beats
   Qwen on **10 of 10 seeds** (Holm-adjusted p = 0.006).
2. **Every validated cascade is at best neutral and usually worse.** Qwen gating a baseline (designs
   A and B) never beats the fallback alone at any target coverage: Δ runs from 0.000 at 10% coverage
   to −0.010 at 40%, and 0 of 10 seeds improve. A baseline gating Qwen (designs C and D, now
   evaluable off-test for the first time) beats *Qwen alone* but is strictly worse than *the gate
   alone* — XGBoost-gated: −0.041 to −0.020 error, 1–2 of 10 seeds better, unadjusted p = 0.008.
3. **The reason is unchanged from `qwen_selective_cascade_2026-11-17.md`, and now holds under an
   honest gate.** At the validation-frozen 20% cut the gate and the fallback produce **the same
   classification on every accepted molecule in 39 of 40 (gate, fallback, seed) cells** — one single
   disagreement, in seed 7. A cascade cannot change an outcome where the two models agree.

And one finding that applies to *every model in the comparison*, not just Qwen:

4. **Confidence ordering does not transfer from validation to test here.** The Spearman correlation
   between a seed's validation AURC and its test AURC is between −0.39 and −0.01 for all five
   models, none significant. A cut frozen at 20% validation coverage realizes 25%–35% test coverage
   on average, with per-seed outcomes from 4% to 78%. That is a property of 49–97-molecule folds,
   not of Qwen.

The one number that previously looked favourable — Qwen's 2.1% selective error at 20% coverage — is
reproduced here (§2.5) and remains an oracle quantity: at matched oracle coverage Qwen beats
XGBoost on 4 of 10 seeds, Holm p = 0.63. Under a validated gate it becomes 4.3% error at 25%
realized coverage, against XGBoost's 7.6% at 29% — two different coverages, so not directly
comparable, which is §3's point rather than a win for either.

---

## 1 Methods and artifact provenance

### 1.1 What is new since the cascade document

`docs/qwen_selective_cascade_2026-11-17.md` §3 could gate the baselines only on the test fold,
because `run_sota.py` computed validation probabilities inside its tuning loop and discarded them
(`docs/baseline_validation_prediction_storage_2026-11-17.md` §1). The collection run under
`--no-test-preds` wrote `results/sota_valid_preds_tg2v2.csv`. Three things become possible:

| question | before | now |
|---|---|---|
| baseline metrics on validation only | not evaluable | §2 |
| validation-frozen threshold for rf/xgb/logreg | oracle-only | §3 |
| designs C and D (baseline gate → Qwen fallback) | oracle-only | §4 |

Designs A and B were already validated in that document and are reproduced here with the same
numbers; this document supersedes its §3 "baseline-gated" table, which was oracle-only.

### 1.2 Artifacts

| file | role | provenance |
|---|---|---|
| `sota_valid_preds_tg2v2.csv` | logreg/rf/xgb validation probabilities | commit `c458ef3`, collection run, 4,374 rows |
| `sota_preds_tg2v2.csv` | the same three models' test probabilities | committed, unchanged, `git diff` empty |
| `jev_qlora_preds_tg2v2.csv` | Qwen committed arm, both folds | committed, unchanged |
| `jev_qlora_epochs_tg2v2.csv` | per-epoch predictions, for the frozen `valid_auroc` epoch rule | committed, unchanged |
| `splits_tg2v2.csv` | the frozen scaffold folds, the reference for every check | committed, unchanged |

### 1.3 Phase-1 verification

Sixteen checks, run as **assertions inside the analysis** rather than as prose, so a future run that
breaks one fails at the top instead of producing a quietly wrong table
(`qvb_artifacts.csv`; `tests/test_valid_baseline_comparison.py` asserts the assertion fires on a
single flipped label). All sixteen pass:

| check | value | expected |
|---|---|---|
| validation rows | 4,374 | 3 models × 20 seeds |
| models / seeds / splits / fold values | 3 / 20 / 1 (`scaffold`) / 1 (`valid`) | as documented |
| duplicate (model, split, seed, smiles) rows | 0 | 0 |
| probabilities outside [0, 1], or nan | 0 | 0 |
| recorded decision thresholds / selection metrics | 1 (`0.5`) / 1 (`valid_auroc`) | 1 / 1 |
| (model, seed) cells whose molecules differ from the split file | 0 | 0 |
| (model, seed) cells whose **row order** differs from the split file | 0 | 0 |
| label disagreements with the split file | 0 | 0 |
| validation/test molecule overlap within a fold | 0 | 0 |
| (model, fold, seed) cells incompatible with Qwen's molecules or labels | 0 | 0 |
| seeds pairable between Qwen and the baselines | 10 | `[0…9]` |
| baseline seeds with no Qwen counterpart | 10 | `[10…19]` |

Molecule ids and labels are checked against `splits_tg2v2.csv` itself, not against another
prediction file, so the check cannot be satisfied by two files being consistently wrong together.
Row order is checked as well as set membership, because `docs/determinism_2026-11-11.md` and
`docs/row_order_and_ranking_stability_2026-11-12.md` establish that row order moves this project's
numbers.

### 1.4 Which seeds can be paired, and which cannot

**Pairable: scaffold seeds 0–9 only.** Qwen was run on those ten; the baselines also cover 10–19.
For those ten, the baselines' validation folds and test folds are **identical sets with identical
labels** to Qwen's, verified per seed. Every paired table in this document is on those ten seeds.
Seeds 10–19 appear only in §1.3's count; using them anywhere else would compare models on different
molecules.

Fold sizes, for reading the resolution of every statistic below:

| seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| validation molecules | 97 | 76 | 59 | 92 | 73 | 85 | 71 | 61 | 68 | 59 |
| test molecules | 42 | 68 | 70 | 51 | 71 | 57 | 72 | 72 | 69 | 66 |
| test positives | 26 | 54 | 52 | 19 | 45 | 28 | 30 | 56 | 35 | 39 |

### 1.5 Missing predictions and incompatibilities

| gap | consequence |
|---|---|
| No validation predictions for `chemberta_frozen`, `molformer_frozen`, `chemberta_ft`, `tabpfn`, `chemprop`, `chemprop_rdkit`, `chemeleon` | the comparison covers **three** traditional baselines, not ten. XGBoost is the strongest entrant on this target in `docs/sota_comparison.md`, so the best baseline is present; the comparison is not a survey. |
| Validation predictions exist for `scaffold` only | no validated threshold work is possible on `scaffold_pub` or `paper_lopo`. Qwen also has only `scaffold`, so this costs nothing here but blocks the protocol-sensitivity check. |
| Qwen covers 10 seeds, baselines 20 | halves the already small seed count for every paired test. |
| Stored `p` is the **selected** configuration's | correct for this purpose, but it means the stored vector cannot be used to re-derive the tuning decision, only to reuse it. |

No incompatibility was found: zero label disagreements, zero molecule mismatches, zero overlap.

### 1.6 Conventions

- **Oracle vs validated.** *Oracle* = a coverage or threshold read off the test fold being scored.
  Reported only as a labelled ceiling. *Validated* = an absolute cut on |p − 0.5| taken from the
  model's **own validation fold**, frozen, then applied to test, with whatever coverage results.
  A test pins this by permuting every test label and asserting the frozen cuts are unchanged.
- **Confidence is |p − 0.5|**, which for two classes is monotone in max-class-probability and in
  |logit| alike, so the three candidate definitions give one answer.
- **Qwen has two arms.** `qwen_frozen_rule` is the arm **in force** (the `valid_auroc` epoch rule in
  `src/evaluation/epoch_rule.py`); `qwen_qlora` is the committed `valid_brier` arm. Primary results
  use the arm in force; both are reported, since the committed arm is what earlier documents quote.
- **Uncertainty is a bootstrap over the ten seeds**, 4,000 resamples, never over molecules.
  Molecules inside a seed share a model, and `docs/row_order_and_ranking_stability_2026-11-12.md` §7
  shows pooling them manufactures significance.
- **Ties** in Qwen's bf16-quantised log-odds are broken at random and averaged over 200 draws.

---

## 2 Individual model evaluation

`qvb_standing.csv`, `qvb_standing_per_seed.csv`, `qvb_reliability.csv`. Means over the ten pairable
seeds. **Test and validation are reported in separate blocks and no test label was used to select
anything in this document.**

### 2.1 Test fold

| model | AUROC | AUPRC | Brier | ECE | MCC | reliability | resolution |
|---|---|---|---|---|---|---|---|
| **xgb** | **0.8819** | **0.9267** | **0.1241** | **0.1438** | **0.6327** | 0.0327 | 0.1294 |
| logreg | 0.8702 | 0.9180 | 0.1404 | 0.1724 | 0.5777 | 0.0463 | 0.1275 |
| qwen_frozen_rule | 0.8573 | 0.9065 | 0.1594 | 0.1689 | 0.5501 | 0.0461 | 0.1070 |
| rf | 0.8542 | 0.9068 | 0.1284 | 0.1568 | 0.6076 | 0.0386 | **0.1311** |
| qwen_qlora | 0.8437 | 0.8937 | 0.1623 | 0.1634 | 0.5385 | 0.0467 | 0.1062 |

### 2.2 Validation fold

| model | AUROC | AUPRC | Brier | ECE | MCC |
|---|---|---|---|---|---|
| **xgb** | **0.8454** | **0.8626** | **0.1663** | 0.1870 | 0.5364 |
| rf | 0.8440 | 0.8609 | 0.1674 | 0.2018 | **0.5462** |
| qwen_frozen_rule | 0.8338 | 0.8505 | 0.1980 | 0.1933 | 0.4885 |
| qwen_qlora | 0.8207 | 0.8406 | 0.1930 | **0.1887** | 0.4831 |
| logreg | 0.8189 | 0.8359 | 0.1851 | 0.1943 | 0.4709 |

**The two folds agree on the thing that matters.** XGBoost is first on both. Qwen is third or lower
on both. The only reordering is logreg, which is second on test and last on validation — its test
standing rests heavily on seed 0 (AUROC 0.986 on a 42-molecule fold).

### 2.3 Paired against the Qwen arm in force

Positive = Qwen ahead. Bootstrap CI over seeds; Wilcoxon signed-rank on the ten paired differences;
Holm applied within fold and metric over the three baselines.

| fold | baseline | ΔAUROC | 95% CI | Qwen better on | p | p (Holm) | ΔBrier | Qwen better on | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| test | logreg | −0.0129 | [−0.039, +0.012] | 4/10 | 0.43 | 0.86 | −0.0190 | 3/10 | 0.19 |
| test | rf | +0.0031 | [−0.026, +0.033] | 5/10 | 0.85 | 0.86 | −0.0309 | 1/10 | **0.020** |
| test | xgb | −0.0246 | [−0.048, **−0.001**] | 2/10 | 0.11 | 0.32 | −0.0353 | **0/10** | **0.006** |
| valid | logreg | +0.0149 | [+0.000, +0.032] | 6/10 | 0.19 | 0.58 | −0.0129 | 3/10 | 0.32 |
| valid | rf | −0.0102 | [−0.040, +0.014] | 5/10 | 0.77 | 0.77 | −0.0306 | 1/10 | 0.055 |
| valid | xgb | −0.0116 | [−0.030, +0.005] | 5/10 | 0.28 | 0.58 | −0.0317 | 1/10 | 0.041 |

**No comparison favours Qwen.** The one interval excluding zero in Qwen's favour is ΔAUROC against
logreg on validation, at +0.015 with an upper bound of +0.032 and p = 0.19 — a seed-count artifact,
not a finding. Against it: XGBoost's Brier advantage is 10/10 seeds and survives Holm.

### 2.4 Calibration and reliability

Pooled over the ten seeds (a single fold has 42–97 molecules, so per-seed bins are unreadable).
`gap` = observed positive rate − mean predicted probability; positive = under-confident.

| fold | bin | logreg | qwen_frozen | qwen_qlora | rf | xgb |
|---|---|---|---|---|---|---|
| test | [0.0,0.2) | +0.115 | +0.162 | +0.173 | +0.037 | +0.088 |
| test | [0.2,0.4) | +0.030 | +0.069 | +0.116 | +0.003 | +0.115 |
| test | [0.4,0.6) | −0.008 | +0.032 | +0.046 | +0.040 | +0.065 |
| test | [0.6,0.8) | +0.103 | +0.070 | +0.046 | +0.164 | −0.076 |
| test | [0.8,1.0) | −0.019 | −0.063 | −0.032 | +0.016 | −0.013 |
| valid | [0.0,0.2) | +0.104 | +0.115 | +0.141 | +0.090 | +0.095 |
| valid | [0.2,0.4) | −0.004 | −0.112 | −0.108 | −0.187 | −0.143 |
| valid | [0.4,0.6) | −0.202 | −0.136 | −0.061 | −0.071 | −0.188 |
| valid | [0.6,0.8) | −0.141 | −0.231 | −0.149 | −0.026 | −0.226 |
| valid | [0.8,1.0) | −0.063 | −0.168 | −0.143 | −0.030 | −0.073 |

Two things to read from this. **Every model is over-confident on validation and much less so on
test** — the validation folds are simply harder (overall error 0.22–0.26 against 0.16–0.21 on test).
That single fact drives the whole threshold-transfer failure in §4: a cut calibrated on a harder
fold accepts too much of an easier one. And **Qwen's calibration deficit is a resolution deficit,
not only a reliability one**: its reliability term (0.046) matches logreg's (0.046) while its
resolution (0.106–0.107) is the worst of the five (xgb 0.129, rf 0.131). Recalibration cannot
recover resolution, which is consistent with `qwen_performance_gap_2026-11-17.md` §2 finding that
validation-fitted recalibration failed.

### 2.5 Risk-coverage and AURC

Selective error on the most confident fraction of each fold. On **test** this is the oracle top-k
convention — a ceiling. On **validation** the same construction uses no test label at all, so it is
an honest description of each model's confidence ordering; §4 is what tests whether that ordering
survives the move to test.

**Test fold (ORACLE — ceiling only):**

| model | 10% | 20% | 30% | 40% | 50% | 60% | 80% | 100% | **AURC** |
|---|---|---|---|---|---|---|---|---|---|
| qwen_qlora | **0.0143** | **0.0214** | 0.0431 | 0.0631 | 0.0964 | 0.1302 | 0.1628 | 0.2070 | 0.1066 |
| qwen_frozen_rule | 0.0429 | 0.0405 | 0.0600 | 0.0775 | 0.0997 | 0.1172 | 0.1479 | 0.2034 | 0.1082 |
| logreg | 0.0636 | 0.0830 | 0.0733 | 0.0809 | 0.0881 | 0.0990 | 0.1187 | 0.1898 | 0.1036 |
| rf | 0.0714 | 0.0797 | 0.0813 | 0.1001 | 0.0952 | 0.1069 | 0.1189 | 0.1726 | 0.1070 |
| xgb | 0.0167 | 0.0602 | **0.0599** | **0.0787** | **0.0863** | **0.0950** | **0.1109** | **0.1624** | **0.0911** |

**Validation fold (no test label used):**

| model | 10% | 20% | 30% | 40% | 50% | 60% | 80% | 100% | **AURC** |
|---|---|---|---|---|---|---|---|---|---|
| qwen_frozen_rule | **0.0278** | 0.0604 | 0.1008 | 0.1268 | 0.1384 | 0.1628 | 0.2098 | 0.2507 | 0.1505 |
| qwen_qlora | 0.0630 | 0.0787 | 0.1182 | 0.1328 | 0.1390 | 0.1611 | 0.2076 | 0.2489 | 0.1562 |
| logreg | 0.1484 | 0.0838 | 0.1040 | 0.1152 | 0.1614 | 0.1912 | 0.2266 | 0.2630 | 0.1713 |
| rf | 0.0698 | 0.0864 | 0.1067 | 0.1276 | 0.1282 | 0.1430 | **0.1702** | **0.2187** | 0.1397 |
| xgb | 0.0810 | **0.0760** | **0.0892** | **0.0987** | **0.1197** | **0.1436** | 0.1853 | 0.2225 | **0.1369** |

**XGBoost has the lowest AURC on both folds** — 0.0911 on test, 0.1369 on validation. Qwen's
advantage exists only at the two leftmost points of the test curve, which is where a fold holds 4–14
molecules and the statistic is "zero or one error". The paired test at matched coverage
(`qvb_risk.csv`) confirms it is not a finding: at 20% coverage Qwen beats XGBoost on 4/10 seeds
(Δ = +0.020, CI [−0.028, +0.070], Holm p = 0.63); at 80% and 100% coverage XGBoost beats Qwen on
0/10 and 1/10 seeds (Δ = −0.037 and −0.041, Holm p = 0.012 and 0.023).

### 2.6 Error rates at 10–50% coverage, validated

What an operator could actually obtain, with the cut frozen on validation (§3 for the method). The
coverage column is the **realized** test coverage, not the target.

| model | target 10% | 20% | 30% | 40% | 50% |
|---|---|---|---|---|---|
| qwen_frozen_rule | 0.033 @ 0.128 | 0.043 @ 0.252 | 0.071 @ 0.380 | 0.090 @ 0.519 | 0.103 @ 0.604 |
| qwen_qlora | 0.015 @ 0.125 | 0.043 @ 0.248 | 0.050 @ 0.364 | 0.108 @ 0.509 | 0.110 @ 0.591 |
| logreg | 0.077 @ 0.174 | 0.095 @ 0.310 | 0.077 @ 0.466 | 0.090 @ 0.572 | 0.105 @ 0.636 |
| rf | 0.064 @ 0.124 | 0.053 @ 0.353 | 0.080 @ 0.455 | 0.094 @ 0.554 | 0.092 @ 0.613 |
| xgb | 0.174 @ 0.131 | 0.076 @ 0.286 | 0.083 @ 0.489 | 0.100 @ 0.600 | 0.098 @ 0.663 |

Qwen's validated numbers are the lowest at most targets, but at coverages the models do not share:
at target 30% Qwen accepts 38% of the fold at 7.1% error while XGBoost accepts 49% at 8.3%. The
figures are not comparable at face value, which is exactly what §3's coverage-gap column measures.
XGBoost's 0.174 at target 10% is one seed accepting 2 molecules and getting one wrong; its CI is
[0.017, 0.424].

---

## 3 Validation-to-test threshold transfer

`qvb_transfer.csv`, `qvb_transfer_per_seed.csv`, `qvb_order_transfer.csv`.

### 3.1 How the threshold is determined, and why that is hard here

For each model and seed: sort the **validation** fold by |p − 0.5|, take the cut at the target
coverage quantile, **freeze it**, apply it to test. The test fold decides nothing. Realized test
coverage is an outcome.

With 49–97 validation molecules, a target coverage is resolvable only to about 1/n. A target of 10%
on a 59-molecule fold means "keep the 6 most confident", and the cut lands wherever the 6th happens
to sit — which, for Qwen, is on a 1/32 log-odds grid where several molecules may tie. No smoothing,
interpolation or pooling across seeds was applied: a cut is per model per seed, which is the only
version an operator could actually deploy. The alternative — pooling the ten validation folds to get
one cut — would mix models trained on different training sets and is not done.

### 3.2 Realized coverage and error

| model | target | valid coverage | **test coverage** (SD) | |gap| | valid error | **test error** | 95% CI | full-fold error | seeds where selection helped |
|---|---|---|---|---|---|---|---|---|---|
| qwen_frozen_rule | 0.1 | 0.106 | **0.128** (0.09) | 0.063 | 0.028 | 0.033 | [0.000, 0.090] | 0.203 | 10/10 |
| qwen_frozen_rule | 0.2 | 0.212 | **0.252** (0.16) | 0.127 | 0.067 | 0.043 | [0.008, 0.083] | 0.203 | 10/10 |
| qwen_frozen_rule | 0.3 | 0.312 | 0.380 (0.22) | 0.190 | 0.097 | 0.071 | [0.021, 0.125] | 0.203 | 9/10 |
| qwen_frozen_rule | 0.5 | 0.519 | 0.604 (0.23) | 0.214 | 0.142 | 0.103 | [0.047, 0.165] | 0.203 | 10/10 |
| qwen_qlora | 0.2 | 0.208 | 0.248 (0.16) | 0.134 | 0.084 | 0.043 | [0.008, 0.083] | 0.207 | 10/10 |
| logreg | 0.2 | 0.206 | 0.310 (0.15) | 0.134 | 0.081 | 0.095 | [0.047, 0.144] | 0.190 | 10/10 |
| rf | 0.2 | 0.202 | **0.353** (0.25) | 0.227 | 0.085 | 0.053 | [0.011, 0.104] | 0.173 | 9/10 |
| xgb | 0.2 | 0.204 | 0.286 (0.16) | 0.138 | 0.075 | 0.076 | [0.026, 0.131] | 0.162 | 9/10 |

(Full table, all five models × five targets, in `qvb_transfer.csv`.)

**Three things are established here.**

1. **Transfer is systematically biased upward for every model.** Realized test coverage exceeds the
   target in every one of the 25 model × target cells. The cause is §2.4: the validation folds are
   harder, so a cut calibrated there is too permissive on test. This is not a Qwen defect.
2. **It is unstable, not merely biased.** Per-seed realized coverage at target 20%:

   | seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
   |---|---|---|---|---|---|---|---|---|---|---|
   | qwen_frozen_rule | 0.31 | 0.13 | 0.11 | 0.20 | 0.37 | 0.14 | 0.24 | 0.53 | 0.04 | 0.46 |
   | rf | 0.59 | 0.12 | 0.06 | 0.57 | 0.34 | 0.12 | 0.35 | 0.78 | 0.13 | 0.47 |
   | xgb | 0.26 | 0.12 | 0.06 | 0.41 | 0.35 | 0.19 | 0.25 | 0.51 | 0.17 | 0.53 |

   A "20% coverage" policy delivers between 4% and 78% of the fold depending on which scaffold split
   you happen to be on. No operational promise can be made from this.
3. **Qwen's threshold transfers the most tightly of the five** — mean |gap| 0.063 at target 10% and
   0.127 at 20%, against rf's 0.089 and 0.227. This is the one dimension on which Qwen is best. It
   is worth recording and it is not worth deploying: the absolute gap is still 13 percentage points
   of coverage at a 20-point target, and §4 shows the better-transferring gate still cannot improve
   a cascade.

### 3.3 Does the ordering transfer at all?

Independent of any threshold: does a seed on which the model's confidence ordering is *good* on
validation have a good ordering on test? Spearman over the ten seeds of per-seed AURC:

| model | valid AURC | test AURC | Spearman ρ (valid, test) | p |
|---|---|---|---|---|
| qwen_frozen_rule | 0.1505 | 0.1082 | −0.394 | 0.26 |
| qwen_qlora | 0.1562 | 0.1066 | −0.224 | 0.53 |
| logreg | 0.1713 | 0.1036 | −0.321 | 0.37 |
| rf | 0.1397 | 0.1070 | −0.139 | 0.70 |
| xgb | 0.1369 | 0.0911 | −0.006 | 0.99 |

**No model shows positive transfer.** Every point estimate is ≤ 0 and none is significant. With ten
seeds this is "not identified" rather than "negative": the CI on a Spearman of 10 pairs spans
roughly ±0.64. But it means the honest answer to "will this fold's confidence ordering be good on
test?" is, for all five models, *unknown*.

---

## 4 Complementarity and cascades

`qvb_cascades.csv`, `qvb_cascades_per_seed.csv`, `qvb_overlap.csv`, `qvb_overlap_per_seed.csv`.

Designs, as requested: **A** Qwen gate → XGBoost fallback, **B** Qwen gate → RF fallback,
**C** XGBoost gate → Qwen fallback, **D** RF gate → Qwen fallback. Each is run with both Qwen arms,
so eight (gate, fallback) pairs. **Every design and every comparator is scored on the entire test
fold**, so the molecules are identical by construction (asserted per seed). Accepted molecules take
the gate's decision; the rest take the fallback's.

### 4.1 Designs A and B — Qwen gating a baseline (VALIDATED)

Positive Δ = the cascade beats that model used alone. `qwen_frozen_rule` gate shown; the committed
arm is in the CSV and is the same or worse.

| fallback | target | realized coverage | cascade error | fallback alone | **Δ vs fallback** | 95% CI | better on | gate alone | Δ vs gate alone |
|---|---|---|---|---|---|---|---|---|---|
| xgb | 0.1 | 0.128 | 0.1624 | 0.1624 | **0.0000** | [0.000, 0.000] | 0/10 | 0.2034 | +0.041 |
| xgb | 0.2 | 0.252 | 0.1638 | 0.1624 | −0.0014 | [−0.004, 0.000] | 0/10 | 0.2034 | +0.040 |
| xgb | 0.3 | 0.380 | 0.1666 | 0.1624 | −0.0042 | [−0.013, 0.000] | 0/10 | 0.2034 | +0.037 |
| xgb | 0.4 | 0.519 | 0.1698 | 0.1624 | −0.0073 | [−0.018, 0.000] | 0/10 | 0.2034 | +0.034 |
| xgb | 0.5 | 0.604 | 0.1691 | 0.1624 | −0.0067 | [−0.021, +0.005] | 2/10 | 0.2034 | +0.034 |
| rf | 0.1 | 0.128 | 0.1726 | 0.1726 | **0.0000** | [0.000, 0.000] | 0/10 | 0.2034 | +0.031 |
| rf | 0.2 | 0.252 | 0.1740 | 0.1726 | −0.0014 | [−0.004, 0.000] | 0/10 | 0.2034 | +0.030 |
| rf | 0.3 | 0.380 | 0.1767 | 0.1726 | −0.0042 | [−0.013, 0.000] | 0/10 | 0.2034 | +0.027 |
| rf | 0.5 | 0.604 | 0.1733 | 0.1726 | −0.0008 | [−0.011, +0.007] | 2/10 | 0.2034 | +0.030 |

**Exactly zero at 10% coverage, and negative everywhere above it.** The Δ-vs-gate-alone column is
positive only because the cascade is mostly the fallback: routing 87% of the fold to a better model
improves on the worse model, which is arithmetic, not complementarity.

### 4.2 Designs C and D — a baseline gating Qwen (VALIDATED — new)

This is the comparator `qwen_selective_cascade_2026-11-17.md` could only run as an oracle.

| gate | target | realized coverage | cascade error | **gate alone** | **Δ vs gate alone** | 95% CI | better on | p | Qwen alone | Δ vs Qwen |
|---|---|---|---|---|---|---|---|---|---|---|
| xgb | 0.1 | 0.131 | 0.2034 | 0.1624 | **−0.0410** | [−0.062, −0.020] | 1/10 | **0.008** | 0.2034 | 0.0000 |
| xgb | 0.2 | 0.286 | 0.2020 | 0.1624 | **−0.0396** | [−0.059, −0.019] | 1/10 | **0.008** | 0.2034 | +0.0014 |
| xgb | 0.3 | 0.489 | 0.1903 | 0.1624 | **−0.0278** | [−0.043, −0.013] | 1/10 | **0.012** | 0.2034 | +0.0131 |
| xgb | 0.4 | 0.600 | 0.1883 | 0.1624 | **−0.0258** | [−0.042, −0.009] | 2/10 | **0.014** | 0.2034 | +0.0151 |
| xgb | 0.5 | 0.663 | 0.1827 | 0.1624 | −0.0202 | [−0.035, −0.005] | 2/10 | 0.055 | 0.2034 | +0.0208 |
| rf | 0.1 | 0.124 | 0.2048 | 0.1726 | −0.0322 | [−0.054, −0.010] | 2/10 | 0.074 | 0.2034 | −0.0014 |
| rf | 0.2 | 0.353 | 0.1979 | 0.1726 | −0.0253 | [−0.046, −0.006] | 2/10 | 0.121 | 0.2034 | +0.0056 |
| rf | 0.3 | 0.455 | 0.1941 | 0.1726 | −0.0215 | [−0.041, −0.004] | 2/10 | 0.148 | 0.2034 | +0.0093 |
| rf | 0.5 | 0.613 | 0.1789 | 0.1726 | −0.0063 | [−0.026, +0.009] | 4/10 | 0.97 | 0.2034 | +0.0245 |

**Mixing Qwen into XGBoost measurably hurts XGBoost.** Every interval against the gate alone
excludes zero, 1–2 of 10 seeds improve, and the unadjusted Wilcoxon p is 0.008–0.014. (After Holm
over the twenty cells in this design family nothing reaches 0.05 — see §5.3 on power; the sign and
the seed counts carry the finding, not the p-value.) The apparent improvement "vs Qwen alone"
(+0.005 to +0.025) is the same arithmetic as in §4.1 in the other direction.

### 4.3 Oracle ceiling (NOT DEPLOYABLE)

Thresholds read off the test fold, for completeness. Qwen-gated: Δ vs fallback alone is **0.0000 at
10–30% coverage** for both fallbacks and both arms, +0.004 to +0.005 at 40–50% on 2/10 seeds.
Baseline-gated: XGBoost gate at 50% coverage, +0.0122 against Qwen alone on 5/10 seeds, which
reproduces the one interval-excluding-zero result of the previous document and remains an
improvement on the *worse* model only. **Even the oracle ceiling for designs A and B is zero at the
coverages of interest.** There is no threshold-selection improvement left to find.

### 4.4 Why: the cascade routes, it does not correct

At the **validation-frozen 20% cut**, per seed, means over the ten seeds:

| gate | fallback | accepted | **disagreements on accepted** | seeds with ≥1 | disagreements on whole fold | Jaccard of accepted sets | shared errors (fold) | gate corrects fallback | fallback corrects gate | gate err on accepted | fallback err on accepted | φ(errors) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen_frozen | rf | 16.2 | **0.1** | **1/10** | 5.2 | 0.496 | 9.7 | 1.6 | **3.6** | 0.0427 | 0.0401 | 0.714 |
| qwen_frozen | xgb | 16.2 | **0.1** | **1/10** | 6.2 | 0.465 | 8.9 | 1.8 | **4.4** | 0.0427 | 0.0401 | 0.641 |
| qwen_qlora | rf | 16.0 | **0.1** | 1/10 | 5.1 | 0.457 | 9.9 | 1.4 | 3.7 | 0.0426 | 0.0399 | 0.743 |
| qwen_qlora | xgb | 16.0 | **0.1** | 1/10 | 6.1 | 0.425 | 9.1 | 1.6 | 4.5 | 0.0426 | 0.0399 | 0.672 |
| rf | qwen_frozen | 21.8 | 0.6 | 1/10 | 5.2 | 0.496 | 9.7 | 3.6 | 1.6 | 0.0525 | 0.0597 | 0.714 |
| xgb | qwen_frozen | 18.2 | 0.1 | 1/10 | 6.2 | 0.465 | 8.9 | 4.4 | 1.8 | 0.0761 | 0.0788 | 0.641 |

**The mechanism, in four facts.**

1. **The cascade almost never has anything to decide.** On the molecules a Qwen gate accepts, Qwen
   and the fallback classify identically in 39 of 40 (gate, fallback, seed) cells — the single
   exception is seed 7. A cascade can only alter an outcome where the two models disagree, so
   cascade error ≈ fallback error as an identity, not a statistical result. The cascade document's
   finding survives the move from an oracle gate to a validated one; the validated gate accepts
   *more* molecules (16.2 against 12.9) and still finds no disagreement.
2. **The models do disagree — just not there.** 5–6 molecules per fold overall, and the accepted
   sets genuinely differ (Jaccard 0.43–0.50, 5–6 molecules accepted by Qwen that the baseline's own
   cut would reject). Qwen's confidence ordering is distinct; it has no decision consequences.
3. **Where they disagree, the baseline is usually the right one.** Per fold, the baseline corrects
   Qwen on 3.6–4.5 molecules; Qwen corrects the baseline on 1.4–1.8. The ratio is 2–3 to 1 against
   Qwen.
4. **The errors are heavily shared.** φ(errors) 0.64–0.74, 8.9–9.9 shared errors per ~64-molecule
   fold. There is little independent signal to combine.

---

## 5 Statistical rigor

### 5.1 What is paired with what

Every comparison is **paired within a seed on identical molecules with identical labels** (§1.3,
asserted). The unit of analysis is the seed: ten per comparison. Molecules are never treated as
independent — a seed contributes one number to every test, and bootstrap resampling is over the ten
seeds, not over the ~640 molecule-seed rows. `docs/row_order_and_ranking_stability_2026-11-12.md` §7
is why.

### 5.2 Per-seed results

Per-seed test AUROC (`qvb_standing_per_seed.csv`; validation in the same file):

| seed | logreg | qwen_frozen | qwen_qlora | rf | xgb |
|---|---|---|---|---|---|
| 0 | 0.986 | 0.952 | 0.952 | 0.923 | 0.986 |
| 1 | 0.880 | 0.802 | 0.743 | 0.727 | 0.864 |
| 2 | 0.887 | 0.904 | 0.904 | 0.925 | 0.940 |
| 3 | 0.959 | 0.981 | 0.941 | 0.970 | 0.949 |
| 4 | 0.926 | 0.918 | 0.933 | 0.959 | 0.934 |
| 5 | 0.821 | 0.853 | 0.853 | 0.907 | 0.858 |
| 6 | 0.836 | 0.769 | 0.716 | 0.833 | 0.863 |
| 7 | 0.775 | 0.764 | 0.764 | 0.695 | 0.806 |
| 8 | 0.907 | 0.855 | 0.855 | 0.876 | 0.880 |
| 9 | 0.725 | 0.775 | 0.775 | 0.726 | 0.738 |

Between-seed spread (0.70–0.99) dwarfs every between-model difference (≤ 0.04). Per-seed tables for
coverage transfer and for cascade error are in `qvb_transfer_per_seed.csv` and
`qvb_cascades_per_seed.csv`; §3.2 and §4.4 quote the ones that matter.

### 5.3 Multiple comparisons, and the power ceiling

Holm–Bonferroni is applied within each family: the three baselines within a fold and metric in §2.3,
the three baselines at each coverage in §2.5, the twenty cells of a design label in §4.

**A stated power limit.** With ten seeds the smallest attainable two-sided Wilcoxon p is
2/2¹⁰ ≈ 0.002, so after Holm correction over twenty comparisons **no result in §4 can reach p < 0.05
however large the effect**. This is why §4.2's conclusion is stated from the sign, the interval and
the 1-or-2-of-10 seed counts rather than from an adjusted p-value, and why §2.3's surviving result
(XGBoost's Brier advantage, 10/10 seeds, Holm p = 0.006) is in a smaller family of three.

### 5.4 What was not claimed

- **No claim is made from an isolated favourable coverage point.** Qwen's best-looking numbers —
  oracle 10% and 20% coverage — are 1–4 of 10 seeds, with Holm p ≥ 0.47, on 4–14-molecule subsets
  whose SD across seeds exceeds their mean. They are reported in §2.5 and dismissed there.
- **No test-optimized threshold appears in any primary result.** §4.3 is the only oracle table and
  is labelled as a ceiling.
- **The publication dimension is not modelled.** The ten test folds draw on 16 distinct source
  papers and 399 of 638 test rows carry a paper id. `docs/qwen_diagnostic_2026-11-16.md` §3 found
  Qwen's error rate varies by source paper, and scaffold folds are not paper-disjoint, so seeds are
  not fully independent of one another. Ten seeds over 16 papers cannot support a paper-level random
  effect; the effective sample size is therefore somewhere below ten, and every interval here is
  optimistic.

---

## 6 Interpretation

**1. Does Qwen outperform any traditional baseline?** **No.** Not on AUROC, AUPRC, Brier, ECE or MCC,
on either fold. The arm in force sits third of five on test and third of five on validation. The one
interval excluding zero in its favour (AUROC vs logreg on validation, +0.015) has p = 0.19 and is
contradicted by the test fold. Against it, XGBoost's Brier advantage holds on 10/10 seeds with
Holm p = 0.006.

**2. Does Qwen provide complementary predictions?** **Its confidence ordering is distinct; its
decisions are not.** The accepted sets differ substantially (Jaccard 0.43–0.50) and the models
disagree on 5–6 molecules per fold, so there is *some* independent information. But φ(errors) is
0.64–0.74, errors are mostly shared, and where the two disagree the baseline is right 2–3 times more
often. On the molecules Qwen is confident about there is no disagreement at all. The complementarity
is real in the ordering and absent in the outcomes.

**3. Does any cascade improve over its fallback model using validation-frozen thresholds?** **No.**
Designs A and B: Δ = 0.000 at 10% coverage and −0.001 to −0.010 above it, 0/10 seeds improving.
Designs C and D: strictly worse than the gate alone, −0.041 to −0.006, 1–2/10 seeds, and the
XGBoost-gated intervals all exclude zero in the *wrong* direction. Both directions also "improve on"
the weaker member of the pair, which is routing arithmetic and is not evidence for anything.

**4. Does confidence ordering transfer from validation to test?** **Not measurably, for any model.**
Per-seed AURC correlates −0.39 to −0.01 between folds, none significant. Frozen cuts over-accept in
25 of 25 cells, by 6–24 coverage points, with per-seed outcomes from 4% to 78% at a 20% target. Qwen
transfers the most tightly of the five — this is its only win in the document — and it is still far
too loose to make an operational promise.

**5. Is Qwen's confidence useful for anything beyond its own classification accuracy?** **For
ranking its own abstentions, yes, modestly: for improving a baseline, no.** Selecting on Qwen's own
confidence lowers its own error on 10/10 seeds at targets 10–20% (0.203 full-fold → 0.033–0.043
accepted). It never lowers a baseline's error, because the baseline already agrees with it
everywhere it is confident. The honest summary is that Qwen's confidence is a good filter for Qwen
and a redundant one for XGBoost.

**6. What is supported, and what remains unidentifiable?**

*Supported by these artifacts:*
- Qwen does not beat rf, xgb or logreg on this target and protocol, by validation or by test.
- No validated cascade among the four designs improves on its stronger member. For designs A and B
  this is near-identity (zero disagreement on accepted molecules), not a statistical inference.
- XGBoost is the best selective predictor of the five by AURC on both folds.
- Validation-frozen coverage targets do not transfer at this fold size, for any model.
- Qwen's Brier deficit is primarily a **resolution** deficit, which recalibration cannot fix.

*Not identifiable from these artifacts:*
- Whether confidence ordering would transfer at larger fold sizes. Ten seeds of 42–97 test molecules
  cannot separate "no transfer" from "transfer swamped by fold noise".
- Whether Qwen beats the **seven** baselines whose validation predictions are still missing.
  `sota_comparison.md` puts XGBoost first among them on this target, so the strongest is covered, but
  this is three baselines, not ten.
- Whether any of this holds on `scaffold_pub` or `paper_lopo`. Qwen has no predictions there.
- Whether a cascade on a *different* signal (ensemble disagreement, nearest-neighbour similarity,
  conformal interval width) would help. Only confidence-based gating was tested.
- Any paper-level or molecule-level generalization. Seeds share source papers; §5.4.

---

## 7 Limitations

1. **Ten seeds, and not ten independent ones.** Scaffold folds share source papers (16 papers across
   the ten folds), so the effective sample size is below ten and every interval is optimistic.
2. **42–97 molecules per fold.** A "20% coverage" statistic is computed on 8–19 molecules, where the
   outcome is 0, 1 or 2 errors. Several tables here have a between-seed SD larger than their mean;
   those are labelled where they appear.
3. **No multiplicity-corrected result can reach significance in §4** (§5.3). Conclusions there rest
   on effect sign, interval and seed counts.
4. **Three baselines, one protocol.** Seven entrants and two protocols have no validation
   predictions (§1.5).
5. **The oracle tables are ceilings** and are labelled so in every heading. None is cited in §6.
6. **Qwen's log-odds are bf16-quantised** onto a 1/32 grid, so its confidence has ties that a cut
   resolves arbitrarily. Mitigated by averaging 200 random tie-breaks; not eliminated.
7. **The random forest is not bit-reproducible** (`docs/determinism_2026-11-11.md`); differences of
   ~1e-3 in its numbers are expected and nothing here turns on a difference that small.
8. **The validation predictions belong to the selected configuration only.** They support reusing
   the tuning decision, not re-deriving or re-tuning it.
9. **The Qwen arm is one draw from a non-reproducible training process** (added 2026-11-18;
   [`qwen_20_seed_feasibility_2026-11-17.md`](qwen_20_seed_feasibility_2026-11-17.md)). Its
   run-to-run spread is ~0.028 mean AUROC and up to 0.18 per seed, which is **larger than the
   0.0246 AUROC deficit against XGBoost reported in §2.3** and comparable to the 0.0353 Brier
   deficit. So: the AUROC ordering of Qwen and XGBoost is unidentified; the Brier ordering is
   supported on this draw by 10/10 seeds but untested across draws; and §4.4's zero-disagreement
   result is an identity on these predictions whose generality to another draw is unknown. The
   baseline arms carry no such uncertainty — `docs/determinism_2026-11-11.md` §2 measures their
   full fit–tune–score pass at spread 0.0000.

---

## 8 Recommendation for the research

**Stop pursuing Qwen as a predictor or as a cascade gate on TG2.** Four documents have now asked a
version of "does the LLM add something", with better artifacts each time, and the answer has not
moved: `qwen_diagnostic_2026-11-16.md` (ranking), `qwen_performance_gap_2026-11-17.md` (the gap's
decomposition), `qwen_selective_cascade_2026-11-17.md` (the oracle cascade) and this one (the
validated cascade, with the last missing artifact in hand). The validated cascade was the strongest
remaining version of the claim, and §4.3 shows that **even its oracle ceiling is zero** at the
coverages of interest. There is no threshold-selection result left to find on these predictions.

Specifically:

1. **Report XGBoost as the method** for this target. It leads on AUROC, AUPRC, Brier, MCC and AURC,
   on both folds, and its Brier advantage over Qwen is the one multiplicity-corrected result in this
   document.
2. **Do not spend GPU time** re-running Qwen on `scaffold_pub` or `paper_lopo` to look for a
   protocol where it wins. Nothing here suggests the ordering would change, and finding one
   favourable protocol out of three after three failures is not a result the project could publish.
3. **If selective prediction is to be a contribution, it needs more folds, not a better model.**
   The blocking finding in §3.3 — confidence ordering does not demonstrably transfer for *any*
   model — is about fold size, and it invalidates coverage-targeted claims for XGBoost just as much
   as for Qwen. Collecting the remaining seven baselines' validation predictions (free, CPU-only,
   ~55 minutes per §6 of the storage document) plus the ten extra seeds would be the cheapest way to
   make §3 conclusive, and is worth doing before any selective-prediction claim is published.
4. **The honest negative result is publishable and is this project's finding**: a 7B instruction
   model QLoRA-fine-tuned on 720 molecules produces a confidence signal that is distinct in its
   ordering, redundant in its decisions, and worse in its resolution than a gradient-boosted
   fingerprint model that trains in two minutes on a CPU. §4.4 states the mechanism precisely enough
   to defend, and it is a sharper claim than "the LLM was worse".

---

## 9 Reproducing this document

```bash
python scripts/analyse_valid_baseline_comparison.py        # writes results/qvb_*.csv
python -m pytest tests/test_valid_baseline_comparison.py -q
```

The script reads only the five committed inputs in §1.2 and writes only `qvb_*` files. It touched
nothing else: after the run, `git diff --stat results/` is empty and `git status --short results/`
shows only new `qvb_*.csv` files (plus `sota_valid_preds_tg2v2.csv`, which the collection run added).
Integrity run at the time of writing: **972 existing tests pass**, plus the 15 new ones.
