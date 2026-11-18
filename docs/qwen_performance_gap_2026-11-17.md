# Why is Qwen worse than the fingerprint baselines? — 2026-11-17

**No GPU was used. No model was retrained. No prediction file was modified.** Everything comes from
`results/jev_qlora_preds_tg2v2.csv`, `results/jev_qlora_epochs_tg2v2.csv`,
`results/sota_preds_tg2v2.csv` and `results/cliff_pairs_tg2v2.csv`, all already committed, via
`scripts/analyse_qwen_gap.py` (outputs: `results/qwen_gap_*.csv`, six new files, nothing
overwritten). Tests: `tests/test_qwen_gap.py`.

> **Reproducibility of the Qwen arm — added 2026-11-18.** The Qwen predictions this document reads
> come from a run made **without `--deterministic`**, so they are not bit-reproducible: a
> deterministic re-run of seed 0 matches the base model exactly and then diverges, selecting a
> different epoch and moving test AUROC by 0.028
> ([`qwen_20_seed_feasibility_2026-11-17.md`](qwen_20_seed_feasibility_2026-11-17.md) §1). Every
> number here correctly describes that artifact, and the artifact is preserved. Read quantities of
> the order of 0.03 AUROC or Brier as within the arm's run-to-run variability unless stated
> otherwise.
>
> **Specific to this document:** the gap decomposition and the epoch-rule finding are both
> re-derived from the per-epoch file of that single draw. The *relative* shares of the
> decomposition — which component dominates — are more robust than the absolute gap it decomposes,
> because the components move together across draws. The epoch-rule result is the more exposed of
> the two: the probe's seed 0 changed which epoch the superseded `valid_brier` rule selects, which
> is the quantity that finding is about.

## Summary

[`scaffold_conditioning_2026-11-17.md`](scaffold_conditioning_2026-11-17.md) §2 reported that Qwen's
error rate sits above the random forest's and XGBoost's **in every similarity band**. Taking that
apart changes the picture in one important way and sharpens it in another.

**The band statement was an artefact of a superseded epoch-selection rule.** Those predictions were
written under `valid_brier`, which `src/evaluation/epoch_rule.py` replaced with `valid_auroc` on
2026-11-17. Re-selecting the epoch from the stored per-epoch predictions — no retraining — gives
**Qwen 0.857 AUROC, +0.003 ahead of the random forest** and ahead of it in both measurable
similarity bands. **The only durable gap is to XGBoost: −0.025 [−0.047, −0.001].** My own previous
document overstated this, and the correction belongs to the rule freeze, not to any new data.

**What remains of the gap is resolution, not calibration or thresholding.** Of the originally
reported 0.038 AUROC deficit to XGBoost, ~0.014 was epoch selection (now recovered), up to ~0.004 is
tie ambiguity in a bf16-quantised readout, and the residual ~0.021 is genuine but sits inside this
dataset's documented ~0.06 hyperparameter-noise floor. Every rescaling remedy is ruled out directly:
the best monotone recalibration *any* method could achieve still leaves Qwen's Brier above the
baselines' uncalibrated Brier, and recalibration cannot move AUROC at all.

## 1 Where the gap lives

Paired per seed, 10 scaffold seeds, byte-identical test folds (`qwen_gap_standing.csv`). Positive Δ
means the Qwen arm is ahead.

| arm | AUROC | AUPRC | accuracy @0.5 | accuracy @ oracle cut |
|---|---|---|---|---|
| qwen_qlora (committed, valid_brier rule) | 0.844 | 0.894 | 0.793 | 0.842 |
| **qwen_frozen_rule (valid_auroc, in force)** | **0.857** | 0.906 | 0.797 | 0.853 |
| rf | 0.854 | 0.907 | 0.827 | 0.867 |
| xgb | 0.882 | 0.927 | 0.838 | 0.876 |

Against the frozen-rule arm:

| baseline | ΔAUROC | 95% CI | Qwen better on | Δ accuracy @0.5 | Δ accuracy @ oracle cut |
|---|---|---|---|---|---|
| rf | **+0.003** | [−0.027, +0.034] | 5/10 seeds | −0.031 | −0.014 |
| xgb | **−0.025** | [−0.047, −0.001] | 2/10 seeds | −0.041 | −0.024 |

**Not a thresholding problem.** Giving every model its own best possible cut — chosen on the test
fold it is scored on, so deliberately optimistic and identical for all four arms — moves the gap to
XGBoost from −0.041 to −0.024. Re-choosing the cut *honestly* on the validation fold buys Qwen
+0.011 accuracy. The accuracy gap is mostly inherited from the ranking, which is what §2 of
[`qwen_diagnostic_2026-11-16.md`](qwen_diagnostic_2026-11-16.md) concluded from the FP/FN symmetry;
this is the quantitative version.

### The Brier deficit is two-thirds discrimination

Murphy decomposition, `Brier = reliability − resolution + uncertainty` (pinned as an identity in the
tests). Reliability is pure calibration error, removable by a monotone rescaling that cannot change
AUROC. Resolution is discrimination.

| arm | separation (Cohen's d) | reliability | resolution | Brier | ECE |
|---|---|---|---|---|---|
| qwen_qlora | 1.606 | 0.047 | 0.106 | 0.162 | 0.163 |
| qwen_frozen_rule | 1.717 | 0.046 | 0.107 | 0.159 | 0.169 |
| rf | 2.096 | 0.039 | **0.131** | 0.128 | 0.157 |
| xgb | 2.170 | 0.033 | **0.129** | 0.124 | 0.144 |

**Qwen's Brier deficit of 0.035 decomposes into +0.014 of reliability and −0.023 of resolution.** The
project's standing description — "its probabilities are badly scaled" — is only a third of the story.
Its forecasts also move away from the base rate less than the baselines' do when they should. That
is a discrimination deficit wearing a calibration costume, and it is consistent with the separation
column: actives and inactives sit 1.7 pooled SDs apart for Qwen against 2.1–2.2 for the baselines.

## 2 Score quality and readout

### Recalibration buys nothing in ranking and not enough in Brier

`qwen_gap_scores.csv`. Two versions, because the artifacts are asymmetric: honest Platt scaling
fitted on each seed's *validation* fold is possible only for the Qwen arms (no validation-fold
predictions are stored for the baselines, and refitting them would be generating new predictions),
while the oracle version — Platt fitted on the test fold itself — is applied identically to all four
arms and bounds what any monotone rescaling could buy.

| arm | Brier | Brier, validation-fitted Platt | Brier, oracle recalibration | ΔAUROC after |
|---|---|---|---|---|
| qwen_qlora | 0.162 | 0.169 | 0.140 | 0.000 |
| qwen_frozen_rule | 0.159 | 0.161 | 0.132 | 0.000 |
| rf | 0.128 | — | 0.114 | — |
| xgb | 0.124 | — | 0.113 | — |

Three things follow. **ΔAUROC after recalibration is exactly zero** — asserted in the tests, because
the whole argument depends on Platt being monotone. **Oracle recalibration is not enough**: the best
any rescaling could do for Qwen is 0.132, still worse than the random forest's *uncalibrated* 0.128.
And **honest recalibration makes Qwen worse** (0.159 → 0.161, ECE 0.169 → 0.178): a 59–97 molecule
validation fold is too small to fit a calibrator, which is the same resolution problem the frozen
epoch rule's docstring cites against `valid_brier`.

### Ties: a genuine readout limit, and a small one

Qwen's stored log-odds are bf16-quantised. Tie-averaged AUROC reports the midpoint of a range the
model never earned, so the width of that range is how much of any AUROC claim is not a ranking claim:

| arm | distinct scores (of 64 molecules) | tied share | AUROC tie ambiguity, mean | max |
|---|---|---|---|---|
| qwen_qlora | 41.8 | 0.555 | **0.0086** | 0.0238 |
| qwen_frozen_rule | 40.6 | 0.571 | **0.0099** | 0.0294 |
| rf | 45.2 | 0.579 | 0.0014 | 0.0066 |
| xgb | 45.3 | 0.582 | 0.0010 | 0.0066 |

Note what this is *not*: Qwen does not have materially fewer distinct scores, and its tied share is
slightly **lower** than the baselines'. The difference is that its ties straddle the class boundary
in large blocks, where a random forest's ties fall between molecules it was going to rank adjacently
anyway. The reported AUROC carries a ±0.004 band that the baselines' do not — **up to ~17% of the
residual 0.025 gap to XGBoost is readout precision rather than chemistry**, and storing the readout
at full precision would be cheap. It is not large enough to be the explanation.

### What the earlier readout and epoch work already settled

Not redone here; stated so the record is in one place.

- **The readout correction** (`jev_qlora.md`, 2026-11-16): the digit logit and the full option-suffix
  log-prob rank molecules at Spearman 0.91–0.98, mean ΔAUROC −0.004, worst case 0.060. The readout
  *form* is not the gap. **Unresolved:** those numbers are at epoch 0 only, and both prompt variants
  (SMILES, SMILES+name) exist only zero-shot — see §3.
- **The epoch rule** (`qwen_diag_epoch_rule_summary.csv`): `valid_brier` 0.844, `last_epoch` 0.852,
  `valid_auroc` 0.857, oracle 0.870. The frozen rule recovers 1.4 of the 2.7 points an oracle
  selector would get. **A further 0.013 is available to a better selection rule and nothing more.**
- **The implementation audit** (`qwen_diagnostic_2026-11-16.md` §8): the tree loss, anchors and
  option bookkeeping match the paper. The objective is not misimplemented.

## 3 Is Qwen using the structural information?

`qwen_gap_structure.csv`, all paired per seed. Positive Δ means Qwen ahead.

| arm | worst-fifth error share | within-scaffold AUROC | potency Spearman |
|---|---|---|---|
| qwen_qlora | **0.823** | **0.443** | 0.456 |
| qwen_frozen_rule | 0.830 | 0.477 | 0.461 |
| rf | 0.903 | 0.556 | 0.462 |
| xgb | 0.897 | **0.692** | 0.487 |

| Δ vs qwen_qlora | worst-fifth share | within-scaffold AUROC | potency Spearman |
|---|---|---|---|
| rf | −0.079 [−0.158, −0.009] | −0.112 [−0.239, +0.019] | −0.006 [−0.075, +0.067] |
| xgb | −0.074 [−0.134, −0.010] | **−0.249 [−0.368, −0.129]** | −0.031 [−0.114, +0.053] |

**Qwen's errors are less concentrated, not more.** Its worst fifth of Murcko scaffolds carries 82% of
its errors against the baselines' 90%, with intervals excluding zero. It is worse *diffusely* — there
is no scaffold family where it collapses and they do not. That is the opposite of what a
representation failure on particular chemistry would look like.

**Inside a single scaffold series Qwen ranks at chance.** 0.443 (0.477 under the frozen rule) against
XGBoost's 0.692, the one interval here that excludes zero. This is the local structure-activity
discrimination the activity-cliff analysis found (`qwen_diagnostic_2026-11-16.md` §4, near-threshold
pair accuracy 0.388) appearing on a second, independent statistic. **It is still thin: 8 seeds, a
mean of 1.7 scaffolds scored per seed, because a scaffold needs 4 molecules and both classes inside
one test fold.** Hypothesis, not finding.

**But Qwen tracks potency ordering as well as the baselines do.** Spearman against pIC50 on the
molecules whose potency is known: 0.456 against 0.462 and 0.487, differences indistinguishable from
zero. This matters because the obvious explanation for the within-scaffold result is "the binary 1 µM
objective never asked the model to represent *how* potent a molecule is" — and that explanation
predicts a potency-ordering deficit that is not there. It is also exactly what the ordinal-potency
pilot found when it trained on the ordering directly and got a null
([`qwen_pilot_2026-11-16.md`](qwen_pilot_2026-11-16.md)). Two independent lines now say the potency
objective is not the binding constraint.

**On molecule names and prompt formatting: not sufficiently tested.** `qwen_diag_readout.csv` holds
both prompt variants, but only at epoch 0 (zero-shot), where the SMILES-only variant's readout
correlation drops to Spearman 0.31–0.62 against 0.91–0.98 with names. Nothing in the artifacts
measures a *fine-tuned* model under a name-free prompt, so name leakage cannot be ruled out or in
from existing predictions. This is the clearest cheap gap in the record, and §5 puts it in the
"needs new runs" bucket.

## 4 Is the gap stable?

`qwen_gap_stability.csv`. Molecules are dropped from all ten folds at once and both models are
rescored on the same reduced fold, so no molecule is treated as ten observations.

| | ΔAUROC vs rf | ΔAUROC vs xgb |
|---|---|---|
| all 435 molecules | −0.010 | −0.038 |
| largest change from dropping one publication | **−0.025** (the 153 unattributable molecules) | −0.014 (same) |
| largest change from dropping one publication with provenance | +0.011 (CHEMBL1141917) | +0.009 (same) |
| largest change from dropping any single molecule | 0.005 | 0.004 |

**Nothing carries the gap.** No single molecule moves it by more than 0.005; no attributed
publication by more than 0.011. Dropping the unattributable third makes the gap *wider*, not
narrower. Per-seed, the frozen-rule arm beats the random forest on 5 of 10 seeds and XGBoost on 2 of
10 — a consistent small deficit to one baseline, a coin flip against the other.

Seed variability is the honest frame for all of it: per-seed AUROC runs 0.76–0.98 for the frozen arm,
with SDs of 0.074–0.103 across the four arms, against the 0.025 effect in question. And by
similarity band (`qwen_gap_bands.csv`, frozen reference):

| band | molecules | seeds scored | qwen_frozen | Δ vs rf | Δ vs xgb |
|---|---|---|---|---|---|
| ≤0.3 | 11 | 2 | 0.500 | 0.000 | +0.500 |
| 0.3–0.4 | 16 | **0** | — | — | — |
| 0.4–0.5 | 29 | 4 | 0.650 | −0.163 | +0.250 |
| 0.5–0.7 | 172 | 10 | 0.849 | +0.003 | −0.055 [−0.129, +0.005] |
| 0.7–1.0 | 238 | 10 | 0.868 | +0.024 | −0.019 [−0.053, +0.016] |

**Ahead of the random forest in both measurable bands; behind XGBoost in both, neither excluding
zero.** The three low-similarity bands remain unusable, exactly as
`qwen_diagnostic_2026-11-16.md` §7.1 established — so "is the gap larger in novel chemistry" is still
unanswerable, and the +0.500 and −0.163 entries above are two- and four-seed noise, not results.

## 5 Findings, hypotheses, and what needs new runs

### Supported by existing predictions

1. **A third of the reported gap was epoch selection.** 0.844 → 0.857 under the rule now in force,
   which puts Qwen level with the random forest (+0.003) and leaves XGBoost as the sole baseline
   ahead (−0.025 [−0.047, −0.001]).
2. **Thresholding is not the limitation.** Oracle cuts move the accuracy gap from −0.041 to −0.024;
   an honest validation-chosen cut buys +0.011.
3. **Calibration is not the limitation.** The Brier deficit is two-thirds resolution; the best
   possible monotone rescaling leaves Qwen above the baselines' uncalibrated Brier; recalibration
   cannot touch AUROC; and validation-fitted recalibration makes things worse.
4. **A small part of the residual is readout precision.** bf16 quantisation leaves a ±0.004 AUROC
   tie band, ~17% of the residual gap, which the baselines do not have.
5. **Qwen's errors are less concentrated across scaffolds than the baselines'** (0.82 vs 0.90, CIs
   exclude zero): it is worse diffusely rather than failing on particular chemistry.
6. **Qwen tracks potency ordering as well as the baselines** (Spearman 0.46 vs 0.46/0.49).
7. **The gap is diffuse and stable**: ≤0.005 per molecule, ≤0.011 per attributed publication.

### Plausible, not distinguishable with current artifacts

- **Weaker local structure-activity discrimination.** Within-scaffold AUROC 0.477 vs XGBoost's
  0.692, CI excluding zero, and consistent with the near-threshold cliff result. But 1.7 scaffolds
  per seed over 8 seeds; this is the most promising lead and the least well measured.
- **Small-data instability.** Per-seed AUROC SDs of 0.074–0.103 against a 0.025 effect. Cannot be
  separated from a genuine small deficit without more seeds, and the project has already declined to
  expand seed counts for this purpose.
- **A benchmark that favours fingerprints.** 96% of test molecules sit above 0.4 Tanimoto to their
  own training fold, which is the regime where a fingerprint nearest-neighbour argument is
  strongest. Consistent with everything here, and untestable while the low-similarity strata hold
  11–16 molecules.

### Needs new training runs or new data

- **A name-free prompt on a fine-tuned model.** The only prompt-variant evidence is zero-shot.
- **Full-precision readout storage.** Would retire the ±0.004 tie band; needs re-scoring (one cheap
  inference pass, not training).
- **Low-similarity generalization.** Needs molecules, not compute.
- **Whether the residual 0.021 is real.** Below this protocol's noise floor; needs either many more
  seeds or a larger dataset.

### The six competing explanations, scored

| explanation | verdict |
|---|---|
| weaker molecular discrimination | **supported, narrowly** — resolution deficit of 0.023, separation 1.7 vs 2.2, within-scaffold ranking at chance; but the aggregate gap is now only to XGBoost and only 0.025 |
| readout or calibration limiting performance | **largely ruled out** — recalibration cannot move AUROC, oracle rescaling is insufficient, reliability is only a third of the Brier gap. Survives in one narrow form: the ±0.004 tie band |
| the objective does not extract potency information | **not supported** — potency Spearman matches the baselines, and the ordinal pilot that targeted this directly returned a null |
| the SMILES/name input is not used effectively | **not tested** — no fine-tuned name-free comparison exists. Weak indirect evidence against: Qwen's errors are less concentrated by scaffold, and it fails on the same molecules as a 2048-bit hash (φ = 0.751) |
| small-data training and seed variability | **supported as a limit on measurement** — seed SD 0.074–0.103 against a 0.025 effect. Does not explain the mean, but makes it unresolvable |
| the benchmark favours fingerprints | **consistent, untestable** — see above |

## 6 Statistical limitations

- All intervals are percentile bootstraps over **10 seeds**; the project's own sweep work puts the
  hyperparameter-selection noise floor near 0.06 AUROC, above the 0.025 effect under discussion.
- The within-scaffold and band analyses have 0–10 scorable seeds depending on the cell. Cells with
  2 or 4 seeds are reported for completeness and should not be read as results.
- Oracle-threshold accuracy and oracle recalibration are fitted on the data they are scored on. They
  are upper bounds, used only to rule remedies *out*, which is the direction that argument is valid
  in.
- The frozen-rule arm re-selects an epoch using the validation folds; the rule was frozen with the
  disclosure that its test-set ranking was already known (`src/evaluation/epoch_rule.py`). It is
  prespecified, not blind.
- Everything here is a **descriptive association** on observational comparisons between models that
  differ in many ways at once. Nothing is causal, and no claim is made that SMILES is inherently
  inferior to fingerprints — on this dataset, in this regime, with this training budget.
- No figures: every comparison here is a handful of numbers with an interval, and a plot of 10 paired
  seeds would add decoration rather than information.

## 7 Recommendation

**Investigate the readout and selection layer, not the representation — and expect it to be small.**
Concretely, in order:

1. ~~**Re-score the existing adapters at full precision** (one inference pass, no training). Retires
   the ±0.004 tie band and makes every future AUROC comparison a ranking claim rather than a
   midpoint. Cheapest item on the list and it removes a known measurement defect.~~
   > **Withdrawn 2026-11-17, same day**, on two independent grounds
   > ([`qwen_full_precision_readout_2026-11-17.md`](qwen_full_precision_readout_2026-11-17.md)). The
   > adapter saved per seed is the *valid_brier* epoch, so the epoch the frozen rule requires does
   > not exist for 4 of 10 seeds and cannot be had without retraining. And the bound makes it moot:
   > the most favourable conceivable tie resolution moves Qwen by **+0.006 AUROC** and changes no
   > ordering or per-seed win count. The real defect that audit found is that per-epoch adapters
   > were never kept.
2. **Stop there if the aim is a Qwen AUROC win.** Under the rule in force, Qwen already matches the
   random forest, and the sole remaining gap is 0.025 to XGBoost inside a 0.06 noise floor. There is
   no identified mechanism left that both explains it and is actionable: calibration and
   thresholding are ruled out, the potency objective returned a null, and the representation story
   has evidence against it from error concordance and error dispersion.
3. ~~**If the aim is a useful model, change the endpoint, not the model.** The one asset the
   diagnostic found remains unexploited: Qwen's selective-prediction error at 20% coverage is the
   lowest of eleven models (2.1% against 6.0%) while its Brier is the worst — its confidence
   ordering is informative even though its probabilities are not. A screening cascade that uses
   Qwen to abstain rather than to rank is the direction with a demonstrated edge, and it needs no
   new training.~~
   > **Withdrawn 2026-11-17, same day**
   > ([`qwen_selective_cascade_2026-11-17.md`](qwen_selective_cascade_2026-11-17.md)). On the
   > molecules Qwen accepts at 20% coverage, Qwen and both baselines classify **every molecule
   > identically** — zero decision disagreements across all ten seeds — so the cascade error equals
   > the fallback's identically, and the cascade cannot change a prediction. XGBoost is also the
   > better selective predictor over the whole curve (AURC 0.091 vs 0.107); the 20% point is an
   > isolated crossing on 4 of 10 seeds. Low selective error was not complementary information.

**The current dataset is insufficient to distinguish the remaining explanations**, and I want to be
explicit that this is the honest reading of §5: the residual gap is smaller than the protocol's
resolution, the decisive local-discrimination statistic rests on 1.7 scaffolds per seed, and the
prompt question has no existing evidence at all. Any further *training* experiment aimed at the
aggregate gap would be measuring something it cannot resolve.
