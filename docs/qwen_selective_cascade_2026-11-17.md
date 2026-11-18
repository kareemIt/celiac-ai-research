# Can Qwen's confidence carry a screening cascade? — 2026-11-17

**No GPU was used, no model was retrained, no new predictions were generated, and no prediction file
was modified.** Everything comes from `results/jev_qlora_preds_tg2v2.csv`,
`results/jev_qlora_epochs_tg2v2.csv`, `results/sota_preds_tg2v2.csv` and
`results/qwen_diag_confidence.csv`, all already committed, via
`scripts/analyse_selective_cascade.py` (outputs: `results/cascade_*.csv`, nine new files, nothing
overwritten). Tests: `tests/test_selective_cascade.py`.

> **Reproducibility of the Qwen arm — added 2026-11-18.** The Qwen predictions this document reads
> come from a run made **without `--deterministic`**, so they are not bit-reproducible: a
> deterministic re-run of seed 0 matches the base model exactly and then diverges, selecting a
> different epoch and moving test AUROC by 0.028
> ([`qwen_20_seed_feasibility_2026-11-17.md`](qwen_20_seed_feasibility_2026-11-17.md) §1). Every
> number here correctly describes that artifact, and the artifact is preserved.
>
> **Specific to this document:** this matters less here than anywhere else in the Qwen series, and
> for a structural reason. The central result — zero decision disagreements on the molecules Qwen
> accepts — is an **identity on the committed predictions**, not a margin that noise could erase:
> it is checkable from the files and it either holds or it does not. What is untested is its
> *generality*, since another draw of the same configuration might place Qwen's confident set
> differently. The risk-coverage curves and AURC values in §2 are ordinary numeric quantities and
> do carry the noise.

## Verdict first

**No. The cascade is not merely unhelpful — at the coverage where the asset was reported it cannot
change a single prediction.**

On the molecules Qwen accepts at 20% coverage, Qwen and the fallback classify **every molecule
identically**: zero decision disagreements, on all ten seeds, for both the random forest and
XGBoost — 129 molecule-seed decisions, no exceptions. A cascade can only alter an outcome where the
two models disagree, so the cascade error equals the fallback's error *exactly*, not approximately.
That is an identity on the committed predictions, not a statistical result.

The reason is the one the brief warned about: **low selective error is not complementary
information.** Qwen's confidence identifies the molecules everything gets right. Its distinctive
predictions are precisely the ones it is not confident about, so abstention routes away exactly the
cases where it differs.

Two further findings weaken the premise before the cascade is even reached. Across the whole
risk-coverage curve **XGBoost is the better selective predictor** (AURC 0.091 against Qwen's 0.107),
and the 20% point is an isolated crossing, not a region. And the arm actually in force — the frozen
`valid_auroc` epoch rule — has a **worse** selective curve than the committed arm the 2.1% was
measured on.

## 1 Reproduction

The source is `confidence()` in `scripts/analyse_qwen_errors.py`, written to
`results/qwen_diag_confidence.csv`. Recomputed here (`cascade_reproduction.csv`):

| model | 20% | 40% | 60% | 80% | 100% |
|---|---|---|---|---|---|
| qwen_qlora | **0.0214** (committed 0.0214) | 0.0629 (0.0631) | 0.1300 (0.1303) | 0.1629 (0.1629) | 0.2070 (0.2070) |
| rf | 0.0797 | 0.1001 | 0.1069 | 0.1189 | 0.1726 |
| xgb | **0.0602** | 0.0787 | 0.0950 | 0.1109 | 0.1624 |

Worst absolute difference from the committed table: **2.6e-4**, which is Monte Carlo noise in the
tie-break averaging (the committed run drew from a different RNG stream), not a different statistic.

The specifics the brief asked to establish:

- **Confidence is `|p̂ − 0.5|`.** For a two-class problem this is a monotone function of the maximum
  class probability *and* of the absolute logit margin, so the three candidate definitions give one
  answer, not three. Asserted in the tests.
- **The threshold is chosen on the test fold.** `selective_error` keeps the top `k = round(cov × n)`
  molecules of the fold it is scoring. **Every number in the committed table is therefore an
  ORACLE quantity**, including the 2.1%. Nothing was validated.
- **Coverage is per seed, then averaged unweighted** across the ten seeds — a 42-molecule fold and a
  72-molecule fold count equally.
- **The accepted set is Qwen's own most-confident 20%**, which is 8–15 molecules depending on the
  seed (mean 12.9).
- **The comparison is matched.** All models are scored on byte-identical test folds, asserted in
  `load_predictions` and pinned by `tests/test_qwen_diag.py`; ties are averaged over 200 random
  tie-breaks because Qwen's log-odds sit on a 1/32 grid.
- **The "6.0%" comparison figure was XGBoost.** The random forest was 8.0%.

## 2 Risk-coverage curves

`cascade_risk_coverage.csv`, `cascade_aurc.csv`, `cascade_reach.csv`. Oracle top-k throughout.

| model | 10% | 20% | 30% | 40% | 50% | 60% | 80% | 100% | **AURC** |
|---|---|---|---|---|---|---|---|---|---|
| qwen_qlora | 0.0143 | **0.0214** | 0.0431 | 0.0631 | 0.0967 | 0.1302 | 0.1628 | 0.2070 | 0.1066 |
| qwen_frozen_rule | 0.0429 | 0.0405 | 0.0600 | 0.0771 | 0.0998 | 0.1175 | 0.1479 | 0.2034 | 0.1083 |
| rf | 0.0714 | 0.0797 | 0.0813 | 0.1001 | 0.0952 | 0.1069 | 0.1189 | 0.1726 | 0.1070 |
| xgb | **0.0167** | 0.0602 | 0.0599 | 0.0787 | 0.0863 | 0.0950 | 0.1109 | 0.1624 | **0.0911** |

**XGBoost has the best area under the curve**, and at 10% coverage it matches the committed Qwen arm
(0.0167 vs 0.0143) and beats the arm in force (0.0429). The same ordering holds for the inverse
question — the largest coverage at which a seed still reaches a given error:

| error target | qwen_qlora | qwen_frozen_rule | rf | xgb |
|---|---|---|---|---|
| ≤ 2% | 0.289 (9/10 seeds) | 0.250 (8/10) | 0.286 (7/10) | **0.322 (9/10)** |
| ≤ 5% | 0.400 (10/10) | 0.344 (9/10) | 0.400 (7/10) | **0.411 (9/10)** |
| ≤ 10% | 0.500 (10/10) | 0.567 (9/10) | **0.625 (8/10)** | 0.600 (10/10) |

### Paired at matched coverage, frozen-rule gate

Positive means Qwen has the lower selective error. `cascade_risk_coverage.csv`.

| baseline | coverage | Qwen | baseline | Δ | 95% CI | Qwen better on | p |
|---|---|---|---|---|---|---|---|
| rf | 0.1 | 0.043 | 0.071 | +0.029 | [0.000, +0.071] | 2/10 | 0.500 |
| rf | 0.2 | 0.041 | 0.080 | +0.039 | [−0.014, +0.099] | 4/10 | 0.313 |
| rf | 0.4 | 0.077 | 0.100 | +0.023 | [−0.021, +0.064] | 6/10 | 0.301 |
| rf | 1.0 | 0.203 | 0.173 | −0.031 | [−0.052, −0.010] | 2/10 | 0.074 |
| xgb | 0.1 | 0.043 | 0.017 | −0.026 | [−0.100, +0.036] | 1/10 | 0.750 |
| xgb | 0.2 | 0.041 | 0.060 | +0.020 | [−0.027, +0.070] | 4/10 | 0.438 |
| xgb | 0.8 | 0.148 | 0.111 | −0.037 | [−0.047, −0.026] | **0/10** | **0.004** |
| xgb | 1.0 | 0.203 | 0.162 | −0.041 | [−0.061, −0.020] | 1/10 | **0.008** |

**The advantage is not stable.** At 20% coverage Qwen is better on 4 of 10 seeds against both
baselines, with p = 0.31 and 0.44 — the mean comes from a large margin on a minority of folds, which
is the pattern this project has twice withdrawn claims over. At high coverage the deficit is
consistent and significant (0/10 seeds at 80% against XGBoost). The crossing sits between 40% and
50% coverage.

Scale check on the 2.1%: at 20% coverage a fold has 8–15 accepted molecules, so the statistic is
"zero or one error". Its SD across seeds (0.048) is larger than its mean.

## 3 The cascades

`cascade_designs.csv`. Every design and every comparator is scored on the **entire test fold**, so
the compounds are identical by construction (asserted per seed in the code). Design A is Qwen gating
with XGBoost catching abstentions; design B is the same with the random forest.

### Oracle gate (coverage set on the test fold — upper bound, not deployable)

Frozen-rule gate. Positive Δ means the cascade beats the fallback used alone.

| target | realized coverage | fallback | cascade error | fallback alone | Δ | cascade better on |
|---|---|---|---|---|---|---|
| 0.1 | 0.112 | xgb | 0.1624 | 0.1624 | **0.0000** | 0/10 |
| 0.2 | 0.201 | xgb | 0.1624 | 0.1624 | **0.0000** | 0/10 |
| 0.3 | 0.302 | xgb | 0.1642 | 0.1624 | −0.0018 | 0/10 |
| 0.4 | 0.416 | xgb | 0.1589 | 0.1624 | +0.0036 | 2/10 |
| 0.5 | 0.526 | xgb | 0.1585 | 0.1624 | +0.0040 | 2/10 |
| 0.1–0.3 | — | rf | = 0.1726 | 0.1726 | **0.0000** | 0/10 |
| 0.4 | 0.416 | rf | 0.1672 | 0.1726 | +0.0054 | 2/10 |

**Exactly zero at 10–30% coverage**, for both fallbacks and both Qwen arms. Not "no significant
difference" — no difference. Above 30% a difference appears, of 0.004–0.005 error on 2 of 10 seeds,
well inside the noise floor and only in the oracle configuration.

### Validated gate (threshold frozen on Qwen's validation fold)

Qwen's validation predictions **do** exist for all ten seeds (59–97 molecules each), so an honest
gate is evaluable: take the absolute confidence cut giving the target coverage on validation, freeze
it, apply it to test, and report whatever coverage results.

| target | realized test coverage | fallback | cascade error | fallback alone | Δ |
|---|---|---|---|---|---|
| 0.1 | 0.128 | xgb | 0.1624 | 0.1624 | 0.0000 |
| 0.2 | 0.252 | xgb | 0.1638 | 0.1624 | −0.0014 |
| 0.3 | 0.380 | xgb | 0.1666 | 0.1624 | −0.0042 |
| 0.4 | 0.519 | xgb | 0.1698 | 0.1624 | −0.0073 |
| 0.5 | 0.604 | xgb | 0.1691 | 0.1624 | −0.0067 |

**The honest version is worse than the fallback at every target above 10%**, and the threshold does
not transfer: a cut calibrated for 40% validation coverage accepts 52% of the test fold. The
validation folds are 59–97 molecules, which is the same resolution problem that made
validation-fitted recalibration fail in `qwen_performance_gap_2026-11-17.md` §2.

### The comparator the brief asked for: baseline-gated, Qwen as fallback

This is oracle-only, because **no validation predictions are stored for rf or xgb** —
`scripts/run_sota.py` computes them for tuning and returns only test predictions. Reported for
completeness, explicitly *not* a validated result:

| gate | target | coverage | cascade error | Qwen alone | Δ | better on |
|---|---|---|---|---|---|---|
| xgb | 0.4 | 0.401 | 0.2006 | 0.2034 | +0.0028 | 2/10 |
| xgb | 0.5 | 0.505 | 0.1913 | 0.2034 | **+0.0122** [+0.0035, +0.0222] | 5/10 |
| rf | 0.5 | 0.503 | 0.2005 | 0.2034 | +0.0029 | 3/10 |

The only cascade in this document whose interval excludes zero is the one where **Qwen is the
fallback and XGBoost is the gate** — the opposite of the proposed design — and it improves on *Qwen
alone*, not on XGBoost alone (0.191 against XGBoost's own 0.162). It is oracle-gated and it is 5/10
seeds. It is not a result; it is the arithmetic of mixing a worse model into a better one at high
coverage.

## 4 Why: the confidence is redundant, not complementary

`cascade_overlap.csv`, at the oracle top-20%.

| gate | fallback | accepted | **decision disagreements on accepted** | disagreements on the whole fold | Jaccard of accepted sets | gate error there | fallback error there | both wrong | φ(errors) |
|---|---|---|---|---|---|---|---|---|---|
| qwen_frozen_rule | rf | 12.9 | **0.0** | 5.2 | 0.433 | 0.0410 | 0.0410 | 0.0410 | 0.714 |
| qwen_frozen_rule | xgb | 12.9 | **0.0** | 6.2 | 0.362 | 0.0410 | 0.0410 | 0.0410 | 0.641 |
| qwen_qlora | rf | 13.0 | **0.0** | 5.1 | 0.407 | 0.0205 | 0.0205 | 0.0205 | 0.743 |
| qwen_qlora | xgb | 13.0 | **0.0** | 6.1 | 0.350 | 0.0205 | 0.0205 | 0.0205 | 0.672 |

Read the row carefully. The two models disagree on 5–6 molecules per fold **overall**, and on
**none** of the molecules Qwen accepts — in every one of the 40 (gate, fallback, seed) cells. `both
wrong` equals the gate's error exactly, meaning every mistake Qwen makes inside its confident set is
also the baseline's mistake.

And note what is *not* the explanation: the accepted **sets** differ a lot (Jaccard 0.35–0.43; Qwen
accepts 5–6 molecules per fold that the baseline's own top-20% would not). So Qwen's confidence
ordering is genuinely different from the baselines' — it just has no decision consequences, because
wherever it is confident, everyone already agrees.

This is §5 of `qwen_diagnostic_2026-11-16.md` (φ = 0.751, 1.8 points of oracle headroom) in its
sharpest form: on the subset where Qwen is confident, the headroom is exactly zero.

## 5 Practical usefulness, stated plainly

At 20% coverage the arithmetic is: **≈13 of 64 molecules per fold** are handled by Qwen at ≈4%
error, and **≈51 still require the fallback** — which would have classified those 13 identically.
So the trade-off question does not arise. Nothing is screened that the fallback was not going to
screen the same way, and the operator ends up running the fallback on the whole set anyway unless
they are willing to accept a model whose accepted predictions are, molecule for molecule, the same.

Even granting a hypothetical where the decisions did differ: 2.1% error on 13 molecules is zero or
one error, with a between-seed SD larger than the mean, and the threshold does not transfer from
validation. No claim about laboratory or screening value follows from any of this, and none is made
here.

## 6 Established vs hypothetical

**Established on existing predictions**

1. The committed 2.1% at 20% coverage reproduces to 2.6e-4, and is an **oracle** number: coverage
   chosen on the test fold.
2. Confidence is `|p̂ − 0.5|`, equivalent to the two other candidate definitions.
3. Qwen and both baselines produce **identical classifications** on Qwen's accepted 20%, on all ten
   seeds — so the cascade error equals the fallback's error identically at ≤20–30% coverage.
4. XGBoost is the better selective predictor over the whole curve (AURC 0.091 vs 0.107) and at 10%
   coverage, and reaches a 2% error target at higher coverage (0.322 vs 0.289).
5. The 20% advantage is 4/10 seeds, p = 0.31–0.44; the high-coverage deficit is 0/10 seeds,
   p = 0.004.
6. The validated-gate cascade is **worse** than the fallback alone at every target above 10%, and
   the validation threshold does not transfer (40% target → 52% realized).
7. The arm in force (frozen `valid_auroc` rule) has a worse selective curve than the committed arm
   the asset was measured on.

**Hypothetical, or not decidable here**

- Whether a cascade could help at 40–60% coverage. The oracle numbers there are +0.004 to +0.005 on
  2 of 10 seeds, inside the noise floor, and the honest version is negative. Would need a gate
  threshold that transfers, which these validation folds cannot supply.
- Whether a *different* gate statistic (not `|p̂ − 0.5|`) would select molecules where the models
  actually disagree. Nothing here tests that, and the §4 result is specifically about this gate.
- Whether Qwen's confidence ordering has value for something other than routing — ranking for
  review, say, rather than deciding. Out of scope and untested.

**Would need new artifacts**

- Stored validation-fold predictions for rf and xgb. Without them, no baseline-gated comparator can
  be honestly thresholded, and the comparison in §3's third table is permanently oracle-only. This
  is a *recording* change, not a training one: `run_sota.py` already computes those predictions for
  tuning and discards them.
- Larger validation folds, for any threshold meant to transfer. 59–97 molecules is not enough, and
  that is a dataset limit rather than a code one.

## 7 Statistical limitations

- All intervals are percentile bootstraps over **10 seeds**; effects of 0.004–0.005 are a tenth of
  the project's documented ~0.06 noise floor.
- Molecules are never treated as independent: everything is paired per seed on byte-identical folds,
  and the per-seed tables in `cascade_*_per_seed.csv` are the primary record.
- Oracle configurations are labelled as such everywhere and are used only to rule the cascade
  *out*, which is the direction a bound is valid in. The one oracle result that favours a cascade
  (§3, third table) is reported but not relied on.
- Test labels were used for threshold selection **only** inside the explicitly-labelled oracle
  arms. The validated arm's cut is a function of the validation frame alone, which the tests assert
  by construction.
- The central §4 result is an exact count, not an estimate, so it carries no interval — but it is a
  count on 435 distinct molecules across 12 publications, and it would not necessarily hold on
  other chemistry.
- No clinical, laboratory or drug-discovery efficacy claim is made or implied anywhere in this
  document.

## 8 Recommendation

**The cascade does not merit further investigation on this dataset, and the selective-prediction
asset should be withdrawn as a research direction.** Recommendation 3 of
`qwen_performance_gap_2026-11-17.md` §7 — "if the aim is a useful model, change the endpoint" — is
withdrawn with it: the endpoint change was predicated on the confidence ordering carrying decision
value it does not have here.

What survives is narrow and worth recording rather than pursuing: Qwen's confidence ordering **is**
different from the baselines' (accepted-set Jaccard 0.35–0.43) and it **is** well-ordered against
its own errors. Those two facts are simply not enough, because the molecules it is sure about are
the ones nothing gets wrong.

The one cheap, non-training change worth making whenever the baselines are next run: **store their
validation-fold predictions.** `run_sota.py` computes and discards them, and their absence is what
makes a whole class of comparison permanently oracle-only — the same recording defect as the
per-epoch adapters in `qwen_full_precision_readout_2026-11-17.md` §6.
