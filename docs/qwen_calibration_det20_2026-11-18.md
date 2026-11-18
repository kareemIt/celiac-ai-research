# Can post-hoc calibration make the fine-tuned Qwen arm reliable? — 2026-11-18

**Research question.** §5.23 of the paper established that the deterministic 20-seed Qwen arm is
significantly worse *calibrated* than all three cheap baselines while showing no established
difference in *discrimination*. Calibration is a post-hoc, nearly free fix, so: can it make the
fine-tuned model's probabilities mean something, even though its ranking ability will not change?

**Answer, in one paragraph.** Yes, substantially, and it does not change the paper's conclusion.
A method chosen on validation data alone improves test Brier by **−0.026** (95% CI [−0.045,
−0.009], Holm-corrected p = 0.044) and test log loss by **−0.189** ([−0.362, −0.054], Holm
p = 0.025). Discrimination is untouched, as it must be. But **ECE does not improve significantly**
(Holm p = 0.19), and calibrated Qwen still does not reach the *uncalibrated* baselines on Brier
(+0.026 against RF, +0.027 against XGBoost, CIs excluding zero, better on 2 of 10 shared seeds). On
log loss it reaches parity with uncalibrated XGBoost (−0.0008) and beats logistic regression
(−0.028). So calibration closes much of the reliability gap on the proper scoring rules without
overturning the ranking, and **calibrated Qwen is not superior to the traditional models on any
metric measured here.**

No training, no GPU, nothing archived touched. Everything is under `results/calibration_det20/`.

| | |
|---|---|
| script | [`scripts/analyse_det20_calibration.py`](../scripts/analyse_det20_calibration.py) |
| tests | [`tests/test_det20_calibration.py`](../tests/test_det20_calibration.py), 7 passing |
| inputs | `results/jev_qlora_preds_tg2v2_det20.csv` (committed), `results/calibration_tg2v2_scaffold.csv` (committed) |
| outputs | `results/calibration_det20/{per_seed,summary,selection,reliability,baselines,versus_baselines}.csv` |
| reused | `src/evaluation/calibration.py` — temperature, Platt and isotonic, unchanged |

---

## 1 Design: why method *selection* is the part that needed building

The calibrators already existed and were already fit on validation folds only. The gap was
elsewhere. The prior analysis (`scripts/calibrate_qlora.py`) reports all four methods scored on
**test**, and a reader who picks the best row from that table has chosen a method using test
labels — exactly what requirement 4 of this investigation forbids. The mean of such a table is not
what any deployment would have obtained.

So the deployable arm here is `selected`:

1. Inside each seed's **validation fold only**, estimate each method's out-of-sample negative
   log-likelihood by stratified 5-fold cross-validation.
2. Pick the winner; ties go to the simpler method in the order none → temperature → Platt →
   isotonic, so a calibrator is chosen only when it beats *doing nothing*.
3. Refit that method on the whole validation fold and apply it, unchanged, to test.

Test labels are read exactly once per seed: to score the final numbers.

The cross-validation is not ceremony. Scored in-sample, isotonic regression wins essentially
always on folds of this size — it can drive in-sample NLL near zero — so an in-sample selection
would have picked the worst method on every seed. A test asserts that this risk is live in the
fixture and that the selection resists it.

**Sample size.** Validation folds hold 49–97 molecules (median 72), each with at least 10 of both
classes, so temperature (1 parameter) and Platt (2 parameters) are comfortable. Isotonic is
non-parametric and marginal at that size; it was included because requirement 3 asks whether the
sample supports it, and §3 is the answer: it does not.

**The contamination caveat, stated rather than buried.** The validation fold used to fit the
calibrators is the same fold that selected each seed's training epoch. It never contributed a
gradient, but it is not pristine — one discrete choice among three epochs was made on it. The
alternative, a fourth fold, would cost ~60 molecules from an already small set. This is the same
caveat `calibrate_qlora.py` has always carried, and it is a reason to treat these gains as
*optimistic by an unmeasured but small amount*, not as a reason to discard them.

---

## 2 Which method validation actually chose

| chosen on validation | seeds |
|---|---|
| Platt | 7 |
| none (no calibration) | 6 |
| temperature | 6 |
| isotonic | 1 |

Fitted temperature across seeds: **2.19 ± 1.19** (range 0.96–5.33). A temperature above 1 means
the model is overconfident, which is the expected direction and matches §5.23's ECE of 0.206.

**No single method dominates, and on 6 of 20 seeds validation declined to calibrate at all.** That
is a result, not noise: a fixed recipe applied blindly would have calibrated those six anyway. It
also means any paper table quoting "temperature scaling improves Qwen" is quoting a method that
validation would not have selected on 14 of 20 seeds.

---

## 3 Test-fold metrics by method

Means over 20 seeds. **The four fixed rows are diagnostics** — choosing among them by these columns
would be selection with test labels. Only the `selected` row describes a deployable procedure.

| method | AUROC | AUPRC | Brier | ECE | log loss |
|---|---|---|---|---|---|
| none | 0.8067 | 0.8114 | 0.1989 | 0.2058 | 0.7122 |
| temperature | 0.8067 | 0.8114 | 0.1760 | 0.1780 | 0.5299 |
| Platt | 0.8067 | 0.8114 | 0.1748 | 0.1780 | 0.5351 |
| isotonic | 0.7877 | 0.7623 | 0.1838 | **0.1606** | 0.9583 |
| **selected** (deployable) | 0.8075 | 0.8090 | **0.1731** | 0.1754 | **0.5236** |

**Isotonic behaves exactly as predicted in §1.** It posts the best ECE of any method and the worst
log loss of any method including no calibration at all (0.958 against 0.712) — the signature of a
fit that reproduces the bin frequencies of its own small training fold while making confident
errors out of sample. It also costs AUROC (−0.019) and AUPRC (−0.049) by creating ties. **A reader
ranking these rows by ECE would deploy the worst method in the table**, which is the clearest
argument in this document for selecting on a proper scoring rule rather than on ECE.

---

## 4 Paired changes from uncalibrated, test fold

Paired per seed, bootstrap CIs over seeds, Wilcoxon, Holm-corrected within each metric family.
Pairing is over seeds and never over molecules — pooling molecules would count one scaffold split
as independent evidence many times over.

| method | metric | uncal. | cal. | Δ | 95% CI | improved | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| **selected** | **Brier** | 0.1989 | 0.1731 | **−0.0258** | [−0.0455, −0.0095] | 11/20 | 0.011 | **0.044** |
| **selected** | **log loss** | 0.7122 | 0.5236 | **−0.1886** | [−0.3622, −0.0536] | 11/20 | 0.006 | **0.025** |
| selected | ECE | 0.2058 | 0.1754 | −0.0305 | [−0.0612, −0.0031] | 10/20 | 0.064 | 0.192 |
| temperature | Brier | 0.1989 | 0.1760 | −0.0230 | [−0.0413, −0.0073] | 15/20 | 0.012 | **0.044** |
| temperature | log loss | 0.7122 | 0.5299 | −0.1823 | [−0.3578, −0.0492] | 13/20 | 0.019 | 0.058 |
| temperature | ECE | 0.2058 | 0.1780 | −0.0278 | [−0.0602, +0.0022] | 12/20 | 0.231 | 0.432 |
| Platt | Brier | 0.1989 | 0.1748 | −0.0241 | [−0.0436, −0.0070] | 14/20 | 0.036 | 0.072 |
| Platt | log loss | 0.7122 | 0.5351 | −0.1771 | [−0.3521, −0.0441] | 14/20 | 0.033 | 0.066 |
| isotonic | log loss | 0.7122 | 0.9583 | **+0.2461** | [+0.0321, +0.4959] | 6/20 | 0.053 | 0.066 |

**What survives correction:** the selected arm's Brier and log loss improvements, and fixed
temperature's Brier. **What does not: ECE, for every method.** The headline must therefore be
stated on the proper scoring rules, and the paper's existing ECE-based framing of Qwen's
unreliability is *not* repaired by calibration.

### 4.1 Discrimination is unchanged, as a construction check

| method | ΔAUROC | ΔAUPRC |
|---|---|---|
| temperature | **0.000000** | **0.000000** |
| Platt | **0.000000** | **0.000000** |
| isotonic | −0.0191 | −0.0491 |
| selected | +0.0008 | −0.0024 |

Temperature and Platt are strictly monotone maps of the score, so this is exact to the printed
digit by construction, not an empirical finding; it is reported because an implementation bug would
show up here first, and a test pins it. The selected arm moves by a hair only because one seed
chose isotonic. **Calibration cannot and did not improve Qwen's ranking ability** — the answer to
the research question's "even if its discrimination does not improve" is that it provably does not.

---

## 5 Does the gain hold across seeds, or ride on a few runs?

Requirement 10, and the answer is partly uncomfortable.

| | |
|---|---|
| improved | 11 / 20 |
| worsened | 3 / 20 |
| unchanged (validation chose no calibration) | 6 / 20 |
| of the 14 seeds that applied a calibrator | **11 improved, 3 worsened** |
| median ΔBrier | **−0.0126** |
| mean ΔBrier | −0.0258 |
| sum of the 3 largest gains | −0.311, of a total of −0.517 (**60%**) |
| largest single gain / loss | −0.1460 / +0.0283 |

So: the median seed improves, and 11 of the 14 seeds that actually applied a calibrator improved,
which makes this more than an artifact of a few runs. **But 60% of the total gain comes from three
seeds** (19, 18, 9), and those are among the hardest folds — seed 19 has the arm's worst test AUROC
(0.561) and its ΔBrier is −0.146, five times the mean.

The mechanism is coherent rather than suspicious: calibration helps most where the uncalibrated
model was most overconfident, and the model is most overconfident on the folds it handles worst. The
honest summary is **a real improvement, concentrated where the model was worst, with a positive
median and three of fourteen seeds made worse.**

Reliability-diagram data for every method and seed is in
`results/calibration_det20/reliability.csv` (10 equal-width bins, test fold, mean predicted against
observed frequency per bin).

---

## 6 Calibrated Qwen against the baselines

Paired on seeds 0–9, the ten the baselines' calibration sweep shares with this arm. **Pairing is
legitimate only because the folds coincide**, which the script asserts rather than assumes — the
per-seed test sizes match exactly (42, 68, 70, 51, 71, 57, 72, 72, 69, 66), and the comparison is
skipped if a future sweep derives different splits. The remaining ten seeds have no baseline
calibration counterpart, so this section is 10 seeds where the rest of the document is 20.

Negative Δ = calibrated Qwen better; both metrics are lower-is-better.

| vs | their calibration | metric | Qwen | baseline | Δ | 95% CI | Qwen better |
|---|---|---|---|---|---|---|---|
| XGBoost | none | Brier | 0.1538 | 0.1264 | +0.0274 | [+0.0017, +0.0531] | 2/10 |
| RF | none | Brier | 0.1538 | 0.1278 | +0.0260 | [+0.0048, +0.0492] | 2/10 |
| logreg | none | Brier | 0.1538 | 0.1360 | +0.0178 | [−0.0111, +0.0477] | 4/10 |
| XGBoost | none | log loss | 0.4743 | 0.4751 | **−0.0008** | [−0.1466, +0.1083] | 3/10 |
| RF | none | log loss | 0.4743 | 0.4391 | +0.0352 | [−0.0417, +0.1056] | 3/10 |
| logreg | none | log loss | 0.4743 | 0.5020 | −0.0277 | [−0.1519, +0.0768] | 6/10 |
| XGBoost | temperature | log loss | 0.4743 | 0.4143 | +0.0600 | [−0.0056, +0.1285] | 4/10 |

Three things worth separating:

1. **On Brier, calibration does not close the gap.** Calibrated Qwen remains worse than
   uncalibrated RF and XGBoost, with CIs excluding zero and only 2 of 10 seeds better. (Wilcoxon
   p = 0.064 at ten seeds, where the two-sided floor is 0.002, so this is the familiar
   small-sample limit rather than evidence of equivalence.)
2. **On log loss it reaches parity with uncalibrated XGBoost** (−0.0008, essentially identical) and
   beats logistic regression. This is the one place in the whole study where the fine-tuned model
   matches a cheap baseline on a reliability metric.
3. **Calibration makes the baselines' Brier worse, not better** — RF 0.128 → 0.142 under
   temperature, XGBoost 0.126 → 0.127, logreg 0.136 → 0.144. They were already well calibrated, so
   post-hoc fitting on 49–97 validation points only adds variance. The gap therefore narrows partly
   because Qwen improves and *not at all* because the baselines do.

**This does not make Qwen competitive.** It is still behind on AUROC (§5.23), behind on Brier after
calibration, and matches a baseline on exactly one metric. The defensible claim is that
*calibration repairs a specific, real deficiency* — overconfidence, temperature 2.19 — without
altering the model's standing.

---

## 7 Limitations

1. **ECE does not improve significantly** (Holm p = 0.19), and the method with the best ECE
   (isotonic) is the worst by log loss. Any claim that calibration fixes Qwen's reliability must be
   stated on proper scoring rules only.
2. **The calibration fold also selected the training epoch** (§1). Gains are optimistic by a small,
   unmeasured amount.
3. **60% of the gain comes from 3 of 20 seeds** (§5), all hard folds.
4. **Ten seeds, not twenty, in §6**, because the baselines' calibration sweep covers ten.
5. **Isotonic is not supported at this sample size** and is reported as a negative result.
6. **Precision, not generalization.** As in §5.23, all 20 seeds draw from the same 720 molecules
   and the same source-paper population; these seeds vary only the scaffold split.
7. The §5.23 limitations carry over unchanged: 9 of 20 seeds hit the three-epoch budget, and the
   `valid_brier` → `valid_auroc` rule change is confounded with determinism in the archived-draw
   comparison.

## 8 Reproduce

```sh
python scripts/analyse_det20_calibration.py     # CPU, seconds
python -m pytest tests/test_det20_calibration.py -q
```
