# Canonical row ordering, and what a ranking-stability experiment would cost

Two things: §1–3 are a **fix that is done and tested**; §4–6 are a **design and a cost estimate for
work not yet run**, which is what was asked for before any large retraining starts.

## 1. The fix

`scripts/export_splits.py` now takes `--order`, defaulting to `canonical`:

- the molecules are sorted by canonical SMILES **before anything is derived**
  (`src.data.chem.canonical_order`), and
- the exported rows are written in a fixed `(protocol, seed, fold, smiles)` order.

```
python scripts/export_splits.py                 ->  results/splits_tg2_canonical.csv
python scripts/export_splits.py --target tg2v2  ->  results/splits_tg2v2_canonical.csv
python scripts/export_splits.py --order table   ->  results/splits_tg2.csv   (as committed)
```

Both canonical files are written and committed. **No historical file is touched**: `--order
canonical` writes `splits_{target}_canonical.csv` and can never land on `splits_tg2.csv` or
`splits_tg2v2.csv`, the table-order files every number in `results/` was scored on. A test pins that
the two path templates are disjoint.

**Why sort the input and not just the output.** Sorting the output is enough for byte-identity of
the file, but `deal_papers` (the `paper_grouped` protocol) breaks ties in `value_counts` by order of
appearance, so the **membership** of a grouped fold — not merely its stored order — depends on how
the table was concatenated. Sorting the input closes that too, and
`test_grouped_fold_membership_is_invariant_too` exercises it on CDK2, the target that uses the
protocol.

## 2. What it changes, and what it does not

Verified by re-deriving at 3 seeds in `tests/test_split_row_order.py`, and at the full 20 seeds
directly against the **committed** `splits_tg2.csv` and `splits_tg2v2.csv` — aligned on
`(split_kind, seed, fold, smiles)`, every column included:

| protocol | rows (tg2 / tg2v2) | canonical vs committed table order |
| --- | --- | --- |
| `scaffold` | 12,620 / 14,400 | **pure reordering** — identical rows, identical folds |
| `scaffold_pub` | 8,880 / 8,880 | **pure reordering** |
| `paper_lopo` | 4,884 / 4,884 | **pure reordering** |
| `random` | 12,620 / 14,400 | **membership changes** (1,296 of 1,893 rows at 3 seeds) |

The first three are the protocols that carry every reported claim, and for them the canonical export
re-scores *the same experiment*: `chem.group_split` assigns whole Murcko-scaffold or publication
groups, and which group a molecule belongs to is a property of the molecule, not of its row.

`random` is the exception and it is expected: it groups on `np.arange(len(df))`, one group per row
*position*, so it is a split of positions rather than of molecules and reordering necessarily
reassigns it. It is the leakage control and is never reported as generalization. A test pins the
exception so it stays visible instead of being rediscovered as drift.

## 3. The artefact this removes

The 0.612 → 0.668 move in the random forest's leave-one-publication-out mean
([`determinism_2026-11-11.md`](determinism_2026-11-11.md)) was caused by 31 molecules gaining a
PubChem IC50 under the corrected label policy, moving from the ChEMBL block of `tg2.combined` into
the PubChem block, and shifting 2,797 row positions. On the canonical exports that mechanism is
gone:

| | `splits_tg2.csv` vs `splits_tg2v2.csv` | canonical pair |
| --- | --- | --- |
| `paper_lopo` stored order identical | **no** | **yes** |
| `scaffold_pub` stored order identical | **no** | **yes** |
| columns that differ | `source` (341 rows / 31 molecules) | `source` only (unchanged) |

`source` is provenance; no model reads it. So a v1-versus-v2 comparison run on the canonical files
measures the label policy, which is what it was always supposed to measure.

**What this does not do:** it does not make `paper_lopo` precise. The resolution floor measured over
330 passes came from two separate perturbations — row order (0.0744) *and* the estimator's own
`random_state` (0.0970) — and canonical ordering removes only the first, and only as a source of
*accidental* variation between otherwise-equivalent datasets. The seed axis is untouched. Quantifying
what is left is §4.

## 4. Ranking stability: the design

**Question.** Over how large a difference can we actually order two models, per protocol, given that
one perturbation of no scientific interest moves a `paper_lopo` mean by 0.07–0.10?

**Precondition.** Run on the canonical exports. On the table-order files the row-order axis is
confounded with the stored order, which is the mistake this whole line of work is correcting.

**Three axes, measured separately rather than pooled into one tolerance.** The 0.0744 figure is the
row-order effect on *one* model's *one* protocol mean; it is not a universal significance threshold
and must not be used as one.

| arm | what varies | what is held fixed |
| --- | --- | --- |
| **A. estimator seed** | the model's `random_state` | data, labels, folds, row order |
| **B. row order** | a permutation of the training rows within each fold | data, labels, folds, seed |
| **C. folds** | the fold itself (free — each replicate already spans all folds) | everything else |

**Models:** random forest, XGBoost, logistic regression — the three the brief names, and the three
whose per-fit cost makes replication affordable. Frozen ChemBERTa-2 and logistic regression are also
the algorithms that *cannot* see row order, which makes them the control for arm B.

**Protocols:** `scaffold` (20 seeds) and `paper_lopo` (11 folds). `scaffold_pub` optional, see the
cost table.

**Comparison.** Every model scores the **identical test molecules** in each fold, so all comparisons
are paired at the fold level: report ΔAUROC per fold, never a difference of two independently
averaged means.

**Uncertainty, accounting for dependence.** A `paper_lopo` fold *is* a publication — one congeneric
series, one laboratory, one assay — so molecules within a fold are strongly dependent and a
molecule-level bootstrap would understate the interval (the paper already argues this at §1034, and
`docs/second_target.md` measured pooled folds narrowing intervals by 15–18%). Resample **folds /
publications**, not molecules: a cluster bootstrap over the 11 publications for `paper_lopo`, and
over scaffold groups for the scaffold arms.

**Outputs.**
1. per-protocol, per-model standard deviation of the AUROC mean under arm A and under arm B, kept
   apart — these are the resolution floors, and there is one per (model, protocol), not one global;
2. the distribution of the **rank vector** of the three models across replicates: how often the
   ordering changes at all, Kendall's τ between replicates, and the probability the top model
   changes;
3. a paired ΔAUROC with a publication-clustered CI per model pair;
4. an explicit list of which conclusions survive and which are unresolvable at n = 11 folds and
   n = 20 seeds. With 11 folds a paired difference needs to be large before it clears the clustered
   interval, and saying so is part of the result.

## 5. The cost

Measured, not guessed: the `seconds` column of `results/sota_tg2.csv` records every fit of the
existing sweep on this machine, tuning over the 12-configuration grid included.

| model | per fit, `scaffold` | per fit, `paper_lopo` | per fit, `scaffold_pub` |
| --- | --- | --- | --- |
| random forest | 15.3 s | 9.7 s | 7.4 s |
| XGBoost | 9.3 s | 8.2 s | 3.8 s |
| logistic regression | 16.8 s | 17.0 s | 14.8 s |

One **replicate** = all three models across all folds of an arm.

| scope | per replicate | 10 replicates × 2 arms (A and B) |
| --- | --- | --- |
| `scaffold` + `paper_lopo` | 20.2 min | **6.7 CPU-hours** ← recommended |
| + `scaffold_pub` | 28.9 min | 9.6 CPU-hours |
| 20 replicates instead of 10, `scaffold` + `paper_lopo` | 20.2 min | 13.5 CPU-hours |

**No GPU, and it parallelizes by model**; logistic regression is the long pole at about 2.9 hours of
the 6.7, so three processes bring the wall time to roughly 3 hours.

### Correction, measured 2026-11-12 after a one-replicate smoke test

The estimate above was taken from `results/sota_tg2.csv` and **under-costs XGBoost by about 3.5×**.
Measured per fold on `paper_lopo` by `scripts/run_ranking_stability.py`: random forest **7.2 s**
(predicted 9.7), logistic regression **16.3 s** (predicted 17.0), XGBoost **29.2 s** (predicted
8.2). The sweep's recorded seconds are not wrong, they are a different configuration of the same
grid; the per-fold figure to plan with is the one above.

| revised scope | per replicate | 10 replicates × 2 arms |
| --- | --- | --- |
| `scaffold` + `paper_lopo`, 3 models | 30.6 min | **≈10.2 CPU-hours** (XGBoost is 6.1 h of it) |

The recommended scope is unchanged — the question and the design are the same, and the sweep is
resumable (it appends per block and skips what is already present), so the scope can be cut later
without discarding work. **Launched at the full 10-replicate scope on 2026-11-12.**

**For contrast, the same design over all ten leaderboard entrants would cost about 4.1 hours per
replicate — 81 GPU-hours for 10 replicates on two arms.** That is not recommended. If the ranking
question has to reach the deep entrants, the affordable version is arm A only, 5 replicates,
`paper_lopo` only.

**Related, and much cheaper: the FXIIIa leave-it-out sensitivity arm**
([`fxiiia_annotation_2026-11-12.md`](fxiiia_annotation_2026-11-12.md) §6) is one pass of the three
CPU models over a 566/655-molecule variant — about 20 minutes, no replication needed, since it asks
a dataset question rather than a stability one.

## 6. Status, and the first result

The sweep is **running** at the recommended scope (`scripts/run_ranking_stability.py`, 1,860 fits),
writing `results/ranking_stability_tg2.csv` and `..._preds_tg2.csv`.
`scripts/analyse_ranking_stability.py` does §4's analysis once it finishes.

The one-replicate smoke test already settles that the harness measures what it claims. Between
`arm=seed, rep=0` and `arm=order, rep=0` — identical data, labels, folds and estimator seed, with
**only the training row order permuted**:

| model | `paper_lopo` mean AUROC | folds moved |
| --- | --- | --- |
| logistic regression | 0.6245 → 0.6245 (**+0.0000**) | **0 of 10** |
| random forest | 0.6571 → 0.6075 (**−0.0495**) | 10 of 10 |
| XGBoost | 0.6576 → 0.5677 (**−0.0899**) | 10 of 10 |

Logistic regression is the control — lbfgs on a fixed design matrix cannot see row order — and it
does not move at all, so the movement in the other two is the perturbation and not the harness.
A single permutation already costs XGBoost 0.09 of AUROC on this protocol, which is larger than
most differences the leaderboard is read for. The remaining replicates turn that into a floor per
model rather than an anecdote.

`perturbed` and `cluster_bootstrap` are pinned by `tests/test_ranking_stability.py` (7 cases),
including that the molecule-level bootstrap is the one that understates the interval when two
publications disagree about the sign.

## 7. The result, measured 2026-11-13

The sweep finished: **1,860 fits, 9.2 hours**, 10 replicates × 2 arms × 3 models × 2 protocols.
`results/ranking_stability_tg2.csv` holds every fit, `..._preds_tg2.csv` every held-out prediction,
`..._summary_tg2.csv` the four tables below. Logistic regression's spread is **0.0000 in all four of
its cells**, so the harness measures the perturbation and not itself.

### 7.1 The floors are not one number

Standard deviation, and worst-case range, of the protocol mean AUROC over 10 replicates:

| protocol | model | seed arm sd (range) | order arm sd (range) |
| --- | --- | --- | --- |
| `paper_lopo` | random forest | 0.0125 (0.0350) | **0.0317 (0.0848)** |
| `paper_lopo` | XGBoost | **0.0322 (0.1084)** | 0.0140 (0.0395) |
| `paper_lopo` | logistic regression | 0.0000 | 0.0000 |
| `scaffold` | random forest | 0.0027 (0.0077) | 0.0034 (0.0116) |
| `scaffold` | XGBoost | 0.0034 (0.0112) | 0.0022 (0.0063) |
| `scaffold` | logistic regression | 0.0000 | 0.0000 |

**The single 0.0744 figure was not a threshold and using it as one would have been wrong in both
directions.** It came from one model on one protocol under one perturbation. The measured floors span
**0.0000 to 0.1084** — a 30× range across cells — and which arm is worse is not even consistent:
row order is the larger perturbation for the random forest (0.0848 against 0.0350), while the
estimator seed is the larger one for XGBoost (0.1084 against 0.0395). Neither model dominates the
other on sensitivity, so no single number covers them.

The protocol gap is the clean part: `scaffold` floors are **0.006–0.012** wide against
`paper_lopo`'s **0.035–0.108**, roughly 10× tighter, and the reason is arithmetic — 20 scaffold
folds averaging ~63 test molecules each against 11 publication folds, 3 of which hold fewer than 20.

### 7.2 The ranking does not survive on `paper_lopo`

Modal rank vector over the 10 replicates of each arm:

| protocol | arm | distinct orderings | modal | top model |
| --- | --- | --- | --- | --- |
| `paper_lopo` | seed | 2 | rf > logreg > xgb, 90% | **changes** (xgb tops 1 rep) |
| `paper_lopo` | order | 2 | rf > logreg > xgb, 70% | **changes** (logreg tops 3 reps) |
| `scaffold` | seed | 2 | rf > xgb > logreg, 80% | stable (2nd/3rd swap) |
| `scaffold` | order | 1 | rf > xgb > logreg, 100% | stable |

On `paper_lopo` the **identity of the best of three baselines changes under a perturbation with no
scientific content at all** — in the order arm, 3 of 10 training-row permutations make logistic
regression the best model. On `scaffold` the first place is stable across all 20 replicates, but
second and third place swap in 2 of 10 seed replicates.

### 7.3 Nothing is resolvable, on either protocol

Paired per-fold ΔAUROC at the reference configuration, 95% CI from 2,000 bootstrap draws over whole
clusters — publications for `paper_lopo`, seeds for `scaffold`:

| protocol | pair | Δ | 95% CI | folds won | resolvable? |
| --- | --- | --- | --- | --- | --- |
| `paper_lopo` | logreg − rf | −0.033 | [−0.099, +0.037] | 3/10 | no |
| `paper_lopo` | logreg − xgb | −0.033 | [−0.130, +0.044] | 6/10 | no |
| `paper_lopo` | rf − xgb | −0.001 | [−0.075, +0.068] | 4/10 | no |
| `scaffold` | logreg − rf | −0.010 | [−0.024, +0.004] | 6/20 | no |
| `scaffold` | logreg − xgb | −0.004 | [−0.024, +0.017] | 8/20 | no |
| `scaffold` | rf − xgb | +0.006 | [−0.012, +0.024] | 9/20 | no |

**All six fail on both criteria**: every interval crosses zero, and every difference is smaller than
the larger perturbation floor of the two models in the pair. These three models cannot be ordered on
this dataset under either protocol. The `logreg − xgb` row also settles §5.11's inversion the same
way: logistic regression and XGBoost do swap places between the two protocols, but the swap is
−0.004 on one side and −0.033 on the other, both inside their intervals, so **the inversion is real
as an observation and unresolvable as a claim**.

Note the two failure modes are different, and conflating them would be a mistake. On `paper_lopo`
the differences are moderate (0.033) and the floor is enormous (0.108) — *the protocol is too
imprecise*. On `scaffold` the floor is small (0.012) but the differences are smaller still (0.004–
0.010) — *the models are genuinely equivalent*. More replicates would not fix either: the first needs
more publications, and the second has nothing to find.

### 7.4 What this does and does not touch in the manuscript

**It does not weaken the paper's scaffold claims**, because those are directional and an order of
magnitude larger than the 0.012 scaffold floor — Chemprop −0.132 against XGBoost is 11× the floor.
"No learned molecular representation beats the tuned fingerprint baselines" is a claim about a gap
that clears its floor comfortably.

**It does confirm, with measurement, the one claim already withdrawn**: `verification_2026-11-11.md`
§1 revised "the random forest wins" to "one of three indistinguishable baselines" on the strength of
a Holm p = 1.0. That revision was right, and the three models are now shown indistinguishable on
*both* protocols, under *both* perturbations, by a floor argument that does not depend on a p-value.

**It replaces the "~0.07" rule of thumb** that `verification_2026-11-11.md` §4, `paper.md` §7 and
`professor_summary.md` each state, with the per-cell table in §7.1. The rule was the right shape and
the wrong precision.

## 8. Follow-up analysis, 2026-11-13

Eight questions put to the finished sweep. Everything below reuses the 1,860 saved fits and 99,540
saved predictions; the only new compute is the fixed-configuration arm in §8.5, which is a twelfth
of the tuned cost. `scripts/verify_ranking_stability.py` and the extended
`scripts/analyse_ranking_stability.py` produce all of it.

### 8.1 The sweep is complete, internally consistent and reproducible

Four checks, in increasing strength (`scripts/verify_ranking_stability.py`):

| check | what it rules out | result |
| --- | --- | --- |
| complete | a dropped or duplicated block | 120 blocks, full fold set, 1,860 fits, no duplicates |
| matched | the metrics and predictions describing different fits | AUROC recomputed from the predictions, max absolute difference **exactly 0** over all 1,860 folds |
| paired | models scored on different molecules | one test set per fold across all 31 folds, every arm, rep and model |
| reproducible | a result that cannot be obtained again | sampled blocks re-fit with max difference **exactly 0** |

The `matched` check is the load-bearing one: the two files were written by the same loop but from
different objects, so recomputing every AUROC from the saved predictions is an independent test that
they describe the same fits. A mis-keyed append would show up here and nowhere else.

**One check failed on the first run, and the data was right — the check was wrong.** 60 of the 1,860
fits carry no AUROC. They are all the same fold: `paper_lopo` fold 8, publication CHEMBL4219231,
whose 10 test molecules are **all of one class**, so AUROC is undefined there for every model
equally (60 = 2 arms × 10 replicates × 3 models). The assertion now states the sharper fact — AUROC
is missing *only* where the test fold is single-class, and nowhere else — which is a stronger check
than the one it replaces.

It also means **`paper_lopo` has 10 usable folds, not 11**, wherever an AUROC is involved. The
analysis already handled this correctly (`mean` skips the missing values and the `folds` column
records the count), and the §8.7 power table is computed on the 10. Any future per-fold analysis on
this arm should expect 10.

### 8.2 Rank-first frequency, and the distribution of the differences

How often each model is the best of the three, over 10 replicates:

| protocol | arm | rf | xgb | logreg |
| --- | --- | --- | --- | --- |
| `paper_lopo` | seed | 90% | 10% | 0% |
| `paper_lopo` | order | 70% | 0% | **30%** |
| `scaffold` | seed | 100% | 0% | 0% |
| `scaffold` | order | 100% | 0% | 0% |

And the per-replicate paired differences — **4 of 12 (protocol, arm, pair) cells change sign**:

| protocol | arm | pair | mean | range over replicates | sign |
| --- | --- | --- | --- | --- | --- |
| `paper_lopo` | seed | rf − xgb | +0.073 | [−0.001, +0.121] | **flips** |
| `paper_lopo` | seed | logreg − xgb | +0.038 | [−0.033, +0.075] | **flips** |
| `paper_lopo` | order | logreg − rf | −0.023 | [−0.062, +0.022] | **flips** |
| `scaffold` | seed | logreg − xgb | −0.003 | [−0.007, +0.004] | **flips** |
| `paper_lopo` | order | rf − xgb | +0.056 | [+0.024, +0.104] | stable |
| `scaffold` | both | rf − xgb | +0.006 / +0.009 | [+0.001, +0.017] | stable |

A sign flip is the strongest available statement: two models swap places between runs that differ
only in something with no scientific content. The `scaffold` flip is the quietest and the most
awkward — it is a 0.003 difference, well inside the scaffold floor, so even the protocol that looks
stable in §7.2 cannot separate logistic regression from XGBoost.

### 8.3 Algorithmic instability is not statistical uncertainty

These are different quantities and the sweep measures both. Decomposing the variance of a per-fold
AUROC into how much one fold moves under the perturbation, and how much the folds disagree with each
other:

| protocol | model | arm | sd within fold (algorithmic) | sd between folds (sampling) | SE algorithmic | SE sampling |
| --- | --- | --- | --- | --- | --- | --- |
| `paper_lopo` | rf | order | 0.1040 | 0.1966 | 0.0104 | **0.0622** |
| `paper_lopo` | xgb | seed | 0.0764 | 0.1960 | 0.0076 | **0.0620** |
| `paper_lopo` | logreg | both | 0.0000 | 0.2255 | 0.0000 | **0.0713** |
| `scaffold` | rf | seed | 0.0140 | 0.0836 | 0.0010 | **0.0187** |
| `scaffold` | xgb | seed | 0.0155 | 0.0817 | 0.0011 | **0.0183** |

**The sampling term is six to seventy times the algorithmic term, and replication does not touch
it.** Ten replicates of the same eleven publications is not ten datasets: every replicate inherits
the same eleven laboratories, the same eleven congeneric series and the same eleven assay protocols.
Averaging them drives the algorithmic error towards zero while leaving the sampling error exactly
where it was — 0.0622, and it would still be 0.0622 at a thousand replicates.

Logistic regression makes this concrete. Its algorithmic error is *exactly* zero and its sampling
error is the **largest** of any cell, 0.0713. A perfectly stable model is not a precisely measured
one, and the two properties are routinely confused.

This is why §7.3's verdict is not "run more replicates". More replicates answer the smaller
question. Only more publications answer the larger one.

### 8.4 The bootstrap unit, and the four findings a naive analysis would have published

The same six differences under three resampling units:

| protocol | pair | publications (defensible) | molecules within folds | pooled, folds ignored |
| --- | --- | --- | --- | --- |
| `paper_lopo` | logreg − rf | [−0.097, +0.033] | [−0.115, +0.040] | **[−0.104, −0.020]** |
| `paper_lopo` | logreg − xgb | [−0.132, +0.043] | [−0.111, +0.033] | **[−0.109, −0.026]** |
| `paper_lopo` | rf − xgb | [−0.070, +0.064] | [−0.078, +0.072] | [−0.046, +0.031] |
| `scaffold` | logreg − rf | [−0.024, +0.004] | [−0.024, +0.004] | **[−0.030, −0.005]** |
| `scaffold` | logreg − xgb | [−0.024, +0.018] | [−0.020, +0.011] | **[−0.035, −0.010]** |
| `scaffold` | rf − xgb | [−0.011, +0.024] | [−0.009, +0.021] | [−0.018, +0.008] |

**Pooling the folds and resampling molecules produces four significant findings out of six, where
the defensible analysis produces none.** All four say the same thing — that logistic regression is
worse than the tree models — and all four are artefacts of treating 4,884 predictions from eleven
laboratories as 4,884 independent observations.

One result here was not what I expected, and it is worth recording rather than smoothing over:
resampling **molecules within folds** barely moves the interval at all — 1.08× the clustered width
on average, and *narrower* in two of six cases. The dependence that matters is not between molecules
inside a publication; it is between the publication means. What the average is taken over dominates
what the resampling unit is inside a fold. The naive analysis only goes badly wrong when it also
throws away the fold structure, which is precisely what pooling does.

### 8.5 Tuning's choice is nearly arbitrary — but see §9.1, which withdraws the inference

The grid is 12 configurations. Across the sweep, tuning's choice is close to arbitrary for the
random forest:

| protocol | model | distinct configurations chosen | modal share |
| --- | --- | --- | --- |
| `scaffold` | rf | **12 of 12** | 20% |
| `paper_lopo` | rf | 11 of 12 | 18% |
| `scaffold` | xgb | 8 of 12 | 28% |
| `paper_lopo` | xgb | 8 of 12 | 55% |
| `scaffold` | logreg | 4 of 4 | 65% |
| `paper_lopo` | logreg | 4 of 4 | 36% |

The random forest's validation score is nearly flat across its grid, so which configuration "wins"
is decided by noise in a small validation fold, and that configuration is then carried into the test
score. This looked like a second amplifier stacked on the first, and §9 shows it is not one: pinning the configuration does not reduce the instability. The selection counts do match `determinism_2026-11-11.md`'s
observation that the repeat arm selected one configuration every time while the perturbed arms
selected two to six.

`scripts/run_ranking_stability.py --fixed` pins each model to its modal configuration and re-runs
both arms, at a twelfth of the tuned cost, to separate estimator instability from tuning
instability. **Result in §9: it does not, and the "amplifier" reading below is withdrawn there.**

### 8.6 What canonical ordering does, and what it does not

The brief asks whether canonical ordering removes the order-induced variation while preserving the
seed-based variability. The answer is **no to the first half, and that is the correct behaviour**.

What it removes is *accidental* variation between datasets that ought to be equivalent: two exports
of the same molecules now produce byte-identical splits regardless of how the rows arrived, which is
what §2 and §3 establish. What it cannot remove is the estimator's sensitivity to the order of its
training rows. **Canonical ordering picks one point from the order-arm distribution; it does not
shrink the distribution.** The order arm in §7.1 is measured *on the canonical splits* and still
spans 0.0848 for the random forest. That is the proof: the canonical file is itself one permutation
among many, and nothing about sorting by SMILES makes the forest grown from it the right one.

Seed-based variability is untouched, as intended — the seed arm is measured on the same canonical
splits and still spans 0.0350 to 0.1084.

There is one piece of **fitted-result evidence that the canonical export preserves the folds**, and
it is stronger than a file comparison. Logistic regression cannot see row order, so if the folds had
changed, its score would move. Comparing the historical table-order run in `results/sota_tg2.csv`
against the canonical sweep:

| protocol | logreg, table order | logreg, canonical |
| --- | --- | --- |
| `scaffold`, 20 folds | 0.8485 | **0.8485** |
| `paper_lopo`, 11 folds | 0.6245 | **0.6245** |

Identical to four decimals on both protocols. The folds survived the reordering; only the row order
changed.

**What that comparison cannot do** is measure the order effect on the other two models, and it would
be easy to misread it as doing so. `run_sota` passes `fold["seed"]` as the estimator seed, which
varies per fold, while the sweep's reference configuration pins it to 0. So the random forest's
0.6122 → 0.6571 and XGBoost's 0.5732 → 0.6576 across that same boundary mix the row-order
perturbation with an estimator-seed change, and isolate neither. The order arm is the clean
measurement and the only one quoted as such. Isolating it from the historical file would mean
re-fitting the table-order splits at estimator seed 0 — about 30 minutes, and not run, because the
order arm already answers the question by construction.

### 8.7 What the saved fits still settle, at no cost

The brief asks what remains resolvable from the saved predictions and metrics alone, before
anything expensive is launched. Three things were, and they are now answered.

**The unresolvability is not an AUROC artefact — it is worse on the other metrics.** The sweep
recorded AUPRC, MCC, ECE, Brier and log loss for every one of the 1,860 fits, so the whole ranking
analysis can be redone on each at no cost. Re-ranking on each:

| metric | `scaffold`, modal order | `paper_lopo`, modal order |
| --- | --- | --- |
| AUROC | rf > xgb > logreg (80–100%) | rf > logreg > xgb (70–90%) |
| AUPRC | xgb > rf > logreg (70%) | logreg > xgb > rf (30%) / rf > logreg > xgb (40%) |
| MCC | **xgb** > rf > logreg (90–100%) | **xgb** > logreg > rf (50–60%) |
| Brier | **xgb** > rf > logreg (90–100%) | rf > logreg > xgb (60–90%) |

**The metric changes the winner as decisively as the perturbation does.** AUROC and Brier say the
random forest leads on `paper_lopo`; MCC says XGBoost does. On `scaffold`, AUROC says random forest
and both MCC and Brier say XGBoost. The top model changes across replicates in **10 of the 16
(metric, protocol, arm) cells**, against 2 of 4 for AUROC alone. Nothing here rescues a ranking;
choosing the metric after seeing the result would be the only way to produce one.

**Replicate-averaging does not close the gap, and this is the cheap proof.** Averaging each
molecule's predicted probability over all 10 replicates and re-scoring is the free version of "just
run it more times" — it removes almost all of the algorithmic instability. The gain:

| protocol | model | single replicate | averaged over 10 | gain |
| --- | --- | --- | --- | --- |
| `paper_lopo` | rf | 0.6594 | 0.6666 | **+0.0072** |
| `paper_lopo` | xgb | 0.5862 | 0.5947 | **+0.0084** |
| `scaffold` | rf | 0.8603 | 0.8635 | +0.0032 |
| `scaffold` | xgb | 0.8517 | 0.8537 | +0.0020 |

The largest gain anywhere is **0.0084**, against differences we are trying to resolve of 0.03–0.07
and floors of 0.035–0.108. Ensembling the instability away moves the mean by less than a tenth of
what would be needed. It is a real improvement and an irrelevant one.

**How many publications would be enough.** From the measured spread of the paired per-fold
differences, the folds a 0.05 difference would need:

| pair | sd of the paired difference | folds now | folds needed |
| --- | --- | --- | --- |
| logreg − rf | 0.1188 | 10 usable of 11 | **22** |
| rf − xgb | 0.1171 | 10 | **22** |
| logreg − xgb | 0.1525 | 10 | **36** |

So the design is short by roughly a factor of two to three — 22 to 36 publications against the
eleven TG2 has. That is a scale rather than a promise (it assumes the per-fold differences stay as
variable as they are), but it is the number that tells us this is a data-collection problem and not
an analysis problem. CDK2 and MAO-B, with hundreds of publications each, are where this question
can actually be settled.

**What is left that the saved data cannot answer**, in increasing cost:

| question | cost | status |
| --- | --- | --- |
| does pinning the configuration remove the instability? | ~45 min CPU | **running**, §8.5 |
| isolating the row-order effect in the historical table-order file | ~30 min CPU | not run, §8.6 — the order arm answers it by construction |
| the FXIIIa leave-it-out sensitivity arm | ~30 min CPU | not run, outstanding from the previous phase |
| do the deep entrants rank stably? | ~81 GPU-hours | not recommended; arm A only, 5 replicates, `paper_lopo` only would be ~20 |
| can these three models be ordered on TG2 at all? | unanswerable at n = 11 | needs 22–36 publications, i.e. a different target |

### 8.8 Figures

Two figures, written by `scripts/make_figures.py` from the saved CSVs only:

- `results/figures/ranking_distribution.png` — the share of replicates each model spends at rank
  1, 2 and 3, per protocol and arm. The publication arm's first place is split between two models;
  the scaffold arm's is not, but its second and third places are.
- `results/figures/paired_differences.png` — for each model pair, the publication-clustered 95%
  interval of the reference configuration **and** the ten per-replicate differences on the same
  axis. The interval is statistical uncertainty; the dot cloud is algorithmic instability; keeping
  them on one axis is the point, because the paper has been conflating them.

One thing the second figure makes visible that the tables do not: for `rf - xgb` on `paper_lopo`
the reference replicate sits at -0.001 while the other nine run up to +0.121. **The configuration
the rest of the project was fitted under is an outlier for that pair**, which is worth knowing
before any single-seed number from it is quoted.

Across two verification runs and a targeted third, **seven blocks spanning all three models and
both arms re-fit with a maximum difference of exactly zero**: rf/paper_lopo (order, reps 0 and 5),
xgb/paper_lopo (order, rep 2), and logreg/scaffold (three blocks). The random forest was checked
deliberately rather than by the sampler, since its bootstrap is the one place a reproducibility
failure would be plausible.

## 9. Retuned against pinned: the fixed-configuration sweep, 2026-11-13

A second 1,860-fit sweep, 50 minutes, pinning each model to the configuration tuning chose most
often and re-running **the same ten estimator seeds and the same ten row permutations over the same
folds**. `scripts/compare_tuning_variation.py` aligns the two sweeps cell by cell on
`(arm, rep, model, protocol, fold)` before comparing anything, so seeds, permutations, folds and
metrics are held identical. The fixed sweep passes the same four verification checks, with the same
single-class fold (`paper_lopo` 8) and max difference exactly 0 on the matched and reproducible
checks.

Pinned: rf `max_depth=8, min_samples_leaf=5, max_features=0.1` on `scaffold` and
`max_depth=None, min_samples_leaf=1, max_features=sqrt` on `paper_lopo`; xgb
`n_estimators=300, lr=0.05, max_depth=3` on both; logreg `C=0.1` / `C=0.01`.

### 9.1 This corrects §8.5

§8.5 called tuning "a second amplifier" on the strength of the selection counts alone. **The
experiment does not support that, and the claim is withdrawn.** Removing tuning does not remove the
instability; on the protocol that matters it makes the ranking *less* stable. What survives from
§8.5 is only the descriptive fact: the forest's grid selection is close to arbitrary, 12 of 12
configurations with a 20% modal share. That the selection is arbitrary turns out not to imply that
it is what drives the spread.

### 9.2 The answer differs by protocol, which is why they are reported apart

| | `scaffold` | `paper_lopo` |
| --- | --- | --- |
| mean worst-case range, retuned | 0.0092 | 0.0669 |
| mean worst-case range, pinned | **0.0049** | 0.0682 |
| cells where pinning shrinks the range | **4 of 4** | 2 of 4 |
| sign reversals, retuned | 1 of 6 | 3 of 6 |
| sign reversals, pinned | 1 of 6 | **6 of 6** |
| distinct rank orders, retuned (seed arm) | 2 | 2 |
| distinct rank orders, pinned (seed arm) | 2 | **5** |
| modal rank share, pinned (seed arm) | 90% | **60%** |

**On `scaffold`, pinning halves the AUROC spread and changes nothing else.** Every non-degenerate
cell shrinks, the random forest's order-arm range by 3× (0.0116 → 0.0038). The ranking was already
stable and stays stable, and the reversal count is unchanged at 1 of 6.

**On `paper_lopo`, pinning does not reduce the spread and makes the ranking worse.** The mean range
is flat (0.0669 → 0.0682), the seed arm goes from 2 distinct orderings at 90% modal to **5 distinct
orderings at 60% modal**, and **every one of the six pairs now reverses sign across replicates**,
against three of six when retuning. The random forest's seed-arm range more than doubles,
0.0350 → 0.0826.

### 9.3 Why the two protocols differ, stated as a confound rather than a mechanism

The obvious reading — "retuning each fold partly compensates for a bad seed, so removing it exposes
the raw estimator variance" — is plausible and this design cannot establish it. A simpler
explanation is available and is at least as likely: **the two protocols pinned configurations of
very different variance**. `scaffold` pinned a heavily regularised forest (depth 8, leaf 5,
`max_features=0.1`); `paper_lopo` pinned an unregularised one (unlimited depth, leaf 1,
`max_features=sqrt`). A regularised forest is less sensitive to its bootstrap draw, so the scaffold
arm would be expected to tighten and the publication arm to loosen **whatever tuning does**.

The protocol asymmetry therefore tracks which configuration happened to be modal, and attributing
it to tuning would be over-reading. This is the reason the comparison is reported as two conditions
rather than a variance decomposition: the pinned configuration is itself selected using the tuned
sweep's results, and the two arms differ in which configurations they fit as well as in whether
they tune.

### 9.4 What does not change: the conclusion

| | retuned | pinned |
| --- | --- | --- |
| clustered 95% intervals excluding zero, of 12 | **0** | **0** |

Every publication-clustered interval still crosses zero, under both conditions, on both protocols.
The paired means move by at most 0.006. The sampling term is essentially untouched, as it must be —
it is a property of which publications exist, not of how a model is configured (`paper_lopo` 0.2091
→ 0.1904; `scaffold` 0.0856 → 0.0854).

One ranking detail worth recording: on `scaffold` the modal order changes from
`rf > xgb > logreg` to `rf > logreg > xgb` when the configuration is pinned. The first place is
unaffected; second and third swap. Since that difference is 0.002–0.010 against a floor of 0.005
and an interval spanning zero, it is another instance of the §7.3 verdict rather than a new finding.

**So: fixing the hyperparameters does not meaningfully reduce ranking reversals, and reduces AUROC
variation only on the protocol that was never the problem.** It is not a remedy for the
`paper_lopo` resolution floor, and the manuscript's conclusions are unchanged by it.
