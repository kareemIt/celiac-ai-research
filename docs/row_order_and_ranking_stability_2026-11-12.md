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
