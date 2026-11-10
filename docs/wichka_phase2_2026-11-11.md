# Phase 2 — their AdaBoost + MLP under our protocols, beside our random forest

Design: `docs/proposal_wichka_phase2_2026-11-11.md`. Reproduction it rests on:
`docs/wichka_reproduction_2026-11-11.md`. Code `scripts/run_wichka_phase2.py`, outputs
`results/wichka_phase2_{armB,armC,rf,paired}.csv`. No committed result file was modified and our
random forest was not refitted.

**Headline: their pipeline survives a scaffold split on their own data, and loses to our tuned
random forest on ours by about 0.05 AUROC. Under publication-held-out evaluation the two are
indistinguishable, and both fail.** One of my two pre-registered predictions was wrong.

---

## Arm B — their 327 molecules, their labels, scaffold-held-out

20 folds. Each run twice: with their feature selection refit inside the training fold
(`contained`), and with the global selection they published (`global`).

| | AUROC | sd | PR-AUC | boosting rounds fitted | test molecules |
|---|---|---|---|---|---|
| contained | **0.931** | 0.066 | 0.935 | 80 | 31 |
| global | 0.924 | 0.078 | 0.927 | 71 | 31 |

**I predicted this would "fall well below 0.93". It did not.** Their pipeline holds 0.931 AUROC
under a Bemis–Murcko scaffold split on their own molecules. Their reported 93% is therefore not
simply an artefact of their random split, and the §8 criticism has to be narrowed accordingly: what
is not comparable is the *quantity* (a cross-validated accuracy on a 64%-active set against our
threshold-free AUROC), not the robustness of their model to grouped evaluation.

Two things bound how much weight this carries. **The test folds hold about 31 molecules**, so a
single fold's AUROC is coarse and the standard deviation across folds is 0.066. And their 327
molecules are a narrower chemical set than our 631, assembled from one PubChem snapshot.

**Their non-fold-contained feature selection bought nothing.** Refitting the correlation and
variance filters inside each training fold changed AUROC by **+0.008 (sd 0.029)** — if anything
slightly in favour of the contained version. The leakage we had to remove to meet the brief was
immaterial to their result, which is worth saying plainly rather than leaving as an unquantified
objection.

## Arm C — our 631 molecules, our labels, our committed folds

Their pipeline against our random forest on the same test molecules, paired per fold. All 51 folds
had committed random-forest predictions, so nothing was scored on a subset.

| Split | folds | theirs | our RF | Δ AUROC | 95% CI |
|---|---|---|---|---|---|
| `scaffold` | 20 | 0.809 | **0.864** | −0.055 | [−0.091, −0.025] |
| `scaffold_pub` | 20 | 0.804 | **0.854** | −0.050 | [−0.082, −0.020] |
| `paper_lopo` | 10 | 0.611 | 0.612 | −0.001 | [−0.119, +0.120] |

PR-AUC agrees: −0.051 on `scaffold`, −0.037 on `scaffold_pub`, −0.028 on `paper_lopo`.

**The prediction I recorded for arm C was right: their pipeline does not beat our tuned random
forest.** The two scaffold intervals exclude zero; the publication interval is wide and centred on
nothing. This is the tenth and eleventh entrant to lose to the random forest on this task
(§5.10), and the honest reading of the pair of arms is that the difference is not their model
failing but ours being tuned on this data while theirs is used at its published settings.

**Under publication shift the two models are the same number and a different model.** AUROC is
0.611 against 0.612, but the operating points differ substantially:

| `paper_lopo`, summed over 10 folds | theirs | our RF |
|---|---|---|
| true positives | **121** | 73 |
| false negatives | 107 | **155** |
| false positives | 51 | 37 |
| true negatives | 155 | 169 |
| sensitivity | 0.438 | 0.252 |
| specificity | 0.660 | 0.761 |

Their model answers "active" far more often and recovers two thirds more true actives; ours is more
conservative and more specific. **This difference is not established**: the paired sensitivity gap is
+0.186 with a 95% interval of [−0.111, +0.463] over 10 folds, so it is suggestive and no more. It is
also a threshold property rather than a ranking one — identical AUROC means the same information is
present in both scores, and our random forest could be moved to their operating point by lowering
its threshold. It should not be reported as their model being better at finding actives.

## What this says about their 279 estimators

AdaBoost halts once a round reaches zero training error. On arm B it fitted **71–80 of the 279**
estimators on average; on arm C, with 505–570 training molecules and our stricter labels, it ran the
full 279 on every fold. Their headline hyperparameter is therefore inoperative on their own data
and binding only on harder data, which is a reasonable thing to know before anyone tunes it.

## Cost, and a correction to the estimate

The design costed this at about 4 h CPU. The first implementation took **667 s per fold**, which
would have made it roughly 17 h. The cause was not the model: their base estimator is a 50-unit MLP
on ~670 features and a few hundred rows, far too small for threaded BLAS, and two unpinned jobs on
16 cores spawn 32 threads and thrash. Pinning every BLAS library to one thread per process and
running folds side by side instead brought a fold to **7–24 s on arm B and 125–190 s on arm C**, and
the whole job to well under 30 minutes. Measured directly: 20 boosting rounds took 5.4 s pinned and
over 120 s unpinned.

## Status

- **Their pipeline is robust to scaffold-held-out evaluation on their own data** —
  *demonstrated*, 20 folds, with the caveat that the test folds hold ~31 molecules.
- **Their published global feature selection was worth nothing** — *demonstrated*, +0.008 (sd 0.029)
  paired over 20 folds.
- **Our tuned random forest beats their pipeline on our data under both scaffold protocols** —
  *demonstrated*, −0.055 and −0.050 AUROC with intervals excluding zero.
- **Under publication-held-out evaluation the two are indistinguishable and both fail** —
  *demonstrated* for AUROC (0.611 vs 0.612, interval spanning ±0.12), which adds a third
  architecture to the §5.14 finding that this collapse is not model-specific.
- **Their model is more sensitive and less specific under publication shift** — *not established*,
  interval crosses zero, and a threshold property rather than a ranking advantage.

## One correction made while checking these numbers

The sensitivity figures in an earlier draft of this document and of paper §8 read 0.489 against
0.252's counterpart 0.320. Those came from the unpaired per-arm summary, which averages over all 11
`paper_lopo` folds including one whose test fold holds a single class and therefore has no AUROC.
The paired comparison drops that fold from every metric so the columns describe the same folds, and
on that basis the figures are **0.438 against 0.252**. Both documents now use the paired values,
which are also the ones the intervals and the confusion-matrix totals were computed on.
