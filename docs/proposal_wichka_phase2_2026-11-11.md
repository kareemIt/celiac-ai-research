# Phase 2 design — their AdaBoost + MLP against our random forest, under our protocols

**Not yet run.** This is the design to verify before any expensive training starts, per the brief.
Phase 1 (`docs/wichka_reproduction_2026-11-11.md`) is complete and the reproduction holds, which is
the precondition for this being worth doing at all.

## What this does and does not compare

Their pipeline against ours on the same molecules, the same labels and the same folds. Each model
keeps its own featurisation, because the featurisation is part of the method being compared — their
457 RDKit fingerprint bits plus 210 descriptors against our 2048-bit Morgan fingerprints. The claim
at the end can therefore be "their published pipeline does / does not beat ours on our evaluation",
**not** "AdaBoost + MLP is better than a random forest", which would need a shared feature set and
is a different experiment.

## The arms, kept separate on purpose

The brief requires that their original work stay distinguishable from our proposed corrections, so
the label policies are never pooled and never averaged.

| Arm | Molecules | Labels | Splits | Purpose |
|---|---|---|---|---|
| **A — as published** | their 336 | theirs | their stratified 75:25 and repeated 5-fold | done in Phase 1; the baseline both other arms are read against |
| **B — their data, our protocols** | their 336 (327 parents) | **theirs** | scaffold only (see below) | does their number survive a grouped split, with their labels untouched? |
| **C — our data, our protocols** | our 631 | **ours** | scaffold, scaffold_pub, paper_lopo | the comparison the paper needs: their pipeline beside our committed random forest |

Arm B isolates the protocol change. Arm C changes both the data and the labels, so B is what licenses
attributing any drop to the splitting rather than to our stricter labelling.

**Correction, made while implementing this: arm B loses its `scaffold_pub` run too.** That
protocol groups on scaffold *and* publication jointly, so with no publication field it
collapses to a second scaffold split under the publication arm's name. Arm B is scaffold only,
20 folds, each run with contained and global feature selection.

**The publication-held-out arm cannot run on their dataset.** Their PubChem export carries CID,
name, type, value, activity, qualifier and SMILES — no publication or document identifier. So
`paper_lopo` exists in arm C only, and arm B stops at the two scaffold arms. This is a limit of
their data, not a choice, and it must be stated wherever the publication comparison is reported.

## Our random forest needs no retraining

`results/sota_preds.csv` holds per-molecule predictions (`model, split, seed, smiles, y, p`) for
every committed TG2 model on all 51 folds — 20 scaffold, 20 scaffold_pub, 11 paper_lopo. The
comparison reads our random forest's existing predictions and scores them on the same folds, so
only their model is trained. That also removes any chance of our side being refitted differently
from what the paper reports.

## Leakage control, concretely

1. **Deduplicate to parent structures before splitting.** Their 336 rows are deduplicated by
   PubChem CID, not by structure: 17 rows share a fingerprint with another row and 327 distinct
   parents remain after salt stripping. Splitting the 336 directly would put the same molecule in
   train and test. Arm B therefore splits the 327 parents, and the label of a merged parent is the
   maximum of its rows' labels — their own rule, since they take the flagged row.
2. **Their feature selection must move inside the training fold.** Their correlation filter
   (|r| ≥ 0.9) and variance filter (≤ 0.1) are fit on all 336 molecules before their split. That is
   unsupervised, so it is mild, but it is not fold-contained and the brief forbids it here. Arms B
   and C refit both filters on the training fold only, which means the retained bit count varies by
   fold instead of being fixed at 457. **This makes arms B and C "their pipeline, fold-contained"
   rather than their pipeline verbatim, and the difference is itself a result**: arm B run both ways
   bounds how much their global selection was worth.
3. **Scaler inside the fold.** Already true of their own CV; kept.
4. **No molecule in two folds.** Scaffold arms group by Bemis–Murcko scaffold, `scaffold_pub`
   additionally by publication, `paper_lopo` holds out whole publications. Unchanged from our
   committed sweep, so the folds are literally the same index arrays.

## Metrics

Per fold, then aggregated with bootstrap intervals over folds: **AUROC, PR-AUC, balanced accuracy,
sensitivity, specificity, false-positive rate, false-negative rate, and the confusion matrix
(tp/fn/fp/tn)**. All already available from `src/evaluation/metrics.py::classification` and
`per_class`.

Two cautions carried over from Phase 1, both of which change how the numbers must be read:

- **Their published "AUC-ROC" is not an AUROC.** They score with `make_scorer(roc_auc_score)` on
  predicted labels, which makes it the mean of sensitivity and specificity. Arm A reports both
  (`auroc` and `auroc_on_labels`) and arms B and C report the real one. Their published figure may
  never be placed beside ours without that note.
- **Accuracy is the wrong headline on our data.** Their set is 64.3% active; our TG2 classification
  set is not, and the paper's committed results are threshold-free AUROC. Accuracy is reported for
  continuity with their paper and is not the comparison.

## Cost, and why training only their model keeps it affordable

Measured in Phase 1: their model takes ~65 s per fit at n ≈ 270 (327 s for a 5-fold round), and MLP
cost grows roughly linearly in training-set size.

| Arm | Folds | Train size | Estimate |
|---|---|---|---|
| B (their 327, two scaffold arms) | 40 | ~260 | ~45 min |
| B again, with their global feature selection, for the containment bound | 40 | ~260 | ~45 min |
| C (our 631, three arms) | 51 | ~505–570 | ~2 h 30 m |
| **Total** | **131** | | **~4 h CPU** |

No GPU. The estimate is from a measured per-fit time rather than extrapolated from a different
target — the mistake that made the last two estimates wrong — but it assumes linear scaling in `n`,
so treat 4 h as the centre of a 3–6 h range. Checkpointing is per arm, written before any
verification gate runs, which is the lesson from the tier-1 run that lost three hours.

## What we expect, written before running

- **Arm B will fall well below 0.93.** Every model we have tested drops under scaffold-grouped
  evaluation, and §5.1 showed random splits on this data leak. A drop here is not a criticism of
  their model; it is the protocol doing its job.
- **Arm C: we predict their pipeline does not beat our tuned random forest on AUROC**, because nine
  modern entrants did not (§5.10) and their model is a boosted MLP over a smaller fingerprint. We
  record that prediction now. If it wins, that is the interesting outcome and it must not be
  explained away.
- **A null is a real result.** If the two are within each other's intervals on every arm, the
  finding is "their published approach is competitive with ours but its reported 93% is a protocol
  artefact", and that is worth reporting exactly as it comes out.
- **Their model may be better calibrated or more sensitive while scoring no better on AUROC.** The
  per-class metrics are there to catch that, not to be mined for a favourable number.

## Success criteria

It succeeds if every arm produces per-fold metrics on the same folds our committed results use, with
their model's preprocessing fold-contained, and a statement of the form "their pipeline scores X
[interval] against our random forest's Y [interval] on arm Z, on N folds". It fails if arm B cannot
be split without structural duplicates crossing folds, or if their model's fold-contained feature
selection collapses to too few bits to fit — both checkable before the full run, and both reasons to
report the obstacle rather than loosen the protocol.

## Verification checklist, to approve before training

1. Arms kept separate, never pooled — **yes**, three result files, no averaging across label
   policies.
2. Their labels used unmodified in arms A and B — **yes**, from `their_labels()`, tested against
   their published class counts.
3. All preprocessing inside training folds in arms B and C — **yes**, and the departure from their
   published global selection is reported rather than hidden.
4. No molecule or structural duplicate across folds — **yes**, parents deduplicated before
   splitting; this is the one change that alters their dataset, and it is required by the brief.
5. Our random forest not refitted — **yes**, read from `results/sota_preds.csv`.
6. Publication-held-out comparison restricted to arm C — **yes**, with the reason stated.
7. Existing results preserved — **yes**, new scripts and new result files only.
8. Cost acknowledged before starting — **~4 h CPU, range 3–6 h.**
