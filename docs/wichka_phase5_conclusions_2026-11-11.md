# Phase 5 — conclusions on the Wichka & Lai model

Answers to the seven questions, each with the evidence behind it and the status it earns. Phases 1–4
are in `docs/wichka_reproduction_2026-11-11.md`, `docs/wichka_phase2_2026-11-11.md`,
`docs/wichka_phase3_2026-11-11.md` and `docs/wichka_phase4_2026-11-11.md`.

**We have not discovered a celiac disease treatment and make no such claim.** Everything here is
about how a published model behaves under evaluation.

---

## 1. Can we reproduce the published model's reported performance?

**Yes.** Their reported 0.93 ± 0.02 accuracy reproduces at **0.9280 (sd 0.0051 over 5 repeats)** of
their stratified 5-fold protocol on their committed feature matrix. Their dataset reproduces exactly
(336 molecules, 216/45/75); their feature matrix reproduces with every fingerprint cell and every
label identical and 207 of 210 descriptors exact, the three misses being RDKit definition changes
since 2024. *Demonstrated.*

Three qualifications that a bare "yes" would hide. It reproduces **under SAMME rather than the
SAMME.R they ran**, because SAMME.R was removed from scikit-learn — so the one divergence we could
not correct did not matter for their headline number. **Their quoted spread does not reproduce**:
0.0051 over 5 repeats against their 0.02 over 50, a gap too large for more repeats to close, so
their ± 0.02 may describe something other than variation across repeats. And reproducing it required
three corrections to their published code, one of which — the undefined `MLP_Base_For_AdaBoost` — is
settled by their own notebook and by the class name stored in their shipped model file.

## 2. Does AdaBoost + MLP outperform our random forest on the same evaluation data?

**No.** On our 631 molecules, our labels, our committed folds, paired per fold:

| Split | theirs | our RF | Δ AUROC [95% CI] |
|---|---|---|---|
| `scaffold` | 0.809 | **0.864** | −0.055 [−0.091, −0.025] |
| `scaffold_pub` | 0.804 | **0.854** | −0.050 [−0.082, −0.020] |
| `paper_lopo` | 0.611 | 0.612 | −0.001 [−0.119, +0.120] |

*Demonstrated* on both scaffold arms, intervals excluding zero; *indistinguishable* under
publication held-out. This makes their pipeline the tenth and eleventh entrant to lose to the tuned
random forest on this task (§5.10).

**The fair reading is not that their model is bad.** Ours is tuned on this data and theirs is used
at its published settings. A like-for-like claim about architectures would need both tuned at the
same budget on the same features, which this does not do and did not set out to do.

## 3. Does the published model generalise to unfamiliar molecular structures?

**Partly, and better than we predicted.** On their own 327 molecules under a Bemis–Murcko
scaffold-held-out split it holds **AUROC 0.931 over 20 folds** — we had pre-registered that it would
"fall well below 0.93" and it did not. Their reported performance is therefore not an artefact of
their random split. *Demonstrated*, with the caveat that their test folds hold about 31 molecules
and the fold-to-fold standard deviation is 0.066.

On our larger and more diverse set it drops to **0.809** under the same kind of split. So it
generalises to held-out scaffolds within its own chemical neighbourhood, and less well to a broader
one.

A related negative finding bounds how much any of this tests novelty: of the 299 molecules of ours
that are genuinely outside their training set, **174 still share a Murcko scaffold with it**, and
half of the 233 we first nominated as held-out turned out to be stereochemical or protonation
variants of training molecules — identical inputs to a stereo-blind fingerprint.

## 4. How does it perform on experimentally confirmed inactive molecules?

**Worse than on the unconfirmed ones**, which is the opposite of the reassuring answer.

Their negative class splits by the evidence actually behind each molecule, and their model separates
the weakly-evidenced negatives from actives more easily than the well-evidenced ones:

| Negatives | n | AUROC | specificity [95% CI] |
|---|---|---|---|
| censored `>` bounds | 48 | 0.966 | 0.833 [0.717, 0.953] |
| Ki against an IC50 threshold | 78 | 0.956 | 0.859 [0.693, 0.971] |
| no value at all | 32 | 0.927 | 0.719 [0.500, 0.923] |
| **genuine exact IC50** | 84 | **0.908** | 0.738 [0.600, 0.841] |

*Direction-consistent across all four classes, not established on any* — the intervals overlap and
each class holds 32–84 molecules. The ordering is what you would expect if part of what the model
separates is the provenance of a record, since a Ki measurement comes from a different assay and
often a different series, rather than potency itself.

Retraining with only IC50-backed negatives takes it from **0.931 to 0.877**, so roughly 0.054 of
their reported performance rests on negatives that should not have been in the set. *Demonstrated*,
though the two figures are different tasks rather than a paired re-scoring.

And a correction we owed: their 75 "unspecified" compounds are the **better**-evidenced half of their
negative class — every one carries a measured 11–300 µM value — while 19 of their 45 *documented*
inactives carry no value at all. On this dataset the label field is anti-correlated with evidence
quality.

## 5. Does its performance deteriorate under publication-based evaluation?

**Yes, severely, and by the same amount ours does.** From 0.804 on `scaffold_pub` to **0.611** on
leave-one-publication-out — and our random forest goes to 0.612 on the same folds. *Demonstrated.*

This is the most useful single result of the exercise. It adds a third architecture, built
independently by another group with different features, to §5.14's finding that the
publication-held-out collapse is **not model-specific**. Two architectures agreeing could be
coincidence; a boosted MLP on 457 RDKit bits and 210 descriptors landing within 0.001 of a tuned
random forest on 2048 Morgan bits is a property of the evaluation, not of either model.

## 6. Is there evidence of overfitting, and how much is attributable to distribution shift?

**For our models, answered: no evidence of overfitting, and the shift term does not resolve on TG2.**
§5.21's decomposition over 498 folds found the in-sample-minus-out-of-fold gap large everywhere
(0.085–0.332) but uninformative, because median in-sample AUROC is 0.975–0.997 for all three
families — that gap measures the train-fit ceiling of 2048 fingerprint bits against a few hundred
molecules, not inflation of any reported score.

**For their model, now answered: no evidence of overfitting either, and no distribution-shift term
distinguishable from zero on any arm.** Their pipeline was put through the same decomposition, with
the grouping and inner-fold logic imported from `run_overfitting.py` rather than reimplemented, and
with their correlation filter, variance filter and scaler refit on each training set so the inner
folds stay contained. 50 scored folds, 6 fits each.

| Arm | folds | overfit_gap | shift_gap | size_effect |
|---|---|---|---|---|
| `scaffold` | 20 | +0.163 [+0.155, +0.171] | +0.031 [−0.007, +0.068] | +0.002 [−0.008, +0.012] |
| `scaffold_pub` | 20 | +0.181 [+0.173, +0.189] | +0.019 [−0.018, +0.057] | +0.005 [−0.007, +0.016] |
| `paper_lopo` | 10 | +0.394 [+0.342, +0.452] | −0.002 [−0.121, +0.116] | +0.003 [−0.028, +0.034] |

**Their in-sample AUROC is 0.9999–1.0000, exactly 1 on 8 of the 50 folds.** Our three families ran
0.975–0.997; theirs is saturated. So `overfit_gap` is larger for their model than for any of ours —
0.394 under publication held-out — and it is *more* uninformative, not less: a column pinned at the
ceiling cannot distinguish a model that generalises from one that does not. §5.21's argument arrives
here on a fourth architecture, built by another group on different features, in its most extreme
form.

**The shift term crosses zero on all three arms**, with the learning-curve control an order of
magnitude smaller than the interval width. We do not claim a demonstrated null: with 10 folds the
publication arm's interval is ±0.12, wide enough to hide a real effect. What is demonstrated is
narrower and more useful.

**Under leave-one-publication-out their model scores 0.606 out-of-fold inside the training data and
0.611 on the held-out publication** — a paired difference of −0.005. The collapse is not something
that happens when the model meets an unseen publication. It is already fully present inside the
training fold, measurable without touching the test set. That is the same conclusion §5.21 reached
for our models on TG2, where the shift term also failed to separate from zero, and it is now
supported by an independently built pipeline.

This bears directly on what the publication protocol measures. A decline that appears only on the
test set invites a distribution-shift story. A decline already visible out-of-fold within the
training data does not: it says that predicting across publication boundaries is simply a harder
task, on this target, for every architecture tried.

## 7. Is the architecture worth incorporating into our final research system?

**No**, on four grounds, and the recommendation is to cite it rather than adopt it.

1. **It loses on our data** under both protocols where anything is resolvable (−0.055, −0.050), and
   ties where nothing is (−0.001).
2. **It has no advantage where we actually fail.** Under publication shift it lands on our number.
   An architecture worth adopting would have to move that, and this one does not.
3. **Its one qualitative difference is a threshold choice, not a capability.** Under publication
   shift it recovers 121 true positives against our 73, at 51 false positives against 37 —
   sensitivity 0.438 against 0.252. But AUROC is identical, so the same ranking information is in
   both scores and our forest reaches that operating point by lowering a threshold. The paired
   interval on that gap crosses zero anyway. *Not established.*
4. **It costs more to run than it returns.** 279 MLP fits per model against one random forest.

**What is worth taking from it**: nothing architectural, and two things methodological. Their
Ki-and-censored negative pooling is a concrete example of how a negative class inflates a reported
score, now quantified at 0.054 AUROC, and we should check our own label policy against the same
standard — Phase 2's label comparison already found our rule discarding 234 valued IC50 rows for a
blank qualifier, and mislabelling 6 molecules as inactive from a censored bound in the same record.

**The honest overall verdict.** The reproduction vindicated their model more than our literature
review had predicted: it reproduces, it survives a scaffold split on its own data, and its feature
selection leakage was worth nothing. What does not survive is the *comparison* their 93% invites —
that figure is a cross-validated accuracy on a 64%-active set with a negative class that inflates it
by about 0.054, and it cannot be read as evidence that their model beats ours. On our data it does
not.

---

## Two bugs in their published code, for the record

Both found by reproducing rather than reading, and both reported here because they affect anyone
using their work:

1. **Their deployed featuriser disagrees with their trained model.** `utils/features.py` hard-codes
   55 fingerprint bits to drop, built by concatenating column *labels* from their correlation filter
   with column *positions* from their variance filter. **21 of the 55 are the wrong bits.** The
   committed training matrix is correct, so the model was trained properly — but `features.py` is
   what `utils/prediction.py` feeds to the shipped model for every new molecule on their web server.
2. **Their reported "AUC-ROC" is not an AUROC.** They score with `make_scorer(roc_auc_score)`, which
   receives predicted labels rather than probabilities, making the quantity the mean of sensitivity
   and specificity. It is also why their dummy baseline reads 0.50 by construction.

## What remains open

- ~~Phase 4's container run~~ — **done.** Their `celiac_clf.joblib` was scored in a sandbox with no
  network and no view of the project, under their pinned python 3.9.13 / numpy 1.25.0 /
  scikit-learn 1.2.2 / rdkit 2023.09.6. It is a **34-estimator** SAMME.R ensemble, not the 279 its
  hyperparameter advertises. On 299 unseen molecules it reaches AUROC 0.714 and PR-AUC 0.443
  against a 0.201 prevalence baseline, but at its own 0.5 threshold it returns 167 false positives
  against 53 true positives — a ranker, not a filter, on data of this prevalence. The
  `features.py` bug costs **0.010 AUROC and flips 8 labels in 299**: real, and smaller than the
  finding sounded. See `docs/wichka_phase4_2026-11-11.md`.
- **Our own label policy**, which Phase 2 showed is wrong on 9 molecules in the opposite direction
  from theirs.
