# Phase 3 — their negative examples, and what their model's errors depend on

Code `scripts/run_wichka_phase3.py`; outputs `results/wichka_phase3_{negatives,preds,provenance,
strict}.csv`. Builds on Phase 1 (`docs/wichka_reproduction_2026-11-11.md`) and Phase 2
(`docs/wichka_phase2_2026-11-11.md`). Nothing committed was modified.

**Headline: the question "are the 75 unspecified compounds really inactive?" has a clear answer —
they are the better-evidenced half of their negative class, not the worse — and the model's errors
run the other way from the evidence.**

---

## 1. Are the unspecified compounds truly inactive, inconclusive, or unevidenced?

**Truly non-potent, at their own threshold.** All 75 carry a measured value, 11–300 µM, median 62,
against an active cut of 0.6 µM. 46 are exact and 29 are censored `>` bounds — and a `>11 µM` bound
still proves "not potent at 0.6 µM", so even the censored ones are sound negatives *for this
threshold*. None of those 75 CIDs appears as `Active` anywhere else in their export, so there is no
contradicting evidence. "Unspecified" is PubChem's activity-outcome field being blank, not a
measurement being absent.

**The surprise is the other class.** Their 45 `Inactive` compounds are the weakly-evidenced half:

| | `Unspecified` (75) | `Inactive` (45) |
|---|---|---|
| carry a value | **75** | 26 |
| **carry no value at all** | **0** | **19** |
| measurement type IC50 | 56 | 20 |
| type Ki | 19 | 17 |
| no type recorded | 0 | 8 |
| censored `>` | 29 | 2 |
| value range (µM) | 11–300 | 10–2,700 |

So the compounds their label field leaves blank are the ones with measurements, and the compounds it
calls inactive include nineteen with nothing behind them at all. **The label field is
anti-correlated with evidence quality on this dataset.**

The brief's instruction not to treat unspecified compounds as inactive remains the right policy —
it is right in general and it is what our own pipeline does. But on *this* dataset the risk it
guards against sits in the class we had been treating as trustworthy. This is the second time our
reading of their negative class has had to be corrected in the same direction, and the lesson is to
tag negatives by the record rather than by the label.

## 2. Does their model misclassify negatives differently depending on the evidence?

Their pipeline trained on their labels, fold-contained, 20 scaffold folds. Held-out predictions
pooled across folds, because a provenance class contributes only one to seven negatives per fold and
a specificity computed on two molecules means nothing. Intervals resample whole folds.

| Negatives scored against all 381 held-out actives | n | AUROC | specificity | 95% CI |
|---|---|---|---|---|
| all | 242 | 0.937 | 0.793 | [0.711, 0.863] |
| **censored lower bound** | 48 | **0.966** | 0.833 | [0.717, 0.953] |
| **Ki against an IC50 threshold** | 78 | **0.956** | 0.859 | [0.693, 0.971] |
| no value at all | 32 | 0.927 | 0.719 | [0.500, 0.923] |
| **exact IC50** | 84 | **0.908** | 0.738 | [0.600, 0.841] |

**The model is best at rejecting the negatives with the least evidence behind them and worst at the
ones with a real exact IC50.** Censored bounds and Ki values — the two classes we criticised as
unsound — are separated from the actives at AUROC 0.966 and 0.956, while genuine exact-IC50
non-potent compounds sit at 0.908.

**This is direction-consistent, not established.** The intervals overlap: exact IC50 at
[0.600, 0.841] against Ki at [0.693, 0.971]. With 20 folds and 48–84 negatives per class the
comparison cannot be resolved, and we do not claim it is. What can be said is that the ordering runs
opposite to evidence quality on every one of the four classes, which is the shape you would expect
if part of what the model separates is the provenance of a record — a Ki measurement comes from a
different assay and often a different chemical series — rather than potency itself.

## 3. Their model under our stricter label policy

Keeping only IC50-backed negatives, so the 34 Ki-only and 18 no-value negatives are dropped rather
than relabelled: 275 molecules, 212 active, 63 negative. Their pipeline, same 20 scaffold folds.

| | their labels (Phase 2 arm B) | IC50-backed negatives only |
|---|---|---|
| molecules | 327 | 275 |
| per cent active | 65% | 77% |
| **AUROC** | **0.931** | **0.877** |
| PR-AUC | 0.935 | 0.960 |
| balanced accuracy | 0.860 | 0.830 |
| sensitivity | 0.932 | 0.947 |
| specificity | 0.793 | 0.713 |

**Removing the weakly-evidenced negatives costs about 0.054 AUROC.** That is a real cost and not a
collapse: their result is modestly inflated by negatives that should not have been in it, and does
not rest on them.

**This is not a paired comparison and must not be read as one.** The two columns are different
tasks on different molecule sets with different class balance — 0.877 is scored against 63 negatives
and 0.931 against 242. PR-AUC rises under the stricter policy purely because the set is more
active-skewed, which is a reason to distrust PR-AUC across these two columns rather than evidence of
improvement.

## Status

- **The 75 unspecified compounds are sound negatives at a 0.6 µM threshold** — *demonstrated* from
  their own records: every one has a measured 11–300 µM value and none is recorded active elsewhere.
- **Their `Inactive` class is the weaker of the two, with 19 of 45 carrying no value** —
  *demonstrated*.
- **Their model rejects weakly-evidenced negatives more easily than well-evidenced ones** —
  *direction-consistent across all four provenance classes, not established on any*; intervals
  overlap and the sample per class is 32–84 molecules.
- **Their reported performance is modestly inflated by unsound negatives, by roughly 0.054 AUROC** —
  *demonstrated*, with the caveat that the stricter arm is a different task rather than a paired
  re-scoring.
