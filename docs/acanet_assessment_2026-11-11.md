# Is ACANet's activity-cliff-aware training a justified next experiment?

Asked 2026-11-11, before any training. Evidence: Cui et al. [42] as read in
`docs/literature_20papers_2026-11-10.md`, our cliff results in `results/cliff_ranking_*`, and the
decomposition in paper §5.21.

**Verdict: not on TG2, and not next. Conditionally justified on CDK2 and MAO-B, but it would
improve the arms we already do well on rather than the arm where we fail.** The cheaper experiment
that §5.21 identified should go first.

## The case for it, which is real

ACA is the best externally supported intervention we have found, and unlike most candidates its
supporting evidence is in our protocol regime rather than on random splits. Two of its supplementary
stress tests are the relevant ones: a Bemis–Murcko scaffold-held-out split improved **all 30**
targets, and a split capping test–train similarity at 0.90 won on **28 of 30**.

It also targets a deficit we have demonstrated rather than assumed. §5.18 found activity cliffs
harder for every model on every target, and §5.21 has just ruled out the alternative explanation
that our failures are memorisation — so an intervention that changes *what* is learned is the right
class of thing, and a capacity or regularisation fix is not.

## The case against it, which is stronger

**1. It would improve the arms that are not broken.** Our own cliff measurements, across three
targets and every model:

| | mean cliff−distant delta | models significant after Holm |
|---|---|---|
| TG2 `scaffold` | −0.185 | 3 of 50 |
| TG2 `scaffold_pub` | −0.191 | 8 of 40 |
| TG2 `paper_lopo` | **−0.063** | **0 of 40** |
| CDK2 `scaffold_pub` | −0.235 | 28 of 30 |
| CDK2 `paper_grouped` | −0.171 | 10 of 30 |
| CDK2 `paper_lopo` | **−0.079** | **0 of 15** |
| MAO-B `scaffold_pub` | −0.181 | 23 of 30 |
| MAO-B `paper_grouped` | −0.137 | 8 of 30 |
| MAO-B `paper_lopo` | **−0.102** | **1 of 5** |

The pattern repeats on all three targets: the cliff penalty is large and significant under scaffold
and grouped-publication evaluation, where our AUROC is already 0.85–0.89, and is small and
essentially never significant under leave-one-publication-out, where our AUROC collapses to about
0.61. **Cliffs are not detectably what is wrong on the arm that is wrong.** An intervention aimed at
them should be expected to move the scores that are already acceptable.

**2. TG2 is below the size where their result was obtained.** Their "all 30 improved" comes from the
high-sample mixed-scaffold group — 48,707 molecules across 30 targets, so roughly 1,600 each. Our
TG2 classification set is 631 molecules. CDK2 (2,646) and MAO-B (5,840) are in range; TG2 is not,
and TG2 is the target the project is about.

**3. Their loss can go inert on data this size, by their own account.** The triplet term only
contributes where triplets are mined, and they report that with none mined the term is inert and
performance drops. TG2 offers 374–630 cliff pairs depending on arm, mined online from batches of
128 — thin enough that the α that works on one fold may do nothing on another, and they state that
α, cl and cu need per-dataset tuning. Tuning three hyperparameters per fold inside grouped folds on
631 molecules is a leakage risk and a cost multiplier at once.

**4. It is a regression loss and our headline task is classification.** ACA is L_MAE plus a triplet
term whose margin is the *label gap*, m = (y_A − y_N) − (y_A − y_P). That needs continuous labels.
Their cliff-classification results are on three MMP **pair** datasets, which is #17's task and not
ours. Porting it to our setting means either moving the comparison to our pIC50 regression task — a
different experiment from the one the paper reports — or inventing a classification variant, which
is our design and not their validated method. Either way the external evidence transfers much more
weakly than the headline suggests.

**5. Their own failure mode is the adaptation we would need.** They report that gating triplets by
fingerprint, scaffold or SMILES threshold discarded useful triplets and did worse than latent-only
mining. Adapting ACA to publication-grouped data would require exactly that sort of structural
gating, and they have already found it to hurt.

## What should go first instead

§5.21 left one measurement that is cheaper, directly answers a question we have raised ourselves,
and needs no new method: a `paper_grouped` arm with training size matched to leave-one-publication-
out, which would separate publication shift from the aggregation effect of §5.14. It is roughly an
hour of CPU against ACA's GPU budget plus per-fold tuning, and its result changes how §5.21 and
§5.14 are both written.

Phase 2 of the Wichka work (`docs/proposal_wichka_phase2_2026-11-11.md`) is also already specified
and costed at about 4 h CPU.

## If ACA is run anyway, the honest terms

- Run it on **CDK2 and MAO-B**, not TG2, because that is where the sample size and the cliff
  deficit both support it.
- Target the **regression** task, where the loss is the one they validated, and say plainly that the
  classification results in the paper are not what this tests.
- Compare against our tuned random forest at the same budget, as §9 already commits us to.
- **Record the prediction first: a gain on `scaffold_pub`, and no detectable gain on `paper_lopo`.**
  If `paper_lopo` does improve, that would be genuinely informative and would contradict our reading
  of the cliff data above.
- A null is the expected outcome on the arm we care about and must be reported as a null.
