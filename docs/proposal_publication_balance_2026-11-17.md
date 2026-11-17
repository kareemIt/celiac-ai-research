# Proposal: can Qwen be made less dependent on publication class priors? (2026-11-17)

> **Superseded in part, same day.** The §5 CPU pre-test was run:
> [`weighted_baselines_2026-11-17.md`](weighted_baselines_2026-11-17.md). On random forest and
> XGBoost the identical intervention **does not reduce the publication class-prior dependence at
> all** (ρ −0.916 → −0.906 and −0.959 → −0.963) and credibly harms XGBoost's within-publication
> AUROC. **I no longer recommend running §§3–7 as designed.** Read §7 of that document before acting
> on anything below; the design, the frozen rule, the audit and the endpoint validation all stand,
> but the hypothesis they were built to test now has evidence against it.
>
> **Withdrawn, same day.** The one remaining argument — that Qwen might depend on the *source
> publication* rather than on the chemotype a fingerprint model can see — was then tested on the
> existing predictions: [`scaffold_conditioning_2026-11-17.md`](scaffold_conditioning_2026-11-17.md).
> No evidence of it, and the similarity stratum that would decide the question holds one publication.
> **§§3–7 should not be run.** The GPU cost table in §7 is retained as a record only.

**Status: designed and costed. Nothing has been trained. No GPU time has been used or requested
beyond what is written here, and none will be without approval.** Everything in §§1–4 is measured;
§§5–10 are the design.

The scientific question, in the form that matters: *can we make Qwen less dependent on
publication-specific label distributions while maintaining or improving its ability to identify TG2
inhibitors from unfamiliar molecules?*

## 0. Why this and not something else

Phase 1 ran eleven diagnostics on the corrected 720-molecule set
([`qwen_diagnostic_2026-11-16.md`](qwen_diagnostic_2026-11-16.md)). Exactly one finding survived
Holm adjustment, and it survived for every model tested, cheap baselines included: **a
publication's own class balance predicts which error the model makes on its molecules.** For Qwen,
Spearman ρ = **−0.876** between a paper's active fraction and Qwen's false-negative rate on that
paper (p = 0.0004), and **+0.781** for the false-positive rate (p = 0.0046). XGBoost is worse
(−0.959, p = 3.3e-6).

Phase 3 then tested the objective — ordinal potency levels instead of the binary label — and that
was a clean null over ten matched seeds, localised by a coarse control
([`qwen_pilot_2026-11-16.md`](qwen_pilot_2026-11-16.md) §11). The one place arm B hinted at movement
was publication-level error concentration. So the objective is not the lever; the sampling may be.

## 1. Audit: is the structure the intervention manipulates actually there?

`scripts/audit_publication_structure.py` → `results/publication_structure.csv`,
`publication_folds.csv`, `publication_structure_summary.csv`. CPU, nothing fitted.

### 1.1 Class balance and size

460 of 720 molecules carry a ChEMBL publication; 17 publications, 12 of them with ≥5 molecules,
holding 452 of the 460.

| publication | molecules | actives | active fraction | 95% Wilson | scaffolds | largest series | shares scaffolds | assays |
|---|---|---|---|---|---|---|---|---|
| CHEMBL2086255 | 106 | 60 | 0.566 | 0.471–0.656 | 48 | 24% | 13% | 1 |
| CHEMBL5729393 | 66 | 57 | **0.864** | 0.761–0.927 | 43 | 12% | 0% | 2 |
| CHEMBL1141917 | 52 | 21 | 0.404 | 0.282–0.539 | 13 | **67%** | 0% | 2 |
| CHEMBL1770135 | 52 | 8 | **0.154** | 0.080–0.275 | 18 | 35% | 0% | 1 |
| CHEMBL2203174 | 44 | 19 | 0.432 | 0.297–0.578 | 21 | 36% | **43%** | 1 |
| CHEMBL2150866 | 38 | 26 | 0.684 | 0.525–0.809 | 24 | 26% | 3% | 1 |
| CHEMBL3886499 | 36 | 23 | 0.639 | 0.476–0.775 | 21 | 33% | 0% | 1 |
| CHEMBL6078638 | 19 | 2 | **0.105** | 0.029–0.314 | 9 | 37% | 0% | 1 |
| CHEMBL3421597 | 11 | 10 | 0.909 | 0.623–0.984 | 5 | 55% | 0% | 1 |
| CHEMBL4138060 | 10 | 2 | 0.200 | 0.057–0.510 | 4 | 60% | 10% | 2 |
| CHEMBL4219231 | 10 | 10 | **1.000** | 0.722–1.000 | 3 | **80%** | **80%** | 1 |
| CHEMBL2413014 | 8 | 1 | 0.125 | 0.022–0.471 | 4 | 25% | 25% | 1 |

The spread is real and large: **0.105 to 1.000**, against a widest Wilson interval of 0.453 (and
that is the 10-molecule paper). No single publication dominates — the largest holds 23% of the
attributable molecules — but the **Kish effective number of publications is 7.73 of 12**.

### 1.2 Scaffold composition — the first real confounder

Publications are *not* single analog series: the largest holds 48 Murcko scaffolds across 106
molecules. But they are largely **disjoint** series. Seven of the twelve share no scaffold at all
with any other publication, and the mean nearest-neighbour Tanimoto from a paper's molecules to
every other paper's ranges 0.21–0.79. So publication membership is close to chemotype membership,
and balancing one partly balances the other. §10 says what follows from that.

### 1.3 Assay source — the second, and it is total

**Assays are perfectly nested inside publications: 0 of 21 assays are used by more than one
publication.** Four publications run more than one assay, so there is within-publication assay
contrast, but no within-assay publication contrast at all. "Publication" and "protocol" are the same
variable in this dataset and no analysis of this data can separate them. That is a limit to state in
the write-up, not a defect to fix.

One publication carries almost all of the known Factor XIII-A assay-description defect
([`fxiiia_annotation_2026-11-12.md`](fxiiia_annotation_2026-11-12.md)): CHEMBL5729393 is **98.5%**
FXIIIa-described rows, and it is also the most active paper (0.864). It is metadata, not
wrong-protein data, but it means the intervention's heaviest up-weighting lands on that paper's nine
inactives. §9 prespecifies a sensitivity analysis.

### 1.4 Reach and per-fold resolution

**260 of 720 molecules (36.1%) carry no publication at all.** The PubChem export records no
provenance, so these cannot be balanced and are not one publication.

| fold | molecules | attributable | publications | effective (Kish) | largest share |
|---|---|---|---|---|---|
| train | 582.1 | 64.0% | 11.9 | 7.38 | 24.2% |
| valid | 74.1 | 64.5% | 7.9 | 4.43 | 39.0% |
| test | 63.8 | 61.6% | 8.4 | 4.85 | 36.3% |

A test fold holds ~64 molecules spread over ~8 publications. That, not the number of seeds, is what
limits the endpoint — see §4.

## 2. The frozen epoch-selection rule (prerequisite, done)

`src/evaluation/epoch_rule.py`, `scripts/freeze_epoch_rule.py`, `tests/test_epoch_rule.py`.

**The rule is: the epoch with the highest validation AUROC, ties to the earliest.** Frozen
2026-11-17, before the arms it will select for exist. It replaces the valid-Brier rule used by arm A
and by the ordinal arms.

It was *not* chosen on test performance. Two grounds:

1. **A priori.** The primary endpoints here are ranking endpoints, so the selection metric should be
   a ranking metric. Binary Brier is a proper score for the *probability*; on a 59–97 molecule
   validation fold its calibration component is dominated by how closely that fold's class prior
   matches the training fold's — which is exactly the nuisance this experiment manipulates.
   Selecting on Brier would interact with the intervention.
2. **A validation-only holdout check.** Each seed's validation fold split in half by a hash of the
   SMILES, epoch selected on one half, scored on the other, both directions. No test fold read:

   | rule | held-out AUROC | sd | held-out Brier | mean epoch |
   |---|---|---|---|---|
   | valid_brier | 0.804 | 0.115 | **0.202** | 2.0 |
   | **valid_auroc** | **0.816** | **0.073** | 0.206 | 2.2 |
   | last_epoch | 0.802 | 0.090 | 0.214 | 3.0 |

   valid_auroc wins on the held-out ranking metric and has the lowest spread. It is marginally
   *worse* on held-out Brier, which is the expected consequence of selecting on a ranking metric and
   is reported rather than hidden. 20 half-folds of 30–48 molecules: weak evidence, consistent with
   ground 1, and it could not have overturned it alone.

**Disclosure.** Phase 1 had already ranked these rules on *test* AUROC (§8b; valid_auroc +0.014 over
valid_brier). I had seen that before freezing. It is excluded from the justification and recorded
here so the freeze is called what it is: **prespecified, not blind.**

Re-deriving arm A under the frozen rule from its own saved per-epoch predictions — **no GPU** —
gives mean test AUROC **0.857** against 0.844, with the selected epoch differing on 4 of 10 seeds
(`results/frozen_epoch_rule.csv`). **0.857 is the baseline the next experiment is measured against.**

## 3. The intervention and its controls

`src/training/pub_weights.py`, audited by `scripts/audit_pub_weights.py`, pinned by
`tests/test_pub_weights.py`. **Sampling and weighting only.** Molecules, labels, splits, prompt,
readout, binary objective, architecture, LoRA rank/α/dropout, learning rate, accumulation, epoch
budget and (now-frozen) epoch rule are all unchanged. The single change is a per-example multiplier
on the existing loss.

| arm | what it is | GPU |
|---|---|---|
| **A** baseline | unweighted, the committed run, re-derived under the frozen rule | **0** (done) |
| **E** balanced | within each publication, the two classes get equal total weight | 10 seeds |
| **F** permuted | **negative control**: arm E's exact weight multiset, reassigned at random | 10 seeds |
| **G** shuffled-pub | **specificity check**: publication membership permuted, then rebalanced | conditional |

### 3.1 Arm E, and why each choice could have gone the other way

Weight `w_i = (n_s / 2) / n_{s,y_i}`, capped at 10 before a mean-1 normalisation, over strata `s`:

- **Publication mass is preserved, not equalised.** A stratum keeps total weight proportional to its
  size. Equalising publications instead would give a 10-molecule paper the same gradient mass as a
  106-molecule one, cost far more effective sample size, and conflate "balance the prior" with
  "balance the volume" — only the first is the hypothesis.
- **Single-class publications stay at weight 1.** Two of twelve have no molecules of one class;
  their within-publication contrast does not exist and inventing one would be fabrication.
- **Unattributable molecules stay at weight 1.** They are not a publication. Treating them as one
  would impose a 0.5 prior on a third of the training data for no mechanistic reason.
- **Publications under 5 molecules are pooled** and left uniform; five of them hold 8 molecules
  between them and their class proportions are noise.
- **Weights capped at 10×** before normalisation, so a stratum holding one molecule of a class
  cannot take tens of times the gradient of everything else.

### 3.2 What the audit shows, before any GPU time

`results/pub_weights_audit.csv`, over the ten committed scaffold train folds:

| arm | reach | weight range | sd | Kish | Kish share | weighted active fraction |
|---|---|---|---|---|---|---|
| E balanced | 62.5% | 0.55–5.44 | 0.550 | 447 / 582 | **76.7%** | 0.499 |
| F permuted | 62.5% | 0.55–5.44 | 0.550 | 447 / 582 | 76.7% | 0.510 |
| G shuffled-pub | 62.5% | 0.70–1.87 | 0.131 | 572 / 582 | 98.3% | 0.499 |

- **It does what it claims.** Every publication holding both classes reaches a weighted active
  fraction of 0.500 to **3.3e-16** over 100 (seed, publication) cells. Ten cells are single-class and
  left at weight 1 by design.
- **The global prior is untouched**, 0.508 → 0.499, so arm E is not confounded with a change in the
  overall class balance.
- **It costs 23% of the effective sample size** (Kish 447 of 582). Heaviest single weight 8.0×.
- **It reaches 62.5% of each train fold.** This is the intervention's main limitation and it is
  structural, not fixable by design.

### 3.3 What each control tests, and what it cannot establish

**Matched compute is by construction, not by control arm.** Weighting changes no forward or backward
pass: every arm does one forward and one backward per training molecule per epoch, over the same
molecules, for the same epochs, with the same LoRA configuration. Arm A *is* the matched-compute
comparison. Wall-clock per arm will be recorded so parity is evidenced rather than asserted, as it
was for the ordinal arms.

**Arm F is the negative control that matters.** Identical weight multiset, identical Kish, identical
gradient-noise scale — and no relationship between a molecule's weight and its publication or its
class. *What it tests:* whether a gain comes from publication balance or merely from training with
dispersed weights (which changes the effective learning rate per example, the implicit curriculum,
and the variance of the accumulated gradient). *What it cannot establish:* it says nothing about
whether the mechanism is publication, protocol, or chemotype, because it does not vary those
separately — it destroys all three at once.

**Arm G is a specificity check, and a weak one.** Publication membership permuted with stratum sizes
preserved, then the same formula applied. *What it tests:* whether the weights must track real
publication membership, holding the whole weighting pipeline fixed. *What it cannot establish:* the
audit above shows G comes out near-uniform (sd 0.131 against E's 0.550, Kish 98.3%), because a random
stratum inherits the fold's own class balance. **G is therefore close to arm A, and a null E-vs-G is
almost entirely a restatement of E-vs-A.** That prediction was made on CPU before the run, which is
why G is conditional rather than funded: it is worth 2.8 GPU-hours only if E beats A, as a second
look at the grouping.

**What no control here can establish.** Publication, assay protocol and chemotype are not separable
in this dataset (§1.2, §1.3). If arm E works, the honest claim is "balancing the class prior of the
source-publication groups helps", not "the model stopped using publication identity".

## 4. The primary endpoint, and why it cannot be gamed

`scripts/power_publication_endpoint.py` → `results/pub_endpoint_*.csv`.

**Primary endpoint: within-publication AUROC.** Molecules are ranked only against other molecules
from the same publication, and the per-publication AUROCs are pooled weighted by comparable pairs.
Between-publication prior cannot contribute, because every comparison holds the publication fixed.

The requirement was an endpoint that does not reward a model which simply loses predictive ability.
This one is checked against two reference predictors rather than argued for:

| predictor | global AUROC | within-publication AUROC |
|---|---|---|
| constant 0.5 (no skill, no prior use) | 0.500 | **0.500** |
| **prior oracle** (predicts each molecule's own paper's active fraction) | **0.801** | **0.500** |
| Qwen QLoRA | 0.845 | 0.746 |
| random forest | 0.880 | 0.756 |
| XGBoost | 0.898 | **0.837** |

The prior oracle has **zero** molecule-level information and scores 0.801 globally — that is the
mechanism, quantified. On the primary endpoint it scores exactly 0.500. A model that degrades to
chance also scores 0.500. The endpoint moves up only with real within-publication discrimination,
which is precisely "identifying inhibitors from unfamiliar molecules" measured with the paper's
label distribution held fixed. Qwen sits at 0.746 with **0.091 of headroom** to XGBoost.

### 4.1 Measurability — the binding constraint

A publication must contribute at least one active and one inactive to the test fold. At a minimum of
3 of each, the endpoint is unmeasurable on **8 of 10 seeds**; at 2, on 6 of 10. **At 1 of each it is
measurable on all 10** (1–6 qualifying publications per seed, mean 3.9, 1–351 comparable pairs).
**Minimum 1 is prespecified** — not because it is comfortable, but because it is the only workable
value given ~64 test molecules over ~8 publications, and the pairs-weighting handles the resulting
imbalance.

### 4.2 Expected statistical resolution

Two analyses, both prespecified, reported together always.

**Primary analysis — paired by publication, uncertainty clustered on publications.** Within-publication
AUROC per (seed, publication) for both arms, averaged over seeds within each publication, then the
paired difference per publication and a bootstrap over publications. Both arms score identical
molecules in identical folds, so fold-composition variance — which dominates the per-seed analysis —
cancels. Rehearsed on existing model pairs:

| pair | Δ within-publication AUROC | publication-clustered 95% CI | width |
|---|---|---|---|
| Qwen − RF | −0.109 | [−0.196, −0.066] | 0.130 |
| Qwen − XGBoost | −0.120 | [−0.192, −0.071] | 0.122 |

So the expected resolution is a **half-width of about ±0.063**, against 0.091 of headroom. The
plausible effect is resolvable at 10 seeds. Caveat: this rehearsal pairs *different models*; two arms
of one model will have more correlated per-publication errors, which usually tightens the interval
but is not guaranteed to.

**Confirmatory analysis — paired per seed.** Wilcoxon on the ten per-seed differences, plus the count
of seeds favouring E. Estimated from existing pairs, the paired sd of within-publication AUROC is
0.122–0.123 against XGBoost and logreg (0.375 against RF, whose own sd is an outlier), giving a
**per-seed MDE of 0.12 at n = 10 and 0.08 at n = 20** at 80% power. The per-seed test alone is
therefore underpowered for a 0.09 effect, which is exactly why it is confirmatory and not primary.

**Twelve clusters is a small number.** A percentile bootstrap over twelve publications is optimistic
about its own coverage. That is why the decision rule in §6 requires directional agreement across
seeds as well as an interval excluding zero.

### 4.3 Secondary endpoint, and why it is only secondary

The Phase 1 statistic itself: Spearman ρ between a publication's active fraction and the model's
false-negative rate on it. **It cannot be made per-seed on these folds** — measurable on only 3 of 10
seeds, sd 0.621, per-seed MDE 0.617. It will therefore be computed pooled across seeds per
publication with a publication-cluster bootstrap on the paired difference, which is the uncertainty
estimate the Phase 1 version lacked.

It stays secondary for a reason that matters: **a model predicting 0.5 everywhere has a
false-negative rate of 1.0 in every publication, hence ρ = 0 and a perfect score with no skill at
all.** It is read beside the primary, never instead of it, and never alone.

### 4.4 Also reported, not primary

Global AUROC and AUPRC (the non-inferiority gate, §6); Brier and ECE; MCC; per-seed wall-clock and
peak VRAM; the selected epoch under the frozen rule; within-*scaffold* AUROC as an exploratory
discriminator against the chemotype confounder (§10, free, no extra GPU).

## 5. Reference baselines

Random forest and XGBoost stay as reference baselines on every table, as they are throughout the
project. Qwen is the research focus; the baselines are the bar, not the subject.

One cheap addition, **CPU only, ~5 minutes, no GPU and no approval needed to be useful**: apply the
identical `pub_weights.weights` vector as `sample_weight` to the RF and XGBoost fits on the same ten
folds. If publication balancing does not move the within-publication AUROC of a model whose prior
dependence is *stronger* than Qwen's (ρ = −0.959 for XGBoost against Qwen's −0.876), that is
evidence about the intervention obtained for no GPU time at all, and it should be run before the GPU
arms. **I have not run it** — it is an experiment rather than an audit, and it is not among the eight
items approved. It is the first thing I would run on a go-ahead.

## 6. Decision rules and stopping criteria, fixed in advance

**Stage 1: arms E and F, seeds 0–9.** 20 runs. Then:

1. **Harm.** If arm E's global AUROC falls more than **0.05** below arm A's (mean over the ten paired
   seeds), stop. Report that publication balancing trades accuracy for prior-independence. That is a
   result, and the margin is prespecified at roughly the n=10 resolution for global AUROC
   (0.046–0.081 depending on the comparator).
2. **Null.** If the primary's publication-clustered CI includes 0 **and** E beats A on fewer than 7
   of 10 seeds, stop and document the negative result. Do not extend to more seeds.
3. **Confound.** If E − A and E − F are indistinguishable — i.e. the effect does not depend on the
   weights tracking publication and class — stop and report that the gain is from weight dispersion,
   not publication balance. This is the outcome the coarse control caught in Phase 3, and the one
   most likely to be mistaken for success.
4. **Positive.** If the primary's CI excludes 0 in E's favour, E beats A on ≥7 of 10 seeds, E − F is
   clearly smaller than E − A, and the harm gate is not tripped: run **arm G, seeds 0–9** (+2.8 h) as
   the grouping check, and the §9 sensitivity analyses. Only then consider seeds 10–19.
5. **Extension.** Extend E and F to seeds 10–19 **only** when the stage-1 point estimate is positive
   and its CI lower bound lies in [−0.02, 0] — the one case where more seeds could plausibly resolve
   it. Never extend on a negative point estimate. The twenty-seed sweep is not pre-approved and is
   not in the budget below.

No arm, seed or endpoint may be added after seeing results except as rules 4 and 5 allow.

## 7. GPU cost

Measured, not estimated: 3-epoch QLoRA on the corrected 720-molecule set runs **857–1088 s/seed** in
steady state (`results/jev_ordinal_{C,D}.csv`; arm B's mean of 1240 s is inflated by two cold-start
runs). Take **1000 s/seed**. Peak VRAM 7.98 GiB, unchanged — weighting allocates nothing.

| stage | runs | GPU |
|---|---|---|
| 0 CPU audits, endpoint validation, frozen rule | — | **0 (done)** |
| 0b weighted RF / XGBoost reference | — | **0** (~5 min CPU) |
| 1 arms E and F, seeds 0–9 | 20 | **5.6 h** |
| 2 arm G, seeds 0–9 (conditional, rule 4) | 10 | 2.8 h |
| 3 arms E and F, seeds 10–19 (conditional, rule 5) | 20 | 5.6 h |
| | | **5.6 h committed, 14.0 h worst case** |

Arm A costs nothing: it is the committed run re-derived under the frozen rule from saved per-epoch
predictions. Each new run writes every epoch's predictions, so a future rule change is also free.

## 8. Everything that must exist before the first GPU second

Done, this document's §§1–4: the structure audit, the frozen rule and its test, the weighting module
and its eleven tests, the weight audit on the real folds, and the endpoint's validation against the
prior oracle. Still to write, after approval and before launching:

- the weighting hook in the runner (one multiplier on the per-example loss in
  `run_jev_qlora.train_epoch`) and a test that an all-ones weight vector reproduces arm A's loss
  exactly, so arm A is a special case of the new code path rather than a different code path;
- the arm runner, with the merge-on-`(arm, seed)` output semantics the ordinal runner needed after a
  near-miss that would have deleted seeds 0–3;
- the analysis script implementing §4's two prespecified analyses and §6's gates, written and tested
  against arm A alone before arm E exists.

## 9. Prespecified sensitivity analyses

Run only if stage 1 is positive, and reported whatever they show:

1. **Exclude CHEMBL5729393**, which carries 98.5% of the FXIIIa-described rows and takes the heaviest
   up-weighting. If the effect depends on it, say so.
2. **Leave-one-publication-out jackknife** of the primary, over all 12. A few molecules carry up to
   8× gradient; a result driven by one publication is a hypothesis, not a finding.
3. **Weight cap at 5 and at ∞**, re-derived if and only if the cap turns out to bind on more than a
   handful of molecules.
4. **Within-scaffold AUROC** beside within-publication AUROC, as §10 explains.

## 10. Confounders, in descending order of how much they threaten the conclusion

1. **Publication ≡ assay protocol. Unfixable here.** 0 of 21 assays span more than one publication.
   Nothing in this dataset can attribute an effect to the laboratory rather than its protocol. The
   write-up must say "source group", not "publication", wherever the mechanism is claimed.
2. **Publication ≈ chemotype.** Seven of twelve publications share no Murcko scaffold with any other.
   Balancing publications therefore partly balances chemotypes, and a gain may be chemotype balance.
   *Partial discriminator, free:* report within-*scaffold* AUROC too. If the gain appears
   within-publication but not within-scaffold, chemotype balance is the better explanation.
3. **The intervention reaches 62.5% of the training fold.** A null may mean "balancing does not work"
   or "balancing two-thirds is not enough", and those cannot be told apart with this data.
4. **23% of the effective sample size is spent.** On 582 training molecules that is not free. A null
   could be a real gain cancelled by the data loss — which is partly why arm F, with the identical
   Kish, is the control that matters.
5. **Twelve clusters.** The primary's bootstrap coverage at 12 publications is optimistic; hence the
   double requirement in §6.
6. **Test folds carry publication structure too.** A model that got *better* at exploiting the test
   fold's prior would look unchanged on the primary and better on global AUROC. That asymmetry is
   intended, and it means a global-AUROC gain with a flat primary is evidence of more prior use, not
   less.
7. **One run per (arm, seed).** Training is bit-exact since commit `4b4de52`, so there is no training
   noise to average — and no estimate of it either.
8. **Epoch selection.** Now neutralised by §2: the valid-Brier rule would have interacted with the
   manipulated prior, which is the main reason the rule was frozen first.
9. **I chose this experiment after seeing Phase 1 and Phase 3.** The hypothesis is post-hoc with
   respect to those, and this document is the prespecification that makes the *test* of it honest. It
   does not make the hypothesis a prediction.

## 11. The honest prior on the outcome

Every model tested shows this dependence, the cheap baselines more strongly than Qwen. That is
consistent with the dependence being a property of the **data** — publications really do differ in
their chemistry and their hit rates — rather than a defect of any one model's inductive bias. If so,
balancing the training prior will not help, and may cost accuracy by discarding information that is
genuinely predictive on this dataset while being the wrong thing to learn for prospective screening.

That outcome is worth the 5.6 hours. It would be the first direct test of whether the one
multiplicity-surviving failure in Phase 1 is reachable by sampling at all, and a null localised by
arm F is a much stronger statement than the correlation we have now.
