# Stage 1: can SMILES invariance be bought without paying canonical accuracy?

**Date** 2026-11-24. **Status** complete, three arms, seeds 0-2. Development evidence.
**Design** `docs/smiles_aug_followup_design_2026-11-24.md` (approved before any arm was trained).
**Pilot this follows** `docs/smiles_aug_pilot_2026-11-24.md` (arms A/B/C, preserved unchanged).

## 1. The one-paragraph answer

Yes. At **exactly** the unaugmented arm's training budget -- same 581/576/591 items per epoch, same
73/72/74 optimizer steps, same three epochs -- showing each training molecule a *re-spelling* half
the time instead of its canonical SMILES cuts the decision-flip rate under re-spelling from **25.8%
to 3.6%** and raises the canonical-vs-rewritten Spearman from **0.548 to 0.886**, at a canonical
AUROC cost of **-0.001** (worst seed -0.021). That is arm E, and it meets all four prespecified
criteria. The pilot's -0.10 canonical AUROC penalty was not the price of invariance; it was the
price of the particular mixture the pilot happened to use.

Two further results, one expected and one not:

* **Expected.** The pilot's accuracy loss reproduces at matched budget. Arm D, whose canonical
  share (~20%) is the pilot's arm C share, loses **-0.120** canonical AUROC with no extra exposure
  at all. This settles the pilot's central confound: the cost came from representation share, not
  from the 4.9x extra training exposure.
* **Not expected.** The curve is **not monotonic**. Arm G, which never shows a canonical SMILES at
  all (share 0%), loses only **-0.002** canonical AUROC. A 20% canonical share is worse than 0% and
  worse than 50%. See section 5; we do not have an established mechanism for this and should not
  pretend to.

## 2. What each arm is

All three are one code path (`--aug-mode substitute`) with one parameter. One training item per
molecule per epoch, with the *spelling* redrawn each epoch. The committed `det20` arm is therefore
already the matched control, which is why no control was trained.

| arm | policy | canonical share, realized (seeds 0/1/2) | items/epoch | steps/epoch |
|---|---|---|---|---|
| A | unaugmented (committed `det20`) | 1.000 by construction | 581/576/591 | 73/72/74 |
| D | `substitute`, uniform over all spellings | 0.209 / 0.218 / 0.202 | identical | identical |
| E | `substitute --aug-canonical-p 0.5` | 0.508 / 0.505 / 0.508 | identical | identical |
| G | `substitute --aug-canonical-p 0` | 0.000 / 0.000 / 0.000 | identical | identical |

Realized, not requested: these are the shares the run actually drew, averaged over its three
epochs. Arm D's uniform policy has an *expected* share of 0.203-0.204 given the variant counts, and
arm E's is 0.500 exactly; section 7 covers the sampling scatter around those.

Trained on the deterministic `rooted_variants` family; evaluated on the seeded `random_variants`
family with `--eval-seed 0` -- the same held-out spellings arms A/B/C were measured on, from a
generator no arm trained on.

**Integrity: 90/90 checks pass** (`scripts/check_smiles_aug_budget.py`), recomputing variant counts
independently of the run's own bookkeeping. Budget equality, realized share against declared
policy, per-epoch adapters, a loss per item per epoch, identical folds to arm A, no leakage.

## 3. The prespecified verdicts

Criteria frozen in the design doc before training. No criterion was changed after seeing results.

| | criterion | D (20%) | E (50%) | G (0%) |
|---|---|---|---|---|
| 1 | flip rate <= 0.12 | MET 0.055 | **MET 0.036** | FAILED 0.139 |
| 2 | Spearman >= 0.85 | MET 0.854 | **MET 0.886** | MET 0.907 |
| 3 | canonical AUROC >= -0.03 mean, -0.05 worst seed | FAILED -0.120 / -0.234 | **MET -0.001 / -0.021** | exempt (-0.002) |
| 4 | not timidity (confidence not reduced) | FAILED 0.65x | **MET 1.14x** | MET 0.78x |

**Arm E meets all four and is promotable to stage 2 under the prespecified rule.** Arm G was
declared a mechanism probe in the design and is exempt from criterion 3; it cannot be promoted, and
it fails criterion 1 regardless.

### Every arm, every metric the verdicts use

Means over seeds 0-2. Deltas are paired by seed against arm A; the confidence ratio is arm mean
|log-odds| over arm A's.

| arm | canonical AUROC | rewritten AUROC | Spearman | flip rate | worst-seed canonical delta | ECE delta | Brier delta | confidence |
|---|---|---|---|---|---|---|---|---|
| A (100%) | 0.884 | 0.711 | 0.548 | 0.258 | -- | -- | -- | 1.00x |
| D (20%) | 0.763 | 0.784 | 0.854 | 0.055 | -0.234 | +0.134 | +0.101 | 0.65x |
| E (50%) | **0.883** | **0.816** | **0.886** | **0.036** | **-0.021** | +0.066 | +0.023 | **1.14x** |
| G (0%) | 0.882 | 0.809 | 0.907 | 0.139 | -0.054 | +0.064 | +0.048 | 0.78x |

Every augmented arm improves rewritten-SMILES AUROC over arm A, and every one is worse calibrated
than arm A. Arm D pays for its invariance twice: it is the only arm that loses canonical ranking,
and it has by far the worst calibration drift.

## 4. The numbers behind arm E

Paired by seed against arm A on the same molecules.

| seed | n | flip rate A -> E | Spearman A -> E | canonical AUROC A -> E | rewritten AUROC A -> E |
|---|---|---|---|---|---|
| 0 | 42 | 0.476 -> 0.024 | 0.297 -> 0.910 | 0.924 -> 0.941 | 0.611 -> 0.854 |
| 1 | 68 | 0.092 -> 0.022 | 0.606 -> 0.871 | 0.835 -> 0.837 | 0.739 -> 0.774 |
| 2 | 70 | 0.207 -> 0.061 | 0.742 -> 0.876 | 0.891 -> 0.870 | 0.782 -> 0.821 |
| mean | | **0.258 -> 0.036** | **0.548 -> 0.886** | **0.884 -> 0.883** | **0.711 -> 0.816** |

Lower flips on 3/3 seeds, higher Spearman on 3/3, higher rewritten AUROC on 3/3, canonical AUROC
within +/-0.021 on every seed.

**The invariance gain is not timidity.** Mean |log-odds| rises to 1.14x arm A's, so arm E is more
confident, not less, and its flip rate among the most-confident half of predictions is **0.000 on
all three seeds** (arm A: 0.595 / 0.043 / 0.111). Arm E never flipped a confident call. This was
the pilot's main unresolved worry about arm C and it does not apply here.

### The cost that the criteria do not cover

Calibration degrades even for arm E: ECE +0.066 (worse on 3/3 seeds) and Brier +0.023 (worse on
2/3). Ranking is preserved and confidence is higher, but the probabilities are less well calibrated.
No prespecified criterion tests calibration, so this is **not** a criterion failure -- it is a real
cost the design did not think to measure, and any deployment claim must state it. Recalibration is
a post-hoc fit on held-out data and is out of scope here.

## 5. The non-monotonic dip, and what we can and cannot say about it

Mean canonical AUROC against canonical share: A 100% -> 0.884, E 50% -> 0.883, D 20% -> 0.763,
G 0% -> 0.882. D is an isolated dip, not a point on a downward slope.

Two things make the dip harder to dismiss than a single number would be:

* It is not a checkpoint-selection artifact. Comparing arms at **matched epochs** on the
  *validation* fold -- the selection metric, so no test data enters a comparison made after the
  fact -- gives mean AUROC against arm A:

  | epoch | D (20%) | E (50%) | G (0%) |
  |---|---|---|---|
  | 1 | -0.031 | +0.038 | -0.011 |
  | 2 | -0.039 | -0.048 | -0.056 |
  | 3 | **-0.072** | -0.025 | -0.013 |

  D's deficit persists and *grows* at matched epoch 3, and D's own validation AUROC falls from
  0.834 at epoch 2 to 0.805 at epoch 3 -- it was degrading, not improving. The frozen `valid_auroc`
  rule selecting epoch 2 for D was the rule working, not masking anything. (Epoch 0 is identical to
  three decimals across all four arms, which confirms a shared starting point.)
* It is directional on 2 of 3 seeds by a wide margin (-0.234 and -0.113 on seeds 0 and 1).

What we cannot say is **why**. A plausible reading is that a consistently variant regime (G) and a
consistently balanced one (E) each present a coherent target distribution, while a 20% canonical
rate is frequent enough to matter and rare enough to be learned badly. That is a hypothesis with
n=3 seeds behind it and no mechanism evidence. It is not a finding, and the per-epoch adapters now
exist to test it directly if it is ever worth the GPU time.

## 6. Limitations, stated rather than buried

1. **Three seeds. Development evidence only.** Every number here is descriptive. No significance
   test is reported because none would be meaningful at n=3.
2. **Arm G is a lower bound.** The runner's own epoch-budget check flagged that G selected the final
   epoch on 3/3 seeds -- it was still improving when the budget ran out. G's invariance and accuracy
   are both floors, and its criterion-1 failure may be a budget artifact rather than a property of
   the policy.
3. **Arms differ in realized variant assignment, not only in share.** `canonical_p=0` consumes a
   different number of RNG draws per molecule than the uniform policy, so which specific variants
   each arm saw differs too. Both are valid draws; with 3 seeds this sits inside seed noise, but it
   means D-vs-G is not a clean single-parameter contrast.
4. **Exposure is still not completely eliminated as a contributing factor to the pilot's result.**
   Stage 1 shows share is *sufficient* to produce the pilot's accuracy loss at zero extra exposure.
   It does not show exposure contributes nothing.
5. **Invariance is measured at the selected checkpoint**, as in the pilot. The matched-epoch
   comparison in section 5 is on validation AUROC only; matched-epoch *invariance* would need
   inference on the per-epoch adapters, which now exist but were not scored.
6. **One evaluation seed** (`--eval-seed 0`) and one variant generator for test-time spellings.
7. **Tiny slice counts.** The activity-cliff and similarity-band tables in
   `results/smiles_aug_stage1_slices.csv` rest on 14 and 50 molecules over 2 seeds and swing wildly
   between arms. They are descriptive noise at this n and no claim rests on them.

## 7. The integrity tolerance that was changed, and when

One integrity check tripped on the first run: arm E seed 0's realized canonical share hit 0.552 at
epoch 2 against a flat tolerance of 0.05 around the expected 0.500. The check then gated the
analysis, as designed, so **no stage-1 result had been computed when this was resolved.**

The trip was sampling noise, and the flat tolerance was the wrong kind of check. The realized share
is one draw per molecule per epoch, so at p=0.5 and ~580 molecules its own sd is 0.021 -- a flat
0.05 is a 2.4-sd band, which an honest run trips about one epoch in nine. Across arm E's nine
arm-seed-epoch cells the deviations give chi-square 14.25 on 9 df (p = 0.11), entirely consistent
with honest sampling, worst cell 2.53 sd.

The tolerance is now the draw's own sd times four (`smiles_aug.canonical_share_sd`), which scales
with the item count and with p: at p=0 it is exactly zero, and arm G realized exactly 0.000. An arm
that declared p=0.5 but actually ran uniform would land 14 sd outside the band, so the check still
does its job.

**This was changed after seeing it fail.** It is recorded here rather than quietly fixed. What makes
it defensible: it is an instrumentation tolerance, not one of the four prespecified scientific
criteria; the analysis had not run, so no AUROC or flip rate was visible when the decision was made;
and the replacement is derived from the sampling distribution rather than chosen to make the
failure go away.

## 8. Cost, measured

| | design estimate | measured |
|---|---|---|
| training, 9 seeds | 2.52 GPU-h | ~3.2 GPU-h (D 1,211 s/seed, G 1,292 s/seed, both from the runner; arm E ~1,300 s/seed, inferred from the stage timestamps rather than measured, because the launch log was capped at 60 lines and arm E ran first) |
| evaluation | 0.2 GPU-h | ~0.3 GPU-h (~6 min/arm rescoring) |
| **stage 1 total** | **2.7 GPU-h** | **~3.5 GPU-h** (training ended 16:34:57, analysis 16:52) |

The overrun is the per-epoch adapter writes to `/mnt/c` plus, on the guard run, a concurrent test
suite on the same disk. Peak VRAM 7.89 GiB, unchanged. Arm A's invariance cost nothing: its 20
adapters already existed, which is the whole reason this design was affordable.

## 9. What stage 1 does not authorize

* **Stage 2 is not started.** Arm E is promotable under the prespecified rule; the design puts it on
  seeds 3-7, which are previously unused, at ~1.6 GPU-h. That needs approval.
* No criterion may be revisited now that the numbers are visible.
* Arm G cannot be promoted on any result in this document.
* The pilot's arms A/B/C and its negative canonical finding stand unchanged as a standalone result.
* Nothing here has been pushed remotely.

## 10. Artifacts

| what | where |
|---|---|
| per-seed and summary tables | `results/smiles_aug_stage1_{per_seed,summary,per_molecule,slices}.csv` |
| invariance scoring, per arm | `results/qwen_smiles_invariance_smilesaug_{D,E,G}.csv` (900 rows each) |
| per-epoch validation/test log-odds | `results/jev_qlora_epochs_smilesaug_{D,E,G}.csv` |
| training losses + realized share | `results/jev_qlora_trainloss_smilesaug_{D,E,G}.csv` |
| augmentation policy records | `results/jev_qlora_augpolicy_smilesaug_{D,E,G}.json` |
| per-epoch adapters | `checkpoints/jev_qlora_smilesaug_{D,E,G}/seed{0,1,2}_ep{1,2,3}` |
| integrity check | `scripts/check_smiles_aug_budget.py` (90/90) |
| reproduce the analysis | `scripts/run_smiles_aug_stage1_eval.sh 3` |
