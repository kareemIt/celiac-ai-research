# Stage 3 step B: the rank-invariance decline is not the mixture's, and the verdict is split

Date: 2026-11-25. Status: **complete. Diagnostic only — nothing here promotes any arm.**

> ## ⚠ Correction, 2026-11-25 — the "unused confirmation folds" claim in this report is false
>
> Section 6 of this report states that "seeds 0–7 are all spent; **seeds 8–12 are the only
> unused folds**", and that any new rule needs its own prespecified confirmation there.
>
> **They are not unused.** `results/jev_qlora_tg2_tg2v2_det20.csv` holds trained, selected and
> scored results for all twenty seeds 0–19, so there is no seed on which the canonical baseline's
> test accuracy is unknown. What is genuinely unmeasured on seeds 8–19 is **invariance** — every
> `results/qwen_smiles_invariance_*.csv` file covers seeds 0–2 or 3–7 only. That makes those folds
> half-used, which is the worst case for any criterion pairing an accuracy margin against a
> robustness gain: the robustness axis is fresh there and the accuracy axis is not.
>
> The audit is `docs/smiles_aug_stage4_design_2026-11-25.md` §§1–3. Its three further findings that
> bear on this report, each re-verified from `results/` on 2026-11-25:
>
> - **The test folds overlap, and no fold structure in this project avoids it.** The splits are
>   scaffold splits re-drawn per seed over one 720-molecule set, not a partition. Of the 298
>   molecules in the union of seeds 8–12's test folds, **142 (48%) have already served as test
>   molecules under seeds 0–7** (per seed 8–12: 43%, 56%, 15%, 68%, 47%). Pairwise test-fold
>   overlap across the twenty seeds runs 0–40 molecules, median 3. Fresh seeds 20+ are mechanically
>   available but draw from the same 720 molecules, so roughly half of any new test fold would be
>   molecules already used as test data. This is a property of a 720-molecule dataset, not of a
>   design choice.
> - **Prior exposure to the baseline results on those folds.** While auditing whether seeds 8–12
>   had been used, `tg2v2_det20`'s test AUROC on seeds 8–12 (0.842, 0.778, 0.822, 0.674, 0.877),
>   its selected epochs there (2, 3, 2, 3, 1) and the 0.561–0.955 AUROC range across all twenty
>   seeds were printed and seen. Knowing those values does not reveal how an alternative rule would
>   score, but it does mean the baseline level on those folds is known, so **no rule written after
>   2026-11-25 against seeds 8–12 can be called fully blind.**
> - **The equivalent-SMILES evaluation spellings are identical across matched checkpoints.** For
>   both arms, the evaluation strings match on **1615/1615** rows across epochs 1, 2 and 3 (same
>   (seed, molecule, variant) index, equal `variant_smiles`), and identically across arms at every
>   epoch. Spellings were not independently redrawn between epochs, so the matched-epoch comparison
>   carries **no redraw confound**. This follows from every rescore running
>   `--family random --eval-seed 0` over the same molecule set with a seeded generator — a property
>   of how the rescores were invoked, not of the code.
> - **The 15 cells are not 15 independent observations.** They are 5 seeds × 3 epochs over the
>   same molecules and the same spellings, so the three epochs within a seed share everything
>   except the adapter, and the seeds' test folds overlap as above. The counting criteria in
>   sections 1–2 are descriptive tallies over those cells, not a sample of size 15, and any
>   manuscript sentence about step B must say so.
>
> **What this does not change.** Every measurement, table, criterion and verdict in this report
> stands exactly as written. The false claim concerned what a *future* stage would be permitted to
> use as confirmation data, not any number measured here. Nothing is promoted, no criterion is
> revisited, and no finding is withdrawn.


Step B retrained the canonical control on seeds 3-7 with per-epoch adapters (tag `smilesaug_A2`)
and compared it against arm E2 at matched checkpoint epochs, 5 seeds x 3 epochs. It answers the
question step A could not: step A found arm E2 trading decision stability for canonical accuracy
across its epochs, but with no control curve it could not tell whether *any* arm does that.

It does. Both arms lose rank invariance with training, on every seed. The trade step A attributed
to the mixture is substantially a property of continued training.

## 1. The answer

The prespecified hypothesis — that at matched epochs the mixture is more invariant, and stage 2's
loss was a checkpoint-selection artefact — is **not supported**. It required both criteria; one
met and one failed is a split verdict, which the design says is reported as such.

| | criterion | result |
|---|---|---|
| 1 | E2's flip rate lower on >= 10/15 cells | **FAILED** — lower on 6/15 |
| 2 | E2's Spearman higher on >= 10/15 cells | **MET** — higher on 10/15 |

And the control's own curve, the diagnostic question:

| epoch | control flip | control Spearman | control canonical AUROC |
|---|---|---|---|
| 1 | 0.1941 | 0.8293 | 0.8223 |
| 2 | 0.1597 | 0.8046 | 0.8528 |
| 3 | 0.1256 | 0.7360 | 0.8245 |

The control's mean Spearman falls monotonically across epochs, and its epoch-1 value exceeds its
epoch-3 value on **5/5 seeds** — exactly as arm E2's does (also 5/5). Rank invariance decays with
training on both arms. Step A's reading of its own epoch curve as a property of the mixture does
not survive having a control.

## 2. Where the two arms genuinely differ

The decline is shared; the decision-stability trend is not. Flip rate moves in opposite
directions:

| epoch | E2 flip | control flip |
|---|---|---|
| 1 | 0.0587 | 0.1941 |
| 2 | 0.1780 | 0.1597 |
| 3 | 0.1377 | 0.1256 |

E2's flip rate is higher at epoch 3 than epoch 1 on **5/5 seeds**; the control's is higher at
epoch 3 on **0/5**. So decision stability and rank correlation come apart: the control grows *more*
decision-stable while growing *less* rank-invariant, and E2 does the reverse on the flip metric.
Any account that treats the two metrics as one quantity is wrong on these folds.

This is also why criterion 1 failed. The cells where E2's flip rate is lower run 3, 2, 1 by epoch —
the advantage is concentrated at epoch 1 and gone by epoch 3.

## 3. Two cautions about the numbers above, both against my own case

**Criterion 2 is met at exactly the threshold, and two of its ten cells are inside noise.** The
margins include +0.0038 (seed 5, epoch 2) and +0.0059 (seed 7, epoch 3). Requiring any margin at
all changes the count:

| required margin | cells where E2's Spearman is higher |
|---|---|
| > 0 (as prespecified) | 10/15 — **MET** |
| > 0.005 | 9/15 |
| > 0.010 | 8/15 |
| > 0.050 | 6/15 |

**The verdict stands as 10/15 MET.** The criterion was fixed before the control existed and is not
being moved now that the numbers are visible; this table is a sensitivity check reported alongside
it, not a revision of it. But a criterion that a 0.004 margin decides is weak evidence, and a
reader should treat criterion 2 as unresolved rather than as a win.

**The control's epoch-1 flip rate of 0.1941 is driven by two seeds, not by a general pattern.**
Per seed it is 0.098, 0.060, 0.018, 0.319, 0.476 — seeds 6 and 7 are an order of magnitude worse
than the rest and carry the mean. E2's flip rate is lower at epoch 1 on only **3/5 seeds**. So the
large epoch-1 gap in section 2's table is not five seeds agreeing; it is two pathological control
seeds. I would have over-read that gap if I had reported the means alone.

## 4. What this does to stage 2 and step A

- **Stage 2's confirmation failure stands unchanged.** Nothing here revisits it, and step B was
  never able to: the failure was measured at the checkpoints the frozen rule selected, which is
  the comparison the criteria were written for.
- **Step A's central claim is weakened.** Step A reported E2's Spearman falling monotonically
  (0.896 -> 0.801 -> 0.757) and read it as the selection rule training the invariance away. The
  control falls too (0.829 -> 0.805 -> 0.736). The decline is not evidence about augmentation.
- **Stage 2's confidence finding is itself a late-checkpoint property.** The E2/control ratio of
  mean |log-odds| is 0.914 at epoch 1, 0.640 at epoch 2, 0.670 at epoch 3. Stage 2's headline
  0.66x describes the selected checkpoints, not the configuration at every point in training.
- **What survives as a difference between the arms** is the flip-rate direction in section 2, and
  E2's lower confidence at epochs 2-3 (lower on 11/15 cells). Neither is a performance claim.

## 5. The integrity gate

Step B was conditional on the retrained control reproducing the committed `tg2v2_det20`, because a
retrained control that diverged would make every number here a comparison against a different
model than stage 2 used. `scripts/check_stage3b_gate.py` passed **16 of 16 checks**: the same
selected epoch on all five seeds (1,2,2,2,1) and predictions matching to **0.000000** on both folds,
across 705 molecule-fold comparisons.

The gate was validated in both directions before it was trusted: run against `tg2v2_det20` itself
it passes 16/16; run against `smilesaug_E2` it fails 13 of 16, the three passes being seed
completeness plus the two seeds where E2's selected epoch coincidentally equals the control's.

Separately, all 15 per-epoch rescores self-checked the reloaded adapter against that epoch's
recorded canonical log-odds in `results/jev_qlora_epochs_smilesaug_A2.csv`, max |diff| 0.0000.

**A correction this step required.** The design originally named
`--aug-mode substitute --aug-canonical-p 1.0` as the control configuration, claiming it reproduced
`det20` bit-for-bit on seeds 0-2. That was wrong: the provenance sidecars for stage 1's arm A and
the `smilesaug_Acheck` run both show `aug_mode: null`. Substitute mode at p = 1.0 has never been
checked against `det20` and consumes a different number of RNG draws. The control was trained
unaugmented instead, and the design carries a dated correction block. Had this not been caught, the
gate would have failed for a reason that looked like a finding.

## 6. What must not be acted on here

The obvious follow-up is visible in these tables and is not available. The control's canonical AUROC
peaks at epoch 2 (0.8223 / 0.8528 / 0.8245) while its Spearman is highest at epoch 1, which
suggests a selection rule trading a little accuracy for rank invariance — and E2's epoch-1 cell is
where its flip-rate advantage lives. Choosing such a rule from these tables would be selecting a
configuration on evidence from folds already spent as confirmation folds. Seeds 0-7 are all spent;
**seeds 8-12 are the only unused folds**, and any new rule needs its own prespecified confirmation
there.

Also unchanged: no arm promoted, no criterion adjusted, stage 1's and stage 2's tables and verdicts
untouched, the k=4 pilot preserved as a standalone negative result, no manuscript change, nothing
pushed.

## 7. Confounds and limitations

1. **Matching on epoch index is not matching on optimization state.** Equal epochs do not mean
   equal loss, and the arms' training losses differ by construction. This answers "at the same
   point in the budget", not "at the same point in learning". The preserved `trainloss` tables
   allow a loss-matched comparison later at no GPU cost.
2. **The gate verifies the retrain only at the selected epochs.** `det20` kept no intermediate
   adapters, so epochs 1-3 of `smilesaug_A2` cannot be checked against anything external; they rest
   on the configuration being identical, which the selected-epoch identity makes likely but does
   not prove.
3. **15 cells, 5 seeds.** The counting criteria are descriptive. No significance test is implied,
   and per-cell molecule counts are 51-72.
4. **Epoch 3 is the budget ceiling.** A trend to epoch 3 cannot be distinguished from one that
   would continue.
5. **The three epochs per seed are not independent.** Same molecules at every epoch; only the
   spellings are redrawn, from the `random` family, disjoint from the `rooted` family used in
   training.
6. **Criterion 2's margin fragility** (section 3) means the split verdict could as easily have been
   a double failure. It should not be read as half-support.
7. **This is one dataset, one label policy** (v2 `exact`, 720 molecules), one model family.

## 8. Cost, measured

| item | estimate | actual |
|---|---|---|
| control training, 5 seeds | 2.5-3.2 GPU-h | **1.8 GPU-h** (~1,280 s/seed) |
| control rescores, 15 | 1.1 GPU-h | **0.5 GPU-h** |
| **step B total** | **3.6-4.3 GPU-h** | **~2.3 GPU-h** |

Under estimate because stage 2's throughput anomaly (2,324 s/seed) did not recur. Stage 3 total,
including step A's measured 0.5 GPU-h: **~2.8 GPU-h**.

## 9. Artifacts

- `results/jev_qlora_{tg2,preds,epochs,trainloss,provenance}_smilesaug_A2.*` — the retrained control
- `results/qwen_smiles_invariance_smilesaug_A2_ep{1,2,3}.csv` — control invariance by epoch
- `results/qwen_smiles_invariance_smilesaug_E2_ep{1,2,3}.csv` — arm scores, from step A2, reused
- `scripts/run_smiles_aug_stage3b.sh`, `scripts/run_smiles_aug_stage3b_rescore.sh` — the runs
- `scripts/check_stage3b_gate.py` — the integrity gate
- `scripts/analyse_matched_epoch.py` — the cell table and the prespecified verdicts
- `scripts/check_smiles_aug_stage3b_report.py` — recomputes every number above
- `docs/smiles_aug_stage3_design_2026-11-24.md` — the design, with the control correction
