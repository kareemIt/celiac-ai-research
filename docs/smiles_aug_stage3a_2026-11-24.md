# Stage 3 step A: the invariance is at epoch 1, and the selection rule trains it away

Date: 2026-11-24. Step A of `docs/smiles_aug_stage3_design_2026-11-24.md`, approved and run.
**Diagnostic only.** Nothing here promotes an arm, stage 2's confirmation verdict is unchanged, and
any configuration this suggests needs its own confirmation on the still-unused seeds 8-12.

> ## ⚠ Correction, 2026-11-25 — the "unused confirmation folds" claim in this report is false
>
> Two places in this report — the "Diagnostic only" header paragraph above and section 6
> ("it would have to be prespecified and confirmed on seeds 8–12") — state that seeds 8–12 are
> still unused and available as confirmation folds.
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
>
> **What this does not change.** Every measurement, table, criterion and verdict in this report
> stands exactly as written. The false claim concerned what a *future* stage would be permitted to
> use as confirmation data, not any number measured here. Nothing is promoted, no criterion is
> revisited, and no finding is withdrawn.
>
> **Second correction, same date: two prose figures in section 1 are double-rounded.** The epoch
> curves are quoted as "0.796 -> 0.820 -> 0.849" (canonical AUROC) and "0.896 -> 0.801 -> 0.757"
> (Spearman), and section 7 repeats "0.796". Recomputed from
> `results/smiles_aug_stage3a_per_seed.csv`, epoch 1 is **0.79545** and **0.89547**, which round to
> **0.795** and **0.895**. The 0.796/0.896 figures come from re-rounding this document's own
> 4-decimal table (0.7955, 0.8955) rather than the underlying mean. The 4-decimal table is right,
> every other epoch is right, the monotone trend that carries the section is unaffected, and
> `docs/paper.md` §5.26 quotes the corrected 0.795/0.895. `scripts/check_smiles_aug_stage3a_report.py`
> passed these because its substring matcher finds "0.795" inside "0.7955" — the blind spot that
> script's own docstring records. Found 2026-11-25 by the §5.26 guard added to
> `scripts/check_paper.py`, which anchors its search to the section that must carry the number.


## 1. The answer

Both prespecified step-A criteria come back negative, and the diagnostic they were meant to serve is
answered anyway by a pattern neither criterion was written to catch: **arm E2's invariance advantage
exists at epoch 1 and is traded away for canonical accuracy over the next two epochs.** The frozen
`valid_auroc` selection rule picks epoch 2 or 3 on every seed, so it systematically selects away the
very property the arm was built for.

| arm | canonical AUROC | rewritten AUROC | Spearman | flip rate | confident-half flips | mean abs log-odds |
|---|---|---|---|---|---|---|
| E2 epoch 1 | 0.7955 | 0.7819 | **0.8955** | **0.0587** | **0.0011** | 1.6939 |
| E2 epoch 2 | 0.8203 | 0.7953 | 0.8012 | 0.1780 | 0.1428 | 1.4634 |
| E2 epoch 3 | 0.8490 | 0.8185 | 0.7566 | 0.1377 | 0.1018 | 2.2615 |
| control (selected) | 0.8342 | 0.7734 | 0.7955 | 0.1676 | 0.1577 | 2.3242 |

Canonical AUROC rises monotonically across epochs (0.796 -> 0.820 -> 0.849) while Spearman falls
monotonically (0.896 -> 0.801 -> 0.757). At epoch 1 the arm flips on 5.9% of molecules against the
control's 16.8%, and its confident-half flip rate is **0.001** -- effectively zero, which is the
stage-1 signature. It pays 0.039 canonical AUROC for that.

## 2. Prespecified verdicts

| criterion | required | realized | verdict |
|---|---|---|---|
| A1 confidence-stratified flip rate | no worse in >= 7/10 deciles (or worse in >= 7/10) | no worse in 4/10, worse in 6/10 | **INCONCLUSIVE** |
| A2 flip rate rises across epochs 1->2->3 | monotone on >= 4/5 seeds | 1/5 | **NOT MET** |

Neither is reinterpreted. A2's hypothesis was that decision stability degrades *monotonically* with
training; per-seed flip rate is too noisy for that (seed 5 goes 0.040, 0.035, 0.175; seed 6 goes
0.062, 0.337, 0.069). The monotone quantities are Spearman and canonical AUROC, in opposite
directions, which is a stronger and simpler statement than the one I prespecified.

## 3. A1 in detail: composition is necessary but not sufficient

Conditioning on the control's confidence deciles, so each stratum holds the same molecules:

| | |
|---|---|
| E2 less confident than the control, same molecules | **72.4%** of molecule-seed pairs, rising monotonically to 100% in the control's top decile |
| deciles where E2 flips less | 0, 6, 7, 8 |
| deciles where E2 flips more | 1-5, 9, by +0.09 to +0.31 |

So the confidence gap is real and large, and it does not account for the deficit: at matched control
confidence in the middle of the distribution, E2 still flips substantially more. The composition
story is necessary to the mechanism and not sufficient for it.

## 4. A matched-epoch comparison that turned out to be free

The control selected epochs 1,2,2,2,1 on seeds 3-7. Now that E2 is scored at every epoch, E2 can be
read off *at the control's own selected epoch* on all five seeds at no additional cost -- a partial
version of what step B was going to buy.

| seed | epoch | flip rate E2 / control | Spearman E2 / control |
|---|---|---|---|
| 3 | 1 | **0.034 / 0.098** | **0.955 / 0.905** |
| 4 | 2 | 0.299 / 0.130 | 0.769 / 0.889 |
| 5 | 2 | 0.035 / 0.026 | **0.857 / 0.853** |
| 6 | 2 | 0.337 / 0.108 | **0.791 / 0.637** |
| 7 | 1 | **0.076 / 0.476** | **0.852 / 0.693** |
| | | lower on **2/5** | higher on **4/5** |

**Spearman reproduces on 4/5 seeds at matched epochs, against 1/5 at the selected checkpoints.** So
part of stage 2's Spearman failure *is* a checkpoint-selection artifact. Flip rate is unchanged at
2/5, so that part is not.

This is descriptive and post-hoc on folds already spent as confirmation. It is **not** step B's
verdict: step B prespecified 10 of 15 (seed, epoch) cells against a full control curve, and this is
5 cells chosen by where the control happened to land. It is reported because it bears directly on
whether step B is worth buying, not as a result in its own right.

## 5. What this does to the case for step B

My step-A recommendation argued step B's premise was weak because `flip_rate_confident_half` was
already worse for E2. That reasoning is now partly wrong and I am correcting it rather than leaving
it to stand: at epoch 1 the confident-half flip rate is 0.001, so the metric that looked damning was
measuring late checkpoints, not the configuration.

Step B's question has changed, though. It is no longer "is the stage-2 failure a checkpoint
artifact?" -- that is now partly answered, yes for Spearman and no for flip rate. What remains is:
**does the canonical control show the same accuracy/invariance trade across its own epochs, or is
the trade specific to the mixture?** Only a control curve answers that, and only that answer
distinguishes "augmentation buys early invariance" from "early checkpoints are simply more
invariant, whatever they were trained on." The second possibility would make the whole line of work
much less interesting, and nothing measured so far rules it out.

Cost is unchanged at ~3.6-4.3 GPU-h, with its integrity gate intact.

## 6. What this suggests and must not be acted on here

If invariance lives at epoch 1 and the selection rule picks epoch 2 or 3, then a rule that selects
on a joint accuracy/invariance criterion -- or simply a shorter budget -- might keep both. That is a
**new configuration**, and seeds 0-7 are spent: it would have to be prespecified and confirmed on
seeds 8-12. Choosing it by looking at the table above would be exactly the tuning-against-test-
results that this design has avoided throughout. Not proposed here, and not run.

## 7. Confounds and limitations

1. **Epoch 0 is not included.** The per-epoch table has an epoch-0 row, but there is no `_ep0`
   adapter, so the pre-training point cannot be rescored for invariance.
2. **Epoch 3 is the budget ceiling**, so a trend cannot be distinguished from one that continues.
3. **The three epoch points per seed are not independent** -- same molecules, same held-out
   spellings, nested checkpoints.
4. **The matched-epoch table in section 4 is 5 cells at 2 distinct epochs**, both early. It says
   nothing about epoch 3, where the control was never scored.
5. **Per-seed flip rates swing violently** (seed 6: 0.062, 0.337, 0.069 across three epochs of one
   seed). Any single-seed reading is noise; only the Spearman and canonical-AUROC monotonicity
   survives aggregation.
6. **Canonical accuracy at epoch 1 is genuinely worse** (0.796 vs the control's 0.834). Epoch 1 is
   not a free lunch, and under stage 2's own canonical margin (-0.03 mean) it would have failed.

## 8. Cost, measured

| | estimate | measured |
|---|---|---|
| A1 | 0 GPU | 0 GPU (seconds of pandas) |
| A2, 15 rescores | 0.75 GPU-h (10 rescores) | **0.5 GPU-h** (30 min wall, 23:25-23:55) |

The design costed 10 rescores and I ran 15, scoring every epoch for every seed rather than only the
missing ones. The five extra are the five checkpoints stage 2 had already scored, and **all five
reproduce stage 2's numbers exactly** -- which is what validates the new `--epoch` path. It still
came in under estimate because the throughput anomaly that slowed stage 2 had cleared; every one of
the 15 reloads also matched its epoch's recorded canonical log-odds to 0.0000.

## 9. Artifacts

| | |
|---|---|
| invariance | `results/qwen_smiles_invariance_smilesaug_E2_ep{1,2,3}.csv` |
| analysis | `results/smiles_aug_stage3a_{per_seed,summary,per_molecule,slices}.csv` |
| scripts | `scripts/analyse_confidence_strata.py`, `scripts/run_smiles_aug_stage3a.sh` |
| guard | `scripts/check_smiles_aug_stage3a_report.py` |
