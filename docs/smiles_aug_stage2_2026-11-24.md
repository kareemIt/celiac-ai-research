# Stage 2, confirmation: the budget-neutral 50/50 mixture does not reproduce on held-out seeds

Date: 2026-11-24. Arm E2 = arm E (`--aug-mode substitute --aug-k 4 --aug-canonical-p 0.5`) on the
five prespecified confirmation seeds 3-7. Control: the committed `tg2v2_det20` run, scored by
inference. Criteria and seeds were fixed in `docs/smiles_aug_followup_design_2026-11-24.md` section
4 before stage 1 ran; nothing here was chosen after seeing a number.

## 1. The answer

**Confirmation fails.** Two of the three prespecified criteria are not met. On seeds 0-2 the 50/50
mixture cut the decision flip rate from 25.8% to 3.6% at no canonical-accuracy cost; on seeds 3-7 it
*raises* the flip rate, from 16.8% to 22.8%. The flip-rate sign reproduces on 2/5 seeds (4/5
required) and the Spearman sign on 1/5 (4/5 required). The accuracy-protection criterion is the one
that holds, and it holds cleanly: mean canonical AUROC +0.002, every seed inside the -0.05 margin.

Stage 1's headline result is therefore **development evidence that did not survive confirmation**.
The design's rule governs and has been followed: no criterion was adjusted, no other configuration
was tried on seeds 3-7, and arm E is not promoted.

One part of the robustness claim does survive, in a different metric family (section 4), and the
most likely mechanism is identified in section 5. Neither rescues the verdict.

## 2. Prespecified verdicts

| criterion | required | realized | verdict |
|---|---|---|---|
| 1 flip-rate sign reproduces | lower than control on >= 4/5 seeds | 2/5 | **FAILED** |
| 2 Spearman sign reproduces | higher than control on >= 4/5 seeds | 1/5 | **FAILED** |
| 3 canonical AUROC margin | mean >= -0.03 and >= 3/5 seeds >= -0.05 | +0.002 mean, 5/5 inside | **MET** |

## 3. Per-seed numbers

Paired on the same molecules, the same held-out `random` spellings, `--eval-seed 0` -- the
evaluation every prior arm was measured on.

| seed | n | canonical AUROC E2 / control | flip rate E2 / control | Spearman E2 / control | mean abs log-odds E2 / control |
|---|---|---|---|---|---|
| 3 | 51 | 0.964 / 0.955 | **0.039 / 0.098** | 0.881 / 0.905 | 1.28 / 2.59 |
| 4 | 71 | 0.903 / 0.935 | 0.299 / 0.130 | 0.769 / 0.889 | 1.45 / 1.49 |
| 5 | 57 | 0.841 / 0.847 | 0.175 / 0.026 | 0.835 / 0.853 | 1.70 / 2.53 |
| 6 | 72 | 0.741 / 0.766 | 0.337 / 0.108 | **0.791 / 0.637** | 1.15 / 2.80 |
| 7 | 72 | 0.730 / 0.669 | **0.292 / 0.476** | 0.603 / 0.693 | 2.08 / 2.21 |
| mean | | 0.836 / 0.834 | 0.228 / 0.168 | 0.776 / 0.795 | 1.53 / 2.32 |

Bold marks the seeds where the stage-1 direction reproduced. Per-seed canonical AUROC spans
0.730-0.964 for E2 and 0.669-0.955 for the control -- these folds are both harder and far more
variable than seeds 0-2, where arm A sat at 0.884 across three seeds.

## 4. What did reproduce, and why it does not change the verdict

Rewritten-AUROC robustness improved, on the same seeds where decision stability got worse:

| metric | mean delta vs control | seeds in the improving direction |
|---|---|---|
| rewritten AUROC | **+0.0298** | 4/5 |
| canonical-to-rewritten AUROC drop | **-0.0281** | 3/5 |
| flip rate | +0.0609 (worse) | 2/5 |
| Spearman | -0.0197 (worse) | 1/5 |
| mean abs log-odds | -0.7939 | 0/5 |
| Brier (canonical) | -0.0245 (better) | 2/5 |
| ECE (canonical) | -0.0236 (better) | 3/5 |

So the arm does preserve *ranking* under re-spelling better than the control, and its calibration is
better rather than worse -- the opposite sign of stage 1, where arm E's calibration degraded (ECE
+0.066 on 3/3 seeds). The criteria were written on flip rate and Spearman, before any of this was
visible, and those are the criteria that govern. Promoting the arm on a metric family chosen after
seeing the results is precisely the move the two-stage design exists to prevent.

## 5. The most likely mechanism: the mixture is far less confident on these folds

E2's mean absolute log-odds is **0.66x** the control's, lower on **5/5 seeds**. Flip rate and
Spearman are decision- and rank-stability measures, and a model sitting nearer the decision
threshold flips on smaller perturbations -- mechanically, not because its representation is less
invariant. That is consistent with rewritten AUROC improving while the flip rate worsens: the
ordering is steadier, the side of the threshold is not.

This reverses stage 1, where arm E was *more* confident than arm A (1.14x) -- which is why stage 1
could rule out timidity as the source of its flip-rate win. On seeds 3-7 the same configuration
behaves the other way. Offered as the leading hypothesis, not a finding: nothing here measures
causality, and the matched-epoch test that would discriminate is not available (section 6).

## 6. Confounds and limitations

1. **Checkpoint epochs are not matched between arm and control.** The frozen `valid_auroc` rule
   selected epochs 3,2,3,2,3 for E2 but 1,2,2,2,1 for the control -- the control is roughly one
   epoch earlier. On seeds 0-2 the rule happened to pick matched epochs (both 3,2,3), so stage 1 did
   not have this confound. The comparison is still the prespecified one, because the rule was frozen
   and applied identically; but it is a comparison between differently-trained checkpoints.
2. **The matched-epoch test cannot be run.** Per-epoch adapters exist for E2 (`seed3_ep1`,
   `seed3_ep2`, ...) because the design added them, but `tg2v2_det20` was trained before that change
   and kept only its selected adapter. Matched-epoch invariance against this control would require
   retraining the control, which is not authorized and is not free.
3. **The final epoch was selected on 3/5 seeds** for E2, so its numbers are a lower bound on what
   the budget allows -- the same epoch-budget limitation stage 1 reported for arm G.
4. **Five seeds, 51-72 molecules each.** Nothing here is a significance test, and the per-seed
   spread is large enough that a 2/5-versus-4/5 count is a coarse instrument. The design chose
   counts over p-values deliberately; it remains a coarse instrument.
5. **Seeds 3-7 are harder and more variable than 0-2** for both arms. The pairing controls for fold
   difficulty within a seed, but the stage-1-versus-stage-2 contrast of absolute numbers (3.6% vs
   22.8%) mixes a seed effect in with the failure to reproduce.
6. **Throughput anomaly, no bearing on the result.** Seeds 6 and 7 trained ~3x slower per epoch
   (3,836 s vs 1,151 s for seed 4) at identical item counts, step counts and peak VRAM, and the
   rescore ran at ~4.5 min/seed against stage 1's ~2. Configuration and integrity checks are
   unaffected; it is why the stage overran its estimate.
7. **48 integrity checks pass**, including one training item per molecule, optimizer steps equal to
   the control's, realized canonical share within 4 sd of 0.500 on every seed and epoch (worst
   0.043), train/eval spelling families disjoint, and no training molecule in a scored fold.

## 7. A bug found in the analysis script, and what it means for stage 1

The confirmation verdicts **did not print on the first run**. The paired-comparison block in
`scripts/analyse_smiles_aug.py` was gated on the literal arm name `"smilesaug_A"` rather than on the
`--control` argument added for this stage, so with `--control tg2v2_det20` the entire block --
paired deltas and prespecified criteria alike -- was skipped silently. A skipped criterion prints
nothing, so nothing failed and the run exited 0.

- **Fixed** to honour the parameter, with a regression test that drives `main()` with a non-default
  control (`tests/test_smiles_aug_arms.py`, 29 tests). The eight existing stage-2 tests all passed
  through this bug because they call `stage2_verdicts` directly, which is the lesson: a unit test on
  the criterion function cannot detect that the pipeline never calls it.
- **Stage 1 is unaffected.** It ran with the default control `smilesaug_A`, the path the gate
  happened to match, and its four outputs were verified byte-identical across this refactor. Its
  guard (89 recomputed values) still passes.
- The verdicts in section 2 come from the fixed script, re-run on the already-written invariance
  tables -- no retraining, no rescoring, no GPU.

## 8. Cost

| | estimate | measured |
|---|---|---|
| training, 5 seeds | 1.4 GPU-h | 3.2 GPU-h (2,324 s/seed, inflated by the section-6 anomaly) |
| evaluation, 2 arms x 5 seeds | 0.2 GPU-h | 0.75 GPU-h (~22 min/arm) |
| **stage 2 total** | **1.6 GPU-h** | **~4.0 GPU-h** |

Peak VRAM 7.90 GiB, unchanged. The control cost no training, as designed.

## 9. What this does and does not establish

**Establishes:** the budget-neutral 50/50 substitution mixture does not reliably improve decision
stability. Its stage-1 win on seeds 0-2 does not generalize to held-out seeds, and the configuration
is not promotable under the prespecified criteria.

**Does not establish:** that representation diversity cannot buy invariance at constant budget. The
arm improved rewritten AUROC on 4/5 seeds and its canonical accuracy is intact; what collapsed was
the decision-level measure, plausibly through a confidence shift (section 5) rather than through
representation quality. Nor does it close the exposure question, which remains unmeasured at matched
epochs.

**Still standing from earlier stages**, unchanged by this result:
- the k=4 pilot's negative canonical-performance finding (`docs/` pilot report);
- stage 1's finding that the pilot's -0.120 AUROC penalty is reproduced at *zero* extra exposure by
  the ~20%-canonical arm D, so the cost came from representation share, not exposure volume;
- stage 1's non-monotonic share curve, including arm D's isolated dip.

## 10. Artifacts

| | |
|---|---|
| training | `results/jev_qlora_{tg2,epochs,trainloss,preds,provenance,augpolicy}_smilesaug_E2.*` |
| invariance | `results/qwen_smiles_invariance_smilesaug_E2.csv`, `..._tg2v2_det20.csv` |
| analysis | `results/smiles_aug_stage2_{per_seed,summary,per_molecule,slices}.csv` |
| adapters | `checkpoints/jev_qlora_smilesaug_E2/seed{3..7}` plus `_ep1`, `_ep2` per seed |
| scripts | `scripts/run_smiles_aug_stage2.sh`, `scripts/run_smiles_aug_stage2_eval.sh` |
| guard | `scripts/check_smiles_aug_stage2_report.py` |
