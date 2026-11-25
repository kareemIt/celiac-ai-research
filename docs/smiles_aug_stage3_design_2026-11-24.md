# Stage 3 design, diagnostic: why did the mixture lose decision stability?

Date: 2026-11-24. Status: **proposed, not approved, nothing launched.**

> ## ⚠ Correction, 2026-11-25 — the "unused confirmation folds" claim in this report is false
>
> Three places in this design — the "Stage 3 is diagnostic, not a promotion stage" paragraph above
> section 0, the prespecified-criteria paragraph in "Step B" ("licenses one new confirmation stage
> on unused seeds 8–12"), and "What this design does not do" ("Seeds 8–12 stay unused and are the
> only folds a future confirmation may use") — state that seeds 8–12 are unused and available as
> confirmation folds.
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


Stage 2 (`docs/smiles_aug_stage2_2026-11-24.md`) found that the budget-neutral 50/50 mixture raises
the decision flip rate on held-out seeds while *improving* rewritten AUROC, and that it is 0.66x as
confident as its control on 5/5 seeds. This stage asks which of those two facts causes the other.

**Stage 3 is diagnostic, not a promotion stage.** No arm can be promoted from it, whatever it finds.
Seeds 3-7 have already served as confirmation folds, so any configuration this stage suggests would
need its own confirmation on seeds 8-12, which are still unused. That rule is fixed here, before any
result exists, because a diagnostic stage run on spent folds is exactly where a prespecified design
quietly turns into exploratory fitting.

## 0. The evidence that already argues against the lead hypothesis

Before costing anything, the honest prior. Stage 2's confidence hypothesis predicts that E2's flip
rate is inflated by molecules sitting near the decision threshold. The existing
`flip_rate_confident_half` metric — flip rate restricted to the more confident half of each arm's
own predictions — is a crude test of exactly that, and it is **also worse for E2** (+0.031, worse on
3/5 seeds). If the deficit were purely a composition effect, that number should have closed.

So the lead hypothesis is already damaged. This matters for how much to spend: step A below is
cheap and would likely finish the argument, and step B is expensive and should not be bought until
step A says it would be informative. The design below is structured as a gate for that reason.

## Step A — confidence-stratified reanalysis plus E2's own epoch curve

### A1. Confidence-stratified flip rate (zero GPU)

**Scientific hypothesis.** E2's higher flip rate is a *composition* effect: it places more molecules
near the decision threshold, and flip rate is mechanically sensitive to threshold proximity. Within
matched confidence strata, E2's per-molecule decision stability is no worse than the control's.

**How it differs from stage 2.** Same predictions, no new inference. Stage 2 compared flip rates
marginally; this conditions on pre-rewrite |log-odds| deciles computed per arm per seed, and
compares arms stratum by stratum. It also reports the stratum *occupancies*, which is the quantity
the composition story actually rests on and which no stage has yet printed.

**Matched controls.** `tg2v2_det20` on the same seeds and molecules — already scored, no new work.

**Expected computational cost.** **Zero GPU.** A few seconds of pandas over
`results/qwen_smiles_invariance_*.csv`.

**Potential confounds.** Deciles are per-arm, so a stratum's molecules differ between arms — the
comparison is of like-confidence *populations*, not of the same molecules. The per-molecule version
(condition on the control's confidence decile, evaluate both arms on that fixed molecule set) is the
stricter test and is what I would prespecify as primary; the per-arm version goes alongside it as
descriptive. Strata hold 5-7 molecules per seed, which is small, so this is pooled across seeds with
per-seed counts shown.

**Prespecified success criteria.** The hypothesis is *supported* if, pooling the five seeds and
conditioning on the control's confidence decile, E2's flip rate is less than or equal to the
control's in at least 7 of 10 deciles. It is *refuted* if E2 is worse in at least 7 of 10. Anything
between is reported as inconclusive, and in that case step B is not worth buying on this evidence
alone.

**Reuses existing checkpoints.** Entirely — it touches no checkpoint at all.

### A2. E2's invariance across its own epochs (0.75 GPU-h)

**Scientific hypothesis.** The mixture's decision stability degrades with training, so stage 2's
late checkpoints (epoch 3 selected on 3/5 seeds) are worse than its early ones, and stage 1's win
was partly a checkpoint accident rather than a configuration property.

**How it differs from stage 2.** Stage 2 scored one checkpoint per seed, the one the frozen
`valid_auroc` rule selected. This scores epochs 1, 2 and 3 for all five seeds — the measurement the
preserved per-epoch adapters were added for, and the thing that could not be done for the pilot.

**Matched controls.** None available at matched epochs (that is step B). Within-arm only: each
seed is its own control across epochs, which is a weaker design and is stated as such.

**Expected computational cost.** 10 additional rescores (epochs 1 and 2; epoch 3 equals the
selected checkpoint for the 3 seeds that selected it, and must be scored for the other 2), at the
measured ~4.5 min each: **~0.75 GPU-h.** No training.

**Potential confounds.** Epoch 3 is the budget ceiling, so a monotone trend cannot be distinguished
from a trend that would continue; and the invariance evaluation uses held-out spellings but the same
molecules at every epoch, so the three points are not independent.

**Prespecified success criteria.** Descriptive, with one directional call fixed now: the hypothesis
is supported if mean flip rate rises monotonically across epochs 1->2->3 on at least 4/5 seeds.
No promotion follows either way.

**Reuses existing checkpoints.** Yes, completely — all 15 E2 adapters exist
(`checkpoints/jev_qlora_smilesaug_E2/seed{3..7}_ep{1,2,3}`, verified present).

## Step B — the matched-epoch comparison, only if step A warrants it

**Scientific hypothesis.** At matched checkpoint epochs, the mixture's representation *is* more
invariant than the canonical control's, and the stage-2 decision-stability loss is attributable to
the checkpoint-selection mismatch (E2 selected epochs 3,2,3,2,3; the control 1,2,2,2,1) rather than
to the configuration.

**How it differs from stage 2.** This is the comparison the user asked to be made possible when the
per-epoch adapters were requested. Stage 2 could not make it, because the control predates that
change and kept only its selected adapter.

**Matched controls.** This step *is* the control, and it needs training: the canonical arm retrained
on seeds 3-7 with per-epoch adapters, under its own tag `smilesaug_A2`.

> **Corrected 2026-11-25, before the run.** This section first named
> `--aug-mode substitute --aug-canonical-p 1.0` as the configuration that "reproduced `tg2v2_det20`
> bit-for-bit on seeds 0-2". That is wrong. The provenance sidecars show stage 1's arm A, and the
> `smilesaug_Acheck` verification run, both trained with `aug_mode: null` -- the plain unaugmented
> path, which is what canonical share 100% means. Substitute mode with `canonical_p = 1.0` has never
> been checked against `det20`, and stage 1 observed that the augmentation path consumes a different
> number of RNG draws, so it may well not reproduce it. The control is therefore trained with
> `aug_mode` unset, the configuration that demonstrably matches `det20` to 0.000000 on seeds 0-2 --
> which is also the only way the integrity gate below can mean what it claims.

> **Built-in integrity gate.** Because that configuration reproduced `det20` exactly on seeds 0-2,
> the retrain must reproduce `det20`'s seeds 3-7 as well: the same selected epochs (1,2,2,2,1) and
> matching test predictions. If it does not, the retrain is not a valid stand-in for the committed
> control and step B is abandoned rather than reinterpreted. This makes an otherwise
> unverifiable retrain checkable, and it is the reason this step is worth buying at all.

**Expected computational cost.** Training 5 seeds with per-epoch adapter writes: **~2.5-3.2 GPU-h**
(stage 2 measured 2,324 s/seed inflated by the throughput anomaly; 1,300 s/seed if it clears).
Rescoring the control at 3 epochs x 5 seeds: **~1.1 GPU-h.** **Total ~3.6-4.3 GPU-h**, and it
reuses step A2's E2 scores rather than re-running them.

**Potential confounds.** Matching on epoch index is not matching on optimization state — equal
epochs do not mean equal loss, and the arms' training losses differ by construction. The comparison
answers "at the same point in the budget" and not "at the same point in learning"; the preserved
`trainloss` tables let a loss-matched comparison be added later at no extra GPU cost.

**Prespecified success criteria.** At matched epochs, pooled over epochs 1-3 and five seeds, the
hypothesis is supported if E2's flip rate is lower than the control's on at least 10 of the 15
(seed, epoch) cells and its Spearman higher on at least 10 of 15. A split verdict is reported as
such. **No criterion here promotes anything** — a supportive result licenses one new confirmation
stage on unused seeds 8-12, nothing more.

**Reuses existing control checkpoints.** No, and that is the entire cost of this step. This is the
one thing stage 2 could not buy for free.

## Recommendation

Run **step A only** (A1 at zero GPU, A2 at ~0.75 GPU-h), then decide. The reasoning is in section 0:
the confident-half metric already points away from the confidence explanation, so the ~4 GPU-h of
step B has a meaningful chance of answering a question whose premise is already weak. Step A either
closes it cheaply or establishes that step B is worth the cost. If step A1 refutes the composition
story and A2 shows no epoch trend, the honest conclusion is that the mixture's decision instability
on these folds is a property of the configuration, stage 2 stands as written, and the line of work
ends there rather than in a fourth stage.

Total if approved as recommended: **~0.75 GPU-h.** Total if step B is later approved as well:
**~4.4-5.1 GPU-h.**

## What this design does not do

- No promotion of arm E or any variant, on any outcome.
- No new configuration tried on seeds 0-7. Seeds 8-12 stay unused and are the only folds a future
  confirmation may use.
- No adjustment to stage 1's or stage 2's criteria, tables or verdicts. Stage 2's negative result is
  preserved as a standalone finding regardless of what stage 3 explains about it.
- No change to the manuscript.
- Nothing pushed.
