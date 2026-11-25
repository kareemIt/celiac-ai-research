# Stage 4 design, proposed: reliability-aware checkpoint selection

Date: 2026-11-25. Status: **not approved, not run, and now closed** — the recommendation in section
9 was accepted on 2026-11-25 and no stage 4, further augmentation work or checkpoint-selection
illustration will be run. The zero-GPU retrospective illustration offered in section 9 was
**declined**; it does not appear in the manuscript.

> **Correction, 2026-11-25 (later the same day), to this document's own two errors.**
>
> - **Section 10 misattributes the false claim.** It says the "seeds 8–12 remain the only unused
>   confirmation folds" sentence appears in "the stage 2, 3-design, step-A and step-B reports" and
>   in `START_HERE.md`, in five places. `docs/smiles_aug_stage2_2026-11-24.md` **does not contain
>   the claim** in any form. It appears in three reports — the stage-3 design (3 places), step A
>   (2 places) and step B (1 place) — plus the stage-4 entry of `START_HERE.md`, which states the
>   audit's finding correctly but repeated this same misattribution. Dated correction blocks were
>   added to the three reports that carry it on 2026-11-25; stage 2 was left alone, since adding a
>   correction there would put a false record into a report that never made the claim.
> - **The dataset is 720 molecules, not 714.** Sections 2 and 3 describe "one 714-molecule set".
>   `tg2.combined("classification", blank_qualifier="exact")` returns **720** rows, which is the
>   corrected `tg2v2` count the rest of the project uses. The overlap table in section 2 is
>   unaffected: recomputing it on 2026-11-25 reproduces every cell exactly — per-seed 30, 37, 11,
>   45, 34 (43%, 56%, 15%, 68%, 47%), union 298 with 142 (48%) reused, pairwise 0–40 with median 3.
>   Only the prose figure was wrong.
>
> Everything else in this document stands. The audit's three findings (§§1–3) were re-verified
> independently from `results/` on 2026-11-25 and all reproduce: 20/20 seeds present in
> `jev_qlora_tg2_tg2v2_det20.csv`, the seeds 8–12 AUROCs and selected epochs as quoted, the
> 0.561–0.955 range, and 1615/1615 identical evaluation spellings across epochs and across arms.

**Recommendation up front: do not run this. Stop experimentation and finalize the manuscript.**
The design below is complete and could be executed, but the audit this design required turned up
two facts that break its preconditions, and a third that makes its central comparison close to
circular. Sections 1-3 are the audit; sections 4-8 are the design as it would have to be built;
section 9 is the recommendation and the zero-GPU alternative.

## 1. Audit: the evaluation spellings are identical across matched checkpoints

Requested check, and the answer is clean. For both arms, the equivalent-SMILES evaluation strings
are **identical across epochs 1, 2 and 3** — same (seed, molecule, variant) index, and
`variant_smiles` equal on **1615/1615 rows** for `smilesaug_E2` and **1615/1615** for
`smilesaug_A2`. They are also identical **across arms** at every epoch (1615/1615 at each).

So spellings were *not* independently redrawn between epochs, and there is no redraw confound in
step B. This holds because every rescore ran `--family random --eval-seed 0` over the same molecule
set, and the generator is seeded. Had they been redrawn, each epoch's invariance would have carried
its own sampling noise and the matched-epoch comparison would have been between different
evaluation sets — worth stating explicitly in the manuscript, since it is a property of how the
rescores were invoked and not of the code.

**On the 15 cells.** They are 5 seeds x 3 epochs over the same molecules and the same spellings, so
the three epochs within a seed share everything except the adapter, and the seeds' test folds
overlap (section 2). They are **not 15 independent observations**, and the counting criteria in
step B were descriptive tallies, not a sample of size 15. Any manuscript sentence about step B must
say so.

## 2. Audit: there are no unused confirmation folds

This is the finding that breaks the design. Throughout stages 1-3, including in my own reports, the
standing claim was that seeds 8-12 were unused and available as confirmation folds. That is wrong.

**The committed control covers seeds 0-19.** `results/jev_qlora_tg2_tg2v2_det20.csv` holds trained,
selected and scored results for all twenty seeds — accuracy, calibration and selected epoch. There
is no seed in 0-19 on which the canonical baseline's test performance is unknown. `tg2v2` covers
0-9 as well.

What *is* genuinely unmeasured on seeds 8-19 is **invariance**: every
`results/qwen_smiles_invariance_*.csv` file covers seeds 0-2 or 3-7 only. So the robustness axis is
fresh there while the accuracy axis is not — a half-used fold, which is the worst case for a
criterion that pairs an accuracy margin against a robustness gain.

**Disclosure.** The instruction was to define the rule before accessing unused confirmation
results. Auditing prior usage required knowing *whether* seeds 8-12 had been used; it did not
require their values, and I printed them anyway — det20's test AUROC on seeds 8-12
(0.842, 0.778, 0.822, 0.674, 0.877), its selected epochs there (2, 3, 2, 3, 1), and the AUROC range
across all twenty seeds (0.561-0.955). That was my own over-broad query, not a necessity of the
audit. It does not tell me how an alternative rule would score, but it does mean I now know the
baseline level on those folds, and a rule I write after seeing it cannot be called fully blind.
Anyone relying on this design should weigh that.

**Fold overlap, independent of the usage problem.** The splits are scaffold splits over one
714-molecule set (`chem.scaffold_split(smiles, seed=seed)`), re-drawn per seed, not a partition.
Test folds therefore overlap:

| | molecules | already in a seeds 0-7 test fold |
|---|---|---|
| seed 8 | 69 | 30 (43%) |
| seed 9 | 66 | 37 (56%) |
| seed 10 | 72 | 11 (15%) |
| seed 11 | 66 | 45 (68%) |
| seed 12 | 72 | 34 (47%) |
| **union 8-12** | **298** | **142 (48%)** |

Pairwise test-fold overlap across all twenty seeds runs 0-40 molecules, median 3. Fresh seeds 20+
are mechanically available, but they draw from the same 714 molecules, so roughly half of any new
test fold would be molecules already used as test data. **No fold structure available in this
project delivers clean independence**, and that is a property of a 714-molecule dataset, not
something a design choice can fix.

## 3. Audit: no validation-fold invariance data exists

A reliability-aware rule must read reliability off validation data. Every invariance file in the
repo is scored on **test**-fold molecules (`--fold test`): for seed 3, 51 of 51 scored molecules are
in the test fold and 0 are in the validation fold. The same holds for every arm and epoch.

So the selection signal the rule needs — flip rate, Spearman, confidence and calibration on
*validation* molecules at each candidate epoch — **does not exist for any run**. It is new
inference, and it is the largest single line in the cost estimate. Nothing about this is a blocker
on its own; it just means "reuse existing artifacts" buys less here than it did in stage 3.

Also: `checkpoints/jev_qlora_tg2v2_det20/` holds 20 directories, one selected checkpoint per seed
and no per-epoch adapters. Any matched-epoch work on seeds 8-19 requires retraining, exactly as
step B did for seeds 3-7.

## 4. The design: hypothesis and rule

**Scientific hypothesis.** A checkpoint-selection rule that reads reliability as well as accuracy
off the validation fold selects checkpoints that are more robust to equivalent-SMILES rewriting
than the frozen `valid_auroc` rule selects, without materially sacrificing test accuracy — for both
the canonical and the augmented arm.

**The rule, fixed here.** For each seed, among the candidate epochs, compute on the **validation
fold only**:

- `v_auroc` — accuracy
- `v_ece` — calibration (the existing ECE in the tg2 table)
- `v_flip` — decision stability under rewriting
- `v_spearman` — rank invariance under rewriting
- `v_conf` — mean |log-odds|, confidence

Select the epoch maximizing

```
score = z(v_auroc) + z(v_spearman) - z(v_flip) - z(v_ece)
```

with `z` the within-seed standardization across that seed's candidate epochs, subject to a hard
**accuracy guard**: an epoch is only eligible if its `v_auroc` is within **0.03** of the best
`v_auroc` among that seed's candidates. Ties break to the earlier epoch.

Two deliberate choices. Confidence enters only through calibration and flip rate rather than as its
own term, because step B showed confidence is itself a function of checkpoint age (E2/control ratio
0.914, 0.640, 0.670 at epochs 1-3) and a raw confidence term would mostly re-encode "pick an early
epoch". And the guard is on validation accuracy, not test, so the rule never reads the outcome it
is judged on. The weights are equal and unfitted; no weight is tuned, here or later.

**This rule is not "pick epoch 1".** It can select any candidate, and the accuracy guard can veto
epoch 1 outright — on seeds where epoch 1's validation AUROC is more than 0.03 below the best, it
is ineligible regardless of how invariant it is. Whether it in fact lands on epoch 1 often is an
outcome to be reported, not an input. Section 6 is honest that this is the design's weakest point.

## 5. Prespecified criteria

Primary comparison: the reliability-aware rule against `valid_auroc`, same seeds, same adapters,
each arm separately.

- **Accuracy margin (must hold).** Mean test AUROC under the new rule is no more than **0.02**
  below the `valid_auroc` rule's, and no individual seed is more than **0.05** below. These are the
  pilot's prespecified margins, reused unchanged rather than re-chosen.
- **Robustness criterion (the test).** Under the new rule, test flip rate is lower **and** Spearman
  is higher than under `valid_auroc`, each on **at least 4 of 5 seeds**, in **both** arms — 4/5 is
  the same support threshold stage 2's confirmation used.
- **Split or partial results are reported as such.** Lower flip rate without higher Spearman, or a
  gain in one arm only, is not success; step B's split verdict is the precedent.
- **Failure is the reported result.** No weight, threshold or guard is adjusted after numbers
  exist, and no second rule is tried on the same folds.

## 6. Confounds, and the one that matters most

1. **The budget is three epochs, so the rule chooses among three points.** Step B established that
   for both arms rank invariance is highest at epoch 1 and declines to epoch 3 (epoch 1 > epoch 3 on
   5/5 seeds, both arms). A rule rewarding invariance therefore has a strong prior pull toward
   epoch 1 by construction, and distinguishing "the rule works" from "epoch 1 is more invariant,
   which we already knew" is close to impossible in a 3-point space. The accuracy guard is what
   stops this being circular, and it is doing a great deal of work for one threshold. **A genuine
   test of the rule needs a longer budget — 6-8 epochs — so that the rule has somewhere to land
   other than the endpoint.** That is a protocol change and roughly doubles the training line.
2. **Half-used folds.** Section 2: on any seed available, the control's accuracy is already
   committed and roughly half the test molecules have served as test data before.
3. **Validation folds are 61-92 molecules.** Flip rate and Spearman estimated on that many
   molecules are noisy, and the rule reads *differences* between epochs in those noisy estimates.
   This is the same small-n problem as step B, now moved inside the selection mechanism where it
   affects which checkpoint is chosen rather than only how it is described.
4. **Two metrics, one rule.** Step B found decision stability and rank invariance moving in
   opposite directions across epochs for the control. A single composite score over quantities that
   genuinely dissociate will sometimes select a checkpoint that is better on one and worse on the
   other, and the equal weights decide which — unfitted, but arbitrary.
5. **Shared evaluation molecules across epochs** (section 1), so the candidates are not independent.
6. **One dataset, one label policy, one model family**, as throughout.

## 7. Retraining or inference only

**Both, and retraining dominates.** Inference alone cannot do it:

- Seeds 8-19 have no per-epoch adapters for the control and no augmented arm at all, so matched-epoch
  selection there requires training both arms with per-epoch adapter writes.
- Validation-fold invariance does not exist for any run (section 3), so even on seeds 3-7 where all
  30 adapters are retained, the selection signal requires new inference.

What *is* reusable: the 30 retained adapters for `smilesaug_E2` and `smilesaug_A2` on seeds 3-7
(rule development, no training), the frozen label policy and fold code, the invariance harness with
its `--epoch` path, and the gate pattern from step B.

## 8. Cost, at measured rates

Measured this project: ~1,280 s/seed to train 3 epochs with per-epoch adapter writes; ~112 s per
rescore (15 rescores in ~28 min).

| line | work | GPU-h |
|---|---|---|
| Rule development: valid-fold invariance, seeds 3-7, 2 arms x 3 epochs | 30 rescores | 0.9 |
| Confirmation: train both arms, 5 fresh seeds, per-epoch adapters | 10 seed-runs | 3.6 |
| Confirmation: valid-fold invariance, 2 arms x 5 seeds x 3 epochs | 30 rescores | 0.9 |
| Confirmation: test-fold invariance at each rule's selection | ~15 rescores | 0.5 |
| **Total, 3-epoch budget** | | **~5.9** |
| If the budget is extended to 6 epochs to make the rule non-trivial (section 6.1) | | **~11-12** |

For comparison, measured: stage 1 ~3.5 GPU-h, stage 2 ~4.0, stage 3 ~2.8 — **~10.3 GPU-h** for the
whole line of work. This single extension is over half of that again, and the 6-epoch version that
would actually test the hypothesis exceeds it.

## 9. Is this a distinct contribution, and the recommendation

**The question is genuinely distinct and genuinely interesting.** "Does reliability-aware
checkpoint selection buy representation robustness cheaply?" is an LLM-reliability question, it is
not what stages 1-3 asked, and step B's finding that *both* arms lose rank invariance with training
is precisely what makes it worth asking — the phenomenon is a property of fine-tuning, not of
augmentation, so a selection-time remedy would apply broadly.

**But it cannot be answered rigorously here, and I recommend stopping.** Four reasons, in order of
weight:

1. **No clean folds exist.** Every seed 0-19 has committed control accuracy; fresh seeds still
   reuse ~half their test molecules. The design's own precondition — "previously unused confirmation
   folds" — cannot be met, and I have additionally seen the seeds 8-12 baseline values (section 2).
2. **The 3-epoch budget makes the comparison near-circular**, and the version that fixes it
   (6-8 epochs) is a protocol change costing ~11-12 GPU-h — a new study, not an extension.
3. **The selection signal is noisier than the effect.** A rule reading flip rate and Spearman
   differences off 61-92 validation molecules, to choose among three checkpoints whose invariance
   differences step B measured at 0.02-0.07 Spearman, is choosing on noise a good fraction of the
   time.
4. **It would open the optimization cycle you asked to close.** A composite score has weights, a
   guard threshold and a candidate set. A failed result invites adjusting any of them, and the only
   defense is a prespecification I have already partially compromised by seeing baseline values.

Stage 3's findings are a good place to stop: the k=4 pilot's negative canonical-accuracy result,
stage 2's failed confirmation, and step B's two positive scientific contributions — that rank
invariance decays with continued fine-tuning for canonical and augmented training alike, and that
decision stability and rank invariance dissociate. Those are reportable as they stand.

**The zero-GPU alternative, if you want the question represented in the manuscript.** Apply the
section-4 rule retrospectively to the 30 existing seeds 3-7 adapters, using *test*-fold invariance
as a stand-in for the validation signal that does not exist, and report what it *would* have
selected — strictly as a worked illustration in the discussion, labelled post-hoc, on spent folds,
with no criterion attached and no claim of support. It costs nothing and shows the reader what such
a rule looks like. It is also easy to misread as a result, so it belongs in the discussion with
that caveat or not at all. I would include it only if you want the extension discussed rather than
merely mentioned as future work.

## 10. What this design preserves

All prior experiments, criteria, reports and negative findings stand unchanged: the k=4 pilot
including its canonical-performance finding, stage 1, stage 2's confirmation failure, step A, step B
and its split verdict. Nothing is promoted, no criterion is revisited, no manuscript conclusion is
rewritten here, and nothing is pushed.

One correction this audit forces into the record: the standing claim in `START_HERE.md` and in the
stage 2, 3-design, step-A and step-B reports that "seeds 8-12 remain the only unused confirmation
folds" is **false** — the control has committed results on all twenty seeds. The reports' verdicts
do not depend on it, but the sentence appears in five places and should be corrected rather than
left to mislead whoever reads next.
