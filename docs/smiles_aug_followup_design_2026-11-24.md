# Follow-up to the k=4 SMILES-augmentation pilot: design proposal

**Written 2026-11-24, after the pilot in `docs/smiles_aug_pilot_2026-11-24.md`. Nothing here has
been run. No training has been launched. This document is for approval.**

The k=4 pilot stands as a completed, standalone result, including its negative canonical finding.
Nothing in it is revised by this proposal. Three sentences of it were weakened today, where it
claimed additional exposure had been *ruled out*; it now claims only that exposure is not
*sufficient*, and states the two gaps (no matched-epoch invariance, unmatched realized exposure on
seed 0). That is a wording correction to an overclaim, not a change to any result.

---

## 1. Scientific review of what the pilot established

**Settled, and not worth spending more GPU time on.**

1. The invariance weakness is real and large: 25.8% decision flips, Spearman 0.548 on the canonical
   arm. 3/3 seeds, large effects.
2. Re-spelling the training molecules fixes it: 8.1% flips, Spearman 0.912, 3/3 seeds on every
   invariance metric. The effect is not timidity — arm C is *more* confident than arm A
   (mean |log-odds| 3.58 vs 2.34) and its flip rate among confident molecules is 0.2% vs 25.0%.
3. Repetition without re-spelling, at matched per-epoch exposure, does nothing for invariance
   (−0.1 points of flip rate). So extra exposure is not *sufficient*. It is not fully excluded as a
   contributing factor, because invariance could only be measured at the selected checkpoint.
4. The canonical cost is real and consistent: −0.100 AUROC against A and −0.136 against B, 0/3
   seeds favourable, negative at every matched epoch. Not a checkpoint-selection artefact.

**Open, and where the information actually is.**

The pilot tested exactly one augmentation policy: k=4, every training molecule, variants
**supplementing** the canonical spelling, which multiplies per-epoch exposure 4.9×. Two things
changed at once between arm A and arm C:

* **canonical share** fell from 100% of training items to 20%;
* **exposure** rose 4.9× per epoch.

Arm B isolated exposure and found it inert for invariance. **Nothing has isolated canonical share**,
and that is the variable the canonical-accuracy cost is most likely attached to. The pilot's own
most interesting finding points the same way: arm A scores 0.884 on canonical strings and 0.711 on
re-spellings of the same held-out molecules, so a large part of canonical AUROC *is* a
canonical-spelling regularity. An arm that sees less canonical input should be expected to score
lower on a canonical-only metric — which means the trade-off may be a dose-response curve with a
usable interior point, not a wall.

**That reframes the follow-up.** The question is not "does augmentation work" (it does, for
invariance) nor "how much does k=4 cost" (−0.10, established). It is: **at fixed training budget,
what is the shape of the curve between canonical share and the invariance/accuracy trade-off?**
A fixed-budget design answers that, costs about a twelfth of the 20-seed expansion, and removes the
exposure confound by construction rather than by control arm.

---

## 2. The budget-neutral idea, and why arm A is already the control

Arm A's budget per seed, measured: **582.7 items/epoch, 73 optimizer steps/epoch, ~98,580 prompt
tokens/epoch, 3 epochs, ~1,010 s/seed**.

An arm that shows each training molecule **exactly once per epoch** but chooses *which spelling* it
shows has that identical budget: same items, same optimizer steps, same gradient-update count,
token count differing only by how a re-spelled string tokenizes (−0.3% in the pilot). Variants
**substitute** rather than supplement.

Three consequences, all of which matter more than they sound:

1. **Arm A is the exact matched control, and it already exists** — 20 seeds of metrics in
   `results/jev_qlora_tg2_tg2v2_det20.csv` and all 20 LoRA adapters in
   `checkpoints/jev_qlora_tg2v2_det20/` (3.3 GB, verified present). Its invariance can be measured
   on any seed by **inference only**, ~1 minute per seed. No control arm needs training. This is
   where most of the saving comes from.
2. **No exposure confound to control for.** There is no 4.9× to explain away, so no arm B is needed.
3. **Canonical share becomes a dial** we can set to 100% (A), 50%, 20% or 0% at constant cost.

---

## 3. The proposed arms

Naming continues the pilot's letters. All use the existing deterministic `rooted_variants` family
for training and the seeded `random_variants` family for evaluation — unchanged, so the
training/evaluation generator separation that makes the invariance number meaningful is preserved.

### Arm D — stochastic substitution, uniform (canonical share ~20%)

Each epoch, each training molecule appears **once**; its spelling is drawn uniformly from
{canonical} ∪ `rooted_variants(k=4)`, i.e. 5 candidates, redrawn every epoch from a generator
seeded by `(seed, epoch)`.

* **Hypothesis.** Invariance comes from the model meeting representational variation *across the
  dataset and across epochs*, not from meeting 5 spellings of the same molecule inside one epoch.
  If so, D recovers most of arm C's invariance gain at arm A's exact budget.
* **Difference from the k=4 experiment.** C supplements (5 items per molecule per epoch, 4.9×
  budget); D substitutes (1 item per molecule per epoch, 1.0× budget). D also varies the spelling
  *between* epochs, which C does not — C's item list is fixed for all three epochs.
* **Matched control.** Arm A, exactly: same items, same optimizer steps, same molecules, same folds.
  Already trained on 20 seeds; adapters on disk.
* **Expected cost.** ~1,010 s/seed = **0.28 GPU-hours per seed**.
* **Confounds.** (i) D changes canonical share *and* introduces cross-epoch variation at once;
  arms E and G separate the share axis, nothing here separates the cross-epoch axis — I am naming
  that rather than claiming it away. (ii) Token exposure differs from A by a fraction of a percent
  (non-canonical strings tokenize differently); must be reported, not hidden. (iii) A small number
  of molecules are too small to yield any variant and are shown canonical regardless — the policy
  record already counts these.
* **Reuses existing checkpoints.** Yes — arm A entirely, on all 20 seeds.

### Arm E — canonical-heavy mixture, p = 0.5 (canonical share 50%)

Identical to D except the draw: canonical with prespecified probability **p = 0.5**, otherwise a
uniformly chosen variant.

* **Hypothesis.** The canonical cost is driven by canonical *under-exposure*, while the invariance
  gain saturates well below full replacement. If both hold, there is an interior point that keeps
  most of the robustness at a fraction of the accuracy cost.
* **Difference from the k=4 experiment.** Budget 1.0× instead of 4.9×, and canonical share 50%
  instead of 20%.
* **Matched control.** Arm A. Together, A/E/D/G give **four points on the canonical-share axis at
  constant budget** — 100%, 50%, 20%, 0%. The dose-response curve is the scientific object; no
  single arm is.
* **Expected cost.** **0.28 GPU-hours per seed.**
* **Confounds.** p = 0.5 is fixed in advance and is *not* to be swept against these test folds —
  that would be tuning on test. If a sweep is ever wanted it must run on seeds the sweep has not
  seen. Also, at p = 0.5 over 3 epochs about an eighth of molecules never meet a variant at all;
  that per-molecule coverage must be recorded in the policy file and reported.
* **Reuses existing checkpoints.** Yes — arm A entirely.

### Arm G — variant-only substitution (canonical share 0%)

Identical to D except that the canonical spelling is **never** shown; every item every epoch is a
re-spelling.

* **Hypothesis.** This separates "the model has met varied spellings" from "the model has been
  denied the canonical regularities". If G is as invariant as D and no worse on canonical AUROC,
  the mechanism is suppression of the canonical shortcut. If G is markedly worse on canonical
  AUROC than D, canonical exposure is itself what the canonical metric rewards, and the trade-off
  is a genuine dose-response rather than an incidental cost.
* **Difference from the k=4 experiment.** C always included the canonical spelling; G never does.
  It is the only arm that tests the pilot's §9.1 finding — that arm A's headline number is
  substantially a canonical-spelling bonus — directly.
* **Matched control.** Arm A.
* **Expected cost.** **0.28 GPU-hours per seed.**
* **Confounds.** Train/test representation mismatch is total by construction, so G is *expected*
  to be the worst arm on canonical AUROC. **G is a mechanism probe, not a candidate configuration**
  — its failing the canonical criterion is information, not an intervention failure, and must not
  be reported as one.
* **Reuses existing checkpoints.** Yes — arm A entirely.

### Arm F — k=1 supplement (deferred, not recommended for stage 1)

Canonical + exactly one variant per molecule: ~1,166 items/epoch, ~146 optimizer steps/epoch, 2.0×
budget, canonical share 50%.

* **Hypothesis.** The canonical cost scales with k, and k=1 keeps most of the invariance gain.
* **Difference from the k=4 experiment.** Only k (4 → 1). Same supplement structure.
* **Matched control.** Needs **its own** k=1 repeat arm, because the budget is no longer A's. Two
  arms, not one — that is why it is deferred.
* **Expected cost.** ~2,020 s/seed per arm → **1.12 GPU-hours per seed for the pair**, four times
  arm E for a weaker question.
* **Confounds.** The exposure confound returns in full. And note arm E already realises the same
  50/50 canonical/variant ratio at half the budget with a control that exists — so F mostly asks
  whether it is the *ratio* or the *budget* that matters, which is only worth asking once the ratio
  axis has been measured.
* **Reuses existing checkpoints.** Arm A as a reference point only, not as its matched control.

### Arm H — canonical-first curriculum (deferred, with reasons)

Epoch 1 canonical only, epochs 2–3 mixed at p = 0.5. Budget-neutral.

* **Hypothesis.** Learn the chemistry from the clean representation first, then make it robust —
  standard curriculum logic, predicting A-like accuracy with E-like invariance.
* **Is it scientifically justified?** Yes, but it is the weakest of the five right now, for three
  reasons worth stating plainly rather than discovering afterwards:
  1. **It can be degenerate.** The frozen `valid_auroc` rule may select epoch 1, at which point the
     arm *is* arm A and the run has tested nothing. In the pilot the rule chose epoch 1 on 4 of 9
     seed-arms.
  2. **It confounds representation policy with training position.** A difference against arm E
     cannot be attributed to the curriculum rather than to where in training the mixing happened.
  3. **It buys two informative epochs for three epochs of compute**, since its epoch-1 adapter is
     by construction arm A's.
* **Recommendation.** Defer until D/E/G say whether canonical share is the lever at all. If it is,
  the curriculum is the natural next move, and the per-epoch adapters saved by then (section 6)
  make it interpretable instead of a single number.
* **Expected cost.** 0.28 GPU-hours per seed.
* **Reuses existing checkpoints.** Arm A, and literally its epoch-1 adapter once intermediates are
  being saved.

---

## 4. Prespecified success criteria

**Fixed now, before any run.** Seeds 0–2 are *development* evidence: their test folds have already
informed this design, so they cannot also confirm it.

**Stage 1, development (seeds 0–2).** An arm is promoted to confirmation if and only if, paired by
seed against arm A on the same folds:

| # | criterion | threshold |
|---|---|---|
| 1 | decision flip rate | < 12% mean, **and** lower than arm A on 3/3 seeds |
| 2 | Spearman, canonical vs rewritten | > 0.85 mean, **and** higher than arm A on 3/3 seeds |
| 3 | canonical AUROC vs arm A | mean paired Δ ≥ **−0.03**, and no seed worse than **−0.05** |
| 4 | invariance is not timidity | mean abs log-odds ≥ 0.75 × arm A's, **and** flip rate among the arm's own confident half below arm A's on 3/3 seeds |

Where the numbers come from, so they cannot be adjusted later:

* **12% / 0.85** are relaxed from the pilot's 10% / 0.90 by exactly one notch, because a
  budget-neutral arm has a fifth of arm C's re-spelling exposure and is not expected to match it.
  Relaxing them *now*, before any result, is prespecification; relaxing them after seeing a 10.5%
  would not be.
* **−0.03** is the margin the pilot's criterion 4 left undefined. The committed arm's own 20-seed
  mean has a standard error of **0.023** (sd 0.103, n = 20), so a loss much smaller than that is at
  the edge of what this project can resolve at all, while −0.03 is under a third of arm C's −0.100.
* **Criterion 4** exists because the pilot showed how easily an invariance gain can be bought by
  hedging, and the test that caught it (confident-half flip rate) is cheap to repeat.

**Arm G is exempt from criterion 3** and cannot be promoted. It is a mechanism probe; it is run to
locate the end of the dose-response curve, and it is reported with its canonical cost whatever that
turns out to be.

**Stage 2, confirmation (seeds 3–7, five folds never used to evaluate any augmentation arm).**
The single promoted arm must:

* reproduce the sign on flip rate and Spearman against arm A on **≥ 4/5 seeds**;
* keep mean paired canonical ΔAUROC ≥ **−0.03**, with ≥ 3/5 seeds no worse than −0.05.

**If confirmation fails, that is the reported result.** No further configuration is tried on seeds
3–7, and no criterion is adjusted. If two arms qualify at stage 1, the one promoted is the one with
the smaller canonical loss — stated now, so it is a rule and not a choice made while looking at
invariance numbers.

**On confirmation folds, honestly.** Seeds 3–7's test folds are not virgin: arm A's canonical
numbers on them are committed (mean AUROC 0.834, range 0.669–0.955 — a wider spread than seeds
0–2's, which is better for confirmation). What is untouched is that **no augmentation arm of any
kind has ever been evaluated on them**, so they are genuinely independent for every contrast this
proposal makes. That is the strongest confirmation available without new data, and it should be
described as that rather than as a held-out test set.

---

## 5. Cost

Measured per-seed costs, from the pilot and from `det20`'s recorded `train_s` (~1,010 s/seed).

| stage | what runs | seeds | GPU-hours |
|---|---|---|---|
| 1 | arms D, E, G (3 arms × 0.28 h) | 0–2 | 2.52 |
| 1 | invariance rescore, 3 arms × 3 seeds | 0–2 | 0.15 |
| 1 | arm A invariance — **already measured** | 0–2 | 0 |
| **stage 1 total** | | | **≈ 2.7** |
| 2 | the one promoted arm | 3–7 | 1.40 |
| 2 | its invariance rescore | 3–7 | 0.08 |
| 2 | arm A invariance rescore, inference only from existing det20 adapters | 3–7 | 0.08 |
| **stage 2 total** | | | **≈ 1.6** |
| **both stages** | | | **≈ 4.3 GPU-hours** |

For comparison: the 20-seed k=4 expansion I recommended against is **≈ 50 GPU-hours**, and
retraining all three pilot arms at 20 seeds is **≈ 64**. Stage 1 alone is **about 5% of the
expansion's cost** and answers a question the expansion cannot.

Deferred, for reference: arm F's pair ≈ 3.4 h on three seeds; arm H ≈ 0.85 h on three seeds.

Disk: per-epoch adapters (section 6) at ~170 MB each → 3 arms × 3 seeds × 3 epochs ≈ **4.6 GB** for
stage 1, ≈ 2.6 GB for stage 2. 303 GB free on C:.

---

## 6. Required instrumentation changes (your explicit request)

These are additive and must be made **before** stage 1 runs, because their whole purpose is to make
the next experiment interpretable in ways the pilot was not.

1. **Preserve per-epoch adapters.** `run_jev_qlora.py` already holds a CPU copy of every epoch's
   trainable parameters in `cand` when `select == valid_auroc`; the change is to write each to
   `checkpoints/jev_qlora_{tag}/seed{s}_ep{e}` instead of discarding all but the selected one. This
   makes **matched-epoch invariance** measurable — the single largest gap in the pilot, and the
   reason exposure cannot currently be fully excluded.
2. **Persist training losses.** `train_epoch` returns per-example losses and line 293 discards the
   return value. Capture it to `results/jev_qlora_trainloss_{tag}.csv` (seed, epoch, item, loss) —
   ~1,750 rows per seed, trivially small — so the train/validation gap and the actual learning
   dynamics become visible instead of inferred from validation curves.
3. **New policies in `build_arm_items`.** `substitute` (D), `mixture` with `--aug-canonical-p` (E),
   `variantonly` (G), `curriculum` (H, deferred). These need the spelling choice to be made **per
   epoch**, which the current code cannot do: items are built once per seed, outside the epoch loop.
   The smallest change is to build the full variant prompt table once (arm C already proves that
   fits in memory) and have `train_epoch` draw from it per epoch using the existing `rng`.
4. **Re-run the arm-A reproduction check after these changes.** Max abs diff against the committed
   `det20` arm must stay at **0.00e+00** on AUROC, AUPRC, Brier and selected epoch. That check is
   what licenses everything else; changes 1–3 are additive and should not perturb the RNG stream,
   and this is how we find out whether that is true rather than assume it.
5. **Extend `check_smiles_aug_arms.py`** with the checks this design depends on: items/epoch and
   optimizer steps/epoch equal arm A's exactly for every budget-neutral arm; realised canonical
   share per epoch matches the declared p; per-molecule variant coverage recorded; variants still
   provably disjoint from every held-out molecule.

---

## 7. What this proposal deliberately does not do

* **It does not expand k=4 to 20 seeds.** That decision stands as made.
* **It does not retune anything against the pilot's test results.** Every threshold in section 4 is
  fixed above, before the first run, and the confirmation seeds are named before anyone can know
  whether they flatter the result.
* **It does not touch the pilot's artifacts.** Arms A/B/C, their adapters, predictions, policy
  records and the report remain exactly as committed. New arms write new tags.
* **It does not revise the manuscript.** The §9.1 finding — that arm A's canonical AUROC is
  substantially a canonical-spelling bonus — stays flagged and unacted-on until you have reviewed
  it. Arm G is the experiment that would tell us how much of it is mechanism rather than artefact.
* **It launches nothing.** No training starts without your approval.

---

## 8. Recommendation

**Run stage 1: arms D, E and G on seeds 0–2, with the instrumentation changes first. ≈ 2.7
GPU-hours.**

The reason to prefer it over every alternative on the list is that it is the only option where the
matched control already exists, so the entire budget buys new information rather than re-buying a
baseline. It replaces the pilot's single point with a four-point curve on the one variable the pilot
confounded, it removes the exposure confound by construction instead of by control arm, and it costs
about one twentieth of the expansion. If the curve has an interior point — arm E keeping most of the
move from 25.8% to 8.1% flips at under 0.03 canonical AUROC — that is a deployable configuration and
a genuine result about LLM representation invariance. If the curve is monotone, with invariance and
canonical accuracy trading off all the way along, then the cost **is** intrinsic to augmentation, we
will know it for 2.7 GPU-hours, and the honest conclusion is that this family of interventions
cannot have both.

Either outcome is publishable, and either outcome is reached for less than a third of a single
20-seed arm.
