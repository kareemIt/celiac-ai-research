# Ordinal potency objective: pre-training checks, and the staged pilot

Kareem Itani · 2026-11-16b · reproduce with
`python scripts/rescore_option_order.py`, `python scripts/analyse_qwen_errors.py`,
`python scripts/run_jev_ordinal.py --arms B,C,D --seeds 0,1,2,3`,
`python scripts/analyse_ordinal_pilot.py`

Companion to [`qwen_diagnostic_2026-11-16.md`](qwen_diagnostic_2026-11-16.md), which this document
**corrects in four places**. Nothing in `results/` was overwritten; nothing in the diagnostic's
tables was altered. No dataset label, split definition or baseline implementation was changed.

---

## Summary of the pre-training stage

Five checks were required before any GPU time. All five are done, and **two of them went against
the plan**:

| # | check | outcome |
|---|---|---|
| 1 | option-order asymmetry, from saved adapters | **null — fine-tuning removes the position bias. §8c retired, and P2 gets cheaper.** |
| 2 | ordinal labels, incl. the 57 censored negatives | verified; the bound justifies bottom-level placement on every seed |
| 3 | does the objective respect the level ordering | it did not — a plain 5-way cross-entropy is ordering-blind. **Fixed before training**, with a test |
| 4 | arm parity (molecules, splits, evaluation, budget) | enforced in code, with tests. **One latent unfairness found and fixed: the bin edges had to be anchored at the threshold** |
| 5 | unadjusted vs Holm-adjusted significance | **after Holm, essentially nothing in the diagnostic is significant. P1's motivating deficit does not survive.** |

**The honest consequence of #5: the measured deficit that made P1 the top-ranked proposal is not
statistically established.** The mechanistic argument for ordinal training survives untouched — a
binary objective provably cannot represent potency ordering, which is a fact about the objective,
not a measurement — but the pilot is now an exploratory test of a mechanism, not the repair of a
demonstrated fault. That distinction is carried through the rest of this document.

---

## 1. The option-order asymmetry is resolved, and it is a null

`scripts/rescore_option_order.py` reloads each of the ten saved adapters in
`checkpoints/jev_qlora_tg2v2/` and scores every valid and test molecule under **each option order
separately**. This is a rescore of saved weights: **no retraining, and no adapter was modified.**

**The check that makes it meaningful first.** The mean of the two per-order log-odds is exactly what
the original run stored, so the reload must reproduce `results/jev_qlora_preds_tg2v2.csv`. It does,
to **max |diff| 0.0000 on all 20 (seed, fold) pairs**. The script asserts this and refuses to write
output otherwise, because a rescore that describes a different model is worse than no rescore.

> **What this check does and does not establish — added 2026-11-18.** It is valid, and it is *not*
> evidence that the Qwen run is reproducible. The two are different operations and only one of them
> is deterministic:
>
> - **Reloading a saved adapter and re-scoring** is inference, which
>   [`reproducibility.md`](reproducibility.md) Stage 1 showed is bit-exact with no flags set at all.
>   That is why this check returns 0.0000, and it would return 0.0000 however the adapter was
>   trained.
> - **Re-training** is not. The run that produced those adapters was made without
>   `--deterministic`, so it cannot be reproduced: a deterministic re-run of seed 0 matches the base
>   model exactly and then diverges, selecting a different epoch and moving test AUROC by 0.028
>   ([`qwen_20_seed_feasibility_2026-11-17.md`](qwen_20_seed_feasibility_2026-11-17.md) §1).
>
> So the adapters in `checkpoints/jev_qlora_tg2v2/` are the *only* copy of this model — they are
> preserved, and they could not be regenerated if lost. Every rescore built on them, including this
> document's, describes that one draw.

Test folds, 638 molecules over 10 seeds (`results/qwen_diag_order_asymmetry.csv`):

| quantity | value |
|---|---|
| AUROC, "potent" listed **first** | 0.841 |
| AUROC, "potent" listed **second** | 0.844 |
| paired difference | −0.003, Wilcoxon **p = 0.922** |
| between-order Spearman, per seed | **0.948 – 0.992** |
| decisions that flip between orders | **3.7%** (0.0% – 15.3% by seed) |
| AUROC bought by order-averaging, vs the better single order | **−0.007** |

**Fine-tuning removes the position bias the base model had.** The zero-shot probe was badly
affected — [`jev_probe.md`](jev_probe.md) measured AUROC moving from 0.60 to 0.73 depending on which
option was listed first, so order-averaging was load-bearing there. After QLoRA it is not: the two
orders agree at Spearman ≥ 0.95 and rank identically within noise.

Three consequences, all of which save work:

1. **§8c of the diagnostic is retired.** The train/eval asymmetry — training on one random order,
   evaluating on the average — is real in the code and immaterial in effect. It does not need
   fixing and is not a candidate explanation for anything.
2. **P2's order-symmetrization component is withdrawn.** It would have doubled that arm's training
   cost to fix a problem that does not exist. P2's budget drops from ≈ 15–18 GPU-hours to ≈ 8–9.
3. **The pilot deliberately keeps the asymmetry identical across arms** rather than fixing it, so
   an arm difference cannot be confounded with a readout change.

The −0.007 figure deserves a note: it compares order-averaging against whichever single order turned
out better *on the test fold*, which is test-set tuning and so optimistic by construction. Averaging
is therefore free, and it stays.

One caveat kept rather than smoothed over: seed 7 flips 15.3% of its decisions, and the per-seed
mean log-odds shift ranges −1.62 to +1.17. Individual folds do carry position bias. It just does not
reach the ranking.

---

## 2. The ordinal labels, and the 57 censored negatives

`src/data/ordinal.py` is the single definition of the levels, so arms B, C and D cannot drift apart.
`tests/test_ordinal.py` pins everything below.

**The 57 molecules with no measured pIC50.** They are the confirmed negatives
`tg2.classification` admits from a censored ">X µM" record, and all 57 carry label 0. They cannot
simply be dropped: arm A trains on all 720, so an arm B trained on the 663 measured molecules would
differ from it **in training data as well as objective** — 7.9% fewer molecules, all of one class —
and no difference between the arms would be attributable.

They are placed in the bottom level, and the placement is *derived, not assumed*. A ">X µM" record
puts an **upper bound** on potency: pIC50 < 6 − log₁₀(X). Measured against the first bin edge:

| | value |
|---|---|
| censored molecules | 57 (all label 0) |
| their implied pIC50 **ceiling**, PubChem side (bounds 10–2000 µM) | ≤ 5.00 |
| their implied pIC50 ceiling, ChEMBL side | 3.60 – 5.00 |
| first bin edge, across the ten seeds | 5.30 – 5.49 |

Every ceiling is below every first edge, so **each of the 57 provably belongs in the bottom level.**
`ordinal.levels` raises rather than guessing if that ever stops holding, and a test fabricates a
">1.26 µM" bound (ceiling 5.9, uninformative about which inactive level applies) to confirm it
raises. A note is recorded in the module: at K = 10 the bottom edge may rise above 5.0 and the
placement stops being free.

---

## 3. The objective had to be made ordering-aware — it was not, by default

**This check found a real defect in the plan.** The Phase 3 design said "train the same tree loss
over 5 digit logits instead of 2". That is a 5-way cross-entropy on a one-hot target, and it treats
the five levels as **five unrelated names**: predicting level 1 when the answer is 2 is penalised
exactly as much as predicting level 5. The ordering — the entire content of the intervention — would
have been discarded, and arm B would have differed from arm D only by label noise.

The fix is in the target, not the architecture, so the Jev option-logit readout is untouched.
`ordinal.soft_targets` puts mass ∝ exp(−|j − gold| / τ) on level j, so a near miss is scored as a
near miss. τ → 0 recovers the ordering-blind one-hot, which is what makes τ the knob the controls
are defined against.

The property is tested directly, and the test is constructed so it can only pass for an
order-respecting loss: two predictions carrying **identical mass on the gold level** (0.40) differ
only in whether the remaining mass sits adjacent to it or two levels away. The ordering-blind loss
is provably unable to tell them apart (equal to within floating point); the ordered loss must prefer
the near miss. Both assertions are checked.

Readout side, also ordering-aware: `expected_level` is Jev's Score output — the probability-weighted
level — and `binary_score` is the mass at or above the threshold.

---

## 4. Arm parity, and a second latent unfairness found and fixed

Arms must differ **only** in the training target. Two threats were found.

### 4.1 The bin edges had to be anchored at the binary threshold

Plain quantile edges put the 40th percentile at pIC50 5.98 — close to the 1 µM threshold (pIC50 6.0)
but not on it. A level therefore **straddled the label boundary** and held molecules of both binary
classes, so thresholding the ordinal readout could not reproduce the binary label. Measured over the
ten seeds, agreement was **0.92 – 1.00**.

That is a structural handicap on the binary endpoint that arm A does not carry: arm B's accuracy
would have been capped below 1.0 by the binning alone, and a null result would have been
uninterpretable. `ordinal.edges` now pins one interior edge to pIC50 6.0 and takes the remaining
edges as quantiles *within* each side (2 levels below the threshold, 3 above). Agreement is
**1.0000 on every seed by construction**, verified by a test, and the levels are a strict refinement
of the binary label rather than a re-cut of it.

Level sizes stay well balanced across the ten seeds: 190–219 / 129–158 / 111–128 / 111–137 /
120–134.

### 4.2 No leakage from the evaluation folds into the training target

Edges are fit on training molecules only. A test perturbs a held-out molecule's pIC50 to 9.9 and
asserts the edges do not move.

### 4.3 Parity of molecules, splits, evaluation and budget

| dimension | how parity is obtained |
|---|---|
| molecules | all 720, every arm (this is what §2 buys) |
| splits | `chem.scaffold_split`, the same seeds arm A used; asserted identical at load time |
| evaluation target | the **untouched** binary label `y` and the true level; arm C permutes levels on the **training fold only**, asserted to leave valid/test identical |
| arm C's histogram | permutation preserves the level histogram exactly, so only the molecule↔potency pairing is destroyed — asserted |
| epochs / LoRA / lr / accumulation | identical to arm A: 3 epochs, r = 16, α = 32, lr 1e-4, accumulation 8 |
| epoch selection | **arm A's rule unchanged** (best valid *binary* Brier), so the rule is not a variable |
| passes per molecule | one forward and one backward per training molecule per epoch, every arm; option count does not change it (the loss reads K logits at one position) |

Budget parity is by construction rather than assertion, but it is also **measured**: per-arm
wall-clock is written to `results/jev_ordinal_<arm>.csv`. One honest asymmetry remains — the
5-option prompt is longer than the 2-option prompt, so each forward pass costs slightly more. Arm A
took 819 s/seed; the ordinal arms take more, and the measured figures are reported with the results.
This is inherent to having five options, not a budget advantage: no arm gets more gradient steps.

A deliberate choice recorded here: §8b of the diagnostic showed arm A's valid-Brier epoch rule is
probably suboptimal, beaten even by taking the last epoch. **It was not changed**, because changing
the baseline's selection rule mid-comparison would confound the objective with the rule. Instead
every epoch's predictions are written for all arms, so any rule can be re-derived later with no GPU
— exactly as arm A's epoch file already allows.

---

## 5. Unadjusted versus Holm-adjusted significance — the correction that matters most

Every paired table in the diagnostic compares Qwen against **ten baselines simultaneously**, and
every p-value quoted there is unadjusted. `analyse_qwen_errors.holm` now adjusts each family
(Holm–Bonferroni: uniformly more powerful than Bonferroni and assuming no independence, which
matters because the baselines share folds and their errors correlate up to φ = 0.75). The
implementation is pinned against hand-computed values in `tests/test_qwen_diag.py`.

### 5.1 Standing (diagnostic §1)

| comparison | ΔAUROC | 95% CI | p | **p_Holm** |
|---|---|---|---|---|
| Qwen − XGBoost | −0.038 | [−0.073, −0.008] | 0.037 | **0.334** |
| Qwen − logreg | −0.026 | [−0.064, +0.007] | 0.275 | 1.000 |
| Qwen − chemberta_ft | −0.014 | [−0.045, +0.014] | 0.557 | 1.000 |
| Qwen − rf | −0.010 | [−0.043, +0.020] | 0.625 | 1.000 |
| Qwen − Chemprop | +0.113 | [+0.064, +0.170] | 0.002 | **0.020** |

**No baseline is significantly ahead of Qwen on the corrected 720-molecule set.** The diagnostic's
"exactly one baseline is significantly ahead of it: XGBoost" is an artefact of ten unadjusted tests.
Only Chemprop — significantly *behind* — survives adjustment. The corrected headline is that **Qwen
is statistically indistinguishable from nine of the ten baselines**, which is a weaker claim and
runs in Qwen's favour.

### 5.2 Near-threshold pairs (diagnostic §4) — and this one undercuts P1

Two separate errors.

**"Below chance" was asserted, never tested.** As a single prespecified one-sample hypothesis
(`results/qwen_diag_below_chance.csv`):

| model | near-threshold accuracy | seeds below 0.5 | p vs 0.5 (Wilcoxon) | per-seed range |
|---|---|---|---|---|
| qwen_qlora | 0.388 | 6 / 9 | **0.301** | **0.000 – 0.919** |
| rf | 0.409 | 5 / 9 | 0.477 | 0.000 – 0.742 |
| xgb | 0.542 | 3 / 9 | 0.652 | 0.000 – 0.871 |

**Qwen's 0.388 is not significantly below chance.** A seed scores only ~45 pair-scorings, and the
per-seed estimates run from 0.000 to 0.919 — the quantity is near-degenerate at this fold size.

**The XGBoost comparison does not survive multiplicity**: p = 0.031 → **p_Holm = 0.312**. It would
stand as a single test had XGBoost been prespecified as the sole comparator. It was not, in an
exploratory survey of ten. It **is** prespecified for the pilot, which is the legitimate way to use
it.

What does survive, descriptively: XGBoost's *cliff*-pair accuracy is above chance (p = 0.039) and
Qwen's is not (p = 0.312). A contrast worth keeping; not a significant difference between the two.

### 5.3 Selective prediction (diagnostic §6)

At 20% coverage, only Chemprop survives (p_Holm = 0.020); the other nine land at p_Holm ≈ 0.28.
The **ordering** is unaffected — Qwen is still lowest of eleven at 2.1% error — and so is the
dissociation from its poor Brier score. But §6 is now **hypothesis**, which is close to what it
already said: it conceded the advantage was unestablished against the strongest baselines, and
adjustment extends that to all of them.

### 5.4 What survives Holm adjustment, in total

1. Qwen beats Chemprop on AUROC and on selective error.
2. The publication class-prior mechanism (diagnostic §3): ρ = −0.876 / +0.781 for Qwen,
   p = 0.0004 / 0.0046. **These are single tests per model, not a ten-way family**, and they are far
   from the adjustment boundary. This remains the diagnostic's strongest finding.
3. The error-concordance measurement (§5, φ = 0.751) and the two unmeasurable strata (§7.1) are
   descriptive, not significance claims, and are unaffected.
4. Qwen is hurt by the corrected molecules in the same direction as the baselines (§7.2).

**Everything else in the diagnostic is directional.** The project's central finding — that the
evaluation protocol decides the conclusion more often than the model does — applies to the
diagnostic itself.

---

## 6. What the pilot can and cannot establish

Arms B, C and D on seeds 0–3 (prespecified as the first four, not chosen). Arm A is the committed
run, not retrained.

With 4 paired seeds the minimum detectable paired difference is roughly **0.117 AUROC** — about
three times the gap between Qwen and the best baseline. **A four-seed pilot cannot establish that
the ordinal objective helps, and it will not be reported as if it could.** Its legitimate purposes:

1. **Feasibility** — does the ordinal objective train at all, and does the readout behave?
2. **Control behaviour** — do arms C and D fall where the design predicts? If arm C matches arm B,
   P1 is withdrawn regardless of how B compares to A.
3. **Effect-size and variance estimation** — the paired SD per endpoint, which is what sets the
   seed count a real experiment would need. `analyse_ordinal_pilot.py` prints `mde_at_n` and
   `mde_at_20` beside every difference so a null cannot be misread as evidence of no effect.
4. **Catastrophic-regression detection** — a large drop is detectable even at n = 4, and would stop
   the line of work cheaply.

Decision rule, fixed before the results were read: **expansion to seeds 0–19 is recommended only if
arm B's point estimate exceeds arm A by more than the n = 20 MDE on at least one prespecified
endpoint, and arm C does not match arm B.** Otherwise the recommendation is to stop and document the
negative result.

## 7. Prespecification for the overnight follow-ups (written before any arm comparison)

Authorised 2026-11-17. Recorded here *before* `analyse_ordinal_pilot.py` was run, so that the
choices below cannot have been made to suit a result.

**5-epoch diagnostic — seeds 1 and 2.** Arm B's selected epoch at the 3-epoch budget was 2, 3, 3, 3
for seeds 0-3, so the budget was binding on three of four seeds. Seeds 1 and 2 are the two
lowest-numbered binding seeds. The comparison is 3 vs 5 epochs on *validation* performance, read
from the per-epoch curve, with test performance reported alongside only to show whether any
validation gain transfers. The question is explicitly whether the extra budget helps or merely
overfits; a validation curve that turns down after epoch 3 is the informative outcome, not a
failure. These runs are written to `results/jev_ordinal_*_ep5.csv` and are **not** pooled with the
matched experiment, whose budget stays at arm A's 3 epochs.

**Extension gate — arm B versus arm C.** Extension of arms B and C to seeds 4-9 proceeds only if
the four-seed results show a credible separation between real and shuffled potency levels, judged
on effect size and overlap rather than on a p-value from n = 4. If arm B and arm C perform
similarly, the expansion is cancelled and the negative result is written up as the finding.

**A separation that does not license the expansion.** Arm D (coarse levels: the binary label
expressed on the ordinal scale) is the control that speaks to *granularity*. If arm B beats arm C
but is indistinguishable from arm D, then the ordinal readout is carrying binary information and the
intermediate potency bands are adding nothing. That outcome is reported as such, and it is grounds
for recommending against the full sweep even though the B-versus-C gate has been passed.

## Status of this document

Sections 1-7 are pre-training work: the five checks, and the design and prespecification.
**Sections 8-12 report completed training**, all of it finished and analysed:

| section | runs | status |
|---|---|---|
| §8 four-seed pilot | arms B, C, D x seeds 0-3, 3 epochs (12 runs) | complete, exit 0, 2026-11-17 02:30 |
| §9 budget diagnostic | arm B x seeds 1-2, 5 epochs (2 runs) | complete, exit 0, 2026-11-17 03:17 |
| §10 extension | arms B, C x seeds 4-9, 3 epochs (12 runs) | complete, exit 0, 2026-11-17 06:48 |
| §11-12 | verdict and recommendation | — |

Arm A is the already-committed binary baseline (`results/jev_qlora_preds_tg2v2.csv`, seeds 0-9) and
was not retrained. Analysis artefacts: `results/pilot_*.csv` (four seeds, §8),
`results/pilot10_*.csv` (ten seeds, §10), `results/pilot_epoch_rule.csv` and
`results/pilot_epoch_budget.csv` (§8.8, §9). The four-seed outputs are preserved under their own
prefix rather than overwritten.

**§8's four-seed numbers are superseded by §10's ten-seed numbers** wherever they disagree, and
they do disagree in places. §8 is kept as the record of what was known when the expansion was
authorised.

---

# 8. The four-seed pilot: completed results

Arms, all on identical scaffold folds, identical molecules, identical 3-epoch budget and identical
epoch-selection rule:

| arm | objective | what it controls for |
|---|---|---|
| **A** | binary potent/not (committed run, not retrained) | the baseline to beat |
| **B** | 5-level ordinal potency, distance-decayed targets | the intervention |
| **C** | same, with training levels shuffled within the training fold | does the *format* flatter the model? |
| **D** | same, with only the two extreme levels used (binary on an ordinal scale) | do the *intermediate bands* add anything? |

`mde_at_n` is the paired difference this pilot could have resolved at n = 4; `mde_at_20` is what a
full seeds 0-19 sweep could resolve. Both are reported beside every difference so that a null is
not read as evidence of absence.

## 8.1 The shuffled-level control works — the arm is learning real potency information

| endpoint | A | **B** | **C (shuffled)** | C - A |
|---|---|---|---|---|
| AUROC | 0.885 | **0.918** | **0.572** | -0.313 |
| AUPRC | 0.945 | 0.953 | 0.705 | -0.240 |
| Spearman vs pIC50 | 0.656 | 0.689 | 0.076 | -0.580 |
| Spearman vs pIC50, actives only | 0.345 | 0.331 | 0.009 | -0.335 |
| Spearman vs true level | 0.639 | 0.682 | 0.081 | -0.558 |
| level MAE (lower better) | n/a | 0.776 | 1.151 | — |
| MCC | — | 0.414-0.746 | **0.000 on all four seeds** | — |
| false-positive rate | 0.239 | 0.297 | **1.000** | — |

Shuffling the level-to-molecule pairing destroys the arm: it calls every molecule potent, its MCC
is exactly zero on every seed, and its potency correlation falls to 0.009. So arm B's performance
is **not** an artefact of the 5-option prompt or of the ordinal readout being easier to exploit.
The gate set in §7 is passed, and the implementation and controls verify.

## 8.2 But the coarse control matches the ordinal arm almost exactly

This is the result that decides the question.

| endpoint | A | **B (ordinal)** | **D (coarse)** | B - D |
|---|---|---|---|---|
| AUROC | 0.885 | 0.918 | 0.907 | **+0.011** |
| AUPRC | 0.945 | 0.953 | 0.940 | +0.013 |
| Spearman vs pIC50 | 0.656 | 0.689 | 0.678 | **+0.011** |
| Spearman vs true level | 0.639 | 0.682 | 0.663 | +0.019 |
| Spearman, actives only | 0.345 | 0.331 | 0.246 | +0.085 |
| error rate | 0.155 | 0.138 | 0.164 | -0.026 |
| level MAE | n/a | **0.776** | 0.930 | **-0.154** |

Arm D trains on *only the top and bottom levels* — the binary label wearing the ordinal readout's
clothes. It reaches 0.907 AUROC against arm B's 0.918. On the two headline ranking endpoints the
gap is 0.011, roughly a twentieth of the n = 4 resolution and a sixth of what even 20 seeds could
resolve. **Nearly everything arm B gains over the binary baseline is recoverable without the
intermediate potency bands at all.**

The one endpoint where arm B separates from arm D is level MAE (0.776 vs 0.930) — the metric
defined by the bands themselves. The bands are therefore being learned; they are simply not
transferring to any endpoint of interest.

## 8.3 Arm B versus arm A: within noise, and below what 20 seeds could resolve

| endpoint | A | B | B - A | mde @ n=4 | mde @ n=20 | p |
|---|---|---|---|---|---|---|
| AUROC | 0.885 | 0.918 | +0.033 | 0.230 | **0.073** | 0.59 |
| AUPRC | 0.945 | 0.953 | +0.009 | 0.083 | 0.026 | 0.69 |
| Spearman vs pIC50 | 0.656 | 0.689 | +0.033 | 0.380 | 0.120 | 0.74 |
| **Spearman, actives only** | 0.345 | 0.331 | **-0.013** | 0.405 | 0.129 | 0.90 |
| Brier | 0.120 | 0.112 | +0.008 better | 0.059 | 0.019 | 0.61 |
| ECE | 0.138 | 0.157 | -0.020 worse | 0.107 | 0.034 | 0.50 |
| error rate | 0.155 | 0.138 | +0.018 better | 0.118 | 0.037 | 0.58 |
| false negatives | 0.162 | 0.110 | +0.052 better | 0.151 | 0.048 | 0.25 |
| false positives | 0.239 | 0.297 | -0.057 worse | 0.128 | 0.041 | 0.16 |

**The observed AUROC gain of +0.033 is smaller than the 0.073 that a full twenty-seed sweep could
detect at 80% power.** The paired between-seed SD is 0.111. So the full sweep this pilot was meant
to scope is underpowered for the effect that is actually present — not marginally, by a factor of
about two. This is the single most decision-relevant number in the pilot.

Arm B shifts errors rather than reducing them: fewer false negatives (0.110 vs 0.162), more false
positives (0.297 vs 0.239), slightly better Brier, slightly worse ECE. Nothing here clears its own
resolution floor.

## 8.4 The targeted endpoint did not move

The ordinal objective's entire motivation was that a binary loss cannot represent potency ordering,
so the model should become better at ranking *within* the actives. That endpoint is
**-0.013 (0.345 -> 0.331)**: flat, with the sign against the intervention.

Both Qwen arms do rank actives better than the fingerprint models (B 0.331, D 0.246, versus XGBoost
0.151 and RF 0.174) — but arm A does too, at 0.345. It is a property of the fine-tuned LLM, not of
the ordinal objective, and reporting it as an ordinal result would be wrong.

## 8.5 The apparent near-threshold gain is matched by the shuffled control

| arm | near-threshold pair accuracy | vs A |
|---|---|---|
| A | 0.363 | — |
| B | 0.530 | +0.167 |
| **C (shuffled)** | **0.584** | **+0.221** |
| D | 0.362 | -0.001 |

Arm B's +0.167 looks like the P1 deficit being repaired. It is not: the shuffled-level control
scores *higher* still. A model trained on destroyed potency labels cannot genuinely rank
near-threshold pairs, so what this endpoint is measuring is an artefact of calling almost everything
potent, on roughly 45 pair-scorings per seed. Consistent with §5.2, where the same deficit failed to
survive Holm adjustment and was not significantly below chance. **No near-threshold improvement is
claimed.**

Activity-cliff pairs go the other way (B 0.579 vs A 0.640), on equally few pairs. Neither direction
is interpretable at this n.

## 8.6 Calibration, selective prediction, novelty

Selective prediction, error rate at a given coverage (lower better):

| coverage | A | B | C | D |
|---|---|---|---|---|
| 0.2 | 0.000 | 0.018 | 0.349 | 0.043 |
| 0.4 | 0.030 | 0.018 | 0.330 | 0.074 |
| 0.6 | 0.081 | 0.038 | 0.322 | 0.118 |
| 1.0 | 0.155 | 0.138 | 0.368 | 0.164 |

Arm B is modestly better than A at middling coverage and indistinguishable at the extremes; arm C
is flat across coverage, which is the signature of a confidence score carrying no information. By
nearest-train Tanimoto, arm B is worse than A in the 0.5-0.7 band (0.775 vs 0.813) and better in
0.7-1.0 (0.947 vs 0.867), with single-digit molecule counts in the low bands. No novelty claim is
supportable.

## 8.7 The publication class-prior mechanism survives the intervention

| arm | rho(FN rate, publication potent-prior) | p | rho(FP rate, prior) | p |
|---|---|---|---|---|
| A | -0.653 | 0.112 | +0.299 | 0.565 |
| B | **-0.809** | **0.028** | +0.243 | 0.643 |
| D | -0.745 | 0.054 | +0.939 | 0.005 |

The strongest finding of the Phase 1 diagnostic — the only one to survive Holm adjustment — is that
Qwen's errors track each publication's class prior. On four seeds ordinal training does not weaken
it; if anything arm B's correlation is stronger.

> **Superseded at ten seeds.** §10.3 reverses this: on seeds 0-9 arm B's correlation is *weaker*
> than arm A's and its false-positive/prior correlation loses significance. Four seeds got the sign
> of this comparison wrong, which is itself a caution about reading §8 on its own.

## 8.8 Epoch selection, and whether the budget was binding

From the logged per-epoch curves, at no GPU cost (`scripts/analyse_epoch_rule.py`):

| arm | test AUROC under valid-Brier | under valid-AUROC | at last epoch | oracle | cost of the inherited rule |
|---|---|---|---|---|---|
| A (10 seeds) | 0.844 | 0.857 | 0.852 | 0.870 | 0.027 |
| B | 0.918 | 0.905 | **0.930** | **0.930** | 0.011 |
| C | 0.572 | 0.574 | 0.511 | 0.599 | 0.027 |
| D | 0.907 | 0.920 | 0.918 | 0.930 | 0.024 |

The inherited valid-Brier rule costs arm B *less* than it costs arm A (0.011 vs 0.027), so the rule
is not handicapping the ordinal arm and the comparison is not confounded by it.

But for arm B the oracle epoch **is** the last epoch, on all four seeds: test performance was still
rising when the 3-epoch budget stopped it. That is what motivates the 5-epoch diagnostic in §9, and
it means §8.3's null must be read as "no gain *at arm A's budget*" rather than as a final answer.

## 8.9 What the four-seed pilot establishes

Demonstrated:
1. The implementation is correct and the controls behave: shuffling the levels collapses the arm
   (§8.1), and a confidence score built on shuffled labels carries no information (§8.6).
2. Ordinal training does **not** improve potency ranking among actives, the endpoint it was designed
   to improve (§8.4).
3. Nearly all of arm B's advantage over the binary baseline is reproduced by arm D, which never
   sees an intermediate potency band (§8.2).
4. The apparent near-threshold improvement is an artefact; the shuffled control scores higher
   (§8.5).
5. The publication class-prior mechanism is untouched by the intervention (§8.7).
6. The observed AUROC difference (+0.033) is below the minimum detectable effect of the full
   twenty-seed sweep (0.073) (§8.3).

Not established, and explicitly open at this point:
* Whether arm B improves on arm A at a larger budget. The 3-epoch budget was binding for arm B
  (§8.8); §9 tests this directly — **and answers it against the intervention.**
* Whether the small B-over-D margin is real. At n = 4 it cannot be separated from zero.

> **Read §10 before quoting any number in §8.** Seeds 0-3 turned out to be a favourable subset:
> arm B's 0.918 AUROC falls to 0.864 over ten seeds, and arm B's level MAE rises from 0.776 to
> 0.916. The four-seed section is kept intact as a record of what the pilot looked like at the point
> the expansion was authorised.

# 9. The 5-epoch budget diagnostic

Prespecified in §7: arm B, seeds 1 and 2, 5 epochs instead of 3, same folds, written to
`results/jev_ordinal_*_ep5.csv` and never pooled with the matched experiment. Motivated by §8.8,
where arm B's oracle epoch was its last epoch on all four seeds.

| seed | selected epoch (3ep -> 5ep) | valid Brier (3ep -> 5ep) | **test AUROC (3ep -> 5ep)** |
|---|---|---|---|
| 1 | 3 -> 4 | 0.1453 -> **0.1120** | 0.935 -> **0.882** |
| 2 | 3 -> 3 | 0.1684 -> **0.1277** | 0.897 -> **0.894** |

Mean validation Brier improvement available after epoch 3: **+0.0297**. Mean test AUROC change:
**-0.028**.

**The extra budget improves validation and does not transfer.** On seed 1 the longer run finds a
genuinely better validation checkpoint at epoch 4 and loses 0.053 test AUROC by selecting it; on
seed 2 the extra epochs change nothing. This is selection noise on a 59-97 molecule validation
fold, not underfitting.

So the §8.8 signal — oracle epoch equals last epoch — was a four-seed artefact that does not
continue past epoch 3. **The 3-epoch null in §8.3 is not budget-limited**, and the ambiguity flagged
there is resolved against the intervention. Arm A's budget stands as a fair budget.

# 10. The ten-seed extension (arms B and C, seeds 4-9)

The §7 gate was passed on arm B versus arm C, so arms B and C were extended to seeds 4-9, giving
ten matched seeds against the committed arm A. Arm D remains at four seeds and its comparisons are
marked `n = 4` throughout; it was not extended, per the authorisation.

## 10.1 Seeds 0-3 were a favourable subset

| seed set | arm A AUROC | arm B AUROC |
|---|---|---|
| 0-3 (the pilot) | 0.885 | **0.918** |
| 4-9 (new) | 0.816 | **0.827** |
| **0-9 (all)** | **0.844** | **0.864** |

Arm B's apparent 0.918 was specific to the first four seeds. Per-seed, arm B beats arm A on seeds
1, 3, 4, 6, 9 and loses on 0, 2, 5, 7, 8 — **exactly five each way.**

## 10.2 Ten-seed results: nothing survives

| endpoint | A | B | B - A | mde @ n=10 | p | p (Holm) |
|---|---|---|---|---|---|---|
| AUROC | 0.844 | 0.864 | +0.020 | 0.070 | 0.395 | **1.000** |
| AUPRC | 0.894 | 0.902 | +0.008 | 0.040 | 0.533 | **1.000** |
| Spearman vs pIC50 | 0.578 | 0.605 | +0.026 | 0.115 | 0.488 | **1.000** |
| Spearman vs true level | 0.560 | 0.592 | +0.032 | 0.114 | 0.398 | **1.000** |
| Spearman, actives only | 0.285 | 0.303 | +0.018 | 0.137 | 0.693 | **1.000** |
| error rate | 0.207 | 0.218 | **-0.011 worse** | 0.085 | 0.689 | — |
| false positives | 0.252 | 0.264 | -0.012 worse | 0.174 | 0.835 | — |
| false negatives | 0.237 | 0.231 | +0.005 | 0.144 | 0.909 | — |
| Brier | 0.162 | 0.153 | +0.010 better | 0.040 | 0.468 | — |
| ECE | 0.163 | 0.170 | -0.006 worse | 0.071 | 0.784 | — |

Every difference is inside its own resolution floor, every Holm-adjusted p is 1.000, and the error
rate is slightly *worse*. The potency-ranking endpoint that motivated the whole intervention moved
+0.018 against a detection floor of 0.137.

The shuffled-level control, in contrast, is now unambiguous: AUROC 0.541, **p_Holm = 9.5e-5**;
AUPRC 0.652, p_Holm = 1.1e-4; Spearman 0.017, p_Holm = 4.5e-5; false-positive rate 1.000 on every
one of ten seeds. The experiment has ample power to detect a real effect of the labels. It simply
finds none for the *granularity* of the labels.

For reference, XGBoost at ten seeds reaches 0.882 AUROC and a 0.162 error rate against arm B's
0.864 and 0.218 (error-rate p = 0.009). The ordinal arm does not close the gap to the cheap
baselines either.

## 10.3 The one suggestive positive, reported with its caveat

| arm | rho(FN, prior) | p | rho(FP, prior) | p | worst-fifth error share |
|---|---|---|---|---|---|
| A | -0.876 | 0.0004 | **+0.781** | **0.005** | **0.380** |
| B | -0.756 | 0.007 | +0.460 | 0.155 | **0.157** |
| rf | -0.916 | 0.0001 | +0.809 | 0.003 | 0.508 |
| xgb | -0.959 | 3e-6 | +0.880 | 0.0004 | 0.435 |

Across 12 publications, arm B's errors are **less** concentrated by publication than arm A's: the
worst fifth of publications carries 16% of arm B's errors against 38% of arm A's, and arm B's
false-positive/class-prior correlation drops out of significance while arm A's, RF's and XGBoost's
do not.

**This contradicts what the four-seed data suggested** (§8.7, where arm B's FN correlation looked
*stronger* than arm A's) and it is the only endpoint on which arm B looks genuinely better at ten
seeds. The caveats are serious: these are single correlations over 12 publication clusters, not
paired per-seed tests, so there is no uncertainty estimate on the *difference* between arms, and
with four arms and two correlation families the comparison is unadjusted. It is a hypothesis worth
a designed test, not a result.

# 11. Does ordinal potency training help Qwen? No.

**Direct answer: no, not measurably, and the pilot had the power to see a real effect of the labels
if one existed.**

The evidence, in descending order of strength:

1. **Ten matched seeds, no endpoint improved beyond its resolution floor.** +0.020 AUROC against an
   MDE of 0.070; every Holm-adjusted p is 1.000; the error rate is slightly worse. Arm B wins on
   exactly five of ten seeds.
2. **The targeted endpoint did not move.** Ranking within actives: +0.018 against a 0.137 floor.
   The mechanistic argument for the intervention — a binary loss cannot represent potency ordering
   — is sound, and the model does learn the ordering (level MAE 0.916 against the shuffled
   control's 1.220). That learned ordering does not convert into better activity prediction.
3. **The granularity specifically adds nothing.** Arm D, which never sees an intermediate band,
   matched arm B to 0.011 AUROC on the four seeds where both ran. Real labels beat shuffled labels
   (that is arm C); five ordered levels do not beat two.
4. **It is not a budget artefact.** §9: the extra epochs improve validation and lose test
   performance.
5. **The apparent near-threshold gain was an artefact**, matched and exceeded by the shuffled
   control (§8.5).

What the experiment *did* establish, and what makes it worth writing up rather than discarding:
the controls discriminate sharply (arm C collapses at p_Holm ~1e-4), the implementation is correct,
the labels are derived rather than assumed, and the null is bounded — we can now say that an effect
larger than ~0.07 AUROC does not exist, rather than that we failed to find one.

**A note on the design, for the write-up.** The arm C versus arm D contrast is what makes this a
usable negative result instead of an uninformative one. Arm C alone would have shown "the objective
learns something real" and invited the full sweep. Arm D is what localises the null: the something
real is the binary signal, not the potency granularity. Any future objective-level experiment on
this dataset should carry a coarse control for the same reason.

# 12. Recommended next experiment

**Do not run the twenty-seed sweep.** Beyond the null above, it is underpowered on its own terms:
the observed effect is +0.020 and the n = 20 MDE is 0.047. It cannot produce a publishable positive
and the null is already bounded more tightly than the sweep would bound it.

**Recommended: target the publication class-prior mechanism.** It is the only Phase 1 finding that
survived Holm adjustment (rho = -0.876 / +0.781, p = 0.0004 / 0.0046), it afflicts every model
including the cheap baselines, and §10.3 is a first hint that a training-side intervention can move
it. Concretely:

* **Hypothesis.** Errors track each publication's class prior because the model infers an assay's
  base rate from chemical-series context rather than judging the molecule. If so, removing
  per-publication prior information from training should reduce the correlation without costing
  AUROC.
* **Intervention.** Publication-balanced sampling or per-publication prior correction in the
  training objective. Cheap: no readout change, no new prompt format.
* **Primary endpoint, prespecified.** The FN-rate/class-prior Spearman, measured *per seed* so the
  difference between arms has an uncertainty estimate -- the missing piece in §10.3. Secondary:
  AUROC must not degrade.
* **Controls.** A shuffled-prior arm (balance on a random partition of the same cluster sizes) to
  separate the mechanism from the loss of training signal that any reweighting causes.
* **Cost.** ~870 s/seed, as measured here. Ten seeds x two arms ~= 5 GPU-hours.
* **Why it is the better bet.** It targets a demonstrated, Holm-surviving, model-independent defect
  rather than a mechanistically appealing one that this pilot has now shown does not bind.

Also worth doing, at no GPU cost: arm A's inherited valid-Brier epoch rule costs it 0.027 AUROC
against an oracle (§8.8) while costing arm B only 0.011-0.014. Switching arm A's rule to validation
AUROC is a free ~0.014 AUROC on the baseline and can be re-derived from the committed per-epoch
logs. It should be done *before* the next comparison, not during one.
