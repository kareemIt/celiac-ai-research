# SMILES-augmentation pilot: three arms, three seeds

**Run overnight 2026-11-23/24. Pilot only — three seeds. Nothing here is a significance claim.**

---

## 1. Executive summary, in plain English

We asked whether training the model on several different spellings of the same molecule would
stop it changing its mind when a molecule is re-spelled. **It works, and it works for the reason
we hoped — but it costs a tenth of the model's accuracy on ordinary input, on every seed.**

Three arms were trained on identical folds and differ in exactly one thing:

* **A canonical** — one spelling per molecule. This is the committed configuration, retrained.
* **B repeat** — the same molecule shown five times in the *same* spelling. The control: it buys
  the extra training exposure without the extra spellings.
* **C variant** — the same molecule shown five times in *five different* spellings. The intervention.

What came out:

1. **The weakness is real and it is worse than we thought.** On the corrected 720-molecule set, the
   canonical arm changes its predicted class on **25.8%** of molecules when the SMILES string is
   rewritten, with a canonical-to-rewritten rank correlation of only **0.548**. The earlier v1
   measurement said 16.4% and 0.784. Both prespecified "broken" thresholds are breached by a wide
   margin.
2. **Augmentation fixes it.** Arm C flips on **8.1%** of molecules with Spearman **0.912** — the
   only arm to meet either prespecified bar, and it meets both.
3. **The fix is genuine consistency, not timidity or extra training.** Two controls say so. Arm C
   is *more* confident than arm A (mean |log-odds| 3.58 against 2.34), so it is not buying
   stability by hedging; and among the molecules it is most confident about, its flip rate is
   **0.2%** against arm A's 25.0%. Meanwhile arm B — same extra exposure, same optimizer steps,
   no extra spellings — moves invariance essentially not at all (flip rate −0.1 points against A).
   Extra exposure is therefore not *sufficient* to produce invariance, which leaves representation
   diversity as the explanation — strongly, but not conclusively. See the caveat in section 6.
4. **It costs a lot of canonical accuracy.** Arm C's canonical AUROC is **0.784** against arm A's
   **0.884** on the same three seeds — down on **3 of 3 seeds**, and still down at every matched
   epoch. The prespecified "no meaningful canonical deterioration" condition fails.
5. **The uncomfortable reframing.** Arm A loses 0.173 AUROC when molecules are re-spelled
   (0.884 → 0.711). Arm C loses 0.010 (0.784 → 0.773). So **on rewritten input arm C is the better
   model** (0.773 against 0.711). Arm A's headline number is substantially a canonical-spelling
   bonus rather than representation-independent chemistry. That does not make arm A's number wrong
   — the pipeline always feeds canonical SMILES — but it does mean it is not a measure of what we
   have been calling "the model reading the molecule".

**Three of the four prespecified criteria are met; the fourth fails badly. I do not recommend the
20-seed expansion as designed** (section 11).

---

## 2. Complete three-arm results table

Canonical = the molecule's own RDKit canonical SMILES. Rewritten = four seeded random re-spellings
per molecule from the `random` family, which **no arm was trained on**. Every figure is the mean
over three seeds, with each seed's molecules aggregated before the seeds are averaged.

| | **A canonical** | **B repeat** | **C variant** |
|---|---|---|---|
| **Canonical discrimination** | | | |
| AUROC | **0.884** | **0.920** | **0.784** |
| AUPRC | 0.954 | 0.969 | 0.903 |
| Brier | 0.108 | 0.165 | 0.152 |
| ECE | 0.113 | 0.178 | 0.156 |
| log loss | 0.368 | 0.709 | 0.650 |
| **Rewritten discrimination** | | | |
| AUROC | 0.711 | 0.762 | **0.773** |
| AUPRC | 0.848 | 0.875 | **0.899** |
| Brier | 0.243 | 0.365 | **0.185** |
| ECE | 0.260 | 0.385 | **0.169** |
| log loss | 0.713 | 1.566 | 0.778 |
| **Degradation under rewriting** | | | |
| AUROC drop | 0.173 | 0.158 | **0.010** |
| AUPRC drop | 0.107 | 0.094 | **0.004** |
| **Invariance** | | | |
| Spearman (canonical vs rewritten) | 0.548 | 0.639 | **0.912** |
| Decision flip rate | 25.8% | 25.7% | **8.1%** |
| Flip rate, confident half | 25.0% | 20.7% | **0.2%** |
| mean abs Δ log-odds | 1.391 | 2.924 | **0.615** |
| Normalised shift (Δ / sd) | 0.707 | 0.657 | **0.234** |
| **Confidence scale** | | | |
| mean abs log-odds | 2.336 | 4.958 | 3.576 |
| sd log-odds | 1.870 | 4.473 | 3.126 |
| **Named vs unnamed** | | | |
| flip rate, named (n≈38) | 21.7% | 20.6% | **2.9%** |
| flip rate, unnamed (n≈22) | 30.6% | 32.8% | **15.8%** |
| canonical AUROC, named | 0.873 | 0.911 | 0.808 |
| canonical AUROC, unnamed | 0.889 | 0.961 | 0.813 |

Bold marks the best arm on that row. Note that it switches sides: arm B wins canonical, arm C wins
everything about rewriting.

### Paired contrasts

**C minus A** (the intervention against the committed configuration):

| metric | Δ | seeds favouring C |
|---|---|---|
| flip rate | −0.178 | 3/3 |
| flip rate, confident half | −0.247 | 3/3 |
| Spearman | +0.364 | 3/3 |
| normalised shift | −0.473 | 3/3 |
| AUROC drop | −0.163 | 3/3 |
| rewritten AUROC | +0.063 | 2/3 |
| **canonical AUROC** | **−0.100** | **0/3** |

**C minus B** (the intervention against its matched-compute control — the primary contrast):

| metric | Δ | seeds favouring C | per seed |
|---|---|---|---|
| flip rate | −0.176 | 3/3 | −0.262, −0.110, −0.157 |
| flip rate, confident half | −0.205 | 3/3 | −0.262, −0.188, −0.164 |
| Spearman | +0.273 | 3/3 | +0.229, +0.465, +0.126 |
| normalised shift | −0.423 | 3/3 | −0.492, −0.426, −0.352 |
| AUROC drop | −0.148 | 3/3 | −0.117, −0.271, −0.055 |
| rewritten AUROC | +0.012 | 2/3 | −0.009, +0.006, +0.038 |
| **canonical AUROC** | **−0.136** | **0/3** | −0.126, −0.265, −0.017 |

Every invariance metric moves the same way on every seed. So does the canonical loss.

---

## 3. Per-seed results

Nothing here is averaged. Test folds are small and unequal — **42, 68 and 70 molecules** — which is
the dominant source of noise in every AUROC below.

| arm | seed | n | selected epoch | canonical AUROC | rewritten AUROC | Spearman | flip rate | flip, confident half | mean abs log-odds | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0 | 42 | 3 | 0.924 | 0.612 | 0.297 | 47.6% | 59.5% | 2.61 | 0.077 | 0.097 |
| A | 1 | 68 | 3 | 0.835 | 0.739 | 0.606 | 9.2% | 4.3% | 2.94 | 0.117 | 0.102 |
| A | 2 | 70 | 2 | 0.891 | 0.782 | 0.742 | 20.7% | 11.1% | 1.46 | 0.130 | 0.140 |
| B | 0 | 42 | 1 | 0.984 | 0.804 | 0.711 | 34.5% | 26.2% | 5.24 | 0.125 | 0.140 |
| B | 1 | 68 | 1 | 0.910 | 0.697 | 0.434 | 18.4% | 19.4% | 5.54 | 0.148 | 0.152 |
| B | 2 | 70 | 1 | 0.864 | 0.785 | 0.772 | 24.3% | 16.4% | 4.10 | 0.220 | 0.241 |
| C | 0 | 42 | 3 | 0.858 | 0.795 | 0.939 | 8.3% | 0.0% | 6.47 | 0.188 | 0.194 |
| C | 1 | 68 | 1 | 0.645 | 0.703 | 0.899 | 7.4% | 0.7% | 2.32 | 0.133 | 0.117 |
| C | 2 | 70 | 1 | 0.848 | 0.823 | 0.899 | 8.6% | 0.0% | 1.94 | 0.137 | 0.156 |

Two things to read off directly. Arm C's Spearman and flip rate are **tight** across seeds
(0.899–0.939, 7.4–8.6%) where arm A's scatter wildly (0.297–0.742, 9.2–47.6%): the intervention is
not just better on average, it is far more stable. And **arm C seed 1's canonical AUROC of 0.645 is
the single worst number in the pilot** — it is also the seed where C's canonical loss against B is
largest (−0.265). One seed of three drives much of the mean canonical deficit, which is exactly the
kind of thing three seeds cannot resolve.

---

## 4. Matched-epoch comparisons

Arm B selected epoch 1 on all three seeds; arm C selected epoch 3, 1, 1. So on **seeds 1 and 2 the
two arms are matched exactly** — same epoch, same items, same optimizer steps — and only seed 0
diverges. On those two exposure-identical seeds, C minus B canonical AUROC is **−0.265 and −0.017**:
negative on both.

Comparing at every epoch regardless of what the rule selected (C minus B, test fold):

| epoch | AUROC | AUPRC | Brier | ECE | log loss | mean abs log-odds | seeds favouring C on AUROC |
|---|---|---|---|---|---|---|---|
| 1 | −0.119 | −0.051 | −0.025 | −0.034 | −0.220 | −1.94 | 0/3 |
| 2 | −0.061 | −0.029 | +0.112 | +0.117 | +0.265 | −1.06 | 0/3 |
| 3 | −0.051 | −0.026 | −0.016 | −0.022 | −0.292 | −2.27 | 1/3 |

**The canonical deficit is not an artefact of checkpoint selection.** It is present at every epoch,
in the same direction, and no epoch rescues it. All three epochs are shown together precisely so
that this cannot be reduced to a flattering single number.

**What could not be done.** `run_jev_qlora.py` calls `save_pretrained` once per seed, on the
selected epoch only — intermediate adapters were never written. So matched-epoch comparison is
available for canonical discrimination and calibration (the run stores valid/test log-odds after
every epoch) but **not for invariance**, which needs the weights at those epochs. Per the overnight
constraints nothing was retrained to recover them. **Training loss is also unavailable**:
`train_epoch` returns per-example losses and line 293 discards the return value, so there is no
train/validation gap in this report — "learning dynamics" below means the validation and test
curves only.

---

## 5. Training and validation curves

![Validation and test AUROC by epoch](../figures/smiles_aug_curves.png)

`figures/smiles_aug_curves.png` (and `.pdf`). Bold lines are seed means; faint lines are the three
individual seeds, drawn so that the spread is not hidden behind the average. Epoch 0 is the
untouched base model.

Canonical test AUROC by epoch, mean over seeds:

| arm | epoch 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| A canonical | 0.655 | 0.795 | **0.897** | 0.877 |
| B repeat | 0.655 | **0.920** | 0.845 | 0.863 |
| C variant | 0.655 | 0.801 | 0.784 | **0.812** |

The three arms have **visibly different learning dynamics**, which answers research question 7
directly:

* **A canonical** rises smoothly, peaks at epoch 2, dips slightly at 3. An orthodox curve.
* **B repeat** spikes hard at epoch 1 (0.920) then falls and partly recovers. Showing a molecule
  five times in one epoch reaches — and passes — the optimum within that single epoch, which is why
  the validation rule picked epoch 1 on every seed. Its confidence then keeps inflating
  (mean |log-odds| 4.96 → 5.33 → 7.79) while accuracy does not improve: a textbook overconfidence
  trajectory.
* **C variant** is flat and low throughout (0.801, 0.784, 0.812). Augmentation does not delay the
  optimum so much as depress the whole curve.

Note that **validation and test disagree about arm B**: on validation B peaks at epoch 1 (0.867)
and the rule honours that, but B's test AUROC at epoch 3 (0.863) is nearly identical to epoch 1
(0.920 → within the noise of a 42-molecule fold). With folds this small the selection rule is
operating on very thin evidence.

---

## 6. Invariance and confidence analysis

This is the section that decides whether the headline result means anything, because an easy way to
look invariant is to stop committing to anything.

**Arm C is not hedging.** Its mean |log-odds| is 3.58 against arm A's 2.34 — the augmented model is
*more* decisive than the canonical one, not less. Reduced confidence therefore cannot explain its
lower flip rate.

**The scale-free measure agrees.** Normalised shift (mean |Δ log-odds| divided by that arm's own sd
of log-odds) is 0.234 for C against 0.707 for A and 0.657 for B. Dividing out each model's own
spread removes any possibility that C merely operates on a compressed scale; the gap survives, at
3/3 seeds.

**The confident-half test is decisive.** Restricting to each arm's more confident half of
molecules — the ones that cannot flip "for free" by sitting on the decision boundary — the flip
rates are A **25.0%**, B **20.7%**, C **0.2%**. Arm C essentially never changes its mind about a
molecule it is confident in. Arm A changes its mind about one confident molecule in four.

**Exposure is ruled out by arm B.** B received the identical 4.9× increase in items, optimizer
steps and token exposure that C did, differing only in whether the extra copies were re-spelled.
B's invariance against A: flip rate −0.1 points, Spearman +0.091, normalised shift −0.050 — a null.
**Extra training exposure is therefore not sufficient to produce invariance.** This is the single
most valuable thing arm B bought, and it is why the matched-compute control was worth its cost.

**But exposure is not completely eliminated as a contributing factor, and this report should not
claim it is.** Two gaps. First, invariance could only be measured at the selected checkpoint:
intermediate adapters were never saved, so there is no matched-epoch invariance comparison, and B
and C selected different epochs on seed 0. Second, realized exposure at the *scored* checkpoint was
not matched — on seed 0 arm C's checkpoint had seen 3× arm B's items. So the defensible claim is
the conditional one: repetition at matched per-epoch exposure buys no invariance, while re-spelling
at the same per-epoch exposure buys a large amount. Whether some interaction between exposure and
re-spelling contributes cannot be separated from these three runs. Preserving per-epoch adapters in
future runs would close this gap directly.

**Named versus unnamed.** The prompt carries a compound name when the dataset has one, and that
text is identical across re-spellings, so a named molecule can be recognised without reading the
string. As expected, every arm is more stable on named molecules — but the intervention helps both
groups, and helps the pure-SMILES cases too: unnamed flip rate falls from 30.6% (A) and 32.8% (B)
to 15.8% (C). The effect is not an artefact of name recognition. Unnamed molecules remain roughly
five times more flip-prone than named ones in arm C (15.8% vs 2.9%), so reading the string is still
the harder task.

---

## 7. Computational cost and exposure accounting

Independently recomputed from the tokenizer and the training loop rather than taken on trust;
`scripts/report_smiles_aug_exposure.py`. The optimizer steps every `ACCUM = 8` examples and once
more at the end of an epoch that does not divide evenly, so steps per epoch is `ceil(items / 8)` —
verified against `train_epoch` line 145.

**Per epoch** (mean over seeds):

| arm | items/epoch | optimizer steps/epoch | prompt tokens/epoch | vs A |
|---|---|---|---|---|
| A canonical | 582.7 | 73.0 | 98,580 | 1.0× |
| B repeat | 2,871.0 | 359.3 | 486,448 | 4.9× |
| C variant | 2,871.0 | 359.3 | 484,996 | 4.9× |

B and C are matched **exactly** — identical items and identical optimizer steps per epoch, on every
seed, verified per molecule by `check_smiles_aug_arms.py`. Token exposure differs by **−0.3%**,
which is unavoidable: a re-spelled SMILES is a different string and tokenizes to a different length.

**Total budget** (all arms train the full 3 epochs regardless of which is later selected):

| arm | optimizer steps, 3 epochs | prompt tokens, 3 epochs | train s/seed | total train |
|---|---|---|---|---|
| A canonical | 219 | 295,740 | 1,206 | 1.0 h |
| B repeat | 1,078 | 1,459,345 | 5,499 | 4.6 h |
| C variant | 1,078 | 1,454,988 | 4,834 | 4.0 h |

**Realized exposure of the evaluated checkpoint** — this is the number that the per-epoch table
does *not* give you, because the model that gets scored is the selected epoch, not the last one:

| arm | seed | selected epoch | realized items | realized steps | realized tokens |
|---|---|---|---|---|---|
| A | 0 | 3 | 1,743 | 219 | 300,066 |
| A | 1 | 3 | 1,728 | 216 | 289,374 |
| A | 2 | 2 | 1,182 | 148 | 198,520 |
| B | 0 | 1 | 2,865 | 359 | 493,897 |
| B | 1 | 1 | 2,839 | 355 | 476,092 |
| B | 2 | 1 | 2,909 | 364 | 489,356 |
| C | 0 | 3 | 8,595 | 1,077 | 1,477,620 |
| C | 1 | 1 | 2,839 | 355 | 474,719 |
| C | 2 | 1 | 2,909 | 364 | 487,729 |
| **A mean** | | 2.7 | 1,551 | 194 | 262,653 |
| **B mean** | | 1.0 | 2,871 | 359 | 486,448 |
| **C mean** | | 1.7 | 4,781 | 599 | 813,356 |

**Three different ratios, all true of the same experiment**, and quoting any one of them alone
would misdescribe it:

* per-epoch exposure: B and C are both 4.9× A;
* realized exposure of the scored checkpoint: B is 1.85× A, C is 3.1× A and 1.67× B;
* compute actually spent: B is 4.6× A, C is 4.0× A.

**Matching per epoch did not guarantee matching in total.** B and C selected the same epoch on 2 of
3 seeds; on those two, realized exposure matches to the item. On seed 0 arm C selected epoch 3 and
saw 3× arm B's realized exposure — and *still* scored 0.126 AUROC lower. The intervention does not
lose for want of training.

**GPU totals.** Training **9.62 h** for the whole pilot — arm A 3,619 s (1.01 h), arm B 16,497 s
(4.58 h), arm C 14,501 s (4.03 h), each over three seeds. Inference for the invariance rescore:
~3 minutes per arm, ~10 minutes in total, scoring 180 canonical and 720 rewritten prompts per arm
(each in both option orders). Peak VRAM 7.89 GiB on every arm, so none of this was memory-bound.

---

## 8. Integrity and reproducibility checks

**All 24 checks in `scripts/check_smiles_aug_arms.py` pass**, plus 9 reload self-checks and a
base-model identity check:

| check | result |
|---|---|
| Arm A reproduces the committed `jev_qlora_tg2_tg2v2_det20.csv` AUROC | max abs diff **0.00e+00**, seeds 0–2 |
| …AUPRC | max abs diff **0.00e+00** |
| …Brier | max abs diff **0.00e+00** |
| …selected epoch | max abs diff **0.00e+00** |
| Arms B and C saw the same number of training items | 2865/2865, 2839/2839, 2909/2909 |
| Arms B and C used the same molecules | 581/581, 576/576, 591/591 |
| Arm C actually varied the spelling | 2284, 2263, 2318 variants |
| All arms evaluated on the same molecules | 6 (seed, fold) groups per arm |
| Training family is `rooted`, evaluation family is `random` | both arms, recorded in the policy file |
| Chemical equivalence basis recorded | canonical isomeric SMILES + molecular formula + net charge |
| No training molecule appears in any scored fold | 3 seeds clean, all three arms |
| Epoch-0 base model identical across arms | max abs diff **0.00e+00** over 412 rows |
| Checkpoint reload reproduces stored predictions | 9/9 seed-arm pairs, max abs diff **0.0000** |

That arm A reproduces the committed arm bit-exactly is the check that licenses the rest: it proves
the `train_epoch` change made for this experiment did not alter the unaugmented path.

**Repository state.** Full test suite **1175 passed**, including 12 new tests for the matched-epoch
analysis. `scripts/check_paper.py`: **all 418 recomputed values** still match `docs/paper.md`. No
archived result was modified or deleted — `git status` shows only this experiment's own scripts and
outputs as changed.

---

## 9. Unexpected findings and failures

1. **Arm A's canonical advantage is largely a canonical-spelling bonus.** A scores 0.884 on
   canonical and 0.711 on rewritten input — a 0.173 gap. Arm C's gap is 0.010. The test molecules
   are held out, so this is not memorisation of those strings; it is that RDKit's canonical
   algorithm produces systematic regularities that the model learns to exploit, and those
   regularities carry real signal on held-out canonical molecules. **On rewritten input, arm C is
   the better model (0.773 vs 0.711).** The paper's §5.23 number is valid for a pipeline that
   always canonicalises, which ours does — but it is not a representation-independent measure of
   chemical understanding, and the manuscript currently reads as though it were. **Flagging rather
   than acting on this**, per your instruction not to rewrite central conclusions before review.
2. **The weakness got worse under correction, not better.** v1 (631 molecules, `rooted` eval
   family): 16.4% flips, Spearman 0.784. v2 (720 molecules, `random` eval family): 25.8% flips,
   Spearman 0.548. Two things changed at once — the dataset and the evaluation generator — so the
   increase cannot be attributed to either alone. The `random` family produces more aggressive
   re-spellings than `rooted`, and that is the likelier cause.
3. **Repetition inflates confidence without improving accuracy.** Arm B's mean |log-odds| climbs
   2.34 → 4.96 → 7.79 across epochs while its AUROC does not improve. Its Brier and ECE are the
   worst of the three arms on canonical input (0.165 / 0.178 against A's 0.108 / 0.113). Showing
   the model the identical string repeatedly is actively harmful to calibration.
4. **Two real repository bugs, found and fixed.**
   * `report_smiles_aug_exposure.py` printed a three-epoch optimizer-step total under a bare
     `optimizer_steps` heading sitting beside per-epoch columns — a figure three times the
     per-epoch value, in a table about matched exposure. Columns are now explicitly
     `_per_epoch` / `_total`.
   * `.gitignore`'s `results/*` rule was silently swallowing `jev_qlora_augpolicy_*.json`, the
     records stating the generator family, k, per-molecule variant counts and the equivalence
     basis — the very provenance `check_smiles_aug_arms.py` verifies against. Now un-ignored, by
     the same reasoning the file already applies to provenance sidecars.
5. **Two process failures of mine, for the record.** I launched arm C once from the stale WSL
   checkout (dead on argparse in 2 s, nothing written), and once with a shell variable that did not
   survive nested quoting (`--tag smilesaug_`, failed before writing). Neither touched an artifact;
   both cost wall-clock only.
6. **A flaky test did not recur.** `test_wichka_reproduction.py::test_the_corrected_base_estimator_actually_boosts`
   failed once earlier in the project and has passed every run since, including tonight's.

---

## 10. Scientific limitations

1. **Three seeds.** Nothing here supports a significance claim. Every contrast is reported as a
   paired per-seed sign count, never as a p-value.
2. **These three seeds are unusually easy.** Seeds 0–2 average **0.884** canonical AUROC against
   **0.807** over the committed 20 seeds. No comparison in this report sets a pilot average against
   that 20-seed average; all arm contrasts are within-pilot and paired by seed, which is the only
   sound use of three seeds. But it does mean the *absolute* numbers here are optimistic for every
   arm, and that the canonical headroom available to lose may be atypical.
3. **Tiny test folds — 42, 68 and 70 molecules.** A 42-molecule AUROC moves by roughly 0.02 if a
   single pair reorders. Arm B's 0.984 on seed 0 and arm C's 0.645 on seed 1 should both be read as
   noisy extremes, not as findings.
4. **Invariance measured only at the selected checkpoint.** Intermediate adapters were never saved,
   so the epoch at which invariance appears is unknown. It may arrive in epoch 1 or accumulate.
5. **No training-loss curve.** The return value of `train_epoch` is discarded, so overfitting is
   assessed from validation and test trajectories only.
6. **One augmentation configuration.** k=4, `rooted` family, every training molecule augmented,
   canonical always included. Whether a gentler policy — fewer variants, or augmenting only part of
   the training set — would keep the invariance gain at a smaller canonical cost is **not tested
   here and remains the open question**.
7. **One evaluation family.** All rewritten metrics use `random` spellings with `eval_seed = 0`. A
   different evaluation seed would give different strings; the invariance estimate has its own
   sampling error that is not quantified.
8. **The named-molecule confound is measured, not removed.** 38 of ~60 test molecules per seed
   carry a compound name in the prompt. Statistics are reported both ways, but the unnamed subset
   is only ~22 molecules per seed.
9. **Arm A's selected epochs (3, 3, 2) differ from arm B's (1, 1, 1) and C's (3, 1, 1).** The
   A-vs-C contrast is therefore not exposure-matched; only B-vs-C is, and then exactly on 2 of 3
   seeds. This is why B, not A, is the primary control.

---

## 11. Prespecified success criteria

Stated before any arm was trained, in `docs/qwen_next_directions_2026-11-23.md` and in the
experiment brief. **Not modified after seeing results.**

| # | criterion | arm C result | verdict |
|---|---|---|---|
| 1 | Decision flip rate < 10% | **8.1%** | **MET** |
| 2 | Spearman > 0.90 | **0.912** | **MET** |
| 3 | Smaller AUROC degradation under rewriting than the controls | **0.010** vs A 0.173, B 0.158 | **MET** |
| 4 | No meaningful canonical deterioration | **−0.100 AUROC vs A, 0/3 seeds favourable** | **FAILED** |

The original proposal also names a primary endpoint for the intervention: *"paired ΔAUROC against
arm A over 20 seeds with a per-seed sign test; success is a CI excluding zero **and** a consistent
sign."* On three seeds the sign is perfectly consistent — **and it is negative**. The intervention
fails its own primary endpoint in the wrong direction, while meeting every criterion about the
weakness it was built to address.

**This is a split result and it should be reported as one.** Augmentation is not a failed
intervention: it solved the stated problem, and the controls establish *why* it solved it. It is an
intervention whose cost on the project's primary metric is larger than the benefit it was bought
for.

---

## 12. Recommendation on the 20-seed expansion

**Not justified as designed.** Three reasons:

1. **The primary endpoint is already answered, with the consistency the design asked for.**
   Canonical ΔAUROC against arm A is negative on 3/3 seeds and against arm B on 3/3 seeds, with an
   effect of −0.10 to −0.14. Seventeen more seeds per arm would establish that negative more
   precisely. They would not reverse it.
2. **The invariance result is also already clear.** Every invariance metric moves the same way on
   every seed with large effects, and — more importantly — the *attribution* is settled by arm B
   rather than by sample size. More seeds would narrow intervals around a conclusion the controls
   have already secured.
3. **The question that remains open is not a sample-size question.** It is whether the canonical
   cost is intrinsic to augmentation or an artefact of *this* policy (k=4, every molecule, replace
   rather than supplement). Twenty seeds of the same configuration cannot answer that; a different
   configuration could. I am not proposing or launching one — flagging it as where the information
   actually is.

**If you want the expansion anyway**, the honest reason would be to pin down the canonical cost for
the manuscript with a real confidence interval, since a −0.10 effect estimated from three easy
seeds is not a number to publish. That is a legitimate goal, and in that case I would run **B and C
only** — arm A's 20 seeds already exist as the committed `det20` arm.

**Estimated additional GPU time**, from measured per-seed costs:

| | per seed | × 17 further seeds |
|---|---|---|
| Arm B | 5,499 s | 26.0 h |
| Arm C | 4,834 s | 22.8 h |
| **Training total** | | **48.8 h** |
| Invariance rescore, both arms, 20 seeds | ~3 min / arm / 3 seeds | ~0.7 h |
| **Total** | | **≈ 50 GPU-hours** |

Arm A adds nothing (already committed). Running all three arms from scratch for 20 seeds instead
would be ≈ **64 GPU-hours**.

---

## 13. Research questions, answered

**1. Does the original SMILES invariance weakness reproduce on the corrected 720-molecule dataset?**
**Yes, and more severely.** 25.8% flip rate and Spearman 0.548, against 16.4% and 0.784 on v1. Both
prespecified "broken" thresholds breached. Caveat: the evaluation generator also changed from
`rooted` to `random`, so the worsening is not attributable to the dataset correction alone.

**2. Does augmentation improve invariance compared with canonical training?**
**Yes, decisively.** Flip rate 25.8% → 8.1%, Spearman 0.548 → 0.912, normalised shift 0.707 → 0.234.
3/3 seeds on every metric.

**3. Does augmentation improve invariance compared with the matched repetition control?**
**Yes, and this is the comparison that matters.** C minus B: flip rate −0.176, Spearman +0.273,
normalised shift −0.423, all 3/3 seeds. Arm B had identical extra exposure and gained essentially
nothing on invariance.

**4. Does augmentation preserve canonical discrimination within the prespecified margin?**
**No.** −0.100 AUROC against A and −0.136 against B, on 3/3 seeds, and negative at every matched
epoch. This is the criterion that fails.

**5. Does augmentation improve prediction performance on rewritten molecules?**
**Yes.** Rewritten AUROC 0.773 against A's 0.711 and B's 0.762; rewritten AUPRC, Brier and ECE are
all best in arm C by a clear margin (ECE 0.169 vs 0.260 and 0.385).

**6. Are improvements attributable to representation diversity rather than reduced confidence or
additional exposure?**
**Yes, on both counts, and this is the strongest claim in the pilot.** *Not confidence:* arm C is
more confident than arm A (3.58 vs 2.34 mean |log-odds|), its advantage survives normalisation by
its own spread, and among confident molecules its flip rate is 0.2% against A's 25.0%. *Not
exposure:* arm B received the identical 4.9× per-epoch exposure increase and moved invariance by
−0.1 points of flip rate — a null, so exposure is not *sufficient*. Representation diversity is the
remaining difference between the arms. **Exposure is not completely excluded as a contributing
factor**, because invariance could not be measured at matched epochs (no intermediate adapters) and
realized exposure at the scored checkpoint differed on seed 0. Section 6 states the gap in full.

**7. Does augmentation change the training or overfitting behaviour?**
**Yes, markedly, and differently from repetition.** Arm A peaks at epoch 2 and declines. Arm B
reaches its optimum inside epoch 1 and then inflates confidence (|log-odds| 4.96 → 7.79) without
gaining accuracy — overconfidence without overfitting in the AUROC sense. Arm C is flat and
depressed across all three epochs: augmentation does not shift the optimum so much as lower the
whole curve. Assessed from validation/test curves only; no training loss was persisted.

**8. Are the findings consistent across the three seeds?**
**Yes for every directional claim.** All invariance metrics 3/3; canonical AUROC loss 3/3 against
both controls. **Magnitudes are not consistent**: C's canonical loss against B ranges −0.017 to
−0.265, and arm A's flip rate ranges 9.2% to 47.6%. Direction is reliable; effect size is not
estimable from three seeds on 42–70-molecule folds.

**9. Does the intervention satisfy the prespecified pilot success criteria?**
**Three of four, and it fails the fourth.** Flip rate, Spearman and degradation-under-rewriting all
met. "No meaningful canonical deterioration" failed. The proposal's primary endpoint — consistent
paired ΔAUROC against arm A — is consistent in sign and negative.

---

## Artifacts

| file | contents |
|---|---|
| `results/jev_qlora_tg2_smilesaug_{A,B,C}.csv` | per-seed metrics, selected epoch, train time, VRAM |
| `results/jev_qlora_preds_smilesaug_{A,B,C}.csv` | selected-checkpoint test predictions |
| `results/jev_qlora_epochs_smilesaug_{A,B,C}.csv` | valid/test log-odds after every epoch, incl. epoch 0 |
| `results/jev_qlora_augpolicy_smilesaug_{B,C}.json` | generator family, k, per-molecule variant counts, equivalence basis |
| `results/jev_qlora_provenance_smilesaug_{A,B,C}.json` | resolved arguments, determinism settings, library versions |
| `results/qwen_smiles_invariance_smilesaug_{A,B,C}.csv` | canonical + 4 rewritten scorings per test molecule |
| `results/smiles_aug_{per_seed,summary,per_molecule,slices}.csv` | Phase 4 metrics |
| `results/smiles_aug_{epoch_metrics,matched_epoch}.csv` | per-epoch and matched-epoch tables |
| `results/smiles_aug_exposure{,_realized}.csv` | exposure accounting |
| `figures/smiles_aug_curves.{png,pdf}` | learning curves, committed so this report renders standalone (333 KB; regenerable with `scripts/analyse_smiles_aug_epochs.py`) |
| `checkpoints/jev_qlora_smilesaug_{A,B,C}/seed{0,1,2}` | LoRA adapters, selected epoch, ~170 MB each — **preserved** |

Reproduce with `bash scripts/run_smiles_aug_pilot.sh 3 4`, then
`scripts/check_smiles_aug_arms.py`, `scripts/rescore_smiles_invariance.py` per arm with
`--policy exact --family random`, then `scripts/analyse_smiles_aug.py`,
`scripts/analyse_smiles_aug_epochs.py` and `scripts/report_smiles_aug_exposure.py`.
