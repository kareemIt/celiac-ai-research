# Where the Qwen fine-tune fails on the corrected 720-molecule set, and what to do about it

Kareem Itani · 2026-11-16 · reproduce with `python scripts/analyse_qwen_errors.py`

Runs on committed predictions. **No model was retrained, no GPU was used, no label, split or
baseline was changed, and nothing in `results/` was overwritten** — every output is a new
`results/qwen_diag_*.csv`. `scripts/check_paper.py` still recomputes all 325 paper values.

> **Reproducibility of the Qwen arm — added 2026-11-18.** The Qwen predictions this document reads
> come from a run made **without `--deterministic`**, so they are not bit-reproducible: a
> deterministic re-run of seed 0 matches the base model exactly and then diverges, selecting a
> different epoch and moving test AUROC by 0.028
> ([`qwen_20_seed_feasibility_2026-11-17.md`](qwen_20_seed_feasibility_2026-11-17.md) §1). Every
> number here correctly describes that artifact, and the artifact is preserved.
>
> **Specific to this document, which is the most exposed in the series.** Its per-seed standing,
> per-publication error rates, Tanimoto-band AUROCs and cliff-pair accuracies are the smallest
> cells anywhere in the project — some are a handful of molecules — and all of them come from one
> draw. A per-seed AUROC here can move by up to 0.18 under a re-run
> ([`forgetting.md`](forgetting.md)), which is larger than most of the between-band and
> between-publication differences the sections discuss. Read the *patterns* (error rises as
> similarity falls; error varies by source paper) rather than the individual cell values: the
> patterns are corroborated by the baselines on the same folds, which are reproducible, while the
> Qwen cell values are not.

This is the Phase 1 diagnostic requested on 2026-11-16, plus the Phase 2 and Phase 3 proposals it
licenses. **No new GPU training has been started and none should be until the Phase 3 design below
is approved.**

---

> ## ⚠ Corrections, 2026-11-16b — read before using any significance claim here
>
> Four claims in this document were wrong or overstated. The analysis and the tables are unaltered,
> per this project's convention; the corrections are marked `[corrected]` at each claim and treated
> in full in [`qwen_pilot_2026-11-16.md`](qwen_pilot_2026-11-16.md).
>
> 1. **Every p-value below is unadjusted across ten simultaneous comparisons.** Holm-adjusted,
>    **nothing in this document is significant except "Qwen beats Chemprop"**. XGBoost's AUROC lead
>    goes from p = 0.037 to **p_Holm = 0.334**; the near-threshold pair deficit from p = 0.031 to
>    **p_Holm = 0.312**; the selective-prediction wins from p = 0.031–0.047 to **p_Holm ≈ 0.28**.
> 2. **"Below chance" in §4 was never tested.** Qwen's near-threshold accuracy of 0.388 is *not*
>    significantly below 0.5 (Wilcoxon p = 0.30, below chance on 6 of 9 seeds, per-seed range
>    0.000–0.919). The phrase should read "numerically below chance".
> 3. **§8c is resolved and is a null.** Rescoring the ten saved adapters per option order shows
>    fine-tuning removes the base model's position bias: AUROC 0.841 potent-first vs 0.844
>    potent-second (p = 0.92), between-order Spearman 0.95–0.99, decisions flip on 3.7% of
>    molecules. The train/eval asymmetry is immaterial, and P2's order-symmetrization component is
>    withdrawn as unnecessary.
> 4. **P1's motivation is therefore weaker than stated.** The mechanistic argument stands; the
>    measured deficit it was built on does not survive correction. Phase 3 is re-scoped accordingly.

---

## What was compared, and why it is a fair comparison

The Qwen QLoRA run under the corrected label policy is `results/jev_qlora_preds_tg2v2.csv`
(10 scaffold seeds, `--policy exact`). The ten cheap and learned baselines on the same 720 molecules
are `results/sota_preds_tg2v2.csv`. For seeds 0–9 of the `scaffold` protocol the two files hold
**byte-identical test folds**, so every difference below is paired on the same molecules;
`tests/test_qwen_diag.py` pins that, because the whole comparison rests on it and it is a property
of two files rather than something the analysis can assume.

Inference follows §7 of [`row_order_and_ranking_stability_2026-11-12.md`](row_order_and_ranking_stability_2026-11-12.md):
**paired per-seed differences, bootstrapped over the 10 seeds.** Molecules inside a seed share a
model, so pooling the folds and bootstrapping over molecules — the procedure that document shows
manufactures four significant findings out of six — is not used anywhere here.

Each finding is marked **[demonstrated]** or **[hypothesis]**.

---

## 1. Standing: the negative result survives the label correction, but it is now much weaker

Scaffold protocol, 720 molecules, seeds 0–9, 638 paired (seed, molecule) test rows.

| model | AUROC | ECE | Brier | ΔAUROC (Qwen − this) | 95% CI | Qwen better | p |
|---|---|---|---|---|---|---|---|
| xgb | 0.882 ± 0.074 | 0.144 | 0.124 | **−0.038** | [−0.073, −0.008] | 1/10 | **0.037** |
| logreg | 0.870 ± 0.082 | 0.172 | 0.140 | −0.026 | [−0.064, +0.007] | 4/10 | 0.275 |
| chemberta_ft | 0.858 ± 0.086 | 0.165 | 0.155 | −0.014 | [−0.045, +0.014] | 5/10 | 0.557 |
| rf | 0.854 ± 0.103 | 0.157 | 0.128 | −0.010 | [−0.043, +0.020] | 4/10 | 0.625 |
| tabpfn | 0.854 ± 0.079 | 0.142 | 0.134 | −0.010 | [−0.040, +0.017] | 4/10 | 0.922 |
| **qwen_qlora** | **0.844 ± 0.088** | **0.163** | **0.162** | — | — | — | — |
| chemeleon | 0.820 ± 0.136 | 0.160 | 0.154 | +0.024 | [−0.024, +0.085] | 5/10 | 0.922 |
| chemberta_frozen | 0.815 ± 0.081 | 0.186 | 0.162 | +0.029 | [+0.003, +0.054] | 7/10 | 0.105 |
| molformer_frozen | 0.810 ± 0.094 | 0.203 | 0.186 | +0.033 | [+0.002, +0.062] | 7/10 | 0.084 |
| chemprop_rdkit | 0.800 ± 0.127 | 0.153 | 0.158 | +0.044 | [+0.000, +0.096] | 6/10 | 0.164 |
| chemprop | 0.731 ± 0.132 | 0.212 | 0.189 | +0.113 | [+0.064, +0.170] | 10/10 | **0.002** |

**[demonstrated]** Qwen is sixth of eleven and **exactly one** baseline is significantly ahead of
it: XGBoost, by 0.038 AUROC. It is statistically indistinguishable from the random forest, TabPFN,
logistic regression and a fine-tuned ChemBERTa, and significantly ahead of the graph network.

> **[corrected 2026-11-16b]** Unadjusted. Across these ten comparisons, Holm gives XGBoost
> **p = 0.334**: *no* baseline is significantly ahead of Qwen. Only Chemprop, significantly behind,
> survives adjustment (p_Holm = 0.020). The honest headline is that **Qwen is statistically
> indistinguishable from nine of the ten baselines on the corrected set** — a weaker claim than the
> paragraph above, and in Qwen's favour. `p_holm` is now a column in
> `results/qwen_diag_standing.csv`.

This is the honest update to [`summary.md`](summary.md), which still reports the 631-molecule
finding that the LLM was significantly behind a *tuned* random forest by 0.049 (p = 0.007). On the
corrected labels that specific claim does not reproduce against the default RF; the surviving
version is narrower and names a different baseline.

**[demonstrated]** Qwen's **Brier score (0.162) is the worst of the six strong models** while its
ECE (0.163) is middling. Its probabilities are poorly resolved, not merely mis-centred. Hold that
alongside §6.

---

## 2. False negatives and false positives: no distinctive asymmetry

At the 0.5 cut, per-seed rates, 638 rows:

| model | FN rate | FP rate | FN − FP | mean p̂ |
|---|---|---|---|---|
| xgb | 0.182 | 0.212 | −0.030 | 0.572 |
| rf | 0.203 | 0.223 | −0.020 | 0.555 |
| **qwen_qlora** | **0.237** | **0.252** | **−0.015** | 0.536 |
| molformer_frozen | 0.266 | 0.213 | +0.053 | 0.517 |

**[demonstrated]** Qwen is the most *class-balanced* of the strong models, but it has the **highest
false-negative rate of the six** (0.237 against XGBoost's 0.182): it misses actives more often than
any competitive baseline. There is no LLM-specific class pathology to fix — the error is spread
across both classes, which rules out "just move the threshold" as a remedy.

---

## 3. The errors are a property of the source publication, and the LLM has not escaped it

Per-publication error rates for Qwen, publications with ≥ 5 molecules (12 of them):

| publication | molecules | active fraction | error | FN rate | FP rate |
|---|---|---|---|---|---|
| CHEMBL3886499 | 14 | 0.529 | 0.588 | 0.556 | 0.625 |
| CHEMBL1141917 | 47 | 0.408 | 0.408 | **0.900** | 0.069 |
| CHEMBL4138060 | 9 | 0.364 | 0.364 | **1.000** | 0.000 |
| CHEMBL2413014 | 6 | 0.188 | 0.312 | **1.000** | 0.154 |
| CHEMBL1770135 | 32 | 0.171 | 0.220 | **1.000** | 0.059 |
| CHEMBL3421597 | 9 | 0.889 | 0.333 | 0.250 | **1.000** |
| CHEMBL2150866 | 31 | 0.750 | 0.146 | 0.028 | **0.500** |
| CHEMBL5729393 | 37 | 0.855 | 0.091 | 0.000 | **0.625** |

The pattern is unmistakable: **in inactive-dominated papers Qwen misses every active; in
active-dominated papers it calls the inactives active.** Tested as a rank correlation between a
publication's own active fraction and each error rate:

| model | ρ(active fraction, FN rate) | p | ρ(active fraction, FP rate) | p |
|---|---|---|---|---|
| qwen_qlora | **−0.876** | 0.0004 | **+0.781** | 0.0046 |
| rf | −0.916 | 0.0001 | +0.809 | 0.0026 |
| xgb | −0.959 | 0.0000 | +0.880 | 0.0003 |

**[demonstrated]** All eleven models show it, Qwen among them, at effectively the same strength.
The worst fifth of publications carries **38% of Qwen's error mass while holding 16.8% of the
rows.** This reproduces §1.3 of [`error_structure_2026-11-09.md`](error_structure_2026-11-09.md) on
the corrected set and extends it to the LLM, which that analysis did not cover.

**This is the single most important diagnostic result, and it is a negative one for the
representation hypothesis.** The dominant error mechanism — predicting the class prior of the
surrounding chemistry rather than reading the molecule — is *not* an artefact of Morgan
fingerprints. A 9B language model given the same SMILES, the same folds and a decision objective
reproduces it with the same sign and nearly the same magnitude. Assay type cannot be separated from
publication here (`results/confounders.csv`: no assay spans two publications), so "assay source"
and "publication" are one variable, as §1.2 of that document already established.

---

## 4. Activity cliffs: Qwen is worse at local potency discrimination, significantly so on one definition

MoleculeACE pairs from `results/cliff_pairs_tg2v2.csv`, scored as in `scripts/analyse_cliffs.py`,
paired per seed (9 seeds have scorable pairs):

| endpoint | Qwen | xgb | logreg | rf | ΔQwen − xgb | 95% CI | p |
|---|---|---|---|---|---|---|---|
| cliff pairs | 0.589 ± 0.304 | 0.758 | 0.756 | 0.642 | −0.168 | [−0.427, +0.060] | 0.219 |
| near-threshold pairs | **0.388 ± 0.297** | 0.542 | 0.516 | 0.409 | **−0.154** | [−0.262, −0.055] | **0.031** |

A pair is only scorable when **both** of its molecules land in the same test fold, which is the
whole reason this endpoint is noisy: of the 1,005 cliff pairs and 1,342 near-threshold pairs in
`results/cliff_pairs_tg2v2.csv`, a seed scores on average **21 and 45** of them (189 and 408
scorings summed over the 9 seeds that have any).

**[demonstrated]** On near-threshold pairs — structurally similar molecules that straddle the 1 µM
label boundary with less than a 10-fold potency difference — Qwen scores **0.388, below chance**,
and is significantly behind XGBoost. Every model struggles there (RF 0.409, TabPFN 0.347); Qwen is
among the worst.

> **[corrected 2026-11-16b]** Two errors here, and together they demote this from demonstrated to
> hypothesis — which matters, because Phase 2 ranked P1 first largely on this row.
>
> *"Below chance" was never tested.* Tested now as a single prespecified one-sample hypothesis
> (`results/qwen_diag_below_chance.csv`): Qwen's 0.388 is **not** significantly below 0.5,
> Wilcoxon p = 0.301, below chance on 6 of 9 seeds, and the per-seed values run **0.000 to 0.919**.
> A seed scores only ~45 pair-scorings, so the per-seed estimate is nearly degenerate.
>
> *The XGBoost comparison does not survive multiplicity.* p_Holm = 0.312 over the ten baselines.
> It would stand at p = 0.031 had XGBoost been prespecified as the sole comparator — it was not
> here, but it **is** prespecified for the pilot, which is the legitimate way to use this.
>
> What does survive, descriptively: XGBoost's *cliff*-pair accuracy is above chance (p = 0.039)
> while Qwen's is not (p = 0.312). That is a contrast worth keeping, not a significant difference
> between the two.

**[hypothesis]** On true cliff pairs Qwen is numerically worst-but-three, but the paired SD is
0.373 and the result is **not** established. The cliff endpoint is unusable for decision-making at
this sample size; see §8.

The interpretation worth taking seriously: a binary 1 µM objective gives the model no reason to
represent *how* potent a molecule is, and the pairs it inverts are exactly the ones where that
ordering is the only available signal. That is a **training-objective limitation**, and it is the
most directly actionable finding in this document.

---

## 5. Qwen fails on the same molecules as the fingerprint models

Per-molecule error indicators over the 638 shared rows:

| baseline | Qwen error | baseline error | both wrong | excess over independence | either wrong | φ |
|---|---|---|---|---|---|---|
| rf | 0.213 | 0.177 | 0.155 | +0.117 | 0.235 | **0.751** |
| xgb | 0.213 | 0.168 | 0.143 | +0.107 | 0.238 | 0.699 |
| tabpfn | 0.213 | 0.190 | 0.150 | +0.110 | 0.252 | 0.685 |
| chemberta_ft | 0.213 | 0.201 | 0.146 | +0.103 | 0.268 | 0.628 |
| molformer_frozen | 0.213 | 0.235 | 0.135 | +0.085 | 0.313 | 0.488 |

**[demonstrated]** Qwen's errors correlate with the random forest's at **φ = 0.751**, and the two
are jointly wrong 11.7 points more often than two independent models with those marginals would be.
A perfect per-molecule oracle choosing between Qwen and the RF would reach 15.5% error against the
RF's 17.3% — **1.8 points of headroom for a method that cannot exist.**

This closes off the most obvious cheap win. **An LLM + fingerprint ensemble has almost nothing to
recover on this dataset**, because the LLM is not failing on different chemistry; it is failing on
the same chemistry for the same reason (§3). It also argues that the limitation is in the **data**,
not the representation: two systems with nothing in common architecturally, one reading a 2048-bit
hash and one reading SMILES tokens with 9B parameters of chemical pretraining, agree on which
molecules are impossible.

---

## 6. The one place the LLM is ahead: it knows when it is wrong

Error rate when only the most confident fraction of each fold is kept, confidence = |p̂ − 0.5|.
Averaged over 200 random tie-breaks, because Qwen's stored log-odds are bf16-quantised and
molecules tie at the cut — the exact row-order sensitivity
[`determinism_2026-11-11.md`](determinism_2026-11-11.md) traced a 0.056 AUROC swing to. **The
tie-break SD is 0.000 at every seed, so this result does not depend on row order.**

| model | 20% | 40% | 60% | 80% | 100% |
|---|---|---|---|---|---|
| **qwen_qlora** | **0.021** | **0.063** | 0.130 | 0.163 | 0.207 |
| xgb | 0.060 | 0.079 | 0.095 | 0.111 | 0.162 |
| rf | 0.080 | 0.100 | 0.107 | 0.119 | 0.173 |
| logreg | 0.083 | 0.081 | 0.099 | 0.119 | 0.190 |
| chemprop | 0.199 | 0.197 | 0.220 | 0.229 | 0.247 |

Paired, at 20% coverage (positive = Qwen ahead):

| baseline | Δ | 95% CI | Qwen better | p |
|---|---|---|---|---|
| xgb | +0.039 | [−0.005, +0.084] | 4/10 | 0.188 |
| rf | +0.058 | [+0.014, +0.109] | 4/10 | 0.125 |
| logreg | +0.062 | [+0.022, +0.106] | 5/10 | 0.062 |
| tabpfn | +0.104 | [+0.034, +0.181] | 6/10 | **0.047** |
| molformer_frozen | +0.118 | [+0.043, +0.210] | 6/10 | **0.031** |
| chemprop | +0.177 | [+0.108, +0.258] | 10/10 | **0.002** |

**[demonstrated]** Qwen has the lowest selective-prediction error at 20% coverage of all eleven
models — 2.1% against 6.0% for the best baseline — and is significantly better than 4 of the 10.

> **[corrected 2026-11-16b]** "Significantly better than 4 of the 10" is unadjusted. Holm over the
> ten comparisons leaves **only Chemprop** (p_Holm = 0.020); the other nine land at p_Holm ≈ 0.28.
> The *ordering* — Qwen lowest of eleven at 2.1% — is unaffected, and so is the dissociation from
> Brier that follows. But the whole of §6 is now **hypothesis**, not demonstrated. Its status is
> unchanged in substance: the paragraph below already said the advantage was not established
> against the strongest baselines, and adjustment extends that to all of them.

**[hypothesis, and I want to be explicit about the weakness]** Against the two strongest baselines
it is **not** established. The mean difference against the RF excludes zero on the bootstrap, but
Qwen is better on only **4 of 10 seeds** and the sign test gives p = 0.125: the advantage comes
from a large margin on a minority of folds, not a consistent edge. That is precisely the pattern
this project has twice withdrawn claims over. It is a hypothesis with a clear decisive test, not a
finding.

Note the dissociation from §1: Qwen's **Brier score is the worst of the strong models while its
confidence *ranking* is the best.** Those are different properties — its probabilities are badly
scaled, but the order in which it doubts molecules is informative. That is the one genuinely
LLM-specific asset the diagnostic found, and it is also the one Jev's stated motivation (calibrated
decisions) points at.

---

## 7. Data limitations: two strata are unmeasurable, and the correction added hard molecules

### 7.1 The low-similarity stratum still cannot be tested

AUROC by maximum Tanimoto to the molecule's own training fold, scored per seed:

| band | molecules | rows | positives | seeds scorable | Qwen | rf | xgb |
|---|---|---|---|---|---|---|---|
| ≤ 0.3 | 11 | 16 | 2 | **2** | 0.500 | 0.500 | 0.000 |
| 0.3–0.4 | 16 | 17 | 1 | **0** | — | — | — |
| 0.4–0.5 | 29 | 33 | 14 | 4 | 0.650 | 0.812 | 0.400 |
| 0.5–0.7 | 172 | 211 | 112 | 10 | 0.824 | 0.847 | 0.905 |
| 0.7–1.0 | 238 | 361 | 255 | 10 | 0.842 | 0.845 | 0.887 |

**[demonstrated]** Below 0.4 Tanimoto there are 33 test rows with 3 positives, and **no seed at all
has both classes in the 0.3–0.4 band.** The "does the LLM generalize better to novel chemistry"
question that [`forgetting.md`](forgetting.md) chased to a halt on 631 molecules is **still
unanswerable on 720.** The correction added molecules, not distant chemistry. Any Phase 2 proposal
whose benefit is supposed to show up in this stratum is untestable and should not be run.

### 7.2 The molecules the correction introduced are genuinely harder for everyone

Extending `results/tg2v2_errors.csv`, which covers the ten baselines but not Qwen:

| group | molecules | Qwen error | rf | xgb |
|---|---|---|---|---|
| carried (unchanged labels) | 379 | 0.190 | 0.153 | 0.153 |
| new (admitted by the correction) | 49 | 0.310 | 0.268 | 0.239 |
| flipped (label changed, all 0→1) | 7 | 0.800 | 0.900 | 0.500 |

**[demonstrated]** Qwen is hurt by the corrected molecules in the same direction and roughly the
same degree as the baselines — 0.19 → 0.31 → 0.80. It is **not** differentially harmed, so the
label correction is not the explanation for its standing. The 7 flipped molecules defeat every
model and are 10 test rows; nothing can be concluded from them beyond "they are hard".

---

## 8. Implementation audit of the Jev training objective

I read `scripts/run_jev_qlora.py`, `src/models/jev_readout.py` and `src/models/jev_anchors.py`
against LLM-as-Jev (arXiv 2610.02076) as described in [`jev_research.md`](jev_research.md).

### What is correct

1. **The tree loss reduction is right.** For two single-digit options the paper's tree-structured
   listwise NLL is exactly cross-entropy over the "1"/"2" logits at the answer position, which is
   what `train_epoch` computes. The `assert` in `build_inputs` that each option digit is its own
   token is the right guard on that reduction.
2. **`gold_of` is correct under both option orders** (y=1 with potent-first → index 0 → digit "1";
   y=1 with potent-second → index 1 → digit "2").
3. **The KL anchor window indices are correct.** With P prompt tokens, A answer tokens and
   `n_prefill` prefill tokens, keeping the last `A + n_prefill + 1` logits puts window index 0 at
   global P − n_prefill − 1 (predicting the first prefill token, the reply start), the decision node
   at `n_prefill` (global P − 1, predicting the option digit), and `A + n_prefill` at global
   P + A − 1 (predicting the token after the closing bracket). Those are the three positions the
   paper anchors. The arithmetic is symbolic and checks out for any P, A and n_prefill.
4. **All three anchor terms are KL(p₀ ‖ p_θ)** in the stated direction, top-64-truncated as
   documented, with the legal-mass term clamped away from 0 and 1.
5. **The label-policy pinning works**: `tg2.require_tag` forces a `--tag` under `--policy exact`,
   so a corrected-policy run cannot silently overwrite a 631-molecule output.

### What is wrong or questionable

**(a) The documented readout claim is false, but the error is immaterial. [demonstrated]**
[`jev_qlora.md`](jev_qlora.md) says the fine-tune uses the "same prompt and readout as the zero-shot
probe". It does not. `jev_readout.option_logprobs` scores option k as the full-vocabulary log-prob
of the whole suffix `"k]"`; `run_jev_qlora.option_logits` uses the digit logit alone and drops the
`"]"` continuation. Algebraically the two log-odds differ by exactly
log P("]"|"1") − log P("]"|"2"), since the shared vocabulary denominator cancels.

I measured it. Epoch 0 of the QLoRA run is the untouched base model (adapter at B = 0) read out the
second way; `results/jev_tg2_scores_tg2v2.csv` is the same weights read out the first way. On the
**matched prompt** (SMILES + name, which is what the fine-tune uses): Spearman **0.91–0.98**, mean
ΔAUROC **−0.004**, worst |ΔAUROC| 0.060. **The two readouts are interchangeable in effect and no
conclusion is affected. The documentation should be corrected; the code need not be.**

A caution for anyone reading the same table: against the *SMILES-only* probe the apparent
disagreement is dramatic (Spearman 0.31–0.62, |ΔAUROC| up to 0.249) — but that comparison varies
the prompt and the readout together and is confounded. I nearly reported it as a finding. It is in
`results/qwen_diag_readout.csv` labelled, so it cannot be misread later.

**(b) The epoch-selection rule is the worst of four available rules. [hypothesis]**
`run_jev_qlora.py` keeps the epoch with the best **valid Brier**. Brier scores the *probability*,
and the stored score is an uncalibrated log-odds through a plain sigmoid, so the rule partly selects
for how well the raw logit happens to be scaled rather than for how well the model ranks. Recomputed
from `results/jev_qlora_epochs_tg2v2.csv` with no retraining:

| rule | mean test AUROC | vs. implemented rule |
|---|---|---|
| oracle (selects on test AUROC — not a usable rule, the ceiling) | 0.870 | +0.027 |
| best valid **AUROC** | 0.857 | +0.014 |
| last epoch (no selection at all) | 0.852 | +0.009 |
| **best valid Brier (implemented)** | **0.844** | — |

The implemented rule is beaten by *doing nothing*. It differs from the AUROC rule on 4 of 10 seeds
and loses 3 of those 4 (−0.058, −0.040, −0.052 against +0.015). With 4 informative seeds this is not
significant and I am **not** claiming +0.014; given §1's gap to XGBoost is 0.038, it is not nothing
either. It is **free to test** — re-selecting epochs needs only the saved per-epoch predictions.

**(c) Train/eval asymmetry in option order. [RESOLVED 2026-11-16b — it is a null]**

> Rescored, not retrained: `scripts/rescore_option_order.py` reloads each of the ten saved adapters
> and scores every valid/test molecule under each option order separately. The reload reproduces
> `results/jev_qlora_preds_tg2v2.csv` to max |diff| 0.0000 on all 20 (seed, fold) pairs, which is
> the check that makes the rest meaningful.
>
> **Fine-tuning removes the base model's position bias.** Test folds: AUROC 0.841 with "potent"
> listed first against 0.844 listed second (Wilcoxon p = 0.922); between-order Spearman 0.95–0.99;
> decisions flip on 3.7% of molecules (0.0–15.3% by seed). Order-averaging buys −0.007 AUROC
> against committing to whichever order turned out better per seed — and that comparison is
> optimistic by construction, since picking the better order after seeing test labels would be
> test-set tuning. So averaging is free, and it is no longer load-bearing.
>
> **Consequences.** The asymmetry is immaterial and needs no fix; P2's order-symmetrization
> component is withdrawn, which removes the doubling of its training cost. The pilot deliberately
> keeps the asymmetry *identical* across arms rather than fixing it, so an arm difference cannot be
> confounded with a readout change. Full table: `results/qwen_diag_order_asymmetry.csv`.
>
> One caveat retained: seed 7 flips 15.3% of its decisions and the per-seed log-odds shift ranges
> −1.62 to +1.17, so individual folds do carry bias. It just does not reach the ranking.

The original text, for the record:
Training shows each molecule **one** randomly chosen option order per epoch; evaluation averages the
log-odds over **both** orders. The model is therefore never trained under the symmetrized decision
rule it is scored with. [`jev_probe.md`](jev_probe.md) measured this bias as large in the base model
— listing "potent" first moved AUROC from 0.60 to 0.73, so it is not a constant offset. Whether it
survives fine-tuning cannot be read off the stored predictions, which keep only the averaged
log-odds. Resolving it needs a rescore, not a retrain.

**(d) A latent silent fallback.** If a seed's validation fold has fewer than 5 molecules, no
best-epoch snapshot is taken and the final epoch's adapter is used with no warning. The tg2v2
validation folds are 59–97 molecules, so **this never fired for any committed result** — but it is a
silent correctness fallback and should raise or log.

**(e) Deviation from the paper, documented and deliberate:** the paper trains 1 epoch, this runs 3–4
with validation selection. Noted for completeness, not a defect.

### Verdict

**The intended training objective is correctly implemented.** The tree loss, the anchors and the
option bookkeeping all match the paper. The defects are in the *scaffolding* around it — a wrong
sentence in the documentation, a selection rule that is probably costing a little accuracy, and an
unmeasured train/eval asymmetry. None of them explains a 0.038 AUROC gap to XGBoost, and none of
them undermines any published number.

---

## 9. What the evidence says about the three candidate explanations

The diagnostic was asked to distinguish data, representation and training-objective limitations.

| limitation | verdict | evidence |
|---|---|---|
| **Data** | **strongly supported** | Eleven architecturally unrelated models reproduce the same publication-prior mechanism at the same strength (§3). Qwen's and the RF's errors correlate at φ = 0.751 with only 1.8 points of oracle headroom (§5). Two whole strata — low similarity, flipped labels — are too small to measure at all (§7). |
| **Training objective** | **supported, specifically and narrowly** | Near-threshold pair accuracy of 0.388, below chance and significantly behind XGBoost (§4): the binary 1 µM objective gives the model no reason to represent potency *ordering*, and the pairs it inverts are exactly those where ordering is the only signal. The epoch rule is separately suboptimal (§8b). |
| **Representation** | **not supported as the binding constraint** | If SMILES-plus-pretraining were the weak link, the LLM should fail on *different* molecules than a 2048-bit hash. It fails on the same ones (§5). Qwen also already ranks above five learned chemical representations, four of them with a CI excluding zero (§1). |

And one asset the framing did not ask about: **Qwen's confidence ranks its own errors better than any
baseline's** (§6), while its probabilities are worse calibrated than any strong baseline's. A model
that is mediocre at ranking molecules but excellent at knowing which rankings to distrust is useful
for a screening cascade even without an AUROC win.

---

# Phase 2 — the three most promising LLM-specific improvements

Ordered by expected value. Each one targets a **demonstrated** failure, not a hypothesis.

## P1. Train the decision on the ordinal potency scale instead of the binary threshold

**Scientific motivation.** §4 is a direct measurement of what the binary objective discards. Qwen
inverts near-threshold pairs at 0.388 — below chance — and those are pairs of structurally similar
molecules whose only distinguishing signal is *how far* each sits from 1 µM. The project already
computes pIC50: `tg2.combined("regression", blank_qualifier="exact")` gives it for 663 of the 720,
and the other 57 are censored negatives their own bound places unambiguously (see Phase 3), so no
new curation is needed.
This is also the most faithful use of the Jev interface available to us: Jev's **Score** output type
is an ordered rubric of 2–10 levels read out as a probability-weighted value
([`jev_research.md`](jev_research.md)), and the project has proposed but never implemented it.

**Implementation.** Bin pIC50 into K = 5 ordered levels, keep the identical prompt and
`Best answer: [` prefill, list the levels as options 1–5, and train the same tree loss over 5 digit
logits instead of 2. Read out the probability-weighted level, then threshold at 1 µM so the headline
metric stays comparable to every existing result. The existing code supports this almost unchanged:
`option_logprobs` already asserts single-token options up to 9, and the training loss is already a
cross-entropy over a digit set.

**Difficulty: low.** `build_inputs`, `gold_of` and the option list generalize from 2 to K; the
ordinal binning is a new ~20-line loader function. No new dependency, no new data, no change to
splits or labels.

**Computational cost: the same as the current run, ≈ 14 min/seed** (813–833 s/seed measured on
tg2v2). Training cost is one forward pass at one position regardless of K. Evaluation needs a few
option-order permutations instead of 2; evaluation is a small fraction of the total.
**10 seeds ≈ 2.3 GPU-hours; 20 seeds ≈ 4.6.**

**Expected benefit.** Near-threshold pair accuracy from 0.388 toward the 0.52–0.54 the fingerprint
models reach. AUROC gain is **not** predicted and should not be the yardstick — thresholding an
ordinal prediction could even cost a little.

**How to test it fairly.** §8's negative control: the same ordinal training with the potency levels
**shuffled within the training fold**, which keeps K, the prompt, the parameter count and the
compute identical while destroying the ordering information. If the shuffled arm matches the real
one, the gain is from capacity or option-set size, not from potency ordering.

## P2. Make the selective-prediction edge decisive, and treat it as the deliverable

**Scientific motivation.** §6 is the only axis on which Qwen leads all eleven models, and it is
exactly what the Jev framing promises — calibrated decisions, not fluent text. It is also the
property a screening cascade actually consumes: [`uncertainty.md`](uncertainty.md) already
established that abstaining on low confidence cuts error 15.5% → 6.5% while abstaining on low
similarity does nothing. A model with the best confidence ranking is the right engine for that
cascade even at a 0.038 AUROC deficit.

**Implementation.** Three parts, all already built or trivial: (i) turn the **KL anchors back on**
(`--kl 1.0`, implemented and audited correct in §8) — they are the paper's calibration mechanism and
the 631-molecule run found +0.038 AUROC, 8/10 seeds, not significant; (ii) **temperature-scale on the
valid fold**, which [`calibration.md`](calibration.md) found works for the LLM specifically
(ΔECE −0.029, p = 0.010) where it fails for every fingerprint model; (iii) **symmetrize option order
during training** to remove §8c.

**Difficulty: low-to-moderate.** Everything but (iii) exists. (iii) is a one-line change to
`train_epoch` to average the loss over both orders — which doubles the training forward passes.

**Computational cost.** `--kl 1.0` roughly doubles per-step cost (a reference forward per example);
order symmetrization doubles it again. Budget **≈ 45–55 min/seed, so 20 seeds ≈ 15–18 GPU-hours.**
This is the expensive option.

**Expected benefit.** Turning the §6 hypothesis into a finding: error at 20% coverage below the
best baseline's 0.060 with a consistent per-seed sign.

**How to test it fairly.** Primary endpoint prespecified as **error at 20% coverage** (not AUROC),
with the three components run as separate arms so the credit is attributable rather than confounded.
Required: a per-seed sign test, not only a bootstrap on the mean — that is the specific weakness §6
flags.

## P3. Remove the publication prior as a learnable shortcut

**Scientific motivation.** §3 is the largest and best-established error mechanism in the whole
project, and §5 shows it is why all eleven models fail together. An LLM-specific remedy exists:
compute the loss on **within-publication pairs** (an active and an inactive from the same paper)
instead of on isolated molecules, so a model that predicts a paper's class balance earns nothing.
This is natural for a decision model — the option set becomes "which of these two is the potent
one?" — and has no fingerprint analogue of the same form.

**Implementation.** A pair sampler over the training fold grouped by `paper`, and a two-option
decision over the two molecules rather than over potency labels. Moderate: it is a new prompt
format, a new sampler, and the readout changes meaning.

**Computational cost.** Comparable per step; fewer usable examples (pairs need both classes within
one paper). **≈ 20 min/seed, 20 seeds ≈ 7 GPU-hours.**

**Expected benefit.** Better `paper_lopo` generalization at the probable cost of `scaffold` AUROC,
which rewards exploiting the prior.

**Why it is third despite targeting the biggest mechanism — and this is the deciding argument.**
Its benefit shows up on the `paper_lopo` protocol, and §§7–8 of
[`row_order_and_ranking_stability_2026-11-12.md`](row_order_and_ranking_stability_2026-11-12.md)
established that on that protocol **no model ordering survives its own perturbation floor**: every
pairwise difference is smaller than the floor, every publication-clustered interval crosses zero, and
single-seed `paper_lopo` numbers are explicitly not to be read as a model's score. **We cannot
currently evaluate P3 fairly.** Running it would produce a number nobody is allowed to interpret.
It should be preceded by work on the evaluation protocol, not by GPU time.

### Rejected, with reasons

- **LLM + fingerprint ensemble.** §5: φ = 0.751, 1.8 points of oracle headroom. Dead on arrival.
- **Anything targeting novel chemistry / low similarity.** §7.1: 33 test rows below 0.4 Tanimoto,
  3 positives, no seed with both classes in the 0.3–0.4 band. Untestable.
- **A bigger model or longer training.** [`overfitting_2026-11-10.md`](overfitting_2026-11-10.md)
  already located the Tier-1 gap as a capacity ceiling rather than overfitting; and §5 says the
  binding constraint is shared with a random forest, which more capacity will not move.

---

# Phase 3 — controlled experiment for P1 (ordinal potency objective)

**Not started. Awaiting approval.**

## Hypothesis

Training the Jev decision over ordered pIC50 levels rather than a binary 1 µM label improves the
model's discrimination of structurally similar molecules near the threshold, without loss of
thresholded ranking performance.

## Arms

All arms share the identical molecule set, splits, prompt, LoRA configuration, learning rate,
optimizer and epoch budget. Only the option set and the training target differ.

| arm | options | training target | purpose |
|---|---|---|---|
| **A — baseline** | 2 | binary, IC50 ≤ 1 µM | the existing run, **re-used, not re-trained** for seeds 0–9 |
| **B — ordinal** | 5 | pIC50 quintile level | the intervention |
| **C — shuffled-level control** | 5 | pIC50 level **permuted within the train fold** | negative control: isolates the ordering information from option-set size and capacity |
| **D — coarse control** | 5 | binary label mapped to levels 1 and 5 only | negative control: isolates ordering from "more options" alone |

Arms C and D are the controls that make a positive result meaningful. Without them, "5 options beat
2 options" is uninterpretable.

## Splits and data

**Unchanged, and this is a hard constraint.** The corrected 720-molecule set, `--policy exact`, the
same `chem.scaffold_split` seeds as `results/jev_qlora_preds_tg2v2.csv`, which are byte-identical to
the baselines' `scaffold` folds (`tests/test_qwen_diag.py`). No label is edited; the ordinal levels
are *derived* from the existing pIC50 column and the binary label remains the evaluation target.
The pIC50 binning is fit on **each training fold only** and applied to valid/test, so the bin edges
carry no test information.

**The censored negatives, which decide whether the arms are comparable at all.** 57 of the 720
molecules have no measured pIC50: they are the confirmed negatives `tg2.classification` admits from
a censored ">X µM" bound, and all 57 carry label 0. Arm A trains on all 720. If arm B trained only
on the 663 with a measured value, **the arms would differ in training data and not only in
objective**, and the experiment would be void — the 7.9% dropped would be entirely negatives.

They can be placed rather than dropped. The measured set's quintile edges are
pIC50 [3.00, 5.30, 5.92, 6.46, 6.89, 8.68], and every censored bound implies a pIC50 **ceiling** of
at most 5.0 (PubChem side: bounds 10–2000 µM, implied ≤ 5.0; ChEMBL side: implied 3.6–5.0). Since
5.0 < 5.30, **every censored negative provably belongs in the bottom quintile**, so assigning all 57
to level 1 is implied by the data rather than an imputation. Both arms then train on the same 720
molecules and the only difference is the objective.

This must be re-checked if K changes: at K = 10 the bottom decile edge may rise above 5.0, and the
placement stops being free.

## Seeds, and the one change to the protocol I am requesting

Arm A exists for seeds 0–9 only; **the ten baselines already cover seeds 10–19** on this protocol.
Extending Qwen to 20 seeds therefore costs 10 extra runs and halves the resolvable effect:

| endpoint | paired SD | MDE at n=10 | n=20 | n=40 |
|---|---|---|---|---|
| AUROC | 0.056 | 0.055 | **0.037** | 0.025 |
| near-threshold pair accuracy | 0.159 | 0.158 | **0.105** | 0.072 |
| error at 20% coverage | 0.072 | 0.071 | 0.047 | 0.033 |
| cliff pair accuracy | 0.373 | 0.371 | 0.247 | 0.170 |

(Paired two-sided t, α = 0.05, 80% power. The n = 10 AUROC figure of 0.055 agrees with the ±0.07 the
project has quoted for this design, which is the sanity check on the calculation.)

**Cliff-pair accuracy cannot be a primary endpoint at any affordable n** — its MDE at 40 seeds is
still 0.17. This is why §4's cliff row is labelled hypothesis and the near-threshold row is not.

**Requested protocol change, documented here as the constraint requires:** run arms A–D on **seeds
0–19**. This changes no label, no split definition and no baseline implementation — it adds seeds
from the same generator that the baselines already use. Arm A's seeds 0–9 are reused unchanged;
only seeds 10–19 of arm A are new.

## Endpoints, prespecified

1. **Primary: near-threshold pair accuracy** (arm B vs arm A, paired per seed). This is where the
   demonstrated deficit is and where the design has power. **Success: B − A ≥ +0.105** with the
   paired 95% CI excluding zero *and* a per-seed sign test p < 0.05. Both, because §6 is a worked
   example of a bootstrap mean and a sign test disagreeing.
2. **Co-primary: AUROC non-inferiority.** B must not be worse than A by more than 0.037. An
   improvement on pairs bought with a loss of ranking is not a win.
3. **Secondary: error at 20% coverage**, tie-break-averaged as in §6.
4. **Secondary: the §3 publication-prior correlations.** If P1 works for the stated reason, ρ(active
   fraction, FN rate) should weaken from −0.876. If it does not, the gain is real but the mechanism
   claimed is wrong, and that must be reported.

## Negative controls and falsification

- **Arm C ≈ arm B** ⇒ the gain is option-set size or capacity, not potency ordering. **P1 is
  withdrawn.**
- **Arm D ≈ arm B** ⇒ same conclusion by a second route.
- **Arm B improves pairs but loses > 0.037 AUROC** ⇒ reported as a trade-off, not an improvement.
- **Arm B improves nothing** ⇒ reported as a negative result, and the diagnostic's
  training-objective hypothesis (§9) is retired in favour of the data explanation.

## Uncertainty

Paired per-seed differences with a bootstrap over seeds **and** a Wilcoxon sign test, reported
together; publication-clustered intervals wherever a publication-level quantity is involved. No
pooling of folds followed by a molecule-level bootstrap, anywhere, for the reason §7 of the
row-order document gives.

## Independent evaluation

The baselines are **not** re-run or re-tuned: seeds 0–19 of all ten already exist in
`results/sota_preds_tg2v2.csv`. `scripts/analyse_qwen_errors.py` is the scoring path for every arm,
so the intervention cannot be scored by code written to favour it. `scripts/check_paper.py` must
still pass.

## Cost and gate

| stage | GPU time | gate |
|---|---|---|
| 0. Re-select epochs by valid AUROC from saved predictions (§8b) | **zero** | do first; it is free and may close a third of the gap to XGBoost |
| 1. Arm B, seeds 0–9 | ≈ 2.3 h | if near-threshold accuracy does not move at all, **stop** |
| 2. Arms C and D, seeds 0–9 | ≈ 4.6 h | if C ≈ B, **stop and withdraw** |
| 3. Arms A–D, seeds 10–19 | ≈ 9.2 h | only if stages 1–2 pass |

**Total if it runs to completion: ≈ 16 GPU-hours. Total if it fails at the first gate: ≈ 2.3.**
Stage 0 costs nothing and should be done regardless of whether P1 is approved.

---

## What this document does not do

- **No GPU training was run and none is scheduled.** Phases 2 and 3 are proposals.
- Phase 3 is designed for P1 only. P2 is costed but not designed; P3 is explicitly blocked on the
  `paper_lopo` resolution floor rather than on compute.
- ~~§8c (train/eval option-order asymmetry) is **unresolved**.~~ **Resolved 2026-11-16b by
  rescoring the saved adapters; it is a null.** See §8c and
  [`qwen_pilot_2026-11-16.md`](qwen_pilot_2026-11-16.md).
- `docs/jev_qlora.md`'s readout sentence is **wrong and still uncorrected** — §8a measures the error
  as immaterial, but the sentence should be fixed when that file is next touched.
- The §1 standing table supersedes `summary.md`'s headline for the corrected labels. **I have not
  edited `summary.md`**; it still reports the 631-molecule result, as the preservation constraint
  requires.
