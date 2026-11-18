# Is Qwen's publication-prior dependence just chemical similarity? — 2026-11-17

**No GPU was used. No model was retrained. No prediction file was modified.** Everything below comes
from `results/jev_qlora_preds_tg2v2.csv` and `results/sota_preds_tg2v2.csv`, both already committed,
via `scripts/analyse_scaffold_conditioning.py` (outputs: `results/scaffold_cond_*.csv`, five new
files, nothing overwritten). Tests: `tests/test_scaffold_cond.py`.

> **Reproducibility of the Qwen arm — added 2026-11-18.** The Qwen predictions this document reads
> come from a run made **without `--deterministic`**, so they are not bit-reproducible: a
> deterministic re-run of seed 0 matches the base model exactly and then diverges, selecting a
> different epoch and moving test AUROC by 0.028
> ([`qwen_20_seed_feasibility_2026-11-17.md`](qwen_20_seed_feasibility_2026-11-17.md) §1). Every
> number here correctly describes that artifact, and the artifact is preserved.
>
> **Specific to this document:** the per-seed conditioning correlations for `qwen_qlora` are
> computed over ten seeds from that one draw. Their sign and magnitude (−0.876 to −0.977) are far
> enough from zero that a 0.03-scale shift in per-seed AUROC is unlikely to overturn the
> direction, but the interval widths are not an estimate of training-noise uncertainty — they
> describe seed sampling within one draw only.

## The question

[`docs/qwen_diagnostic_2026-11-16.md`](qwen_diagnostic_2026-11-16.md) §3 found that every model's
errors track each source publication's class prior — the one Phase 1 finding that survived
multiplicity adjustment. [`docs/weighted_baselines_2026-11-17.md`](weighted_baselines_2026-11-17.md)
then removed that prior from the random forest's and XGBoost's training signal and found their
dependence unchanged.

That leaves one argument for still testing the intervention on Qwen: **a fingerprint model cannot
read a publication's identity except through its chemistry.** For the baselines, "publication prior
dependence" can only *be* chemotype-prior dependence, so of course re-weighting publications does
nothing. Qwen reads a prompt, saw this literature in pretraining, and might carry a genuinely
different, source-level mechanism. If it does, the hypothesis survives the CPU null. If it does not,
there is no LLM-specific mechanism left for publication balancing to act on.

**The answer is that Qwen's error mechanism is indistinguishable from the fingerprint baselines' on
every statistic this dataset can compute, and the probe designed to tell them apart is not
identifiable here.**

All three models are scored on byte-identical test folds (asserted in `load_predictions`, pinned by
`tests/test_qwen_diag.py`), so every comparison is matched on molecules and folds: 435 distinct test
molecules over 10 scaffold seeds, 62.5% of rows attributable to a publication.

## 1 Reproduction first

The Phase 1 correlations recompute exactly (`scaffold_cond_prior.csv`; the equality is a test, not a
claim). The `bymol` column is the same statistic after collapsing each molecule to its mean error
over the seeds that scored it, so a molecule tested in ten folds counts once rather than ten times:

| model | ρ(FN rate, active fraction) | committed | by-molecule | ρ(FP rate) | committed | by-molecule |
|---|---|---|---|---|---|---|
| qwen_qlora | −0.876 | −0.876 | −0.924 | +0.781 | +0.781 | +0.773 |
| rf | −0.916 | −0.916 | −0.902 | +0.809 | +0.809 | +0.821 |
| xgb | −0.959 | −0.959 | −0.966 | +0.880 | +0.880 | +0.878 |

Two things to take from this. The statistic is not an artefact of fold composition — de-weighting
repeated molecules moves it by at most 0.048 and does not reorder the models. And **Qwen's
dependence was never the strongest**: on the pooled statistic it is the *weakest* of the three, and
on the by-molecule version it sits between them. 12 publications have ≥5 test molecules; 11 of them
have at least one active, so the FN correlation is computed on 11 points throughout.

## 2 Errors by nearest-train-scaffold similarity

Per-model error rates inside the five Tanimoto bands of `docs/generalization.md`, scored per seed and
averaged so no band is pooled across folds (`scaffold_cond_errors.csv`):

| band | molecules | qwen FN−FP | rf FN−FP | xgb FN−FP |
|---|---|---|---|---|
| (0.0, 0.3] | 11 | +0.889 | +1.000 | +0.963 |
| (0.3, 0.4] | 16 | 0.000 | 0.000 | +1.000 |
| (0.4, 0.5] | 29 | +0.551 | +0.627 | +0.387 |
| (0.5, 0.7] | 172 | +0.133 | +0.127 | +0.126 |
| (0.7, 1.0] | 238 | −0.101 | −0.145 | −0.139 |

> **[corrected 2026-11-17, same day]** The sentence below that Qwen's error rate is "uniformly the
> highest of the three" holds for these predictions but **not for the epoch rule now in force**.
> These were written under the superseded `valid_brier` rule; re-selecting the epoch under the frozen
> `valid_auroc` rule puts Qwen at 0.857 AUROC, **+0.003 ahead of the random forest** and ahead of it
> in both measurable similarity bands. The only durable gap is to XGBoost. See
> [`qwen_performance_gap_2026-11-17.md`](qwen_performance_gap_2026-11-17.md) §1. The §3–§5
> conclusions of this document are unaffected: they compare the publication-prior *association*
> across models, not their accuracy.

**The same profile in all three models.** Far from the training fold every model calls almost
everything inactive (FN rate 1.000 for all three in the lowest band); close to it the asymmetry
reverses and false positives dominate. Qwen's error rate is uniformly the highest of the three — it
is simply a worse model — but the *shape* is the baselines' shape, not a different one.

The (0.3, 0.4] row is 16 molecules with one active and should not be read as a result.

## 3 The prior test inside similarity strata — not identifiable

If the publication-prior association were purely a by-product of some publications sitting closer to
the training folds than others, then holding similarity roughly fixed should weaken it. Two strata
split at 0.4 Tanimoto — the project's own documented chance floor, so the cut is not chosen from this
analysis (`scaffold_cond_strata.csv`):

| stratum | publications ≥5 molecules | molecules | qwen ρ_FN [95% CI] | rf ρ_FN | xgb ρ_FN | identifiable |
|---|---|---|---|---|---|---|
| far (<0.4) | **1** | 6 | — | — | — | **no** |
| near (≥0.4) | 11 | 263 | −0.909 [−1.000, −0.513] | −0.878 | −0.976 | yes |

**The far stratum has one qualifying publication, so the conditioning cannot be done.** 96% of
attributed test molecules sit above 0.4 Tanimoto to their own training fold. There is no
low-similarity population here to compare against, for Qwen or for anything else. A Spearman on one
publication is not a weak estimate; it does not exist, and the code returns `nan` for it rather than
0 (a test pins that distinction).

Inside the near stratum the association is **unattenuated** for all three models, and the
publication-clustered interval on Qwen's ρ runs to −0.513 — wide, with 11 clusters, as expected.

## 4 Publication mean similarity partialled out

The publication-level version of the same idea: partial Spearman between a publication's active
fraction and its FN rate, with the publication's mean nearest-train Tanimoto partialled out of both.
Clustered bootstrap over publications; the Qwen-minus-baseline difference is drawn on the *same*
resampled publication sets for both models, so that interval is paired
(`scaffold_cond_partial.csv`):

| model | ρ_FN | partial ρ | 95% CI | attenuation | Δ vs Qwen (paired) |
|---|---|---|---|---|---|
| qwen_qlora | −0.924 | −0.977 | [−0.998, −0.824] | +0.053 | — |
| rf | −0.902 | −0.910 | [−0.995, −0.659] | +0.008 | −0.067 [−0.255, +0.034] |
| xgb | −0.966 | −0.963 | [−1.000, −0.752] | −0.003 | −0.014 [−0.200, +0.125] |

**Attenuation is zero to within noise for every model, Qwen included** — conditioning on similarity
removes none of the association anywhere. And the paired Qwen-minus-baseline differences are small
with intervals spanning zero: Qwen's dependence is not measurably stronger or weaker than a
fingerprint model's once similarity is accounted for.

Read that second result in both directions. It is not evidence that the mechanisms are the same; with
11 clusters the interval is 0.29 wide and would not have detected a difference of 0.2. It is evidence
that **this dataset cannot distinguish them**, which is a fact about the dataset and will not improve
by spending GPU hours on it.

## 5 The 36% with no provenance

Molecules with no publication attribution cannot enter any test above — a publication class prior is
undefined for a molecule with no publication. So the question is whether they are a different
population that the conclusions silently exclude (`scaffold_cond_provenance.csv`):

| | molecules | active fraction | mean max-Tanimoto | share <0.4 | qwen error | rf error | xgb error |
|---|---|---|---|---|---|---|---|
| attributed | 282 | 0.617 | 0.702 | 4.0% | 0.201 | 0.165 | 0.160 |
| unattributable | 153 | 0.577 | 0.697 | 6.3% | 0.234 | 0.197 | 0.180 |

Nearly the same population: similarity to the training folds differs by 0.005, class balance by
0.040. The unattributable molecules are slightly harder for every model (+0.033, +0.032, +0.020 error
rate) — **by the same margin in all three**, which is what matters here. They do not change the
conclusion, and the ordering of the three models is identical on both subsets.

## 6 What this does and does not establish

Every number above is a **descriptive association**. Nothing here is causal, and no analysis on this
dataset can be:

- Similarity to the training fold and a publication's class balance are two properties of the same
  chemistry. Partialling one out of the other does not separate "reads the publication" from "reads
  the chemotype the publication contains".
- Assays are perfectly nested inside publications — 0 of 21 span more than one
  ([`proposal §1.3`](proposal_publication_balance_2026-11-17.md)) — so publication, assay and
  chemotype cannot be told apart at all.
- 7 of 12 publications share no Murcko scaffold with any other.
- 12 clusters. Every interval here is wide, and §3's key comparison has one cluster on one side.

**There is no evidence of an additional source-group effect in Qwen.** There is also no evidence
against one of moderate size, because the probe is underpowered and, in the stratum that would have
been decisive, undefined.

## 7 Recommendation: withdraw publication balancing as a Qwen research direction

Of the three outcomes:

**Withdraw it.** That is the recommendation, on three grounds taken together:

1. The intervention demonstrably fails on the mechanism we *can* measure — it left both baselines'
   prior dependence unchanged and credibly harmed XGBoost's within-publication ranking
   ([`weighted_baselines §3`](weighted_baselines_2026-11-17.md)).
2. The one argument for expecting Qwen to differ was that it might have a source-level mechanism a
   fingerprint model cannot have. Searched for here, and not found: Qwen's dependence is the weakest
   of the three on the pooled statistic, has the same similarity profile, attenuates by the same
   nothing under conditioning, and differs from the baselines by −0.067 [−0.255, +0.034].
3. The conditioning probe cannot be sharpened on this data. 96% of test molecules are near their
   training fold and the far stratum holds one publication, so the comparison that would distinguish
   the mechanisms is unavailable at any level of effort.

I am not recommending the third outcome ("retain the hypothesis, acknowledge the dataset cannot
distinguish the mechanisms") even though its second clause is literally true and §4 says so, because
in practice retaining a hypothesis this dataset provably cannot test is withdrawal with extra steps —
and the one way to find out would be to spend the 5.6 GPU-hours on an experiment whose result would
be uninterpretable either way. **No GPU spending is justified by these results.** The design in
`proposal_publication_balance_2026-11-17.md` §§3–7 should stay unrun.

The second outcome — redesigning around a more specific LLM-related mechanism — is the one worth
keeping open, but it needs a *mechanism*, not a re-scoped version of this one. Two candidates this
analysis makes more attractive than publication balancing, both cheap and neither requiring the
publication story:

- **Qwen is worse everywhere, not worse somewhere.** §2 shows its error rate above every baseline in
  every similarity band with the same shape. That is a capacity or readout problem, consistent with
  the tier-1 overfitting result and the readout correction in `jev_qlora.md`, and it is diagnosable
  on existing predictions.
- **The dataset's resolution floor, not the model.** The within-publication endpoint's clustered
  half-widths here are 0.01–0.06 against ~0.06 of hyperparameter-selection noise. On 720 molecules
  across 12 publications it is worth settling whether *any* two-arm experiment of this size can
  resolve the effects being chased, before designing another one.

## What is reusable

`scripts/analyse_scaffold_conditioning.py` imports Phase 1's `load_predictions`,
`publication_errors`, `nearest_train_similarity`, `SIM_EDGES` and `THRESHOLD` unchanged, so it
cannot drift from the diagnostic it extends. `cluster_boot` is a generic publication-clustered
bootstrap that accepts a fixed draw array, which is how any two models here get a paired interval.
