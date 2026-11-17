# Publication-balanced weighting on the cheap baselines (CPU, 2026-11-17)

**No GPU was used. Nothing was trained on a GPU and no GPU training has been launched.** This is the
free pre-test of the design in
[`proposal_publication_balance_2026-11-17.md`](proposal_publication_balance_2026-11-17.md) §5, run on
random forest and XGBoost because they take a `sample_weight`, cost seconds, and have a *stronger*
publication class-prior dependence than Qwen (ρ = −0.959 and −0.916 against Qwen's −0.876).

Reproduce:

```bash
python scripts/run_weighted_baselines.py --models rf,xgb --seeds 10 --tuning shared
```

```bash
python scripts/analyse_weighted_baselines.py --tuning shared
```

Outputs: `results/pubbal_baselines.csv`, `pubbal_baselines_preds.csv`, `pubbal_{summary,paired,prior,within}.csv`.
Tests: `tests/test_weighted_baselines.py` (5), plus the 11 in `tests/test_pub_weights.py` that pin
the weighting itself.

## Method

| requirement | what was done |
|---|---|
| corrected dataset, frozen splits | `results/splits_tg2v2.csv`, scaffold protocol, seeds 0–9 — the committed folds every Qwen run was scored on |
| three arms | **A** unweighted · **E** publication-balanced · **F** arm E's exact weight multiset reassigned at random |
| identical hyperparameters and seeds | the configuration is selected once per (model, seed) on **arm A's** validation AUROC and reused unchanged by E and F. `--tuning per_arm` reruns selection inside each arm so the borrowed-configuration handicap is measured, not assumed |
| publication-clustered uncertainty | every interval resamples whole **publications**; molecules are never resampled and seeds are never treated as independent observations — they are used only for paired within-seed differences and for averaging inside a publication |
| FXIIIa sensitivity | CHEMBL5729393 removed from the **training** fold only; valid and test folds identical to the primary, so both are scored on the same molecules |

Selection uses validation AUROC — the rule frozen in `src/evaluation/epoch_rule.py` — and the
validation fold is scored **unweighted**, because a checkpoint should be judged on the distribution
the test fold is actually drawn from. Arm A reproduces the committed grid-tuned run exactly on the
seeds where the two selection rules agree (seed 0: 0.9231, seed 1: 0.7269, both matching
`results/sota_tg2v2.csv`), which is the sanity check that this is the same pipeline.

## 1. Primary: within-publication AUROC, paired by publication

The prespecified primary endpoint of the Qwen design. Molecules are ranked only against others from
the same publication, so the between-publication prior cannot contribute; a prior-only predictor
scores exactly 0.500 on it (§4 of the proposal).

| model | arm | Δ within-publication AUROC vs A | publication-clustered 95% CI | |
|---|---|---|---|---|
| rf | E balanced | **+0.050** | [−0.020, +0.081] | includes 0 |
| rf | F permuted | +0.015 | [−0.006, +0.046] | includes 0 |
| xgb | E balanced | **−0.027** | [−0.041, −0.008] | **excludes 0 — worse** |
| xgb | F permuted | −0.038 | [−0.066, +0.012] | includes 0 |

**Neither model shows a credible gain, and XGBoost is credibly harmed.** The harm is not specific to
publication balance: the permuted control is harmed at least as much (−0.038 against −0.027), which
is the signature of reweighting as such — a third of the effective sample size spent, and nothing
bought.

## 2. Global performance and error behaviour

Means over the ten scaffold seeds.

| model | arm | AUROC | AUPRC | within-pub AUROC | FN rate | FP rate | Brier | ECE | ESS share | no-paper mass |
|---|---|---|---|---|---|---|---|---|---|---|
| rf | A unweighted | 0.854 | 0.907 | 0.756 | 0.203 | 0.223 | 0.128 | 0.157 | 1.000 | 0.360 |
| rf | E balanced | **0.880** | **0.926** | 0.858 | 0.169 | 0.203 | 0.135 | 0.170 | 0.767 | 0.360 |
| rf | F permuted | 0.862 | 0.910 | **0.881** | 0.195 | 0.217 | 0.130 | 0.146 | 0.767 | 0.364 |
| xgb | A unweighted | 0.882 | 0.927 | 0.837 | 0.182 | 0.212 | 0.124 | 0.144 | 1.000 | 0.360 |
| xgb | E balanced | 0.881 | 0.924 | 0.818 | 0.154 | 0.223 | 0.129 | 0.154 | 0.767 | 0.360 |
| xgb | F permuted | 0.881 | 0.925 | 0.829 | 0.181 | 0.202 | 0.126 | 0.145 | 0.767 | 0.364 |

Paired per seed against arm A (confirmatory — seeds share molecules, so this is not the primary):

| model | arm | metric | Δ | sd | better on | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| rf | E | AUROC | +0.026 | 0.052 | 6/10 | 0.232 |
| rf | E | within-pub AUROC | +0.102 | **0.319** | 4/10 | 0.688 |
| rf | E | FN rate | −0.034 | 0.145 | 4/10 | 0.938 |
| rf | E | FP rate | −0.020 | 0.081 | 1/10 | 0.625 |
| rf | F | AUROC | +0.008 | 0.024 | 6/10 | 0.496 |
| rf | F | within-pub AUROC | +0.124 | 0.313 | 6/10 | 0.164 |
| xgb | E | AUROC | −0.001 | 0.018 | 5/10 | 0.846 |
| xgb | E | within-pub AUROC | −0.019 | 0.036 | 1/10 | 0.156 |

Two things to read carefully here.

**The random forest's +0.026 global AUROC is not evidence for publication balance.** Its paired sd is
0.052, it wins on 6 of 10 seeds, and the per-seed within-publication mean of +0.102 carries an sd of
0.319 — three times the effect. Worse, the permuted control moves in the same direction on both
endpoints (+0.008 global, +0.124 within-publication, 6/10). Whatever the random forest gains, the
control gains too.

**The two aggregations of the primary endpoint disagree, and that is a warning in itself.** Averaged
per seed, the permuted control's within-publication AUROC (0.881) is *higher* than the balanced
arm's (0.858); paired by publication, the balanced arm is ahead (+0.050 against +0.015). Both are
legitimate — the first weights each seed equally, the second each publication — and they disagree
because a seed's qualifying publications change with the fold. With 1–6 qualifying publications per
seed, neither aggregation is stable enough to carry a 0.02–0.05 effect, which is exactly what §1's
intervals say.

**I nearly reported the opposite.** The first two seeds alone gave random forest A 0.825 → E 0.917,
a +0.092 swing that looked like a clear effect. Over ten seeds it is +0.026 with the control moving
with it. The two-seed version is in the record only as this warning.

## 3. Publication class-prior dependence — unchanged

The Phase 1 statistic, pooled over seeds within each publication, with the arms' correlations paired
on a common resampled publication set so the *difference* gets an interval — which the Phase 1
version never had.

| model | arm | ρ (FN rate vs active fraction) | p | ρ (FP rate) | p | worst-fifth error share |
|---|---|---|---|---|---|---|
| rf | A unweighted | −0.916 | 0.0001 | +0.809 | 0.003 | 0.571 |
| rf | E balanced | −0.906 | 0.0001 | +0.795 | 0.003 | **0.188** |
| rf | F permuted | −0.916 | 0.0001 | +0.830 | 0.002 | 0.564 |
| xgb | A unweighted | −0.959 | 0.0000 | +0.880 | 0.0003 | 0.503 |
| xgb | E balanced | −0.963 | 0.0000 | +0.782 | 0.004 | 0.467 |
| xgb | F permuted | −0.979 | 0.0000 | +0.889 | 0.0001 | 0.484 |

Change in the FN-rate correlation against arm A, publications resampled in common:

| model | arm | Δρ | 95% CI |
|---|---|---|---|
| rf | E balanced | +0.017 | [0.000, +0.109] |
| rf | F permuted | 0.000 | [0.000, 0.000] |
| xgb | E balanced | −0.006 | [−0.162, +0.151] |
| xgb | F permuted | −0.029 | [−0.169, 0.000] |

**Balancing the class prior out of the training signal does not reduce the models' dependence on it
at all.** ρ moves by 0.017 for the random forest and −0.006 for XGBoost — in XGBoost's case in the
*wrong* direction — against correlations of −0.92 and −0.96. This is the central result of this
document.

A caveat on the instrument: ρ over 12 publication-level rates is coarse. Arm F's exact 0.000 with a
zero-width interval means the *ranking* of publications by FN rate is identical to arm A's in every
resampled draw, not that the predictions are identical — mean |Δp| between F and A is 0.023 for the
random forest, with 5 of 638 predictions unchanged. A blunt statistic can hide a small real change,
which is one more reason the within-publication AUROC in §1 is the primary and this is not.

**One thing did move.** The random forest's errors become much less concentrated by publication —
the worst fifth of publications carries **18.8%** of weighted errors under arm E against **57.1%**
under arm A, while the permuted control stays at 56.4%. So balancing does redistribute *where* the
random forest fails, specifically and not as a side effect of reweighting, without changing the
prior correlation and without a credible gain on the primary. That is the same partial signal arm B
showed in the ordinal pilot (§10.3 there), now reproduced on a different model class — and it is a
single statistic over 12 clusters with no interval, so it is a hypothesis.

## 4. Effective sample size and the molecules with no provenance

| quantity | value |
|---|---|
| training molecules per fold | 582 (576–604) |
| Kish effective sample size under arm E | 447, **76.7%** |
| cost of balancing | **23.3% of the effective sample size** |
| heaviest single weight | 8.0× (cap 10) |
| training molecules with no publication | **36.0%** |
| share of training *mass* held by those molecules, arm A | 0.360 |
| share of training mass held by those molecules, arm E | **0.360** |
| share, arm F (permuted) | 0.364 |

The unattributable third keeps its share of the training mass exactly, by design: it is not a
publication, it has no prior to balance, and it is left at weight 1 (pinned by
`test_no_paper_mass_share_is_reported_and_is_unchanged_by_balancing`). So arm E reaches 64% of the
training fold and spends 23% of its effective size to do it. On 582 molecules that is about 135
molecules' worth of information given up for no measured return.

This matters for interpreting the null two ways, and they cannot be separated with this data:
balancing may not work, or balancing 64% of the fold while paying 23% of the sample size may be a
trade this dataset cannot absorb. Arm F is the control that partly addresses it — it pays the
identical 23% with no balance and does no worse — which points at "does not work" rather than "paid
too much".

## 5. Was arm E handicapped by borrowing arm A's configuration? No

`--tuning per_arm` reruns the configuration search inside each arm, so each gets its own best
hyperparameters. The matched comparison is lost — arms now differ in two things — which is why this
is secondary, but it bounds the handicap.

| model | arm | primary Δ (shared config) | Δ with per-arm tuning |
|---|---|---|---|
| rf | E balanced | +0.050 [−0.020, +0.081] | +0.061 [−0.040, +0.111] |
| rf | F permuted | +0.015 [−0.006, +0.046] | −0.048 [−0.075, +0.005] |
| xgb | E balanced | **−0.027 [−0.041, −0.008]** | −0.024 [−0.037, +0.006] |
| xgb | F permuted | −0.038 [−0.066, +0.012] | −0.032 [−0.064, +0.034] |

Global AUROC under per-arm tuning: random forest 0.854 → **0.879** for arm E (0.853 for arm F),
XGBoost 0.882 → **0.876** (0.879 for F). Letting every arm tune for itself does not rescue the
intervention: the random forest's gain is unchanged within noise and still not credible, and
XGBoost still goes the wrong way. **The borrowed configuration is not the explanation for the null.**

Note that arm F's random-forest estimate flips sign between the two tuning modes (+0.015 to −0.048)
while nothing about arm F changed except which hyperparameters it was given. That is the size of the
hyperparameter-selection noise on this endpoint, and it is comparable to the effect being chased.

## 6. Sensitivity: training without CHEMBL5729393

The publication carrying 98.5% of the Factor XIII-A assay-description defect, and the one arm E
up-weights hardest (it is 86% active, so its nine inactives take the heaviest weights). Removed from
the **training** fold only — valid and test folds are byte-identical to the primary, so the two
analyses are scored on exactly the same molecules. **This is a sensitivity analysis, not the primary
result.**

| model | arm | primary Δ | Δ without CHEMBL5729393 in training |
|---|---|---|---|
| rf | E balanced | +0.050 [−0.020, +0.081] | **+0.012 [−0.057, +0.031]** |
| rf | F permuted | +0.015 [−0.006, +0.046] | −0.009 [−0.023, +0.006] |
| xgb | E balanced | **−0.027 [−0.041, −0.008]** | **−0.012 [−0.046, +0.002]** |
| xgb | F permuted | −0.038 [−0.066, +0.012] | −0.001 [−0.020, +0.024] |

Every effect, in both directions, **shrinks toward zero**. The random forest's +0.050 becomes +0.012
and XGBoost's one credible harm loses its significance. So the modest movement in the primary was
substantially carried by this single publication — the one with a known metadata defect and the most
extreme class balance in the dataset.

Two further observations from this arm, both unprompted by the hypothesis:

- Dropping it from training *helps* the unweighted baseline: the random forest's within-publication
  AUROC goes 0.756 → **0.861** and XGBoost's 0.837 → 0.812 (opposite directions), with global AUROC
  0.854 → 0.859 and 0.882 → 0.880. A 66-molecule, 86%-active publication is doing something
  substantial to what these models learn, and it is not obviously good.
- The unattributable share of training mass rises 0.360 → 0.396 simply because 66 attributable
  molecules left, which is worth remembering before reading any of this arm's numbers as a clean
  isolation of the publication.

## 7. Does this support, weaken, or leave unchanged the rationale for testing Qwen?

**It weakens it, substantially but not fatally, and it changes what the Qwen experiment would be
for.**

What the rationale was: Phase 1 found that every model reproduces its source publication's class
prior, and that this was the only finding to survive multiplicity adjustment. The proposal's bet was
that a sampling intervention could break that dependence in Qwen without costing accuracy.

What this experiment shows about that bet, on two models whose dependence is *stronger* than
Qwen's:

1. **The intervention does not touch the mechanism.** ρ moves from −0.916 to −0.906 (random forest)
   and −0.959 to −0.963 (XGBoost), with clustered intervals on the difference of [0.000, +0.109] and
   [−0.162, +0.151]. Balancing the class prior out of the training signal entirely does not make
   these models stop reproducing it. That is the strongest single piece of evidence here, and it is
   evidence against the hypothesis rather than merely absence of evidence for it.
2. **No credible gain on the primary endpoint, and one credible harm.** Random forest +0.050 with an
   interval crossing zero and a control moving with it; XGBoost −0.027 with an interval excluding
   zero.
3. **The null is not explained away by the obvious artefacts.** Not by borrowed hyperparameters
   (§5), not by the FXIIIa publication (§6, which shrinks effects further), and not by the sample-size
   cost, since arm F pays the identical 23% and does no worse.
4. **One thing genuinely changed**: the random forest's errors became much less concentrated by
   publication (worst-fifth share 0.571 → 0.188) specifically under real balancing and not under the
   permuted control. The *distribution* of failure moved even though the prior correlation and the
   ranking quality did not.

### Why this is not decisive against the Qwen experiment

The honest limits of transferring this result:

- **A random forest on Morgan fingerprints has no mechanism for reading a publication's identity.**
  It cannot know which paper a molecule came from except through the chemistry, so for these models
  "publication prior dependence" can only be chemotype-prior dependence. Qwen reads a textual prompt
  and has pretraining knowledge of this literature — Phase 1's own label-probe work exists because
  that is a live possibility. The mechanism may simply be a different mechanism in the two cases, in
  which case the intervention's failure here says little about there.
- **Sample weights in a tree ensemble and a per-example loss multiplier in gradient descent are not
  the same intervention.** Weighting changes which splits a forest finds; it changes the optimisation
  trajectory of a fine-tune. The second has more ways to work and more ways to fail.
- **This cannot be read as "the dependence is irreducible."** It is one weighting scheme, chosen for
  being the minimal change, tested on two model classes.

### What I would recommend

**Do not run the experiment as designed in §§3–7 of the proposal.** Its central promise was reducing
the prior dependence, and the cheapest available test of that promise returned a null on the
mechanism with an interval tight enough to matter, plus one credible harm.

Two alternatives, in order of what I would do:

1. **Test whether Qwen's dependence has a different mechanism first, for ~0 GPU-hours.** The
   random-forest result says chemotype-mediated prior dependence is not removable by weighting. If
   Qwen's dependence is *also* purely chemotype-mediated, the proposal is dead and no GPU time should
   be spent. That is checkable from predictions we already have: compare Qwen's per-publication error
   rates against the random forest's after conditioning on nearest-train-scaffold similarity, which
   is already computed in `results/qwen_diag_similarity.csv`. If Qwen's dependence survives that
   conditioning and the random forest's does not, the two mechanisms differ and the Qwen experiment
   is back on the table with a sharper hypothesis.
2. **If it is worth GPU time at all, change the endpoint before the arm.** The within-publication
   AUROC's resolution here (clustered half-widths of 0.01–0.06, per-seed sds of 0.3) is uncomfortably
   close to the effects being chased, and §5 shows hyperparameter noise alone moves it by 0.06. On
   720 molecules across 12 publications this endpoint may simply not be sharp enough for a 5.6-hour
   two-arm experiment, whatever the intervention.

The 5.6 GPU-hours stay unspent until one of those is settled. That is what the free experiment
bought.

