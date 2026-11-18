# Which TG2 conclusions survive the label correction, and which are simply unresolvable

**Date:** 2026-11-11
**Scope:** every TG2 claim the 631 → 720 label correction could touch, plus the figures.
**Inputs:** `results/sota_tg2v2.csv`, `results/tg2v2_{ranking,paired,errors}.csv`,
`results/cliff_ranking_tg2v2_*.csv`, `results/uncertainty_*_tg2v2.csv`,
`results/calibration_tg2v2_*.csv`, `results/jev_qlora_tg2_tg2v2.csv`,
`results/rf_repeats_paper_lopo.csv`
**Machine check:** `scripts/check_paper.py` recomputes 325 headline numbers from `results/` and all
325 match the manuscript. 794 tests pass. So what follows is about *warrant*, not arithmetic.

This supersedes the status table in `docs/tg2v2_sweep_2026-11-11.md` §5, which was written before
the Qwen re-fit (§9 there), the §5.6 re-run (§11 there) and the determinism correction
([`determinism_2026-11-11.md`](determinism_2026-11-11.md)).

## 1. The three-way split

| | claim | status |
|---|---|---|
| **Survived** | learned representations do not beat fingerprint baselines | **strengthened.** Margins larger: Chemprop −0.132 against XGBoost; 34 of 135 pairs significant after Holm against fewer on v1 |
| | activity cliffs are harder for every model | **strengthened.** 30 of 30 model-arm comparisons worse under the source definition, 4 Holm-significant against 2 on v1 |
| | conformal prediction holds its coverage under scaffold shift | **strengthened.** 0.912 against a 0.90 target (v1 0.922), mean set size 1.227 (1.318), 77.3% decisive (65.9%) |
| | post-hoc calibration fails under scaffold shift | **strengthened**, and now unconditional (see below) |
| | selective prediction works on ensemble agreement, fails on similarity | **strengthened.** Similarity-based abstention is now *worse than random* at 4 of 10 coverage levels; on v1 it was merely useless |
| | the ensemble does not beat its best member | survived (+0.019 against the random forest, p = 0.135) |
| | base Qwen does not hold the labels | **extended.** 720 of 720 abstentions, including all 89 newly admitted molecules — the subset the v1 claim had no evidence about |
| | publication-held-out evaluation is inconclusive | survived, and §4 below gives it a better reason |
| **Changed** | *the random forest* wins | **revised.** One of three indistinguishable baselines; the 0.011 gap to XGBoost gives Holm p = 1.0 |
| | Qwen QLoRA holds the best AUPRC in the study | **withdrawn.** 0.894 unpaired but behind every cheap baseline once seeds are matched; §5.10's one standing qualification is gone |
| | temperature scaling works on the fine-tuned LLM (§5.6's one exception) | **withdrawn.** ΔECE −0.029 (p = 0.010) → +0.007 (p = 0.759), and its fitted temperature shows the same unidentifiability as the fingerprint models (2.06 ± 1.38, range 0.23–5.09) |
| | TabPFN still works below the 0.4 applicability floor | **withdrawn as noise.** 0.804 → 0.283 in the same band, a −0.521 swing while the band grew 25 → 32 molecules. The floor claim is now more uniform than the exception that qualified it |
| **Uncertain** | §5.2's headline (random forest beats the fine-tuned LLM, Δ −0.049, p = 0.007) | **not re-run in its own protocol.** See §3 |
| | §5.13, §5.16 (abstention and hierarchical conformal under publication shift) | **not re-run**, and correctly so: their input is the same experiment in a different row order |
| | §5.14, §5.17 (publication-shift mechanism) | **not reached** by the correction at all |
| | anything resting on a `paper_lopo` difference below ~0.07 | **unresolvable on this dataset.** See §4 |

## 2. The four areas flagged for particular attention

**False negatives on the relabelled molecules — real, and thin.** The 8 molecules whose labels
flipped 0 → 1 are missed rather than over-called: across all ten entrants there is **not one false
positive on them**, every error is a false negative. The random forest gets 11 of its 14 test
appearances wrong (0.786) against 0.208 on carried molecules, a paired difference of +0.563
[0.245, 0.850]; TabPFN (+0.411) and XGBoost (+0.337) also exclude zero. **Read as direction, not
effect size:** 8 molecules, 14 test appearances across 20 seeds, and intervals unadjusted over
twenty comparisons, of which only the random forest's would survive correction. The suggestive part
is that the three baselines topping the ranking are the three worst at recognising them.

The 89 *added* molecules are not harder (every interval spans zero) but the models err on them in
the opposite direction: 68.6% are active, false-positive rates run 0.44–0.67 against 0.20–0.32 on
carried molecules, and false-negative rates fall to 0.07–0.14. Only 2 of the 90 corrected molecules
reaching a test fold are wrong for every entrant on every appearance, so the group is not a pocket
of mislabelled chemistry.

**Activity cliffs — survived, with a definition caveat already in the manuscript.** The result is
strongest on the scaffold arms and the headline "30 of 30 worse" is specific to the source
(`three_test`) definition: under `morgan_only_0.7` only 4 of 10 entrants are worse on `paper_lopo`,
and no definition gives a Holm-significant result on that arm. §5.18 prints all definitions side by
side and §8 already records that one of the three tests dominates, so this is documented rather than
hidden. The interesting movement is the random forest's cliff ranking accuracy falling 0.776 → 0.682
while its accuracy on distant pairs is unchanged (0.879 → 0.881) — the model leaning hardest on the
local neighbourhood is the one the corrected labels punish, pointing the same way as the
false-negative result above.

**Conformal prediction — the project's clearest success, and the correction strengthened it.**
Coverage 0.912 at α = 0.1 (target 0.90), 0.856 at α = 0.2 (target 0.80), Mondrian 0.928, with the
random-split control on target rather than above it (0.896 / 0.804). That contrast is the evidence
that the method is absorbing shift by widening sets rather than being miscalibrated.

**Model rankings — the least certain thing in the sweep.** The top four on `scaffold` span 0.021
AUROC (0.833 / 0.822 / 0.816 / 0.812) while per-fold standard deviations are 0.106–0.115 and no
pair among them is significant after Holm. The ranking *of the top four* should not be reported as a
result; what is a result is that all four beat every learned representation. The leader change from
random forest to XGBoost is a 0.011 gap on a test returning p = 1.0, and on `scaffold_pub` the three
cheap baselines agree to three decimals (0.863).

## 3. The one gap that is cheap to close

**§5.2 is the project's opening claim and it has not been re-run on the corrected labels.** Its
numbers (random forest 0.898 ± 0.057, Qwen QLoRA 0.850 ± 0.058, Δ −0.049, 95% CI [−0.076, −0.021],
p = 0.007, 10 scaffold seeds) come from `run_tuned_baselines.py` and `run_jev_qlora.py`, and there
is no v2 counterpart of `results/tuned_baselines_tg2.csv`.

What exists instead is the sweep's paired comparison, on a different protocol: Qwen minus the random
forest is −0.011 [−0.043, +0.021] on the ten shared folds, and Qwen minus XGBoost is −0.038
[−0.073, −0.008], 1 of 10 folds won, raw p = 0.037 but Holm p = 1.00 over the protocol's 55 pairs.
So the direction holds and the significance does not.

Closing it needs the target separation the other runners already have — `run_tuned_baselines.py` is
currently pinned to `"drop"` with no `--policy` — plus about 15 minutes of CPU. Qwen's corrected fit
already exists (`results/jev_qlora_tg2_tg2v2.csv`, 10 seeds — but see the note below), and §7 of the sweep established that
the QLoRA runner's own split derivation reproduces the sweep's scaffold folds on 20 of 20 seeds, so
the comparison would be paired on identical folds. **It is the highest-value outstanding experiment
in the project and the cheapest.**

> **Added 2026-11-18: "already exists" is not "can be regenerated."** The Qwen fit cited above was
> made **without `--deterministic`** and is not reproducible
> ([`qwen_20_seed_feasibility_2026-11-17.md`](qwen_20_seed_feasibility_2026-11-17.md)), so it is an
> archived artifact rather than a regenerable one. This does not change the argument — the
> comparison really would be paired on identical folds, and the split-derivation agreement on 20 of
> 20 seeds is independently verified and unaffected — but it does change the cost of *losing* the
> file, which cannot be recovered by re-running, and it means the Qwen side of that comparison
> would inherit the arm's ~0.028 AUROC run-to-run uncertainty.

## 4. What nondeterminism does and does not excuse

The 0.056 that prompted this review is **not nondeterminism** — it is sensitivity to the stored row
order of the split file, and it is exactly reproducible
([`determinism_2026-11-11.md`](determinism_2026-11-11.md)). That changes how the uncertainty should
be reported:

- **Nothing in the paper is unreliable because the machine is noisy.** The CPU pipeline is bit-exact
  on repetition, and the GPU training nondeterminism of §5.4 was diagnosed and fixed in October.
- **But `paper_lopo` has a resolution floor well above the differences people would want to read
  from it.** Over 330 complete re-fits: repeating a run moves nothing (spread 0.0000 on every
  fold); reordering the training rows moves the mean by **0.0744**; changing only the estimator's
  `random_state`, with data, labels and folds fixed, moves it by **0.0970**. Single small folds move
  far more — 0.5000 and 0.5625 on the folds holding eleven and ten test molecules. The protocol's
  per-entrant standard deviations of 0.17–0.31 over ten folds say the same thing. **Any `paper_lopo`
  comparison below roughly 0.07 is not resolvable, whatever its p-value.**
- **Superseded 2026-11-13, in the direction of being worse.** The "roughly 0.07" above was one
  model's one arm, and a 1,860-fit sweep
  ([`row_order_and_ranking_stability_2026-11-12.md`](row_order_and_ranking_stability_2026-11-12.md)
  §7) measured the floor per model, protocol and arm instead: **0.0350–0.1084** worst case on
  `paper_lopo`, **0.0063–0.0116** on `scaffold`, 0.0000 for logistic regression, which can see
  neither perturbation. Row order is the larger perturbation for the random forest and the estimator
  seed for XGBoost, so a single pooled tolerance would be wrong for one of them whichever value it
  took. The 0.07 should not be cited as a threshold.
- **Extended 2026-11-13, and the strongest version of the point.** The follow-up analysis of the
  same sweep ([`row_order_and_ranking_stability_2026-11-12.md`](row_order_and_ranking_stability_2026-11-12.md)
  §8) adds four things the floor table alone does not say. (i) **The unresolvability is not an
  AUROC artefact** — re-ranking the same 1,860 fits on AUPRC, MCC and Brier gives *different modal
  orderings*, with the top model changing in 10 of 16 (metric, protocol, arm) cells; MCC and Brier
  put XGBoost first on `scaffold` where AUROC puts the random forest. (ii) **Pooling the folds and
  bootstrapping over molecules turns four of the six baseline comparisons significant**, all four
  claiming logistic regression is worse than the tree models, where the publication-clustered
  bootstrap finds none. Resampling molecules *within* folds changes the intervals by only 1.08×, so
  the dependence that matters is between publication means, not within a series. (iii) **Tuning is
  not the culprit, though it looked like one**: the random forest's 12-configuration grid selects
  all 12 across the scaffold replicates at a 20% modal share, but a second 1,860-fit sweep pinning
  each model to its modal configuration (§9 there) does **not** reduce the instability — on
  `paper_lopo` all six pairs then reverse sign, against three of six when retuning. Zero of twelve
  publication-clustered intervals exclude zero under either condition, so the conclusion is
  unchanged. (iv) **Replication cannot fix any of it** — averaging each
  molecule's prediction over all ten replicates gains at most 0.0084 AUROC, and the sampling error
  (SE 0.062 on `paper_lopo`) is six to seventy times the algorithmic error and does not fall with
  replicate count. At the measured spread, resolving a 0.05 paired difference would need **22 to 36
  publications** against the eleven TG2 has.
- **The scaffold arms are not affected at this scale**, which is why they carry the paper's claims —
  but their precision is not the same thing as power. The same sweep found that **none of the six
  pairwise differences among the random forest, XGBoost and logistic regression is resolvable on
  `scaffold` either**, because the differences (0.004–0.010) are smaller than even the tight scaffold
  floor (0.012). That is a statement about the models being equivalent rather than the protocol being
  noisy, and it is what the revised "random forest wins" entry in §1 asserts — now on a floor
  argument rather than a p-value.
- **The honest reporting change** is to publish that floor per protocol rather than the
  bit-reproducibility tolerance the manuscript currently offers, which measures a real but far
  smaller effect (~1e-3, from tie-flips in repeated scoring of one fitted forest).

## 5. Figures

**All five figures are drawn from the superseded 631-molecule set** and none is at publication
quality. `scripts/make_figures.py` reads the untagged result files and was last run 2026-11-03,
before the correction. Appendix B of the manuscript now states this per figure, with what a
regeneration would cost: Figures 3 and 4 need only an input-path change (the v2 files exist),
Figure 1 needs new plotting code for a different schema, Figure 2 needs v2 counterparts that were
never run, and Figure 5 is correctly v1 because §5.5 is a v1 result. **No figure contradicts the
text; they are simply unlabelled as to version, which Appendix B now fixes.**

## 6. References

53 references, 43 carrying the ✓ mark from the 2026-10-29 verification pass. The ten unmarked are
eight canonical method references (Guo, Vovk, Bemis–Murcko, Butina, LoRA, RDKit, Baell, Brenk) and
two added in the 2026-11-10 literature pass, each carrying its DOI, its PMID and an explicit note
that the citation was verified while the full text was paywalled. The ✓ convention was simply not
extended past 2026-10-29; §11 now says so, rather than leaving a stale date to imply otherwise.
