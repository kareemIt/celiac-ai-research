# Research summary for supervisor review — one page

Kareem Itani · written 2026-11-05, revised 2026-11-11 · full manuscript: [`paper.md`](paper.md) ·
corrections ledger: [`audit_2026-11-05.md`](audit_2026-11-05.md)

*The 2026-11-11 revision rebuilds this around the corrected 720-molecule dataset, replaces the
headline comparison in §1, and adds §4 (the reproducibility diagnosis) and §6 (measurement
conflicts). Two findings are revised; none is withdrawn.*

*Current as of 2026-11-11 and still accurate on the central claim. It does not yet cover the
2026-11-16/18 work on the language-model arm — the deterministic 20-seed replacement (paper §5.23),
post-hoc calibration (§5.24), and three withdrawn directions. None of that changes the conclusion
here; all of it is summarised in [`../START_HERE.md`](../START_HERE.md).*

**We have not discovered a celiac disease treatment and make no such claim.** TG2 is the motivating
application; the contribution is about how molecular AI is evaluated.

## 1. The original question, and where the answer now stands

Can a locally fine-tuned ~9B language model rank candidate inhibitors of **transglutaminase 2**
(the enzyme that converts gluten peptides into the forms that trigger the celiac immune response)
better than standard cheminformatics?

**Still no — but a weaker "no" than I reported last week.** The original result, a tuned random
forest at AUROC 0.898 ± 0.057 against 0.850 ± 0.058 for the fine-tuned model (Δ −0.049, p = 0.007),
was computed on a dataset we have since found to be wrong (§2). On the corrected data, in the one
protocol where both have been re-run on shared folds, the language model trails **all four** cheap
baselines but is significantly behind **none** after multiplicity correction: it loses 9 of 10 folds
to XGBoost (Δ −0.038, Holm p = 1.00) and sits within noise of the random forest (Δ −0.011,
CI [−0.043, +0.021]). The direction survives; the clean significant result does not, and **the
original comparison has not been repeated in its own protocol on the corrected labels** — the
cheapest outstanding experiment we have (§8).

## 2. The dataset, and the defect we found in it

720 molecules with measured TG2 potency, from a published PubChem export plus ChEMBL. It was 631
until 2026-11-11, when reproducing someone else's work exposed a defect in *our own* label policy:
we discarded IC50 records whose activity qualifier was blank — 234 of 724 measurements — and then
labelled 8 molecules *inactive* on the strength of a ">" bound in the very record whose exact value
we had just thrown away. Correcting it added 89 molecules and flipped 8 labels
([`label_policy_fix_2026-11-11.md`](label_policy_fix_2026-11-11.md)). Replication targets, chosen in
advance and unaffected: **CDK2** (2,646 molecules, 351 publications) and **MAO-B** (5,840, 414).

## 3. Strongest findings, with status after the correction

1. **How you split the data decided the conclusion more often than which model you used.** Holding
   out whole *source publications* — each its own chemistry, measured in its own lab — costs more
   than the standard scaffold split: −0.068 AUROC on CDK2, −0.076 on MAO-B. **Unaffected.**
2. **Most of that collapse is an accounting artifact, not a generalisation failure.**
   Publication-held-out results are averaged per publication, random splits per molecule.
   Re-averaging the same predictions on the same unit recovers ~**92%** of CDK2's 0.169 protocol gap
   to within 0.013 AUROC. And **no assay in either dataset spans two publications**, so "new lab"
   and "new chemistry" are non-identifiable here — a structural limit, not a gap we can close.
   **Unaffected.** In my judgement this is the paper.
3. **No learned representation beats a fingerprint baseline, and the correction strengthened it.**
   Ten entrants over 20 shared scaffold folds: XGBoost 0.833, random forest 0.822, logistic
   regression 0.816, tabular foundation model 0.812, Chemprop last at 0.701. **Revised in one
   respect:** the random forest no longer *leads* — it is one of three indistinguishable baselines
   (0.011 gap, Holm p = 1.0) — and the LLM's one surviving advantage, best AUPRC in the study, is
   gone. The claim got stronger; the ranking got less certain.
4. **Calibration breaks under this shift; conformal prediction holds.** Standard conformal
   promised 90% coverage and gave 78.4% before correction; on corrected data it holds **0.912**
   with *more* informative sets (77.3% decisive, up from 65.9%). Post-hoc calibration moves error
   the wrong way for every model and **now for the LLM too**, so that claim loses its one exception.
   **Survived, strengthened.**
5. **The models are not overfitting, and the obvious check for it is worthless.** Refitting every
   configuration on all 572 folds, the in-sample-minus-out-of-fold gap is large everywhere
   (0.085–0.332) and uninformative: median in-sample AUROC is 0.975–0.997, because 2048 fingerprint
   bits against a few hundred molecules let any of these models separate the training labels
   outright. **Nothing shows a single committed test score to be optimistic.** **Unaffected.**

## 4. The reproducibility problem you flagged

A random forest's publication-held-out AUROC moved 0.056 between two runs I had reported as having
identical data, labels and splits. **It is not nondeterminism, and this project's earlier account
of it was wrong.** Repeating the whole fit–tune–score pass in one process is bit-exact, as are the
label table, the fingerprints and the splits (all hash-checked). What differs is the **stored row
order** of the two split files: 31 of 444 molecules gain a PubChem measurement under the corrected
policy and move between two blocks of the loader's output, changing 2,797 of 4,884 row positions. A
forest's bootstrap draws row *positions*, so the same seed builds a different forest. Both runs
reproduce exactly, every time.

The decisive evidence is a prediction that held: across that same re-run the two entrants whose
algorithms **cannot see row order** — frozen ChemBERTa-2 and logistic regression — moved by exactly
**0.000000**, while all eight that sample or stream rows moved. Thread nondeterminism predicts no
such split. Details in [`determinism_2026-11-11.md`](determinism_2026-11-11.md).

**Why this is more than a bug report.** The quantity worth publishing is not a noise tolerance but
a **resolution floor**: how large a difference this protocol can distinguish at all. Measured over
330 complete re-fits, repeating a run changes nothing (spread 0.0000 on every fold), reordering the
training rows moves the mean by **0.074**, and changing only the random seed moves it by **0.097**
— with single small folds moving by up to 0.56. The two published numbers turn out to sit at the two
ends of the row-order range. So the quantity to publish is a floor rather than the
bit-reproducibility tolerance the manuscript currently quotes in its place, and it bounds the
publication-held-out protocol from a second direction: the same conclusion as before, for an honest
reason.

**Measured properly, and the answer is worse than one number.** A 1,860-fit sweep (10 replicates ×
2 perturbations × 3 models × 2 protocols, 9.2 CPU-hours) put a floor on each cell rather than
quoting the 0.074 as a threshold. On `paper_lopo` the worst-case spread runs **0.035 to 0.108**
depending on the model, and the larger perturbation is row order for the random forest but the
estimator seed for XGBoost — so no single tolerance covers both. On `scaffold` the floors are 10×
tighter (0.006–0.012). The consequence: **none of the six pairwise differences among random forest,
XGBoost and logistic regression is resolvable on either protocol** — each one is smaller than its
own floor, and each publication-clustered interval crosses zero. On `paper_lopo` that is the
protocol being too imprecise; on `scaffold` it is the three models being genuinely equivalent, which
is the stronger statement and the one that matters. In 3 of 10 row-order permutations, logistic
regression is the best of the three. The paper's scaffold claims are untouched because they are
directional and far larger — Chemprop's −0.132 against XGBoost is 11× the scaffold floor.

**The single most important finding, in plain terms.** We checked the same six model comparisons
two ways. The defensible way treats each publication as one piece of evidence, because a
publication is one laboratory testing one family of related molecules — eleven publications, so
eleven pieces of evidence. The common way treats each individual molecule as its own evidence —
4,884 of them. **The common way reports four significant findings. The defensible way reports
none.** All four of the false ones say that logistic regression is worse than the tree models, and
all four come from counting 4,884 correlated predictions as 4,884 independent ones. This is not a
subtle statistical preference; it is the difference between a publishable claim and no claim, and
it is the mistake most readers of a leaderboard would make by default.

A second point follows from it, and it is the one that changes what we should do next. There are
two reasons a number here can be uncertain, and they are not the same: **the model is unstable**
(re-run it and it moves) and **the measurement is imprecise** (we only have eleven publications).
Repetition fixes the first and does nothing for the second. In our data the second is six to
seventy times larger. Logistic regression is the clearest case: it gives *exactly* the same answer
every single time, to four decimals, and it has the **widest** uncertainty of any model we tested.
A perfectly repeatable result is not a well-measured one. So the honest recommendation is not to
run the sweep for longer — more replicates answer the smaller question. **It is to get more
publications**, or to stop trying to order these three models at all.

Two supporting observations. **We tested the obvious remedy, and it does not work.** The suspicion
was that hyperparameter retuning drove the instability — the random forest's grid search picks
**all twelve** of its configurations at one point or another, none more than 20% of the time,
because its validation scores are nearly tied and the winner is decided by noise. So we re-ran the
entire sweep with each model pinned to a single configuration, same seeds, same row permutations,
same folds. It did not help. On the publication-held-out arm it made things **worse**: all six
model pairs then swap places across replicates, against three of six when retuning. On the scaffold
arm it halved a spread that was never the problem. Zero of twelve comparisons become significant
under either setting, so no conclusion moves. An earlier draft of this note said tuning was a large
part of the instability; the experiment contradicted that, and this is the corrected version. And
the canonical row ordering we installed last
week does **not** make the random forest stable — it was never going to. It makes two equivalent
datasets produce identical splits, which removes an accidental difference between files; the
model's sensitivity to the order of its own training rows is a property of the model, and it is
still there, still worth 0.085 of AUROC. Sorting the file does not choose the right forest, it just
chooses one.

## 5. Dataset-versioning safety

The corrected policy became the loader's default while every file in `results/` still described the
631-molecule set, so ~30 scripts would have computed on 720 molecules and written the answer into a
file whose name says 631 — silently. **All 37 such call sites across 24 scripts are now pinned
explicitly**, and `tests/test_label_policy_pinning.py` reads the source and fails on any unpinned
call, so a new script cannot reintroduce the hazard. `check_paper.py` recomputes 325 headline
numbers from `results/` and still passes, confirming nothing had drifted.

## 6. Measurement conflicts, traced as far as the records allow

15 molecules carry IC50 values spanning ≥ 1.5 log (widest 4.25), which a median treats as
replicates ([`ic50_conflicts_2026-11-11.md`](ic50_conflicts_2026-11-11.md)):

- **5 are fully explained and are not errors**: each is a purified-recombinant-enzyme IC50 against a
  **cell-based (HEK) IC50**, four from one paper — two different quantities, 30–100× apart in the
  expected direction. Our loader pools them, because its filter separates binding from functional
  assays but not recombinant from intracellular.
- **10 cannot be traced at all**: the PubChem export carries no assay id and no reference. The four
  widest spreads are among them; one shows a unit-confusion signature.
- **The uncomfortable number: for 12 of the 15 the aggregation rule decides the class label** — 2.1%
  of the dataset as irreducible label noise. **The median policy is unchanged**, deliberately, since
  no alternative is better evidenced for the untraceable ten.
- **Found while looking, and now resolved:** 13.3% of our usable ChEMBL TG2 rows (68 of 511) come
  from one assay that ChEMBL annotates to human TG2 while its own description is a Factor XIII-A
  protocol. Audited 2026-11-12: the **description** is wrong, not the target. The document reports
  both enzymes and both method texts are attached under both targets; the two series disagree on
  all 57 molecules they share (so neither is a copy of the other); and the one molecule with an
  independent TG2 IC50 from another document is reported at exactly that value (45 nM) by the
  suspect assay while its Factor XIII-A record is censored. No row deleted, no label changed. The
  evidence is one molecule wide, so a leave-it-out sensitivity arm is still owed —
  [`fxiiia_annotation_2026-11-12.md`](fxiiia_annotation_2026-11-12.md).

## 7. Negative results

A withdrawn novel-chemistry advantage (a pooling artefact, caught by our own audit); KL anchors
+0.038 AUROC at p = 0.127, and the forgetting they targeted did not reproduce; selectivity against
Factor XIII-A predictable inside *one* 69-molecule series and nowhere else; base Qwen does not hold
the labels (720 of 720 abstentions, including all 89 new molecules); ensembling does not beat its
best member; abstaining on similarity to the training set is **worse than abstaining at random**.
**No candidate shortlist has been produced and none is justified.**

## 8. What remains before submission

| | what | cost |
|---|---|---|
| 1 | **Re-run §1's comparison on corrected labels** in its own protocol — the project's opening claim is currently unsupported on the current dataset. Needs the target separation the other runners already have. | ~15 min CPU |
| 2 | **Publish each protocol's resolution floor** (§4) in place of the nondeterminism tolerance now quoted. | analysis only |
| 3 | **Figures**: all five are from the superseded 631-molecule set and none is publication-quality. Two regenerate by changing an input path. | half a day |
| 4 | **Length**: 33,800 words against a realistic 8,000–12,000; §8 Limitations alone is 3,800. My split: finding 3.2 is the paper, the six-failure catalogue is supplementary, the chemistry threads are a different paper. | — |
| 5 | Decide the median-aggregation question or state it as a bounded limitation. | — |

**Wet-lab validation** would need 16 untested compounds from the one series whose selectivity model
survives a cluster split, predictions committed beforehand (preregistered in
[`experimental_plan.md`](experimental_plan.md); success ≥ 0.5 Spearman, failure < 0.3). No laboratory
contacted, no compound ordered.

## 9. Venue, and the questions I need answered

***Journal of Cheminformatics*** first — it publishes evaluation methodology at length. *JCIM* is
the more selective alternative, needing the manuscript roughly halved.

1. **Is the decomposition (3.2) the paper, or too deflationary?** It reinterprets a result the field
   reports as a generalisation failure, which may read as a correction rather than a contribution.
2. **Is "no methodological novelty, but a useful empirical constraint" publishable**, or should we
   build something new first? Our own assessment is that the novelty is nil — group-aware conformal
   prediction exists, and Rakhshaninejad et al. (arXiv:2505.18890) ask a similar question with
   different groupings. What we add is the *publication* as grouping unit, the non-identifiability
   of assay and publication, and the aggregation decomposition.
3. **Does §4 belong in the paper as a finding, or in an appendix as hygiene?** The general lesson —
   a dataset change that alters no label still moved a tree ensemble by 0.056, and the models that
   cannot see row order are the control proving it — may be worth more than our TG2 numbers. But it
   is also a story about our own bug.
4. **Does the unresolved CDK2/MAO-B sign disagreement need a third replication target**, or is
   reporting it as a bound on the claim sufficient?

**Status:** ready for your review; not submission-ready. ~33,800 words, no venue chosen, figures
neither current nor publication-quality. **794 automated tests pass; 325 headline numbers recomputed
from `results/` and all 325 match.**
