# What is actually limiting the Qwen arm, and the three interventions the evidence supports

Kareem Itani · 2026-11-23 · new analysis reproduced with `python scripts/analyse_qwen_surface.py`

Runs on committed predictions. **No model was retrained, no GPU was used, no label, split or
baseline was changed, and nothing in `results/` was overwritten** — the new outputs are
`results/qwen_surface_*.csv`. Everything else here is a re-reading of work already in the
repository, and each claim points at the document that owns it.

This supersedes the Phase 2/3 proposal list in
[`qwen_diagnostic_2026-11-16.md`](qwen_diagnostic_2026-11-16.md), **all three of whose proposals
have since been run or withdrawn**. It does not supersede that document's diagnostics, which stand.

---

## 0. The three previous proposals are closed

Before proposing anything, the obvious failure mode is proposing what was already done.

| proposal | status | where |
|---|---|---|
| P1 ordinal potency objective | **run; null, and a bounded one** — "an effect larger than ~0.07 AUROC does not exist" rather than "we failed to find one". The shuffled control collapses (p_Holm ≈ 1e-4) while the coarse control matches the ordinal arm almost exactly, which localises the null to the potency granularity itself. The apparent near-threshold gain was matched and exceeded by the shuffled control | [`qwen_pilot_2026-11-16.md`](qwen_pilot_2026-11-16.md) §§8.2, 8.5, 11 |
| P2 selective prediction + calibration | **run; partly positive, then withdrawn as an asset.** Post-hoc calibration gives significant Brier and log-loss gains and a null on ECE (§5.24); the selective-prediction edge, tested as a real cascade, is a no-op — on the molecules Qwen accepts it and both baselines classify every single one identically | [`qwen_calibration_det20_2026-11-18.md`](qwen_calibration_det20_2026-11-18.md), [`qwen_selective_cascade_2026-11-17.md`](qwen_selective_cascade_2026-11-17.md) |
| P3 remove the publication prior | **withdrawn before any GPU time.** Pre-tested free on rf/xgb: leaves their publication class-prior dependence unchanged (ρ −0.92 → −0.91, −0.96 → −0.96); and the deciding scaffold-similarity stratum holds one publication | [`weighted_baselines_2026-11-17.md`](weighted_baselines_2026-11-17.md), [`scaffold_conditioning_2026-11-17.md`](scaffold_conditioning_2026-11-17.md) |

Also already closed, and not to be re-proposed:

- **LLM + fingerprint ensemble** — φ = 0.751 between Qwen's and the RF's errors, 1.8 points of
  oracle headroom (diagnostic §5).
- **Anything evaluated on novel chemistry** — 33 test rows below 0.4 Tanimoto with 3 positives, and
  no seed with both classes in the 0.3–0.4 band (diagnostic §7.1). Untestable, not unpromising.
- **More capacity or longer training** — [`overfitting_2026-11-10.md`](overfitting_2026-11-10.md)
  located the Tier-1 gap as a capacity ceiling rather than overfitting, and the binding constraint
  is shared with a random forest.
- **ACANet-style activity-cliff training on TG2** — assessed and declined on 2026-11-11: the cliff
  penalty is large and significant under `scaffold` but **not significant on `paper_lopo` on any of
  the three targets** (0 of 40, 0 of 15, 1 of 5), so it would improve the arm that is not broken
  ([`acanet_assessment_2026-11-11.md`](acanet_assessment_2026-11-11.md)).

---

## 1. New evidence: the model is not reading the string superficially

The question "is Qwen learning chemistry or surface text patterns" has never been measured here. It
is measurable from stored predictions, and it needs a reference, because SMILES surface features
are *not* independent of chemistry — a longer string is a bigger molecule, and in this dataset
bigger molecules are more often potent. So the same lexical features (character count, digits,
branch and ring syntax, bond symbols, bracket count — no chemistry whatever) are used to explain
three different targets, out-of-fold, grouped by seed.

**Out-of-fold R², 638 paired test rows, seeds 0–9** (`results/qwen_surface_explained.csv`):

| target | lexical features | real descriptors |
|---|---|---|
| **the true label** (the ceiling) | **0.053** | 0.162 |
| logreg's output | 0.154 | 0.123 |
| rf's output | 0.172 | 0.234 |
| **qwen_qlora's output** | **0.214** | 0.274 |
| xgb's output | **0.247** | 0.277 |

**[demonstrated] Qwen is not distinctively superficial.** Its predictions are more predictable from
string shape than the label is (0.214 against 0.053) — but so are XGBoost's, *more so* (0.247), and
XGBoost cannot see the string at all; it sees a 2048-bit hashed substructure bag. What the table
shows is a property of the dataset and of every model on it: all four lean on molecular size and
complexity considerably harder than the label justifies. That is the same conclusion as diagnostic
§3 and §5, reached from the opposite direction, and it is a **negative result for the
representation hypothesis** — the specific hypothesis that an LLM reading SMILES tokens is being
misled by the tokens.

For each model, real descriptors explain its output better than lexical ones do. Qwen's gap
(0.274 vs 0.214) is of the same shape as the random forest's (0.234 vs 0.172).

**Error against molecular size** (`results/qwen_surface_correlations.csv`, point-biserial, paired
over seeds): every model's errors *decrease* as molecules get larger and more flexible
(rot_bonds: rf −0.19, xgb −0.14, logreg −0.12, **Qwen −0.10**). Qwen has the weakest size
dependence of the four. There is no complexity pathology specific to the LLM.

---

## 2. The seven questions, answered against the evidence

| # | question | answer | basis |
|---|---|---|---|
| 1 | meaningful chemistry or superficial text? | **Not superficial, and not distinctively so.** Real descriptors beat lexical ones for its output, and XGBoost's output is *more* lexically predictable | §1 above |
| 2 | sensitivity to alternative valid SMILES | **Measured 2026-11-23: broken.** 16.4% of decisions flip when the string is rewritten, against 4.1% for the untuned base model (p = 0.003). Roughly half of fine-tuning's AUROC gain does not survive the rewrite | [`qwen_smiles_invariance_2026-11-23.md`](qwen_smiles_invariance_2026-11-23.md) |
| 3 | disproportionate trouble with unfamiliar scaffolds | **Not answerable on this dataset, for anyone.** 33 test rows below 0.4 Tanimoto, 3 positives, no seed with both classes in the 0.3–0.4 band | diagnostic §7.1 |
| 4 | small structural changes, large activity differences | **Worse than XGBoost descriptively, not significantly.** Near-threshold pair accuracy 0.388 vs 0.542; but not significantly below chance (p = 0.30), and the XGBoost gap does not survive Holm (p = 0.312). ~45 pair-scorings per seed | diagnostic §4 and its 11-16b correction |
| 5 | what are the errors associated with? | **Training-data structure, overwhelmingly.** Error rate tracks the source publication's own class balance at ρ = −0.88 (FN) and +0.78 (FP) — the same strength as rf and xgb. Worst fifth of publications carries 38% of error mass on 16.8% of rows. Not complexity (§1), not class imbalance (FN−FP = −0.015, the most balanced of the strong models) | diagnostic §§2, 3, 5 |
| 6 | could representation or fine-tuning be improved? | **The objective, narrowly: yes. The representation: no evidence it is the binding constraint.** The epoch-selection rule was the clearest defect and is already fixed and frozen | diagnostic §8b, §5.23 |
| 7 | is the training objective limiting generalization? | **Partly, and less than it looked.** The mechanistic argument that a binary 1 µM objective cannot represent potency ordering is sound — but the ordinal fix was run and did not help, which is evidence *against* this being the binding constraint | [`qwen_pilot_2026-11-16.md`](qwen_pilot_2026-11-16.md) |

**The synthesis.** Four independent lines — error correlation with the RF at φ = 0.751, the shared
publication-prior mechanism at equal strength across eleven architectures, the null from the
ordinal objective, and the lexical probe above — all point the same way: **the binding constraint
is the dataset, not the model's representation or its objective.** 720 molecules from a few dozen
publications, where each publication's internal class balance is the strongest available signal,
is a problem on which a 9B language model and a random forest fail on the same molecules for the
same reason.

That is an uncomfortable conclusion for a project whose stated goal is improving the LLM, and it is
the one the evidence supports. The three proposals below are therefore ranked by **what they would
teach us**, with honest notes on how likely each is to improve the headline metric — which, for all
three, is "not very".

---

## 3. A blocking fact: the corrected-label adapters do not exist

`checkpoints/` holds nine directories, **all of them 631-molecule (v1) runs**:
`jev_qlora_combined`, `_combined_kl0`, `_combined_kl1`, `_det_kl0`, `_det_kl1`, `_repro1..3`,
`qlora_smoke`. There is no `jev_qlora_tg2v2/` and no `tg2v2_det20/`.

Two consequences, both of which change what the next experiment can be:

1. **`scripts/rescore_option_order.py` cannot run today.** It reads
   `checkpoints/jev_qlora_tg2v2/seed{seed}`, which is gone. Any diagnostic of the
   corrected-label model that works by reloading weights — SMILES invariance among them — needs a
   **retrain first**, not inference.
2. **The §5.23 arm's reproducibility rests entirely on determinism, not on retained artifacts.**
   That is exactly what the paper claims (§4.6: the adapters rebuild bit-exactly), so this is not a
   contradiction — but it means "reuse existing checkpoints wherever possible" is not available for
   the corrected-label arm. Regenerating one seed is ≈ 14 min of GPU; the full 20-seed arm is
   ≈ 6.8 GPU-hours.

This is why the SMILES-invariance question (#2) is open: it is cheap in principle and not cheap
here.

---

# The three proposed interventions, ranked

Ranked by scientific value per GPU-hour. **None is started. All need approval.**

## I1. Measure SMILES representation invariance, then augment only if it is broken

**Rank 1 — and the measurement half is now done (2026-11-23): invariance is broken, and
fine-tuning is what broke it. The intervention is live.**

**The weakness it addresses.** A canonical SMILES is one of many valid strings for the same
molecule. If the fine-tune's output moves when the string is rewritten, the model has learned
string-specific regularities rather than molecular ones, and its effective training set is smaller
than 720 molecules. Randomized-SMILES augmentation is the standard remedy.

**Supporting evidence from our experiments.** **The measurement was run on 2026-11-23 and
invariance is broken** — see [`qwen_smiles_invariance_2026-11-23.md`](qwen_smiles_invariance_2026-11-23.md).
Both prespecified criteria are met: Spearman 0.784 against the 0.90 bar, decision flips 16.4%
against the 10% bar, where the project's own null precedent is 0.95–0.99 and 3.7%. The base-model
control shows fine-tuning *introduced* the instability (+12.2 points of flip rate, p = 0.003), and
roughly half of the +0.131 AUROC that fine-tuning buys on canonical SMILES does not survive
rewriting the string.

This reverses the prior stated when the measurement was proposed. §1's lexical probe found Qwen's
output *less* surface-predictable than XGBoost's, which looked like evidence against. Both hold:
the probe asks whether string shape predicts the output, invariance asks whether the same molecule
gets the same answer, and a model can pass the first and fail the second.

**The intervention is therefore the only Qwen-side proposal in this project's history to rest on a
demonstrated weakness in this model before being run.** It is still subject to the caveats in that
document — v1 adapters, 3 seeds, one family of rewritings.

**Published research.** Bjerrum's SMILES enumeration (arXiv 1703.07076) and Schwaller et al.'s
augmentation results established that randomized SMILES act as data augmentation for
string-based molecular models; Tetko et al. (*Nat. Commun.* 2020) report augmentation as the
largest single factor in transformer-based property prediction. **These are references to verify
before citing** — this project's standard is that every reference is checked against the publisher
record, and I have not done that here.

**Implementation complexity: low for the measurement, moderate for the intervention.** The
measurement is a new prompt-builder that emits `Chem.MolToSmiles(m, doRandom=True, canonical=False)`
with a fixed RNG, plus the existing rescore harness. The intervention is a training-time loader
change.

**Computational cost.**
- *Measurement, v1 adapters (recommended first step): ≈ 15 GPU-minutes.* The nine existing
  checkpoints are 631-molecule models, but invariance is a property of the model, not of the label
  policy, so a pilot on `jev_qlora_det_kl0` answers "does this phenomenon exist at all" with no
  training whatever.
- *Measurement, corrected-label arm: ≈ 2.3 GPU-hours* (retrain 10 seeds at ~14 min, then rescore).
- *Intervention, if warranted: ≈ 2.3–4.6 GPU-hours* for 10–20 seeds at unchanged per-step cost.

**Data-leakage risk: low, with one trap.** Augmentation must be applied to the **training fold
only**. Augmenting valid or test would let one molecule appear many times in an evaluation fold and
inflate every metric. The split is by molecule, so a randomized string of a training molecule
appearing in test would be outright leakage; the loader must generate variants after the split, not
before.

**Controlled design.** Arm A: the frozen §5.23 run, reused not retrained. Arm B: identical, with
*k* randomized SMILES per training molecule. Arm C (the control that makes B interpretable): *k*
**copies of the canonical SMILES** per training molecule — same number of gradient steps, same
effective epoch count, no new strings. Without C, "augmentation helped" is indistinguishable from
"more steps helped". Frozen folds, no test-label tuning, epoch rule frozen as in §5.23.

**Success / failure criteria.** *Measurement:* report mean |Δ log-odds| and Spearman between
canonical and randomized scorings, and the fraction of molecules whose decision flips. Precedent
from this project: the option-order rescore found Spearman 0.95–0.99 and 3.7% decision flips and
was called a null. **Invariance is "broken" if Spearman < 0.90 or decision flips > 10%.** Below
that, do not run the intervention. *Intervention:* primary endpoint paired ΔAUROC against arm A over
20 seeds with a per-seed sign test, prespecified; success is a CI excluding zero **and** a
consistent sign, which is the bar two withdrawn claims in this project failed.

---

## I2. Replace the decision objective with a within-publication pairwise ranking loss

**Rank 2 — biggest mechanism, but we still cannot evaluate it, and that has not changed.**

**The weakness it addresses.** The single best-established error mechanism in the project: every
model predicts the source publication's class prior rather than reading the molecule (ρ = −0.88 /
+0.78 for Qwen; the same for rf and xgb). A loss computed over *pairs drawn from the same
publication* — "which of these two is the potent one?" — pays nothing for knowing the paper's class
balance.

**Supporting evidence.** Diagnostic §3 (the mechanism), §5 (it is why all eleven models fail
together), and §5.20 of the paper. This is the strongest evidence base of the three.

**Why it is nonetheless rank 2.** Its benefit appears on `paper_lopo`, and
[`row_order_and_ranking_stability_2026-11-12.md`](row_order_and_ranking_stability_2026-11-12.md)
§§7–8 established that on that protocol **no model ordering survives its own perturbation floor**:
every pairwise difference is smaller than the floor, every publication-clustered interval crosses
zero, and single-seed `paper_lopo` numbers are explicitly not to be read as a model's score. This
was the deciding argument against P3 in November and **nothing since has changed it.** Running this
produces a number nobody is licensed to interpret.

**What would unblock it — and the honest caveat that nearly sinks it.** The pairwise formulation has
an endpoint that does not need `paper_lopo`: within-publication pair accuracy, scorable on the
frozen scaffold folds, and the quantity the loss directly optimises. But
[`scaffold_conditioning_2026-11-17.md`](scaffold_conditioning_2026-11-17.md) already measured that
endpoint's resolution on this dataset and found **clustered half-widths of 0.01–0.06 against about
0.06 of hyperparameter-selection noise** — so the rescue endpoint is itself at the noise floor. The
ordinal pilot's power analysis says the same thing from the other side: the n = 20 minimum
detectable effect is 0.047, against observed effects of ~0.02.

Note also that this is **not** the withdrawn proposal. What was withdrawn on 2026-11-17 is
*publication balancing* — reweighting training examples so publications contribute equal class
priors — on the grounds that it leaves the mechanism untouched in the cheap baselines and that the
deciding stratum holds one publication. A pairwise loss is a different intervention against the
same mechanism. The third ground for that withdrawal, that this dataset cannot test the effect,
applies to both.

**The precondition this implies**, which that document recommends in as many words and which I
endorse: before designing another two-arm Qwen experiment, settle whether *any* two-arm experiment
at this dataset's size can resolve the effects being chased. That is a cheap analysis on existing
predictions, not a GPU run, and it would price I1 and I2 properly rather than after the fact.

**Implementation complexity: moderate.** A pair sampler grouped by `paper` over the training fold,
a two-molecule prompt, and a readout whose meaning changes. The option bookkeeping (`build_inputs`,
`gold_of`) generalises, as the ordinal pilot showed.

**Computational cost: ≈ 20 min/seed, so ≈ 3.3 GPU-hours for 10 seeds**, fewer usable examples since
a pair needs both classes inside one publication.

**Data-leakage risk: moderate, and specific.** Pairs must be formed within the training fold only.
A pair spanning the train/test boundary would put a test molecule in a training prompt — the most
direct leakage available in this design. A test must assert that no sampled pair contains a
non-training molecule.

**Success / failure criteria.** Primary: within-publication pair accuracy on the frozen scaffold
folds, paired per seed against arm A, with a per-seed sign test. Secondary and explicitly *not*
the yardstick: scaffold AUROC, which rewards exploiting the prior and may fall. Failure: pair
accuracy not improved, or improved only via a scaffold-AUROC loss larger than the pair gain.

---

## I3. Give the model a structural representation alongside the SMILES string

**Rank 3 — weakest evidential support of the three; included because the user asked for structural
integration to be assessed, and the assessment is that the evidence does not currently justify it.**

**The weakness it would address.** That SMILES is a poor interface to molecular structure, so the
model never sees rings, stereochemistry or substructure adjacency directly.

**Supporting evidence from our experiments: this is the problem.** §1 above finds no evidence the
string is the limiting interface. Diagnostic §5 finds Qwen failing on the *same* molecules as a
fingerprint model — if the representation were the binding constraint, the failures should diverge.
Diagnostic §1 finds Qwen already ahead of five learned chemical representations including two
graph networks. The honest statement is that **this intervention targets a weakness we have looked
for and not found.**

**Published research.** The text+graph multimodal literature (MolT5, Text2Mol, and the GNN-adapter
line) reports gains on larger benchmarks. The relevant counter-evidence is in our own
`state_of_the_art_comparison.md`: GNN embeddings were the weakest family, and Chemprop is last of
eleven here at 0.701.

**Implementation complexity: high.** A new encoder, a projection into the LLM's embedding space,
and a training schedule for it. This is the only one of the three that is a research project rather
than a loader or loss change.

**Computational cost: ≈ 10–20 GPU-hours** including the encoder, with real risk of a tuning spiral.

**Data-leakage risk: moderate-to-high, and under-appreciated.** Any pretrained molecular encoder
must be audited for TG2 exposure. `state_of_the_art_comparison.md` already flags exactly this for
CLAMP, which is trained on PubChem assay data that very likely includes TG2 — direct label leakage.
An encoder with the same provenance would silently import it.

**Controlled design.** Frozen folds; arm A reused; arm B SMILES + structural embedding; arm C the
structural embedding with **shuffled molecule assignment**, which keeps the parameter count and the
compute while destroying the correspondence — the same control pattern that made the ordinal pilot
interpretable.

**Success / failure criteria.** Paired ΔAUROC over 20 seeds with a per-seed sign test, and arm C
must *not* match arm B. Given the cost, a prespecified futility rule is appropriate: stop after 5
seeds if the paired mean is below +0.01.

---

## Recommendation

**Done 2026-11-23, and it came back broken.** The I1 measurement ran on the v1 adapters in about
10 GPU-minutes. Both prespecified criteria are met and the base-model control attributes the
instability to fine-tuning. **I1's intervention is now the clear next experiment**, and it is the
only one of the three whose motivating weakness has been demonstrated in this model.

**Do not start I3** on current evidence.

The honest caveat on the recommendation: the measurement is on the v1 adapters, because the
corrected-label ones do not exist. Confirming it on the §5.23 arm costs a retrain (≈ 2.3 GPU-hours
for 10 seeds) and should probably be folded into the intervention run rather than paid separately —
arm A of the design below has to be retrained anyway to be scored on rewritten strings.

A caution that applies to all three, and the honest summary of §2: the evidence says the binding
constraint is the dataset. The realistic expected effect of any of these on headline AUROC is
small, and the project's own base rate is the relevant prior — of five Qwen-side interventions
carried to a conclusion, **none improved discrimination**: KL anchors (not established, §5.5),
ordinal potency levels (bounded null), publication balancing (withdrawn before GPU time),
the selective-prediction cascade (withdrawn as a no-op), and post-hoc calibration, which is the
only partial success and improves the probabilities while leaving every molecule ranked exactly
where it was (§5.24). Their value is in what they settle, not in what they are likely to win.
