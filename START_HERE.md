# Start here

A map of this project, written for someone returning to it after a gap — or reading it for the
first time. `README.md` covers the original environment setup; this covers what the work became.

## What the project actually found

It began as "can a local 9B language model predict TG2 inhibitors better than cheminformatics?"
The answer is no — in direction on both datasets, though the clean significant version of it
(a tuned random forest ahead by 0.049 AUROC, p = 0.007) was measured on the superseded
631-molecule set and has not been re-run on the corrected 720; on the corrected data the language
model trails all four cheap baselines and is significantly behind none. The durable result is
methodological: **on small, literature-derived bioactivity datasets, the evaluation protocol
decided the conclusion more often than the model did.** Four distinct failures were documented on
TG2 and three were reproduced on two unrelated targets.

Two of our own positive findings were withdrawn after auditing. That is the point of the project,
not an embarrassment to it.

## Two phases, kept apart

**The evaluation phase is closed** (2026-11-25). `docs/paper.md` is at revision 6, the LLM and
SMILES-augmentation threads are finished and written up, and no further GPU work on it is planned.

**A drug-discovery phase has started**, with its own data, its own versioning and its own
directory — the objective is candidate molecules that inhibit human TG2, not benchmark scores.
**Stage D2 is complete: read [`docs/discovery_stage_d2_2026-11-25.md`](docs/discovery_stage_d2_2026-11-25.md)
first.** It carries the verified counts (843 structures, 803 constitutions, 337 new), the
identity-resolved curated dataset, the per-endpoint tables, the leakage-checked evaluation
protocols, the patent transcription, and the finding that the 0.4 Tanimoto gate is a Morgan
number whose effect is on ranking rather than on accuracy. Its predecessor
[`docs/discovery_feasibility_2026-11-25.md`](docs/discovery_feasibility_2026-11-25.md) is the
Stage D1 survey:
it reports what new experimental data exists (304 new human TG2 molecules, 190 of them
quantitatively labelled, almost all from BindingDB and from measurement types the evaluation
pipeline excludes — ChEMBL has **no** new human TG2 records), what can be modelled on it, and a
staged roadmap **awaiting approval**. Nothing in it has been trained or screened. Its data is in
`data/discovery/`, versioned `v1`, and `data/raw/` was not written to.

## Read in this order

| | document | what it is |
|---|---|---|
| 1 | [`docs/professor_summary.md`](docs/professor_summary.md) | the one-page version — **start here** |
| 2 | [`docs/paper.md`](docs/paper.md) | the full write-up, ~34,000 words, eleven sections plus two appendices. §10.3 is its own status and blocking items |
| 3 | [`docs/data.md`](docs/data.md) | provenance and validation. **Read before trusting any number** |
| 4 | [`docs/summary.md`](docs/summary.md) | the old index. **Superseded** — 631-molecule numbers, kept as a record of 2026-10-29 |

Then, by theme:

**Evaluation methodology (the main contribution)**
- [`docs/second_target.md`](docs/second_target.md) — do the failures reproduce on CDK2 and MAO-B?
- [`docs/reproducibility.md`](docs/reproducibility.md) — why two identical runs disagreed
- [`docs/forgetting.md`](docs/forgetting.md) — KL anchors, and a withdrawn hypothesis

**The chemistry**
- [`docs/selectivity.md`](docs/selectivity.md) — TG2 vs FXIII-A, first attempt
- [`docs/covalent.md`](docs/covalent.md) — kinact/Ki and covalent mechanism
- [`docs/screening_prep.md`](docs/screening_prep.md) — unit recovery, +45 new molecules
- [`docs/zed1227_analysis.md`](docs/zed1227_analysis.md) — the clinical compound as a reference
- [`docs/adme_analysis.md`](docs/adme_analysis.md) — intestinal exposure and ADME, and one withdrawn claim

**The language model itself (2026-11-16/18) — this thread is now closed; see the summary below it**
- [`docs/qwen_diagnostic_2026-11-16.md`](docs/qwen_diagnostic_2026-11-16.md) — eleven diagnostics on
  why the fine-tune fails. One finding survives multiplicity adjustment: every model reproduces each
  source publication's class prior rather than reading the molecule
- [`docs/qwen_pilot_2026-11-16.md`](docs/qwen_pilot_2026-11-16.md) — training on ordered potency
  levels instead of the binary label. **It does not help**, over ten matched seeds, and a coarse
  control localises the null to the granularity itself
- [`docs/proposal_publication_balance_2026-11-17.md`](docs/proposal_publication_balance_2026-11-17.md)
  — designed and costed, then **withdrawn before it ran** by the two documents below it. Kept as a
  record of the reasoning, not as a live plan
- [`docs/weighted_baselines_2026-11-17.md`](docs/weighted_baselines_2026-11-17.md) — the same
  intervention pre-tested for free on random forest and XGBoost. It leaves their publication
  class-prior dependence unchanged (ρ −0.92 → −0.91, −0.96 → −0.96) and harms XGBoost's
  within-publication ranking
- [`docs/scaffold_conditioning_2026-11-17.md`](docs/scaffold_conditioning_2026-11-17.md) — is Qwen's
  publication-prior dependence anything a fingerprint model does not already have? No evidence that
  it is, and the probe that would decide it has one publication in the deciding stratum.
  **Publication balancing is withdrawn as a Qwen direction; no GPU spending is justified**
- [`docs/qwen_performance_gap_2026-11-17.md`](docs/qwen_performance_gap_2026-11-17.md) — where the
  LLM's remaining deficit actually lives. A third of it was the superseded epoch rule; under the
  frozen rule Qwen **matches the random forest** and trails only XGBoost by 0.025. What is left is a
  resolution deficit no recalibration can reach, not a calibration or threshold problem
- [`docs/qwen_full_precision_readout_2026-11-17.md`](docs/qwen_full_precision_readout_2026-11-17.md)
  — the readout is quantised to exactly 1/32 in log-odds, in the bf16 forward pass and not in
  storage. It changes nothing (bound: 0.006 AUROC), and the re-score is blocked anyway: only the
  valid_brier epoch's adapter was saved, so 4 of 10 seeds have no recoverable checkpoint
- [`docs/qwen_selective_cascade_2026-11-17.md`](docs/qwen_selective_cascade_2026-11-17.md) — the
  2.1%-at-20%-coverage asset, tested as a real cascade and **withdrawn**: on the molecules Qwen
  accepts, it and both baselines classify every single one identically, so the cascade is a no-op.
  XGBoost is the better selective predictor across the whole curve
- [`docs/qwen_validation_baseline_comparison_2026-11-17.md`](docs/qwen_validation_baseline_comparison_2026-11-17.md)
  — Qwen against rf/xgb/logreg with every decision frozen on validation, so nothing is chosen on
  test labels
- [`docs/qwen_20_seed_comparison_2026-11-17.md`](docs/qwen_20_seed_comparison_2026-11-17.md) — the
  deterministic 20-seed arm that **replaces the old single draw as the primary Qwen result** (paper
  §5.23), and what the old draw was worth: it sat about 3.6× the arm's own noise above the mean
- [`docs/qwen_calibration_det20_2026-11-18.md`](docs/qwen_calibration_det20_2026-11-18.md) — post-hoc
  calibration (paper §5.24). It **partly works**: significant Brier and log-loss gains after Holm,
  null on ECE, and it does not make Qwen competitive, because a monotone calibrator leaves every
  molecule ranked exactly where it was

- [`docs/qwen_smiles_invariance_2026-11-23.md`](docs/qwen_smiles_invariance_2026-11-23.md) — **the
  one live lead.** Rewriting a molecule's SMILES into an equivalent string flips **16.4%** of the
  fine-tuned model's decisions, against 4.1% for the untuned base model (p = 0.003): fine-tuning
  introduced the instability, and roughly half of the AUROC it buys does not survive the rewrite.
  Measured on the v1 adapters in 10 GPU-minutes, self-check exact
- [`docs/qwen_next_directions_2026-11-23.md`](docs/qwen_next_directions_2026-11-23.md) — **read
  this before proposing any new Qwen experiment.** It closes the seven standing diagnostic
  questions, shows with a lexical probe that Qwen is *not* reading SMILES superficially (its output
  is less surface-predictable than XGBoost's, which cannot see the string), records that the
  corrected-label adapters no longer exist so no rescore-style diagnostic can run without a
  retrain, and ranks three interventions. **None is started; all need approval**

**The LLM question, settled.** Direction unchanged and now measured properly: on the corrected
720-molecule set the fine-tuned model trails all four cheap baselines and is significantly behind
none of them. The clean significant version of the result (random forest ahead by 0.049 AUROC,
p = 0.007) belongs to the superseded 631 set and does not survive. Four remedies were tried in
2026-11-16/18 and four failed; the only thing that worked repairs the probabilities without
improving the predictions. **No further GPU spending on this arm is justified.**

**The representation question — closed 2026-11-25, and now in the manuscript as §5.26.** The whole
thread below is folded into `docs/paper.md` §5.26 (plus §7.1, §8, §9 and §10.1), the manuscript is
at revision 6, and the experimental phase of the project is over: no stage 4, no further
augmentation arm, no checkpoint-selection experiment, and no retrospective illustration of a
selection rule. Everything below is kept as the record of how it was reached. Read §5.26 first if
you only want the conclusions.
- [`docs/qwen_smiles_invariance_2026-11-23.md`](docs/qwen_smiles_invariance_2026-11-23.md) — the
  measurement: fine-tuning *introduced* the instability, it did not inherit it
- [`docs/smiles_aug_pilot_2026-11-24.md`](docs/smiles_aug_pilot_2026-11-24.md) — the three-arm
  pilot: augmentation fixes invariance (25.8% → 8.1% flips) and costs 0.10 canonical AUROC on 3/3
  seeds. Three of four prespecified criteria met, the fourth failed. **Not expanded to 20 seeds;
  the recommendation against doing so is in §12.**
- [`docs/smiles_aug_followup_design_2026-11-24.md`](docs/smiles_aug_followup_design_2026-11-24.md) —
  the follow-up design: budget-neutral arms that vary canonical share (100/50/20/0%) with the
  committed `det20` arm as the already-trained matched control. **Both stages approved and run.**
- [`docs/smiles_aug_stage1_2026-11-24.md`](docs/smiles_aug_stage1_2026-11-24.md) — **the answer:
  invariance is available for free.** At exactly arm A's budget, a 50/50 canonical-variant mixture
  (arm E) takes flips from 25.8% → 3.6% and Spearman from 0.548 → 0.886 at a canonical AUROC cost
  of −0.001, and it is *more* confident, not less. All four prespecified criteria met, so arm E is
  promotable. Two caveats that matter: calibration still degrades (ECE +0.066), and the share curve
  is **non-monotonic** — 20% canonical (arm D) loses 0.120 AUROC while 0% loses 0.002.
  **3 seeds, development evidence — and stage 2 did not confirm it. Read the next entry before
  relying on anything here.**
- [`docs/smiles_aug_stage2_2026-11-24.md`](docs/smiles_aug_stage2_2026-11-24.md) — **confirmation
  fails.** The same arm on the five prespecified held-out seeds 3–7 *raises* the flip rate, 16.8% →
  22.8%. The flip-rate sign reproduces on 2/5 seeds and Spearman on 1/5, against 4/5 required; only
  the accuracy criterion holds (+0.002 mean canonical AUROC, 5/5 seeds inside the margin). What did
  reproduce is rewritten AUROC (+0.030 on 4/5 seeds), and the arm is 0.66× as confident as the
  control on 5/5 seeds, which plausibly explains why a ranking gain coexists with a decision-level
  loss. **Arm E is not promoted. No criterion was adjusted and nothing else was tried on seeds
  3–7.**
- [`docs/smiles_aug_stage3_design_2026-11-24.md`](docs/smiles_aug_stage3_design_2026-11-24.md) — the
  diagnostic design: a cheap step A gating an expensive step B. **Both steps approved and run.** It
  carries a dated correction: the control configuration it first named was wrong, and the control
  was trained unaugmented instead.
- [`docs/smiles_aug_stage3a_2026-11-24.md`](docs/smiles_aug_stage3a_2026-11-24.md) — **the
  invariance is at epoch 1, and the selection rule trains it away.** Both step-A criteria come back
  negative (A1 inconclusive at 4/10 vs 6/10 deciles, A2 not met at 1/5), but the epoch curve answers
  the question anyway: canonical AUROC rises monotonically across epochs (0.796 → 0.820 → 0.849)
  while Spearman falls monotonically (0.896 → 0.801 → 0.757). At epoch 1 arm E2 flips on 5.9% of
  molecules against the control's 16.8% with a confident-half flip rate of 0.001 — and pays 0.039
  canonical AUROC for it. A matched-epoch comparison that turned out to be free shows Spearman
  reproducing on **4/5** seeds, against 1/5 at the selected checkpoints; flip rate stays at 2/5.
  **Diagnostic only.** Read it with the step-B report below: step B shows the canonical control's
  Spearman declines across epochs too, so this report's reading of its own epoch curve as a property
  of the mixture does not survive a control.
- [`docs/smiles_aug_stage3b_2026-11-25.md`](docs/smiles_aug_stage3b_2026-11-25.md) — **the
  rank-invariance decline is not the mixture's, and the verdict is split.** The canonical control,
  retrained on seeds 3–7 with per-epoch adapters, reproduces `tg2v2_det20` to 0.000000 (integrity
  gate, 16/16) and then loses Spearman from epoch 1 to epoch 3 on **5/5 seeds**, exactly as arm E2
  does. Of the two prespecified criteria, flip rate fails (lower on 6/15 cells) and Spearman is met
  at exactly the 10/15 threshold — on margins as thin as 0.004, so it is reported as unresolved
  rather than as a win. The arms do differ in direction: E2's flip rate rises with training on 5/5
  seeds, the control's on 0/5. Stage 2's 0.66× confidence gap is itself a late-checkpoint property
  (0.914 at epoch 1). **Nothing promoted.**
- [`docs/smiles_aug_stage4_design_2026-11-25.md`](docs/smiles_aug_stage4_design_2026-11-25.md) — a
  reliability-aware checkpoint-selection design, **proposed with a recommendation not to run it —
  and on 2026-11-25 that recommendation was accepted, closing the augmentation line of work.**
  The audit it required found that **there are no unused confirmation folds**: the committed control
  `tg2v2_det20` has results on all twenty seeds, so the repeated claim in the stage-3
  design, step-A and step-B reports that "seeds 8–12 remain unused" is false. (Those three reports
  now carry dated correction blocks. The stage-4 document's own §10 names stage 2 as a fourth
  place; it is not — stage 2 never made the claim, and it carries no correction block for that
  reason.) It also found the
  scaffold test folds overlap (seeds 8–12's union is 48% molecules already used as test data), and
  that no validation-fold invariance exists anywhere, so such a rule needs new training plus new
  inference (~5.9 GPU-h, or ~11–12 to test it properly). It does confirm the evaluation spellings
  are identical across all matched epochs and both arms, 1615/1615, so step B carries no redraw
  confound. **Nothing launched.**

**The discovery phase, finished — read these four if you read nothing else from it (2026-11-26)**
- [`docs/handoff_2026-11-26.md`](docs/handoff_2026-11-26.md) — **start here, and the one to send to
  a supervisor or a medicinal chemist.** What we accomplished, what the models could and could not
  do, the two primary compounds with the evidence for them, the uncertainties, the minimum
  experiment, unverified cost estimates, and how to reproduce all of it
- [`docs/discovery_report_2026-11-26.md`](docs/discovery_report_2026-11-26.md) — **the final
  deliverable.** The whole discovery phase in one document: dataset expansion, patent structure
  recovery, the model failures, the applicability-domain gate that made things worse, the
  within-series SAR, the shortlist and what remains unknown. It states plainly that **no novel
  inhibitor was discovered, no gut restriction was demonstrated and no treatment was developed**
- [`docs/candidate_shortlist_2026-11-26.md`](docs/candidate_shortlist_2026-11-26.md) — the six
  compounds, with canonical SMILES, InChIKeys, PubChem/ChEMBL/BindingDB ids, assay conditions,
  measured selectivity, computed descriptors kept separate from measurements, sourcing and costs.
  **All six are published compounds from Prime et al. 2012**, a Huntington's programme. Its §1
  withdraws the "no selectivity data" claim in the SAR document: all six turned out to carry a
  measured, assay-matched FXIII-A/TGM1/TGM3 panel we had not queried
- [`docs/validation_plan_2026-11-26.md`](docs/validation_plan_2026-11-26.md) — the staged bench
  plan, six tiers, ZED1227 as the reference compound on every plate, and what to buy first if the
  budget is limited. **Kept explicitly separate from the preregistered 16-compound study**

**Where it was heading**
- [`docs/experimental_plan.md`](docs/experimental_plan.md) — the preregistered 16-compound study.
  **Still frozen and never run**; the 2026-11-26 plan above is a different study with a different
  subject, and neither supersedes the other
- [`docs/collaboration/`](docs/collaboration/) — summary, proposal, and **unsent** outreach drafts

## Two things to read first if you are returning after 2026-11-11

The TG2 dataset is **720 molecules**, not the 631 most documents below describe: a defect in our own
label policy was found and corrected on 2026-11-11
([`docs/label_policy_fix_2026-11-11.md`](docs/label_policy_fix_2026-11-11.md)). Every file in
`results/` still holds the 631-molecule results, deliberately, and the corrected set has its own
`*_tg2v2` files. Which conclusions survived the correction is in
[`docs/verification_2026-11-11.md`](docs/verification_2026-11-11.md).

And the project's account of its own reproducibility changed:
[`docs/determinism_2026-11-11.md`](docs/determinism_2026-11-11.md) shows that the random forest's
0.056 swing on leave-one-publication-out was **not** nondeterminism but sensitivity to the stored
row order of the split file, exactly reproducible. The CPU pipeline is bit-exact; what is large is
the protocol's resolution floor.

Since 2026-11-12 that row order is fixed at the source: `scripts/export_splits.py` defaults to
`--order canonical`, which sorts the molecules by canonical SMILES and writes
`results/splits_tg2_canonical.csv` / `splits_tg2v2_canonical.csv`. The committed
`splits_tg2.csv` / `splits_tg2v2.csv` are untouched table-order files and stay the reference for
everything in `results/`; on the canonical pair the two label policies differ only in a provenance
column no model reads
([`docs/row_order_and_ranking_stability_2026-11-12.md`](docs/row_order_and_ranking_stability_2026-11-12.md)).
Also settled that day: the ChEMBL assay carrying 13% of our TG2 rows under a Factor XIII-A
description is a **metadata** defect, not wrong-protein data, and no row or label was changed
([`docs/fxiiia_annotation_2026-11-12.md`](docs/fxiiia_annotation_2026-11-12.md)).

**On 2026-11-13 a 1,860-fit sweep settled what that floor costs us** (§§7–8 of the row-order
document). The three cheap baselines cannot be ordered on either protocol: every pairwise
difference is smaller than its own perturbation floor, every publication-clustered interval crosses
zero, and the modal ranking changes if you change the metric. Two warnings follow for anyone
re-analysing `results/`. **Do not pool the eleven publication folds and bootstrap over molecules** —
that manufactures four significant findings out of six. And **do not read any single-seed number
from `paper_lopo` as the model's score**; the configuration the rest of the project was fitted
under happens to be an outlier for `rf − xgb`.

## The state of play, in one paragraph

Cheap fingerprint baselines beat every learned representation, the fine-tuned LLM included; on the
corrected labels the random forest is one of three indistinguishable baselines rather than the
winner, and averaging all three buys +0.002 AUROC over XGBoost (p = 0.49) — the 0.05 the ensemble
once appeared to be worth was a different split, not an ensembling gain. The LLM arm is closed: it is a deterministic 20-seed run, its probabilities can be
calibrated but its ranking cannot be improved, and four attempts to close the remaining gap all
failed. A fifth has now run and come back split: **SMILES augmentation fixes the model's
representation instability and costs a tenth of its accuracy doing it** (pilot, 3 seeds,
`docs/smiles_aug_pilot_2026-11-24.md`). The canonical arm changes its predicted class on 25.8% of
molecules when the string is rewritten; augmentation takes that to 8.1% with Spearman 0.912, and a
matched-compute repetition control shows the gain comes from representation diversity rather than
from the extra training or from reduced confidence. But canonical AUROC falls 0.884 → 0.784 on
3/3 seeds. A budget-neutral follow-up appeared to remove that cost
(`docs/smiles_aug_stage1_2026-11-24.md`): at the unaugmented arm's exact item and optimizer-step
budget, a 50/50 canonical-variant mixture took flips to 3.6% with Spearman 0.886 while canonical
AUROC held at 0.883. **That did not survive confirmation.** On the five prespecified held-out seeds
the same configuration raises the flip rate instead (16.8% → 22.8%), reproducing the direction on
2/5 seeds where 4/5 was required (`docs/smiles_aug_stage2_2026-11-24.md`). What survives is narrower
and worth stating precisely: the pilot's accuracy penalty is reproduced at zero extra exposure by a
20%-canonical arm, so that cost came from representation share rather than exposure volume; and the
mixture does improve *rewritten* AUROC on 4/5 held-out seeds without hurting canonical accuracy. The
claim that invariance is available for free at constant budget is **not** supported. **3 + 5 seeds,
not expanded to 20, and the manuscript is unchanged.** One
thing it turned up is worth the manuscript's attention: the canonical arm scores 0.884 on canonical
SMILES and 0.711 on re-spellings of the same molecules, so a large part of the headline number is a
canonical-spelling bonus rather than representation-independent chemistry. Below ~0.4 Tanimoto every model ranks at chance on TG2
(but not on CDK2 or MAO-B — that floor is dataset-specific). Selectivity against FXIII-A is
predictable inside *one* 69-molecule series and nowhere else. The clinical compound ZED1227 is
already in our training data, and some compounds in our dataset beat it on both potency and
selectivity (**not** the six shortlisted ones, which are behind it on every selectivity axis and
whose potency edge is cross-assay — see
[`docs/candidate_shortlist_2026-11-26.md`](docs/candidate_shortlist_2026-11-26.md) §2.6) — what
it has that they lack is gut-restricted delivery. That axis does exist in the data after all —
ChEMBL files ADME under the molecule, not the target, and our two most selective compounds turn out
to be highly permeable, which is the wrong direction for a celiac drug. It is still 37 molecules
across 9 papers, far too thin to model. The sentence that stood here until 2026-11-26 — "no
candidate shortlist has been produced and none is justified" — has been **superseded, narrowly**:
a six-compound shortlist now exists, but every one of its compounds is **previously published**,
none was ranked by a model, and the exposure axis remains unmeasured for all six. See
[`docs/discovery_report_2026-11-26.md`](docs/discovery_report_2026-11-26.md). A shortlist produced
by *screening* is still not justified, for the reasons that document's §§3–4 set out.

## Running it

```bash
cd ~/projects/celiac-ai-research
bash scripts/setup_env.sh && source .venv/bin/activate
pytest                                  # 1,433 tests, ~6 min
python scripts/check_paper.py           # 467 paper values recomputed from results/
python scripts/check_smiles_aug_report.py          # 53 pilot values recomputed from results/
python scripts/check_smiles_aug_stage1_report.py   # 89 stage-1 values recomputed from results/
python scripts/check_smiles_aug_stage2_report.py   # 62 stage-2 values recomputed from results/
python scripts/check_smiles_aug_stage3a_report.py  # 54 stage-3 step-A values recomputed
python scripts/check_smiles_aug_stage3b_report.py  # 41 stage-3 step-B values recomputed
python scripts/check_stage3b_gate.py               # 16 checks: the retrained control == det20
python scripts/check_discovery_report.py           # 24 Stage D1 report counts recomputed
python scripts/check_stage_d2_report.py            # 91 Stage D2 report counts recomputed
python scripts/check_stage_d3_report.py            # 152 Stage D3 report values recomputed
python scripts/reconcile_discovery_counts.py       # every molecule count under one identity rule
python scripts/build_discovery_splits.py           # evaluation protocols, leakage asserted
python scripts/finalise_candidates.py              # the six-compound dossier, all targets, zero GPU
python scripts/check_candidate_shortlist.py        # 59 values + 30 identifiers across the 3 reports
python scripts/audit_discovery_sources.py          # the discovery data audit, zero GPU
python scripts/audit_stereo_duplicates.py          # the 512-constitution finding and its leakage check
python scripts/analyse_matched_epoch.py            # the 15-cell matched-epoch verdicts
python scripts/analyse_confidence_strata.py        # the step-A1 stratified flip rate, zero GPU
python scripts/check_smiles_aug_budget.py          # 90 budget-integrity checks on the stage-1 arms
python scripts/check_smiles_aug_budget.py --arms smilesaug_E2 --seeds 8 --control tg2v2_det20
#                                                 # 48 of the same checks on the stage-2 arm
```

Every count above was last confirmed on 2026-11-26, after the discovery phase's final report. (The
paper's own counts were last confirmed on 2026-11-25, at revision 6; the evaluation phase is
closed and they have not moved since.)

There are **two copies of this repository**, and only one of them can run anything. The Linux copy
above (WSL Ubuntu-22.04, `~/projects/celiac-ai-research`) owns the only working environment —
`.venv`, rdkit, and the `checkpoints/`. A Windows copy also exists, at `C:\Users\karee\celiac cure`;
it has no venv and rdkit is not installed for its Python, so nothing runs there directly. The venv
works out-of-tree, so the usual way to run the Windows copy's code is to point the Linux
interpreter at it rather than rebuild anything:

```bash
wsl -d Ubuntu-22.04 -- bash -lc 'cd "/mnt/c/Users/karee/celiac cure" && \
  ~/projects/celiac-ai-research/.venv/bin/python -m pytest -q'
```

The two copies diverge as soon as either is committed to. Whichever one you edit, the other needs a
manual pull or copy before it will run the same code — in particular, GPU work in the Linux copy
will silently use that copy's older sources. **The Linux copy has been stale since October 2026**:
its `scripts/` predate `--policy`, `--select`, `--resume` and `--aug-mode`, so a run started with
`cd ~/projects/celiac-ai-research` dies on `unrecognized arguments` — or, worse, would run a
different configuration under a familiar name. Use it only as a path to `.venv/bin/python`, with
the working directory always on `/mnt/c`, exactly as the command above does.

One consequence: the 2026-11-24 augmentation pilot's adapters
(`checkpoints/jev_qlora_smilesaug_{A,B,C}/seed{0,1,2}`, ~170 MB each) live in the **Windows** copy,
not the Linux one, because that is where they were trained. The older `checkpoints/` described
above are still the Linux copy's.

`scripts/check_paper.py` is worth knowing about: it recomputes every headline number in the paper
straight from `results/` and fails if the paper has drifted. It has already caught one stale table
and three rounding errors, and on 2026-11-18 it caught a ΔAUROC that had been rounded the wrong way
in five places. Its own blind spot is documented in paper §10.3: a value no part of the pipeline
reads is a value the checker does not read either, which is how the old Qwen AUROC went unchecked
for weeks.

## What is NOT in this copy

- **`.venv/`** (6.5 GB) — rebuild with `scripts/setup_env.sh` from `requirements.txt`
- **`checkpoints/`** (8.8 GB) — 30+ LoRA adapters. Regenerable, and since the determinism fix
  (commit `4b4de52`) they rebuild **bit-exactly**, so they are reproducible rather than precious.
  Roughly 6 GPU-hours for the full set.

Everything else is here, including the complete `.git` history (100 commits) and the raw ChEMBL
downloads in `data/raw/` (214 MB), so nothing needs re-fetching.

## Standing constraints, carried throughout

Local compute only — no hosted model APIs, no cloud GPUs. Nothing pushed to any remote. No
compounds ordered, no laboratory contacted. Computational prediction, biochemical inhibition and a
celiac treatment are three different things, and the documents keep them apart.
