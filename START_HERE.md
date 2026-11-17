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

## Read in this order

| | document | what it is |
|---|---|---|
| 1 | [`docs/summary.md`](docs/summary.md) | the index and the short version — **start here** |
| 2 | [`docs/paper.md`](docs/paper.md) | the full write-up, ~9,000 words, eight sections |
| 3 | [`docs/data.md`](docs/data.md) | provenance and validation. **Read before trusting any number** |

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

**The language model itself (2026-11-16/17)**
- [`docs/qwen_diagnostic_2026-11-16.md`](docs/qwen_diagnostic_2026-11-16.md) — eleven diagnostics on
  why the fine-tune fails. One finding survives multiplicity adjustment: every model reproduces each
  source publication's class prior rather than reading the molecule
- [`docs/qwen_pilot_2026-11-16.md`](docs/qwen_pilot_2026-11-16.md) — training on ordered potency
  levels instead of the binary label. **It does not help**, over ten matched seeds, and a coarse
  control localises the null to the granularity itself
- [`docs/proposal_publication_balance_2026-11-17.md`](docs/proposal_publication_balance_2026-11-17.md)
  — the next experiment: designed, costed, **not run and not approved**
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

**Where it was heading**
- [`docs/experimental_plan.md`](docs/experimental_plan.md) — the preregistered 16-compound study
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
winner. Below ~0.4 Tanimoto every model ranks at chance on TG2
(but not on CDK2 or MAO-B — that floor is dataset-specific). Selectivity against FXIII-A is
predictable inside *one* 69-molecule series and nowhere else. The clinical compound ZED1227 is
already in our training data, and our own compounds beat it on both potency and selectivity — what
it has that they lack is gut-restricted delivery. That axis does exist in the data after all —
ChEMBL files ADME under the molecule, not the target, and our two most selective compounds turn out
to be highly permeable, which is the wrong direction for a celiac drug. It is still 37 molecules
across 9 papers, far too thin to model. **No candidate shortlist has been produced and none is
justified.**

## Running it

```bash
cd ~/projects/celiac-ai-research
bash scripts/setup_env.sh && source .venv/bin/activate
pytest                                  # 794 tests
python scripts/check_paper.py           # 325 paper values recomputed from results/
```

`scripts/check_paper.py` is worth knowing about: it recomputes every headline number in the paper
straight from `results/` and fails if the paper has drifted. It has already caught one stale table
and two rounding errors.

## What is NOT in this copy

- **`.venv/`** (6.5 GB) — rebuild with `scripts/setup_env.sh` from `requirements.txt`
- **`checkpoints/`** (8.8 GB) — 30+ LoRA adapters. Regenerable, and since the determinism fix
  (commit `4b4de52`) they rebuild **bit-exactly**, so they are reproducible rather than precious.
  Roughly 6 GPU-hours for the full set.

Everything else is here, including the complete `.git` history (21 commits) and the raw ChEMBL
downloads in `data/raw/` (214 MB), so nothing needs re-fetching.

## Standing constraints, carried throughout

Local compute only — no hosted model APIs, no cloud GPUs. Nothing pushed to any remote. No
compounds ordered, no laboratory contacted. Computational prediction, biochemical inhibition and a
celiac treatment are three different things, and the documents keep them apart.
