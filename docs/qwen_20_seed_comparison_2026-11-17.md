# The deterministic 20-seed Qwen arm — 2026-11-17

**Status: complete.** The pre-registration-like parts — the frozen configuration (§2) and the
comparison audit (§3) — were written *before* any result from the new arm was read, and have not
been edited since. §4 onward were filled in as the experiment ran.

| stage | state |
|---|---|
| 1 · Original experiment preserved | **done** — §1 |
| 2 · Code changes for the new configuration | **done** — §2, 7 new tests passing |
| 3 · Comparison audit (item 4 of the brief) | **done** — §3. **Contains a finding that should be read before the full run is authorised: §3.4** |
| 4 · Reproducibility self-check | **done — all 5 checks pass**, §4 (§4.1 records a gate of mine that misfired on a timing column) |
| 5 · Full 20-seed run | **done** — 20/20 seeds; a Windows maintenance reboot killed it at seed 13 and it was resumed, §5.1 |
| 6 · Analysis | **done** — §6 |
| 7 · Recommendation and paper update | **done** — §7, and the amendment in `paper.md` §5.23 |

**Nothing is committed. No historical result has been modified or deleted.**

---

## 1 Preservation

Unchanged, verified by md5 and by `git diff` being empty on each:

| artifact | contents | md5 (first 12) |
|---|---|---|
| `results/jev_qlora_preds_tg2v2.csv` | 1,379 rows — seeds 0–9, valid + test, selected epoch | `dcfdcdb504dd` |
| `results/jev_qlora_epochs_tg2v2.csv` | 5,516 rows — seeds 0–9, epochs 0–3, both folds | `7bba9f8642c2` |
| `results/jev_qlora_tg2_tg2v2.csv` | 10 metrics rows | `dd9a90dc8039` |
| `checkpoints/jev_qlora_tg2v2/seed0…seed9` | ten LoRA adapters | all present |

Retained as evidence (the reproduction probe of
[`qwen_20_seed_feasibility_2026-11-17.md`](qwen_20_seed_feasibility_2026-11-17.md)):
`results/jev_qlora_{epochs,preds,tg2}_reprobe_det.csv`, `results/reprobe_det.log`,
`checkpoints/jev_qlora_reprobe_det/seed0`.

**The new arm writes only to `*_selfcheck_*` and `*_det20` paths.** No output path of the new
experiment collides with any historical file.

## 2 The frozen configuration, and the code changes it required

### 2.1 Configuration — fixed before any result is read

Qwen3.5-9B 4-bit NF4 · LoRA r = 16, α = 32, dropout 0.05, `all-linear` · PagedAdamW8bit · LR 1e-4 ·
grad accum 8 · 3 epochs plus epoch 0 · 720-molecule corrected set · `--policy exact` ·
`--data combined` · `--kl 0` · **strict** deterministic mode · checkpoint selection by
`src/evaluation/epoch_rule.py` (`valid_auroc`, ties to the earliest epoch).

```bash
python scripts/run_jev_qlora.py --seeds 20 --epochs 3 --data combined --kl 0 --policy exact \
  --deterministic --select valid_auroc --tag tg2v2_det20
```

`--deterministic` without `--loose` means strict: an operation with no deterministic kernel raises
rather than silently running the nondeterministic one.

**Hyperparameters will not be changed after results are inspected.** The epoch budget stays at 3,
and how often the final epoch is selected is *reported as a limitation* rather than acted on — the
runner now prints that count explicitly (§2.2).

### 2.2 Code changes

Four, all additive, in `scripts/run_jev_qlora.py`:

1. **`--select {brier,valid_auroc}`**, defaulting to **`brier`** — the historical behaviour — so a
   re-run of any committed configuration still reproduces it. The new arm passes `valid_auroc`.
   Selecting by the frozen rule needs every epoch's score at once, so each candidate adapter is
   parked on the **CPU** until the rule has seen them all (LoRA parameters only, ~170 MiB each, so
   host RAM rather than VRAM).
2. **The metrics row carries its own provenance**: `select_rule`, `epochs_budget`, `kl`, `policy`,
   `optim`, `deterministic`. This is the direct fix for the problem that cost a GPU probe to
   diagnose — §4.6 of the feasibility report.
3. **A provenance sidecar**, `results/jev_qlora_provenance_<tag>.json`, holding the resolved argument
   namespace, the determinism settings actually applied, and the software environment (Python,
   torch, CUDA, transformers, bitsandbytes, numpy, GPU name). Written independently of whether
   stdout was captured, because the committed `tg2v2` run's problem was precisely that its stdout
   was not.
4. **An epoch-budget diagnostic** printed at the end: how many seeds selected the final epoch, with
   a flag if it is more than half.

Tests: `tests/test_qlora_selection.py`, 7 tests — the default is still `brier`, the rule picks
highest validation AUROC, ties go to the earliest epoch, **epoch 0 is refused as a checkpoint**, a
single-class fold falls back to the last epoch, and the provenance fields are present. 77 tests pass
including the existing `test_epoch_rule.py` and `test_label_policy_pinning.py`.

---

## 3 Comparison audit (item 4) — what the new arm can and cannot replace

### 3.1 The paper's original headline comparison, traced to its sources

| element | value | source |
|---|---|---|
| dataset | **631 molecules**, label policy `"drop"` | `tg2.classification(..., blank_qualifier="drop")` |
| splits | **10** Bemis–Murcko scaffold seeds, derived by each runner | — |
| Qwen | **0.850 ± 0.058** | `results/jev_qlora_tg2_combined.csv`, 2026-10-27, **non-deterministic**, KL setting not recorded |
| baseline | **random forest, tuned per seed, 0.898 ± 0.057** | `results/tuned_baselines_tg2.csv`, row `rf_tuned` |
| other baselines | xgb_tuned 0.882 ± 0.065 · logreg_tuned 0.873 ± 0.081 | same file |
| claimed effect | **ΔAUROC −0.049, 95% CI [−0.076, −0.021], p = 0.007** | §1, §5.2, §10.1 of `paper.md` |

### 3.2 Which existing baselines are compatible with the new arm

**The grids are identical.** `run_tuned_baselines.py` and `run_sota.py` search exactly the same
hyperparameter grids and select on the same statistic:

| model | grid | selection |
|---|---|---|
| logreg | `C ∈ {0.01, 0.1, 1.0, 10.0}`, `max_iter 5000` | validation AUROC |
| rf | `n_estimators 500`, `max_depth ∈ {None, 8}`, `min_samples_leaf ∈ {1, 2, 5}`, `max_features ∈ {sqrt, 0.1}` | validation AUROC |
| xgb | `n_estimators ∈ {300, 800}`, `lr ∈ {0.05, 0.1}`, `max_depth ∈ {3, 6}`, `subsample 0.8`, `colsample 0.5`, `hist` | validation AUROC |

So `sota_tg2v2.csv`'s `rf`, `xgb` and `logreg` **are** the same tuned baselines as the paper's
`rf_tuned`, `xgb_tuned` and `logreg_tuned` — same model families, same grids, same selection
metric — differing only in dataset (720 vs 631) and seed count (20 vs 10).

**What does not exist:** there is no `tuned_baselines` file for the 720-molecule set, and
`run_tuned_baselines.py` is pinned to `policy="drop"` with no `--policy` flag. The compatible
baselines therefore come from `sota_tg2v2.csv`, which is equivalent by the table above, and all
three already cover **all 20 seeds on both folds** — so no baseline run is needed.

### 3.3 Mapping

| | original paper comparison | new deterministic arm |
|---|---|---|
| Qwen artifact | `jev_qlora_tg2_combined.csv` | `jev_qlora_tg2_tg2v2_det20.csv` |
| determinism | none | strict |
| checkpoint rule | validation Brier | **`valid_auroc`** (rule in force) |
| KL | **not recorded** | `0`, recorded in the metrics row and the sidecar |
| dataset | 631 molecules, policy `drop` | **720 molecules**, policy `exact` |
| seeds | 10 scaffold | **20** scaffold |
| baseline source | `tuned_baselines_tg2.csv` | `sota_tg2v2.csv` + `sota_valid_preds_tg2v2.csv` |
| baseline grids | — | **identical** (§3.2) |
| folds matched to Qwen's? | yes, within the 631 set | yes — verified identical molecules and labels on all 20 seeds |

**Metrics that must be recalculated** (none can be carried over): Qwen mean AUROC/AUPRC/Brier/ECE/MCC;
the paired ΔAUROC and ΔAUPRC against each baseline with CIs; the selective-prediction and
risk-coverage curves; the cascade designs; the calibration tables. All of
`results/qvb_*.csv` and `results/cascade_*.csv` are 10-seed, old-arm outputs and will need new,
separately named counterparts.

### 3.4 Three changes are confounded, and one of them already moves the headline

**This is the finding that should be read before the full run is authorised.** Between the paper's
headline comparison and the proposed replacement, **three** things change at once: determinism, the
dataset (631 → 720), and the seed block (10 → 20). The dataset change alone already alters the
result the paper reports.

**Seeds 10–19 are substantially harder than seeds 0–9**, for every baseline:

| model | seeds 0–9 | seeds 10–19 | all 20 |
|---|---|---|---|
| logreg | 0.8702 | **0.7617** | 0.8159 |
| rf | 0.8542 | **0.7895** | 0.8219 |
| xgb | 0.8819 | **0.7846** | 0.8332 |

The cause is visible in the fold composition: seeds 16 and 18 have test positive rates of **0.194**
and **0.180**, against 0.373–0.794 across seeds 0–9. So **every model's 20-seed AUROC will be
roughly 0.05 below its 10-seed value, and the SD will rise from ~0.08 to ~0.115**, for reasons that
have nothing to do with Qwen or determinism.

And on the corrected 720-molecule set the headline comparison has already changed sign against the
baseline the paper names:

| comparison | 631 molecules, 10 seeds (paper) | 720 molecules, 10 seeds (existing analysis) |
|---|---|---|
| Qwen vs **random forest** | **−0.049** [−0.076, −0.021], p = 0.007 | **+0.003** [−0.026, +0.033], 5/10 seeds |
| Qwen vs XGBoost | −0.000 (0.850 vs 0.882 unpaired) | −0.025 [−0.048, −0.001], 2/10 seeds |
| random forest, absolute | 0.898 ± 0.057 | 0.854 ± 0.103 |

The gap against the random forest closed mainly because **the random forest got worse** on the
corrected set (0.898 → 0.854), not because Qwen improved. On the 720-molecule data Qwen's deficit is
against *XGBoost*, and that deficit (0.025) is itself smaller than the arm's run-to-run spread
(0.028) — the §2.1 problem of the feasibility report.

**What this means for the brief's instruction not to present the new result as a direct
replacement.** It cannot be one, and the reason is stronger than a wording caveat:

1. The paper's headline sentence is *"a tuned fingerprint random forest … against a QLoRA-fine-tuned
   Qwen3.5-9B, ΔAUROC −0.049, p = 0.007"*. The 720-molecule evidence does not support that sentence
   about the random forest at any seed count. It supports a weaker, differently-worded claim about
   XGBoost.
2. Therefore the new arm is very unlikely to "confirm the paper's headline with better evidence".
   The most probable outcome is that it **confirms the paper's qualitative conclusion — the LLM does
   not beat tuned fingerprint baselines — while retiring the specific number and the specific
   comparator the abstract currently uses.**
3. That is still the right experiment to run: the current number rests on an irreproducible run,
   an unchecked value and an unrecorded KL setting (§5.1 of the feasibility report). But the
   decision being taken is **"replace the headline claim"**, not "tighten it", and that is a larger
   editorial change than the brief's framing implies.

Recommended presentation, carried forward to §7 when the results exist: report the **paired per-seed
difference** as the primary quantity, since it is the one comparable across protocols, and present
the 10-seed subset of the new arm as the explicit bridge to the archived 631-molecule result.

---

## 4 Reproducibility self-check

Per §6.5 of the feasibility report. The runs are chained so the sequence **aborts before spending
further GPU** if the two repeats disagree. Measured cost: 2 × 2 seeds + 1 seed = 5 training runs,
1,126–1,331 s each.

| check | method | result |
|---|---|---|
| repeats byte-identical | two runs, `--seeds 2 --select valid_auroc --deterministic`, tags `selfcheck_a` / `selfcheck_b`; `cmp` on the per-epoch, selected-prediction and metrics files | **pass** — per-epoch (1,132 rows) and selected predictions (283 rows) byte-identical; metrics identical in every column but `train_s` (see §4.1) |
| seed independence | `--seeds 1`, tag `selfcheck_1`; seed 0's rows must equal seed 0's rows from the 2-seed run | **pass** — 556 per-epoch rows and 139 prediction rows identical (`DataFrame.equals`), so a seed's result does not depend on how many seeds share the process |
| determinism actually enabled | `determinism:` and `provenance:` lines in `results/selfcheck_*.log`; `deterministic_algorithms: True` | **pass** — `{'seed': 0, 'strict': True, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'deterministic_algorithms': True, 'cudnn_deterministic': True, 'tf32': False}`, in the log *and* in the durable sidecar `results/jev_qlora_provenance_selfcheck_a.json` |
| selection rule applied | log must show `valid_auroc rule selects epoch N` per seed | **pass** — `seed 0: valid_auroc rule selects epoch 3`, `seed 1: … epoch 3`, both runs |
| training unaffected by the selection change | `selfcheck_1` epoch predictions vs the preserved `reprobe_det` epoch predictions (free; same training, different rule) | **pass** — ran against `selfcheck_a` instead, which is stronger: all 556 preserved probe rows join on `(seed, epoch, fold, smiles)` with **max\|Δ logodds\| = 0** |

The last check deserves emphasis. `reprobe_det` was produced on a different day, in a different
process, by the code *before* the `--select` switch and the candidate-parking change existed. Its
per-epoch log-odds reproduce to the bit. So determinism here is not merely back-to-back
repeatability within one session: it survives a process restart and a code change to the
surrounding harness, and the four code changes of §2.2 provably did not perturb the training
arithmetic.

### 4.1 The gate fired on a timing column, not on a result

The chained check compared all three output files byte-for-byte and reported
`SELFCHECK FAILED: tg2 differs between repeated runs`. The entire difference:

| column | run A, seed 0 | run B, seed 0 |
|---|---|---|
| `train_s` | 1126 | 1331 |
| every other column | identical | identical |

`auroc`, `auprc`, `mcc`, `ece`, `brier`, `logloss`, `best_epoch` and `peak_gib` all match to full
printed precision (`peak_gib` to all 16 digits: `7.885661602020264`). `train_s` is wall-clock
seconds and can never be byte-reproducible on a shared GPU; including it in a byte-identity gate
was my error in writing the check, not a property of the experiment.

Recorded rather than quietly fixed, because the distinction matters: **the correct conclusion is
that determinism passed**, and the honest byte-identity comparison for this runner excludes
`train_s`:

```sh
for f in epochs preds; do cmp results/jev_qlora_${f}_selfcheck_a.csv results/jev_qlora_${f}_selfcheck_b.csv; done
awk -F, '{$10="";print}' OFS=, results/jev_qlora_tg2_selfcheck_a.csv > /tmp/a   # $10 is train_s
awk -F, '{$10="";print}' OFS=, results/jev_qlora_tg2_selfcheck_b.csv > /tmp/b
cmp /tmp/a /tmp/b
```

The cost of the mistake was that the sequence aborted before the seed-independence run, which is
why that row is still pending; it is now running on its own.

### 4.2 The epoch-budget diagnostic, and a correction

Both self-check runs printed `epoch-budget check: the final epoch (3) was selected on 2/2 seeds
<-- report as an epoch-budget limitation`, and on that basis I flagged a likely epoch-budget
limitation.

**That was an over-reading of two seeds.** At 14 seeds of the full run the selected epochs are
3, 3, 2, 1, 2, 2, 2, 1, 2, 3, 2, 3, 1, 3 — the final epoch on **6/14 (43%)**, interior optima on
the remaining 8, including three seeds that selected epoch 1. The rule is discriminating between
epochs, not running out of room. The diagnostic's own threshold (`> half the seeds`) would not
have fired at 14 seeds.

The lesson is about the diagnostic, not the budget: a "fraction of seeds at the boundary" statistic
is uninformative at n=2, where the only possible values are 0, 0.5 and 1. The final figure from the
complete 20 seeds is reported in §5, and the budget and hyperparameters remain frozen either way,
per item 3 of the brief.

## 5 Full run — RUNNING

Authorised by §4 passing all five checks. Launched as:

```sh
python scripts/run_jev_qlora.py --seeds 20 --epochs 3 --data combined --kl 0 --policy exact \
  --deterministic --select valid_auroc --tag tg2v2_det20
```

Expected ~6.8 h GPU at the self-check's measured 1,126–1,331 s/seed (mean ≈ 1,224 s). Artifacts,
all on paths that collide with nothing historical:

| path | contents |
|---|---|
| `results/jev_qlora_epochs_tg2v2_det20.csv` | every epoch's predictions, both folds, all 20 seeds |
| `results/jev_qlora_preds_tg2v2_det20.csv` | the predictions of the epoch the frozen rule selected |
| `results/jev_qlora_tg2_tg2v2_det20.csv` | per-seed metrics, carrying `select_rule`, `epochs_budget`, `policy`, `deterministic` |
| `results/jev_qlora_provenance_tg2v2_det20.json` | resolved arguments, determinism settings, software environment |
| `results/tg2v2_det20.log` | full stdout, including the per-seed rule selections and the epoch-budget diagnostic |
| `checkpoints/jev_qlora_tg2v2_det20/seed0…seed19` | the adapter selected by the frozen rule, per seed |

### 5.1 A Windows maintenance reboot killed the run at seed 13, and what was done about it

The run started 02:34 and stopped at 06:12 having completed seeds 0–13. The task exited with
status 4, no Python traceback and no output. The cause is in the Windows System event log:

```
06:14:34  Kernel-Power 109  The kernel power manager has initiated a shutdown transition.
06:14:35  Kernel-Power 577  The system has prepared for a system initiated reboot from Sleeping (Idle).
06:14:59  Kernel-Power 578  The system has detected a system initiated reboot from Sleeping (Idle).
06:15:48  Kernel-Power 577  The system has prepared for a system initiated reboot from Active.
```

The machine idled, slept and took a system-initiated maintenance reboot, twice. Nothing about the
experiment failed: no out-of-memory, no kernel error, no configuration problem. The GPU work was
simply terminated.

**Nothing was lost.** The runner rewrites all three tables after every seed — a deliberate choice
annotated in the source as *"incremental: partial results survive a crash"* — so seeds 0–13 are
complete and internally consistent: 14 metrics rows, their per-epoch and selected predictions, and
all 14 adapters.

Two changes were made, both additive:

| change | why |
|---|---|
| `--resume` on the runner | A 7-hour run on a machine that reboots for updates must not be all-or-nothing. It skips seeds whose metrics, predictions, per-epoch rows **and** adapter are all present, and carries them into the rewritten outputs. A seed counts as done only when every artifact exists, so a seed interrupted mid-write is retrained rather than half-trusted. |
| the provenance sidecar appends instead of overwriting | A resumed invocation would otherwise erase the record of the invocation that produced the seeds it keeps. The file now holds every invocation that contributed to the tag. |

Seven tests in [`tests/test_qlora_resume.py`](../tests/test_qlora_resume.py) cover the resume
arithmetic, which is the one place a bug silently changes the dataset — a seed wrongly counted as
done is never trained and leaves a hole, and one wrongly counted as missing is trained twice. They
include the real interrupted-run case and a guard that the tested set algebra still matches the
runner's.

**Why resuming is scientifically sound here, and not a shortcut:** the seed-independence check in
§4 established that a seed's per-epoch and selected outputs are identical whether it runs alone or
alongside other seeds in one process. A resumed seed therefore trains identically to one produced
by an uninterrupted 20-seed run. Without that check, resuming would have been an unjustified
assumption; with it, the resumed arm is equivalent to the uninterrupted one by measurement. Seed 0
supplies further corroboration: its metrics in this run (`auroc 0.9242788461538461`) are identical
to 16 digits to the self-check run made days earlier in a different process.

## 6 Analysis

`scripts/analyse_det20_comparison.py`, on committed predictions only; no GPU, no training. All 16
phase-1 artifact checks pass, with **20 of 20 seeds pairable** between the new arm and the
baselines, identical molecules and identical labels in both folds.

### 6.0 Two bugs the phase-1 guard caught

Worth recording, because they are the failure mode the guard exists for — both would have produced
plausible tables rather than an error:

| bug | effect |
|---|---|
| `_retarget` rebound `FROZEN` but not `QWEN` | the pairing check compared the new arm's seeds against the **committed** arm's label and found 0 pairable seeds |
| the pairable/unpaired expectations were hardcoded `10` | correct for the 10-seed study, silently wrong for any other seed count |

The second was fixed by deriving the expectations from `SEEDS` rather than writing a literal, which
reproduces the committed 10-seed outputs exactly (the self-test asserts this at `atol=1e-12`) and
is right at 20. A test now pins the `QWEN` retargeting.

### 6.1 Standing — the new arm is last on test AUROC and worst calibrated

20 seeds, mean ± SD across seeds:

| fold | model | AUROC | SD | AUPRC | Brier | ECE | MCC |
|---|---|---|---|---|---|---|---|
| test | **xgb** | **0.8332** | 0.1058 | 0.8573 | 0.1539 | 0.1660 | 0.5281 |
| test | rf | 0.8219 | 0.1152 | 0.8446 | 0.1526 | 0.1732 | 0.5086 |
| test | logreg | 0.8159 | 0.1154 | 0.8455 | 0.1627 | 0.1904 | 0.4941 |
| test | qwen_det20 | 0.8067 | 0.1026 | 0.8114 | 0.1989 | 0.2058 | 0.4699 |
| valid | rf | 0.8623 | 0.0616 | 0.8796 | 0.1568 | 0.1743 | 0.5518 |
| valid | xgb | 0.8617 | 0.0542 | 0.8794 | 0.1566 | 0.1725 | 0.5628 |
| valid | qwen_det20 | 0.8389 | 0.0565 | 0.8544 | 0.1835 | 0.1837 | 0.5147 |
| valid | logreg | 0.8378 | 0.0636 | 0.8574 | 0.1755 | 0.1862 | 0.4872 |

**The ordering no longer has the ambiguity of the 10-seed study.** Qwen is last on test AUROC,
last on test AUPRC, and last on Brier and ECE in both folds. It is no longer best on AUPRC
anywhere — the one metric on which §5.10 of the paper had a learned representation ahead.

Paired per-seed differences, bootstrapped over seeds, Holm-corrected (positive = Qwen ahead):

| fold | vs | ΔAUROC | 95% CI | Qwen better | p (Holm) | ΔBrier | Qwen better | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| test | logreg | −0.0092 | [−0.0321, +0.0130] | 9/20 | 0.475 | −0.0362 | 5/20 | **0.0083** |
| test | rf | −0.0151 | [−0.0428, +0.0137] | 6/20 | 0.461 | −0.0463 | 3/20 | **0.0001** |
| test | xgb | −0.0265 | [−0.0571, +0.0005] | 9/20 | 0.461 | −0.0450 | 4/20 | **0.0002** |
| valid | logreg | +0.0011 | [−0.0157, +0.0170] | 12/20 | 0.648 | −0.0079 | 6/20 | 0.277 |
| valid | rf | −0.0233 | [−0.0456, −0.0004] | 5/20 | 0.089 | −0.0267 | 5/20 | 0.052 |
| valid | xgb | −0.0228 | [−0.0424, −0.0032] | 8/20 | 0.089 | −0.0269 | 5/20 | 0.052 |

Read carefully, this says two different things:

* **On AUROC, nothing survives correction.** The largest gap, −0.0265 against XGBoost, has a CI
  that touches zero, and Qwen is ahead on 9 of 20 seeds. At 20 seeds the Wilcoxon floor is no
  longer the binding constraint (as it was at 10 seeds, where no p below 0.05 was reachable after
  Holm at any effect size), so this is now a real statement about effect size rather than a power
  ceiling: **the discrimination difference is small and not established.**
* **On Brier, the negative result is firm.** Qwen is worse calibrated than all three baselines,
  Holm-corrected p ≤ 0.0083, better on only 3–5 of 20 seeds. This is the clearest significant
  finding in the comparison, and it goes against the language model.

### 6.2 Selective prediction — Qwen is worst on test

AURC, lower is better:

| model | test | valid |
|---|---|---|
| xgb | **0.1263** | **0.1193** |
| rf | 0.1362 | 0.1243 |
| logreg | 0.1418 | 0.1457 |
| qwen_det20 | 0.1641 | 0.1416 |

The new arm has the worst test AURC of the four. Its validation AURC is mid-field, so the
validation ranking does not pick it out either; nothing here supports deploying it as a confidence
source.

### 6.3 Validation-frozen cuts transfer poorly for every model

Cuts selected on each model's own validation fold, frozen, applied to test:

| model | target 0.1 | target 0.2 | target 0.3 | target 0.4 | target 0.5 |
|---|---|---|---|---|---|
| qwen_det20 | 0.073 | 0.143 | 0.247 | 0.357 | 0.460 |
| logreg | 0.123 | 0.223 | 0.322 | 0.406 | 0.476 |
| rf | 0.102 | 0.266 | 0.343 | 0.423 | 0.479 |
| xgb | 0.101 | 0.221 | 0.354 | 0.455 | 0.526 |

Mean absolute coverage gap is 0.05–0.22 across all 20 cells. Qwen now **undershoots** its target
(0.073 realized against 0.100 asked) where the baselines mostly overshoot — the opposite direction
to the 10-seed study, where every one of 25 cells was biased upward. So the direction of the
transfer bias is not stable across arms or seed sets, and realized coverage must be reported as an
outcome, never assumed to equal the target.

### 6.4 No cascade helps — all four designs

Validation-frozen gates only (oracle variants are in `results/det20_cascades.csv`, labelled, and
are upper bounds, not deployable):

| design | Δ vs fallback alone | seeds better | p (Holm) |
|---|---|---|---|
| Qwen gate → rf | −0.0014 to −0.0085 | 0–4 / 20 | 1.000 |
| Qwen gate → xgb | −0.0014 to −0.0115 | 0–4 / 20 | 1.000 |
| rf gate → Qwen | +0.0000 to +0.0196 | 0–8 / 20 | 0.223 |
| xgb gate → Qwen | +0.0014 to +0.0283 | 1–7 / 20 | 0.323 |

Qwen-gated cascades are **worse** than simply using the baseline alone, at every coverage. The
baseline-gated designs improve on *the fallback alone* but are worse than *the gate alone* at every
coverage (−0.0117 to −0.0392), which is the comparison that matters: adding Qwen behind RF or
XGBoost makes the system worse than RF or XGBoost by themselves. Nothing is significant.

The mechanism is in §6.5: at the validation-frozen 20% cut, a mean of **0.2–0.75 decision
disagreements** occur on accepted molecules, and only 1–3 of 20 seeds have any disagreement at all.
A cascade cannot change a prediction the two models already agree on, so there is almost nothing
for it to act on.

### 6.5 Complementarity — the errors are largely the same errors

At the validation-frozen 20% cut:

| gate | fallback | accepted | disagreements on accepted | seeds with any | gate corrects fallback | fallback corrects gate | φ(errors) |
|---|---|---|---|---|---|---|---|
| qwen_det20 | rf | 9.55 | 0.20 | 2/20 | 3.05 | 5.20 | 0.653 |
| qwen_det20 | xgb | 9.55 | 0.20 | 2/20 | 3.40 | 6.10 | 0.584 |
| rf | qwen_det20 | 17.15 | 0.70 | 1/20 | 5.20 | 3.05 | 0.653 |
| xgb | qwen_det20 | 14.60 | 0.75 | 3/20 | 6.10 | 3.40 | 0.584 |

Error correlation φ = 0.58–0.65, and the baselines correct Qwen more often than the reverse
(5.2 vs 3.05 against RF; 6.1 vs 3.4 against XGBoost). The asymmetry runs against the language
model: it is not contributing an independent view that the cheap models lack.

### 6.6 How much did training nondeterminism change the result?

Item 6's question, answered on the new deterministic seeds 0–9 against the archived
non-deterministic draw on the same folds and labels:

| metric | archived | new | Δ mean | 95% CI | mean \|Δ\| | max \|Δ\| | new better | p |
|---|---|---|---|---|---|---|---|---|
| AUROC | 0.8437 | 0.8442 | +0.0005 | [−0.0286, +0.0280] | 0.0315 | **0.0949** | 5/10 | 0.92 |
| AUPRC | 0.8937 | 0.8966 | +0.0030 | [−0.0132, +0.0242] | 0.0199 | 0.0815 | 4/10 | 0.77 |
| Brier | 0.1623 | 0.1756 | +0.0133 | [−0.0156, +0.0480] | 0.0379 | 0.1292 | 6/10 | 1.00 |
| ECE | 0.1634 | 0.1858 | +0.0224 | [−0.0177, +0.0620] | 0.0597 | 0.1240 | 7/10 | 0.56 |
| MCC | 0.5385 | 0.5425 | +0.0041 | [−0.0595, +0.0729] | 0.0919 | 0.1660 | 5/10 | 0.92 |

**This is the most important number in the document.** The mean is unmoved — +0.0005 AUROC, a CI
straddling zero, 5 of 10 seeds each way, so nondeterminism introduces **no systematic bias**. But
the per-seed movement is large: mean |ΔAUROC| 0.0315 and **max 0.0949**, with 2–14 decision flips
per fold (3.5%–19.6% of molecules) and mean |Δp| of 0.05–0.20. Seed 7 moved −0.0949 and seed 1
+0.0919 on the same data, same configuration, same splits.

Put beside §6.1: **a single draw moves an individual seed's AUROC by up to 0.095, while the entire
Qwen-versus-XGBoost gap is 0.0265.** Any claim resting on one nondeterministic draw of a handful of
seeds was reporting draw noise at about three and a half times the size of the effect being claimed. That is
the quantitative justification for the whole exercise, and it is why the archived arm cannot be
patched up — only replaced or declared a draw.

**Confound, stated and not adjusted away:** the archived arm selected on `valid_brier` and the new
one on the frozen `valid_auroc` rule. The rule change and the determinism change are therefore
confounded in this table, and it cannot be decomposed without a run that varies one at a time. The
prediction-level columns (flips, |Δp|, Spearman 0.56–0.97) are the less rule-sensitive view, since
they compare whatever each run actually shipped.

### 6.7 What this does not establish

All 20 seeds draw from the same 720 molecules and the same source-paper population; the seeds vary
only the scaffold split. So 20 seeds buys **precision on this dataset**, not generalization to new
chemistry or a new assay. Seeds 10–19 are markedly harder (test AUROC 0.561–0.929, two seeds with
test positive rates of 0.18 and 0.19), which is why every 20-seed mean sits below its 10-seed counterpart —
`qwen_det20` 0.807 against the archived 0.844 on seeds 0–9. **Comparing a 20-seed mean against a
published 10-seed mean is comparing different molecule sets, not measuring a change in the model.**

## 7 Recommendation for the paper

### 7.1 What should be primary

**The deterministic 20-seed arm should be the paper's primary Qwen result**, for the reason the
feasibility report gave and §6.6 now quantifies: the archived arm's headline cannot be reproduced,
and the draw-to-draw movement is several times the effect it was used to claim. The archived arm
stays in the paper as a preserved, labelled draw with its limitation disclosed, not as evidence.

The honest headline is a **negative result, stated more firmly than before**:

> On the corrected 720-molecule set over 20 deterministic seeds, QLoRA fine-tuning of Qwen3.5-9B
> reaches 0.807 ± 0.103 test AUROC, behind XGBoost (0.833), Random Forest (0.822) and logistic
> regression (0.816). The AUROC gaps do not survive multiple-comparison correction; Qwen is
> **significantly worse calibrated** than all three baselines (ΔBrier −0.036 to −0.046, Holm
> p ≤ 0.0083). It has the worst selective-prediction AURC on test, no cascade built on it improves
> on the cheap model alone, and its errors correlate with theirs at φ = 0.58–0.65.

### 7.2 Three changes are confounded, so the old number must not simply be overwritten

Per item 4 of the brief, the new figure differs from the abstract's `0.850 ± 0.058` on **three**
axes at once — 631 → 720 molecules (`--policy drop` → `exact`), 10 → 20 seeds, and
nondeterministic → deterministic with a changed checkpoint rule. The drop from 0.850 to 0.807 is
therefore **not** a measurement of any one of these, and §6.7 shows the seed-set change alone
accounts for most of it.

The paper must state the dataset and protocol change rather than silently swapping the number. The
amendment written into `paper.md` does that, and keeps the old value visible as a superseded
result.

### 7.3 Residual limitations to carry

1. The epoch budget: the final epoch was selected on **9 of 20 seeds (45%)**, so for nearly half
   the seeds the validation curve had not turned over within three epochs and those results are a
   lower bound. Reported, not retuned (§4.2 corrects my earlier over-reading of this from 2 seeds).
2. The `valid_brier` → `valid_auroc` rule change is confounded with determinism in §6.6.
3. Precision on one dataset, not generalization (§6.7).
4. Resuming after the reboot is justified by the seed-independence check, not assumed (§5.1).
