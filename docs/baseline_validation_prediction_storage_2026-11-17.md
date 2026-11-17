# Storing the baselines' validation-fold predictions — 2026-11-17

**Storage is implemented. No validation predictions have been produced.** No model was trained, no
GPU was used, no existing prediction file was read for its contents or modified, and RF/XGBoost
inference was not re-run. `results/sota_valid_preds_*.csv` **does not exist yet** and will not until
an entrant is deliberately re-run. Nothing in this document recovers predictions that were never
saved — they were computed and discarded, and they are gone.

Changed: `scripts/run_sota.py`. Added: `tests/test_sota_valid_preds.py` (14 tests),
`tests/test_sota_collection_mode.py` (7 tests). The safe way to do the collection run when someone
decides to is `--no-test-preds`, described in §6; **it makes a future run safe, it does not produce
anything.**

## 1 Where the predictions were being discarded

`scripts/run_sota.py:fit_sklearn` — the fitter behind `logreg`, `rf` and `xgb` — tunes over its grid
by scoring each configuration on the validation fold:

```python
for cfg in expand(params):
    m = cls(...); m.fit(X[tr], y[tr])
    pv = m.predict_proba(X[va])[:, 1]      # <- computed here
    score = _valid_score(y[va], pv)
    if best is None or score[0] > best[0][0]:
        best = (score, cfg, m)             # <- pv not carried
...
return m.predict_proba(X[te])[:, 1], {"valid_auroc": ..., "valid_brier": ...}
```

`pv` existed for every configuration of every fold. Only its two summary scalars survived into
`info`, and the vector went out of scope at the end of the loop iteration. The same pattern is in
`fit_frozen_lm` and `fit_chemberta_ft`; `fit_subprocess` never sees validation probabilities at all,
because the child runners (`_run_chemprop.py`, `_run_tabpfn.py`) return only `pred.csv` for test.

That single dropped line is what made the honest comparison in
[`qwen_selective_cascade_2026-11-17.md`](qwen_selective_cascade_2026-11-17.md) §3 impossible: Qwen's
validation predictions are stored, so its gate could be calibrated off-test, and the baselines' were
not, so the baseline-gated comparator is permanently an oracle result for every run already in
`results/`.

## 2 What was changed

Four edits, all additive.

1. **`fit_sklearn` carries the selected configuration's validation probabilities** through `best`
   and returns them as `info["p_valid"]`. The selected configuration, not every configuration: the
   stored vector is the one belonging to the model whose test predictions are also stored.
2. **`run()` returns a third frame.** It builds validation rows for any entrant that supplies
   `p_valid`, applies the same `np.clip(..., 0, 1)` the test probabilities get, and raises if the
   vector's length does not match the validation fold. It returns an **empty** frame for entrants
   that supply nothing.
3. **`valid_preds_path(target)`** gives the output path. Deliberately a separate function rather
   than a fourth element of `paths()`: twelve scripts unpack that return value into exactly three
   names, and widening it would have broken all of them to save one function.
4. **`main()` merges the frame** on `model + split + seed` — the same keys and the same `merge()` as
   the other two files — and prints either the row count written or an explicit note that the
   entrant returned none.

### Coverage, stated plainly

| entrant | validation predictions | why |
|---|---|---|
| `logreg`, `rf`, `xgb` | **yes** | `fit_sklearn`, changed here |
| `chemberta_frozen`, `molformer_frozen`, `chemberta_ft` | no | `fit_frozen_lm` / `fit_chemberta_ft` would each need the same two-line change; not in scope and they need a GPU to re-run anyway |
| `tabpfn`, `chemprop`, `chemprop_rdkit`, `chemeleon` | no | `fit_subprocess` hands the fold to a child virtualenv that writes only test predictions; fixing it means changing `_run_chemprop.py` and `_run_tabpfn.py` too |

The run prints `note: <model> returned no validation predictions; none were written` for those, so
the gap is visible at the point of use rather than inferred later from a missing file.

## 3 Format

**Path:** `results/sota_valid_preds_<target>.csv`, for `target` in `tg2`, `tg2v2`, `cdk2`, `maob`.
Unlike the test-prediction file, `tg2` gets no special-cased legacy name — no validation predictions
have ever been written for any target, so there is no historical filename to preserve.

**One row per (model, split, seed, validation molecule):**

| column | meaning |
|---|---|
| `model` | entrant name, as in `sota_*.csv` |
| `split` | protocol: `scaffold`, `scaffold_pub`, `paper_lopo`, … |
| `seed` | fold id, as in the splits file |
| `fold` | always `valid` — see §4 |
| `smiles` | the molecule, the same identifier every other file in `results/` uses |
| `y` | the true label from the split file |
| `p` | positive-class probability of the **selected** configuration, clipped to [0, 1] |
| `threshold` | `0.5`, the project-wide decision rule, recorded rather than left to be assumed |
| `selection_metric` | `valid_auroc`, the statistic that chose this configuration |
| `config` | the selected hyperparameters, as `_fmt` renders them in `sota_*.csv` |
| `n_configs` | how many configurations were searched |
| `features` | the featurization (`morgan`, `rdkit2d`, a checkpoint name) |

The negative-class probability is `1 - p`, as in every other prediction file here.

**Deliberately not stored: a timestamp.** This project checks bit-exact reproducibility
([`determinism_2026-11-11.md`](determinism_2026-11-11.md)) and a `written_at` column would make two
identical runs produce different files. `config` plus `n_configs` plus `features` is what actually
distinguishes one run's configuration from another's, which is the requirement a timestamp was
standing in for.

## 4 How validation and test rows are kept apart

Three independent mechanisms, because this is the one failure that would be worse than having no
file at all:

1. **Separate files.** `sota_preds_*.csv` and `sota_valid_preds_*.csv` are never written by the same
   `merge` call, and a test asserts the two paths differ for every target.
2. **An explicit `fold` column**, always `valid`.
3. **The test file's format is unchanged** — it has no `fold` column. So concatenating the two
   leaves a column of visible `NaN`s on exactly the test rows rather than a silent mixture. A test
   performs that concat and asserts the NaN count equals the number of test rows.

**For future analyses:** read the validation file for anything that must choose a threshold, a
coverage, a calibrator or a configuration without touching test labels; read the test file for
scoring. Never concatenate them to form "all predictions" — the molecules are disjoint within a fold
but the two sets answer different questions, and a row's `fold` value is the only thing standing
between a validated result and an oracle one.

## 5 Tests

`tests/test_sota_valid_preds.py`, 14 tests. Each runs on a 30-molecule synthetic split written to
`tmp_path` with a one-configuration grid, so no committed result is read or written and the real
baselines are not re-run.

| requirement | test |
|---|---|
| every expected seed and model recorded | `test_every_expected_seed_and_model_is_recorded`, parameterised over logreg/rf/xgb, two seeds |
| molecule ids and labels align with the validation split | `test_validation_predictions_align_with_the_validation_split`, compared against the split file itself |
| no validation/test leakage or overlap within a fold | `test_no_validation_test_overlap_within_a_fold` |
| repeated runs do not mix configurations | `test_a_rerun_replaces_a_configuration_rather_than_appending_it` — also checks another seed's rows survive |
| existing test outputs unchanged | `test_validation_and_test_rows_cannot_be_confused` (column list pinned) and `test_the_committed_test_prediction_files_are_untouched` |
| required columns present | `test_required_columns_are_present` |
| an entrant that supplies nothing | `test_an_entrant_that_supplies_nothing_writes_nothing` |
| a wrong-length vector is caught | `test_a_wrong_length_validation_vector_is_rejected` |
| paths distinct per target | `test_the_validation_path_is_distinct_for_every_target` |

## 6 What producing the missing predictions would take

**Not done. This section is a cost estimate, not a result.**

The validation predictions cannot be recovered from any artifact — they were computed inside a
tuning loop and discarded. Producing them means **re-running the full tuning sweep**, because the
stored vector has to belong to the configuration the selection rule picks, and that is only known
after every configuration has been fitted and scored.

**It is pure CPU.** `logreg`, `rf` and `xgb` fit scikit-learn and XGBoost (`tree_method="hist"`) on
2048-bit Morgan fingerprints; none touches a GPU. Measured cost, taken from the `seconds` column of
the committed `sota_*.csv` rather than estimated:

| target | protocol | folds | logreg | rf | xgb | total |
|---|---|---|---|---|---|---|
| tg2v2 | scaffold | 20 | 302 s | 256 s | 122 s | **680 s** |
| tg2v2 | scaffold_pub | 20 | 303 s | 150 s | 107 s | 560 s |
| tg2v2 | paper_lopo | 11 | 170 s | 83 s | 59 s | 312 s |
| tg2 | all three | 51 | 822 s | 547 s | 352 s | 1,721 s |

So: **~11 minutes** for the three cheap baselines on the corrected set's scaffold protocol — the one
every recent analysis uses — **~26 minutes** for all three protocols on tg2v2, and **~55 minutes**
for both targets and all three protocols. Single-threaded wall clock on this machine, no GPU, no
retraining of anything else.

### The hazard that makes this a decision rather than a chore

`main()` calls `merge(preds_path, preds, ["model", "split", "seed"])`, which **replaces** the
existing rows for each (model, split, seed) it produces. So a naive re-run of `rf` to collect its
validation predictions would also **overwrite the committed test predictions** in
`results/sota_preds_tg2v2.csv` — the file every analysis in this project reads.

That is not hypothetical. `measure_rf_determinism` and
[`determinism_2026-11-11.md`](determinism_2026-11-11.md) establish that the random forest's AUROC is
not bit-reproducible across row orders and that tie flips of ~1e-3 are normal, so the re-run's test
predictions would very likely differ from the committed ones in the last digits — enough to move a
published number without any visible sign that it happened.

### The safe collection procedure

> **Added 2026-11-17, same day.** The guard described below as "option 3" is now implemented:
> `run_sota.py --no-test-preds`. No run has been started and no predictions exist.

`--no-test-preds` is **collection mode**. Fitting, configuration selection and validation-prediction
generation all happen exactly as in an ordinary run; the only difference is that `merge()` is never
called on the test-prediction path — not called with something harmless, not called at all — and the
run prints `collection mode: N test predictions discarded, <path> untouched`. The test predictions
are computed, as they must be for selection to mean anything, and then dropped on the floor.

**The flag protects the test predictions and nothing else.** It is named for them. The metrics file
(`results/sota_<target>.csv`) is merged on the same keys and would still be replaced, so the
procedure pairs the flag with `--out`:

```bash
python scripts/run_sota.py --model logreg,rf,xgb --target tg2v2 --split scaffold \
  --no-test-preds --out /tmp/sota_collect_scratch.csv
```

That writes `results/sota_valid_preds_tg2v2.csv` and touches nothing else under `results/`. A test
asserts the metrics file is *still* written in collection mode, so this pairing is a documented
requirement rather than an accident waiting to be discovered.

Afterwards, confirm it: `git status --short results/` should show only
`sota_valid_preds_tg2v2.csv` as new, and `git diff --stat results/` should be empty.

The two alternatives considered, kept for the record:

1. **Copy first.** Snapshot `results/sota_preds_tg2v2.csv` and `results/sota_tg2v2.csv`, run, then
   diff against the snapshot and decide what to do if they differ. Works, but relies on remembering
   to check, and on knowing what to do about a 1e-3 difference after the fact.
2. **Write elsewhere.** Point `paths()`/`valid_preds_path()` at a scratch target so nothing in the
   committed namespace is reachable. Equally safe, but it needs a code edit per run, which is its
   own hazard.

Collection mode was preferred because it makes the unsafe write impossible from the command line
rather than merely unlikely.

## 7 Status

- **Implemented:** persistence of validation-fold predictions for `logreg`, `rf` and `xgb`, with a
  documented path and format, three mechanisms against mixing them with test rows, and 14 tests.
- **Implemented:** `--no-test-preds` collection mode, so a validation-only re-run cannot replace a
  committed test prediction from the command line (`tests/test_sota_collection_mode.py`, 7 tests,
  including a byte-for-byte snapshot assertion on the test-prediction file).
- **Not implemented:** the same validation storage for the six GPU or subprocess entrants, and any
  protection for the metrics file beyond pairing the flag with `--out`.
- **Not done, and not recoverable without a re-run:** the validation predictions themselves. Every
  comparison in `results/` that would need an off-test threshold for a baseline remains
  oracle-only, and will until a sweep is deliberately re-run under the conditions of §6.
