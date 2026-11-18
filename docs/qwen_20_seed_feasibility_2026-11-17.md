# The Qwen arm is not bit-reproducible: audit, disclosure map and a protocol for replacing it — 2026-11-17

**Status: the 20-seed extension was NOT performed and will not be.** `docs/qwen_20_seed_comparison_2026-11-17.md`
does not exist and should not be created from the existing artifacts. One 17-minute GPU probe was run
to establish why; **no 20-seed run was started, no model was retrained beyond that single probe seed,
and no committed file was modified or deleted** — `git diff` over the repository is empty. All
original Qwen predictions, per-epoch predictions, metrics and the ten LoRA adapters are preserved
(§3), and the probe's own artifacts are retained as evidence (§3.2).

*Finalized 2026-11-18 with the probe result, the disclosure map (§5) and the replacement protocol (§6).*

## Verdict first

**The committed `tg2v2` Qwen run was produced without `--deterministic`, so it cannot be reproduced,
and neither can any run made the same way.** A re-run of seed 0 under the otherwise-identical
configuration reproduces the untouched base model **exactly** and then diverges the moment training
begins:

| epoch | what it is | max abs Δ log-odds vs committed (valid) | mean abs Δ | identical? |
|---|---|---|---|---|
| **0** | **untouched base model, adapter at B = 0, inference only** | **0** | **0** | **yes, bit-exact** |
| 1 | after one training epoch | 0.5625 | 0.174 | no |
| 2 | after two | 4.4375 | 0.750 | no |
| 3 | after three | 6.5000 | 1.944 | no |

Test fold shows the same pattern (0 → 0.500 → 2.750 → 4.750). The molecules and labels are asserted
identical at every epoch, so this is a divergence in the model, not in the data.

It changes outcomes, not just trailing digits. On seed 0 the re-run selected **epoch 3** where the
committed run selected **epoch 2**, and scored:

| seed 0, test fold | committed | deterministic re-run | Δ |
|---|---|---|---|
| AUROC | 0.9519 | 0.9243 | **−0.0276** |
| AUPRC | 0.9747 | 0.9656 | −0.0091 |
| Brier | 0.1099 | 0.0773 | **−0.0326** |
| MCC | 0.6971 | 0.8631 | +0.1660 |
| selected epoch | 2 | 3 | — |

This matches what the project already measured: `docs/forgetting.md` recorded two runs of one
configuration differing by **0.028 mean AUROC with per-seed swings to 0.18**.

**Why the extension is dead rather than merely expensive.** Seeds 10–19 produced today would be a
different noise draw from seeds 0–9, and nothing recovers comparability:

- **With `--deterministic`** — changes the frozen configuration, and seeds 0–9 would still be
  irreproducible, so the twenty seeds would straddle two regimes.
- **Without it** — a non-deterministic run cannot reproduce a non-deterministic run. This does not
  restore comparability; it conceals its absence while presenting the result as one experiment.

## 1 What the probe proves, and what it does not

The probe is stronger evidence than "the numbers moved", because **epoch 0 is an inference-only
readout of the untouched base model**, and `docs/reproducibility.md` Stage 1 established that
inference is bit-exact with no flags set at all.

**Epoch 0 matching at max |Δ| = 0 on both folds proves the configuration was correctly identified:**
same base model, same 4-bit NF4 quantization, same 720-molecule `--policy exact` table, same prompt
construction including the conditional `Compound name:` field, same two-order digit readout, same
seed-0 scaffold split, same labels. Peak VRAM also matches the committed run to all sixteen digits
(8.046885967254639 GiB), a further fingerprint that the `--kl 0` code path and molecule set agree.

**Epoch 1 onward diverging localizes the irreproducibility to training**, which is exactly the
mechanism `docs/reproducibility.md` Stage 2 diagnosed: the forward pass and loss are reproducible;
the accumulated gradient is not, because PyTorch selects backward kernels that reduce in a
nondeterministic order. Training examples 0–7 agree; example 8 — the first forward after the first
weight update — is where it breaks.

**What it does not prove.** That the committed run was *definitely* invoked without the flag, rather
than in some other configuration differing only in training. Epoch-0 identity excludes every
difference in data, prompt, readout, split, labels and base model; the missing flag is the surviving
explanation that also fits the timing (probe 1308 s/seed against the committed 826 s; deterministic
algorithms are slower, and the `det_kl0`/`combined_kl0` reference pair moves the same way, 985 s vs
856 s). It is a diagnosis, not a confession, and §6 makes the distinction moot by replacing the run
rather than arguing about it.

## 2 What this does and does not invalidate

The limitation is **not** "the Qwen results are wrong". It is narrower and worth stating precisely,
because the three claim types in the existing reports are affected very differently.

| claim type | example | status under the limitation |
|---|---|---|
| **Identity on the committed artifact** | "gate and fallback agree on every accepted molecule in 39 of 40 cells" (`qwen_validation_baseline_comparison_2026-11-17.md` §4.4) | **Still true of this artifact**, and checkable from the committed files. What weakens is *generality*: another draw of the same configuration might not show it. Needs a disclosure, not a retraction. |
| **Mechanism / structural** | Qwen's Brier deficit is a resolution deficit, not a reliability one; confidence ordering does not transfer valid→test | **Largely robust.** These are properties of the model family and of 49–97-molecule folds, not of one draw — but they are measured on one draw, so the effect sizes carry the noise. |
| **Per-seed and mean numeric** | "test AUROC 0.857", "ΔAUROC −0.0246 vs XGBoost" | **Draw-specific.** Expected to move by ~0.03 in the mean and up to 0.18 per seed. |

### 2.1 The comparison that the noise actually threatens

One headline deserves singling out, because the arithmetic is uncomfortable:

| quantity | value |
|---|---|
| Qwen's mean AUROC deficit vs XGBoost (10 seeds) | **0.0246** |
| Documented run-to-run spread of the Qwen arm (`forgetting.md`) | **0.028** |
| This probe's seed-0 AUROC move | **0.0276** |

**The AUROC gap between Qwen and XGBoost is smaller than the Qwen arm's own run-to-run
variability.** On AUROC, the ordering of those two models is not resolvable against the
nondeterminism, and the 10-seed report's §2.3 — which already declined to claim it, reporting
Δ = −0.0246 with Holm p = 0.32 and 2/10 seeds — happens to land on the right side of this for the
wrong reason. Its conclusion holds; its stated reason (seed count) was incomplete.

The Brier comparison is better placed but not untouched: the gap is 0.0353 against a probe move of
0.0326. On seed 0 specifically the direction did **not** flip — the re-run improved Qwen's Brier to
0.0773, still behind XGBoost's 0.0507 on that fold — and the 10/10-seed result is robust to *seed
sampling*. Whether it is robust to a re-draw of the *training noise* is untested, and one seed
cannot settle it.

**What survives intact** is the finding that does not depend on a metric gap at all: at the
validation-frozen 20% cut the gate and fallback classify identically on nearly every accepted
molecule, so the cascade cannot correct anything. That is an identity, and §4.3 of the comparison
report showed even the oracle ceiling is zero.

## 3 Preservation

### 3.1 Original artifacts — verified intact

`git diff` on each is empty; nothing was rewritten, and no file was deleted.

| artifact | contents | md5 (first 12) |
|---|---|---|
| `results/jev_qlora_preds_tg2v2.csv` | 1,379 rows — seeds 0–9, valid + test, selected epoch | `dcfdcdb504dd` |
| `results/jev_qlora_epochs_tg2v2.csv` | 5,516 rows — seeds 0–9, epochs 0–3, both folds | `7bba9f8642c2` |
| `results/jev_qlora_tg2_tg2v2.csv` | 10 metrics rows | `dd9a90dc8039` |
| `checkpoints/jev_qlora_tg2v2/seed0…seed9` | ten LoRA adapters, each with `adapter_model.safetensors`, `adapter_config.json`, `README.md` | all present |

The per-epoch file is the most valuable of these and must not be regenerated or pruned: it is what
lets the frozen `valid_auroc` epoch rule be re-derived without a GPU, and it is the only reason §1's
epoch-by-epoch diagnosis was possible at all.

### 3.2 Probe artifacts — retained as evidence

| file | size | contents |
|---|---|---|
| `results/jev_qlora_epochs_reprobe_det.csv` | 44.0 KB | seed 0, epochs 0–3, both folds — the table §1 is read off |
| `results/jev_qlora_preds_reprobe_det.csv` | 10.8 KB | seed 0, selected-epoch predictions |
| `results/jev_qlora_tg2_reprobe_det.csv` | 231 B | one metrics row |
| `results/reprobe_det.log` | 12.8 KB | the run's log, including its `determinism:` line |
| `checkpoints/jev_qlora_reprobe_det/seed0` | 165 MB | the probe's LoRA adapter |

None of these overwrite anything: the `reprobe_det` tag routes every output to its own path.

## 4 Phase 1 audit — everything other than the training regime came back clean

### 4.1 The frozen configuration, as read from the code

| item | value | source |
|---|---|---|
| base model | Qwen3.5-9B, 4-bit NF4 | `src/models/qwen.py:load_qwen_4bit` |
| adapter | LoRA r = 16, α = 32, dropout 0.05, `target_modules="all-linear"` | `run_jev_qlora.load_trainable` |
| optimizer / LR / grad accum | PagedAdamW8bit / 1e-4 / 8 | `OPTIMS`, `LR`, `ACCUM` |
| epochs | 3, plus epoch 0 = untouched base | `--epochs 3`; epochs file holds 0–3 |
| **checkpoint selection** | **best validation Brier** | `run_jev_qlora.main` |
| prompt | `Compound SMILES: …`, plus `Compound name: …` only where a name exists; chat template `probe`; prefill `Best answer: [` | `build_inputs`, `src/models/jev_readout.py` |
| readout | logit of option digit "1" vs "2", averaged over both option orders, stored unsquashed | `option_logits`, `log_odds` |
| labels | 720-molecule corrected set, `--policy exact`, `--data combined`, `--kl 0` | metrics row `jev_qlora_kl0` |

**The selection rule matters for any replacement.** The committed run selects on validation Brier;
`src/evaluation/epoch_rule.py` superseded that with `valid_auroc` on 2026-11-17, and every current
analysis reads the frozen-rule arm re-derived from the per-epoch file
(`docs/qwen_performance_gap_2026-11-17.md`). A replacement run must therefore store per-epoch
predictions, or the arm in force cannot be reconstructed.

### 4.2 Seeds 10–19 do not exist for Qwen

Both the predictions and per-epoch files hold seeds 0–9 only.

### 4.3 The splits for seeds 10–19 exist and agree exactly

`chem.scaffold_split`, which `run_jev_qlora.py` derives itself, matches `results/splits_tg2v2.csv`,
which the baselines read, on **train, validation and test membership and on every label, for all
twenty seeds**. Identical splits across models are guaranteed by construction. This property is
unaffected by the reproducibility problem and need not be re-established later.

| seed | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 |
|---|---|---|---|---|---|---|---|---|---|---|
| validation molecules | 67 | 78 | 72 | 66 | 74 | 72 | 72 | 49 | 94 | 73 |
| test molecules | 72 | 66 | 72 | 70 | 70 | 72 | 72 | 67 | 50 | 71 |

### 4.4 The baselines need no new runs, and are reproducible

`logreg`, `rf` and `xgb` already cover **all twenty seeds on both folds**
(`sota_preds_tg2v2.csv`, `sota_valid_preds_tg2v2.csv`). `docs/determinism_2026-11-11.md` §2 measured
their full fit–tune–score pass at spread **0.0000** across repeats. The random forest is sensitive to
**row order**, not run-to-run noise, and row order is pinned by the committed split file. So the
baseline half of a 20-seed comparison is already in hand and already reproducible.

### 4.5 Environment — unchanged, which is why the probe is interpretable

torch 2.14.1+cu130 · transformers 5.21.0 · peft 0.21.2 · bitsandbytes 0.50.2 · numpy 2.5.4 ·
`causal_conv1d` **not installed** (same reference-kernel fallback as `det_kl0.log`) · RTX 5070 Ti
15.89 GiB, `check_gpu.py` PASS, peak 8.05 GiB.

These are the versions `docs/reproducibility.md` records for the determinism study, so the
environment is not a confound — epoch 0 reproducing bit-exactly is direct evidence of that.

### 4.6 Why the invocation had to be inferred

**The `tg2v2` run left no log.** Every other QLoRA run has one, and a `--deterministic` run
announces itself on its first line:

```
determinism: {'seed': 0, 'strict': True, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
              'deterministic_algorithms': True, 'cudnn_deterministic': True, 'tf32': False}
```

No `results/jev_qlora_tg2v2.log` exists, no document states the command, and `--deterministic`
defaults to off. Timing could not settle it either: the committed run is 1.14 s/molecule against
`combined_kl0`'s 1.36 and `det_kl0`'s 1.56 — faster than both, because the 89 molecules the corrected
policy adds are ChEMBL rows with no `Compound_Name` and therefore shorter prompts.

**Fix this regardless of what else is decided:** have `run_jev_qlora.py` write its own log, or record
the resolved argument namespace into the metrics CSV. This audit cost a GPU probe to answer a
question one line of provenance would have answered for free, and the cost recurs otherwise.

### 4.7 A second blocker, had the first not bitten

`main()` loops `for seed in range(seeds)`, so **seeds 10–19 cannot be run alone**: `--seeds 20`
retrains 0–9 as well. At the probe's measured 1308 s/seed in deterministic mode a 20-seed run is
**~7.3 hours**, not the ~5.5 h the committed `train_s` implied. Adapters add ~1.7 GB.

## 5 Disclosure map: where the limitation belongs

Nine committed documents read the original Qwen artifacts. **No document needs its numbers changed**
— they correctly describe the artifact they were computed from. What each needs is a statement of
what that artifact is. Ordered by how much the limitation bites.

> **Drafted 2026-11-18.** The disclosures below are now written into all nine documents: 161 lines
> added, 2 lines rewritten in place (both reproduced with their original content), **no number
> altered anywhere**. `scripts/check_paper.py` still passes all 325 recomputed values. Each note is
> tailored to what that document's claims actually depend on rather than pasted verbatim, because
> the exposure differs by an order of magnitude across them — compare `qwen_diagnostic`'s small
> per-publication cells against `qwen_selective_cascade`'s identity result.

| # | document | what it draws from the Qwen arm | disclosure needed |
|---|---|---|---|
| 1 | **`paper.md`** | The headline negative result. **See §5.1 — this one is not the `tg2v2` run and has its own, larger problem.** | **Highest priority** |
| 2 | `qwen_validation_baseline_comparison_2026-11-17.md` | 10-seed metrics, cascades, transfer; its §2.3 AUROC gap is inside the noise (§2.1 above) | §1.6 conventions + a limitation; the §2.1 arithmetic should be stated explicitly in its §7 |
| 3 | `qwen_performance_gap_2026-11-17.md` | The gap decomposition and the epoch-rule finding; both re-derived from the per-epoch file of one draw | A note that the decomposition is of one draw; the *relative* shares are more robust than the absolute gap |
| 4 | `qwen_diagnostic_2026-11-16.md` | Per-seed standing, per-publication error, similarity bands, cliff accuracy, concordance φ, the risk-coverage table | Its per-seed and per-publication breakdowns are the most noise-exposed tables in the project — small cells, one draw |
| 5 | `qwen_selective_cascade_2026-11-17.md` | The zero-disagreement identity and the oracle risk-coverage curves | The identity is a fact about the artifact; say so, and that generality is untested |
| 6 | `scaffold_conditioning_2026-11-17.md` | Per-seed scaffold-conditioning correlations for `qwen_qlora` (−0.876 to −0.977) | Correlations over 10 seeds from one draw; disclose |
| 7 | `qwen_pilot_2026-11-16.md` | The original pilot, and an adapter-reload check asserting it reproduces `jev_qlora_preds_tg2v2.csv` | **Note the asymmetry explicitly:** reloading a *saved adapter* reproduces predictions exactly (inference is deterministic); re-*training* does not. The pilot's reload check is valid and is not evidence of training reproducibility. |
| 8 | `tg2v2_sweep_2026-11-11.md` | Records the run and its best-epoch distribution (2 on six seeds, 1 on two, 3 on two) | One line — that distribution is draw-specific, and the probe moved seed 0 from 2 to 3 |
| 9 | `verification_2026-11-11.md` | Cites the metrics file's existence as the reason a GPU re-run was unnecessary | One line — the artifact exists but is not reproducible, so "already exists" is not "can be regenerated" |

**Proposed wording, reusable verbatim:**

> The Qwen predictions this document reads come from a run made without `--deterministic` and are
> therefore not bit-reproducible: a deterministic re-run of seed 0 matches the base model exactly and
> then diverges, selecting a different epoch and moving test AUROC by 0.028
> (`docs/qwen_20_seed_feasibility_2026-11-17.md` §1). Every number here correctly describes that
> artifact. Quantities of the order of 0.03 AUROC or Brier should be read as within the arm's
> run-to-run variability unless stated otherwise.

### 5.1 The paper's headline Qwen number is a *different* run, and in worse shape

Tracing `paper.md`'s "0.850 ± 0.058" to its source: it is **`results/jev_qlora_tg2_combined.csv`**
(mean AUROC 0.8497 ± 0.0577 — an exact match), not the `tg2v2` run. That file is dated
**2026-10-27 23:55**, its log `results/jev_qlora_combined.log` contains **zero** `determinism:` lines,
and the determinism fix landed the following day (`det_kl*`, 2026-10-28 18:46).

**So the paper's primary negative claim rests on a non-deterministic Qwen run as well** — and here the
noise is a larger fraction of the effect:

| | |
|---|---|
| paper's claimed effect | ΔAUROC **−0.049**, 95% CI [−0.076, −0.021], p = 0.007 |
| documented run-to-run spread of this arm | **0.028** mean AUROC |

The spread is **more than half the claimed effect**, and the lower edge of the CI (−0.021) is below
it. The paper already discloses the 0.028 figure at line 1873, but attaches it to a *different*
comparison (a v1-vs-v2 cross-run contrast it correctly dismisses), not to its own headline.

**Two further findings surfaced while drafting the disclosure, and both are reporting errors in the
paper rather than new facts about the models.**

1. **§4.6 of the paper is inaccurate as written.** It states that "After §5.4, all language-model
   training enables `torch.use_deterministic_algorithms(True, warn_only=False)` …". That is true of
   the `det_kl*` runs and false of **both** QLoRA arms the paper reports: the abstract's arm predates
   the fix by one day, and the corrected-set arm **postdates it by two weeks** and still did not use
   the flag. §4.6 now carries a correction table naming both.
2. **The headline value is not covered by the paper's own verifier.** `scripts/check_paper.py` reads
   `results/jev_qlora_tg2_tg2v2.csv` and `results/tuned_baselines_tg2.csv` — the latter containing
   only `logreg_tuned`, `rf_tuned`, `xgb_tuned` rows — and **never reads
   `results/jev_qlora_tg2_combined.csv`**, the source of `0.850 ± 0.058`. So §10.3's claim that
   "every headline number is recomputed from a committed result table" has an exception, which §10.3
   now records as a blocking item. The value is traceable; it is simply unchecked.

Two further details the replacement should settle rather than argue:

- Deterministic runs of the nearest configurations exist and differ materially: `det_kl0` is
  0.8177 ± 0.0723 and `det_kl1` is 0.8556 ± 0.0928, against the paper's 0.8497. A deterministic
  number for the paper's arm is **0.03 away in either direction** depending on the KL setting.
- The paper's metrics row is labelled `jev_qlora`, with no `kl` suffix, so it predates the flag's
  naming and **its KL setting is not recorded in the artifact**. That is a provenance gap
  independent of determinism.

This does not mean the paper's conclusion is wrong — three later analyses on better data all put
Qwen behind the fingerprint baselines, and the 10-seed report's Brier result is 10/10 seeds. It means
**the paper's single most important number is currently not reproducible and not provenanced**, which
is the strongest argument in this document for doing the replacement run.

## 6 Proposed protocol for a reproducible 20-seed Qwen experiment

Not started. This is a plan, costed and ready to execute on a decision.

### 6.1 Determinism settings

`--deterministic` applies `src/models/determinism.py`, which `docs/reproducibility.md` §Stage 2
showed drives per-example loss, LoRA weight and log-odds differences to **exactly 0** across repeats:

| knob | value | why |
|---|---|---|
| `torch.use_deterministic_algorithms(True)` | on | **the one that matters** — without it the backward pass picks nondeterministic reduction orders |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8` | required by the above; alone it changes nothing |
| cuDNN deterministic | on | — |
| TF32 matmul | off | already off in this environment |
| `strict` | true | raise on a nondeterministic kernel rather than silently falling back. **Do not pass `--loose`** |
| optimizer | `paged8bit` (unchanged) | it is an *amplifier*, not the cause; keeping it preserves the configuration. `adamw` costs ~0.7 GiB more and buys nothing once the kernels are pinned |

**Validation that the setting took effect, before trusting 7 hours of compute:** the log's first line
must read `determinism: {... 'deterministic_algorithms': True ...}`, and the run must be preceded by
the §6.5 two-seed repeat check.

### 6.2 Configuration — frozen, with one deliberate change and one addition

Identical to §4.1 in every respect — base model, LoRA geometry, optimizer, LR, accumulation, epochs,
prompt, readout, `--policy exact`, `--data combined`, `--kl 0` — with:

- **The one deliberate change:** `--deterministic`. This is what makes it a *new* experiment rather
  than an extension, and it must be stated as such everywhere the result appears.
- **One addition, not a change:** `--epochs 4` is worth considering, because the probe's seed 0
  selected the last available epoch (3), which means the selection rule was truncated rather than
  satisfied. The committed run's distribution (2 on six seeds, 1 on two, 3 on two) suggests 3 is
  usually enough. **Recommendation: keep `--epochs 3`** so the only difference from the original is
  determinism, and record the number of seeds that select the final epoch as a reported diagnostic.

### 6.3 Checkpoint selection

**Select on `valid_auroc` via `src/evaluation/epoch_rule.py`** — the rule in force — and **also store
every epoch's predictions** so the superseded `valid_brier` arm and any future rule remain derivable
without a GPU. Concretely:

1. Keep `run_jev_qlora.py`'s existing per-epoch dump (`jev_qlora_epochs_<tag>.csv`, epochs 0–N).
   This is the primary artifact; the single selected-epoch file is a convenience derived from it.
2. Save the adapter for the epoch the **frozen rule** selects, and record the selected epoch per seed
   in the metrics CSV. The current script saves one adapter per seed chosen by validation Brier,
   which is what blocked `docs/qwen_full_precision_readout_2026-11-17.md`; selecting by the rule in
   force removes that block.
3. Never select on anything computed from a test fold. The rule reads validation only.

### 6.4 Artifact storage and provenance

| artifact | path | note |
|---|---|---|
| per-epoch predictions | `results/jev_qlora_epochs_tg2v2_det20.csv` | **the primary artifact** |
| selected-epoch predictions | `results/jev_qlora_preds_tg2v2_det20.csv` | derived |
| metrics | `results/jev_qlora_tg2_tg2v2_det20.csv` | add columns: selected epoch, rule name, `kl`, policy, deterministic flag |
| adapters | `checkpoints/jev_qlora_tg2v2_det20/seed0…seed19` | ~3.4 GB |
| **log** | `results/tg2v2_det20.log` (this protocol first wrote `results/jev_qlora_tg2v2_det20.log`; the run used the shorter name and this row is corrected to match the file that exists) | **mandatory**, must contain the `determinism:` line |
| provenance | `results/jev_qlora_provenance_tg2v2_det20.json` | added during the run: a durable record of the resolved arguments and environment, independent of whether stdout was captured |

A **new tag (`tg2v2_det20`) is the whole safety mechanism**: it routes every output to a new path, so
the original artifacts in §3.1 cannot be touched by the run. Verify afterwards with
`git diff --stat results/` (must be empty) and `git status --short results/` (must show only
`*_det20` files).

**Record the invocation.** The minimum fix is to tee the run into the log above; the better fix is to
write the resolved argument namespace into the metrics CSV, so provenance travels with the data rather
than with a sibling file.

### 6.5 Validation procedure

Run these **in order**, and stop at the first failure:

1. **Determinism self-check, 2 seeds, before the full run (~45 min).** Run `--seeds 2 --deterministic`
   twice into two scratch tags and assert the per-epoch files are **byte-identical**. This is the
   check `jev_qlora_preds_repro{1,2,3}.csv` passed historically (one shared md5), and it is the only
   evidence that the 20-seed run means anything. Budget it; do not skip it.
2. **Seed-independence check (free, inside the above).** Assert seed 0's rows from the 2-seed run are
   identical to seed 0's rows from a 1-seed run. `main()` reuses one model object across seeds, so
   this establishes that a seed's result does not depend on what preceded it — the property that makes
   per-seed numbers interpretable.
3. **Full run, `--seeds 20`, ~7.3 h.**
4. **Split integrity.** Re-assert §4.3 against `splits_tg2v2.csv` for all 20 seeds: molecule sets,
   labels, and zero validation/test overlap per fold. Already-passing code: the assertions in
   `artifacts()` of `scripts/analyse_valid_baseline_comparison.py` cover exactly this and should be
   pointed at the new file.
5. **Cross-model compatibility.** Assert the new Qwen folds are identical sets with identical labels
   to the baselines' for all 20 seeds — the check that currently limits paired analysis to seeds 0–9.
6. **Preservation.** `git diff --stat results/` empty; the §3.1 md5s unchanged.
7. **Overlap with the old draw, reported not asserted.** Compare the new seeds 0–9 against the
   preserved originals and *report* the per-seed AUROC/Brier deltas. This is the honest measurement
   of how large the nondeterminism was across ten seeds, rather than the one seed §1 measured — a
   genuine contribution, and the number every disclosure in §5 currently has to borrow from
   `forgetting.md`.
8. **Re-run the analyses** (`analyse_valid_baseline_comparison.py` and the cascade/gap scripts) against
   the new arm, as new `qvb_*`/`cascade_*` outputs under new names.

### 6.6 Cost

| item | cost |
|---|---|
| determinism self-check (2 seeds × 2 runs) | ~1.5 h GPU |
| full 20-seed run | ~7.3 h GPU |
| analysis re-run | minutes, CPU |
| storage | ~3.4 GB adapters + ~1 MB CSVs |
| **total** | **~9 h GPU, one session, no new data, no new code beyond logging and the selection-rule switch** |

## 7 Preserving the original versus starting a new experiment

These are not competing options — **the first is mandatory, the second is a decision** — and the
distinction is worth being precise about because they answer different questions.

**Preserving the original** keeps the ten adapters, the per-epoch predictions and the metrics exactly
as they are, and keeps every existing report's numbers valid *as descriptions of that artifact*. What
it buys: the whole analytical chain — the diagnostic, the gap decomposition, the cascade identity, the
10-seed comparison — remains readable, auditable and re-analysable without a GPU. What it cannot buy:
**the artifact can never be regenerated.** If it were lost, it would be gone, which is why §3.1 matters
more than it looks. And every claim it supports inherits one unfalsifiable caveat — that it describes
one draw from a process whose spread is about the size of the effects being discussed. Preservation is
not a weaker form of reproducibility; it is a different thing, and the honest name for it is
*archival*.

**Starting a new deterministic experiment** produces an arm where any number can be regenerated
bit-for-bit by anyone with the same environment, on twenty seeds instead of ten, selected by the rule
actually in force, with provenance recorded in the artifact. What it buys: the per-seed tables stop
being one sample of an unmeasured distribution; the §2.1 problem — an effect smaller than the noise —
either resolves or is shown to be unresolvable; and §6.5 step 7 measures the nondeterminism across ten
paired seeds for the first time. What it costs: ~9 h GPU, and an honest statement in four documents
that their per-seed numbers belong to a superseded draw. It is **not** an extension of the original
and must never be presented as one — the twenty new seeds are internally consistent with each other
and with nothing that came before.

### Recommendation

**Do the new deterministic 20-seed run, and make it the primary result in the paper. Keep the original
as the archived first draw, cited for the analyses built on it.**

The reason is §5.1, not the seed count. The paper's single most important number — ΔAUROC −0.049,
95% CI [−0.076, −0.021], p = 0.007 — comes from a run that is not reproducible, whose KL setting is
not recorded in its own artifact, and whose documented run-to-run spread (0.028) is more than half the
claimed effect with the CI's near edge inside it. A reviewer who asks "can you regenerate this?" has
to be told no. That is the kind of question that is asked, and the answer currently available is the
wrong one. Nine hours of GPU is a cheap price for being able to answer it.

Three things make the recommendation easier than it sounds:

1. **The conclusion is not at risk, only its footing.** Three independent later analyses on the
   corrected 720-molecule set put Qwen behind the fingerprint baselines, the Brier deficit is 10/10
   seeds, and the cascade result is an identity rather than a margin. The replacement is very likely to
   reproduce the direction while tightening the evidence — and if it does not, that is something the
   project needs to know before publication rather than after.
2. **Half the work is already done and already reproducible.** The baselines cover all twenty seeds on
   both folds, the splits are verified identical across models for all twenty, and the analysis scripts
   and their integrity assertions exist. Only the Qwen arm is missing.
3. **It converts a liability into a contribution.** §6.5 step 7 turns the audit into a measured result:
   a paired, ten-seed quantification of how much QLoRA nondeterminism moves a per-seed AUROC. The
   project has that finding anecdotally from `forgetting.md` and from one probe seed; the replacement
   run measures it properly, at no extra cost.

**What the new run must not be allowed to claim.** Twenty seeds narrow intervals; they do not address
publication-level generalization or dataset provenance. The twenty scaffold folds draw on the same 16
source papers and the same 720 molecules, folds are not paper-disjoint, and
`docs/qwen_diagnostic_2026-11-16.md` §3 found Qwen's error rate varies by source paper. The effective
sample size stays below the nominal seed count, exactly as §5.4 of the 10-seed report already states.

### If the run is declined

Then the paper's Qwen claim should be **re-sourced to `det_kl0`/`det_kl1`**, which are deterministic
and reproducible, with the effect size restated on whichever is the matching KL arm (0.8177 ± 0.0723
or 0.8556 ± 0.0928, against the current 0.8497 ± 0.0577) — and the resulting change in the headline
number disclosed. That is strictly worse than the replacement run: it is on 631 molecules, on ten
seeds, under the superseded label policy, and it still leaves the paper's KL setting unprovenanced.
But it is reproducible, and reproducible-and-restated beats irreproducible-and-unchanged.

## 8 Reproducing the probe

```bash
python scripts/run_jev_qlora.py --seeds 1 --epochs 3 --data combined --kl 0 --policy exact \
  --deterministic --tag reprobe_det
```

It will not reproduce the committed seed 0, and §1 is the record of that. Running it a second time
*will* reproduce this probe, because this probe was deterministic — which is the asymmetry the whole
document is about.
