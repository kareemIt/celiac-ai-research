# The 0.056 was not nondeterminism. It was training-row order.

**Date:** 2026-11-11
**Probe:** `scripts/measure_rf_repeats.py`
**Tables:** `results/rf_repeats_paper_lopo.csv`
**Tests:** `tests/test_split_file_equivalence.py`
**Status of the earlier account:** `docs/tg2v2_sweep_2026-11-11.md` §2 is **corrected**, not replaced.
Its numbers are all right; its causal attribution is wrong. No committed result file was changed.

## 1. The claim under test

§2 of the sweep recorded the random forest's leave-one-publication-out mean moving
**0.612 → 0.668 with no change in its data**, with one 11-molecule fold moving 0.600 → 0.900, and
concluded:

> Their v1-to-v2 differences are a re-run of the same experiment on the same input, so they measure
> run-to-run nondeterminism and say nothing about the label policy.

That licensed two further statements — that `paper_lopo` "cannot resolve 0.05 on this dataset
because its own re-run does not" (§5.11, §5.22), and that §5.13 and §5.16 could not be corrected
because their input was byte-identical (§10). All three rest on the word *nondeterminism*.

**It is not nondeterminism. Every number above is exactly reproducible on demand.**

## 2. The pipeline is deterministic, at every stage we can isolate

| stage | test | result |
|---|---|---|
| label table, molecule order | `tg2.combined` three times, SHA-256 of the SMILES sequence | **identical** |
| labels | SHA-256 of the label vector | **identical** |
| Morgan features | SHA-256 of the 720 × 2048 uint8 matrix | **identical** |
| scaffold split | SHA-256 of the concatenated index arrays | **identical** |
| full fit–tune–score pass, repeated | `repeat` arm, 10 passes per fold, 11 folds | **spread 0.0000 on every fold**, one configuration selected every time |

`chem.morgan` is a pure function of the SMILES list; `chem.group_split` draws from
`np.random.default_rng(seed)` over `np.unique`'s sorted output; no stage iterates a Python `set` or
depends on hash order. So the preprocessing audit comes back clean, and — against the earlier
note's expectation — so does the model fit: **re-running the committed random-forest configuration
inside one process gives the same AUROC bit for bit.**

Running the committed pipeline today on `results/splits_tg2.csv` returns a `paper_lopo` mean of
**0.6122**, and on `results/splits_tg2v2.csv` **0.6683**. Both match their committed values and
both are stable across repeats. Two deterministic runs that differ by 0.056 differ because their
*inputs* differ.

## 3. What actually differs between the two split files

The sweep called the publication arms "byte-identical". They are not, and the difference is easy
to miss because everything one would check agrees. Aligned on `(seed, fold, smiles)`:

| | |
|---|---|
| molecules | 444 in both, no additions, no removals |
| labels (`y`) | agree on **all 4,884 rows** |
| fold assignment | agrees on all 4,884 rows |
| `paper`, `held_out_paper` | agree on all 4,884 rows |
| `source` | **differs on 341 rows — 31 distinct molecules — all chembl → pubchem** |
| **stored row order** | **differs: 2,797 of 4,884 positions hold a different molecule** |

The mechanism is mundane. `tg2.combined` emits the PubChem block and then the ChEMBL rows PubChem
does not already cover. Under the corrected policy 31 of these 444 molecules acquire a usable
PubChem IC50, so they move out of the ChEMBL block and into the PubChem one. `export_splits.py`
writes rows in table order. The experiment is identical; the order the rows arrive in is not.

**Row order is an input to a random forest.** The bootstrap for each tree is a draw of row
*positions* from `random_state`; the same seed therefore selects the same positions but a different
set of molecules once the rows have moved. Logistic regression, which optimises a sum over rows, is
indifferent.

That prediction is directly testable against the committed sweep, and it holds exactly:

| entrant | v1 `paper_lopo` | v2 | Δ | order-dependent? |
|---|---|---|---|---|
| ChemBERTa-2 frozen | 0.700873 | 0.700873 | **0.000000** | no — per-molecule embedding + convex head |
| Logistic regression | 0.624484 | 0.624484 | **0.000000** | no — order-invariant objective |
| **Random forest** | 0.612205 | 0.668296 | **+0.056091** | **yes — bootstrap over row positions** |
| XGBoost | 0.573159 | 0.576035 | +0.002876 | yes — `subsample=0.8` |
| Chemprop | 0.541808 | 0.546337 | +0.004529 | yes — minibatch order |
| MoLFormer-XL frozen | 0.604402 | 0.615340 | +0.010938 | yes — head sees reordered rows |
| CheMeleon | 0.635452 | 0.637179 | +0.001727 | yes |
| TabPFN | 0.653045 | 0.657008 | +0.003963 | yes — in-context row order |
| ChemBERTa-2 fine-tuned | 0.674913 | 0.668023 | −0.006890 | yes |
| Chemprop + RDKit | 0.681482 | 0.665015 | −0.016467 | yes |

**The two entrants whose algorithms cannot see row order moved by exactly zero, to six decimal
places.** Every entrant that samples or streams rows moved. A nondeterminism account predicts no
such split — thread scheduling would perturb the frozen linear models too, and would not leave two
of ten at exactly 0.000000.

## 4. How far the pipeline really moves, and under what

Four arms on the `paper_lopo` folds, each a complete fit–tune–score pass with one thing perturbed
(`scripts/measure_rf_repeats.py`; per-fold rows in `results/rf_repeats_paper_lopo.csv`):

- **`repeat`** — nothing changed. The control.
- **`serial`** — `n_jobs=1` instead of the committed `-1`, removing joblib's thread-completion
  ordering, which the earlier note named as the cause.
- **`reseed`** — a different `random_state`, data and folds fixed.
- **`permute`** — the training rows in a different order: same molecules, same labels, same fold,
  and the validation and test folds untouched.

Ten repeats of each arm on each of the 11 folds, 330 complete fit–tune–score passes
(`results/rf_repeats_paper_lopo.csv`). Per-fold AUROC spread, max − min over the ten repeats:

| fold | test molecules | `repeat` | `reseed` | `permute` |
|---|---|---|---|---|
| 0 | 52 | 0.0000 | 0.0922 | 0.0630 |
| 1 | 52 | 0.0000 | 0.0966 | 0.0369 |
| 2 | 106 | 0.0000 | 0.0476 | 0.0928 |
| 3 | 38 | 0.0000 | 0.1955 | 0.1186 |
| 4 | 44 | 0.0000 | 0.0105 | 0.0137 |
| 5 | **11** | 0.0000 | 0.3000 | **0.5000** |
| 6 | 36 | 0.0000 | 0.1137 | 0.1438 |
| 7 | **10** | 0.0000 | **0.5625** | 0.3125 |
| 8 | 10 | — | — | — *(single-class fold; AUROC undefined)* |
| 9 | 66 | 0.0000 | 0.1891 | 0.1871 |
| 10 | 19 | 0.0000 | 0.3824 | 0.2941 |
| **mean over folds** | | **0.0000** | **0.0970** | **0.0744** |

The last row is the quantity the sweep compared. Read it against the thing being explained:

| | mean AUROC | range over repeats |
|---|---|---|
| `repeat` | 0.6683 | 0.6683 – 0.6683 |
| `permute` | 0.6426 | **0.6124 – 0.6869** |
| `reseed` | 0.6442 | 0.5933 – 0.6903 |
| committed v1 | **0.6122** | — |
| committed v2 | **0.6683** | — |

**The 0.056 is not merely consistent with row order; it is most of what row order produces.** The
`permute` arm's own range is 0.0744 wide, and the two committed means sit at its two ends —
0.6122 against a permute minimum of 0.6124, and 0.6683 against a maximum of 0.6869. The `repeat`
arm reproduces the committed v2 value to four decimals with a spread of exactly zero. Nothing here
is noise; the two published numbers are two draws from a distribution over row orderings, and they
happen to be near-extreme draws.

The per-fold column explains the 0.600 → 0.900 that looked most alarming: **fold 5 has eleven test
molecules, and reordering the training rows alone moves it by 0.5000.** The two smallest folds (10
and 11 molecules) carry the two largest spreads, and the largest fold (106) one of the smallest.
This is a small-fold problem before it is anything else.

**Hyperparameter selection is the amplifier.** `fit_sklearn` picks one of 12 configurations on
validation AUROC. On a `paper_lopo` validation fold of a few dozen molecules that statistic is
coarse and heavily tied, so a perturbation that barely moves any single model's validation score
can still change *which model is selected* — and the test score then moves by a whole
configuration's worth rather than by a tie. **The `repeat` arm selects exactly one configuration on
every fold; `permute` selects 1 to 5 and `reseed` 2 to 6.** This is the same shape of mechanism as
the 8-bit optimizer in [`reproducibility.md`](reproducibility.md): a tiny input difference crossing
a discrete boundary and being magnified by it.

**Threading is not involved.** The `serial` arm (`n_jobs=1`, which removes joblib's
thread-completion ordering entirely) was run on fold 0 with ten repeats and returned
**0.6828–0.6828, spread 0.0000 — identical to the `repeat` arm's 0.6828.** The mechanism the
project's earlier note blamed is real in a narrower setting (§5) but does not move these numbers at
all, so the full `serial` sweep across the remaining folds was not worth its runtime.

## 5. What this changes, and what it does not

**Unchanged.** Every committed number stands. The sweep's §2 arithmetic is right: the publication
arms carry the same 444 molecules with the same labels and folds, the correction genuinely does not
reach them, and their v1-to-v2 differences genuinely say nothing about the label policy. The
`scaffold` arm remains the corrected-data result.

**Corrected.** Those differences are not a nondeterminism measurement. They are a measurement of
*order sensitivity*, and three statements built on the other reading need restating:

1. **§5.4's scope.** The project's nondeterminism finding is about QLoRA training on the GPU, where
   it was real, diagnosed and fixed ([`reproducibility.md`](reproducibility.md)). It does **not**
   extend to the CPU baselines. Those are reproducible; they are merely unstable to inputs that
   carry no information.
2. **§5.11 and §5.22's bound on `paper_lopo`.** The claim "the arm cannot resolve 0.05 because its
   own re-run does not" is withdrawn as stated — the re-run was not a re-run. The *conclusion*
   survives on better evidence: the `reseed` arm shows this protocol cannot resolve differences of
   that size for a reason that is not machine noise at all, which is a stronger and more honest
   statement. Per-entrant standard deviations of 0.17–0.31 over ten folds already said so.
3. **§10's reason for not re-running §5.13 and §5.16.** "Byte-identical input" is false. The right
   reason is that their input is the *same experiment* in a different row order, so a re-run would
   measure order sensitivity in a coverage figure. That is still not a label-policy correction, so
   the decision not to re-run them stands — but it should be defended on that ground.

**The project's own earlier note was wrong in both directions.** The ~1e-3 figure from
`measure_rf_determinism.py` is real but describes something else: repeated `predict_proba` calls on
one *already fitted* forest, where `n_jobs=-1` moves the last bit and flips an exactly-tied pair.
That effect exists and is tiny. It was then stretched to explain 0.056, which it cannot, and the
`serial` arm shows threading is not what moves these numbers.

## 6. What to do about it

1. **Make the split files order-stable.** `export_splits.py` should sort by `(split_kind, seed,
   fold, smiles)` before writing. One line, and it removes this failure mode permanently — two
   regenerations of the same experiment would then produce the same file. **Not done here:** it
   would change `results/splits_tg2.csv` and `splits_tg2v2.csv`, and every committed result was
   scored on the files as they are. It belongs in the same decision as any other dataset
   regeneration.
2. **Report the `reseed` spread as the resolution floor of each protocol.** On `paper_lopo` it is
   **0.097 on the mean and up to 0.56 on a single fold**, which is the number a reader needs in
   order to know which of our differences mean anything. It is two orders of magnitude larger than
   the ~1e-3 bit-reproducibility tolerance the paper currently offers in its place.
3. **Do not quote `paper_lopo` means to three decimals**, and treat any difference on that arm
   below ~0.07 as unresolvable. The protocol does not support more.
4. `tests/test_split_file_equivalence.py` pins the distinction so it cannot be lost again, and
   fails if the splits are regenerated into agreement — in which case this document needs revisiting.
