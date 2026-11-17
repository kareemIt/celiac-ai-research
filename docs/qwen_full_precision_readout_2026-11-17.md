# Full-precision Qwen readout audit — 2026-11-17

**No GPU was used, no model was loaded, no model was retrained, and no prediction file was
modified.** Everything comes from `results/jev_qlora_preds_tg2v2.csv`,
`results/jev_qlora_epochs_tg2v2.csv`, `results/jev_qlora_tg2_tg2v2.csv`,
`results/sota_preds_tg2v2.csv` and the adapter metadata in `checkpoints/jev_qlora_tg2v2/`, via
`scripts/audit_readout_precision.py` (outputs: `results/readout_precision_*.csv`, four new files,
nothing overwritten). Tests: `tests/test_readout_precision.py`.

## Verdict first

**The re-score is blocked, and it is also unnecessary.**

Blocked: `scripts/run_jev_qlora.py` saves exactly one adapter per seed, and it saves the epoch with
the best **valid Brier**. The rule in force is **valid_auroc**. The two rules choose the same epoch on
6 of 10 seeds and disagree on seeds 1, 3, 4 and 6, whose required adapters were never written. Those
four cannot be recovered without retraining. Re-scoring the other six would compare a 6-seed
full-precision arm against a 10-seed quantised one — the lower-precision substitution the brief
rules out — so I stopped.

Unnecessary: a finer readout can only reorder molecules that currently **tie**; it cannot move a
pair the model already ranks. So the AUROC under the most favourable conceivable tie resolution is a
hard upper bound on what any re-score could deliver, and it is computable from the committed
predictions. **That bound is +0.006 AUROC** — an order of magnitude inside the project's documented
~0.06 hyperparameter-selection noise floor, and it changes no model ordering. **The bf16 quantisation
did not materially affect the model comparison.**

## 1 Where the precision is lost

Traced through the code, stage by stage (`src/models/qwen.py`, `scripts/run_jev_qlora.py`,
`src/models/jev_readout.py`):

| stage | dtype | lossy? |
|---|---|---|
| base weights | NF4 4-bit, double-quantised (`BNB_CONFIG`) | yes, by design — this is QLoRA |
| forward compute | `bnb_4bit_compute_dtype=torch.bfloat16`, model `dtype=torch.bfloat16` | **yes — this is where it happens** |
| adapter checkpoint | `adapter_model.safetensors`, LoRA A/B only, r=16 α=32 | stored as trained |
| logit extraction | `model(...).logits[0, -1, digit_ids].float()` | the `.float()` cast is **after** the loss |
| log-odds arithmetic | float32 subtraction, two option orders averaged, `/2` | not lossy |
| Python handoff | `.item()` → Python float → `np.array` | float64, not lossy |
| CSV write | `to_csv` with no `float_format` → full `repr` | **not lossy** |
| CSV read | `read_csv` → float64 | **not lossy** |

**The storage layer is innocent.** The precision is gone before anything is written: the logits
themselves are bf16 values, and `.float()` widens a number that has already been rounded.

### Confirmed empirically, not just read off the code

`readout_precision_grid.csv`. For each stored score, the smallest *k* making it an exact multiple of
2⁻ᵏ ("dyadic exponent"), computed on each model's own stored column — the Qwen arms store unsquashed
log-odds, and a sigmoid followed by a logit does not return the original bits, so the structure has
to be read where it lives.

| model | values on a coarse grid (k ≤ 12) | finest spacing used | distinct scores (of 64) |
|---|---|---|---|
| qwen_qlora | **100%** | **0.03125 = 2⁻⁵** | 41.8 |
| qwen_frozen_rule | **100%** | **0.03125 = 2⁻⁵** | 40.6 |
| rf | 0.6% | — (0.4 of 64 values dyadic at all) | 45.2 |
| xgb | 0% | 2⁻³³ ≈ 1.2e−10 | 45.3 |

**Every single stored Qwen log-odds is an exact multiple of 1/32.** That is precisely the bf16
signature: an 8-bit mantissa gives representable spacing 2³/2⁸ = 2⁻⁵ for logits of magnitude 8–16,
which is the range these are in. XGBoost's scores are dyadic too — they are float32 — but on a grid
2⁻³³ fine, which is not a readout limit. Coarseness, not dyadicity, is the property that
distinguishes them, and only Qwen has it.

## 2 Could the originals be recovered without re-running inference?

**No, and the question has a second, stronger answer.**

The stored values are the exact float64 image of a bf16-precision computation. Widening them to
float32 or float64 recovers nothing, because nothing finer was ever computed — the 1/32 grid above is
the model's output resolution, not a serialisation artefact.

But also: **an fp32 re-score would not be a recovery.** It would be a different forward pass. Running
the same adapter with `bnb_4bit_compute_dtype=torch.float32` computes different numbers, not a finer
view of the same numbers, and it would still be running over 4-bit NF4 base weights — the dominant
quantisation in the whole stack, and the one QLoRA exists to accept. The output would be a new
measurement that happens to be smoother, not the old measurement at higher fidelity. Any comparison
of it against the committed predictions would be confounded with that change, and the brief forbids
changing model weights or inference configuration.

## 3 The blocker, exactly

`readout_precision_blocker.csv`. All ten adapters are present (1.7 GB, base `Qwen/Qwen3.5-9B`,
r=16 α=32), and a GPU is available, so neither is the problem. The problem is epoch provenance:

| seed | adapter present | saved epoch (valid_brier) | required epoch (valid_auroc) | re-scorable |
|---|---|---|---|---|
| 0 | yes | 2 | 2 | **yes** |
| 1 | yes | 1 | 3 | no |
| 2 | yes | 2 | 2 | **yes** |
| 3 | yes | 3 | 2 | no |
| 4 | yes | 2 | 3 | no |
| 5 | yes | 2 | 2 | **yes** |
| 6 | yes | 1 | 3 | no |
| 7 | yes | 2 | 2 | **yes** |
| 8 | yes | 2 | 2 | **yes** |
| 9 | yes | 3 | 3 | **yes** |

`run_jev_qlora.py` lines 207–214 restore the best-valid-Brier parameters and *then* call
`save_pretrained`, and no per-epoch adapters were kept. So 6 of 10. The brief requires the
valid_auroc epoch for each seed, forbids changing epoch selection, and forbids retraining; those
three together make the remaining four unobtainable. Proceeding on six would have broken the paired
seed-level design the brief also requires.

## 4 What a re-score could have changed, bounded

Since the re-score is blocked, the bound replaces it. `readout_precision_bounds.csv`.

### The ambiguity is exactly the unresolved tied pairs

Only a tie that **spans the class boundary** costs anything — AUROC never compares two actives. The
width of the AUROC interval equals the share of (active, inactive) pairs left tied, which is an
identity, pinned in the tests:

| model | mixed-class tie blocks per seed | molecules in them | unresolved pairs (of ~1,000) | AUROC ambiguity |
|---|---|---|---|---|
| qwen_qlora | 3.9 | 11.4 | 7.6 | 0.0086 |
| qwen_frozen_rule | 4.0 | 12.4 | 9.5 | 0.0099 |
| rf | 0.9 | 2.1 | 1.2 | 0.0014 |
| xgb | 0.7 | 1.6 | 0.9 | 0.0010 |

Note what is *not* the story: Qwen does not tie more often overall (13.6 tie blocks against the
baselines' 18), and it does not have fewer distinct scores. Its ties simply straddle the class
boundary, because a 1/32 grid collides molecules the baselines separate.

### The comparison under the most favourable tie resolution

`reported` is the committed tie-averaged number. `qwen_best` resolves every Qwen tie in Qwen's
favour. `extreme` additionally resolves every baseline tie against it — not a possible outcome of
any re-score, just the bound. All three paired per seed on identical folds, bootstrap over the 10
seeds.

| arm | baseline | scenario | ΔAUROC | 95% CI | Qwen better on |
|---|---|---|---|---|---|
| frozen_rule | rf | reported | +0.003 | [−0.026, +0.033] | 5/10 |
| frozen_rule | rf | qwen_best | +0.008 | [−0.021, +0.037] | 5/10 |
| frozen_rule | rf | **extreme** | **+0.009** | [−0.021, +0.041] | 5/10 |
| frozen_rule | xgb | reported | −0.025 | [−0.048, −0.001] | 2/10 |
| frozen_rule | xgb | qwen_best | −0.020 | [−0.040, +0.002] | 2/10 |
| frozen_rule | xgb | **extreme** | **−0.019** | [−0.040, +0.003] | 2/10 |

Qwen's own AUROC moves 0.8573 → 0.8622 at best, from a 0.8523 floor.

**Nothing qualitative changes.** XGBoost stays ahead, the random forest stays level, and the
per-seed win counts are identical in every scenario. The largest movement available anywhere is
0.006 AUROC against a ~0.06 noise floor.

**One honest exception, stated plainly.** The xgb interval's *exclusion of zero* is fragile to tie
resolution: it excludes zero as reported and includes it under both optimistic scenarios. So the
statement "XGBoost is ahead by a margin whose interval excludes zero" depends on how ties are
counted, while the statement "XGBoost is ahead by about 0.02, inside the noise floor" does not. The
second is the one `qwen_performance_gap_2026-11-17.md` relies on, and it survives; the first should
be read as the weaker claim it is.

## 5 Statistical limitations

- All intervals are percentile bootstraps over **10 seeds**. The effect under discussion (0.006) is
  a tenth of the documented ~0.06 hyperparameter-selection noise floor, and per-seed AUROC SDs are
  0.074–0.103. Nothing in this document is resolvable against seed variance, and no claim here needs
  to be.
- Molecules are never treated as independent: every comparison is paired per seed on byte-identical
  folds, and a molecule appearing in ten folds is ten paired observations of one molecule, not ten
  molecules.
- `qwen_best` and `extreme` are **bounds, not estimates**. They are used only to rule the re-score
  *out*, which is the direction a bound is valid in. A real full-precision re-score would land
  somewhere inside, in an unknown direction, since breaking a tie correctly and breaking it wrongly
  are equally available to it.
- Nothing was tuned on test results: the epoch rule was frozen beforehand
  (`src/evaluation/epoch_rule.py`, with its disclosure that the test ranking was already known), and
  no threshold, prompt or hyperparameter was touched.
- The dyadic-grid statistic needs two numerical guards to be meaningful — above 2⁵² every float is
  an integer, and the scaling must be exactly invertible. Both are in the code and both are tested;
  without them the function reports a grid for any value at all, which it briefly did.

## 6 Conclusion

**The quantisation issue did not materially affect the model comparison.** It is real — Qwen's
readout resolution is 1/32 in log-odds where the baselines' is effectively continuous — and it is
worth fixing in any future run, but its total possible effect on the headline comparison is 0.006
AUROC with no change in ordering or per-seed win counts.

Recommendation 1 of `qwen_performance_gap_2026-11-17.md` §7 — "re-score the existing adapters at
full precision" — is therefore **withdrawn on two independent grounds**: the required
epoch-selected adapters do not exist for 4 of 10 seeds, and the result it would produce is bounded
below the measurement floor. No GPU time should be spent on it.

What should change is the *recording*, for free, at whatever point a Qwen run next happens:

1. Save a per-epoch adapter, not just the selection-rule winner. Today a change of selection rule
   silently makes 40% of the run unauditable, which is the actual defect this audit uncovered and
   is worth more than the precision question.
2. Store the raw option logits, not just the averaged log-odds, and store them at full width. This
   costs bytes and retires the tie band permanently.
3. Record the inference dtypes alongside the predictions, so a future audit does not have to
   reconstruct them from the source.

The exact configuration those predictions were produced under, for the record: Qwen3.5-9B, NF4
4-bit double-quantised base, bf16 compute and model dtype, LoRA r=16 α=32 dropout 0.05 on 12 target
modules, PagedAdamW8bit at lr 1e-4 with accumulation 8, 3 epochs, option-order-averaged digit-logit
readout after the `Best answer: [` prefill, scores stored as float64 log-odds.
