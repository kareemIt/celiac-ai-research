# Our own label-policy defect, and the fix

Found by reproducing someone else's work. Phase 2's label comparison
(`docs/wichka_phase2_2026-11-11.md`) set our TG2 policy against Wichka & Lai's and the comparison
came out two-sided: ours is better on the 52 molecules they admitted without an IC50, and **worse on
9 molecules of our own making**. This is the fix for the part that was indefensible.

## The defect

`src/data/tg2.py::regression` selected IC50 rows with `Acqual == "="` and discarded everything else.
Their PubChem export has **724 IC50 rows: 383 qualified `=`, 94 qualified `>`, and 234 that carry a
value and no qualifier at all.** We were throwing the 234 away.

That was not a conservative choice. It had a contradiction inside it:

- **137 molecules have no `=`-qualified IC50 at all**, so their only potency measurement was
  discarded.
- **8 of them were then labelled *inactive*** by `classification()`, on the strength of a `>` bound
  in the very same record whose exact value had just been thrown away — values as low as 0.032 µM
  against a 1 µM active cut.

So for 8 molecules we assigned the opposite label to the evidence we held. Reading a blank qualifier
as "as reported" is also the right reading of this export on its own terms: the source paper selected
83 of its 216 actives on exactly those blank-qualifier values.

**ChEMBL is unaffected and was not touched.** Its 192 blank-relation rows carry no value at all, so
they are correctly excluded under either policy. Fixing both loaders would have been a change with
no evidence behind it.

## What the fix changes

`regression`, `classification` and `combined` take `blank_qualifier`, defaulting to the corrected
`"exact"`; `"drop"` reproduces the old behaviour.

| | old (`"drop"`) | corrected (`"exact"`) |
|---|---|---|
| classification molecules | 631 | **720** |
| active / inactive | 302 / 329 | 372 / 348 |
| regression molecules | 557 | 663 |

Per molecule: **89 added, 8 labels flipped 0 → 1, none removed, 623 unchanged.** The flips are
exactly the contradictory cases above, and all eight move in the same direction — from wrongly
inactive to active.

## What the fix deliberately does not change

**Every committed result in `results/` was computed on the 631-molecule set**, and
`results/splits_tg2.csv` holds those 631 folds. Two scripts are therefore pinned to
`blank_qualifier="drop"` with the reason in a comment, rather than inheriting the new default:

- `scripts/export_splits.py` — following the corrected default would silently regenerate a
  720-molecule split file, leaving every committed comparison scored on molecules the new splits no
  longer contain.
- `scripts/check_pretrained_independence.py` — its output selects the 299 molecules the Phase 4
  sandbox actually scored.

A test asserts the divergence stays visible: that the committed splits match `"drop"`, that
`"exact"` gives 720 with 89 added and 8 flipped, and that the old set is a strict subset of the new.
If anyone regenerates the splits under the corrected policy, that test fails rather than the
inconsistency going unnoticed.

**Adopting the corrected dataset is a separate, expensive act**: a new split file plus a full re-run
of the ten-model TG2 sweep, including the GPU entrants. Nothing in this change starts it.

## What we are not fixing, and why

Three of the nine disagreements with their labels come from a different problem: **taking a median
across measurements that span orders of magnitude.** One molecule in the export carries 0.015, 5.0,
65.0 and `>100` µM; its median is an artefact of pooling what are almost certainly different assays.
**15 molecules have usable IC50 values spanning ≥ 1.5 log, the widest 4.25 log.**

Choosing among heterogeneous assays needs the primary literature, not a heuristic, so the median
rule stands. `tg2.replicate_spread()` now reports the spread and measurement count per molecule so
the affected molecules are countable rather than invisible, and `results/label_policy_fix.csv`
carries them. Audit: `scripts/audit_label_policy_fix.py`.
