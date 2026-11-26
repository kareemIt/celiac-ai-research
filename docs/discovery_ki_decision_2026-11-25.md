# The Ki decision: a training endpoint or an evaluation endpoint, and why it cannot be both

Date: 2026-11-25. Status: **a decision request, presented before any reserved Ki data was
consumed.** Nothing in this document trains on Ki. The reserved prospective set is untouched, and
`scripts/audit_ki_protocol.py` — which produced every number here — fits no model.

This is Stage D3 workstream D, separated from the Stage D3 report as asked, because the decision it
asks for is yours and spending the reserved set is irreversible.

Reproduce:

```bash
python scripts/build_discovery_master.py
python scripts/audit_ki_protocol.py --freeze
```

---

## 1. The shape of the problem

The reserved prospective set is the only data in this project that has never informed a model, a
threshold or a selection decision. For IC50, reserving it costs almost nothing. For Ki it costs the
endpoint:

| endpoint | structures with a label | reserved | available to train on |
|---|---|---|---|
| IC50 | 722 | 18 | 704 |
| Ki | 233 | **188** | **45** |

The discovery pull's contribution *is* the Ki data. ChEMBL held 171 molecules with a Ki that the
project's IC50-only loader never admitted, and BindingDB added more. So "reserve the Ki set" and
"train on Ki" are not two options with a trade-off between them; they are mutually exclusive, and
the choice has to be made in writing before either is acted on.

---

## 2. Audit: does any reserved structure share a constitution with a training molecule?

This was checked within Ki and, as asked, **across endpoints** — because within-endpoint grouping
does not protect the reserved set. A compound reserved as a Ki measurement can reappear as a Kinact
or rate-ratio record of the same constitution, and a model trained on those endpoints would then
have seen it.

The 188 reserved structures span **178 constitutions** (a few are stereoisomer pairs of one
compound), and the constitution is the unit that matters, because it is the unit the folds group on.

| check | result |
|---|---|
| reserved Ki constitutions sharing a constitution with any IC50 structure | **0** |
| reserved Ki constitutions sharing with an IC50 structure eligible for training | **0** |
| reserved Ki constitutions also measured under **another** endpoint | **142 of 178** |

The breakdown of that 142, by the endpoint that would leak them. The rows overlap — one
constitution usually carries both a Kinact and a rate ratio — so they do not sum to 142:

| endpoint | reserved Ki constitutions it also contains |
|---|---|
| Ratio | 124 |
| Kinact | 121 |
| K_unspecified | 17 |
| Inhibition | 6 |
| Activity | 2 |

**Two conclusions, and they point in opposite directions.**

1. **An IC50 model is safe.** Not one reserved Ki constitution appears among the IC50 structures, so
   every IC50 experiment in Stage D3 leaves the reserved Ki set clean. This is not luck: the Ki data
   comes from the covalent-kinetics literature, which reports Ki and kinact for compounds the
   IC50 literature does not cover.
2. **A covalent-kinetics model is not safe.** 142 of the 178 reserved constitutions carry a Kinact
   or a rate ratio. Training on those endpoints without excluding those constitutions would
   contaminate the reserved Ki set, and the contamination would be invisible to any within-endpoint
   leakage check. `protocols.reserve` enforces the cross-endpoint exclusion, the audit script runs
   it, and `tests/test_discovery_d3.py::test_reserve_is_cross_endpoint` pins it.

   **And the exclusion is expensive.** Applied to the kinetic rows, it drops **576 of 938 rows,
   leaving 145 constitutions of 285** — enforcing it costs a future covalent-kinetics model close
   to half its data. That is the real price of keeping the Ki set reserved, and it should be part of
   the decision rather than discovered later. It is still the right trade: a contaminated
   prospective set is worth nothing, whereas 145 constitutions is a dataset.

---

## 3. Does the remaining Ki data support a meaningful training experiment?

**Not as a classification experiment at the 1 µM cut.** And the reason is not the reserved set — it
is the label.

| quantity | value |
|---|---|
| non-reserved Ki structures | 45 |
| of those, potent at the 1 µM cut | **8** |
| whole Ki set, potent at the 1 µM cut | **11 of 233** |

What each protocol can actually do with the trainable pool, against what it could do with the whole
set (`results/discovery_d3_ki_audit.csv`):

| protocol | scope | structures | folds | folds with **both classes** | smallest fold |
|---|---|---|---|---|---|
| publication-held-out | trainable pool | 37 | 6 | **1** | 1 |
| publication-held-out | whole Ki set | 217 | 12 | 5 | 5 |
| scaffold-held-out | trainable pool | 45 | 5 | 2 | 4 |
| scaffold-held-out | whole Ki set | 233 | 5 | 4 | 46 |
| temporal | trainable pool | 1 | 1 | **0** | 1 |
| temporal | whole Ki set | 17 | 2 | 1 | 1 |

Read carefully, that table says something more specific than "not enough data".

- **Under publication-held-out — the protocol this project established as the honest one — the
  trainable pool yields one usable fold.** One fold cannot produce a clustered interval; the
  interval collapses onto the point estimate and then "excludes zero" for any non-zero result
  whatever. So there is no publication-held-out Ki experiment to be had from the 45.
- **Scaffold-held-out would technically run** on the pool, with two folds carrying both classes. It
  should still not be trusted, for a reason Stage D3 measured rather than assumed: on IC50 the
  scaffold protocol reported AUROC 0.89 where publication-held-out reported 0.62–0.71, and P@10 of
  1.00 where publication-held-out gave 0.66. A scaffold-split Ki number would be that same
  flattery applied to eight positives.
- **Unreserving everything does not fix the label.** The whole Ki set is **11 potent of 233**, a
  4.7% positive rate. Ki values in this literature sit overwhelmingly above 1 µM, so the cut that
  splits IC50 roughly in half does not partition Ki at all — it isolates eleven outliers.

So the binding constraint is **the endpoint's threshold, not the reservation**. Spending the
reserved data to obtain a 233-structure set with eleven positives would buy an experiment that
still could not be evaluated honestly.

---

## 4. What I recommend, and the three options

**Recommendation: keep the reserved set reserved, and do not treat Ki as a classification endpoint
at the 1 µM cut at all.** The reserved set's value is that it is unspent; spending it to obtain a
dataset with eleven positives trades the project's only clean prospective test for an experiment
that cannot produce a publication-held-out interval.

The options, with what each costs:

| option | what it buys | what it costs |
|---|---|---|
| **A. Ki stays an evaluation endpoint** (recommended) | the reserved 188 remain the one untouched prospective test in the project | no Ki model, now or later, until new Ki data arrives |
| **B. Ki becomes a training endpoint** | a 233-structure dataset with 11 potent structures at 1 µM | the reserved set is gone permanently, and the dataset still cannot be evaluated per-publication |
| **C. Ki becomes a *regression* endpoint on a frozen protocol** | 233 structures spanning a real range of pKi, evaluated by ranking rather than by a degenerate class cut | the reserved set is spent, but on a task the data can actually support |

Option C is the only way the reserved data buys something. If you want a Ki model, C is the form it
should take — regression and ranking, not classification at 1 µM — and §5 is the protocol for it,
written and frozen but **not executed**.

---

## 5. The frozen protocol, written before use and not consumed

`scripts/audit_ki_protocol.py --freeze` writes `results/discovery_d3_ki_protocol.csv`: a
publication-grouped, constitution-held fold assignment over all 233 Ki structures, with the
assertion that no constitution crosses a fold boundary. It is frozen on 2026-11-25 and **no model in
Stage D3 reads it.**

Its terms, fixed now so they cannot be reshuffled later until a number looks better:

1. **The task is regression on log₁₀(Ki in nM)**, scored by publication-held-out Spearman with a
   publication-clustered interval, not classification at 1 µM.
2. **Folds are publications**, assigned by constitution, and the assignment in that file is the one
   that will be used. Re-running the script must reproduce it; a change to the fold assignment is a
   change to the experiment and needs its own note.
3. **Cross-endpoint exclusion is mandatory.** Any model that touches Kinact, Ratio or
   K_unspecified must pass the reserved constitutions through `protocols.reserve` first, or 149 of
   the 188 reserved structures are contaminated.
4. **The result is not prospective.** Whatever this protocol produces, it is a retrospective
   held-out evaluation on data that existed before the protocol was written. Calling it prospective
   would be false: the only prospective claim this project can make rests on data no model has
   seen, and executing this protocol is what ends that.

---

## 6. What I am asking for

One decision: **A, B or C.** Nothing proceeds on Ki until you choose. Until then the reserved set
stays excluded from every training fold, which is how Stage D3 was run and reported.
