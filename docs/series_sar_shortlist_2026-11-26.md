# Path C, first pass: what one measured series says, and the candidates it actually supports

Date: 2026-11-26. Status: **complete for this series.** CPU only, no screening, no docking, the
reserved Ki set untouched, nothing pushed.

**The short version.** The series can be read, and a model interpolates inside it well
(leave-one-compound-out Spearman +0.723, 89% of predictions within 1 log). But **the recombination space of
its already-measured parts is saturated at the top**: of the 34 untested combinations in which both
halves are separately measured, **none** is predicted to beat the 10 nM compound already in hand.
That is a claim about those 34 combinations, not about the chemotype (§4). The useful output is therefore not a list of proposed molecules — it is
the measured SAR, and the observation that **potency in this series does not have to be bought with
lipophilicity**, which is the axis that matters for a gut-restricted celiac drug.

Reproduce:

```bash
python scripts/build_series_shortlist.py
pytest tests/test_series_shortlist.py
```

---

## 1. Which series, and why only this one

The sulfonylpiperazine acrylamides are not one series. They split into two topologies that share a
chemotype and nothing else that matters:

| topology | arrangement | measured here | in the patent |
|---|---|---|---|
| **A** | acrylamide on a glycinamide: `C=CC(=O)NCC(=O)N–piperazine–SO₂–Ar` | **1** | **26 of 30** |
| **B** | acrylamide on an aniline: `C=CC(=O)N–Ar–SO₂–piperazine–R` | **57** | **0** |

This explains the Stage D4 failure rather than excusing it. A model trained on the *whole*
sulfonylpiperazine chemotype predicts the patent at Spearman **−0.108** — worse than the
whole-dataset model's +0.070, and both inside the random null. The patent is not a hard case within
a series we know; it is a topology we hold one measured example of.

**ZED1227 is a third chemotype again** — a peptidomimetic pyridinone with an ester Michael acceptor
(`CCC(CC)CNC(=O)CN1C=CC=C(C1=O)NC(=O)[C@H](CC/C=C/C(=O)OC)NC(=O)C2=CN=CN2C`). Nothing in this
document extends to it.

So the work is confined to topology B: **56 compounds, one assay family
(`fluor_transamidation`), 1.00–4.88 log₁₀ nM**, decomposing into **17 distinct scaffolds** and
**35 distinct R groups**.

---

## 2. What the computation is allowed to claim

Inside topology B, leave-one-compound-out gives **Spearman +0.723 (p = 3×10⁻¹⁰), RMSE 0.591 log,
89.3% of predictions within 1 log.** That is genuine interpolation among measured analogues, and it
is the one regime this project has evidence for.

It is **not** validated across publications, and cannot be: **55 of the 56 members come from a
single reference**. There is no second publication to hold out. Leave-one-compound-out inside one
paper is the most optimistic estimate available, and Stage D3 measured exactly how much that kind
of estimate flatters — AUROC 0.89 under scaffold splits against 0.62–0.71 under publication splits.
Every number in §4 should be read with that discount applied.

---

## 3. The measured SAR

### 3.1 The R group is the whole story

| R on the distal piperazine N | measured | best IC50 |
|---|---|---|
| adamantane-1-carbonyl | 3 | **10 nM** |
| octahydroisoquinoline-2-carbonyl | 1 | 20 nM |
| 3-methylpyridin-2-yl | 1 | 25 nM |
| decahydroquinoline-1-carbonyl | 1 | 26 nM |
| *tert*-butoxycarbonyl (Boc) | 14 | 26 nM |
| cyclopentanecarbonyl | 1 | 32 nM |
| 2-phenylcyclopropanecarbonyl | 1 | 34 nM |
| piperidine-1-carbonyl | 1 | 37 nM |
| 4,4-difluoropiperidine-1-carbonyl | 1 | 41 nM |

The trend is bulk, not greasiness: fused bicyclics and adamantane beat monocyclics, and the best is
the most rigid and most three-dimensional.

### 3.2 The ring is worth about 1.5×, and that is the useful part

With the same adamantoyl R group:

| ring | IC50 | cLogP | TPSA |
|---|---|---|---|
| benzene | **10 nM** | 2.86 | 86.8 |
| pyrimidine | 14 nM | **1.65** | **112.6** |
| pyridine | 15 nM | 2.26 | 99.7 |

**This is the finding worth carrying forward.** Swapping benzene for pyrimidine costs 1.4× in
potency and buys **1.2 log units of cLogP** and 26 Å² of polar surface. The Boc/pyrimidine
combination goes further: **26 nM at cLogP 0.84 and TPSA 122**.

### 3.3 Potency here is not bought with lipophilicity

I expected the opposite and checked, because if potency in this series required lipophilicity then
optimising it would work directly against gut restriction. It does not:

| property | Spearman vs log IC50 | p | 95% CI (10,000 bootstrap resamples) |
|---|---|---|---|
| cLogP | +0.174 | 0.20 | **[−0.075, +0.391]** |
| molecular weight | −0.093 | 0.49 | [−0.348, +0.164] |
| TPSA | +0.083 | 0.54 | [−0.202, +0.372] |

None is significant. The ten most potent average cLogP **2.16**; the ten weakest average **2.52**.

**Corrected 2026-11-26 (same day).** This section first concluded that "potency in topology B is
shape-specific rather than lipophilicity-driven." **A non-significant correlation does not
establish independence, and the confidence intervals above — added in the correction — show why.**
At n = 56 the cLogP interval runs to **+0.391**, so a *moderate* positive relationship is well
inside the data; only a *strong* one is excluded, and even the upper bound would account for at most
~13% of the rank variance. The point estimate's sign is at least the favourable direction (positive
ρ against log IC50 means higher cLogP goes with weaker potency), and all 56 members come from one
laboratory.

**What survives is better than the correlation anyway, because it is a direct observation rather
than an inference:** with the same adamantoyl R group the pyrimidine ring gives **14 nM at cLogP
1.65** against benzene's 10 nM at 2.86, and the Boc/pyrimidine reaches 26 nM at **cLogP 0.84**.
Potent compounds in this series demonstrably exist at low cLogP. That is the favourable case for a
gut-restricted drug, it is what §3.2 and §5 actually rest on, and it holds whatever the correlation
turns out to be.

---

## 4. The proposals, and why they are not the deliverable

34 untested (scaffold, R) combinations exist in which **both halves are separately measured** in
this series. The model's ten best are in `results/series_shortlist.csv`; the top is a
pyridine/octahydroisoquinoline pair at a predicted 22.8 nM.

**None of the 34 is predicted to beat the 10 nM already measured.** That is not a disappointing
result to be worked around; it is the series telling us that **the recombination space of
already-measured parts** is saturated at the top. *(Scope corrected 2026-11-26: this document and
its summary first said "the series is saturated", which is broader than the evidence. The claim
covers exactly these 34 combinations — those whose scaffold and R group are each separately
measured in topology B — and says nothing about new scaffolds, new R groups, modifications to the
warhead, linker or piperazine, topology A, or ZED1227's chemotype. It is also a model statement,
from a model validated only by leave-one-compound-out within one publication.)* The best R
group has already been measured on all three productive rings, and every remaining gap pairs a
weaker R with a ring change worth about 1.5×. Enumerating more of them would be activity, not
discovery.

Two construction bugs were caught here before anything was proposed, both by the same round-trip
check — rebuild every measured member from its own parts, and refuse to propose if any fails:

1. **A SMILES template got the substitution pattern wrong.** Dropping `c1ccccc1` into
   `C=CC(=O)N{ar}S(=O)(=O)…` attaches *ortho*, not *para*. It rebuilt **0 of 57** members. An
   ortho isomer has the same formula and the same mass as the para compound, so no formula or mass
   check anywhere in this project would have caught it.
2. **The first position was defined as the six bare ring atoms**, which silently dropped ring
   substituents: plain benzene, 2-fluorobenzene and 3-chlorobenzene all became `c1ccccc1`. That
   collapsed 17 real scaffolds to 3 and made Boc appear to have 14 measurements spanning 2.4 log
   at a single position — which is not a structure-activity relationship but three different rings
   filed under one name.

After both fixes, **56 of 56 members rebuild exactly**. `tests/test_series_shortlist.py` pins the
round-trip, the para geometry and the scaffold definition.

---

## 5. The candidates

These are **measured compounds**. Nothing in this table is a prediction.
(`results/series_candidates.csv`, 25 rows; the top 6 shown.)

| IC50 | cLogP | MW | TPSA | rot. bonds | R group | note |
|---|---|---|---|---|---|---|
| **10 nM** | 2.86 | 458 | 87 | 5 | adamantane-1-carbonyl | most potent measured |
| **14 nM** | **1.65** | 460 | **113** | 5 | adamantane-1-carbonyl | pyrimidine ring; the best potency/polarity trade |
| 15 nM | 2.26 | 459 | 100 | 5 | adamantane-1-carbonyl | pyridine ring |
| 20 nM | 2.75 | 461 | 90 | 4 | octahydroisoquinoline-2-carbonyl | |
| 25 nM | 2.03 | 387 | 83 | 5 | 3-methylpyridin-2-yl | lowest MW in the top tier |
| **26 nM** | **0.84** | 398 | **122** | 4 | Boc, pyrimidine ring | most polar compound still under 30 nM |

All sit in a reasonable physicochemical window: MW 390–460, cLogP 0.8–2.9, TPSA 83–122, ≤5
rotatable bonds, 1 hydrogen-bond donor.

**My reading, for a chemist to accept or reject.** The compound worth carrying forward is not
necessarily the most potent one. For a gut-restricted agent the **pyrimidine/adamantoyl compound at
14 nM and cLogP 1.65** is the better starting point than the benzene analogue at 10 nM, and the
**Boc/pyrimidine at 26 nM and cLogP 0.84** is the better starting point still if exposure turns out
to dominate. That ordering is a judgement about the therapeutic objective, not a model output, and
it is stated so it can be argued with.

---

## 6. Limits, stated plainly

1. **One publication.** 55 of 56 members come from one reference, so the +0.723 interpolation
   figure has no across-publication check and should be discounted.
2. **One assay.** Everything here is `fluor_transamidation`. The patent's compounds are
   biotin-cadaverine and are not comparable; nothing in §5 is ranked against them.
3. ~~**No selectivity data for these compounds.** Stage D3 found only 74 assay-matched TG2/FXIII-A
   pairs in the whole project and no publication-held-out selectivity estimate at all. None of the
   six candidates has a measured selectivity ratio here.~~
   **Withdrawn 2026-11-26 — see the correction block at the end of this document. All six have a
   measured, assay-matched FXIII-A and TGM1 ratio; five have TGM3.** The part that stands is the
   second sentence: there is still no publication-held-out *predictive* selectivity estimate.
4. **No exposure data, which is the axis that decides the therapy.** `docs/adme_analysis.md` rests
   on 37 molecules across 9 papers. §3.3 and §5 use cLogP and TPSA as *proxies* for gut
   restriction; they are computed properties, not measurements, and they are not a substitute for
   a permeability or portal-vein experiment.
5. **This says nothing about topology A or about ZED1227's chemotype.** §1 is the evidence for
   that, and it is the reason the patent compounds are not in this table.

---

## 7. What I would do next

Not more enumeration in this series — §4 is the argument against it. The two useful moves, both
small:

- **Test the polarity trade directly.** The measured data already contains the pyrimidine and Boc
  analogues; what it lacks is any measurement of whether they are actually gut-restricted. That is
  one permeability assay on three compounds already in hand, not a modelling task.
- **Get selectivity on the six.** FXIII-A is the off-target that matters, and we have none of these
  compounds paired against it. Six measurements would turn the shortlist from a potency list into a
  candidate list.

Both are experiments, which is the honest shape of path C: the computation has told us what it can
(the series is readable, its measured-part recombinations are saturated at the top, and its
potency is not *strongly* lipophilicity-driven — with potent compounds demonstrably available at
low cLogP), and the next information has to come from a bench.

---

## Correction, 2026-11-26 (same day)

Two claims in this document are withdrawn. Both were found while finalising the shortlist in
[`candidate_shortlist_2026-11-26.md`](candidate_shortlist_2026-11-26.md), which supersedes §5 and
§6.3 here.

**1. §6.3's "no selectivity data for these compounds" is false.** All six candidates have measured
IC50 values against **FXIII-A and TGM1**, five against **TGM3**, one against **TGM6** and one
against **mouse TG2** — every one in the same assay technology (`fluor_transamidation`), from the
same publication, on the same readout as the TG2 value. **Two** also have a **cell-based** TG2 IC50
— compounds at 10 nM (770 nM in HEK cells, a 77× drop-off) and 25 nM (990 nM, 40×). *(This sentence
first read "three": the third cell-based value belongs to the decahydroquinoline/benzene compound
that item 2 below shows was wrongly substituted for the Boc/pyrimidine.)*

The cause was that `scripts/build_series_shortlist.py` reads `tg2_master_labels.csv`, the
**TG2-only** label table, while the master *measurement* table holds eleven targets. The data was
there and had not been queried — the same mechanical mistake that produced the withdrawn claim in
[`adme_analysis.md`](adme_analysis.md) §0.

The measured FXIII-A folds are **18× (10 nM), 179× (14 nM), 147× (15 nM), 14× (20 nM), 14× (25 nM)
and 127× (26 nM Boc/pyrimidine)**. §5's recommendation — prefer the 14 nM pyrimidine over the 10 nM
benzene compound — **survives, and for a better reason than the one given**: it was argued on
polarity alone, and the pyrimidine turns out to be an order of magnitude more FXIII-A-selective as
well. §7's second suggested next step, "get selectivity on the six", is therefore **already
answered from existing data** and does not need an experiment.

**2. §5's table is not "the top 6" of `results/series_candidates.csv`.** **Two** compounds measure
26 nM — a decahydroquinoline-1-carbonyl on a benzene ring (cLogP 2.89) and the Boc on a pyrimidine
(cLogP 0.84). The table lists the second, correctly, but `nsmallest(6)` on that file returns the
first. The shortlist is now selected by structure in `scripts/finalise_candidates.py`, and
`tests/test_candidate_dossier.py::test_the_boc_pyrimidine_is_in_the_shortlist_and_the_tie_cannot_drop_it`
pins it so the tie cannot silently substitute one for the other again.

Everything else in this document stands: the topology split, the leave-one-compound-out figures,
and the measured SAR. The two claims whose **wording** is narrowed above, without any number
changing, are the lipophilicity conclusion (§3.3) and the saturation conclusion (§4): a
non-significant correlation is not independence, and what is saturated is the recombination space of
measured parts rather than the series.
