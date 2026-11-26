# Laboratory validation plan for the six-compound shortlist

Date: 2026-11-26. Status: **a plan, not a commitment.** No compound ordered, no laboratory
contacted, no assay commissioned, nothing pushed. Nothing in this document has been run.

References: [`candidate_shortlist_2026-11-26.md`](candidate_shortlist_2026-11-26.md) (what the six
compounds are and what is already measured), [`adme_analysis.md`](adme_analysis.md) (the exposure
axis and the assay conditions ZED1227 was measured under),
[`experimental_plan.md`](experimental_plan.md) (the earlier preregistered study — **a different
study**, see §1).

---

## 1. This is not the preregistered 16-compound experiment

The two must not be merged, and the difference is not cosmetic.

| | **the 16-compound study** ([`experimental_plan.md`](experimental_plan.md)) | **this plan** |
|---|---|---|
| dated | 2026-10-29 | 2026-11-26 |
| what is on trial | **the model.** Does predicted TG2/FXIII-A selectivity rank-order measured selectivity? | **the compounds.** Do six published potencies replicate, and is any of them orally gut-restricted? |
| compounds | 16, **untested**, selected to span the predicted range | 6, **already measured**, selected by reading SAR |
| selection rule | 4 bins across the predicted range, 4 per bin, diversity-capped | named structures, §2 of the shortlist document |
| predictions committed in advance | **yes** — the whole point | **no predictions are made**; there is nothing to preregister in that sense |
| success criterion | Spearman ρ ≥ 0.5 between predicted and measured selectivity | per-tier replication and property thresholds, §3 |
| status | preregistered, **never run**, criteria frozen and unchanged | proposed here |

**Neither supersedes the other.** The 16-compound design remains frozen exactly as written: its
criteria were fixed before any compound was chosen so they could not be fitted to a result, and
nothing in this document touches them. If both ever run, they answer different questions and must
be reported separately. **A measurement from this plan can never be used to score the 16-compound
study's predictions**, and no compound here is eligible for that study anyway — its rule 2 requires
compounds *not previously measured*, and all six of these are.

**One thing this plan borrows and one it discards.** It borrows the instruction that cost
[`screening_prep.md`](screening_prep.md) 103 measurements: **report k_inact/K_I with its units.** It
discards the spanning-design logic, because nothing here is being predicted — there is no model
output to span.

---

## 2. What is already measured, and therefore what each tier is actually doing

This is the part that changed on 2026-11-26. All six compounds already carry an assay-matched
FXIII-A, TGM1 and TGM3 panel from the primary publication
([shortlist §1](candidate_shortlist_2026-11-26.md)), so **tiers 1 and 2 below are replications of
specific published numbers, not discovery**. That makes them far more informative per dollar: a
replication has a predicted answer and can fail.

| tier | measurement | status of the question |
|---|---|---|
| 1 | human TG2 IC50 | **replication.** 10/14/15/20/25/26 nM, one experiment each, 2012 |
| 2 | FXIII-A, TGM1, TGM3 IC50 | **replication.** 18× / 179× / 147× / 14× / 14× / 127× over FXIII-A |
| 3 | aqueous solubility, pH 1.2 / 6.5 / 7.4 | **new. Zero solubility measurements exist on any molecule in this project** |
| 4 | bidirectional Caco-2 | **new.** No permeability measurement exists for any of the six |
| 5 | SGF / SIF / pH 7.4 stability | **new** |
| 6 | cytotoxicity, GSH reactivity | **new** |

---

## 3. The staged panel

Seven test articles throughout: compounds 1–6 plus **ZED1227 as the reference compound on every
plate it can be run on**. Including it is feasible and is the single most valuable design choice
here, because [`adme_analysis.md`](adme_analysis.md) §1.3 gives its **measured** values for
solubility at two pH values, pH-7.4 stability, SGF and SIF stability, Caco-2 Papp, GSH reactivity
and cytotoxicity — all from one paper, Büchold et al. 2022, *Cells* 11:1667. So for five of the six
tiers there is a published number the reference arm must reproduce, which turns each tier into a
calibrated comparison rather than an isolated readout. **If the ZED1227 arm misses its published
value, the tier is void and the shortlist numbers from it are not interpretable.** Each tier below states the margin that counts as "misses", because a void condition with no margin is unfalsifiable. That is the
strongest quality control available to us and it costs one extra well per plate.

### Tier 1 — human TG2 inhibitory potency, under comparable conditions

| | |
|---|---|
| **purpose** | does a single 2012 measurement replicate? |
| **enzyme** | human recombinant TG2 |
| **assay** | fluorescent transamidation, **the same family as the source measurements** (AID 683883). The project's own comparability rule: [`covalent.md`](covalent.md) measured a 0.50 log inter-laboratory offset, so a biotin-cadaverine ELISA readout would not be comparable to these six numbers even though it measures the same thing |
| **format** | full dose–response, ≥ 8 concentrations, duplicate plates, DMSO vehicle and no-enzyme blanks on every plate |
| **covalent handling** | these are acrylamide Michael acceptors, so the IC50 is **time-dependent**. Pre-incubation time must be fixed, stated, and matched to the source protocol, or the comparison is meaningless. For any compound confirmed active, follow with k_inact and K_I fitted separately and **k_inact/K_I reported with its units** |
| **controls** | ZED1227 (potency positive, different chemotype); a measured non-inhibitor from the same series as a negative |
| **passes if** | **[P]** each compound's IC50 is within **0.5 log** of its published value, and compound 6 (26 nM) is resolved as weaker than compounds 1 and 10 nM / 2 at 14 nM. **An earlier version additionally required the rank order of compounds 1, 2 and 6 to be preserved; that is withdrawn** — 10 nM against 14 nM is 0.15 log, smaller than the replicate error of any transamidation assay, so requiring the assay to order them is requiring it to resolve noise. See §6 |
| **what a failure means** | if the potencies do not replicate, every downstream tier is spending money on compounds whose central property is unconfirmed. **Stop here.** |

### Tier 2 — selectivity against FXIII-A, TGM1 and TGM3

| | |
|---|---|
| **purpose** | confirm the selectivity panel recovered in [shortlist §2.4](candidate_shortlist_2026-11-26.md) |
| **enzymes** | FXIII-A and TGM3 both require **thrombin/Ca²⁺ activation** before assay — [`experimental_plan.md`](experimental_plan.md) §4 flags this as an extra step and a known source of inter-laboratory variation, and it is the main technical risk in this tier. TGM1 is assayed directly |
| **assay** | the same fluorescent transamidation readout as tier 1, **run in parallel with it, not as a follow-up**, so TG2 and off-target values share a baseline and a compound dilution series. This is the one design point carried over verbatim from the 16-compound study |
| **format** | full dose–response on each enzyme; an activation-efficiency control for each activated enzyme on each plate |
| **controls** | a measured >100-fold TG2-selective compound from [`experimental_plan.md`](experimental_plan.md) §0 as the **selectivity positive** — it confirms the counter-screen can detect selectivity when it exists; a measured non-selective compound as the negative |
| **passes if** | **[P]** each fold is within **0.7 log** of published — wider than tier 1's margin because a fold is a ratio and carries the error of *both* IC50 values — **and** compound 2 (178.6×) is confirmed more FXIII-A-selective than compound 1 (18.0×), a 1.0 log difference that an assay should resolve. The margin was 0.5 log in an earlier version, which applied a single-measurement tolerance to a ratio. See §6 |
| **why that second clause** | it is the one ordering claim this shortlist makes that the earlier SAR document got wrong on polarity grounds and right by accident. It deserves to be tested as a statement |
| **note** | TGM3's published values are censored (`> 80,000 nM`), so that arm can only confirm a floor. A commercial TG-CovTest-style microassay is cited for TG1/TG3/FXIIIa in the patent literature, but [`experimental_plan.md`](experimental_plan.md) §4 records that we have **not** verified its availability or specifications with the vendor |

### Tier 3 — aqueous solubility at gastrointestinal and physiological pH

| | |
|---|---|
| **purpose** | the project's largest single data gap: **zero** solubility measurements on **zero** molecules ([`adme_analysis.md`](adme_analysis.md) §3.1) |
| **pH values** | **1.2** (gastric, dilute HCl), **6.5** (proximal small intestine, where the target tissue is) and **7.4** (PBS, systemic). These are ZED1227's own conditions as far as they go — its published values are 48,900 µM at pH 1.1 and 100 µM at pH 7.4, so the reference arm has two anchors |
| **method** | shake-flask or kinetic solubility with HPLC quantitation, 37 °C, DMSO stock ≤ 1% final. The method must be stated, because kinetic and thermodynamic solubility are not the same number |
| **passes if** | **[E]** each compound is soluble above the tier-1 assay's top working concentration at pH 6.5 — otherwise its own IC50 is suspect, which is a requirement and not a threshold choice. **[P]** the ZED1227 arm reproduces the ~489-fold pH 1.1 / pH 7.4 ratio within an order of magnitude, **with two caveats**: its published gastric value (48,900 µM ≈ 25.9 g/L) is close to a solubility ceiling, so the ratio is bounded above by the measurement rather than by the molecule; and kinetic and thermodynamic solubility are different numbers, so the reference comparison only holds if the method matches Büchold et al.'s HPLC determination. See §6 |
| **why first when money is short** | it is the cheapest assay here and it can kill the polarity argument that put compound 6 on the list. cLogP 0.84 is a reason to *expect* solubility, not evidence of it |

### Tier 4 — bidirectional Caco-2 permeability

| | |
|---|---|
| **purpose** | the only tier that speaks to gut restriction, which is the axis the therapeutic hypothesis rests on |
| **format** | **bidirectional** — A→B and B→A, efflux ratio reported. Not optional: [`adme_analysis.md`](adme_analysis.md) §2.1 records one of our own compounds with an MDR1 efflux ratio of **118** alongside high passive permeability, so an A→B number alone can be read in two opposite ways |
| **conditions** | matched to ZED1227's published assay as closely as possible — HBSS pH 6.5 apical, 1% DMSO, propranolol as the high-permeability control — so the reference arm's `< 1 × 10⁻⁶ cm/s` is a usable anchor. Monolayer integrity (TEER or Lucifer Yellow) on every well |
| **conditions caveat** | ZED1227's value was measured at **200 µM apical**, which is unusually high; matching it may not be possible for compounds whose tier-3 solubility is lower, and the concentration actually used must be reported with the Papp |
| **passes if** | **[E-method / P-threshold]** a Papp is obtained with intact monolayers (TEER or Lucifer Yellow within the laboratory's own specification) and the **propranolol high-permeability control** falls in its expected range, **with the assay's limit of quantitation reported**. **An earlier version required the ZED1227 arm to "come in below 1 × 10⁻⁶ cm/s"; that is withdrawn as unfalsifiable** — the published value *is* a censored non-detect (`< 1 × 10⁻⁶`), so any assay with a coarse enough LOQ passes trivially and nothing is confirmed. See §6 |
| **what it cannot establish** | **gut restriction.** [`adme_analysis.md`](adme_analysis.md) §2.4 is explicit: a low Papp is equally consistent with a compound that never dissolves or is degraded before it acts, and ZED1227's case is strong because of four measurements plus human target-engagement histology, not because of its Papp. A low Papp here would be **one** necessary condition, not the result |

### Tier 5 — stability in simulated gastric and intestinal fluid, and at physiological pH

| | |
|---|---|
| **purpose** | an orally dosed covalent inhibitor has to survive the stomach, survive the small intestine, and — on ZED1227's design logic — ideally **not** survive the bloodstream |
| **conditions** | SGF pH 1.2, SIF pH 6.5, and PBS pH 7.4; 100 µM, 24 h, 37 °C, parent remaining by HPLC. These are exactly Büchold et al.'s conditions, so all three arms have a published reference value (95%, 82% and 10% remaining respectively) |
| **chemistry at risk** | compound 6's **tert-butyl carbamate** is the obvious acid-labile group and SGF is where it would show; the acrylamide warhead is a hydrolysis and conjugate-addition risk in all six; compounds 1–4's amide and sulfonamide bonds are comparatively robust |
| **passes if** | **[P — a round number, and the weakest-justified threshold in this plan]** ≥ 70% parent remaining in SGF and SIF at 24 h. There is no pharmacological derivation behind 70%; it was chosen to sit clearly below ZED1227's published 95% (SGF) and 82% (SIF) while still excluding substantial degradation. A medicinal chemist should either justify it against an intended dose and transit time or replace it. See §6 |
| **the interesting failure** | compound 6 failing in SGF would be a *useful* result — it would localise the liability to one group and point at the Boc-free analogues in the same series |
| **note on direction** | high pH-7.4 stability is **not** automatically good here. ZED1227's 10% remaining at pH 7.4 is attributed to an intramolecular cyclization that deactivates the warhead, and the authors treat it as part of the design. A compound stable at pH 7.4 and systemically absorbed is a systemic covalent inhibitor, which is the wrong drug |

### Tier 6 — cytotoxicity and nonspecific covalent reactivity

| | |
|---|---|
| **purpose** | distinguish genuine TG2 engagement from general electrophilicity, and establish a basic safety floor. [`covalent.md`](covalent.md) already records the promiscuity concern for acrylamide Michael acceptors under chronic dosing |
| **nonspecific reactivity** | **glutathione half-life**, and an unrelated cysteine-enzyme counter-screen. ZED1227's published comparator is 98% parent recovered against 10 mM GSH (160× excess) over 48 h at 25 °C, so the reference arm anchors this too |
| **cytotoxicity** | two lines, **Caco-2** (intestinal, and the same line as tier 4) and a second unrelated line; ZED1227's published result is no cytotoxicity up to 1,000 µM in Caco-2 and Huh7, so matching those lines is worth doing |
| **passes if** | **[P]** no cytotoxicity below 100 µM — chosen as roughly 4,000× the tier-1 IC50 range and 10× below ZED1227's clean-to-1,000 µM result, not derived from an exposure estimate, because no exposure estimate exists. **[E]** GSH half-life long enough that the tier-1 IC50 reflects target engagement rather than consumption of the warhead; that is a requirement, though the quantitative cut-off is **[P]** and should be set as a multiple of the tier-1 pre-incubation time once that is fixed. See §6 |
| **void condition**, carried from [`experimental_plan.md`](experimental_plan.md) §6b | if **more than 25%** of compounds show a glutathione half-life below the assay window, the potency data is not interpretable and the panel is void. **[P] — and it does not transfer cleanly.** That rule was written for n = 16, where 25% is 4 compounds. At n = 6 it is 1.5, so it must be restated as a count: **void if 2 or more of the 6 fail**, which is the nearest honest reading and is what should be used |

---

## 4. Priority if the budget is limited

The ordering rule is **what would change a decision per dollar**, and it deliberately does not run
the most interesting assay first.

**Stage A — about 3 compounds, the two cheapest tiers (roughly 15% of the full cost).**
Compounds **1, 2 and 6** only — the two primary candidates and the structural comparator. Tier 3
(solubility) and tier 1 (TG2 IC50) with ZED1227 on every plate. This buys the two facts everything
else depends on: the potency is real, and the compound dissolves. If tier 1 fails, stop; if tier 3
fails for compound 6, its reason for being on the list is gone.

**Stage B — the same 3 compounds, tier 2 (FXIII-A only) and tier 5.** FXIII-A is the off-target
that matters for a transglutaminase inhibitor; TGM1 and TGM3 can wait, since the published folds
there are large (69–373× and > 4,000×) and a surprise is less likely. Tier 5 is cheap and compound
6's carbamate is a specific, named risk.

**Stage C — tier 4 on whatever survives.** Caco-2 last, despite being the question the project most
wants answered. It is the most expensive tier and it is uninterpretable on a compound whose potency
has not replicated or which does not dissolve.

**Stage D — tier 6, then compounds 3, 4 and 5 across tiers 1–3.** Compound 4 should not be ordered
at all until its octahydroisoquinoline ring-fusion stereochemistry is resolved against the primary
paper ([shortlist §2.3](candidate_shortlist_2026-11-26.md)).

**Dropped first if the budget is very tight:** TGM1 and TGM3 (published folds are large), compound
3 (it sits between compounds 1 and 2 on every axis and adds a point to a curve rather than a
decision), and the second cytotoxicity line.

**What not to cut, in any version.** The ZED1227 reference arm — without it a tier produces numbers
that cannot be placed against anything. The bidirectionality of tier 4 — a one-way Papp is
ambiguous by a factor of 118 in our own data. The DMSO and no-enzyme blanks. And the units on
k_inact/K_I.

---

## 5. What a complete success would and would not establish

**Would:** that six published TG2 potencies replicate; that the selectivity panel is real and that
the 14 nM pyrimidine is meaningfully more FXIII-A-selective than the 10 nM benzene compound; the
first solubility measurements in the project's history; the first permeability measurement on any
of these compounds; and whether an acrylamide/carbamate chemotype survives gastric and intestinal
conditions.

**Would not:** establish gut restriction (§tier 4), establish target engagement in gut tissue or in
an organism, establish chronic safety for a covalent inhibitor, or make any of these compounds a
drug candidate. **Computational prediction, biochemical inhibition and a celiac treatment are three
different things** ([`experimental_plan.md`](experimental_plan.md), header), and a complete pass on
all six tiers advances the middle one only.

The compounds come from a **Huntington's** programme whose exposure goal was the opposite of a
celiac drug's. Nothing in this plan changes that; it measures whether two members of that series
happen to sit closer to the gut-restricted end of it than the series was designed to.

---

## 6. Audit of the acceptance criteria (added 2026-11-26)

The criteria above were written to look like a preregistered plan, and a preregistered plan is only
worth something if its thresholds can be defended. They were therefore audited line by line. **Two
were withdrawn as not scientifically justified, four were widened or restated, and most of the rest
are provisional round numbers that need a medicinal chemist's signature before anyone treats them as
a protocol.**

Labels used in §3: **[E]** an established scientific requirement — it follows from how the assay or
the chemistry works, and a reviewer would expect it regardless of this project; **[P]**
**provisional** — a number this project chose, defensible but not derived, and **requiring approval
by a medicinal chemist or enzymologist before use.**

### 6.1 Established requirements — these do not need our approval, they need following

| requirement | why it is not a judgement call |
|---|---|
| tier 1 and tier 2 run in the **same assay family** as the source measurements | [`covalent.md`](covalent.md) measured a 0.50 log inter-laboratory offset on this endpoint. A different readout does not measure the same quantity |
| tier 2 run **in parallel** with tier 1, sharing baseline and dilution series | otherwise the selectivity ratio mixes two experiments' systematic error |
| **fixed, stated pre-incubation time**, and k_inact/K_I fitted separately **with units** | these are irreversible inhibitors; apparent IC50 is not a time-independent constant. The units requirement cost this project 103 measurements once |
| tier 4 **bidirectional**, efflux ratio reported | one of our own compounds has high passive permeability *and* an MDR1 efflux ratio of 118 ([`adme_analysis.md`](adme_analysis.md) §2.1) |
| monolayer-integrity and high-permeability controls on tier 4 | a Papp from a leaking monolayer is not a Papp |
| activation-efficiency control for FXIII-A and TG3 | both are thrombin-activated; unverified activation is the main technical risk in tier 2 |
| compounds must be soluble above the assay's top working concentration | an IC50 measured above the solubility limit is not an IC50 |
| DMSO vehicle and no-enzyme blanks on every plate | baseline |
| GSH stability sufficient that potency reflects engagement rather than warhead consumption | the qualitative requirement is established; the **cut-off** is provisional |

### 6.2 Withdrawn — not scientifically justified

**1. "The rank order of compounds 1, 2 and 6 is preserved" (tier 1).** Compounds 1 and 2 are 10 nM
and 14 nM: **0.15 log apart**. That is smaller than the replicate error of any transamidation assay
and far smaller than the 0.50 log cross-laboratory offset the same plan uses as its tolerance
elsewhere. The criterion asked the assay to resolve its own noise, and it would have failed a
perfectly good experiment about half the time. Replaced by the one separation that is plausibly
resolvable — compound 6 at 26 nM distinguished from the 10–14 nM pair, about 0.3–0.4 log — and even
that is marked **[P]**.

**2. "The ZED1227 arm comes in below 1 × 10⁻⁶ cm/s" (tier 4).** ZED1227's published Caco-2 value is
a **censored non-detect**, `< 1 × 10⁻⁶ cm/s`. A non-detect cannot be reproduced, only re-observed:
an assay with a coarse limit of quantitation passes this criterion while measuring nothing, and a
more sensitive assay that returns a real value of 0.8 × 10⁻⁶ also passes while telling us something
quite different. Replaced by reporting the **limit of quantitation** and requiring the propranolol
control to be in range, which is what actually establishes that the assay worked.

### 6.3 Widened or restated, with the reason

| criterion | was | now | why |
|---|---|---|---|
| tier 2 fold margin | 0.5 log | **0.7 log** | a fold is a ratio of two IC50 values and carries both errors; applying a single-measurement tolerance to it is tighter than intended |
| tier 6 void condition | "> 25% of compounds" | **"2 or more of the 6"** | the rule came from a 16-compound design where 25% is 4 compounds. At n = 6 it evaluates to 1.5 and is undefined |
| tier 1/2 void on the reference arm | "misses its published value" | each tier now states its margin | a void condition without a margin cannot be applied or audited |
| tier 3 reference ratio | "~489-fold within an order of magnitude" | same, with two stated caveats | the published gastric value sits near a solubility ceiling, and kinetic ≠ thermodynamic solubility |

### 6.4 Provisional thresholds a medicinal chemist must approve or replace

**None of these is wrong. None is derived, either.** They are this project's choices, and they are
listed together so a collaborator can accept, change or reject them in one pass rather than finding
them scattered through §3.

| tier | threshold | our basis, stated honestly | the question for a chemist |
|---|---|---|---|
| 1 | IC50 within **0.5 log** of published | taken from the 0.50 log inter-laboratory offset in [`covalent.md`](covalent.md) — but **that is a median offset, not a tolerance interval**, so by construction roughly half of genuine cross-laboratory comparisons would exceed it | should the margin come from the *spread* of that offset rather than its centre? A tolerance set at the median of the thing it is tolerating is the clearest soft spot in this plan |
| 1 | compound 6 resolved from the 10–14 nM pair | ~0.3–0.4 log, around the edge of what duplicate plates resolve | is this worth keeping as a criterion at all, or is the potency tier simply "all six confirm in the low-nM range"? |
| 2 | folds within **0.7 log** | error propagation on a ratio, not an empirical distribution | is 0.7 right, given that FXIII-A activation efficiency varies between laboratories by an amount nobody has quantified for us? |
| 3 | solubility ratio within an order of magnitude | chosen to be loose enough to survive a method mismatch | is a ratio criterion informative at all, or should it be absolute solubility at pH 6.5 against an intended luminal concentration? |
| 5 | **≥ 70%** parent in SGF and SIF at 24 h | **a round number.** Chosen to sit below ZED1227's 95%/82% while excluding substantial degradation. No dose, transit time or pharmacokinetic model stands behind it | what survival fraction actually matters for a locally acting, orally dosed covalent inhibitor? This is the threshold most in need of a real answer |
| 6 | no cytotoxicity below **100 µM** | ~4,000× the tier-1 IC50 range, and 10× below ZED1227's clean-to-1,000 µM result. **Not** derived from an exposure estimate, because none exists | for a gut-restricted agent the relevant comparison is luminal concentration, which could be far higher than 100 µM. Should this be raised? |
| 6 | GSH half-life "long enough" | qualitatively required, quantitatively unset | set it as a multiple of the tier-1 pre-incubation time — what multiple? |

### 6.5 One thing the audit did not change

**The decision to put ZED1227 on every plate.** It is the only element of this plan with a published
reference value for five of six tiers, and §6.2 shows what happens to a criterion that has no
anchor. The criteria built on it are provisional; the reference arm itself is the strongest part of
the design.
