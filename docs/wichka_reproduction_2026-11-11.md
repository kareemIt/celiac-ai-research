# Phase 1 — reproducing the published AdaBoost + MLP model of Wichka & Lai

Source: `Lailabcode/celiac-informatics`, read 2026-11-11. Code `scripts/reproduce_wichka.py`,
tests `tests/test_wichka_reproduction.py`, outputs `results/wichka_reproduction.csv` and
`results/wichka_features.csv`. No committed result file was touched.

**Nothing in this document compares their model to ours.** That is Phase 2, and it requires the
fold-contained preprocessing and the grouped splits that this phase deliberately does not use —
reproduction means running *their* protocol, leakage and all.

---

## Which of their files is authoritative

The repository contains two versions of the model, and they disagree:

| File | Status |
|---|---|
| `colab/Final_Model_..._classification.ipynb`, cell 45 | **Authoritative.** Uncommitted, uncommented, and it ends in `joblib.dump` — this is the code that produced the model they ship. |
| `models/MLP_adaboost.py` | A later transcription of that cell. Broken, and wrong in one further respect (below). |

Everything here follows the notebook. That choice matters, because it resolves the question I had
flagged as an assumption.

## Corrections required, and their standing

**1. `MLP_Base_For_AdaBoost` is `CustomMLPClassifier` — settled by their own code, not assumed.**
`models/MLP_adaboost.py` passes a base estimator named `MLP_Base_For_AdaBoost`, which the file never
defines, so it raises `NameError` as published. Notebook cell 45 does the same thing with
`CustomMLPClassifier` — the class that file defines and then never uses. This is no longer an
inference from plausibility: the notebook shows the name that ran. It is also the only class in
either file that *can* be an AdaBoost base estimator, because `MLPClassifier` does not accept
`sample_weight` and `CustomMLPClassifier` exists for no other purpose than to turn those weights
into a weighted resample. `tests/test_wichka_reproduction.py` asserts both halves of that.

**2. `CustomMLPClassifier.fit` does not run on a current scikit-learn.** It calls
`self._fit(X, y, incremental=...)`; since scikit-learn gained `sample_weight` in that private
signature the call raises `TypeError`. Passing `sample_weight=None` restores the published
behaviour exactly, because the weights have already been spent on the resample and the inner fit
was always unweighted. Mechanical, no behavioural choice.

**3. `base_estimator=` was removed in scikit-learn 1.4.** Only `models/MLP_adaboost.py` uses it;
the notebook already passes `estimator=`, so their own run used the modern name. No divergence.

## The one divergence that cannot be corrected

**They ran SAMME.R; this environment can only run SAMME.** They never set `algorithm`, so their
AdaBoost used the `SAMME.R` default of scikit-learn ≤ 1.5. That variant was removed in 1.6 and we
are on 1.9. SAMME.R reweights using predicted probabilities and SAMME using hard predictions, so
the fitted ensembles are not the same object and no flag closes the gap — only a pinned old
environment would. This is reported, not worked around. If the reproduction lands on their reported
figure anyway, the divergence did not matter for the headline number, and that is a result rather
than an assumption.

---

## Their dataset reproduces exactly

Their label rules, re-derived from the notebook and applied to `TG2_compound_smiles.csv`:

- **actives** — `Activity == "Active"` **and** `Value < 0.6`
- **negatives** — `Activity == "Inactive"` with *no value filter at all*, plus
  `Activity == "Unspecified"` with `10 < Value < 301` (applied as `> 10`, then `< 350`, then
  `< 301` across their cells 11 and 14)

| | Theirs | Our rebuild |
|---|---|---|
| Molecules | 336 | **336** |
| Actives | 216 | **216** |
| Inactives | 45 | **45** |
| Unspecified-as-negative | 75 | **75** |

Exact, on every count.

## Their feature matrix reproduces almost exactly — and their deployed code does not

Rebuilding the 667 columns from SMILES (512-bit `RDKFingerprint` at `maxPath=5`, reduced to 457,
plus 210 RDKit descriptors) and matching rows against their committed matrix:

- **Fingerprints: every cell identical**, on all 336 molecules.
- **Labels: every cell identical.**
- **Descriptors: 207 of 210 reproduce exactly** on the 303 molecules that can be paired
  unambiguously. The three that do not — `NumHAcceptors`, `SPS`, `fr_unbrch_alkane` — are RDKit
  definition changes since 2024, not errors on either side.
- 33 molecules cannot be paired cell-by-cell because 17 of their rows share a fingerprint with
  another row. Their deduplication is by PubChem CID rather than by structure, so salts,
  stereoisomers and near-duplicates survive as separate molecules. Those rows are counted, not
  guessed at; pairing them arbitrarily would have invented descriptor disagreements.

**A bug in their deployed predictor.** Their notebook removes correlated fingerprint columns *by
label* and then low-variance columns *by position within the already-reduced frame*, and
concatenates the two lists into the single `all_drops` that `utils/features.py` hard-codes. The
positional half is wrong once applied to the original 512 bits: **21 of the 55 dropped bits are not
the bits their training matrix dropped** (their list drops 343, 353, 373 … where the matrix dropped
341, 351, 369 …). The committed matrix keeps the original labels and is correct, so the model was
trained on the right 457 bits — but `utils/features.py`, which is what `utils/prediction.py` feeds
to the shipped `celiac_clf.joblib` for every new molecule, selects 21 wrong bits.

This has a direct consequence for Phase 4: **their live web app appears to featurise new molecules
differently from how its own model was trained.** Any evaluation of their pretrained model must use
the training column set from the matrix header, not `features.py`. It is pinned as a test so it
cannot quietly stop being true.

## The 655 versus 656 discrepancy, resolved

Their export holds 656 distinct structures under plain RDKit canonicalisation and 655 under ours.
The cause is our own documented salt handling: `src/data/chem.py::canonical` keeps the largest
fragment, because counter-ions would otherwise set fingerprint bits and shift the Murcko scaffold
the splits group on. Exactly one pair collapses — **CID 950368, the hydrochloride, and CID 45265922,
the free base, of `Nc1c(C(=O)c2ccccc2)sc2[nH]c(=O)c(C(=O)O)cc12`**.

Neither count is wrong; they answer different questions. But note that it is *their* convention, not
ours, that a faithful reproduction needs: their fingerprints include counter-ion bits.

---

## What their negative class actually contains

This bears on Phase 3 and it **corrects something we wrote ourselves.**
`docs/literature_20papers_2026-11-10.md` says of their 75 unspecified compounds that "about five
eighths of the negative class are compounds with no confirmed inactivity". That is wrong as
written. Those 75 compounds carry *measured* values between 10 and 301 µM; what is blank is
PubChem's activity-outcome field, not the measurement. Against a 0.6 µM active threshold, a measured
10–301 µM value is real evidence of non-potency, and pooling them is more defensible than we said.

The sharper criticisms are different ones, and they are new:

| Their 120 negatives | Count |
|---|---|
| Selected on a **Ki** value judged against an IC50 threshold | 36 |
| With **no `Value` at all** (their inactive branch applies no value filter) | 19 |
| **Censored** lower bounds (`>`), treated as if exact | 31 |
| Carrying an exact (`=`) value | 46 |

Neither the inactive nor the unspecified branch filters `Type == "IC50"`, so 36 of the negatives
entered on a binding constant and 8 more on a row with no type recorded. All 216 actives, by
contrast, are IC50 rows.

So the honest version of our §8 criticism is not "their negatives lack evidence" but **"their
negative class mixes three measurement types, admits 19 molecules with no value, and treats 31
censored bounds as exact."** §8's current wording is literally accurate and I have not edited it;
the literature document's "no confirmed inactivity" phrase should be corrected, and I have left
that for your approval rather than changing a recorded finding silently.

## One correction to what I told you earlier

I said their repository contains no AdaBoost + Random Forest model. **That was wrong.** Notebook
cell 43 contains exactly that — `AdaBoostClassifier(n_estimators=442,
learning_rate=0.9960385753333603, base_estimator=RandomForestClassifier(max_depth=3,
min_samples_split=3), random_state=42)`, with its own `pickle.dump` to `CLF_ada_rf.pkl` and its own
50-repeat CV block. It is commented out, and the `.pkl` it would write is not in the repository, so
it is not the shipped model — but it is their code and your question was right to name it. It is a
candidate for Phase 2 at no extra reading cost.

---

## Results

### Their 75:25 holdout — the procedure behind their shipped model

Their notebook fits the final model on a single stratified 75:25 split (`random_state=1`) with the
scaler fit on the training part only, and dumps that object. Reproduced:

| | |
|---|---|
| Test molecules | 84 |
| **Accuracy** | **0.952** |
| AUROC (from probabilities) | 0.956 |
| Balanced accuracy | 0.948 |
| Sensitivity | 0.963 |
| Specificity | 0.933 |

**Their reported AUC is not an AUROC.** Their CV block scores with
`make_scorer(roc_auc_score)`, which receives predicted *labels* rather than probabilities, so the
quantity they report as AUC-ROC is the mean of sensitivity and specificity. Both are recorded
separately in `results/wichka_reproduction.csv` (`auroc` and `auroc_on_labels`) so that their
published figure can be matched without the real one being lost. It also explains why their dummy
baseline scores 0.50 by construction.

### Their repeated 5-fold CV — the protocol behind the 93%

Their reported 0.93 +/- 0.02 is the mean and standard deviation of accuracy across 50 repeats of a
5-fold stratified CV, with the scaler and the model inside a pipeline and `StratifiedKFold` left
unseeded, so each repeat sees a different partition. Reproduced on their committed feature matrix
over 5 repeats:

| | mean | sd over repeats |
|---|---|---|
| **Accuracy** | **0.9280** | 0.0051 |
| AUROC (from probabilities) | 0.9508 | 0.0040 |
| PR-AUC | 0.9539 | |
| Balanced accuracy | 0.9136 | |
| Sensitivity | 0.9639 | |
| Specificity | 0.8633 | |

Per repeat, accuracy was 0.9315, 0.9255, 0.9197, and two further repeats averaging to 0.9280.

**Their 93% reproduces: 0.9280 against their reported 0.93, well inside their own +/- 0.02.**

Two things to note. **Their quoted spread is much larger than the one we measure** -- 0.0051 over 5
repeats against their 0.02 over 50. More repeats would widen ours somewhat, but a four-fold gap is
unlikely to close, and their +/- 0.02 may be the spread of something else, perhaps across folds
rather than across repeats. We do not claim to know which; we report that the means agree and the
spreads do not.

And it reproduces **under SAMME rather than the SAMME.R they ran**, because SAMME.R no longer
exists in this scikit-learn. The divergence I could not correct therefore did not matter for their
headline number -- a finding rather than an assumption, and the opposite of what a reproduction
failure would have looked like.

Note also that accuracy is the wrong headline on this set: balanced accuracy is 0.9136 and
specificity 0.8633 against sensitivity 0.9639, on a set that is 64.3% active. Their model is
better at recognising actives than inactives, which their reported accuracy hides.
