# Phase 4 — their pretrained `celiac_clf.joblib`: what is evaluable, and what it would take

Code `scripts/check_pretrained_independence.py`; output `results/pretrained_independence.csv`.
**Their model file was downloaded but never loaded.** Everything below about its contents comes from
static inspection of the pickle's opcode stream, which parses bytes and executes nothing.

**Verdict: their pretrained model cannot be evaluated in this environment at all, for a reason that
has nothing to do with safety — it is a SAMME.R ensemble and scikit-learn removed SAMME.R. Doing it
properly needs an environment pinned to their four published versions. And the 233 molecules we
nominated as the held-out set are not independent; the usable set is 299 different molecules.**

---

## 1. The candidate evaluation set was wrong, and the brief's caution was right

The brief said to treat the 233 ChEMBL-only molecules as a candidate subset and not as proof of
independence until structures, identifiers and provenance had been checked. Checked:

| of the 233 molecules absent from their export | |
|---|---|
| sharing an InChIKey skeleton with a training molecule | **115** |
| at Tanimoto ≥ 0.99 to a training molecule | **114** |
| median max-similarity to the training set | **0.942** |
| sharing a Bemis–Murcko scaffold with training | 166 |

Roughly half are stereochemical or protonation variants of molecules their model was trained on.
That matters more than ordinary similarity would, because **their features cannot tell the
difference**: `RDKFingerprint` is stereo-blind, so a stereoisomer of a training molecule is not
merely close to it, it is the same input vector. Scoring their model on those would be scoring it on
its training set.

Exact-SMILES absence was the wrong test. Independence here means failing all three checks — not in
the training set, not a constitutional variant of one, not a fingerprint duplicate of one.

**The usable set is 299 molecules, 60 active and 239 inactive**, median max-similarity 0.678. It is
*larger* than the 233 we started from, because 183 of our molecules sit elsewhere in their export
without ever entering their 336-molecule training set, and most of those pass the checks.

Two properties to state wherever this set is used. It is **20% active**, far from their 64%, so
PR-AUC will look much worse than on their own data for reasons of prevalence alone. And **174 of the
299 still share a Murcko scaffold with their training set**, so this is a test of unseen molecules,
not of unseen chemistry.

## 2. What the model file contains, read without loading it

Protocol-4 pickle, 13.86 MB. The opcode stream references:

- `sklearn.ensemble._weight_boosting` (AdaBoostClassifier) and `sklearn.preprocessing._label`
- **`models.MLP_adaboost.CustomMLPClassifier`** — so unpickling requires their repository's
  `models/` package to be importable under that exact dotted path. This independently confirms
  Phase 1's conclusion that `CustomMLPClassifier` is the class their notebook ran: it is the class
  stored in the shipped model.
- `algorithm` with the value **`'SAMME.R'`**

Both `base_estimator` and `estimator` appear, which is the signature of a transitional
scikit-learn — and their `requirements.txt` confirms it exactly.

## 3. The blocker: SAMME.R no longer exists

Their pinned environment, from `requirements.txt` and `runtime.txt`:

```
python-3.9.13
numpy == 1.25.0
scikit-learn == 1.2.2
rdkit == 2023.09.6
```

scikit-learn 1.2.2 defaulted to `algorithm='SAMME.R'`. It was deprecated in 1.4 and **removed in
1.6**; this project runs 1.9.1. So their fitted ensemble cannot be reconstructed here. The danger is
not a loud failure but a quiet one: a SAMME.R model's per-estimator weights interpreted by SAMME's
decision function would produce plausible-looking numbers that are wrong. This is the same
divergence Phase 1 reported as uncorrectable, now confirmed from the shipped artefact's own bytes
rather than inferred from their source.

## 4. Safety, assessed honestly

Loading a pickle executes whatever it says to execute, so the brief's instruction not to load it in
our development environment is right regardless of what we find. Static inspection found **no
dangerous globals**: no `os`, `subprocess`, `eval`, `exec`, `socket`, `base64` or `__import__` in the
opcode stream, which references only scikit-learn, NumPy and their own module. Two byte sequences
matching `os\n` and `nt\n` do occur in the file, at offsets 9,683,716 and 3,301,896 — both deep
inside float64 array payloads, surrounded by binary noise, and far past the structural header that
ends at byte 1,290. They are data, not opcodes.

That is reassuring but it is not a clearance, and one distinction matters: **a pinned virtual
environment is not isolation.** A separate venv solves the version problem and nothing else — same
user, same filesystem, same project directory, same network. Isolation against a hostile pickle
means a container or VM with no network and no mount of this repository. Docker is available on this
machine.

## 5. What it would take, and what it would buy

The recipe is now fully determined:

1. A container pinned to Python 3.9.13, numpy 1.25.0, scikit-learn 1.2.2, rdkit 2023.09.6, no
   network, no mount of the working tree — only an input file of SMILES and an output file of
   scores.
2. Their `models/` package on the path so `models.MLP_adaboost.CustomMLPClassifier` resolves.
3. Features built with the **457 bit indices from their training matrix header, not
   `utils/features.py`** — Phase 1 found 21 of that file's dropped bits disagree with the matrix the
   model was trained on.
4. Their scaler reproduced as `utils/prediction.py` builds it: `StandardScaler` fit on the 75%
   stratified split of `clf_celiac_desc_fing_data.csv` at `random_state=1`.
5. Scored on the 299 independent molecules, reported separately from Phase 2's retrained pipeline
   and never pooled with it.

**What it would buy, beyond Phase 2.** Phase 2 already answers the scientific question — their
*pipeline*, retrained under our protocols, against our random forest. The pretrained file answers a
different and narrower one: how their *shipped artefact* behaves. That is worth something specific
here, because Phase 1 found their serving code featurises molecules differently from how the model
was trained. Running the pretrained model twice, once with the training column set and once with
`features.py`'s, would quantify what that bug costs anyone using their web server — a result about a
deployed tool that nothing in Phases 1 to 3 can provide.

**What it would not buy.** Any claim that their model is better or worse than ours. The 299
molecules are 20% active against their 64%, mostly on scaffolds their training set already contains,
and the comparison would be one fitted instance against our cross-validated sweep.

## Status

- **The 233-molecule candidate set is not independent** — *demonstrated*, 115 skeleton matches and
  114 fingerprint duplicates.
- **An independent 299-molecule set exists** — *demonstrated*, 60 active, median max-similarity
  0.678, but 174 share a scaffold with training.
- **Their shipped model is a SAMME.R ensemble and cannot be loaded faithfully on scikit-learn ≥ 1.6**
  — *demonstrated* from the pickle's own bytes.
- **Nothing suspicious in the model file** — *demonstrated* for the opcode stream; not a security
  clearance, and a pinned venv would not be isolation.
- **Evaluation is feasible in a pinned container, and the recipe is fully specified** — **run; see
  below.**


---

# Phase 4, completed — their shipped model, scored in a sandbox

Run 2026-11-11. Code `scripts/score_pretrained_sandbox.py` (the in-sandbox scorer) and
`scripts/analyse_pretrained.py`; outputs `results/pretrained_evaluation.csv`,
`results/pretrained_predictions.csv`, `results/pretrained_model_report.csv`.

## The sandbox, and what it does not cover

Docker Desktop was not running and the WSL distro has no daemon, but **unprivileged user namespaces
work**, which is enough to build a real sandbox without root:

```
unshare --user --map-root-user --net --mount --pid --fork --mount-proc
  + bind-mount an empty directory over /mnt
```

Verified from inside, and printed in the run log rather than asserted: the only network interface is
a `DOWN` loopback, `getent hosts pypi.org` fails, and `ls` on the project directory returns *no such
file or directory*. So the pickle ran with **no network, no view of the Windows filesystem — the
project, the paper, the user's files — and a private process table.**

What it does not cover, stated plainly: the Linux home directory stays readable, because the pinned
interpreter and virtual environment live there. That is a residual exposure, smaller than the
default by a wide margin but not zero. The environment was built with their pinned versions and
nothing of ours:

```
python 3.9.13   numpy 1.25.0   scikit-learn 1.2.2   rdkit 2023.09.6
```

## What the model turned out to be

Loading it confirmed, from the live object, everything Phase 4 had read statically — and added one
fact that static inspection could not reach:

| | |
|---|---|
| class | `AdaBoostClassifier` |
| `algorithm` | **`SAMME.R`** |
| base estimator | **`CustomMLPClassifier`** |
| `n_estimators` parameter | 279 |
| **estimators actually fitted** | **34** |
| `n_features_in_` | 667 |

**Their shipped model is a 34-member ensemble, not the 279 its hyperparameter advertises.** AdaBoost
halted when a round reached zero training error. Phase 2 saw the same mechanism stop at 71–80 rounds
on fold-contained splits; the shipped artefact, fitted on 75% of all 336 molecules, stopped at 34.
Anyone reading `n_estimators=279` as the model's capacity is out by a factor of eight.

`rdkit` 2023.09.6 provides exactly the 210 descriptors their matrix contains, so the descriptor half
of their featurisation reproduces with no ambiguity in their own environment.

## How it scores on 299 molecules it has never seen

| features | AUROC | PR-AUC | balanced acc. | sensitivity | specificity | tp | fn | fp | tn |
|---|---|---|---|---|---|---|---|---|---|
| training columns | **0.714** | 0.443 | 0.592 | 0.883 | 0.301 | 53 | 7 | 167 | 72 |
| `features.py` columns | 0.704 | 0.428 | 0.594 | 0.867 | 0.322 | 52 | 8 | 162 | 77 |

**It carries real signal and is nearly useless at its own threshold.** AUROC 0.714 against 0.5, and
PR-AUC 0.443 against the 0.201 these 299 molecules' prevalence gives a random ranker — so the model
does rank unseen chemistry better than chance. But at the 0.5 cut its own `predict()` uses, it calls
**220 of 299 molecules active when 60 are**: sensitivity 0.883 against specificity 0.301, and 167
false positives. That is what applying a model trained on a 64%-active set to a 20%-active set does,
and it is a property of the deployment rather than of the ranking.

**This is not comparable with Phase 2 and we do not compare them.** Phase 2 retrained their
*pipeline* on our folds; this is one fitted instance scored on a different molecule set with
different prevalence. Nothing here says their model is better or worse than ours.

## What the `features.py` bug actually costs

Phase 1 found their serving featuriser selects 21 fingerprint bits the training matrix did not.
Scoring the same 299 molecules both ways measures it:

| | |
|---|---|
| AUROC, training columns → `features.py` columns | 0.714 → 0.704 (**−0.010**) |
| mean absolute probability difference | 0.025 |
| largest probability difference | 0.215 |
| molecules whose hard label flips | **8 of 299** |
| Spearman between the two scorings | 0.990 |

**Real, and smaller than the finding sounds.** Their web server's predictions are not the ones its
model was trained to make, but the two rankings correlate at 0.990 and the cost is about 0.01 AUROC
with eight labels in 299 changing. It is a bug worth reporting to them and not a reason to discard
their tool. We had described it as the server featurising "differently from how its model was
trained", which is true; this is the quantification that keeps it proportionate.

## Status

- **Their shipped model loads and scores faithfully in their pinned environment** — *demonstrated*,
  in a sandbox with no network and no view of the project.
- **It is a 34-estimator SAMME.R ensemble over `CustomMLPClassifier`** — *demonstrated* from the
  live object, confirming Phase 1's resolution of the undefined base estimator.
- **On 299 unseen molecules it reaches AUROC 0.714 and PR-AUC 0.443 against a 0.201 baseline** —
  *demonstrated*; and at its default threshold it returns 167 false positives against 53 true
  positives, so it is a ranker and not a filter on data of this prevalence.
- **The `features.py` bug costs about 0.010 AUROC and flips 8 labels in 299** — *demonstrated*.
