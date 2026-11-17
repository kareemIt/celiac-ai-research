"""Publication-balanced example weights for the proposed Qwen intervention. Sampling only.

The mechanism this targets, from docs/qwen_diagnostic_2026-11-16.md: a publication's own class
balance predicts which error Qwen makes on its molecules (Spearman rho = -0.876 between a paper's
active fraction and Qwen's false-negative rate on it, p_Holm = 0.0004). The model behaves as if it
had learned "molecules that look like paper P's chemistry are active with probability pi_P" and is
reading pi_P rather than the molecule.

The intervention removes pi_P from the training signal and changes nothing else. Within each
publication, the two classes are given equal total weight, so every publication's weighted active
fraction is 0.5 and publication identity carries no information about the label. Molecules, labels,
splits, prompt, readout, objective, architecture, LoRA configuration, learning rate, epoch budget
and epoch rule are all untouched: the only thing that changes is a per-example multiplier on the
existing binary loss.

Prespecified choices, fixed here before any run, with the reason each could have gone the other way:

* **Publication mass is preserved, not equalised.** A stratum's total weight stays proportional to
  its size. Equalising publications instead would hand a 10-molecule paper the same gradient mass as
  a 106-molecule one and would cut the Kish effective sample size far more; it would also conflate
  "balance the class prior" with "balance the data volume", and only the first is the hypothesis.
* **Single-class publications are left at weight 1.** Two of the twelve have no molecules of one
  class (results/publication_structure.csv), so their within-publication contrast does not exist and
  there is nothing to balance. Up-weighting their one class would invent a contrast.
* **Molecules with no publication are left at weight 1.** The PubChem export records no provenance,
  so 260 of 720 molecules (36%) have no stratum. They are not one publication and treating them as
  one would impose a 0.5 prior on a third of the data for no mechanistic reason. This is the
  intervention's main limitation, not a detail: it reaches about 64% of the training fold.
* **Publications below `MIN_STRATUM` molecules are pooled.** Five publications hold 8 molecules
  between them; individually their class proportions are noise.
* **Weights are capped at `CAP` before normalisation.** Without a cap, a stratum holding one
  molecule of a class would give that molecule tens of times the gradient of any other, which is a
  variance problem rather than a bias correction.

`weights` is the intervention. `permuted_weights` and `shuffled_publication_weights` are its two
controls; see `docs/proposal_publication_balance_2026-11-17.md` for what each one can and cannot
establish.
"""
import numpy as np
import pandas as pd

MIN_STRATUM = 5     # the cutoff Phase 1 and analyse_error_sources.py already use
CAP = 10.0
SMALL = "_small_papers"
NONE = "_no_paper"


def strata(paper):
    """Map each molecule's publication to its stratum label. Unattributable and small publications
    get their own pooled strata, which are then weighted uniformly."""
    p = pd.Series(paper).astype("object")
    p = p.where(p.notna(), NONE)
    counts = p[p != NONE].value_counts()
    small = set(counts[counts < MIN_STRATUM].index)
    return p.map(lambda v: SMALL if v in small else v).to_numpy()


def weights(paper, y, cap=CAP):
    """Per-example weights equalising the two classes within every real publication.

    Returns an array with mean exactly 1.0, so the total gradient mass -- and therefore the effective
    learning rate -- is unchanged relative to unweighted training. That is what makes the arms
    comparable without a learning-rate search.
    """
    s, y = strata(paper), np.asarray(y)
    w = np.ones(len(y), dtype=float)
    for name in pd.unique(s):
        m = s == name
        if name in (SMALL, NONE):
            continue                                  # pooled strata stay uniform, by design
        cls, n = np.unique(y[m], return_counts=True)
        if len(cls) < 2:
            continue                                  # no within-publication contrast to balance
        target = m.sum() / len(cls)                   # equal mass per class, stratum mass preserved
        for c, nc in zip(cls, n):
            w[m & (y == c)] = min(target / nc, cap)
    return w / w.mean()


def permuted_weights(paper, y, seed, cap=CAP):
    """Matched-compute control: arm E's weight multiset, reassigned at random across molecules.

    Identical weight distribution, identical Kish effective sample size, identical gradient-noise
    scale -- and no relationship between a molecule's weight and its publication or its class. A
    gain that survives here came from reweighting as such, not from publication balance.
    """
    w = weights(paper, y, cap)
    return np.random.default_rng(seed).permutation(w)


def shuffled_publication_weights(paper, y, seed, cap=CAP):
    """Negative control: permute which molecule belongs to which publication, then rebalance.

    The stratum size distribution is preserved exactly; only the membership is fake. Expect weights
    close to uniform, because a random stratum inherits the fold's own class balance -- that
    expectation is checked on CPU in scripts/audit_pub_weights.py, not assumed.
    """
    fake = np.random.default_rng(seed + 10_000).permutation(np.asarray(paper, dtype=object))
    return weights(fake, y, cap)


def kish(w):
    """Effective sample size of a weighted fold, sum(w)^2 / sum(w^2). How much data the weighting
    costs, in molecules."""
    w = np.asarray(w, dtype=float)
    return w.sum() ** 2 / (w ** 2).sum()
