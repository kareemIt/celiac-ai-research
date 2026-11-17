"""The frozen epoch-selection rule for every Qwen fine-tune from 2026-11-17 onward.

Why this file exists at all: the publication-balance experiment compares two training arms, and if
each arm were allowed its own checkpoint rule the comparison would confound the intervention with
the selection. So the rule is pinned here, in code, before that experiment runs, and
`tests/test_epoch_rule.py` pins its behaviour.

**The rule: the epoch with the highest validation AUROC; ties go to the earliest such epoch.**

Chosen on two grounds, neither of which is test-set performance:

1. *A priori alignment.* The primary endpoints of the next experiment are ranking endpoints (AUROC
   and a rank correlation). A selection metric should be the metric you are trying to maximise.
   Brier is a proper score for the probability, not the ranking, and on a 59-97 molecule validation
   fold its calibration component is dominated by how well the fold's class prior happens to match
   the training fold's -- which is precisely the nuisance the next experiment manipulates. Selecting
   on binary Brier would therefore interact with the intervention.
2. *A validation-only holdout check*, `scripts/freeze_epoch_rule.py`: each seed's validation fold is
   split in half, the epoch is selected on one half and scored on the other (both directions). No
   test fold is read. That check is confirmatory, not the basis of the choice; it is noisy by
   construction (~30-48 molecules per half) and could not have overturned ground 1 on its own.

Disclosure, so nobody later mistakes the order of events: the Phase 1 diagnostic
(docs/qwen_diagnostic_2026-11-16.md section 8b, results/qwen_diag_epoch_rule_summary.csv) had
already compared these rules on *test* AUROC, and valid_auroc came out ahead there too. That
comparison is known to me and is not a legitimate reason to freeze the rule, so it is excluded from
the justification above and reported separately as a post-hoc observation. It does mean this freeze
cannot be called blind. What it can be called is prespecified: it is fixed and committed before the
arms it will select for exist.

Ties go to the earliest epoch purely for determinism; cheaper is also the better default when the
tied checkpoints are indistinguishable on the evidence available.
"""
import numpy as np

NAME = "valid_auroc"
SUPERSEDES = "valid_brier"      # the rule arm A and the ordinal arms used; see docs/
FROZEN_ON = "2026-11-17"


def _auroc(y, p):
    """Rank AUROC, nan when the fold is single-class. Local so this module stays import-light."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return np.nan
    order = np.argsort(p, kind="stable")
    rank = np.empty(len(p), dtype=float)
    rank[order] = np.arange(1, len(p) + 1)
    # average ranks within ties, so a constant predictor scores exactly 0.5 rather than 0 or 1
    for v in np.unique(p):
        m = p == v
        if m.sum() > 1:
            rank[m] = rank[m].mean()
    return (rank[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum())


def score(y, p):
    """The frozen selection score for one checkpoint's validation fold. Higher is better."""
    return _auroc(y, p)


def select(epochs, ys, ps):
    """The epoch the frozen rule picks.

    `epochs` are the candidate epoch numbers and `ys`/`ps` the matching validation labels and
    probabilities. Epoch 0 (the untrained adapter) must not be passed: it is not a checkpoint any
    run would ship, and including it would let a rule "select" no training at all.

    Returns the earliest epoch attaining the best score. A fold on which every checkpoint scores nan
    (single-class validation) falls back to the last epoch, which is what an unguided run does.
    """
    if any(e <= 0 for e in epochs):
        raise ValueError("epoch 0 is the untrained adapter and is not a selectable checkpoint")
    scores = [score(y, p) for y, p in zip(ys, ps)]
    if all(np.isnan(s) for s in scores):
        return max(epochs)
    best = np.nanmax(scores)
    return min(e for e, s in zip(epochs, scores) if s == best)
